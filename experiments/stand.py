from __future__ import annotations

import argparse
import base64
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"
MCPVERSE_ROOT = Path(os.environ.get("MCPVERSE_ROOT", str(Path.home() / "Work" / "mcpverse")))
MCPVERSE_APP = MCPVERSE_ROOT / "mcpverse"
TOOL_JSON, MCPVERSE_ENV_FILE = MCPVERSE_APP / "tool_full.json", MCPVERSE_ROOT / ".env"
STATE_FILE = OUT_DIR / "serve-stage2.json"
CONFIG_FILE = OUT_DIR / "opencode-stage2.json"
LOG_FILE = OUT_DIR / "serve-stage2.log"
EXTRA_SKILLS_DIR, CATALOG_SKILLS_DIR = OUT_DIR / "sf-extra-skills", OUT_DIR / "sf-catalog-skills"


def _words(s: str) -> list[str]:
    return s.split()


BUILTIN_DENY = _words(
    "read write edit patch glob grep list bash shell webfetch websearch task todowrite question "
    "lsp subagent experimental_image_generate external_directory session_rename session_move "
    "worktree_create worktree_list worktree_remove browser execute"
)
STAGE2_SERVERS = _words(
    "wikipedia fetch sqlite sqlite-chinook excel filesystem calculator git Bazi "
    "yahoo-finance dataset-viewer"
)
# Legacy MCP servers break under mcp>=2.x in uvx; pin mcp<2 until upstream updates.
MCP2_FIX = {"kospi-kosdaq", "wuwa-mcp", "mindmap", "yahoo-finance", "fetch", "git"}
UVX_PIN = {"yahoo-finance": "mcp-yahoo-finance==0.1.0"}


def read_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_dotenv(path: Path = MCPVERSE_ENV_FILE) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for raw in path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip().removeprefix("export ").strip()
        if ln and not ln.startswith("#") and "=" in ln:
            k, v = ln.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def run_story_batch(
    *,
    out_dir: Path,
    prompts_path: Path,
    stories: list[str] | None,
    run_one: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[dict[str, Any]]:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    all_p = read_json(prompts_path)
    if not isinstance(all_p, list):
        raise ValueError(f"Expected list in {prompts_path}")
    sel = [p for p in all_p if p["story"] in set(stories)] if stories else all_p
    if not sel:
        raise ValueError(f"No matching stories found for filter: {stories}")
    sp, mp = out_dir / "sessions.json", out_dir / "manifest.json"
    ex = {str(r["story"]): r for r in read_json(sp, []) if isinstance(r, dict) and r.get("story")}
    man: dict[str, Any] = m if isinstance(m := read_json(mp, {}), dict) else {}
    for spec in sel:
        meta = run_one(spec)
        ex[meta["story"]] = meta
        if meta.get("skill_name") and meta.get("path"):
            ks = ("skill_name", "path", "outcome", "duration_s")
            man[meta["story"]] = {k: meta[k] for k in ks}
        write_json(sp, list(ex.values()))
        write_json(mp, man)
    return list(ex.values())


def generate_opencode_config(
    *,
    server_names: list[str] | None = None,
    skills_dirs: list[Path] | None = None,
    codemode: bool | None = None,
    mcponly: bool = True,
) -> dict[str, Any]:
    def _sub(v: str) -> str:
        return re.sub(
            r"\$\{([^}]+)\}",
            lambda m: str(MCPVERSE_ROOT) if m[1] == "MCPVERSE_ROOT" else f"{{env:{m[1]}}}",
            v,
        )

    raw_s: dict[str, Any] = read_json(TOOL_JSON)["mcpServers"]
    servers: dict[str, Any] = {}
    for name in server_names or STAGE2_SERVERS:
        sp = raw_s["sqlite"] if name == "sqlite-chinook" else raw_s[name]
        if "url" in sp:
            hdrs = sp.get("headers") or {}
            e: dict[str, Any] = {"type": "remote", "url": sp["url"], "headers": hdrs}
            e["oauth"] = False
        else:
            a = [_sub(x) for x in sp.get("args", [])]
            if name == "sqlite-chinook":
                a = [x.replace("california_schools.db", "Chinook_Sqlite.sqlite") for x in a]
            elif sp["command"] == "uvx" and name in UVX_PIN:
                a = ["--with", "mcp<2", UVX_PIN[name], *a[1:]]
            elif sp["command"] == "uvx" and name in MCP2_FIX:
                a = ["--with", "mcp<2", *a]
            e = {"type": "local", "command": [_sub(sp["command"]), *a]}
            if sp.get("env") and name != "sqlite-chinook":
                e["environment"] = {k: _sub(v) for k, v in sp["env"].items()}
        if codemode is not None:
            e["codemode"] = codemode
        servers[name] = e
    perms = [{"action": "*", "resource": "*", "effect": "allow"}]
    if mcponly:
        perms += [{"action": t, "resource": "*", "effect": "deny"} for t in BUILTIN_DENY]
    opts = {"baseURL": "{env:GLM_BASE_URL}", "apiKey": "{env:GLM_API_KEY}"}
    ms = {
        "glm-5.3-flash": {"name": "GLM 5.3 Flash", "tool_call": True},
        "glm-5.3": {"name": "GLM 5.3", "tool_call": True},
    }
    glm: dict[str, Any] = {"npm": "@ai-sdk/openai-compatible", "options": opts, "models": ms}
    glm["name"] = "GLM (OpenAI-compatible endpoint)"
    tools = {t: False for t in BUILTIN_DENY} if mcponly else {}
    cfg: dict[str, Any] = {
        "$schema": "https://opencode.ai/config.json",
        "mcp": {"servers": servers},
    }
    cfg.update(tools=tools, permissions=perms, provider={"glm-cpa": glm})
    if skills_dirs:
        cfg["skills"] = [str(p.resolve()) for p in skills_dirs]
    return cfg


def no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _auth(pw: str) -> str:
    return "Basic " + base64.b64encode(f"opencode:{pw}".encode()).decode()


def api_call(
    base_url: str, password: str, method: str, path: str, data: Any = None, timeout: float = 60.0
) -> Any:
    body = json.dumps(data).encode("utf-8") if data is not None else None
    hdrs = {"authorization": _auth(password)}
    if body:
        hdrs["content-type"] = "application/json"
    req = urllib.request.Request(
        base_url.rstrip("/") + path, data=body, method=method, headers=hdrs
    )
    with no_proxy_opener().open(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def stop_serve_pid(pid: int) -> None:
    with contextlib.suppress(OSError):
        os.killpg(pid, signal.SIGTERM)
        for _ in range(20):
            try:
                os.kill(pid, 0)
            except OSError:
                return
            time.sleep(0.25)
        os.killpg(pid, signal.SIGKILL)


def _paths(state_dir: Path | None = None) -> tuple[Path, Path, Path, Path, Path, Path]:
    if state_dir is None:
        return (
            OUT_DIR,
            STATE_FILE,
            CONFIG_FILE,
            LOG_FILE,
            EXTRA_SKILLS_DIR,
            CATALOG_SKILLS_DIR,
        )
    d = state_dir.resolve()
    return (
        d,
        d / "serve-stage2.json",
        d / "opencode-stage2.json",
        d / "serve-stage2.log",
        d / "sf-extra-skills",
        d / "sf-catalog-skills",
    )


def stop_serve(state_dir: Path | None = None) -> None:
    _, sf, _, _, _, _ = _paths(state_dir)
    if sf.exists():
        if pid := int(read_json(sf, {}).get("pid", 0)):
            stop_serve_pid(pid)
        sf.unlink(missing_ok=True)


def mcp_statuses(base_url: str, password: str) -> dict[str, str]:
    raw = api_call(base_url, password, "GET", "/api/mcp", timeout=30)
    data = raw.get("data", raw) if isinstance(raw, dict) else {}
    if isinstance(data, dict):
        return {k: str(v.get("status", "unknown")) for k, v in data.items() if isinstance(v, dict)}
    out: dict[str, str] = {}
    for x in data if isinstance(data, list) else []:
        if isinstance(x, dict) and "name" in x:
            s = x.get("status")
            v = s.get("status", "unknown") if isinstance(s, dict) else (s or "unknown")
            out[str(x["name"])] = str(v)
    return out


def start_serve(
    *,
    port: int = 4677,
    skills_dirs: list[Path] | None = None,
    server_names: list[str] | None = None,
    codemode: bool | None = False,
    connect_sweep: bool = True,
    timeout: int = 90,
    state_dir: Path | None = None,
) -> dict[str, Any]:
    out_d, sf, cf, lf_path, extra_d, cat_d = _paths(state_dir)
    for d in (out_d, extra_d, cat_d):
        d.mkdir(parents=True, exist_ok=True)
    if sf.exists():
        st = read_json(sf)
        with contextlib.suppress(OSError):
            os.kill(int(st.get("pid", 0)), 0)
            return st
    # OpenCode resolves duplicate skill names last-directory-wins; keep extra_d last
    # so EXTEND drafts shadow cat_d.
    dirs = skills_dirs if skills_dirs is not None else [cat_d, extra_d]
    cfg = generate_opencode_config(server_names=server_names, skills_dirs=dirs, codemode=codemode)
    write_json(cf, cfg)
    env = {
        **os.environ,
        **load_dotenv(),
        "OPENCODE_CONFIG": str(cf),
        "PWD": str(MCPVERSE_APP),
    }
    env.update(OPENCODE_CONFIG_PROJECT_DISABLE="1", OPENCODE_DISABLE_AUTOUPDATE="1")
    cmd = ["opencode", "serve", "--hostname", "127.0.0.1", "--port", str(port)]
    lf = lf_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd, cwd=MCPVERSE_APP, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True
    )
    dl, pw = time.time() + timeout, None
    while time.time() < dl:
        if proc.poll() is not None:
            raise RuntimeError(f"opencode serve exited early ({proc.returncode}); see {lf_path}")
        txt = lf_path.read_text(encoding="utf-8", errors="replace") if lf_path.exists() else ""
        if m := re.search(r"server password (\S+)", txt):
            pw = m.group(1)
            break
        time.sleep(0.5)
    if not pw:
        stop_serve_pid(proc.pid)
        raise TimeoutError(f"opencode serve did not print password within {timeout}s")
    url, mcp_st = f"http://127.0.0.1:{port}", {}
    if connect_sweep:
        mcp_st = mcp_statuses(url, pw)
        for n in cfg["mcp"]["servers"]:
            if mcp_st.get(n) != "connected":
                with contextlib.suppress(Exception):
                    q = urllib.parse.quote(n, safe="")
                    api_call(url, pw, "POST", f"/api/mcp/{q}/connect", timeout=90)
        mcp_st = mcp_statuses(url, pw)
    state: dict[str, Any] = {"port": port, "url": url, "password": pw, "pid": proc.pid}
    state.update(config=str(cf), extra_skills_dir=str(extra_d))
    state.update(catalog_skills_dir=str(cat_d), mcp_status=mcp_st)
    write_json(sf, state)
    return state


def managed_registered_skill_names(
    base_url: str, password: str, *, state_dir: Path | None = None
) -> set[str]:
    _, _, _, _, extra_d, cat_d = _paths(state_dir)
    raw = api_call(base_url, password, "GET", "/api/skill", timeout=30)
    items = data if isinstance(raw, dict) and isinstance(data := raw.get("data"), list) else []
    roots = tuple(
        re.sub(r"^/private(?=/)", "", str(d.resolve())).rstrip("/") + "/" for d in (cat_d, extra_d)
    )
    out: set[str] = set()
    for x in items:
        p, nm = x.get("path"), x.get("name") or x.get("id")
        if (
            isinstance(p, str)
            and nm
            and any(re.sub(r"^/private(?=/)", "", p).startswith(r) for r in roots)
        ):
            out.add(str(nm))
    return out


def sync_managed_skills(
    skills: list[tuple[str, Path]],
    *,
    port: int = 4677,
    wait_s: float = 15.0,
    state_dir: Path | None = None,
) -> dict[str, Any]:
    _, _, _, _, extra_d, cat_d = _paths(state_dir)
    for d in (extra_d, cat_d):
        d.mkdir(parents=True, exist_ok=True)
        for c in list(d.iterdir()):
            shutil.rmtree(c) if c.is_dir() and not c.is_symlink() else c.unlink(missing_ok=True)
    expected: set[str] = set()
    for sname, src in skills:
        dst = cat_d / sname / "SKILL.md"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        expected.add(sname)

    def _wait(st: dict[str, Any], lim: float) -> bool:
        dl = time.monotonic() + lim
        while time.monotonic() < dl:
            with contextlib.suppress(Exception):
                if (
                    managed_registered_skill_names(st["url"], st["password"], state_dir=state_dir)
                    == expected
                ):
                    return True
            time.sleep(1.0)
        return False

    st = start_serve(port=port, state_dir=state_dir)
    if not _wait(st, wait_s):
        stop_serve(state_dir=state_dir)
        st = start_serve(port=port, state_dir=state_dir)
        if not _wait(st, 30.0):
            got = sorted(
                managed_registered_skill_names(st["url"], st["password"], state_dir=state_dir)
            )
            raise RuntimeError(f"OpenCode skills mismatch: expected={sorted(expected)}, got={got}")
    return st


def run_opencode_task(
    *,
    base_url: str,
    password: str,
    model: str,
    prompt: str,
    allowed_skills: list[str] | None = None,
    timeout_s: int = 180,
) -> dict[str, Any]:
    from experiments import tracking

    with tracking.traced_span(
        "run_opencode_task", span_type="AGENT", attributes={"model": model}
    ) as span:
        span.set_inputs(
            {
                "model": model,
                "prompt": prompt,
                "allowed_skills": list(allowed_skills or []),
                "timeout_s": timeout_s,
            }
        )
        out = _run_opencode_task_impl(
            base_url=base_url,
            password=password,
            model=model,
            prompt=prompt,
            allowed_skills=allowed_skills,
            timeout_s=timeout_s,
        )
        if sid := out.get("session_id"):
            tracking.update_trace(session_id=str(sid))
        span.set_outputs(out)
        return out


def _run_opencode_task_impl(
    *,
    base_url: str,
    password: str,
    model: str,
    prompt: str,
    allowed_skills: list[str] | None = None,
    timeout_s: int = 180,
) -> dict[str, Any]:
    def call(m: str, p: str, d: Any = None, timeout: float = 30.0) -> Any:
        return api_call(base_url, password, m, p, d, timeout)

    prov, _, mid = model.partition("/")
    m_obj = {"providerID": prov, "id": mid} if mid else {"providerID": "glm-cpa", "id": model}
    perms = [{"action": "skill", "resource": "*", "effect": "deny"}] + [
        {"action": "skill", "resource": s, "effect": "allow"} for s in (allowed_skills or [])
    ]
    body = {"title": "stage2-eval", "model": m_obj, "permissions": perms}
    created = call("POST", "/api/session", body)
    sid = (created.get("data") or {}).get("id") if isinstance(created, dict) else None
    if not sid:
        raise RuntimeError(f"OpenCode did not return session id: {created}")
    tmap: dict[str, dict[str, Any]] = {}
    usage: list[tuple[int, int, int]] = []
    term: dict[str, Any] = {"status": None, "detail": ""}
    stop, sse_err = threading.Event(), []

    def _on_ev(ev: dict[str, Any]) -> bool:
        if not isinstance(d := ev.get("data") or {}, dict) or d.get("sessionID") not in (None, sid):
            return False
        et, tid = str(ev.get("type", "")), d.get("id")
        if isinstance(tid, str) and et.startswith("session.tool."):
            nm = str(d.get("name", "tool"))
            rec = tmap.setdefault(tid, {"id": tid, "name": nm, "input": None, "status": "started"})
            rec.setdefault("error", None)
            if et == "session.tool.called":
                rec.update(input=d.get("input"), status="called")
            elif et == "session.tool.success":
                rec["status"] = "succeeded"
            elif et in ("session.tool.failed", "session.tool.error"):
                e_s = str(d.get("error") or d.get("output") or "")[:400]
                rec.update(status="failed", error=e_s)
        elif et == "session.usage.updated" and isinstance(tk := d.get("tokens"), dict):
            c = tk.get("cache") if isinstance(tk.get("cache"), dict) else {}
            cr = int(c.get("read") or tk.get("cacheRead") or tk.get("cached") or 0)
            cw = int(c.get("write") or tk.get("cacheWrite") or 0)
            out_t = int(tk.get("output") or 0) + int(tk.get("reasoning") or 0)
            usage.append((int(tk.get("input") or 0) + cr + cw, cr, out_t))
        elif et in (
            "session.execution.succeeded",
            "session.execution.failed",
            "session.execution.aborted",
            "session.execution.error",
        ):
            ok = et == "session.execution.succeeded"
            term.update(
                status="ok" if ok else "error", detail="" if ok else str(d.get("message") or et)
            )
            return True
        return False

    def _sse() -> None:
        url = f"{base_url.rstrip('/')}/api/event?sessionID={urllib.parse.quote(sid)}"
        hdrs = {"authorization": _auth(password), "accept": "text/event-stream"}
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with no_proxy_opener().open(req, timeout=timeout_s + 30) as resp:
                while not stop.is_set() and (chunk := resp.readline()):
                    ln = chunk.decode("utf-8", errors="replace").strip()
                    if ln.startswith("data:"):
                        with contextlib.suppress(json.JSONDecodeError):
                            if isinstance(ev := json.loads(ln[5:].strip()), dict) and _on_ev(ev):
                                return
        except Exception as exc:
            if not stop.is_set():
                sse_err.append(str(exc))

    t0 = time.monotonic()
    sse_t = threading.Thread(target=_sse, daemon=True)
    sse_t.start()
    time.sleep(0.2)
    status, err, answer = "ok", "", ""
    try:
        call("POST", f"/api/session/{sid}/prompt", {"text": prompt})
        dl = time.monotonic() + timeout_s
        while time.monotonic() < dl:
            if term["status"] is not None:
                status, err = term["status"], term["detail"]
                break
            try:
                wt = min(45.0, max(5.0, dl - time.monotonic()))
                call("POST", f"/api/experimental/session/{sid}/wait", timeout=wt)
                status, err = term["status"] or "ok", term["detail"]
                break
            except Exception as exc:
                if "SessionNotFoundError" in str(exc):
                    status, err = "error", str(exc)
                    break
                time.sleep(1.0)
        else:
            status, err = "timeout", f"session did not finish within {timeout_s}s"
            with contextlib.suppress(Exception):
                call("POST", f"/api/session/{sid}/interrupt", timeout=10)
        time.sleep(0.5)
        stop.set()
        sse_t.join(timeout=3.0)
        msgs = (call("GET", f"/api/session/{sid}/message") or {}).get("data", [])
        texts = [
            str(p.get("text", ""))
            for m in msgs
            if isinstance(m, dict) and m.get("type") == "assistant"
            for p in (m.get("content") if isinstance(m.get("content"), list) else [])
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        answer = "\n\n".join(t for t in texts if t.strip()).strip()
    except Exception as exc:
        status, err = "error", str(exc)
        stop.set()
    finally:
        with contextlib.suppress(Exception):
            call("DELETE", f"/api/session/{sid}", timeout=10)
    tcalls, loaded = list(tmap.values()), []
    for tc in tcalls:
        if tc["name"] == "skill" and tc["status"] != "failed":
            inp = tc.get("input")
            ks = ("name", "skill", "id")
            sn = inp if isinstance(inp, str) else None
            if sn is None and isinstance(inp, dict):
                sn = next((inp[k] for k in ks if isinstance(inp.get(k), str)), None)
            if sn and sn not in loaded:
                loaded.append(sn)
    p, c, o = (sum(x) for x in zip(*usage, strict=True)) if usage else (0, 0, 0)
    tk_d = {"prompt": p, "cached": c, "output": o, "total": p + o}
    err_s, dur = err or (sse_err[0] if sse_err else ""), round((time.monotonic() - t0) * 1000)
    out: dict[str, Any] = {
        "session_id": sid,
        "status": status,
        "error": err_s,
        "answer": answer,
        "duration_ms": dur,
    }
    out.update(tokens=tk_d, tool_calls=tcalls, skills_loaded=loaded)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Manage Stage 2 opencode serve stand")
    sub = p.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("start")
    ps.add_argument("--port", type=int, default=4677)
    ps.add_argument("--codemode", action="store_true", default=False)
    sub.add_parser("stop")
    sub.add_parser("status")
    sub.add_parser("smoke").add_argument("--model", default="glm-cpa/glm-5.3-flash")
    a = p.parse_args()
    if a.cmd == "stop":
        stop_serve()
        print("stopped")
        return 0
    if a.cmd == "smoke":
        st = start_serve()
        q = "Сколько треков жанра Jazz в ./test_data/Chinook_Sqlite.sqlite? Ответь только числом."
        u, pw = st["url"], st["password"]
        res = run_opencode_task(base_url=u, password=pw, model=a.model, prompt=q, timeout_s=90)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if a.cmd == "status":
        if not STATE_FILE.exists():
            print("not running")
            return 1
        d = read_json(STATE_FILE)
        d["mcp_status"] = mcp_statuses(d["url"], d["password"])
        raw_sk = api_call(d["url"], d["password"], "GET", "/api/skill", timeout=30)
        d["skills"] = [s.get("name") for s in (raw_sk.get("data") or []) if isinstance(s, dict)]
    else:
        d = start_serve(port=a.port, codemode=a.codemode)
    safe = {k: v for k, v in d.items() if k != "password"}
    print(json.dumps(safe, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
