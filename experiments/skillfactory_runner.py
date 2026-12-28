from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import IO, Any

import yaml

from experiments import baseline, judge, preprocess, stand

HERE = Path(__file__).resolve().parent
TUNING_TASKS_PATH = HERE / "data" / "tuning_tasks.jsonl"
METHODOLOGIST_PROMPTS_PATH = HERE / "data" / "methodologist_prompts.json"

SKILLFACTORY_ROOT = Path(os.environ.get("SKILLFACTORY_ROOT", str(Path.home() / "skillfactory")))
SKILLFACTORY_AGENT_ROOT = SKILLFACTORY_ROOT / "apps" / "agent"
SF_ENV_FILE = SKILLFACTORY_ROOT / ".env"
PI_CLI = SKILLFACTORY_AGENT_ROOT / "node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js"
SF_SYSTEM_PROMPT = SKILLFACTORY_AGENT_ROOT / "prompts/system.md"
SF_SKILLS_DIR = SKILLFACTORY_AGENT_ROOT / "skills"
SF_EXTENSIONS_DIR = SKILLFACTORY_AGENT_ROOT / "extensions"

PI_TOOLS = (
    "read,write,bash,edit,grep,find,ls,update_plan,SendMessage,SendFile,"
    "executor_run,executor_check,executor_list,executor_wait,executor_cancel,"
    "executor_catalog,save_skill,record_verdict,skill_report"
)
WIDGET_PLACEHOLDER_PREFIX = "__sf_widget__:"
FIRE_AND_FORGET_UI_METHODS = frozenset(
    stand._words("setWidget setStatus notify setTitle set_editor_text")
)
DEFAULT_METHODOLOGIST_MODEL = "glm-5.3-flash"
DEFAULT_OPENCODE_MODEL = "glm-cpa/glm-5.3-flash"

_BLOCKED_RE = re.compile(
    r"\b(?:невозможно\s+создать|создать\s+[\w\s-]{0,30}невозможно|заблокирован|"
    r"вынужден\s+остановиться|навык\s+не\s+сохраняем|"
    r"не\s+хватает\s+(?:данных|прав|инструментов)|"
    r"нет\s+необходимых\s+(?:данных|прав|инструментов)|"
    r"нет\s+доступа\s+(?:к|ни\s+к\s+одному)|нет\s+подключ[ёе]нн\w*\s+инструмент|"
    r"не\s+подключ[ёе]н[аоы]?|отсутствуют\s+(?:инструменты|данные|сервисы|права)|"
    r"черновик\s+я\s+не\s+писал|навык\s+отложен\s+до\s+подключения|"
    r"blocked|cannot\s+create\s+skill)\b",
    re.I,
)
_REUSE_RE = re.compile(
    r"\b(?:взять\s+навык\s+как\s+есть|использовать\s+(?:навык\s+)?как\s+есть|"
    r"переиспользовать(?:\s+без\s+изменений)?|доработка\s+не\s+требуется|"
    r"существующий\s+навык\s+уже\s+решает|готовый\s+навык\s+уже\s+решает|reuse)\b",
    re.I,
)


def build_pi_rpc_command(
    *,
    pi_provider: str,
    pi_model: str,
    pi_thinking: str | None = None,
    session_dir: Path | None = None,
    pi_cli: Path = PI_CLI,
    system_prompt: Path = SF_SYSTEM_PROMPT,
    skills_dir: Path = SF_SKILLS_DIR,
    extensions_dir: Path = SF_EXTENSIONS_DIR,
) -> list[str]:
    flags = stand._words(
        "--mode rpc --no-extensions --no-skills --no-prompt-templates --no-context-files --offline"
    )
    opts = {
        "--system-prompt": str(system_prompt),
        "--tools": PI_TOOLS,
        "--skill": str(skills_dir),
        "--provider": pi_provider,
        "--model": pi_model,
    }
    if pi_thinking:
        opts["--thinking"] = pi_thinking
    if session_dir is not None:
        opts["--session-dir"] = str(session_dir)
    cmd = ["node", str(pi_cli), *flags, *(x for kv in opts.items() for x in kv)]
    if extensions_dir.exists():
        for e in sorted(extensions_dir.iterdir()):
            if not e.name.startswith(".") and (e.is_dir() or e.suffix in {".ts", ".js"}):
                cmd += ["--extension", str(e)]
    return cmd


def parse_skill_name_from_md(skill_md_path: Path) -> str:
    if m := re.match(r"^---\s*\n(.*?)\n---", skill_md_path.read_text(encoding="utf-8"), re.S):
        with contextlib.suppress(yaml.YAMLError):
            fm = yaml.safe_load(m.group(1))
            if isinstance(fm, dict) and isinstance(n := fm.get("name"), str) and n.strip():
                return n.strip()
    return skill_md_path.parent.name


def check_workdir_basket_leakage(
    workdir: Path, tasks_path: Path = TUNING_TASKS_PATH, threshold: float = 0.5
) -> dict[str, Any]:
    bp, bq = workdir / "basket.md", []
    if bp.exists():
        for raw in bp.read_text(encoding="utf-8").splitlines():
            if not (ln := raw.strip()) or ln.startswith(("#", "---")):
                continue
            s = re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", ln)
            s = re.sub(r"^\*\*[^*]+\*\*\s*[:—-]\s*", "", s).strip().strip("\"'«»")
            if len(s) >= 12:
                bq.append(s)
    tq = [str(r.get("question_ru") or "") for r in stand.read_jsonl(tasks_path)]
    fl = preprocess.check_basket_leakage(bq, tq, threshold=threshold)
    ent = preprocess.check_basket_entity_overlap(bq, tq)
    res = {
        "basket_exists": bp.exists(),
        "n_basket_queries": len(bq),
        "n_flagged": len(fl),
        "n_entity_overlaps": len(ent),
    }
    return {
        **res,
        "clean": not fl and not ent,
        "flagged": fl[:10],
        "entity_overlaps": ent[:10],
    }


class MethodologistSimulator:
    def __init__(
        self,
        story_spec: dict[str, Any],
        *,
        model: str = DEFAULT_METHODOLOGIST_MODEL,
        llm_caller: judge.LlmCaller | None = None,
    ) -> None:
        self.story_spec, self.model = story_spec, model
        self.caller = llm_caller or judge.call_glm_chat

    def initial_prompt(self) -> str:
        return (
            "Помоги, пожалуйста, создать (или доработать, если в каталоге уже есть подходящий) "
            f"навык для ассистента.\n\n{self.story_spec['initial_prompt_ru']}"
        )

    def _ask(self, prompt: str, max_tokens: int, temp: float) -> dict[str, Any]:
        s = self.story_spec
        notes = "\n".join(f"- {n}" for n in (s.get("clarification_notes_ru") or []))
        sys_m = (
            f"Ты пользователь-методолог: {s.get('methodologist_role_ru', 'Методолог')}.\n"
            f"Домен: {s.get('domain_ru', '')}.\n\nИсходное описание:\n"
            f"{s.get('initial_prompt_ru', '')}\n\nТвои правила и уточнения (держись строго их):\n"
            f"{notes}\n\nОбщайся коротко, по-деловому, на русском, как не-программист. Сообщи "
            "агенту ключевые бизнес-правила и исключения при вопросах. Если корзина/правила/исход "
            "не противоречат уточнениям — подтверждай и проси сохранить."
        )
        msgs = [{"role": "system", "content": sys_m}, {"role": "user", "content": prompt}]
        return self.caller(msgs, model=self.model, max_tokens=max_tokens, temperature=temp)

    def answer_widget(self, widget: dict[str, Any], recent_messages: list[str]) -> dict[str, Any]:
        kind = str(widget.get("kind") or "single_choice")
        ctx = "\n\n---\n\n".join(recent_messages[-4:]) or "(нет)"
        prompt = (
            f"Последние сообщения агента:\n{ctx}\n\nАгент прислал интерактивный виджет ({kind}):\n"
            f"{json.dumps(widget, ensure_ascii=False, indent=2)}\n\nВыбери ответ по `id` (строка "
            "для `single_choice`, список для `multi_choice`).\n"
            'Ответь СТРОГО JSON вида {"answers": {"<question_id>": ...}}.'
        )
        p = judge.parse_response_json(self._ask(prompt, 1536, 0.0))
        raw = (
            p["answers"]
            if isinstance(p, dict) and isinstance(p.get("answers"), dict)
            else (p or {})
        )
        out: dict[str, Any] = {}
        for idx, q in enumerate(widget.get("questions") or []):
            if not isinstance(q, dict):
                continue
            qid = str(q.get("id") or f"q{idx + 1}")
            opts = [
                str(o["label"])
                for o in (q.get("options") or [])
                if isinstance(o, dict) and o.get("label")
            ]
            fb, val = opts[0] if opts else "Подтверждаю", raw.get(qid)
            vals = [
                s
                for v in (val if isinstance(val, list) else ([val] if isinstance(val, str) else []))
                if (s := str(v).strip())
            ]
            out[qid] = (vals or [fb]) if kind == "multi_choice" else (vals[0] if vals else fb)
        return out

    def next_reply(self, visible_messages: list[str], turn: int) -> str:
        tx = "\n\n---\n\n".join(visible_messages[-6:]) or "(пусто)"
        prompt = (
            f"Ход #{turn}. Сообщения SkillFactory:\n\n{tx}\n\nНапиши короткий ответ методолога "
            "(1-3 предложения на русском): ответь по уточнениям. Если агент сообщил, что данных, "
            "прав или инструментов не хватает, подтверди остановку с исходом BLOCKED и НЕ проси "
            "сохранять навык. Иначе подтверди правила/корзину и проси сохранить."
        )
        txt = str(self._ask(prompt, 1024, 0.2).get("content") or "").strip()
        return txt or "Да, всё верно. Сохраняйте навык."


def run_rpc_session_loop(
    *,
    stdin: IO[str],
    stdout: IO[str],
    workdir: Path,
    simulator: MethodologistSimulator,
    baseline_info: dict[str, str] | None = None,
    max_turns: int = 6,
    timeout_s: float = 900.0,
    events_log_path: Path | None = None,
) -> dict[str, Any]:
    event_q: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        try:
            for ln in stdout:
                event_q.put(ln)
        finally:
            event_q.put(None)

    threading.Thread(target=_reader, daemon=True).start()
    t0, dl = time.monotonic(), time.monotonic() + timeout_s
    visible: list[str] = []
    dialog: list[dict[str, Any]] = []
    tcalls: list[str] = []
    exec_runs, save_called, turn, waiting, timed_out = 0, False, 1, True, False
    last_stop_reason, retrying = "", False
    pending_end_at: float | None = None

    def _send(payload: dict[str, Any]) -> None:
        stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        stdin.flush()

    def _find_saved() -> Path | None:
        od = workdir / "output"
        return next(iter(sorted(od.rglob("SKILL.md"))), None) if od.is_dir() else None

    def _outcome(saved: Path | None) -> str:
        joined = "\n".join(visible)
        if saved and saved.exists():
            if baseline_info and parse_skill_name_from_md(saved) == baseline_info["skill_name"]:
                same = saved.read_text(encoding="utf-8").strip() == baseline_info["content"].strip()
                return "REUSE" if same else "EXTEND"
            return "CREATE"
        dd = workdir / "drafts"
        has_draft = dd.is_dir() and any(dd.rglob("SKILL.md"))
        if (
            baseline_info
            and not has_draft
            and (save_called or exec_runs > 0)
            and _REUSE_RE.search(joined)
        ):
            return "REUSE"
        if not visible and exec_runs == 0 and not timed_out and not save_called:
            return "harness_error"
        return "BLOCKED" if _BLOCKED_RE.search(joined) else "not_ready"

    def _handle_ui(ev: dict[str, Any]) -> None:
        method, rid = str(ev.get("method") or ""), ev.get("id")
        if method in FIRE_AND_FORGET_UI_METHODS or not rid:
            return
        if method == "confirm":
            _send({"type": "extension_ui_response", "id": rid, "confirmed": True})
            return
        if method == "input" and (ph := str(ev.get("placeholder") or "")).startswith(
            WIDGET_PLACEHOLDER_PREFIX
        ):
            try:
                w = json.loads(ph[len(WIDGET_PLACEHOLDER_PREFIX) :])
            except json.JSONDecodeError:
                w = {"kind": "single_choice", "questions": []}
            ans = simulator.answer_widget(w, visible)
            dialog.append({"role": "widget_response", "widget": w, "answers": ans})
            val = json.dumps({"answers": ans}, ensure_ascii=False)
        elif method in ("input", "editor"):
            val = simulator.next_reply(visible, turn)
            if method == "input":
                dialog.append({"role": "ui_input", "content": val})
        elif method == "select":
            val = str((ev.get("options") or [""])[0])
        else:
            return
        _send({"type": "extension_ui_response", "id": rid, "value": val})

    def _settle_turn() -> bool:
        nonlocal turn, waiting, pending_end_at
        pending_end_at = None
        waiting = False
        saved = _find_saved()
        if saved or _outcome(saved) in ("REUSE", "BLOCKED") or turn >= max_turns:
            return True
        turn += 1
        rep = simulator.next_reply(visible, turn)
        dialog.append({"role": "user", "turn": turn, "content": rep})
        waiting = True
        _send({"id": f"turn-{turn}", "type": "prompt", "message": rep})
        return False

    init = simulator.initial_prompt()
    dialog.append({"role": "user", "turn": turn, "content": init})
    _send({"id": f"turn-{turn}", "type": "prompt", "message": init})
    with contextlib.ExitStack() as stack:
        fh = events_log_path.open("w", encoding="utf-8") if events_log_path else None
        log_fh = stack.enter_context(fh) if fh else None
        while True:
            now = time.monotonic()
            if (rem := dl - now) <= 0:
                timed_out = True
                break
            if pending_end_at is not None and now >= pending_end_at:
                if _settle_turn():
                    break
                continue
            wait_s = min(1.0, rem)
            if pending_end_at is not None:
                wait_s = min(wait_s, max(0.05, pending_end_at - now))
            try:
                raw_ln = event_q.get(timeout=wait_s)
            except queue.Empty:
                continue
            if raw_ln is None:
                break
            if log_fh:
                log_fh.write(raw_ln)
                log_fh.flush()
            if not (s := raw_ln.strip()).startswith("{"):
                continue
            try:
                ev = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            et = str(ev.get("type") or "")
            if et == "extension_ui_request":
                _handle_ui(ev)
            elif et == "message_end":
                msg = ev.get("message")
                if not isinstance(msg, dict) or msg.get("role") != "assistant":
                    continue
                last_stop_reason = str(msg.get("stopReason") or "")
                for pt in msg.get("content") if isinstance(msg.get("content"), list) else []:
                    if not isinstance(pt, dict) or pt.get("type") != "toolCall":
                        continue
                    if tn := str(pt.get("name") or ""):
                        tcalls.append(tn)
                    ta = pt.get("arguments") if isinstance(pt.get("arguments"), dict) else {}
                    if tn == "executor_run":
                        exec_runs += 1
                    elif tn == "save_skill":
                        save_called = True
                    elif (
                        tn == "SendMessage"
                        and ta.get("type") == "text"
                        and isinstance(c := ta.get("content"), str)
                        and (txt := c.strip())
                    ):
                        visible.append(txt)
                        dialog.append({"role": "assistant", "content": txt})
            elif et == "auto_retry_start":
                retrying, waiting, pending_end_at = True, True, None
            elif et == "auto_retry_end":
                retrying = False
                if ev.get("success") is True:
                    last_stop_reason = ""
            elif et == "agent_start":
                waiting, pending_end_at = True, None
            elif et == "response" and ev.get("command") == "prompt" and ev.get("success") is False:
                if "already processing" in str(ev.get("error") or "").lower():
                    turn = max(1, turn - 1)
                    waiting = True
            elif et in ("agent_end", "agent_settled") and waiting:
                if retrying or last_stop_reason == "error":
                    # Transient provider errors emit agent_end right before auto_retry_start;
                    # defer settling briefly so pi's automatic retry does not burn a turn.
                    pending_end_at = time.monotonic() + 2.5
                elif _settle_turn():
                    break

    saved = _find_saved()
    dur = round(time.monotonic() - t0, 2)
    out: dict[str, Any] = {"outcome": _outcome(saved), "duration_s": dur, "turns": turn}
    out.update(timed_out=timed_out, executor_runs=exec_runs, save_skill_called=save_called)
    out.update(saved_skill_path=str(saved) if saved else None, tool_calls=tcalls, dialog=dialog)
    return out


def run_skillfactory_story(
    *,
    story_spec: dict[str, Any],
    out_dir: Path,
    baseline_dir: Path | None = None,
    arm: str = "skillfactory",
    pi_provider: str | None = None,
    pi_model: str | None = None,
    pi_thinking: str | None = None,
    opencode_model: str = DEFAULT_OPENCODE_MODEL,
    methodologist_model: str = DEFAULT_METHODOLOGIST_MODEL,
    max_turns: int = 6,
    timeout_s: float = 900.0,
    port: int = 4677,
    state_dir: Path | None = None,
    tasks_path: Path = TUNING_TASKS_PATH,
    llm_caller: judge.LlmCaller | None = None,
) -> dict[str, Any]:
    story, out_dir = str(story_spec["story"]), out_dir.resolve()
    workdir = out_dir / "_workdirs" / story
    if workdir.exists():
        shutil.rmtree(workdir)
    sdir = workdir / ".pi-sessions"
    sdir.mkdir(parents=True, exist_ok=True)
    skills: list[tuple[str, Path]] = []
    base: dict[str, str] | None = None
    if baseline_dir is not None:
        sname = baseline.story_to_skill_name(story)
        spath = baseline_dir / sname / "SKILL.md"
        m = stand.read_json(baseline_dir / "manifest.json", {})
        if isinstance(m, dict) and story in m:
            e = m[story]
            sname, spath = str(e.get("skill_name") or sname), Path(str(e.get("path") or spath))
        if not spath.exists():
            raise FileNotFoundError(f"Baseline skill for {story!r} not found in {baseline_dir}")
        skills.append((sname, spath))
        base = {
            "skill_name": sname,
            "path": str(spath),
            "content": spath.read_text(encoding="utf-8"),
        }
    st = stand.sync_managed_skills(skills, port=port, wait_s=20.0, state_dir=state_dir)
    cfg = stand.load_dotenv(SF_ENV_FILE)
    env_ks = stand._words(
        "ZAI_API_KEY OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY "
        "PI_PROVIDER PI_MODEL PI_THINKING EXECUTOR_MAX_CONCURRENT"
    )
    cfg.update({k: v for k in env_ks if (v := os.environ.get(k))})
    cfg["PI_PROVIDER"] = pi_provider or "glm-cpa"
    cfg["PI_MODEL"] = pi_model or "glm-5.3-flash"
    cfg["PI_THINKING"] = "medium" if pi_thinking is None else pi_thinking
    mcp_env, pi_dir = stand.load_dotenv(), workdir / ".pi"
    m_path = pi_dir / "models.json"
    gb = os.environ.get("GLM_BASE_URL") or mcp_env.get("GLM_BASE_URL", "")
    gk = os.environ.get("GLM_API_KEY") or mcp_env.get("GLM_API_KEY", "")
    if gb and gk:
        bm = {"reasoning": True, "input": ["text"], "contextWindow": 200000, "maxTokens": 32768}
        ms = [
            {**bm, "id": "glm-5.3", "name": "GLM 5.3 (CLI Proxy API)"},
            {**bm, "id": "glm-5.3-flash", "name": "GLM 5.3 Flash (CLI Proxy API)"},
        ]
        prov = {"baseUrl": gb, "api": "openai-completions", "apiKey": gk, "models": ms}
        stand.write_json(m_path, {"providers": {"glm-cpa": prov}})
    stand.write_json(
        pi_dir / "settings.json", {"retry": {"enabled": True, "maxRetries": 4, "baseDelayMs": 2000}}
    )
    env = {
        **os.environ,
        **mcp_env,
        **cfg,
        "EXECUTOR_BACKEND": "opencode",
        "EXECUTOR_MAX_CONCURRENT": "4",
    }
    env.update(PI_CODING_AGENT_DIR=str(pi_dir.resolve()), OPENCODE_MODEL=opencode_model)
    env.update(SKILLFACTORY_ARTIFACTS_DIR=str((workdir / ".artifacts").resolve()))
    env.update(OPENCODE_URL=str(st["url"]), OPENCODE_PASSWORD=str(st["password"]))
    env.update(
        OPENCODE_SKILLS_DIR=str(st["extra_skills_dir"]),
        OPENCODE_CATALOG_DIR=str(st["catalog_skills_dir"]),
    )
    if (bd := SKILLFACTORY_AGENT_ROOT / "bin").is_dir():
        env["PATH"] = f"{bd}:{env.get('PATH', '')}"
    pi_p, pi_m, pi_t = cfg["PI_PROVIDER"], cfg["PI_MODEL"], cfg.get("PI_THINKING") or None
    cmd = build_pi_rpc_command(pi_provider=pi_p, pi_model=pi_m, pi_thinking=pi_t, session_dir=sdir)
    sim = MethodologistSimulator(story_spec, model=methodologist_model, llm_caller=llm_caller)
    pipe = subprocess.PIPE
    with (workdir / "pi_stderr.log").open("w", encoding="utf-8") as ef:
        proc = subprocess.Popen(
            cmd, cwd=workdir, env=env, stdin=pipe, stdout=pipe, stderr=ef, text=True, bufsize=1
        )
        assert proc.stdin and proc.stdout
        try:
            res = run_rpc_session_loop(
                stdin=proc.stdin,
                stdout=proc.stdout,
                workdir=workdir,
                simulator=sim,
                baseline_info=base,
                max_turns=max_turns,
                timeout_s=timeout_s,
                events_log_path=workdir / "rpc_events.jsonl",
            )
        finally:
            m_path.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                proc.stdin.close()
            if proc.poll() is None:
                proc.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=5)
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
    stand.write_json(workdir / "dialog.json", res["dialog"])
    exp_name, exp_path, text = None, None, ""
    if saved_str := res.get("saved_skill_path"):
        src = Path(saved_str)
        exp_name, text = parse_skill_name_from_md(src), src.read_text(encoding="utf-8")
    elif res["outcome"] == "REUSE" and base is not None:
        exp_name, text = base["skill_name"], base["content"]
    if exp_name:
        dst = out_dir / exp_name / "SKILL.md"
        stand.write_text(dst, text)
        exp_path = str(dst.resolve())
    w_rounds = sum(item.get("role") == "widget_response" for item in (res.get("dialog") or []))
    leak = check_workdir_basket_leakage(workdir, tasks_path=tasks_path)
    ans_leak = preprocess.check_skill_answer_leakage(
        text, stand.read_jsonl(tasks_path), story=story
    )
    out: dict[str, Any] = {"arm": arm, "story": story, "outcome": res["outcome"]}
    out.update(duration_s=res["duration_s"], turns=res["turns"], widget_rounds=w_rounds)
    out.update(
        timed_out=res["timed_out"],
        leakage=leak,
        skill_answer_leakage=ans_leak,
        executor_runs=res["executor_runs"],
    )
    return {**out, "skill_name": exp_name, "path": exp_path, "workdir": str(workdir.resolve())}


def run_skillfactory_batch(
    *,
    out_dir: Path,
    stories: list[str] | None = None,
    prompts_path: Path = METHODOLOGIST_PROMPTS_PATH,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    def _one(spec: dict[str, Any]) -> dict[str, Any]:
        return run_skillfactory_story(story_spec=spec, out_dir=out_dir, **kwargs)

    return stand.run_story_batch(
        out_dir=out_dir, prompts_path=prompts_path, stories=stories, run_one=_one
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run live SkillFactory RPC sessions for Stage 2.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--baseline-dir", type=Path, default=None)
    p.add_argument("--stories", nargs="*", default=None)
    p.add_argument("--arm", default="skillfactory")
    p.add_argument("--pi-provider", default=None)
    p.add_argument("--pi-model", default=None)
    p.add_argument("--pi-thinking", default=None)
    p.add_argument("--opencode-model", default=DEFAULT_OPENCODE_MODEL)
    p.add_argument("--methodologist-model", default=DEFAULT_METHODOLOGIST_MODEL)
    p.add_argument("--max-turns", type=int, default=6)
    p.add_argument("--timeout", type=float, default=2400.0, dest="timeout_s")
    p.add_argument("--port", type=int, default=4677)
    res = run_skillfactory_batch(**vars(p.parse_args(argv)))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
