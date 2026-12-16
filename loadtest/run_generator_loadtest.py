from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROMPTS = [
    (
        "chinook_sql",
        "Коммерческая команда музыкального магазина регулярно запрашивает сводки по каталогу и "
        "продажам: число записей, среднюю длительность треков в минутах, выручку по странам и "
        "рейтинг артистов, а также число подчинённых у руководителей. Длительность и суммы "
        "округляем до двух знаков. Если запрошенной страны или артиста нет, нужно честно ответить, "
        "что данных нет.",
    ),
    (
        "admission_excel",
        "В период набора методисты приёмной комиссии обращаются к сводной ведомости магистратуры "
        "по факультетам и программам: нужно считать суммы заявок и зачислений по факультету, "
        "проверять показатели программы, находить повторяющиеся коды и крайние средние баллы "
        "зачисленных. При отсутствии кода программы или факультета нужно сообщить об отсутствии "
        "данных.",
    ),
    (
        "procurement_excel",
        "Финансовые контролёры готовят по квартальной Excel-выгрузке реестра закупок "
        "(procurement_registry.xlsx) сводки по подразделениям и поставщикам: число действительных "
        "внешних закупок, их суммарную и среднюю стоимость в рублях и крупнейшего поставщика. "
        "При отсутствии подразделения или поставщика нужно честно сообщить об отсутствии данных.",
    ),
]


def _parse_mem_mb(raw: str) -> float:
    tok = raw.split("/")[0].strip()
    for suffix, mult in (
        ("GiB", 1024.0),
        ("GB", 1000.0),
        ("MiB", 1.0),
        ("MB", 1.0),
        ("KiB", 1 / 1024.0),
    ):
        if tok.endswith(suffix):
            return round(float(tok[: -len(suffix)].strip()) * mult, 1)
    return 0.0


def _parse_pct(raw: str) -> float:
    try:
        return round(float(raw.strip().rstrip("%")), 1)
    except ValueError:
        return 0.0


def _current_shim_pids() -> set[int]:
    pids: set[int] = set()
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,args="],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        for ln in out.splitlines():
            parts = ln.strip().split(None, 1)
            if len(parts) == 2 and "containerd-shim-nerdbox" in parts[1]:
                pids.add(int(parts[0]))
    except Exception:
        pass
    return pids


def sample_cluster_resources(baseline_shims: set[int]) -> dict[str, Any]:
    """Measure live RAM (MB) and CPU (%) of newly spawned sandboxes, executor, and base services."""
    sandbox_mem_mb = 0.0
    sandbox_cpu_pct = 0.0
    sandbox_count = 0
    executor_mem_mb = 0.0
    executor_cpu_pct = 0.0
    infra_mem_mb = 0.0
    session_server_mb = 0.0
    sbx_daemon_mb = 0.0

    try:
        out = subprocess.check_output(
            [
                "docker",
                "stats",
                "--no-stream",
                "--format",
                "{{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        for ln in out.splitlines():
            parts = ln.split("\t")
            if len(parts) < 3:
                continue
            name, cpu_s, mem_s = parts[0].strip(), parts[1], parts[2]
            mem = _parse_mem_mb(mem_s)
            cpu = _parse_pct(cpu_s)
            if "hw4-opencode" in name:
                executor_mem_mb += mem
                executor_cpu_pct += cpu
            elif "hw4-hub" in name or "hw4-caddy" in name:
                infra_mem_mb += mem
    except Exception:
        pass

    try:
        ps_out = subprocess.check_output(
            ["ps", "-eo", "pid=,pcpu=,rss=,comm=,args="],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        for ln in ps_out.splitlines():
            parts = ln.strip().split(None, 4)
            if len(parts) < 5:
                continue
            pid_s, pcpu_s, rss_kb, comm, args = parts
            pid = int(pid_s)
            rss_mb = round(int(rss_kb) / 1024.0, 1)
            if "containerd-shim-nerdbox" in args and pid not in baseline_shims:
                sandbox_mem_mb += rss_mb
                sandbox_cpu_pct += float(pcpu_s)
                sandbox_count += 1
            elif "3791" in args and "node" in comm:
                session_server_mb += rss_mb
            elif "inference.app:app" in args and comm == "uvicorn":
                infra_mem_mb += rss_mb
            elif "sbx daemon start" in args:
                sbx_daemon_mb += rss_mb
    except Exception:
        pass

    skillfactory_base_mb = round(infra_mem_mb + session_server_mb + sbx_daemon_mb, 1)
    total_with_executor_mb = round(skillfactory_base_mb + executor_mem_mb + sandbox_mem_mb, 1)
    return {
        "active_sandboxes": sandbox_count,
        "sandboxes_mem_mb": round(sandbox_mem_mb, 1),
        "per_sandbox_mem_mb": round(sandbox_mem_mb / sandbox_count, 1) if sandbox_count else 0.0,
        "sandboxes_cpu_pct": round(sandbox_cpu_pct, 1),
        "executor_mem_mb": round(executor_mem_mb, 1),
        "executor_cpu_pct": round(executor_cpu_pct, 1),
        "skillfactory_base_mem_mb": skillfactory_base_mb,
        "total_stack_mem_mb": total_with_executor_mb,
    }


def run_one_session(
    sandbox_helper: str,
    story: str,
    prompt: str,
    prefix: str,
    turn_timeout_s: int,
) -> dict[str, Any]:
    pid = str(uuid.uuid4())
    sbx_name = f"{prefix}-{pid}"
    env = os.environ.copy()
    env["T3_SANDBOX_TARGET"] = json.dumps(
        {"projectId": pid, "sandboxName": sbx_name, "state": "pending"}
    )

    t0 = time.perf_counter()
    prov = subprocess.run(
        [sandbox_helper, "ensure"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    provision_s = round(time.perf_counter() - t0, 2)
    if prov.returncode != 0:
        return {
            "story": story,
            "ok": False,
            "error": f"ensure failed: {prov.stderr[-300:]}",
            "provision_s": provision_s,
            "first_probe_s": 0.0,
            "first_turn_s": 0.0,
            "executor_runs": 0,
            "tool_calls": 0,
            "sbx_name": sbx_name,
        }

    env["T3_SANDBOX_TARGET"] = json.dumps(
        {"projectId": pid, "sandboxName": sbx_name, "state": "ready"}
    )
    t_turn = time.perf_counter()
    proc = subprocess.Popen(
        [sandbox_helper, "launch", "--mode", "rpc", "--no-session"],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin and proc.stdout and proc.stderr
    proc.stdin.write(json.dumps({"id": "0", "type": "get_state"}) + "\n")
    proc.stdin.write(json.dumps({"id": "1", "type": "prompt", "message": prompt}) + "\n")
    proc.stdin.flush()

    ok = False
    err_msg = ""
    tool_calls = 0
    executor_runs = 0
    sent_messages = 0
    first_probe_s = 0.0
    final_chars = 0
    deadline = time.time() + turn_timeout_s

    try:
        while time.time() < deadline:
            ln = proc.stdout.readline()
            if not ln:
                break
            try:
                ev = json.loads(ln)
            except json.JSONDecodeError:
                continue
            et = ev.get("type")
            if et == "tool_execution_start":
                tool_calls += 1
                tname = ev.get("toolName", "")
                if tname == "executor_run":
                    executor_runs += 1
                    if first_probe_s == 0.0:
                        first_probe_s = round(time.perf_counter() - t_turn, 2)
                elif tname == "SendMessage":
                    sent_messages += 1
            elif et == "agent_end":
                msgs = ev.get("messages", [])
                for m in reversed(msgs):
                    if m.get("role") == "assistant":
                        txt = "".join(
                            p.get("text", "")
                            for p in m.get("content", [])
                            if isinstance(p, dict) and p.get("type") == "text"
                        )
                        final_chars = max(final_chars, len(txt))
                        break
                ok = tool_calls > 0 and executor_runs > 0 and (sent_messages > 0 or final_chars > 0)
                if not ok:
                    err_msg = (
                        f"incomplete turn (tools={tool_calls}, exec_runs={executor_runs}, "
                        f"messages={sent_messages}, chars={final_chars})"
                    )
                break
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    first_turn_s = round(time.perf_counter() - t_turn, 2)
    if not ok:
        stderr_tail = proc.stderr.read()[-300:] if proc.stderr else ""
        err_msg = f"timed out or aborted after {first_turn_s}s: {stderr_tail}"

    print(
        f"  -> story={story} ok={ok} prov={provision_s}s probe={first_probe_s}s "
        f"turn={first_turn_s}s exec_runs={executor_runs} tools={tool_calls}",
        flush=True,
    )
    return {
        "story": story,
        "ok": ok,
        "error": err_msg or None,
        "provision_s": provision_s,
        "first_probe_s": first_probe_s,
        "first_turn_s": first_turn_s,
        "total_s": round(provision_s + first_turn_s, 2),
        "executor_runs": executor_runs,
        "tool_calls": tool_calls,
        "sent_messages": sent_messages,
        "final_chars": final_chars,
        "sbx_name": sbx_name,
    }


def cleanup_sandboxes(names: list[str]) -> None:
    for name in names:
        subprocess.run(["sbx", "rm", "--force", name], capture_output=True, timeout=60)


def main() -> int:
    p = argparse.ArgumentParser(description="Concurrent load test of SkillFactory skill generator.")
    p.add_argument("--sandbox-helper", required=True)
    p.add_argument("--concurrencies", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--turn-timeout-s", type=int, default=540)
    p.add_argument("--merge-into", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    prefix = "sf-t3-bbbbbbbbbbbb"
    levels: list[dict[str, Any]] = []

    for c in args.concurrencies:
        baseline_shims = _current_shim_pids()
        batch = [PROMPTS[i % len(PROMPTS)] for i in range(c)]
        peak_sample: dict[str, Any] = {}
        stop_sampler = threading.Event()

        def _sampler(
            stop_ev: threading.Event = stop_sampler, base_pids: set[int] = baseline_shims
        ) -> None:
            nonlocal peak_sample
            best_key = (-1, -1.0)
            while not stop_ev.is_set():
                snap = sample_cluster_resources(base_pids)
                key = (snap["active_sandboxes"], snap["total_stack_mem_mb"])
                if key > best_key:
                    best_key = key
                    peak_sample = snap
                stop_ev.wait(4.0)

        sampler_t = threading.Thread(target=_sampler, daemon=True)
        sampler_t.start()
        wall0 = time.perf_counter()
        sessions: list[dict[str, Any]] = []
        try:
            with ThreadPoolExecutor(max_workers=c) as pool:
                futs = [
                    pool.submit(
                        run_one_session,
                        args.sandbox_helper,
                        story,
                        prompt,
                        prefix,
                        args.turn_timeout_s,
                    )
                    for story, prompt in batch
                ]
                sessions = [f.result() for f in futs]
        finally:
            stop_sampler.set()
            sampler_t.join(timeout=6)
            wall_s = round(time.perf_counter() - wall0, 2)
            cleanup_sandboxes([s["sbx_name"] for s in sessions])

        ok_count = sum(1 for s in sessions if s["ok"])
        prov_vals = [s["provision_s"] for s in sessions]
        probe_vals = [s["first_probe_s"] for s in sessions if s["first_probe_s"] > 0]
        turn_vals = [s["first_turn_s"] for s in sessions if s["ok"]]
        clean_sessions = [{k: v for k, v in s.items() if k != "sbx_name"} for s in sessions]

        lv = {
            "concurrency": c,
            "total_sessions": len(sessions),
            "ok_sessions": ok_count,
            "error_rate": round((len(sessions) - ok_count) / max(1, len(sessions)), 4),
            "wall_s": wall_s,
            "provision_s_median": round(statistics.median(prov_vals), 2) if prov_vals else 0.0,
            "provision_s_max": round(max(prov_vals), 2) if prov_vals else 0.0,
            "first_probe_s_median": round(statistics.median(probe_vals), 2) if probe_vals else 0.0,
            "first_turn_s_median": round(statistics.median(turn_vals), 2) if turn_vals else 0.0,
            "first_turn_s_max": round(max(turn_vals), 2) if turn_vals else 0.0,
            "total_executor_runs": sum(s["executor_runs"] for s in sessions),
            "peak_resources": peak_sample,
            "sessions": clean_sessions,
        }
        levels.append(lv)
        print(
            f"[c={c}] ok={ok_count}/{len(sessions)} wall={wall_s}s "
            f"prov_med={lv['provision_s_median']}s probe_med={lv['first_probe_s_median']}s "
            f"turn_med={lv['first_turn_s_median']}s turn_max={lv['first_turn_s_max']}s "
            f"exec_runs={lv['total_executor_runs']} "
            f"sbx_ram={peak_sample.get('sandboxes_mem_mb')}MB "
            f"({peak_sample.get('active_sandboxes')} sbx, "
            f"{peak_sample.get('per_sandbox_mem_mb')}MB/sbx) "
            f"total_ram={peak_sample.get('total_stack_mem_mb')}MB",
            flush=True,
        )

    scenario = {
        "description": (
            "Concurrent SkillFactory skill-generator sessions in isolated Docker sandboxes "
            "exploring live OpenCode MCPVerse stand (Chinook, Admission, Procurement)"
        ),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "levels": levels,
    }

    if args.merge_into and args.merge_into.exists():
        merged = json.loads(args.merge_into.read_text(encoding="utf-8"))
        merged.setdefault("scenarios", {})["skill_generator_sessions"] = scenario
        args.out.write_text(
            json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    else:
        args.out.write_text(
            json.dumps(scenario, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(f"Saved generator load test results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
