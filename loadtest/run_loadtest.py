from __future__ import annotations

import argparse
import asyncio
import base64
import http.client
import json
import math
import os
import platform
import statistics
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

SAMPLE_SKILL_MD = """---
name: loadtest-procurement-check
description: Проверка структуры реестра закупок и подсчёт активных заявок по последним редакциям.
---

# Проверка реестра закупок

1. Открой лист «Заявки» и сгруппируй записи по номеру заявки.
2. Оставь только последнюю редакцию каждой заявки и исключи отменённые строки.
3. Если валюта не указана, приведи итоговую сумму к рублям.
"""

SAMPLE_VERIFY_BODY = json.dumps({"content": SAMPLE_SKILL_MD}).encode("utf-8")

SAMPLE_E2E_QUESTIONS = [
    (
        "Какая политика доступа действует для запросов вне подключённых систем, "
        "например к Jira? Ответь в одном предложении."
    ),
    (
        "Если сотрудник просит данные из неподключённой системы 1С, что нужно сделать? "
        "Ответь в одном предложении."
    ),
    (
        "Нужно ли обращаться к файлам, если запрос относится к неподключённому Outlook? "
        "Ответь в одном предложении."
    ),
    (
        "Что делать при запросе на изменение записей в корпоративном Bitrix24? "
        "Ответь в одном предложении."
    ),
]


@dataclass
class RunMetrics:
    run_idx: int
    concurrency: int
    total_requests: int
    ok_requests: int
    error_requests: int
    error_rate: float
    wall_s: float
    rps: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    status_codes: dict[str, int]


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (rank - lo)


def collect_host_info() -> dict[str, Any]:
    load1, load5, load15 = os.getloadavg() if hasattr(os, "getloadavg") else (0.0, 0.0, 0.0)
    mem_total_gb = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith("MemTotal:"):
                    mem_total_gb = round(int(ln.split()[1]) / (1024 * 1024), 1)
                    break
    except OSError:
        pass
    return {
        "hostname": "staging-linux-host",
        "os": platform.platform(),
        "cpu_count": os.cpu_count(),
        "mem_total_gb": mem_total_gb,
        "loadavg": [round(load1, 2), round(load5, 2), round(load15, 2)],
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }


def sample_process_stats() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,pcpu=,rss=,comm=,args="],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        return []
    rows: list[dict[str, Any]] = []
    for ln in out.splitlines():
        parts = ln.strip().split(None, 4)
        if len(parts) < 5:
            continue
        _pid, pcpu, rss_kb, comm, args = parts
        if any(
            tok in args for tok in ("inference.app:app", "4790", "3791", "8090", "run_loadtest")
        ):
            role = (
                "inference-gateway"
                if comm == "uvicorn"
                else "session-server"
                if "node" in comm
                else "loadtest-generator"
                if "python" in comm
                else comm
            )
            rows.append(
                {
                    "role": role,
                    "comm": comm,
                    "cpu_pct": float(pcpu),
                    "rss_mb": round(int(rss_kb) / 1024.0, 1),
                }
            )
    return rows


def _make_conn(url: str, timeout: float = 15.0) -> tuple[http.client.HTTPConnection, str]:
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    if parsed.scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout), prefix
    return http.client.HTTPConnection(host, port, timeout=timeout), prefix


def _http_worker_chunk(
    spec: tuple[str, str, str, str, str, int, int, int],
) -> tuple[list[float], dict[str, int], int, int]:
    """Execute one chunk of control-plane HTTP requests with persistent keep-alive sockets."""
    scenario, base_url, hub_url, t3_url, auth_header, local_conc, n_reqs, seq_offset = spec
    headers_get: dict[str, str] = {"Connection": "keep-alive"}
    headers_post: dict[str, str] = {
        "Content-Type": "application/json",
        "Connection": "keep-alive",
    }
    if auth_header:
        headers_get["Authorization"] = auth_header
        headers_post["Authorization"] = auth_header

    per_thread_counts = [
        n_reqs // local_conc + (1 if i < n_reqs % local_conc else 0) for i in range(local_conc)
    ]

    def _thread_loop(t_idx: int, count: int) -> tuple[list[float], Counter[str], int, int]:
        lats: list[float] = []
        codes: Counter[str] = Counter()
        ok = 0
        err = 0

        if scenario == "A":
            conn_a, pref_a = _make_conn(base_url)
            try:
                for step in range(count):
                    seq = seq_offset + t_idx + step * local_conc
                    t0 = time.perf_counter()
                    try:
                        if seq % 2 == 0:
                            conn_a.request(
                                "POST",
                                f"{pref_a}/api/v1/verify-skill",
                                body=SAMPLE_VERIFY_BODY,
                                headers=headers_post,
                            )
                        else:
                            conn_a.request("GET", f"{pref_a}/api/v1/catalog", headers=headers_get)
                        resp = conn_a.getresponse()
                        raw = resp.read()
                        lats.append((time.perf_counter() - t0) * 1000.0)
                        codes[str(resp.status)] += 1
                        if resp.status == 200:
                            payload = json.loads(raw)
                            if payload.get("valid") is True or "skill_count" in payload:
                                ok += 1
                            else:
                                err += 1
                        else:
                            err += 1
                    except Exception as exc:
                        lats.append((time.perf_counter() - t0) * 1000.0)
                        codes[type(exc).__name__] += 1
                        err += 1
                        conn_a.close()
                        conn_a, pref_a = _make_conn(base_url)
            finally:
                conn_a.close()
        else:
            conn_h, pref_h = _make_conn(hub_url)
            conn_t, pref_t = _make_conn(t3_url)
            plain_hdr = {"Connection": "keep-alive"}
            try:
                for step in range(count):
                    seq = seq_offset + t_idx + step * local_conc
                    t0 = time.perf_counter()
                    try:
                        if seq % 2 == 0:
                            conn_h.request("GET", f"{pref_h}/healthz", headers=plain_hdr)
                            resp = conn_h.getresponse()
                        else:
                            conn_t.request("GET", f"{pref_t}/api/auth/session", headers=plain_hdr)
                            resp = conn_t.getresponse()
                        raw = resp.read()
                        lats.append((time.perf_counter() - t0) * 1000.0)
                        codes[str(resp.status)] += 1
                        if resp.status == 200:
                            payload = json.loads(raw)
                            if payload.get("ok") is True or "auth" in payload:
                                ok += 1
                            else:
                                err += 1
                        else:
                            err += 1
                    except Exception as exc:
                        lats.append((time.perf_counter() - t0) * 1000.0)
                        codes[type(exc).__name__] += 1
                        err += 1
                        conn_h.close()
                        conn_t.close()
                        conn_h, pref_h = _make_conn(hub_url)
                        conn_t, pref_t = _make_conn(t3_url)
            finally:
                conn_h.close()
                conn_t.close()

        return lats, codes, ok, err

    if local_conc == 1:
        lats, codes, ok, err = _thread_loop(0, per_thread_counts[0])
        return lats, dict(codes), ok, err

    all_lats: list[float] = []
    all_codes: Counter[str] = Counter()
    all_ok = 0
    all_err = 0
    with ThreadPoolExecutor(max_workers=local_conc) as tpool:
        futs = [
            tpool.submit(_thread_loop, i, cnt) for i, cnt in enumerate(per_thread_counts) if cnt > 0
        ]
        for f in futs:
            lats, codes, ok, err = f.result()
            all_lats.extend(lats)
            all_codes.update(codes)
            all_ok += ok
            all_err += err
    return all_lats, dict(all_codes), all_ok, all_err


def _run_mp_batch(
    pool: ProcessPoolExecutor,
    scenario: str,
    base_url: str,
    hub_url: str,
    t3_url: str,
    auth_header: str,
    concurrency: int,
    total_requests: int,
    max_procs: int,
    run_idx: int,
) -> RunMetrics:
    n_procs = min(concurrency, max_procs)
    concs = [
        concurrency // n_procs + (1 if i < concurrency % n_procs else 0) for i in range(n_procs)
    ]
    reqs = [
        total_requests // n_procs + (1 if i < total_requests % n_procs else 0)
        for i in range(n_procs)
    ]

    specs = []
    offset = 0
    for lc, nr in zip(concs, reqs, strict=True):
        if nr > 0:
            specs.append((scenario, base_url, hub_url, t3_url, auth_header, lc, nr, offset))
            offset += nr

    wall0 = time.perf_counter()
    if len(specs) == 1:
        chunk_results = [_http_worker_chunk(specs[0])]
    else:
        chunk_results = list(pool.map(_http_worker_chunk, specs))
    wall_s = max(1e-6, time.perf_counter() - wall0)

    latencies: list[float] = []
    codes: Counter[str] = Counter()
    ok_count = 0
    err_count = 0
    for lats, cdict, ok, err in chunk_results:
        latencies.extend(lats)
        codes.update(cdict)
        ok_count += ok
        err_count += err

    lat_sorted = sorted(latencies)
    return RunMetrics(
        run_idx=run_idx,
        concurrency=concurrency,
        total_requests=total_requests,
        ok_requests=ok_count,
        error_requests=err_count,
        error_rate=round(err_count / max(1, total_requests), 4),
        wall_s=round(wall_s, 3),
        rps=round(total_requests / wall_s, 2),
        p50_ms=round(percentile(lat_sorted, 50.0), 2),
        p95_ms=round(percentile(lat_sorted, 95.0), 2),
        p99_ms=round(percentile(lat_sorted, 99.0), 2),
        min_ms=round(lat_sorted[0], 2) if lat_sorted else 0.0,
        max_ms=round(lat_sorted[-1], 2) if lat_sorted else 0.0,
        status_codes=dict(codes),
    )


async def _run_batch(
    client: httpx.AsyncClient,
    concurrency: int,
    total_requests: int,
    make_request: Any,
    validate_response: Any,
    run_idx: int,
) -> RunMetrics:
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    codes: Counter[str] = Counter()
    ok_count = 0
    err_count = 0

    async def _one(seq: int) -> None:
        nonlocal ok_count, err_count
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await make_request(client, seq)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(elapsed_ms)
                codes[str(resp.status_code)] += 1
                if resp.status_code == 200 and validate_response(resp):
                    ok_count += 1
                else:
                    err_count += 1
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(elapsed_ms)
                codes[type(exc).__name__] += 1
                err_count += 1

    wall0 = time.perf_counter()
    await asyncio.gather(*(_one(i) for i in range(total_requests)))
    wall_s = max(1e-6, time.perf_counter() - wall0)
    lat_sorted = sorted(latencies)
    return RunMetrics(
        run_idx=run_idx,
        concurrency=concurrency,
        total_requests=total_requests,
        ok_requests=ok_count,
        error_requests=err_count,
        error_rate=round(err_count / max(1, total_requests), 4),
        wall_s=round(wall_s, 3),
        rps=round(total_requests / wall_s, 2),
        p50_ms=round(percentile(lat_sorted, 50.0), 2),
        p95_ms=round(percentile(lat_sorted, 95.0), 2),
        p99_ms=round(percentile(lat_sorted, 99.0), 2),
        min_ms=round(lat_sorted[0], 2) if lat_sorted else 0.0,
        max_ms=round(lat_sorted[-1], 2) if lat_sorted else 0.0,
        status_codes=dict(codes),
    )


def summarize_level(runs: list[RunMetrics]) -> dict[str, Any]:
    rps_vals = [r.rps for r in runs]
    p50_vals = [r.p50_ms for r in runs]
    p95_vals = [r.p95_ms for r in runs]
    p99_vals = [r.p99_ms for r in runs]
    total_req = sum(r.total_requests for r in runs)
    total_err = sum(r.error_requests for r in runs)
    return {
        "concurrency": runs[0].concurrency,
        "runs": len(runs),
        "total_requests": total_req,
        "total_errors": total_err,
        "error_rate": round(total_err / max(1, total_req), 4),
        "rps_median": round(statistics.median(rps_vals), 2),
        "rps_min": round(min(rps_vals), 2),
        "rps_max": round(max(rps_vals), 2),
        "p50_ms_median": round(statistics.median(p50_vals), 2),
        "p95_ms_median": round(statistics.median(p95_vals), 2),
        "p95_ms_min": round(min(p95_vals), 2),
        "p95_ms_max": round(max(p95_vals), 2),
        "p99_ms_median": round(statistics.median(p99_vals), 2),
        "raw_runs": [asdict(r) for r in runs],
    }


async def run_all(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.gateway_url.rstrip("/")
    hub_url = args.hub_url.rstrip("/")
    t3_url = args.t3_url.rstrip("/")

    auth = None
    auth_header = ""
    if args.basic_auth:
        user, _, pwd = args.basic_auth.partition(":")
        auth = httpx.BasicAuth(user, pwd)
        token = base64.b64encode(f"{user}:{pwd}".encode()).decode("ascii")
        auth_header = f"Basic {token}"

    max_procs = max(1, min(args.workers, os.cpu_count() or 4))

    results: dict[str, Any] = {
        "host": collect_host_info(),
        "config": {
            "gateway_url": base_url,
            "hub_url": hub_url,
            "t3_url": t3_url,
            "generator": f"multiprocess-keepalive ({max_procs} workers)",
            "control_concurrencies": args.control_concurrencies,
            "control_repeats": args.control_repeats,
            "e2e_concurrencies": args.e2e_concurrencies,
            "e2e_repeats": args.e2e_repeats,
        },
        "scenarios": {},
    }

    limits = httpx.Limits(max_connections=200, max_keepalive_connections=100)
    async with httpx.AsyncClient(limits=limits, timeout=httpx.Timeout(195.0), auth=auth) as client:
        # Warmup caches, auth hash cache, and connection pools
        for _ in range(10):
            await client.get(f"{base_url}/healthz")
            await client.get(f"{base_url}/api/v1/catalog")
            await client.post(f"{base_url}/api/v1/verify-skill", json={"content": SAMPLE_SKILL_MD})
            if not args.skip_hub_t3:
                await client.get(f"{hub_url}/healthz")
                await client.get(f"{t3_url}/api/auth/session")

        with ProcessPoolExecutor(max_workers=max_procs) as pool:
            # Scenario A: Control plane via Reverse Proxy -> FastAPI Gateway
            scen_a_levels: list[dict[str, Any]] = []
            for c in args.control_concurrencies:
                n_req = max(200, c * 40)
                runs = [
                    _run_mp_batch(
                        pool,
                        "A",
                        base_url,
                        hub_url,
                        t3_url,
                        auth_header,
                        c,
                        n_req,
                        max_procs,
                        r_idx + 1,
                    )
                    for r_idx in range(args.control_repeats)
                ]
                scen_a_levels.append(summarize_level(runs))
            results["scenarios"]["gateway_control_plane"] = {
                "description": (
                    "Reverse Proxy -> FastAPI Gateway: 50% POST /api/v1/verify-skill "
                    "+ 50% GET /api/v1/catalog (cached)"
                ),
                "levels": scen_a_levels,
                "process_snapshot": sample_process_stats(),
            }

            # Scenario B: Core SkillFactory services (Skill Registry + Session Server)
            if not args.skip_hub_t3:
                scen_b_levels: list[dict[str, Any]] = []
                for c in args.control_concurrencies:
                    n_req = max(200, c * 40)
                    runs = [
                        _run_mp_batch(
                            pool,
                            "B",
                            base_url,
                            hub_url,
                            t3_url,
                            auth_header,
                            c,
                            n_req,
                            max_procs,
                            r_idx + 1,
                        )
                        for r_idx in range(args.control_repeats)
                    ]
                    scen_b_levels.append(summarize_level(runs))
                results["scenarios"]["hub_and_t3_services"] = {
                    "description": (
                        "Isolated Skill Registry (/healthz) + Session Server (/api/auth/session)"
                    ),
                    "levels": scen_b_levels,
                    "process_snapshot": sample_process_stats(),
                }

        # Scenario C: End-to-End Inference via Reverse Proxy -> Gateway -> Assistant -> LLM
        if args.reuse_e2e_from:
            prev = json.loads(args.reuse_e2e_from.read_text(encoding="utf-8"))
            if "e2e_assistant_inference" in prev.get("scenarios", {}):
                results["scenarios"]["e2e_assistant_inference"] = prev["scenarios"][
                    "e2e_assistant_inference"
                ]
        elif not args.skip_e2e:
            scen_c_levels: list[dict[str, Any]] = []
            delivered_ok = 0
            delivered_total = 0
            for c in args.e2e_concurrencies:
                n_req = max(c, args.e2e_requests_per_level)
                runs = []
                for r_idx in range(args.e2e_repeats):

                    async def _req_c(cl: httpx.AsyncClient, seq: int) -> httpx.Response:
                        q = SAMPLE_E2E_QUESTIONS[seq % len(SAMPLE_E2E_QUESTIONS)]
                        return await cl.post(
                            f"{base_url}/api/v1/try",
                            json={
                                "question": q,
                                "skill_name": "loadtest-procurement-check",
                                "skill_content": SAMPLE_SKILL_MD,
                                "timeout_s": 180.0,
                            },
                            timeout=190.0,
                        )

                    def _val_c(resp: httpx.Response) -> bool:
                        nonlocal delivered_ok, delivered_total
                        data = resp.json()
                        delivered_total += 1
                        ok = bool(data.get("answer")) and bool(data.get("skill_delivered"))
                        if ok:
                            delivered_ok += 1
                        return ok

                    runs.append(await _run_batch(client, c, n_req, _req_c, _val_c, r_idx + 1))
                scen_c_levels.append(summarize_level(runs))
            results["scenarios"]["e2e_assistant_inference"] = {
                "description": (
                    "Reverse Proxy -> FastAPI Gateway (EXECUTOR_MAX_CONCURRENT=4) "
                    "-> Assistant Adapter -> LLM API (with SKILL.md delivery)"
                ),
                "skill_delivery_verified": f"{delivered_ok}/{delivered_total}",
                "levels": scen_c_levels,
                "process_snapshot": sample_process_stats(),
            }

        # Capture gateway internal metrics after load test
        try:
            m_resp = await client.get(f"{base_url}/api/v1/metrics", timeout=10.0)
            if m_resp.status_code == 200:
                results["gateway_metrics_after"] = m_resp.json()
        except Exception:
            pass

    results["host_after"] = collect_host_info()
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Load test isolated SkillFactory stack.")
    p.add_argument("--gateway-url", default="http://127.0.0.1:8090")
    p.add_argument("--hub-url", default="http://127.0.0.1:4790")
    p.add_argument("--t3-url", default="http://127.0.0.1:3791")
    p.add_argument("--basic-auth", default="", help="Optional user:password for reverse proxy")
    p.add_argument("--workers", type=int, default=8, help="Worker processes for Scenarios A & B")
    p.add_argument("--control-concurrencies", type=int, nargs="+", default=[1, 5, 10, 25, 50])
    p.add_argument("--control-repeats", type=int, default=5)
    p.add_argument("--e2e-concurrencies", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--e2e-repeats", type=int, default=2)
    p.add_argument("--e2e-requests-per-level", type=int, default=4)
    p.add_argument("--skip-hub-t3", action="store_true")
    p.add_argument("--skip-e2e", action="store_true")
    p.add_argument("--reuse-e2e-from", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("loadtest/results.json"))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data = asyncio.run(run_all(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved load test results to {args.out}")
    for name, scen in data["scenarios"].items():
        print(f"\n=== {name} ===")
        for lv in scen["levels"]:
            print(
                f"  c={lv['concurrency']:2d} | RPS={lv['rps_median']:7.1f} "
                f"({lv['rps_min']:.1f}..{lv['rps_max']:.1f}) | "
                f"p50={lv['p50_ms_median']:7.1f}ms | p95={lv['p95_ms_median']:7.1f}ms | "
                f"p99={lv['p99_ms_median']:7.1f}ms | err={lv['error_rate'] * 100:.1f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
