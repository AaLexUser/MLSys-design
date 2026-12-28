from __future__ import annotations

import argparse
import concurrent.futures
import contextvars
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from experiments import baseline, evaluate, judge, skillfactory_runner, stand, tracking

HERE = Path(__file__).resolve().parent
TUNING_TASKS_PATH = HERE / "data" / "tuning_tasks.jsonl"
DEFAULT_RUN_DIR = HERE / "out" / "runs"
DEFAULT_MODEL = "glm-cpa/glm-5.3-flash"
DEFAULT_JUDGE_MODEL = judge.DEFAULT_JUDGE_MODEL

TaskRunner = Callable[..., dict[str, Any]]
SkillsPreparer = Callable[[Path | None, int], tuple[dict[str, Any], list[str], dict[str, str]]]


def load_tasks(
    tasks_path: Path = TUNING_TASKS_PATH, stories: list[str] | None = None
) -> list[dict[str, Any]]:
    tasks = stand.read_jsonl(tasks_path)
    return [t for t in tasks if t.get("story") in set(stories)] if stories else tasks


def discover_arm_skills(skills_dir: Path | None) -> tuple[list[tuple[str, Path]], dict[str, str]]:
    if skills_dir is None:
        return [], {}
    if not skills_dir.is_dir():
        raise FileNotFoundError(f"Skills directory does not exist: {skills_dir}")
    s2s = {sn: st for st, sn in baseline.STORY_SKILL_NAMES.items()}
    if isinstance(rm := stand.read_json(skills_dir / "manifest.json"), dict):
        for k, v in rm.items():
            if isinstance(v, dict) and v.get("skill_name"):
                s2s[str(v["skill_name"])] = str(k)
    if isinstance(rs := stand.read_json(skills_dir / "sessions.json"), list):
        for x in rs:
            if isinstance(x, dict) and x.get("skill_name") and x.get("story"):
                s2s[str(x["skill_name"])] = str(x["story"])
    found: list[tuple[str, Path]] = []
    for e in sorted(skills_dir.iterdir()):
        if e.is_dir() and not e.name.startswith(("_", ".")) and (md := e / "SKILL.md").is_file():
            sn = skillfactory_runner.parse_skill_name_from_md(md)
            found.append((sn, md))
            s2s.setdefault(sn, sn.replace("-", "_"))
    return found, s2s


def prepare_arm_skills(
    skills_dir: Path | None, port: int = 4677
) -> tuple[dict[str, Any], list[str], dict[str, str]]:
    skills, s2s = discover_arm_skills(skills_dir)
    st = stand.sync_managed_skills(skills, port=port, wait_s=15.0)
    return st, sorted({n for n, _ in skills}), s2s


def build_scored_row(
    arm: str,
    task: dict[str, Any],
    repeat: int,
    run_result: dict[str, Any],
    allowed_skills: list[str],
    skill_to_story: dict[str, str],
    model: str,
    judge_model: str,
    llm_caller: judge.LlmCaller | None = None,
) -> dict[str, Any]:
    sc = judge.score_task_run(task, run_result, judge_model=judge_model, llm_caller=llm_caller)
    story = task.get("story")
    raw_ld = [str(s) for s in (run_result.get("skills_loaded") or []) if s]
    norm_ld = list(dict.fromkeys(skill_to_story.get(s) or s.replace("-", "_") for s in raw_ld))
    own: set[str] = set()
    if story and allowed_skills:
        for s in allowed_skills:
            if (skill_to_story.get(s) or s.replace("-", "_")) == story:
                own.update((s, str(story)))
    run_view = {**run_result, "skills_loaded": raw_ld, "loaded_skills": norm_ld}
    err_cat = judge.classify_error(task, run_view, sc, own)
    tok = run_result.get("tokens")
    if isinstance(tok, dict):
        tk = tok
    else:
        tk = {"total": tok, "prompt": run_result.get("prompt_tokens")}
        tk.update(
            cached=run_result.get("cached_tokens"), output=run_result.get("completion_tokens")
        )
    row: dict[str, Any] = {"arm": arm, "question_id": str(task["question_id"]), "story": story}
    row.update(task_type=str(task.get("task_type", "answer")), repeat=int(repeat))
    row.update(refusal_category=task.get("refusal_category"), **sc)
    row.update(duration_ms=run_result.get("duration_ms"), tokens=tk.get("total"))
    row.update(prompt_tokens=tk.get("prompt"), cached_tokens=tk.get("cached"))
    row.update(completion_tokens=tk.get("output"), loaded_skills=norm_ld, raw_loaded_skills=raw_ld)
    row.update(allowed_skills=list(allowed_skills), error_category=err_cat)
    row.update(
        status=str(run_result.get("status") or "ok"), error=str(run_result.get("error") or "")
    )
    row.update(
        answer=str(run_result.get("answer") or ""), tool_calls=run_result.get("tool_calls") or []
    )
    return {**row, "model": model, "judge_model": judge_model}


def _load_rows(p: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    return {
        (str(r["arm"]), str(r["question_id"]), int(r["repeat"])): r for r in stand.read_jsonl(p)
    }


def _save_rows(p: Path, rows: dict[tuple[str, str, int], dict[str, Any]]) -> None:
    tmp = p.with_suffix(".jsonl.tmp")
    stand.write_text(
        tmp, "".join(json.dumps(rows[k], ensure_ascii=False) + "\n" for k in sorted(rows))
    )
    tmp.replace(p)


def execute_arm(
    *,
    arm: str,
    run_dir: Path = DEFAULT_RUN_DIR,
    skills_dir: Path | None = None,
    tasks_path: Path = TUNING_TASKS_PATH,
    stories: list[str] | None = None,
    repeats: int = 3,
    workers: int = 4,
    model: str = DEFAULT_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    timeout_s: int = 180,
    port: int = 4677,
    force: bool = False,
    task_runner: TaskRunner | None = None,
    llm_caller: judge.LlmCaller | None = None,
    skills_preparer: SkillsPreparer | None = None,
    log_mlflow: bool = False,
    mlflow_uri: str | None = None,
    mlflow_experiment_id: str | None = None,
    mlflow_experiment: str | None = None,
) -> dict[str, Any]:
    if not (tasks := load_tasks(tasks_path, stories)):
        raise ValueError("No tasks selected to run.")
    if log_mlflow:
        tracking.configure_tracing(tracking_uri=mlflow_uri, experiment_id=mlflow_experiment_id)
    st, allowed, s2s = (skills_preparer or prepare_arm_skills)(skills_dir, port)
    runner, arm_dir = task_runner or stand.run_opencode_task, run_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    runs_path = arm_dir / "runs.jsonl"
    existing = _load_rows(runs_path)
    pending = [
        (t, rep)
        for t in tasks
        for rep in range(1, repeats + 1)
        if force or (existing.get((arm, str(t["question_id"]), rep)) or {}).get("status") != "ok"
    ]
    skipped, lock, executed = len(tasks) * repeats - len(pending), threading.Lock(), 0

    def _one(it: tuple[dict[str, Any], int]) -> dict[str, Any]:
        t, rep = it
        with tracking.traced_span(
            "run_and_score_task",
            span_type="CHAIN",
            attributes={"arm": arm, "question_id": str(t["question_id"]), "repeat": rep},
        ) as span:
            span.set_inputs(
                {
                    "arm": arm,
                    "question_id": str(t["question_id"]),
                    "story": str(t.get("story") or ""),
                    "repeat": rep,
                    "question_ru": str(t["question_ru"]),
                    "allowed_skills": list(allowed),
                }
            )
            res = runner(
                base_url=str(st["url"]),
                password=str(st["password"]),
                model=model,
                prompt=str(t["question_ru"]),
                allowed_skills=list(allowed),
                timeout_s=timeout_s,
            )
            row = build_scored_row(arm, t, rep, res, allowed, s2s, model, judge_model, llm_caller)
            span.set_outputs(
                {
                    "correct": row.get("correct"),
                    "judge_mode": row.get("judge_mode"),
                    "error_category": row.get("error_category"),
                    "tokens": row.get("tokens"),
                    "duration_ms": row.get("duration_ms"),
                }
            )
            return row

    if pending:
        nw = max(1, min(workers, len(pending)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=nw) as pool:
            futs = [pool.submit(contextvars.copy_context().run, _one, it) for it in pending]
            for fut in concurrent.futures.as_completed(futs):
                row = fut.result()
                with lock:
                    existing[(str(row["arm"]), str(row["question_id"]), int(row["repeat"]))] = row
                    executed += 1
                    with runs_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    _save_rows(runs_path, existing)
    sdir_s = str(skills_dir.resolve()) if skills_dir else None
    meta: dict[str, Any] = {"arm": arm, "skills_dir": sdir_s, "allowed_skills": allowed}
    meta.update(skill_to_story=s2s, model=model, judge_model=judge_model, repeats=repeats)
    meta.update(n_tasks=len(tasks), n_rows=len(existing), executed=executed, skipped=skipped)
    stand.write_json(arm_dir / "arm_meta.json", meta)
    if log_mlflow:
        tracking.flush_traces()
        rid = tracking.log_arm_run(
            arm=arm,
            rows=list(existing.values()),
            meta=meta,
            arm_dir=arm_dir,
            skills_dir=skills_dir,
            tracking_uri=mlflow_uri,
            experiment_id=mlflow_experiment_id,
            experiment_name=mlflow_experiment,
        )
        if rid:
            meta["mlflow_run_id"] = rid
    return meta


def rescore_run_dir(
    *,
    run_dir: Path,
    arm: str | None = None,
    tasks_path: Path = TUNING_TASKS_PATH,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    skills_dir: Path | None = None,
    llm_caller: judge.LlmCaller | None = None,
) -> dict[str, int]:
    tmap = {str(t["question_id"]): t for t in load_tasks(tasks_path)}
    dirs = (
        [run_dir / arm]
        if arm
        else [p for p in sorted(run_dir.iterdir()) if p.is_dir() and (p / "runs.jsonl").exists()]
    )
    counts: dict[str, int] = {}
    for ad in dirs:
        if not (rp := ad / "runs.jsonl").exists():
            continue
        meta = stand.read_json(ad / "arm_meta.json", {})
        s2s = dict(meta.get("skill_to_story") or {})
        allowed = list(meta.get("allowed_skills") or [])
        if skills_dir is not None:
            disc, extra = discover_arm_skills(skills_dir)
            s2s.update(extra)
            allowed = allowed or sorted(n for n, _ in disc)
        upd: dict[tuple[str, str, int], dict[str, Any]] = {}
        for k, row in _load_rows(rp).items():
            if (task := tmap.get(str(row["question_id"]))) is None:
                upd[k] = row
                continue
            pt, ct = row.get("prompt_tokens") or 0, row.get("cached_tokens") or 0
            tk = {
                "prompt": pt,
                "cached": ct,
                "output": row.get("completion_tokens") or 0,
                "total": row.get("tokens") or 0,
            }
            sk_ld = list(row.get("raw_loaded_skills") or row.get("loaded_skills") or [])
            res = {"status": row.get("status", "ok"), "error": row.get("error", ""), "tokens": tk}
            res.update(answer=row.get("answer", ""), duration_ms=row.get("duration_ms"))
            res.update(tool_calls=row.get("tool_calls") or [], skills_loaded=sk_ld)
            a, r_n = str(row.get("arm") or ad.name), int(row.get("repeat", 1))
            al = list(row.get("allowed_skills") or allowed)
            m = str(row.get("model") or meta.get("model") or DEFAULT_MODEL)
            upd[k] = build_scored_row(a, task, r_n, res, al, s2s, m, judge_model, llm_caller)
        _save_rows(rp, upd)
        counts[ad.name] = len(upd)
    return counts


def compare_run_dir(
    *,
    run_dir: Path,
    ref_arm: str = "baseline",
    cand_arm: str = "skillfactory",
    no_skills_arm: str = "no_skills",
    sessions_json: Path | None = None,
    out_json: Path | None = None,
    out_md: Path | None = None,
    n_boot: int = 10_000,
    seed: int = 42,
    log_mlflow: bool = False,
    mlflow_uri: str | None = None,
    mlflow_experiment_id: str | None = None,
    mlflow_experiment: str | None = None,
) -> dict[str, Any]:
    recs, sess = evaluate.load_run_directory(run_dir)
    if sessions_json and isinstance(rs := stand.read_json(sessions_json), list):
        sess[cand_arm] = [evaluate.SessionRecord.from_dict(x) for x in rs if isinstance(x, dict)]
    rep = evaluate.evaluate_experiment(recs, sess, ref_arm, cand_arm, no_skills_arm, n_boot, seed)
    jp, mp = out_json or run_dir / "metrics.json", out_md or run_dir / "summary.md"
    stand.write_json(jp, rep)
    stand.write_text(mp, evaluate.render_markdown_report(rep))
    if log_mlflow:
        tracking.log_comparison_run(
            report=rep,
            ref_arm=ref_arm,
            cand_arm=cand_arm,
            out_json=jp,
            out_md=mp,
            figures_dir=HERE / "figures",
            judge_validation_path=HERE / "results" / "judge_validation.json",
            tracking_uri=mlflow_uri,
            experiment_id=mlflow_experiment_id,
            experiment_name=mlflow_experiment,
        )
    return rep


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stage 2 orchestrator (run-arm, rescore, compare).")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr, ps, pc = sub.add_parser("run-arm"), sub.add_parser("rescore"), sub.add_parser("compare")
    for sp in (pr, ps, pc):
        sp.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    for sp in (pr, ps):
        sp.add_argument("--tasks", type=Path, default=TUNING_TASKS_PATH, dest="tasks_path")
        sp.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
        sp.add_argument("--skills-dir", type=Path, default=None)
    pr.add_argument("--arm", required=True)
    pr.add_argument("--stories", nargs="*", default=None)
    pr.add_argument("--repeats", type=int, default=3)
    pr.add_argument("--workers", type=int, default=4)
    pr.add_argument("--model", default=DEFAULT_MODEL)
    pr.add_argument("--timeout", type=int, default=180, dest="timeout_s")
    pr.add_argument("--port", type=int, default=4677)
    pr.add_argument("--force", action="store_true", default=False)
    ps.add_argument("--arm", default=None)
    pc.add_argument("--ref-arm", default="baseline")
    pc.add_argument("--cand-arm", default="skillfactory")
    pc.add_argument("--no-skills-arm", default="no_skills")
    pc.add_argument("--sessions-json", type=Path, default=None)
    pc.add_argument("--out-json", type=Path, default=None)
    pc.add_argument("--out-md", type=Path, default=None)
    pc.add_argument("--n-boot", type=int, default=10_000)
    pc.add_argument("--seed", type=int, default=42)
    for sp in (pr, pc):
        sp.add_argument("--no-mlflow", action="store_false", dest="log_mlflow", default=True)
        sp.add_argument("--mlflow-uri", default=None)
        sp.add_argument("--mlflow-experiment-id", default=None)
        sp.add_argument("--mlflow-experiment", default=None)
    kw = vars(p.parse_args(argv))
    cmd = kw.pop("cmd")
    if cmd == "run-arm":
        print(json.dumps(execute_arm(**kw), ensure_ascii=False, indent=2))
    elif cmd == "rescore":
        print(json.dumps(rescore_run_dir(**kw), ensure_ascii=False, indent=2))
    else:
        print(evaluate.render_markdown_report(compare_run_dir(**kw)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
