from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import re
import statistics
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from experiments import evaluate, stand

HERE = Path(__file__).resolve().parent
DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"
DEFAULT_EXPERIMENT_ID = "1"
DEFAULT_EXPERIMENT = "skillfactory-stage2"
DEFAULT_RUN_DIR = HERE / "out" / "runs_v3"
DEFAULT_RESULTS_DIR = HERE / "results"
DEFAULT_FIGURES_DIR = HERE / "figures"
DEFAULT_TASKS_PATH = HERE / "data" / "tuning_tasks.jsonl"
SECRET_KEYS = frozenset({"password", "api_key", "token", "secret", "credentials", "authorization"})
_LOCAL_PATH_RE = re.compile(r"/Users/[^/\s\"']+/Work/mcpverse")
_LOCAL_REPO_RE = re.compile(r"/Users/[^/\s\"']+/ITMO/MLSD")
_TRACING_ACTIVE = False

ARM_SPECS: dict[str, dict[str, Any]] = {
    "no_skills": {
        "run_name": "01-no-skills",
        "label": "Без навыков (нижняя планка)",
        "has_skills": False,
        "has_live_verification": False,
        "has_methodologist_dialog": False,
        "guardrails_passed": False,
        "note": (
            "Нижняя планка без навыков. Точность 67,8% (59/87), во всех трёх повторах "
            "решено 62,1% задач. Не проходит защитный порог отказов (86,4% по задачам при "
            "пороге 90%, включая 67% на задачах нет доступа). Медиана 260 тыс. токенов, "
            "6 шагов, p95 времени ответа 118,8 с, 38 ошибок."
        ),
    },
    "baseline_v2": {
        "run_name": "02-single-call-baseline",
        "label": "Бейзлайн (один вызов)",
        "has_skills": True,
        "has_live_verification": False,
        "has_methodologist_dialog": False,
        "guardrails_passed": True,
        "note": (
            "Бейзлайн пишет SKILL.md за один вызов модели по исходному описанию задачи и "
            "окружения. Точность 70,1% (61/87), отказы 90,9% (20/22), медиана 280 тыс. "
            "токенов, 5 шагов. Прирост к работе без навыков (+2,3 п.п., 90% интервал от "
            "-2,6 до +8,3 п.п.) статистически неотличим от нуля."
        ),
    },
    "fixed_pipeline": {
        "run_name": "03-fixed-pipeline",
        "label": "Фиксированный конвейер (без агента)",
        "has_skills": True,
        "has_live_verification": True,
        "has_methodologist_dialog": False,
        "guardrails_passed": True,
        "note": (
            "Проверка без агента и диалога. Берёт черновик бейзлайна, строит 5 сценариев, "
            "прогоняет их на стенде и один раз правит навык по трассам (10 запусков за "
            "4-13 минут). Отказы 90,9% (100% на нет данных), медиана токенов 182 тыс., "
            "3 шага, p95 76,7 с, но точность упала до 62,1% из-за просадки на закупках (56%)."
        ),
    },
    "baseline_v2_notes": {
        "run_name": "04-baseline-with-business-notes",
        "label": "Бейзлайн + бизнес-правила (контроль 2 на 2)",
        "has_skills": True,
        "has_live_verification": False,
        "has_methodologist_dialog": True,
        "guardrails_passed": True,
        "note": (
            "Контрольная абляция 2 на 2. Одношаговый бейзлайн заранее получил те же "
            "нетехнические бизнес-правила методолога без разведки данных и проверок. "
            "Точность выросла до 98,9% (86/87), отказы 90,9% (20/22), но без разведки "
            "схемы медиана осталась высокой (267 тыс. токенов и 6 шагов на прогон)."
        ),
    },
    "skillfactory": {
        "run_name": "05-skillfactory-agent",
        "label": "Агент SkillFactory",
        "has_skills": True,
        "has_live_verification": True,
        "has_methodologist_dialog": True,
        "guardrails_passed": False,
        "note": (
            "Агент SkillFactory сам разведывает данные, выявляет скрытые бизнес-правила в "
            "диалоге с нетехническим методологом и проверяет корзину на стенде (0 "
            "захардкоженных ответов, 0% вызовов чужого навыка на общем сервисе Excel). "
            "Точность 98,9% (86/87, +28,7 п.п. к бейзлайну, 90% интервал от +2,2 до +57,1), "
            "медиана 178 тыс. токенов (на 33% меньше, чем у бейзлайна с правилами) и 4 шага. "
            "Отказы 86,4% (19/22, ниже порога 90% -> ветвь 1, три ошибки на T_DUMP_R1, "
            "T_WIKI_NA1 и T_OOD_02)."
        ),
    },
}

EXPERIMENT_NOTE = (
    "# SkillFactory. Этап 2, настройка и сравнение 5 конфигураций (2 на 2)\n\n"
    "Набор настройки включает 6 историй и 51 задачу (29 с эталоном и 22 отказа всех трёх "
    "категорий, включая 12 нет данных, 6 нет доступа и 4 вне домена; нестабильную задачу "
    "Q225 на boc.cn отсеяли на этапе EDA). Всего провели 765 живых прогонов (51 задача "
    "по 3 повтора в 5 конфигурациях) с 0 сетевых сбоев.\n\n"
    "Ассистент работает на модели `glm-5.3-flash` в изоляции через 11 MCP-серверов, "
    "причём две истории (ведомость и закупки) делят сервис Excel (0% ложных вызовов "
    "чужого навыка). Усиленный судья другого разработчика `deepseek-v4.1-flash` прошёл "
    "проверку на 51 испорченной копии с 0% ложных срабатываний отдельно от парсера (0/51) "
    "и по всему каскаду (0/51), плюс 4/4 тестов инвариантности.\n\n"
    "Абляция 2 на 2 разводит два эффекта. Без навыков точность 67,8%, бейзлайн 70,1%, "
    "фиксированный конвейер без диалога 62,1% (экономит шаги, но ошибается без бизнес-правил). "
    "Одношаговый бейзлайн с готовыми нетехническими правилами достигает 98,9%, но тратит "
    "267 тыс. токенов и 6 шагов. SkillFactory сам выявляет правила в диалоге, даёт те же "
    "98,9% (+28,7 п.п. к бейзлайну, 90% интервал от +2,2 до +57,1 п.п., 0 захардкоженных "
    "ответов) и снижает медиану до 178 тыс. токенов (-33% к бейзлайну с правилами, -25% "
    "на всех 29 общих задачах). При этом доля отказов 86,4% (19/22) не прошла порог 90%, "
    "поэтому честно сработала ветвь 1 (разбор трасс до пилота).\n\n"
    "Дополнительно собрана поведенческая матрица режимов SkillFactory (CREATE, EXTEND, "
    "REUSE, near-miss и все 3 причины BLOCKED). Девять пилотных историй (58 задач с "
    "эталоном и 30 отказов) не использовались и остаются отложенным тестом."
)


class _NoOpSpan:
    def set_inputs(self, inputs: Any) -> None:
        pass

    def set_outputs(self, outputs: Any) -> None:
        pass

    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        pass


_NOOP_SPAN = _NoOpSpan()


def default_tracking_uri() -> str:
    env_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    return env_uri or DEFAULT_TRACKING_URI


def default_experiment_id() -> str:
    env_id = os.environ.get("MLFLOW_EXPERIMENT_ID", "").strip()
    return env_id or DEFAULT_EXPERIMENT_ID


def _import_mlflow() -> Any | None:
    try:
        import mlflow

        return mlflow
    except ImportError:
        return None


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: "[REDACTED]" if str(k).casefold() in SECRET_KEYS else _redact(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


def _redact_span(span: Any) -> None:
    if span.inputs is not None:
        span.set_inputs(_redact(span.inputs))
    if span.outputs is not None:
        span.set_outputs(_redact(span.outputs))


def _select_experiment(
    mlflow: Any, experiment_id: str | None = None, experiment_name: str | None = None
) -> str:
    if experiment_name:
        exp = mlflow.set_experiment(experiment_name=experiment_name)
    else:
        exp = mlflow.set_experiment(experiment_id=str(experiment_id or default_experiment_id()))
    return str(exp.experiment_id)


def configure_tracing(
    *,
    tracking_uri: str | None = None,
    experiment_id: str | None = None,
) -> bool:
    global _TRACING_ACTIVE
    mlflow = _import_mlflow()
    if mlflow is None:
        return False
    mlflow.set_tracking_uri(tracking_uri or default_tracking_uri())
    _select_experiment(mlflow, experiment_id=experiment_id)
    mlflow.tracing.configure(span_processors=[_redact_span])
    _TRACING_ACTIVE = True
    return True


def disable_tracing() -> None:
    global _TRACING_ACTIVE
    _TRACING_ACTIVE = False


@contextlib.contextmanager
def traced_span(
    name: str,
    *,
    span_type: str = "CHAIN",
    attributes: dict[str, Any] | None = None,
) -> Iterator[Any]:
    if not _TRACING_ACTIVE or (mlflow := _import_mlflow()) is None:
        yield _NOOP_SPAN
        return
    with mlflow.start_span(name=name, span_type=span_type, attributes=attributes) as span:
        yield span


def update_trace(
    *,
    tags: dict[str, str] | None = None,
    metadata: dict[str, str] | None = None,
    session_id: str | None = None,
) -> None:
    if not _TRACING_ACTIVE or (mlflow := _import_mlflow()) is None:
        return
    mlflow.update_current_trace(tags=tags, metadata=metadata, session_id=session_id)


def flush_traces() -> None:
    if not _TRACING_ACTIVE or (mlflow := _import_mlflow()) is None:
        return
    mlflow.flush_trace_async_logging()


def get_last_trace_id() -> str | None:
    if not _TRACING_ACTIVE or (mlflow := _import_mlflow()) is None:
        return None
    tid = mlflow.get_last_active_trace_id()
    return str(tid) if tid else None


def summarize_arm_metrics(
    rows: list[dict[str, Any]],
    excluded_qids: set[str] | None = None,
) -> dict[str, float]:
    excl = excluded_qids or set()
    ok = [r for r in rows if str(r.get("question_id")) not in excl]
    if not ok:
        return {}
    recs = [evaluate.RunRecord.from_dict(r) for r in rows]
    acc = evaluate.compute_arm_accuracy(recs, excluded_qids=excl)
    ref_g = evaluate.evaluate_refusal_guardrail(recs, excluded_qids=excl)
    ref = [r for r in ok if r.get("task_type") == "refusal"]

    toks = [float(r.get("tokens") or 0) for r in ok]
    steps = [float(len(r.get("tool_calls") or [])) for r in ok]
    mcp = [
        float(
            sum(
                1
                for tc in (r.get("tool_calls") or [])
                if (tc.get("name") if isinstance(tc, dict) else tc) != "skill"
            )
        )
        for r in ok
    ]
    lats = sorted(float(r.get("duration_ms") or 0) / 1000.0 for r in ok)
    p95 = lats[int(0.95 * (len(lats) - 1))]
    own = sum(1 for r in ok if r.get("story") in (r.get("loaded_skills") or [])) / len(ok)
    foreign = sum(
        1 for r in ok if any(s != r.get("story") for s in (r.get("loaded_skills") or []))
    ) / len(ok)
    svc_err = sum(1 for r in rows if r.get("service_error"))
    sub_err = sum(
        1 for r in rows if r.get("error_category") and r.get("error_category") != "service_error"
    )

    metrics: dict[str, float] = {
        "answer_acc": float(acc["overall_accuracy"]),
        "pass_3_of_3": float(acc["pass_all_3"]),
        "refusal_task_rate": float(ref_g["refusal_accuracy"]) if ref_g["n_tasks"] else 0.0,
        "refusal_run_rate": (sum(bool(r.get("correct")) for r in ref) / len(ref)) if ref else 0.0,
        "own_skill_rate": own,
        "foreign_skill_rate": foreign,
        "med_tokens": float(statistics.median(toks)),
        "mean_tokens": float(statistics.mean(toks)),
        "med_steps": float(statistics.median(steps)),
        "mean_mcp_steps": float(statistics.mean(mcp)),
        "med_latency_s": float(statistics.median(lats)),
        "p95_latency_s": float(p95),
        "substantive_errors": float(sub_err),
        "service_errors": float(svc_err),
    }

    by_story: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ok:
        if r.get("story"):
            by_story[str(r["story"])].append(r)
    for story, srows in by_story.items():
        if story in acc["per_story"]:
            metrics[f"story.{story}.acc"] = float(acc["per_story"][story]["accuracy"])
        metrics[f"story.{story}.med_tokens"] = float(
            statistics.median(float(r.get("tokens") or 0) for r in srows)
        )
        metrics[f"story.{story}.med_steps"] = float(
            statistics.median(float(len(r.get("tool_calls") or [])) for r in srows)
        )
    return metrics


def _delete_existing_synced(mlflow: Any, exp_id: str, run_key: str) -> None:
    client = mlflow.tracking.MlflowClient(tracking_uri=mlflow.get_tracking_uri())
    hits = client.search_runs(
        experiment_ids=[exp_id],
        filter_string=f"tags.`stage2.run_key` = '{run_key}'",
    )
    for hit in hits:
        client.delete_run(hit.info.run_id)


def log_arm_run(
    *,
    arm: str,
    rows: list[dict[str, Any]],
    meta: dict[str, Any],
    arm_dir: Path | None = None,
    skills_dir: Path | None = None,
    excluded_qids: set[str] | None = None,
    tracking_uri: str | None = None,
    experiment_id: str | None = None,
    experiment_name: str | None = None,
    run_key: str | None = None,
) -> str | None:
    mlflow = _import_mlflow()
    if mlflow is None:
        return None
    mlflow.set_tracking_uri(tracking_uri or default_tracking_uri())
    exp_id = _select_experiment(
        mlflow, experiment_id=experiment_id, experiment_name=experiment_name
    )
    if run_key:
        _delete_existing_synced(mlflow, exp_id, run_key)
    metrics = summarize_arm_metrics(rows, excluded_qids=excluded_qids)
    allowed = meta.get("allowed_skills") or []
    params = {
        "run_kind": "arm",
        "arm": arm,
        "model": str(meta.get("model") or ""),
        "judge_model": str(meta.get("judge_model") or ""),
        "repeats": str(meta.get("repeats") or 3),
        "n_tasks": str(meta.get("n_tasks") or 0),
        "n_rows": str(len(rows)),
        "skills_count": str(len(allowed)),
        "allowed_skills": ",".join(str(s) for s in allowed),
    }
    tags = {"stage2.run_key": run_key} if run_key else None
    with mlflow.start_run(run_name=f"arm-{arm}", tags=tags) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: round(v, 6) for k, v in metrics.items()})
        if arm_dir is not None:
            for fname in ("arm_meta.json", "runs.jsonl"):
                if (fp := arm_dir / fname).is_file():
                    mlflow.log_artifact(str(fp), artifact_path="arm")
        if skills_dir is not None and skills_dir.is_dir():
            for md in sorted(skills_dir.glob("*/SKILL.md")):
                mlflow.log_artifact(str(md), artifact_path=f"skills/{md.parent.name}")
        return str(run.info.run_id)


def log_comparison_run(
    *,
    report: dict[str, Any],
    ref_arm: str,
    cand_arm: str,
    out_json: Path | None = None,
    out_md: Path | None = None,
    figures_dir: Path | None = None,
    judge_validation_path: Path | None = None,
    tracking_uri: str | None = None,
    experiment_id: str | None = None,
    experiment_name: str | None = None,
    run_key: str | None = None,
) -> str | None:
    mlflow = _import_mlflow()
    if mlflow is None:
        return None
    mlflow.set_tracking_uri(tracking_uri or default_tracking_uri())
    exp_id = _select_experiment(
        mlflow, experiment_id=experiment_id, experiment_name=experiment_name
    )
    if run_key:
        _delete_existing_synced(mlflow, exp_id, run_key)
    cmp_key = f"{cand_arm}_vs_{ref_arm}"
    comp = (report.get("comparisons") or {}).get(cmp_key) or {}
    boot = comp.get("bootstrap") or {}
    eff = comp.get("efficiency_guardrail") or {}
    ref_g = comp.get("refusal_guardrail") or {}
    fgn = comp.get("foreign_skill_loss") or {}
    dec = report.get("decision") or {}

    metrics: dict[str, float] = {
        "lift": float(boot.get("lift") or 0.0),
        "ci_low": float(boot.get("ci_low") or 0.0),
        "ci_high": float(boot.get("ci_high") or 0.0),
        "inter_story_std": float(boot.get("inter_story_std") or 0.0),
        "refusal_rate": float(ref_g.get("refusal_accuracy") or 0.0),
        "max_lost_refusals": float(ref_g.get("max_lost_in_category") or 0.0),
        "foreign_skill_losses": float(fgn.get("count") or 0.0),
        "decision_branch": float(dec.get("branch") or 0),
    }
    if eff.get("duration_ratio") is not None:
        metrics["duration_ratio"] = float(eff["duration_ratio"])
    if eff.get("token_ratio") is not None:
        metrics["token_ratio"] = float(eff["token_ratio"])
    if (
        judge_validation_path
        and isinstance(jv := stand.read_json(judge_validation_path), dict)
        and jv.get("false_positive_rate") is not None
    ):
        metrics["judge_fp_rate"] = float(jv["false_positive_rate"])

    params = {
        "run_kind": "comparison",
        "ref_arm": ref_arm,
        "cand_arm": cand_arm,
        "decision": str(dec.get("decision") or ""),
        "excluded_qids": ",".join(
            str(q) for q in (report.get("excluded_service_error_tasks") or [])
        ),
    }
    tags = {"stage2.run_key": run_key} if run_key else None
    with mlflow.start_run(run_name=f"compare-{cand_arm}-vs-{ref_arm}", tags=tags) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: round(v, 6) for k, v in metrics.items()})
        for fp, ap in (
            (out_json, "reports"),
            (out_md, "reports"),
            (judge_validation_path, "reports"),
        ):
            if fp is not None and fp.is_file():
                mlflow.log_artifact(str(fp), artifact_path=ap)
        if figures_dir is not None and figures_dir.is_dir():
            for png in sorted(figures_dir.glob("*.png")):
                mlflow.log_artifact(str(png), artifact_path="figures")
        return str(run.info.run_id)


def sync_run_dir(
    *,
    run_dir: Path = DEFAULT_RUN_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    tracking_uri: str | None = None,
    experiment_id: str | None = None,
    experiment_name: str | None = None,
) -> dict[str, str]:
    arm_dirs = [p for p in sorted(run_dir.iterdir()) if p.is_dir() and (p / "runs.jsonl").exists()]
    rows_by_arm = {ad.name: stand.read_jsonl(ad / "runs.jsonl") for ad in arm_dirs}
    excl = {
        str(r["question_id"])
        for rs in rows_by_arm.values()
        for r in rs
        if r.get("service_error") and r.get("question_id")
    }
    logged: dict[str, str] = {}
    for ad in arm_dirs:
        meta = stand.read_json(ad / "arm_meta.json", {})
        sdir = results_dir / "skills" / ad.name
        rid = log_arm_run(
            arm=ad.name,
            rows=rows_by_arm[ad.name],
            meta=meta if isinstance(meta, dict) else {},
            arm_dir=ad,
            skills_dir=sdir if sdir.is_dir() else None,
            excluded_qids=excl,
            tracking_uri=tracking_uri,
            experiment_id=experiment_id,
            experiment_name=experiment_name,
            run_key=f"sync:arm:{ad.name}",
        )
        if rid:
            logged[ad.name] = rid

    jv_path = results_dir / "judge_validation.json"
    for ref_arm, mfile, sfile in (
        ("baseline_v2", "metrics.json", "summary.md"),
        ("fixed_pipeline", "metrics_vs_fixed_pipeline.json", "summary_vs_fixed_pipeline.md"),
    ):
        mp = results_dir / mfile
        if isinstance(rep := stand.read_json(mp), dict):
            rid = log_comparison_run(
                report=rep,
                ref_arm=ref_arm,
                cand_arm="skillfactory",
                out_json=mp,
                out_md=results_dir / sfile,
                figures_dir=figures_dir,
                judge_validation_path=jv_path if jv_path.is_file() else None,
                tracking_uri=tracking_uri,
                experiment_id=experiment_id,
                experiment_name=experiment_name,
                run_key=f"sync:compare:skillfactory:{ref_arm}",
            )
            if rid:
                logged[f"compare_vs_{ref_arm}"] = rid
    return logged


def _sanitize_text(text: str) -> str:
    return _LOCAL_REPO_RE.sub("<REPO_ROOT>", _LOCAL_PATH_RE.sub("<MCPVERSE_ROOT>", text))


def _arm_metrics_from_summary(arm_data: dict[str, Any]) -> dict[str, float]:
    sub_err = sum(
        int(v) for k, v in (arm_data.get("error_taxonomy") or {}).items() if k != "service_error"
    )
    metrics: dict[str, float] = {
        "answer_acc": float(arm_data.get("answer_acc") or 0.0),
        "pass_3_of_3": float(arm_data.get("pass_3_of_3") or 0.0),
        "refusal_task_rate": float(arm_data.get("refusal_task_rate") or 0.0),
        "refusal_run_rate": float(arm_data.get("refusal_run_rate") or 0.0),
        "own_skill_rate": float(arm_data.get("own_skill_rate") or 0.0),
        "foreign_skill_rate": float(arm_data.get("foreign_skill_rate") or 0.0),
        "med_tokens": float(arm_data.get("med_tokens") or 0.0),
        "mean_tokens": float(arm_data.get("mean_tokens") or 0.0),
        "med_steps": float(arm_data.get("med_steps") or 0.0),
        "mean_mcp_steps": float(arm_data.get("mean_mcp_steps") or 0.0),
        "med_latency_s": float(arm_data.get("med_latency_s") or 0.0),
        "p95_latency_s": float(arm_data.get("p95_latency_s") or 0.0),
        "substantive_errors": float(sub_err),
        "service_errors": float(arm_data.get("service_errors") or 0),
    }
    for story, sd in (arm_data.get("per_story") or {}).items():
        metrics[f"story.{story}.acc"] = float(sd.get("answer_acc") or 0.0)
        metrics[f"story.{story}.med_tokens"] = float(sd.get("med_tokens") or 0.0)
        metrics[f"story.{story}.med_steps"] = float(sd.get("med_steps") or 0.0)
    return metrics


def _build_tasks_dataset(mlflow: Any, tasks_path: Path) -> Any | None:
    if not tasks_path.is_file():
        return None
    import pandas as pd

    rows = stand.read_jsonl(tasks_path)
    cols = [
        "question_id",
        "story",
        "task_type",
        "match_mode",
        "short_reference",
        "reference_answer",
    ]
    df = pd.DataFrame([{c: str(r.get(c, "")) for c in cols} for r in rows])
    return mlflow.data.from_pandas(
        df,
        name="stage2-tuning-tasks",
        targets="reference_answer",
    )


def _sanitized_eval_table(rows: list[dict[str, Any]]) -> Any:
    import pandas as pd

    out = []
    for r in rows:
        out.append(
            {
                "question_id": str(r.get("question_id") or ""),
                "story": str(r.get("story") or ""),
                "task_type": str(r.get("task_type") or ""),
                "repeat": int(r.get("repeat") or 0),
                "correct": bool(r.get("correct", False)),
                "refused": bool(r.get("refused", False)),
                "judge_mode": str(r.get("judge_mode") or ""),
                "error_category": str(r.get("error_category") or ""),
                "tokens": int(r.get("tokens") or 0),
                "duration_ms": int(r.get("duration_ms") or 0),
                "n_tools": len(r.get("tool_calls") or []),
                "loaded_skills": ",".join(str(s) for s in (r.get("loaded_skills") or [])),
                "judge_reason": _sanitize_text(str(r.get("judge_reason") or ""))[:240],
            }
        )
    return pd.DataFrame(out)


def _run_showcase_traces(
    mlflow: Any,
    *,
    run_dir: Path,
    tasks_path: Path,
    tracking_uri: str,
    exp_id: str,
) -> list[dict[str, Any]]:
    from mlflow.entities import AssessmentSource, AssessmentSourceType

    from experiments import judge

    if not run_dir.is_dir() or not tasks_path.is_file():
        return []
    configure_tracing(tracking_uri=tracking_uri, experiment_id=exp_id)
    tmap = {str(t["question_id"]): t for t in stand.read_jsonl(tasks_path)}
    curated = [
        ("baseline_v2", "T_CHINOOK_05", 1, "baseline_hidden_rule_trap"),
        ("skillfactory", "T_CHINOOK_05", 1, "agent_hidden_rule_solved"),
        ("skillfactory", "T_ADM_02", 1, "agent_excel_scale_rule_solved"),
        ("skillfactory", "Q160", 1, "agent_web_llm_judge"),
        ("skillfactory", "T_DUMP_R1", 1, "agent_sql_dump_refusal_judge"),
        ("fixed_pipeline", "T_WIKI_R2", 2, "pipeline_capped_search_refusal"),
        ("skillfactory", "T_WIKI_R2", 1, "agent_uncapped_search_timeout"),
    ]
    rows_cache: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    recorded: list[dict[str, Any]] = []
    for arm, qid, rep, case_tag in curated:
        if arm not in rows_cache:
            rp = run_dir / arm / "runs.jsonl"
            rows_cache[arm] = (
                {(str(r["question_id"]), int(r["repeat"])): r for r in stand.read_jsonl(rp)}
                if rp.is_file()
                else {}
            )
        task = tmap.get(qid)
        row = rows_cache[arm].get((qid, rep))
        if not task or not row:
            continue
        spec = ARM_SPECS[arm]
        run_result = {
            "status": row.get("status", "ok"),
            "error": _sanitize_text(str(row.get("error") or "")),
            "answer": _sanitize_text(str(row.get("answer") or "")),
            "tool_calls": [
                {
                    "name": tc.get("name"),
                    "status": tc.get("status"),
                    "error": _sanitize_text(str(tc.get("error") or ""))
                    if tc.get("error")
                    else None,
                }
                for tc in (row.get("tool_calls") or [])
                if isinstance(tc, dict)
            ],
            "skills_loaded": row.get("raw_loaded_skills") or [],
        }
        sc = judge.score_task_run(task, run_result, judge_model=judge.DEFAULT_JUDGE_MODEL)
        tid = get_last_trace_id()
        if not tid:
            continue
        flush_traces()
        client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
        client.set_trace_tag(tid, "stage2.showcase_case", case_tag)
        client.set_trace_tag(tid, "stage2.configuration", spec["run_name"])
        is_llm = sc.get("judge_mode") in ("llm_judge", "refusal_judge")
        src = AssessmentSource(
            source_type=AssessmentSourceType.LLM_JUDGE if is_llm else AssessmentSourceType.CODE,
            source_id=judge.DEFAULT_JUDGE_MODEL if is_llm else "deterministic_matcher",
        )
        mlflow.log_feedback(
            trace_id=tid,
            name="correctness",
            value=bool(sc.get("correct", False)),
            source=src,
            rationale=_sanitize_text(str(sc.get("judge_reason") or "")),
            metadata={
                "judge_mode": str(sc.get("judge_mode") or ""),
                "configuration": spec["run_name"],
            },
        )
        mlflow.log_expectation(
            trace_id=tid,
            name="expected_answer",
            value=str(task.get("reference_answer") or ""),
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="benchmark_gold"
            ),
        )
        recorded.append(
            {
                "trace_id": tid,
                "case": case_tag,
                "configuration": spec["run_name"],
                "question_id": qid,
                "correct": bool(sc.get("correct", False)),
                "judge_mode": sc.get("judge_mode"),
            }
        )
    flush_traces()
    return recorded


def log_showcase_experiment(
    *,
    run_dir: Path = DEFAULT_RUN_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    tasks_path: Path = DEFAULT_TASKS_PATH,
    tracking_uri: str | None = None,
    experiment_id: str | None = None,
    experiment_name: str | None = None,
    clean_existing: bool = True,
    with_traces: bool = False,
) -> dict[str, Any]:
    mlflow = _import_mlflow()
    if mlflow is None:
        return {}
    import pandas as pd

    uri = tracking_uri or default_tracking_uri()
    mlflow.set_tracking_uri(uri)
    exp_id = _select_experiment(
        mlflow, experiment_id=experiment_id, experiment_name=experiment_name
    )
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    client.set_experiment_tag(exp_id, "mlflow.note.content", EXPERIMENT_NOTE)
    client.set_experiment_tag(exp_id, "stage2.project", "SkillFactory")

    if clean_existing:
        for old in client.search_runs(experiment_ids=[exp_id]):
            client.delete_run(old.info.run_id)

    arm_sum = stand.read_json(results_dir / "arm_summary.json", {})
    m_base = stand.read_json(results_dir / "metrics.json", {})
    m_fp = stand.read_json(results_dir / "metrics_vs_fixed_pipeline.json", {})
    m_bn_path = results_dir / "metrics_vs_baseline_notes.json"
    m_bn = stand.read_json(m_bn_path, {}) if m_bn_path.is_file() else {}
    jv_path = results_dir / "judge_validation.json"
    jv = stand.read_json(jv_path, {}) if jv_path.is_file() else {}
    bo_path = results_dir / "behavioral_outcomes.json"
    bo_raw = stand.read_json(bo_path, []) if bo_path.is_file() else []
    bo_rows: list[dict[str, Any]] = bo_raw if isinstance(bo_raw, list) else []
    arms_data: dict[str, Any] = dict(arm_sum.get("arms") or {}) if isinstance(arm_sum, dict) else {}
    dataset = _build_tasks_dataset(mlflow, tasks_path)

    arm_keys = tuple(
        k
        for k in ("no_skills", "baseline_v2", "fixed_pipeline", "baseline_v2_notes", "skillfactory")
        if k in arms_data or (run_dir / k / "runs.jsonl").is_file()
    )
    excl = set(arm_sum.get("excluded_qids") or []) if isinstance(arm_sum, dict) else set()
    no_sk_acc = float((arms_data.get("no_skills") or {}).get("answer_acc") or 0.0)
    base_acc = float((arms_data.get("baseline_v2") or {}).get("answer_acc") or 0.0)
    sf_vs_base = (m_base.get("comparisons") or {}).get("skillfactory_vs_baseline_v2") or {}
    sf_vs_fp = (m_fp.get("comparisons") or {}).get("skillfactory_vs_fixed_pipeline") or {}
    sf_vs_bn = (m_bn.get("comparisons") or {}).get("skillfactory_vs_baseline_v2_notes") or {}
    sf_vs_ns = (m_base.get("comparisons") or {}).get("skillfactory_vs_no_skills") or {}
    dec = m_base.get("decision") or {}

    overview_rows: list[dict[str, Any]] = []
    per_story_rows: list[dict[str, Any]] = []
    err_rows: list[dict[str, Any]] = []
    for arm_key in arm_keys:
        ad = arms_data.get(arm_key) or {}
        sp = ARM_SPECS[arm_key]
        m = _arm_metrics_from_summary(ad)
        overview_rows.append(
            {
                "configuration": sp["run_name"],
                "label": sp["label"],
                "answer_acc": round(m["answer_acc"], 4),
                "pass_3_of_3": round(m["pass_3_of_3"], 4),
                "refusal_task_rate": round(m["refusal_task_rate"], 4),
                "med_tokens": int(m["med_tokens"]),
                "med_steps": m["med_steps"],
                "p95_latency_s": m["p95_latency_s"],
                "substantive_errors": int(m["substantive_errors"]),
            }
        )
        for st_name, st_d in sorted((ad.get("per_story") or {}).items()):
            per_story_rows.append(
                {
                    "configuration": sp["run_name"],
                    "story": st_name,
                    "answer_acc": float(st_d.get("answer_acc") or 0.0),
                    "med_tokens": int(st_d.get("med_tokens") or 0),
                    "med_steps": float(st_d.get("med_steps") or 0.0),
                    "med_latency_s": float(st_d.get("med_latency_s") or 0.0),
                }
            )
        et = ad.get("error_taxonomy") or {}
        err_rows.append(
            {
                "configuration": sp["run_name"],
                "wrong_synthesis": int(et.get("wrong_synthesis") or 0),
                "tool_call_error": int(et.get("tool_call_error") or 0),
                "wrong_tool_or_filter": int(et.get("wrong_tool_or_filter") or 0),
                "service_error": int(ad.get("service_errors") or 0),
                "total_substantive": int(m["substantive_errors"]),
            }
        )

    out: dict[str, Any] = {"experiment_id": exp_id, "runs": {}}
    parent_tags = {
        "stage2.showcase": "true",
        "stage2.role": "ablation_study",
        "stage2.decision": str(dec.get("decision") or ""),
        "mlflow.note.content": EXPERIMENT_NOTE,
    }
    with mlflow.start_run(run_name="stage2-ablation-study", tags=parent_tags) as parent:
        out["parent_run_id"] = str(parent.info.run_id)
        if dataset is not None:
            mlflow.log_input(dataset, context="tuning")
        mlflow.log_params(
            {
                "n_stories": str(arm_sum.get("n_stories") or 6),
                "n_tasks_total": str(arm_sum.get("n_tasks") or 51),
                "n_tasks_evaluated": str(int(arm_sum.get("n_tasks") or 51) - len(excl)),
                "n_answer_tasks": str(arm_sum.get("n_answer_tasks") or 29),
                "n_refusal_tasks": str(arm_sum.get("n_refusal_tasks") or 22),
                "repeats": str(arm_sum.get("repeats") or 3),
                "total_live_runs": str(arm_sum.get("total_live_runs") or 765),
                "excluded_tasks": ",".join(sorted(excl)),
                "executor_model": str(arm_sum.get("executor_model") or "glm-cpa/glm-5.3-flash"),
                "judge_model": str(arm_sum.get("judge_model") or "deepseek-v4.1-flash"),
                "decision": str(dec.get("decision") or ""),
                "decision_branch": str(dec.get("branch") or ""),
            }
        )
        boot_b = sf_vs_base.get("bootstrap") or {}
        boot_f = sf_vs_fp.get("bootstrap") or {}
        boot_n = sf_vs_ns.get("bootstrap") or {}
        eff_b = sf_vs_base.get("efficiency_guardrail") or {}
        eff_bn = sf_vs_bn.get("efficiency_guardrail") or {}
        parent_metrics: dict[str, float] = {
            "best_answer_acc": round(
                float((arms_data.get("skillfactory") or {}).get("answer_acc") or 0.0), 6
            ),
            "best_pass_3_of_3": round(
                float((arms_data.get("skillfactory") or {}).get("pass_3_of_3") or 0.0), 6
            ),
            "lift_vs_single_call_baseline": round(float(boot_b.get("lift") or 0.0), 6),
            "lift_vs_fixed_pipeline": round(float(boot_f.get("lift") or 0.0), 6),
            "lift_vs_no_skills": round(float(boot_n.get("lift") or 0.0), 6),
            "ci90_low_vs_baseline": round(float(boot_b.get("ci_low") or 0.0), 6),
            "ci90_high_vs_baseline": round(float(boot_b.get("ci_high") or 0.0), 6),
            "inter_story_std": round(float(boot_b.get("inter_story_std") or 0.0), 6),
            "token_ratio_vs_baseline": round(float(eff_b.get("token_ratio") or 0.0), 6),
            "token_ratio_vs_baseline_notes": round(float(eff_bn.get("token_ratio") or 0.0), 6),
            "duration_ratio_vs_baseline": round(float(eff_b.get("duration_ratio") or 0.0), 6),
            "judge_smoke_fp_rate": round(float(jv.get("false_positive_rate") or 0.0), 6),
            "judge_only_fp_rate": round(float(jv.get("judge_only_fp_rate") or 0.0), 6),
            "decision_branch": float(dec.get("branch") or 0),
        }
        if bo_rows:
            bo_pass = sum(1 for row in bo_rows if row.get("passed"))
            parent_metrics["behavioral_outcomes_pass_rate"] = round(bo_pass / len(bo_rows), 6)
        mlflow.log_metrics(parent_metrics)
        mlflow.log_table(pd.DataFrame(overview_rows), artifact_file="tables/ablation_overview.json")
        mlflow.log_table(
            pd.DataFrame(per_story_rows), artifact_file="tables/per_story_breakdown.json"
        )
        mlflow.log_table(pd.DataFrame(err_rows), artifact_file="tables/error_taxonomy.json")
        if bo_rows:
            mlflow.log_table(pd.DataFrame(bo_rows), artifact_file="tables/behavioral_outcomes.json")
        if figures_dir.is_dir():
            for png in sorted(figures_dir.glob("*.png")):
                mlflow.log_artifact(str(png), artifact_path="figures")
        for fname in (
            "metrics.json",
            "metrics_vs_fixed_pipeline.json",
            "metrics_vs_baseline_notes.json",
            "judge_validation.json",
            "behavioral_outcomes.json",
        ):
            if (fp := results_dir / fname).is_file():
                mlflow.log_artifact(str(fp), artifact_path="reports")
        bc_dir = results_dir / "skills" / "behavioral_create"
        if bc_dir.is_dir():
            for md in sorted(bc_dir.glob("*/SKILL.md")):
                mlflow.log_artifact(str(md), artifact_path=f"behavioral/{md.parent.name}")

        for arm_key in arm_keys:
            sp = ARM_SPECS[arm_key]
            ad = arms_data.get(arm_key) or {}
            rp = run_dir / arm_key / "runs.jsonl"
            rows = stand.read_jsonl(rp) if rp.is_file() else []
            metrics = (
                summarize_arm_metrics(rows, excluded_qids=excl)
                if rows
                else _arm_metrics_from_summary(ad)
            )
            metrics["lift_vs_no_skills"] = metrics["answer_acc"] - no_sk_acc
            metrics["lift_vs_single_call_baseline"] = metrics["answer_acc"] - base_acc
            sdir = results_dir / "skills" / arm_key
            skill_mds = sorted(sdir.glob("*/SKILL.md")) if sdir.is_dir() else []
            arm_tags = {
                "stage2.showcase": "true",
                "stage2.role": "configuration",
                "stage2.label": sp["label"],
                "stage2.guardrails_passed": str(sp["guardrails_passed"]).lower(),
                "mlflow.note.content": sp["note"],
            }
            with mlflow.start_run(run_name=sp["run_name"], nested=True, tags=arm_tags) as child:
                out["runs"][sp["run_name"]] = str(child.info.run_id)
                if dataset is not None:
                    mlflow.log_input(dataset, context="tuning")
                mlflow.log_params(
                    {
                        "configuration": sp["run_name"],
                        "has_skills": str(sp["has_skills"]),
                        "has_live_verification": str(sp["has_live_verification"]),
                        "has_methodologist_dialog": str(sp["has_methodologist_dialog"]),
                        "skills_count": str(len(skill_mds)),
                        "executor_model": str(
                            arm_sum.get("executor_model") or "glm-cpa/glm-5.3-flash"
                        ),
                        "judge_model": str(arm_sum.get("judge_model") or "deepseek-v4.1-flash"),
                        "repeats": "3",
                        "n_tasks_evaluated": str(int(arm_sum.get("n_tasks") or 51) - len(excl)),
                    }
                )
                mlflow.log_metrics({k: round(v, 6) for k, v in metrics.items()})
                if rows:
                    mlflow.log_table(_sanitized_eval_table(rows), artifact_file="eval_results.json")
                for md in skill_mds:
                    mlflow.log_artifact(str(md), artifact_path=f"skills/{md.parent.name}")
                sess_file = results_dir / f"{arm_key}_sessions.json"
                if sess_file.is_file():
                    mlflow.log_artifact(str(sess_file), artifact_path="sessions")

        for ref_key, ref_label, rep_obj, mfile, sfile in (
            (
                "baseline_v2",
                "single-call-baseline",
                m_base,
                "metrics.json",
                "summary.md",
            ),
            (
                "fixed_pipeline",
                "fixed-pipeline",
                m_fp,
                "metrics_vs_fixed_pipeline.json",
                "summary_vs_fixed_pipeline.md",
            ),
            (
                "baseline_v2_notes",
                "baseline-with-business-notes",
                m_bn,
                "metrics_vs_baseline_notes.json",
                "summary_vs_baseline_notes.md",
            ),
        ):
            if not isinstance(rep_obj, dict) or not rep_obj:
                continue
            comp = (rep_obj.get("comparisons") or {}).get(f"skillfactory_vs_{ref_key}") or {}
            boot = comp.get("bootstrap") or {}
            eff = comp.get("efficiency_guardrail") or {}
            ref_g = comp.get("refusal_guardrail") or {}
            fgn = comp.get("foreign_skill_loss") or {}
            d_obj = rep_obj.get("decision") or {}
            cname = f"compare-skillfactory-vs-{ref_label}"
            ctags = {
                "stage2.showcase": "true",
                "stage2.role": "comparison",
                "mlflow.note.content": (
                    f"Парное сравнение `05-skillfactory-agent` с `{ref_label}` "
                    f"(бутстреп по 6 историям, 10 000 выборок). "
                    f"Прирост {float(boot.get('lift') or 0) * 100:+.1f} п.п., "
                    f"90% интервал от {float(boot.get('ci_low') or 0) * 100:.1f} "
                    f"до {float(boot.get('ci_high') or 0) * 100:.1f} п.п., "
                    f"разброс {float(boot.get('inter_story_std') or 0) * 100:.1f} п.п. "
                    f"По правилу решения сработала ветвь {d_obj.get('branch')} "
                    f"({d_obj.get('decision')})."
                ),
            }
            with mlflow.start_run(run_name=cname, nested=True, tags=ctags) as crun:
                out["runs"][cname] = str(crun.info.run_id)
                mlflow.log_params(
                    {
                        "cand_configuration": "05-skillfactory-agent",
                        "ref_configuration": ref_label,
                        "decision": str(d_obj.get("decision") or ""),
                        "excluded_tasks": ",".join(
                            str(q) for q in (rep_obj.get("excluded_service_error_tasks") or [])
                        ),
                    }
                )
                cm: dict[str, float] = {
                    "lift": float(boot.get("lift") or 0.0),
                    "ci_low": float(boot.get("ci_low") or 0.0),
                    "ci_high": float(boot.get("ci_high") or 0.0),
                    "inter_story_std": float(boot.get("inter_story_std") or 0.0),
                    "refusal_rate": float(ref_g.get("refusal_accuracy") or 0.0),
                    "max_lost_refusals": float(ref_g.get("max_lost_in_category") or 0.0),
                    "foreign_skill_losses": float(fgn.get("count") or 0.0),
                    "decision_branch": float(d_obj.get("branch") or 0),
                }
                if eff.get("duration_ratio") is not None:
                    cm["duration_ratio"] = float(eff["duration_ratio"])
                if eff.get("token_ratio") is not None:
                    cm["token_ratio"] = float(eff["token_ratio"])
                if jv.get("false_positive_rate") is not None:
                    cm["judge_fp_rate"] = float(jv["false_positive_rate"])
                mlflow.log_metrics({k: round(v, 6) for k, v in cm.items()})
                for fname in (mfile, sfile):
                    if (fp := results_dir / fname).is_file():
                        mlflow.log_artifact(str(fp), artifact_path="reports")

    if with_traces:
        out["traces"] = _run_showcase_traces(
            mlflow,
            run_dir=run_dir,
            tasks_path=tasks_path,
            tracking_uri=uri,
            exp_id=exp_id,
        )
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Log Stage 2 runs, comparisons, and charts to MLflow.")
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    p.add_argument("--tasks", type=Path, default=DEFAULT_TASKS_PATH, dest="tasks_path")
    p.add_argument("--tracking-uri", default=None)
    p.add_argument("--experiment-id", default=None)
    p.add_argument("--experiment", default=None)
    p.add_argument("--showcase", action="store_true", default=False)
    p.add_argument("--with-traces", action="store_true", default=False)
    args = p.parse_args(argv)
    if args.showcase:
        out: Any = log_showcase_experiment(
            run_dir=args.run_dir,
            results_dir=args.results_dir,
            figures_dir=args.figures_dir,
            tasks_path=args.tasks_path,
            tracking_uri=args.tracking_uri,
            experiment_id=args.experiment_id,
            experiment_name=args.experiment,
            with_traces=args.with_traces,
        )
    else:
        out = sync_run_dir(
            run_dir=args.run_dir,
            results_dir=args.results_dir,
            figures_dir=args.figures_dir,
            tracking_uri=args.tracking_uri,
            experiment_id=args.experiment_id,
            experiment_name=args.experiment,
        )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(importlib.import_module("experiments.tracking").main())
