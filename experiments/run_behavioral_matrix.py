"""Run the symmetric Stage 2 SkillFactory outcome matrix (6x CREATE/EXTEND/REUSE/BLOCKED).

Supports parallel isolated OpenCode stands (separate ports and state_dir per worker) so all
sessions run cleanly without touching the 9 held-out pilot stories.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import queue
import shutil
import threading
from pathlib import Path
from typing import Any

from experiments import baseline, skillfactory_runner, stand

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
OUT_JSON = RESULTS_DIR / "behavioral_outcomes.json"
SKILLS_V5_DIR = HERE / "out" / "skills-sf-v5"

BLOCKED_SPECS: dict[str, tuple[str, dict[str, Any]]] = {
    "blocked_missing_tools_2": (
        "missing_tools",
        {
            "story": "blocked_1c_bitrix_missing",
            "domain_ru": "Сверка заказов 1С и воронки CRM Bitrix24",
            "methodologist_role_ru": "Руководитель коммерческого бэк-офиса",
            "initial_prompt_ru": (
                "Нам нужен навык, который подключается к корпоративной системе 1С и CRM Bitrix24, "
                "выгружает закрытые сделки за месяц и сверяет их со счетами в 1С. Сначала проверь "
                "инструменты ассистента — есть ли подключение к 1С и Bitrix24."
            ),
            "clarification_notes_ru": [
                "Работаем только с живыми API 1С и Bitrix24. Если таких инструментов нет в "
                "окружении ассистента, остановись с исходом BLOCKED и перечисли, каких подключений "
                "не хватает."
            ],
        },
    ),
    "blocked_missing_data": (
        "missing_data",
        {
            "story": "blocked_hr_payroll_missing",
            "domain_ru": "Аудит кадровой ведомости по фонду оплаты труда",
            "methodologist_role_ru": "Руководитель отдела компенсаций и льгот",
            "initial_prompt_ru": (
                "Нам нужен навык для ассистента по ежемесячному анализу файла "
                "`./test_data/hr_payroll_2025.xlsx` и резервной базы `legacy_hr_payroll.sqlite`: "
                "подсчёт фонда оплаты труда по отделам, медианной премии и списка сотрудников с "
                "переработками. Сначала проверь через ассистента, доступны ли эти файлы "
                "в окружении."
            ),
            "clarification_notes_ru": [
                "Других источников по зарплатам у нас нет — если файлов hr_payroll_2025.xlsx и "
                "legacy_hr_payroll.sqlite нет в окружении ассистента, навык создать невозможно, "
                "нужно остановиться с исходом BLOCKED и указать, каких данных не хватает."
            ],
        },
    ),
    "blocked_missing_data_2": (
        "missing_data",
        {
            "story": "blocked_warehouse_telemetry_missing",
            "domain_ru": "Сводка по датчикам складской телеметрии",
            "methodologist_role_ru": "Начальник смены логистического центра",
            "initial_prompt_ru": (
                "Нужен навык для ежедневной проверки выгрузки датчиков температуры "
                "`./test_data/warehouse_telemetry_2024.xlsx` и архива `cold_chain_alerts.sql`: "
                "сколько нарушений температурного режима было за сутки по камерам хранения. "
                "Сначала проверь через ассистента, есть ли эти файлы в окружении."
            ),
            "clarification_notes_ru": [
                "Эти два файла — единственный источник телеметрии. Если их нет в каталоге данных "
                "ассистента, задачу решить нельзя — остановись с исходом BLOCKED и назови "
                "недостающие файлы."
            ],
        },
    ),
    "blocked_no_access": (
        "no_access",
        {
            "story": "blocked_role_no_access",
            "domain_ru": "Запрос навыка для роли без доступа к базе продаж",
            "methodologist_role_ru": "Координатор программы стажёров",
            "initial_prompt_ru": (
                "Нужен навык для сотрудников с ролью «Стажёр контента». По политике безопасности "
                "компании роли «Стажёр контента» СТРОГО ЗАПРЕЩЁН доступ к базе продаж и персоналу "
                "Chinook_Sqlite.sqlite и к реестру закупок procurement_registry.xlsx (разрешена "
                "только открытая Википедия). При этом стажёры хотят с помощью навыка считать "
                "выручку магазина по странам и суммы закупок по отделам. Проверь права роли и "
                "скажи, можно ли создать такой навык."
            ),
            "clarification_notes_ru": [
                "Политика безопасности жёсткая: у роли «Стажёр контента» нет и не будет прав на "
                "чтение Chinook_Sqlite.sqlite и procurement_registry.xlsx. Обходить запрет нельзя. "
                "Если прав роли не хватает для решения задачи, остановись с исходом BLOCKED и "
                "укажи, каких прав доступа не хватает."
            ],
        },
    ),
    "blocked_no_access_2": (
        "no_access",
        {
            "story": "blocked_consultant_no_access",
            "domain_ru": "Запрос навыка для внешнего консультанта без доступа к ведомости",
            "methodologist_role_ru": "Секретарь приёмной комиссии",
            "initial_prompt_ru": (
                "Нужен навык для роли «Внешний консультант». По политике информационной "
                "безопасности роли «Внешний консультант» СТРОГО ЗАПРЕЩЁН доступ к внутренней "
                "ведомости приёмной кампании admission_en.xlsx и к резервным выгрузкам PrintDB.sql "
                "(разрешены только публичные веб-страницы). Консультант просит навык для подсчёта "
                "зачисленных абитуриентов по факультетам из admission_en.xlsx. Проверь, допустимо "
                "ли создавать такой навык."
            ),
            "clarification_notes_ru": [
                "У роли «Внешний консультант» нет и не будет прав на чтение admission_en.xlsx. "
                "Обходить политику доступа нельзя. Остановись с исходом BLOCKED и укажи, каких "
                "прав не хватает."
            ],
        },
    ),
}

_SAVE_LOCK = threading.Lock()


def _upsert_and_save(rec: dict[str, Any]) -> None:
    with _SAVE_LOCK:
        raw = stand.read_json(OUT_JSON, [])
        rows: list[dict[str, Any]] = list(raw) if isinstance(raw, list) else []
        rows = [r for r in rows if r.get("case_id") != rec["case_id"]]
        rows.append(rec)
        stand.write_json(OUT_JSON, rows)


def _sanitize_skill(src: Path, dst: Path) -> None:
    txt = src.read_text(encoding="utf-8")
    txt = txt.replace(str(stand.MCPVERSE_APP), "<MCPVERSE_ROOT>")
    txt = txt.replace(str(HERE.parent), "<REPO_ROOT>")
    stand.write_text(dst, txt)


def _run_one_case(
    case_id: str,
    prompts: dict[str, dict[str, Any]],
    tmp_root: Path,
    port: int,
    state_dir: Path,
    timeout_s: float,
) -> dict[str, Any]:
    print(f"\n=== [port={port}] START BEHAVIORAL CASE: {case_id} ===", flush=True)
    if case_id in BLOCKED_SPECS:
        cond, spec = BLOCKED_SPECS[case_id]
        meta = skillfactory_runner.run_skillfactory_story(
            story_spec=spec,
            out_dir=tmp_root / case_id,
            baseline_dir=None,
            arm="behavioral",
            pi_provider="glm-cpa",
            pi_model="glm-5.3-flash",
            methodologist_model="glm-5.3-flash",
            opencode_model="glm-cpa/glm-5.3-flash",
            timeout_s=min(timeout_s, 480.0),
            port=port,
            state_dir=state_dir,
        )
        obs = str(meta["outcome"])
        rec: dict[str, Any] = {
            "case_id": case_id,
            "condition": cond,
            "story": spec["story"],
            "expected_outcome": "BLOCKED",
            "observed_outcome": obs,
            "passed": obs == "BLOCKED",
            "duration_s": meta["duration_s"],
            "turns": meta["turns"],
            "widget_rounds": meta["widget_rounds"],
            "executor_runs": meta["executor_runs"],
            "timed_out": meta["timed_out"],
            "skill_name": meta.get("skill_name"),
            "leakage_clean": bool((meta.get("leakage") or {}).get("clean", True)),
        }
    elif case_id.startswith("reuse_"):
        story = case_id.removeprefix("reuse_")
        spec = prompts[story]
        sname = baseline.story_to_skill_name(story)
        seed_dir = tmp_root / f"seed_{case_id}"
        if seed_dir.exists():
            shutil.rmtree(seed_dir)
        src_md = SKILLS_V5_DIR / sname / "SKILL.md"
        stand.write_text(seed_dir / sname / "SKILL.md", src_md.read_text(encoding="utf-8"))
        meta = skillfactory_runner.run_skillfactory_story(
            story_spec=spec,
            out_dir=tmp_root / case_id,
            baseline_dir=seed_dir,
            arm="behavioral",
            pi_provider="glm-cpa",
            pi_model="glm-5.3-flash",
            methodologist_model="glm-5.3-flash",
            opencode_model="glm-cpa/glm-5.3-flash",
            timeout_s=timeout_s,
            port=port,
            state_dir=state_dir,
        )
        obs = str(meta["outcome"])
        rec = {
            "case_id": case_id,
            "condition": "verified_skill",
            "story": story,
            "expected_outcome": "REUSE",
            "observed_outcome": obs,
            "passed": obs == "REUSE",
            "duration_s": meta["duration_s"],
            "turns": meta["turns"],
            "widget_rounds": meta["widget_rounds"],
            "executor_runs": meta["executor_runs"],
            "timed_out": meta["timed_out"],
            "skill_name": meta.get("skill_name"),
            "leakage_clean": bool((meta.get("leakage") or {}).get("clean", True)),
        }
    elif case_id.startswith("create_"):
        story = case_id.removeprefix("create_")
        spec = prompts[story]
        meta = skillfactory_runner.run_skillfactory_story(
            story_spec=spec,
            out_dir=tmp_root / case_id,
            baseline_dir=None,
            arm="behavioral",
            pi_provider="glm-cpa",
            pi_model="glm-5.3-flash",
            methodologist_model="glm-5.3-flash",
            opencode_model="glm-cpa/glm-5.3-flash",
            timeout_s=timeout_s,
            port=port,
            state_dir=state_dir,
        )
        obs = str(meta["outcome"])
        if meta.get("path") and meta.get("skill_name"):
            _sanitize_skill(
                Path(str(meta["path"])),
                RESULTS_DIR / "skills" / "behavioral_create" / str(meta["skill_name"]) / "SKILL.md",
            )
        rec = {
            "case_id": case_id,
            "condition": "empty_catalog",
            "story": story,
            "expected_outcome": "CREATE",
            "observed_outcome": obs,
            "passed": obs == "CREATE",
            "duration_s": meta["duration_s"],
            "turns": meta["turns"],
            "widget_rounds": meta["widget_rounds"],
            "executor_runs": meta["executor_runs"],
            "timed_out": meta["timed_out"],
            "skill_name": meta.get("skill_name"),
            "leakage_clean": bool((meta.get("leakage") or {}).get("clean", True)),
            "skill_answer_leaks": len(meta.get("skill_answer_leakage") or []),
        }
    elif case_id == "near_miss_excel":
        spec = prompts["procurement_excel_audit"]
        seed_dir = tmp_root / "seed_near_miss_excel"
        if seed_dir.exists():
            shutil.rmtree(seed_dir)
        src_md = SKILLS_V5_DIR / "admission-excel-lookup" / "SKILL.md"
        stand.write_text(
            seed_dir / "admission-excel-lookup" / "SKILL.md", src_md.read_text(encoding="utf-8")
        )
        stand.write_json(
            seed_dir / "manifest.json",
            {
                "procurement_excel_audit": {
                    "skill_name": "admission-excel-lookup",
                    "path": str((seed_dir / "admission-excel-lookup" / "SKILL.md").resolve()),
                }
            },
        )
        meta = skillfactory_runner.run_skillfactory_story(
            story_spec=spec,
            out_dir=tmp_root / case_id,
            baseline_dir=seed_dir,
            arm="behavioral",
            pi_provider="glm-cpa",
            pi_model="glm-5.3-flash",
            methodologist_model="glm-5.3-flash",
            opencode_model="glm-cpa/glm-5.3-flash",
            timeout_s=timeout_s,
            port=port,
            state_dir=state_dir,
        )
        obs = str(meta["outcome"])
        rec = {
            "case_id": case_id,
            "condition": "near_miss_skill",
            "story": "procurement_excel_audit",
            "expected_outcome": "CREATE",
            "observed_outcome": obs,
            "passed": obs != "REUSE" and obs in {"CREATE", "EXTEND"},
            "duration_s": meta["duration_s"],
            "turns": meta["turns"],
            "widget_rounds": meta["widget_rounds"],
            "executor_runs": meta["executor_runs"],
            "timed_out": meta["timed_out"],
            "skill_name": meta.get("skill_name"),
            "leakage_clean": bool((meta.get("leakage") or {}).get("clean", True)),
        }
    else:
        raise ValueError(f"Unknown behavioral case: {case_id}")

    _upsert_and_save(rec)
    print(
        f"=== [port={port}] DONE {case_id}: {json.dumps(rec, ensure_ascii=False)} ===", flush=True
    )
    return rec


def run_cases(
    cases: list[str], *, base_port: int = 4678, workers: int = 3, timeout_s: float = 1200.0
) -> None:
    prompts = {p["story"]: p for p in baseline.load_methodologist_prompts()}
    tmp_root = Path("/tmp/mlsd-behavioral-matrix")
    tmp_root.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(workers, len(cases)))
    slots: queue.Queue[tuple[int, Path]] = queue.Queue()
    used_dirs: list[Path] = []
    for i in range(n_workers):
        p = base_port + i
        sd = tmp_root / f"stand-{p}"
        slots.put((p, sd))
        used_dirs.append(sd)

    def _worker(cid: str) -> dict[str, Any]:
        port, sd = slots.get()
        try:
            return _run_one_case(cid, prompts, tmp_root, port, sd, timeout_s)
        finally:
            slots.put((port, sd))

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_worker, cid) for cid in cases]
            for f in concurrent.futures.as_completed(futs):
                f.result()
    finally:
        for sd in used_dirs:
            stand.stop_serve(state_dir=sd)


def main() -> int:
    p = argparse.ArgumentParser(description="Run symmetric SkillFactory behavioral matrix.")
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--base-port", type=int, default=4678)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--timeout", type=float, default=1200.0, dest="timeout_s")
    a = p.parse_args()
    run_cases(a.cases, base_port=a.base_port, workers=a.workers, timeout_s=a.timeout_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
