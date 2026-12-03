"""EDA of the Stage 2 tuning dataset and comparison with the 9-story pilot benchmark.

Reads tracked files only (experiments/data/tuning_tasks.jsonl,
experiments/data/methodologist_prompts.json, docs/eda/stats.json,
docs/eda/inputs/selection_rules.json, docs/eda/inputs/tasks_ru.jsonl) and writes
docs/eda/tuning_stats.json plus docs/eda/figures/tuning_*.png.

    uv run --group eda python docs/eda/analyze_tuning.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIG = HERE / "figures"
DATA = HERE / "inputs"
TUNING_PATH = ROOT / "experiments" / "data" / "tuning_tasks.jsonl"
PROMPTS_PATH = ROOT / "experiments" / "data" / "methodologist_prompts.json"

BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2"
PURPLE, RED = "#8856a7", "#d95f5f"
INK, INK2 = "#0b0b0b", "#52514e"

TUNING_STORY_RU: dict[str, str] = {
    "chinook_sql_analytics": "Музыкальный магазин (SQLite)",
    "admission_excel_lookup": "Ведомость приёмной комиссии (Excel)",
    "procurement_excel_audit": "Реестр закупок (Excel)",
    "sql_dump_audit": "Текстовые SQL-дампы (файлы)",
    "wikipedia_lookup": "Википедия (многогранники)",
    "web_page_extract": "Веб-страницы (fetch)",
}


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-zа-яё0-9]+", (text or "").lower()))


def _jaccard(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / len(wa | wb) if (wa or wb) else 0.0


def _jaccard_matrix(texts: list[str]) -> np.ndarray:
    ws = [_words(t) for t in texts]
    n = len(ws)
    m = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            u = len(ws[i] | ws[j])
            v = len(ws[i] & ws[j]) / u if u else 0.0
            m[i, j] = m[j, i] = v
    return m


def _style(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_axisbelow(True)


def _save(fig: Any, name: str) -> None:
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _task_bucket(task: dict[str, Any]) -> str:
    if task["task_type"] == "refusal":
        cat = str(task.get("refusal_category") or "no_data")
        return f"ref_{cat}"
    if task.get("source_file"):
        return "local_det"
    if task.get("short_reference"):
        return "ext_det"
    return "ext_llm"


def plot_tuning_composition(tasks: list[dict[str, Any]]) -> None:
    order = list(TUNING_STORY_RU)
    cats = ["local_det", "ext_det", "ext_llm", "ref_no_data", "ref_no_access", "ref_out_of_domain"]
    colors = [AQUA, BLUE, ORANGE, GREY, RED, PURPLE]
    labels = [
        "эталон из локальных данных (без судьи)",
        "внешний эталон (без судьи)",
        "внешний эталон (проверяет судья)",
        'отказ "нет данных" (судья)',
        'отказ "нет доступа" (судья)',
        'отказ "вне домена" (судья)',
    ]
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    _style(ax)
    y = np.arange(len(order))[::-1]
    left = np.zeros(len(order))
    for cat, col, lab in zip(cats, colors, labels, strict=True):
        vals = np.array(
            [sum(t["story"] == s and _task_bucket(t) == cat for t in tasks) for s in order]
        )
        ax.barh(
            y, vals, left=left, color=col, height=0.60, label=lab, edgecolor="white", linewidth=1.5
        )
        left += vals
    for yi, total in zip(y, left, strict=True):
        ax.text(float(total) + 0.16, float(yi), f"{int(total)}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [TUNING_STORY_RU[s] for s in order], fontsize=9, color=INK)
    ax.set_xlim(0, max(12.0, float(np.max(left)) + 1.5))
    ax.set_xlabel("Задач в истории настройки", color=INK2, fontsize=9)
    ax.grid(axis="x", color="#ecebe7", linewidth=0.7)
    ax.legend(
        frameon=False,
        fontsize=8.1,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.22),
        ncol=2,
        labelcolor=INK,
    )
    _save(fig, "tuning_composition.png")


def plot_tuning_vs_pilot(
    shift_rows: list[tuple[str, float, float]], n_stories: int, n_tasks: int
) -> None:
    labels = [r[0] for r in shift_rows]
    tuning_vals = [r[1] * 100 for r in shift_rows]
    pilot_vals = [r[2] * 100 for r in shift_rows]
    fig, ax = plt.subplots(figsize=(8.8, 3.9))
    _style(ax)
    y = np.arange(len(labels))[::-1]
    ax.barh(
        y + 0.18,
        tuning_vals,
        height=0.34,
        color=BLUE,
        label=f"Настройка ({n_stories} историй, {n_tasks} задача)"
        if n_tasks % 10 == 1 and n_tasks % 100 != 11
        else f"Настройка ({n_stories} историй, {n_tasks} задач)",
    )
    ax.barh(y - 0.18, pilot_vals, height=0.34, color=ORANGE, label="Пилот (9 историй, 88 задач)")
    for yi, tv, pv in zip(y, tuning_vals, pilot_vals, strict=True):
        yf = float(yi)
        ax.text(tv + 1.2, yf + 0.18, f"{tv:.0f}%", va="center", fontsize=8.5, color=INK)
        ax.text(pv + 1.2, yf - 0.18, f"{pv:.0f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, labels, fontsize=9, color=INK)
    ax.set_xlim(0, 114)
    ax.set_xlabel("Доля, %", color=INK2, fontsize=9)
    ax.grid(axis="x", color="#ecebe7", linewidth=0.7)
    ax.legend(
        frameon=False,
        fontsize=8.5,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.18),
        ncol=2,
        labelcolor=INK,
    )
    _save(fig, "tuning_vs_pilot.png")


def plot_tuning_similarity(sim: np.ndarray, tasks: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(sim, cmap="Blues", vmin=0, vmax=1)
    bounds, start, ticks = [], 0, []
    stories = list(dict.fromkeys(t["story"] for t in tasks))
    for s in stories:
        n = sum(t["story"] == s for t in tasks)
        ticks.append(start + n / 2 - 0.5)
        start += n
        bounds.append(start - 0.5)
    for b in bounds[:-1]:
        ax.axhline(b, color=ORANGE, linewidth=0.9)
        ax.axvline(b, color=ORANGE, linewidth=0.9)
    short_labels = [TUNING_STORY_RU[s].split(" (")[0] for s in stories]
    ax.set_xticks(ticks, short_labels, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(ticks, short_labels, fontsize=8.5)
    ax.tick_params(length=0, colors=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
    cb.set_label("Сходство формулировок (доля общих слов)", color=INK2, fontsize=8.5)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    for side in ax.spines.values():
        side.set_visible(False)
    _save(fig, "tuning_similarity.png")


def main() -> None:
    FIG.mkdir(exist_ok=True)
    raw_tuning = [
        json.loads(line)
        for line in TUNING_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    story_order = {s: idx for idx, s in enumerate(TUNING_STORY_RU)}
    tuning = sorted(
        raw_tuning,
        key=lambda t: (
            story_order.get(t["story"], 99),
            t["task_type"] == "refusal",
            t["question_id"],
        ),
    )
    prompts = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    pmap = {p["story"]: p for p in prompts}
    pilot_stats = json.loads((HERE / "stats.json").read_text(encoding="utf-8"))
    rules = json.loads((DATA / "selection_rules.json").read_text(encoding="utf-8"))
    pilot_qids = {q for qs in rules["stories"].values() for q in qs}
    pilot_tasks = [
        r
        for line in (DATA / "tasks_ru.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and (r := json.loads(line))["question_id"] in pilot_qids
    ]

    answers = [t for t in tuning if t["task_type"] == "answer"]
    refusals = [t for t in tuning if t["task_type"] == "refusal"]

    per_story: dict[str, Any] = {}
    for s in TUNING_STORY_RU:
        ts = [t for t in tuning if t["story"] == s]
        ans = [t for t in ts if t["task_type"] == "answer"]
        ref = [t for t in ts if t["task_type"] == "refusal"]
        per_story[s] = {
            "total": len(ts),
            "answer": len(ans),
            "refusal": len(ref),
            "short_reference": sum(bool(t.get("short_reference")) for t in ans),
            "local_source": sum(bool(t.get("source_file")) for t in ans),
            "servers": sorted({sv for t in ts for sv in t.get("mcp_servers", [])}),
            "match_modes": dict(Counter(t["match_mode"] for t in ts)),
        }

    sim = _jaccard_matrix([t["question_ru"] for t in tuning])
    same = np.array([[x["story"] == y["story"] for y in tuning] for x in tuning])
    iu = np.triu_indices(len(tuning), 1)
    pairs_hi = [
        (float(sim[i, j]), bool(same[i, j])) for i, j in zip(*iu, strict=True) if sim[i, j] >= 0.5
    ]

    max_vs_pilot = max(
        _jaccard(t["question_ru"], p["question_ru"]) for t in tuning for p in pilot_tasks
    )
    max_vs_brief = max(
        _jaccard(t["question_ru"], pmap[t["story"]]["initial_prompt_ru"]) for t in tuning
    )

    tuning_servers = [set(v["servers"]) for v in per_story.values()]
    tuning_shared_stories = sum(
        any(s1 & s2 for j, s2 in enumerate(tuning_servers) if j != i)
        for i, s1 in enumerate(tuning_servers)
    )
    pilot_shared = {s for ss in pilot_stats["servers_shared_by_stories"].values() for s in ss}

    n_pilot_ans = int(pilot_stats["scored_tasks"])
    n_pilot_ref = int(pilot_stats["refusal_tasks"])
    shift_rows = [
        (
            "Короткие эталоны без судьи (среди эталонов)",
            sum(bool(t.get("short_reference")) for t in answers) / len(answers),
            int(pilot_stats["text_reference_short"]) / n_pilot_ans,
        ),
        (
            "Эталоны из локальных данных (среди эталонов)",
            sum(bool(t.get("source_file")) for t in answers) / len(answers),
            int(pilot_stats["reference_basis"]["local"]) / n_pilot_ans,
        ),
        (
            "Эталоны на день прогона (среди эталонов)",
            0.0,
            int(pilot_stats["reference_basis"]["run_day"]) / n_pilot_ans,
        ),
        (
            'Отказы категории "нет данных" (среди отказов)',
            sum(t.get("refusal_category") == "no_data" for t in refusals) / len(refusals),
            int(pilot_stats["refusal_by_category"]["no_data"]) / n_pilot_ref,
        ),
        (
            "Истории с общим сервисом (конкуренция навыков)",
            tuning_shared_stories / len(per_story),
            len(pilot_shared) / len(pilot_stats["per_story"]),
        ),
        (
            "Доля задач отказа во всём наборе",
            len(refusals) / len(tuning),
            n_pilot_ref / (n_pilot_ans + n_pilot_ref),
        ),
    ]

    out = {
        "total_tasks": len(tuning),
        "answer_tasks": len(answers),
        "refusal_tasks": len(refusals),
        "stories": len(per_story),
        "per_story": per_story,
        "match_modes": dict(Counter(t["match_mode"] for t in tuning)),
        "near_duplicates_jaccard_ge_0.5": {
            "pairs": len(pairs_hi),
            "within_story": sum(s for _, s in pairs_hi),
            "max_cross_story": round(float(sim[~same].max()), 2),
        },
        "leakage_checks": {
            "max_jaccard_vs_pilot_tasks": round(max_vs_pilot, 2),
            "max_jaccard_vs_methodologist_brief": round(max_vs_brief, 2),
        },
        "train_vs_pilot_shift": [
            {"metric": lab, "tuning_share": round(tv, 4), "pilot_share": round(pv, 4)}
            for lab, tv, pv in shift_rows
        ],
    }
    (HERE / "tuning_stats.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plot_tuning_composition(tuning)
    plot_tuning_vs_pilot(shift_rows, len(per_story), len(tuning))
    plot_tuning_similarity(sim, tuning)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
