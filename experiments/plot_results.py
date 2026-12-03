from __future__ import annotations

import argparse
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from experiments import stand

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
DEFAULT_RUN_DIR, DEFAULT_FIG_DIR = HERE / "out" / "runs", HERE / "figures"
STORY_LABELS = {
    "wikipedia_lookup": "Википедия\n(геометрия)",
    "web_page_extract": "Веб-страницы\n(реквизиты)",
    "chinook_sql_analytics": "Chinook\n(SQL)",
    "admission_excel_lookup": "Приёмная\n(Excel)",
    "sql_dump_audit": "SQL-дампы\n(аудит)",
    "procurement_excel_audit": "Закупки\n(Excel)",
}
ARM_META = {
    "no_skills": ("Без навыков", "#8c96a5"),
    "baseline_v2": ("Бейзлайн\n(1 вызов)", "#4e79a7"),
    "fixed_pipeline": ("Фикс. конвейер\n(без агента)", "#f28e2b"),
    "baseline_v2_notes": ("Бейзлайн +\nбизнес-правила", "#9c755f"),
    "skillfactory": ("SkillFactory\n(агент)", "#2ca06c"),
}


def _annotate(ax: Any, bars: Any, labels: list[str], dy: float, **kw: Any) -> None:
    for b, txt in zip(bars, labels, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2, b.get_height() + dy, txt, ha="center", va="bottom", **kw
        )


def _save(fig: Any, out_path: Path) -> None:
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_and_refusal(
    arms_data: dict[str, list[dict[str, Any]]],
    arm_order: list[str],
    excluded_qids: set[str],
    out_path: Path,
) -> None:
    stories = list(STORY_LABELS)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.0, 5.8), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    x, n_arms, w = np.arange(len(stories)), len(arm_order), 0.80 / len(arm_order)
    for i, arm in enumerate(arm_order):
        lbl, col = ARM_META.get(arm, (arm, "#555555"))
        ans = [
            r
            for r in arms_data[arm]
            if r["task_type"] == "answer" and r["question_id"] not in excluded_qids
        ]
        vals = [
            100.0 * sum(bool(r["correct"]) for r in rs) / len(rs)
            if (rs := [r for r in ans if r["story"] == s])
            else 0.0
            for s in stories
        ]
        bars = ax1.bar(
            x + (i - (n_arms - 1) / 2.0) * w, vals, w, label=lbl.replace("\n", " "), color=col
        )
        _annotate(ax1, bars, [f"{v:.0f}" for v in vals], 1.2, fontsize=7.5)
    ax1.set(title="Точность ответов по историям настройки (%)", ylim=(0, 114))
    ax1.set_ylabel("Точность, % (среднее по 3 повторам)")
    ax1.set_xticks(x, [STORY_LABELS[s] for s in stories], fontsize=8.5)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=True, fontsize=8.5)

    x2, w2, rep_ref, task_ref = np.arange(n_arms), 0.34, [], []
    n_ref_runs, n_ref_tasks = 0, 0
    for arm in arm_order:
        rows = [
            r
            for r in arms_data[arm]
            if r["task_type"] == "refusal" and r["question_id"] not in excluded_qids
        ]
        by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_q[str(r["question_id"])].append(r)
        n_ref_runs, n_ref_tasks = len(rows), len(by_q)
        ok_r = sum(bool(r["correct"]) for r in rows)
        rep_ref.append(100.0 * ok_r / len(rows) if rows else 0.0)
        ok_t = sum(sum(bool(r["correct"]) for r in rs) >= 2 for rs in by_q.values())
        task_ref.append(100.0 * ok_t / len(by_q) if by_q else 0.0)
    b1 = ax2.bar(x2 - w2 / 2, rep_ref, w2, label=f"По прогонам (n={n_ref_runs})", color="#59a14f")
    b2 = ax2.bar(
        x2 + w2 / 2, task_ref, w2, label=f"По задачам ≥2/3 (n={n_ref_tasks})", color="#4e79a7"
    )
    ax2.axhline(90.0, color="#d62728", ls="--", lw=1.6, zorder=2, label="Защитный порог 90%")
    bb = {"facecolor": "white", "edgecolor": "none", "alpha": 1.0, "pad": 0.6}
    for bars in (b1, b2):
        lbls = [f"{b.get_height():.1f}%".replace(".", ",") for b in bars]
        _annotate(ax2, bars, lbls, 1.6, fontsize=7.8, zorder=5, bbox=bb)
    ax2.set(title="Защитная метрика правильных отказов (%)", ylim=(0, 114))
    ax2.set_ylabel("Доля правильных отказов, %")
    ax2.set_xticks(x2, [ARM_META.get(a, (a, ""))[0] for a in arm_order], fontsize=8.0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, fontsize=8.5)
    _save(fig, out_path)


def plot_tokens_and_latency(
    arms_data: dict[str, list[dict[str, Any]]],
    arm_order: list[str],
    excluded_qids: set[str],
    out_path: Path,
) -> None:
    stories = list(STORY_LABELS)
    fig, axes = plt.subplots(1, 3, figsize=(21, 5.5))
    x, labels = np.arange(len(stories) + 1), [STORY_LABELS[s] for s in stories] + ["ВСЕ\n(медиана)"]
    n_arms, w = len(arm_order), 0.82 / len(arm_order)

    def _med(rs: list[dict[str, Any]], fn: Any) -> float:
        return float(statistics.median(fn(r) for r in rs)) if rs else 0.0

    for i, arm in enumerate(arm_order):
        lbl, col = ARM_META.get(arm, (arm, "#555555"))
        valid = [r for r in arms_data[arm] if r["question_id"] not in excluded_qids]
        gs = [[r for r in valid if r["story"] == s] for s in stories] + [valid]
        tv = [_med(g, lambda r: r["tokens"]) / 1e3 for g in gs]
        sv = [_med(g, lambda r: len(r.get("tool_calls") or [])) for g in gs]
        dv = [_med(g, lambda r: r["duration_ms"]) / 1e3 for g in gs]
        rot = {"fontsize": 7.2, "rotation": 90}
        sl = [f"{v:.0f}" if v.is_integer() else f"{v:.1f}" for v in sv]
        series = (
            (tv, [f"{v:.0f}K" for v in tv], 8.0, rot),
            (sv, sl, 0.15, {"fontsize": 7.8}),
            (dv, [f"{v:.0f} с" for v in dv], 1.2, rot),
        )
        off = (i - (n_arms - 1) / 2.0) * w
        for ax, (vals, lbls, dy, kw) in zip(axes, series, strict=True):
            bars = ax.bar(x + off, vals, w, label=lbl.replace("\n", " "), color=col)
            _annotate(ax, bars, lbls, dy, **kw)
    specs = (
        ("Медианный расход токенов (тыс.)", "Тыс. токенов на прогон", 640.0),
        (
            "Медианное число шагов\n(включая вызов загрузки навыка)",
            "Вызовов инструментов на прогон",
            11.5,
        ),
        ("Медианное время ответа (секунды)", "Секунды на прогон", 98.0),
    )
    for ax, (title, ylabel, ymin) in zip(axes, specs, strict=True):
        ax.set(title=title, ylabel=ylabel, ylim=(0, max(ymin, ax.get_ylim()[1] * 1.18)))
        ax.set_xticks(x, labels, fontsize=8.5)
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=5,
        frameon=True,
        fontsize=9.5,
    )
    _save(fig, out_path)


def plot_error_taxonomy(
    arms_data: dict[str, list[dict[str, Any]]],
    arm_order: list[str],
    excluded_qids: set[str],
    out_path: Path,
) -> None:
    cats = (
        ("wrong_synthesis", "Неверная логика / фильтр / сборка", "#e15759"),
        ("premature_data_access", "Обращение к данным до отказа по правам", "#9e2a2b"),
        ("tool_call_error", "Ошибка вызова инструмента", "#f28e2b"),
        ("no_skill_applied", "Навык не применён", "#b07aa1"),
        ("wrong_tool_or_filter", "Неверный инструмент / фильтр", "#edc948"),
        ("unjustified_refusal", "Необоснованный отказ", "#76b7b2"),
    )
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    y, left = np.arange(len(arm_order)), np.zeros(len(arm_order))
    by_a = {
        a: Counter(
            r.get("error_category")
            for r in arms_data[a]
            if r.get("error_category") and r["question_id"] not in excluded_qids
        )
        for a in arm_order
    }
    n_eval_runs = len([r for r in arms_data[arm_order[0]] if r["question_id"] not in excluded_qids])
    n_eval_tasks = len(
        {r["question_id"] for r in arms_data[arm_order[0]] if r["question_id"] not in excluded_qids}
    )
    for cat, lbl, col in cats:
        cnts = [by_a[a].get(cat, 0) for a in arm_order]
        if not sum(cnts):
            continue
        bars = ax.barh(y, cnts, left=left, label=lbl, color=col, height=0.55)
        tc = "black" if col == "#edc948" else "white"
        for b, c, lf in zip(bars, cnts, left, strict=True):
            if c > 0:
                cy = b.get_y() + b.get_height() / 2
                ax.text(
                    lf + c / 2,
                    cy,
                    str(c),
                    ha="center",
                    va="center",
                    color=tc,
                    fontweight="bold",
                    fontsize=9,
                )
        left += np.array(cnts)
    for i, tot in enumerate(left):
        ax.text(tot + 0.4, i, f"всего: {int(tot)}", va="center", fontsize=9, color="#333333")
    ax.set_yticks(y, [ARM_META.get(a, (a, ""))[0].replace("\n", " ") for a in arm_order])
    ax.invert_yaxis()
    task_word = (
        "оцениваемая задача"
        if n_eval_tasks % 10 == 1 and n_eval_tasks % 100 != 11
        else "оцениваемых задач"
    )
    ax.set(
        xlabel=f"Число ошибочных прогонов (из {n_eval_runs} оцениваемых на конфигурацию)",
        title=f"Таксономия ошибок по трассам ({n_eval_tasks} {task_word} × 3 повтора)",
        xlim=(0, max(18, float(np.max(left)) + 6.0)),
    )
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    _save(fig, out_path)


def plot_outcome_coverage_matrix(
    sessions: list[dict[str, Any]],
    behavioral: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Matrix: starting condition x observed SkillFactory session outcome."""
    conditions = [
        ("empty_catalog", "Пустой каталог\n(ожидается CREATE)"),
        ("incomplete_baseline", "Черновик бейзлайна\n(ожидается EXTEND / REUSE)"),
        ("verified_skill", "Проверенный навык\n(ожидается REUSE)"),
        ("near_miss_skill", "Похожий чужой навык\n(не ложный REUSE)"),
        ("missing_tools", "BLOCKED: нет инструментов"),
        ("missing_data", "BLOCKED: нет данных"),
        ("no_access", "BLOCKED: нет прав роли"),
    ]
    outcomes = ["CREATE", "EXTEND", "REUSE", "BLOCKED", "not_ready"]
    grid = np.zeros((len(conditions), len(outcomes)), dtype=int)
    cond_idx = {k: i for i, (k, _) in enumerate(conditions)}
    out_idx = {k: i for i, k in enumerate(outcomes)}

    for s in sessions:
        oc = str(s.get("outcome") or "not_ready")
        if oc in out_idx:
            grid[cond_idx["incomplete_baseline"], out_idx[oc]] += 1
    for b in behavioral:
        cid = str(b.get("condition") or "")
        if not cid:
            case_id = str(b.get("case_id") or "")
            if "create" in case_id:
                cid = "empty_catalog"
            elif "near_miss" in case_id:
                cid = "near_miss_skill"
            elif "reuse" in case_id:
                cid = "verified_skill"
            elif "missing_tools" in case_id:
                cid = "missing_tools"
            elif "missing_data" in case_id:
                cid = "missing_data"
            elif "no_access" in case_id:
                cid = "no_access"
        oc = str(b.get("observed_outcome") or "not_ready")
        if cid in cond_idx and oc in out_idx:
            grid[cond_idx[cid], out_idx[oc]] += 1

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    cmap = plt.get_cmap("YlGn")
    vmax = max(3, int(grid.max()))
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for r in range(grid.shape[0]):
        row_sum = int(grid[r].sum())
        for c in range(grid.shape[1]):
            v = int(grid[r, c])
            if v > 0:
                note = f"n={v}" + ("\n(1 прогон)" if v == 1 else "")
                txt_col = "white" if v >= vmax * 0.65 else "#1f2328"
                ax.text(
                    c,
                    r,
                    note,
                    ha="center",
                    va="center",
                    color=txt_col,
                    fontweight="bold",
                    fontsize=9.5,
                )
            else:
                ax.text(c, r, "0", ha="center", va="center", color="#999999", fontsize=8.5)
        ax.text(
            len(outcomes) - 0.35,
            r,
            f" Σ={row_sum}",
            ha="left",
            va="center",
            fontsize=8.5,
            color="#333333",
        )
    ax.set_xticks(np.arange(len(outcomes)), outcomes, fontsize=9.5, fontweight="bold")
    ax.set_yticks(np.arange(len(conditions)), [lbl for _, lbl in conditions], fontsize=8.8)
    ax.set_xlabel("Наблюдённый исход сессии SkillFactory", fontsize=10)
    ax.set_title("Матрица покрытия режимов SkillFactory (условие старта × исход)", fontsize=12)
    ax.set_xticks(np.arange(-0.5, len(outcomes), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(conditions), 1), minor=True)
    ax.grid(which="minor", color="#cccccc", linestyle="-", linewidth=0.8)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", bottom=False, left=False)
    _save(fig, out_path)


def main() -> int:
    p = argparse.ArgumentParser(description="Generate Stage 2 visual report charts")
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    p.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    p.add_argument(
        "--arms",
        nargs="+",
        default=stand._words("no_skills baseline_v2 fixed_pipeline baseline_v2_notes skillfactory"),
    )
    p.add_argument(
        "--sessions-json", type=Path, default=HERE / "results" / "skillfactory_sessions.json"
    )
    p.add_argument(
        "--behavioral-json", type=Path, default=HERE / "results" / "behavioral_outcomes.json"
    )
    p.add_argument("--drop-qids", nargs="*", default=[])
    a = p.parse_args()
    rc: dict[str, Any] = {"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12}
    rc.update({"axes.titleweight": "bold", "axes.edgecolor": "#cccccc", "axes.grid": True})
    rc.update({"grid.alpha": 0.3, "grid.linestyle": "--", "figure.facecolor": "white"})
    plt.rcParams.update({**rc, "axes.facecolor": "white"})
    a.fig_dir.mkdir(parents=True, exist_ok=True)
    drop = set(a.drop_qids or [])
    arms_data = {
        arm: [
            r
            for r in {(str(r["question_id"]), int(r["repeat"])): r for r in rows}.values()
            if str(r["question_id"]) not in drop
        ]
        for arm in a.arms
        if (rows := stand.read_jsonl(a.run_dir / arm / "runs.jsonl"))
    }
    if not arms_data:
        raise SystemExit(f"No arm runs found in {a.run_dir}")
    order = list(arms_data)
    excl = {
        str(r["question_id"]) for rows in arms_data.values() for r in rows if r.get("service_error")
    }
    plot_accuracy_and_refusal(arms_data, order, excl, a.fig_dir / "stage2_accuracy_refusal.png")
    plot_tokens_and_latency(arms_data, order, excl, a.fig_dir / "stage2_tokens_latency.png")
    plot_error_taxonomy(arms_data, order, excl, a.fig_dir / "stage2_error_taxonomy.png")
    sess = stand.read_json(a.sessions_json, []) if a.sessions_json.is_file() else []
    behav = stand.read_json(a.behavioral_json, []) if a.behavioral_json.is_file() else []
    if sess or behav:
        plot_outcome_coverage_matrix(
            sess if isinstance(sess, list) else [],
            behav if isinstance(behav, list) else [],
            a.fig_dir / "stage2_outcome_matrix.png",
        )
    print(f"Generated charts in {a.fig_dir} for arms={order}, excluded={sorted(excl)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
