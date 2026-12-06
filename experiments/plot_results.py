from __future__ import annotations

import argparse
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from experiments import evaluate, stand

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
DEFAULT_RUN_DIR, DEFAULT_FIG_DIR = HERE / "out" / "runs", HERE / "figures"
STORY_LABELS = {
    "wikipedia_lookup": "Википедия\n(геометрия)",
    "web_page_extract": "Веб-страницы\n(реквизиты)",
    "chinook_sql_analytics": "Chinook\n(SQL)",
    "admission_excel_lookup": "Приёмная комиссия\n(Excel)",
    "sql_dump_audit": "SQL-дампы\n(аудит)",
    "procurement_excel_audit": "Реестр закупок\n(Excel)",
}
ARM_META = {
    "no_skills": ("Без навыков", "#8c96a5"),
    "baseline_v2": ("Бейзлайн\n(1 вызов)", "#4e79a7"),
    "fixed_pipeline": ("Фикс. конвейер", "#f28e2b"),
    "baseline_v2_notes": ("Бейзлайн +\nбизнес-правила", "#9c755f"),
    "skillfactory": ("SkillFactory", "#2ca06c"),
}
OUTCOME_RU = {
    "CREATE": "создан",
    "EXTEND": "доработан",
    "REUSE": "переиспольз.",
    "BLOCKED": "блокирован",
    "not_ready": "не готов",
}


def _ru(val: float, digits: int = 1) -> str:
    return f"{val:.{digits}f}".replace(".", ",")


def _annotate(ax: Any, bars: Any, labels: list[str], dy: float, **kw: Any) -> None:
    for b, txt in zip(bars, labels, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2, b.get_height() + dy, txt, ha="center", va="bottom", **kw
        )


def _save(fig: Any, out_path: Path) -> None:
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _med(rs: list[dict[str, Any]], fn: Any) -> float:
    return float(statistics.median(fn(r) for r in rs)) if rs else 0.0


def _mean(rs: list[dict[str, Any]], fn: Any) -> float:
    return float(statistics.fmean(fn(r) for r in rs)) if rs else 0.0


def _pct(rs: list[dict[str, Any]], fn: Any, q: float) -> float:
    return float(np.percentile([fn(r) for r in rs], q, method="lower")) if rs else 0.0


def _fmt_steps(v: float) -> str:
    return f"{v:.0f}" if abs(v - round(v)) < 1e-6 else _ru(v, 1)


def plot_accuracy_and_refusal(
    arms_data: dict[str, list[dict[str, Any]]],
    arm_order: list[str],
    excluded_qids: set[str],
    out_path: Path,
) -> None:
    stories = list(STORY_LABELS)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(17.2, 6.0), gridspec_kw={"width_ratios": [1.55, 1.05]}
    )
    x = np.arange(len(stories) + 1)
    n_arms, w = len(arm_order), 0.84 / len(arm_order)
    n_ans_total = 0
    for i, arm in enumerate(arm_order):
        lbl, col = ARM_META.get(arm, (arm, "#555555"))
        ans = [
            r
            for r in arms_data[arm]
            if r["task_type"] == "answer" and r["question_id"] not in excluded_qids
        ]
        n_ans_total = len(ans)
        vals = [
            100.0 * sum(bool(r["correct"]) for r in rs) / len(rs)
            if (rs := [r for r in ans if r["story"] == s])
            else 0.0
            for s in stories
        ]
        vals.append(100.0 * sum(bool(r["correct"]) for r in ans) / len(ans) if ans else 0.0)
        bars = ax1.bar(
            x + (i - (n_arms - 1) / 2.0) * w, vals, w, label=lbl.replace("\n", " "), color=col
        )
        _annotate(ax1, bars, [f"{v:.0f}" for v in vals], 1.3, fontsize=6.8)
    ax1.axvline(len(stories) - 0.5, color="#888888", ls=":", lw=1.2)
    ax1.set(title="Точность ответов по историям настройки и итог (%)", ylim=(0, 115))
    ax1.set_ylabel("Точность, % (среднее по 3 повторам)")
    x_labels = [STORY_LABELS[s] for s in stories] + [f"ИТОГО\n(n={n_ans_total})"]
    ax1.set_xticks(x, x_labels, fontsize=8.0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=True, fontsize=8.4)

    x2, w2, rep_ref, task_ref = np.arange(n_arms), 0.36, [], []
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
    ax2.axhline(
        90.0, color="#d62728", ls="--", lw=1.6, zorder=2, label="Порог защитной метрики (90%)"
    )
    bb = {"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 0.5}
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            txt = f"{_ru(h, 1)}%"
            if 84.0 <= h < 90.0:
                ax2.text(
                    b.get_x() + b.get_width() / 2,
                    h - 2.4,
                    txt,
                    ha="center",
                    va="top",
                    fontsize=7.0,
                    color="white",
                    fontweight="bold",
                    zorder=5,
                )
            else:
                y_pos = max(h + 1.8, 92.5) if h >= 90.0 else h + 1.5
                ax2.text(
                    b.get_x() + b.get_width() / 2,
                    y_pos,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    zorder=5,
                    bbox=bb,
                )
    ax2.set(title='Защитная метрика "Правильные отказы" (%)', ylim=(0, 118))
    ax2.set_ylabel("Доля правильных отказов, %")
    ax2.set_xticks(x2, [ARM_META.get(a, (a, ""))[0] for a in arm_order], fontsize=7.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, fontsize=8.4)
    _save(fig, out_path)


def plot_lift_ci(
    arms_data: dict[str, list[dict[str, Any]]],
    arm_order: list[str],
    excluded_qids: set[str],
    out_path: Path,
    ref_arm: str = "baseline_v2",
) -> None:
    """Horizontal forest plot of accuracy lift vs baseline with 90% story-cluster bootstrap CIs."""
    if ref_arm not in arms_data:
        return
    ref_recs = [evaluate.RunRecord.from_dict(r, ref_arm) for r in arms_data[ref_arm]]
    display_order = [a for a in reversed(arm_order) if a != ref_arm]
    rows: list[tuple[str, str, float, float, float]] = []
    for arm in display_order:
        cand_recs = [evaluate.RunRecord.from_dict(r, arm) for r in arms_data[arm]]
        res = evaluate.cluster_bootstrap_lift(ref_recs, cand_recs, excluded_qids)
        lbl, col = ARM_META.get(arm, (arm, "#555555"))
        lbl_txt = "Фиксированный конвейер" if arm == "fixed_pipeline" else lbl.replace("\n", " ")
        rows.append(
            (
                lbl_txt,
                col,
                100.0 * res["lift"],
                100.0 * res["ci_low"],
                100.0 * res["ci_high"],
            )
        )
    if not rows:
        return

    fig, ax = plt.subplots(figsize=(11.4, 4.1))
    y = np.arange(len(rows))
    ax.axvline(0.0, color="#666666", ls="--", lw=1.2, label="Уровень бейзлайна (0 п.п.)", zorder=2)
    ax.axvline(
        15.0,
        color="#2ca06c",
        ls="--",
        lw=1.5,
        label="Порог масштабирования (+15 п.п.)",
        zorder=2,
    )
    for idx, (lbl, col, lift, lo, hi) in enumerate(rows):
        is_sf = lbl == "SkillFactory"
        ax.hlines(idx, lo, hi, color=col, lw=3.2 if is_sf else 2.6, zorder=3)
        ax.vlines([lo, hi], idx - 0.12, idx + 0.12, color=col, lw=2.0, zorder=3)
        ax.scatter(
            [lift],
            [idx],
            color=col,
            s=155 if is_sf else 95,
            marker="*" if is_sf else "o",
            edgecolors="#222222",
            lw=0.8,
            zorder=5,
        )
        sign = "+" if lift >= 0 else ""
        lo_s = f"+{_ru(lo, 1)}" if lo >= 0 else _ru(lo, 1)
        hi_s = f"+{_ru(hi, 1)}" if hi >= 0 else _ru(hi, 1)
        ax.text(
            hi + 1.8,
            idx,
            f"{sign}{_ru(lift, 1)} п.п. (от {lo_s} до {hi_s})",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold" if is_sf else "normal",
            color="#111111",
            zorder=6,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 1.6},
        )
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9.2)
    ax.invert_yaxis()
    min_x = min(r[3] for r in rows) - 5.0
    max_x = max(r[4] for r in rows) + 34.0
    ax.set_title(
        'Прирост точности к "Бейзлайн (1 вызов)" и 90% доверительные интервалы '
        "(бутстреп по историям)",
        fontsize=11.0,
    )
    ax.set(
        xlabel="Прирост точности ответов к бейзлайну, п.п.",
        xlim=(min_x, max_x),
        ylim=(len(rows) - 0.45, -0.55),
    )
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=True, fontsize=8.4)
    _save(fig, out_path)


def plot_executor_resources(
    arms_data: dict[str, list[dict[str, Any]]],
    arm_order: list[str],
    excluded_qids: set[str],
    out_path: Path,
) -> None:
    """Summary 1x3 chart: assistant tokens, steps, and latency (median + p95) across arms."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.1))
    x = np.arange(len(arm_order))
    arm_labels = [ARM_META.get(a, (a, ""))[0] for a in arm_order]
    colors = [ARM_META.get(a, (a, "#555555"))[1] for a in arm_order]

    med_tok, mean_tok = [], []
    med_stp, mean_stp = [], []
    med_dur, p95_dur = [], []
    for arm in arm_order:
        valid = [r for r in arms_data[arm] if r["question_id"] not in excluded_qids]
        med_tok.append(_med(valid, lambda r: r["tokens"]) / 1e3)
        mean_tok.append(_mean(valid, lambda r: r["tokens"]) / 1e3)
        med_stp.append(_med(valid, lambda r: len(r.get("tool_calls") or [])))
        mean_stp.append(_mean(valid, lambda r: len(r.get("tool_calls") or [])))
        med_dur.append(_med(valid, lambda r: r["duration_ms"]) / 1e3)
        p95_dur.append(_pct(valid, lambda r: r["duration_ms"], 95) / 1e3)

    b1 = ax1.bar(x, med_tok, width=0.58, color=colors, label="Медиана")
    ax1.scatter(x, mean_tok, color="#222222", s=34, zorder=5, label="Среднее")
    for b, mt, av in zip(b1, med_tok, mean_tok, strict=True):
        top = max(mt, av)
        ax1.text(
            b.get_x() + b.get_width() / 2,
            top + 10.0,
            f"{mt:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
        )
    ax1.set(
        title="Расход токенов ассистента (тыс.)",
        ylabel="Тыс. токенов на прогон",
        ylim=(0, max(mean_tok + med_tok) * 1.24),
    )
    ax1.set_xticks(x, arm_labels, fontsize=7.4)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.2)

    b2 = ax2.bar(x, med_stp, width=0.58, color=colors, label="Медиана")
    ax2.scatter(x, mean_stp, color="#222222", s=34, zorder=5, label="Среднее")
    for b, ms, av in zip(b2, med_stp, mean_stp, strict=True):
        top = max(ms, av)
        ax2.text(
            b.get_x() + b.get_width() / 2,
            top + 0.25,
            _fmt_steps(ms),
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax2.set(
        title="Число шагов ассистента",
        ylabel="Вызовов инструментов на прогон",
        ylim=(0, max(mean_stp + med_stp) * 1.26),
    )
    ax2.set_xticks(x, arm_labels, fontsize=7.4)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.2)

    w3 = 0.36
    bm = ax3.bar(x - w3 / 2, med_dur, w3, color="#4e79a7", label="Медиана")
    bp = ax3.bar(
        x + w3 / 2, p95_dur, w3, color="#e15759", alpha=0.85, label="95-й перцентиль (p95)"
    )
    _annotate(ax3, bm, [f"{v:.0f} с" for v in med_dur], 2.5, fontsize=7.5)
    _annotate(ax3, bp, [f"{v:.0f} с" for v in p95_dur], 2.5, fontsize=7.5, fontweight="bold")
    ax3.set(
        title="Время ответа ассистента (с)",
        ylabel="Секунды на прогон",
        ylim=(0, max(p95_dur) * 1.22),
    )
    ax3.set_xticks(x, arm_labels, fontsize=7.4)
    ax3.legend(loc="upper right", frameon=True, fontsize=8.2)
    _save(fig, out_path)


def plot_resources_by_story(
    arms_data: dict[str, list[dict[str, Any]]],
    arm_order: list[str],
    excluded_qids: set[str],
    out_path: Path,
) -> None:
    """Stacked 3x1 chart: tokens, steps, latency by story with hatching for <50% accuracy arms."""
    stories = list(STORY_LABELS)
    fig, axes = plt.subplots(3, 1, figsize=(14.2, 10.4), sharex=True)
    x = np.arange(len(stories) + 1)
    labels = [STORY_LABELS[s] for s in stories] + ["ИТОГО\n(медиана)"]
    n_arms, w = len(arm_order), 0.84 / len(arm_order)

    for i, arm in enumerate(arm_order):
        lbl, col = ARM_META.get(arm, (arm, "#555555"))
        valid = [r for r in arms_data[arm] if r["question_id"] not in excluded_qids]
        gs = [[r for r in valid if r["story"] == s] for s in stories] + [valid]
        low_acc = []
        for g in gs:
            ans = [r for r in g if r["task_type"] == "answer"]
            acc = sum(bool(r["correct"]) for r in ans) / len(ans) if ans else 1.0
            low_acc.append(acc < 0.5)
        tv = [_med(g, lambda r: r["tokens"]) / 1e3 for g in gs]
        sv = [_med(g, lambda r: len(r.get("tool_calls") or [])) for g in gs]
        dv = [_med(g, lambda r: r["duration_ms"]) / 1e3 for g in gs]
        series = (
            (tv, [f"{v:.0f}" for v in tv], 8.0),
            (sv, [_fmt_steps(v) for v in sv], 0.18),
            (dv, [f"{v:.0f}" for v in dv], 1.4),
        )
        off = (i - (n_arms - 1) / 2.0) * w
        for ax, (vals, lbls, dy) in zip(axes, series, strict=True):
            bars = ax.bar(x + off, vals, w, label=lbl.replace("\n", " "), color=col)
            for b, is_low in zip(bars, low_acc, strict=True):
                if is_low:
                    b.set_hatch("///")
                    b.set_alpha(0.50)
                    b.set_edgecolor("#333333")
            _annotate(ax, bars, lbls, dy, fontsize=6.9 if ax is axes[0] else 7.2)

    specs = (
        ("Медианный расход токенов ассистента по историям (тыс.)", "Тыс. токенов", 500.0),
        ("Медианное число шагов ассистента по историям", "Вызовов инструментов", 10.5),
        ("Медианное время ответа ассистента по историям (с)", "Секунды", 65.0),
    )
    for ax, (title, ylabel, ymin) in zip(axes, specs, strict=True):
        ax.axvline(len(stories) - 0.5, color="#888888", ls=":", lw=1.2)
        ax.set(title=title, ylabel=ylabel, ylim=(0, max(ymin, ax.get_ylim()[1] * 1.18)))
    axes[-1].set_xticks(x, labels, fontsize=8.8)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    hatch_patch = mpatches.Patch(
        facecolor="#dddddd",
        edgecolor="#333333",
        hatch="///",
        alpha=0.65,
        label="Штриховка: точность <50% (быстрый сбой)",
    )
    handles.append(hatch_patch)
    leg_labels.append("Штриховка: точность <50% (быстрый сбой)")
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=True,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff_pareto(
    arms_data: dict[str, list[dict[str, Any]]],
    arm_order: list[str],
    excluded_qids: set[str],
    out_path: Path,
) -> None:
    """1x2 accuracy vs assistant tokens and accuracy vs assistant steps trade-off plot."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0))
    pts: dict[str, tuple[float, float, float]] = {}
    for arm in arm_order:
        valid = [r for r in arms_data[arm] if r["question_id"] not in excluded_qids]
        ans = [r for r in valid if r["task_type"] == "answer"]
        acc = 100.0 * sum(bool(r["correct"]) for r in ans) / len(ans) if ans else 0.0
        tok = _med(valid, lambda r: r["tokens"]) / 1e3
        stp = _med(valid, lambda r: len(r.get("tool_calls") or []))
        pts[arm] = (acc, tok, stp)

    offsets_tok = {
        "no_skills": (-12, -28),
        "baseline_v2": (18, -28),
        "fixed_pipeline": (0, -28),
        "baseline_v2_notes": (0, 12),
        "skillfactory": (-8, -32),
    }
    offsets_stp = {
        "no_skills": (-6, -28),
        "baseline_v2": (-38, 8),
        "fixed_pipeline": (6, -28),
        "baseline_v2_notes": (-8, 12),
        "skillfactory": (-6, -32),
    }
    for arm in arm_order:
        lbl, col = ARM_META.get(arm, (arm, "#555555"))
        acc, tok, stp = pts[arm]
        is_sf = arm == "skillfactory"
        sz = 160 if is_sf else 110
        mk = "*" if is_sf else "o"
        ax1.scatter(
            [tok], [acc], s=sz, color=col, marker=mk, edgecolors="#222222", lw=0.8, zorder=5
        )
        ax2.scatter(
            [stp], [acc], s=sz, color=col, marker=mk, edgecolors="#222222", lw=0.8, zorder=5
        )
        short = lbl.replace("\n", " ")
        ax1.annotate(
            f"{short}\n({_ru(acc, 1)}%, {tok:.0f} тыс.)",
            (tok, acc),
            textcoords="offset points",
            xytext=offsets_tok.get(arm, (0, 10)),
            ha="center",
            fontsize=7.6,
            fontweight="bold" if is_sf else "normal",
        )
        ax2.annotate(
            f"{short}\n({_ru(acc, 1)}%, {_fmt_steps(stp)} шаг.)",
            (stp, acc),
            textcoords="offset points",
            xytext=offsets_stp.get(arm, (0, 10)),
            ha="center",
            fontsize=7.6,
            fontweight="bold" if is_sf else "normal",
        )

    if {"baseline_v2", "baseline_v2_notes", "skillfactory"} <= set(pts):
        a_b, t_b, s_b = pts["baseline_v2"]
        a_n, t_n, s_n = pts["baseline_v2_notes"]
        a_s, t_s, s_s = pts["skillfactory"]
        kw_arr = {"arrowstyle": "->", "lw": 1.3, "ls": "--", "color": "#555555"}
        ax1.annotate("", xy=(t_n, a_n), xytext=(t_b, a_b), arrowprops=kw_arr)
        ax1.annotate(
            "", xy=(t_s, a_s), xytext=(t_n, a_n), arrowprops={**kw_arr, "color": "#2ca06c"}
        )
        ax2.annotate("", xy=(s_n, a_n), xytext=(s_b, a_b), arrowprops=kw_arr)
        ax2.annotate(
            "", xy=(s_s, a_s), xytext=(s_n, a_n), arrowprops={**kw_arr, "color": "#2ca06c"}
        )

    toks = [v[1] for v in pts.values()]
    stps = [v[2] for v in pts.values()]
    ax1.set(
        title="Точность и расход токенов (лучше: выше и левее)",
        xlabel="Медиана токенов ассистента (тыс.)",
        ylabel="Точность ответов, %",
        xlim=(min(toks) - 48, max(toks) + 48),
        ylim=(50, 111),
    )
    ax2.set(
        title="Точность и число шагов (лучше: выше и левее)",
        xlabel="Медиана шагов ассистента (вызовов инструментов)",
        ylabel="Точность ответов, %",
        xlim=(min(stps) - 1.2, max(stps) + 1.3),
        ylim=(50, 111),
    )
    _save(fig, out_path)


def plot_error_taxonomy(
    arms_data: dict[str, list[dict[str, Any]]],
    arm_order: list[str],
    excluded_qids: set[str],
    out_path: Path,
) -> None:
    cats = (
        ("wrong_synthesis", "Неверная логика / сборка ответа", "#e15759"),
        ("premature_data_access", "Обращение к данным до отказа по доступу", "#9e2a2b"),
        ("tool_call_error", "Ошибка вызова инструмента", "#f28e2b"),
        ("no_skill_applied", "Навык не применён", "#b07aa1"),
        ("wrong_tool_or_filter", "Неверный инструмент / фильтр", "#edc948"),
        ("unjustified_refusal", "Необоснованный отказ", "#76b7b2"),
    )
    fig, ax = plt.subplots(figsize=(11.2, 4.9))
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


def plot_sessions_cost(
    sf_sessions: list[dict[str, Any]],
    fp_sessions: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """1x2 chart: skill-creation session duration (min) and assistant runs by story."""
    stories = list(STORY_LABELS)
    sf_by = {str(s.get("story")): s for s in sf_sessions}
    fp_by = {str(s.get("story")): s for s in fp_sessions}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))
    x, w = np.arange(len(stories)), 0.36
    sf_min = [float((sf_by.get(s) or {}).get("duration_s") or 0.0) / 60.0 for s in stories]
    fp_min = [float((fp_by.get(s) or {}).get("duration_s") or 0.0) / 60.0 for s in stories]
    sf_runs = [int((sf_by.get(s) or {}).get("executor_runs") or 0) for s in stories]
    fp_runs = [int((fp_by.get(s) or {}).get("executor_runs") or 0) for s in stories]
    sf_oc = [str((sf_by.get(s) or {}).get("outcome") or "not_ready") for s in stories]

    b_fp1 = ax1.bar(x - w / 2, fp_min, w, color="#f28e2b", label="Фикс. конвейер")
    b_sf1 = ax1.bar(x + w / 2, sf_min, w, color="#2ca06c", label="SkillFactory")
    for b, oc in zip(b_sf1, sf_oc, strict=True):
        if oc == "not_ready":
            b.set_color("#b07aa1")
            b.set_hatch("///")
    _annotate(ax1, b_fp1, [_ru(v, 1) for v in fp_min], 0.5, fontsize=7.6)
    _annotate(
        ax1,
        b_sf1,
        [f"{_ru(v, 1)}\n{OUTCOME_RU.get(oc, oc)}" for v, oc in zip(sf_min, sf_oc, strict=True)],
        0.5,
        fontsize=7.3,
        fontweight="bold",
    )
    ax1.set(
        title="Длительность сессии создания навыка (мин)",
        ylabel="Минуты",
        ylim=(0, max(sf_min + fp_min + [25.0]) * 1.25),
    )
    ax1.set_xticks(x, [STORY_LABELS[s] for s in stories], fontsize=8.0)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.4)

    b_fp2 = ax2.bar(x - w / 2, fp_runs, w, color="#f28e2b", label="Фикс. конвейер")
    b_sf2 = ax2.bar(x + w / 2, sf_runs, w, color="#2ca06c", label="SkillFactory")
    for b, oc in zip(b_sf2, sf_oc, strict=True):
        if oc == "not_ready":
            b.set_color("#b07aa1")
            b.set_hatch("///")
    ax2.axhline(40, color="#d62728", ls="--", lw=1.4, label="Лимит 40 запусков")
    _annotate(ax2, b_fp2, [str(v) for v in fp_runs], 0.7, fontsize=8.0)
    _annotate(ax2, b_sf2, [str(v) for v in sf_runs], 0.7, fontsize=8.0, fontweight="bold")
    ax2.set(
        title="Запуски ассистента за сессию создания навыка",
        ylabel="Запусков ассистента",
        ylim=(0, max(sf_runs + fp_runs + [42]) * 1.15),
    )
    ax2.set_xticks(x, [STORY_LABELS[s] for s in stories], fontsize=8.0)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.4)
    _save(fig, out_path)


def plot_outcome_coverage_matrix(
    sessions: list[dict[str, Any]],
    behavioral: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Matrix: starting condition x actual SkillFactory session outcome."""
    conditions = [
        ("empty_catalog", "Пустой каталог (основная серия)\n(ожидается создание нового)"),
        (
            "incomplete_baseline",
            "Навык бейзлайна в каталоге\n(ожидается доработка / переиспользование)",
        ),
        ("verified_skill", "Проверенный навык в каталоге\n(ожидается переиспользование)"),
        ("near_miss_skill", "Похожий чужой навык\n(ожидается создание нового)"),
        ("missing_tools", "Блокировка: нет инструментов"),
        ("missing_data", "Блокировка: нет данных"),
        ("no_access", "Блокировка: нет доступа"),
    ]
    outcomes = ["CREATE", "EXTEND", "REUSE", "BLOCKED", "not_ready"]
    outcome_labels = [
        "Создание\n(CREATE)",
        "Доработка\n(EXTEND)",
        "Переиспольз.\n(REUSE)",
        "Блокировка\n(BLOCKED)",
        "Не готов",
    ]
    grid = np.zeros((len(conditions), len(outcomes)), dtype=int)
    cond_idx = {k: i for i, (k, _) in enumerate(conditions)}
    out_idx = {k: i for i, k in enumerate(outcomes)}

    for s in sessions:
        oc = str(s.get("outcome") or "not_ready")
        cid = str(s.get("condition") or "empty_catalog")
        if cid in cond_idx and oc in out_idx:
            grid[cond_idx[cid], out_idx[oc]] += 1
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

    fig, ax = plt.subplots(figsize=(11.2, 5.5))
    cmap = plt.get_cmap("YlGn")
    vmax = max(3, int(grid.max()))
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for r in range(grid.shape[0]):
        row_sum = int(grid[r].sum())
        for c in range(grid.shape[1]):
            v = int(grid[r, c])
            if v > 0:
                note = f"n={v}" + ("\n(1 сессия)" if v == 1 else "")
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
    ax.set_xticks(np.arange(len(outcomes)), outcome_labels, fontsize=9.0, fontweight="bold")
    ax.set_yticks(np.arange(len(conditions)), [lbl for _, lbl in conditions], fontsize=8.5)
    ax.set_xlabel("Фактический исход сессии SkillFactory", fontsize=10)
    ax.set_title("Матрица режимов SkillFactory (условие старта × исход)", fontsize=12)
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
        "--fp-sessions-json", type=Path, default=HERE / "results" / "fixed_pipeline_sessions.json"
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
    plot_lift_ci(arms_data, order, excl, a.fig_dir / "stage2_lift_ci.png")
    plot_executor_resources(arms_data, order, excl, a.fig_dir / "stage2_executor_resources.png")
    plot_resources_by_story(arms_data, order, excl, a.fig_dir / "stage2_resources_by_story.png")
    plot_tradeoff_pareto(arms_data, order, excl, a.fig_dir / "stage2_tradeoff_pareto.png")
    plot_error_taxonomy(arms_data, order, excl, a.fig_dir / "stage2_error_taxonomy.png")
    sess = stand.read_json(a.sessions_json, []) if a.sessions_json.is_file() else []
    fp_sess = stand.read_json(a.fp_sessions_json, []) if a.fp_sessions_json.is_file() else []
    behav = stand.read_json(a.behavioral_json, []) if a.behavioral_json.is_file() else []
    if sess:
        plot_sessions_cost(
            sess if isinstance(sess, list) else [],
            fp_sess if isinstance(fp_sess, list) else [],
            a.fig_dir / "stage2_sessions_cost.png",
        )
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
