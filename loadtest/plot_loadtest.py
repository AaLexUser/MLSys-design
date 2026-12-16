from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

INK = "#1f2328"
MUTED = "#57606a"
BLUE = "#1c7ed6"
TEAL = "#0ca678"
ORANGE = "#f76707"
RED = "#e03131"
GRID = "#e6ebf1"


def _style_ax(ax: Any, axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#c9d1d9")
    ax.spines["bottom"].set_color("#c9d1d9")
    ax.grid(True, axis=axis, linestyle="--", linewidth=0.8, color=GRID, alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK, labelsize=9.5)


def plot_control_plane(data: dict[str, Any], out_dir: Path) -> None:
    gw = data["scenarios"]["gateway_control_plane"]["levels"]
    core_scen = data["scenarios"].get("hub_and_t3_services")
    core = core_scen["levels"] if core_scen else None
    cs = [lv["concurrency"] for lv in gw]
    xs = np.arange(len(cs))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel 1: Throughput on log scale (50 RPS goal, ~1255 RPS gateway plateau, ~9741 RPS core)
    gw_rps = [lv["rps_median"] for lv in gw]
    core_rps = [lv["rps_median"] for lv in core] if core is not None else None

    ax1.axhline(50.0, color=MUTED, linestyle=":", linewidth=1.4, label="Цель (50 RPS)")
    ax1.plot(
        xs,
        gw_rps,
        marker="o",
        linewidth=2.3,
        color=BLUE,
        label="Шлюз API через прокси (1 процесс)",
        zorder=4,
    )
    for x, y in zip(xs, gw_rps, strict=True):
        ax1.annotate(
            f"{y:.0f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, -16),
            ha="center",
            fontsize=8.6,
            fontweight="bold",
            color=BLUE,
        )

    if core is not None and core_rps is not None:
        ax1.plot(
            xs,
            core_rps,
            marker="s",
            linewidth=2.3,
            color=TEAL,
            label="Реестр навыков и сервер сессий",
            zorder=4,
        )
        for x, y in zip(xs, core_rps, strict=True):
            ax1.annotate(
                f"{y:.0f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=8.6,
                fontweight="bold",
                color=TEAL,
            )

    ax1.set_yscale("log")
    ax1.set_yticks([50, 200, 1000, 5000, 10000])
    ax1.set_yticklabels(["50", "200", "1 000", "5 000", "10 000"])
    ax1.set_ylim(30, 22000)
    ax1.set_title(
        "Пропускная способность (38 000 запросов, 0% ошибок)",
        fontsize=10.8,
        fontweight="bold",
        color=INK,
        pad=10,
    )
    ax1.set_xlabel("Параллельные клиенты", fontsize=9.5, color=INK)
    ax1.set_ylabel("Запросов в секунду (RPS, лог. шкала)", fontsize=9.5, color=INK)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([str(c) for c in cs])
    ax1.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#dee2e6",
        framealpha=0.92,
        fontsize=8.3,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.14),
    )
    _style_ax(ax1)

    # Panel 2: Gateway p50 & p95 latency (clean 0..45 ms scale, with 20 ms p50 target)
    p50 = [lv["p50_ms_median"] for lv in gw]
    p95 = [lv["p95_ms_median"] for lv in gw]

    ax2.axhline(
        20.0, color=TEAL, linestyle=":", linewidth=1.4, alpha=0.75, label="Цель p50 (20 мс)"
    )
    ax2.fill_between(xs, p50, p95, color=ORANGE, alpha=0.14, zorder=2)
    ax2.plot(xs, p50, marker="o", linewidth=2.2, color=TEAL, label="Медиана p50", zorder=4)
    ax2.plot(xs, p95, marker="s", linewidth=2.3, color=ORANGE, label="p95 (цель 200 мс)", zorder=4)

    for x, (y50, y95) in enumerate(zip(p50, p95, strict=True)):
        ax2.annotate(
            f"{y95:.1f}",
            (x, y95),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.6,
            fontweight="bold",
            color="#d9480f",
        )
        if x >= 2:
            ax2.annotate(
                f"{y50:.1f}",
                (x, y50),
                textcoords="offset points",
                xytext=(0, -15),
                ha="center",
                fontsize=8.3,
                fontweight="bold",
                color="#087f5b",
            )

    p50_str = f"{p50[-1]:.1f}".replace(".", ",")
    p95_str = f"{p95[-1]:.1f}".replace(".", ",")
    ax2.text(
        0.04,
        0.58,
        f"При 50 клиентах p50 = {p50_str} мс (цель 20 мс)\n"
        f"p95 = {p95_str} мс (в 12,5 раза ниже порога 200 мс)",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        color=MUTED,
    )

    ax2.set_title(
        "Задержка шлюза API через прокси (0% ошибок)",
        fontsize=10.8,
        fontweight="bold",
        color=INK,
        pad=10,
    )
    ax2.set_xlabel("Параллельные клиенты", fontsize=9.5, color=INK)
    ax2.set_ylabel("Время ответа (мс)", fontsize=9.5, color=INK)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(c) for c in cs])
    ax2.set_ylim(0, max(24.5, max(p95) * 1.28))
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style_ax(ax2)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_dir / "loadtest_control_plane.svg", format="svg", bbox_inches="tight")
    fig.savefig(out_dir / "loadtest_control_plane.png", format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_e2e(data: dict[str, Any], out_dir: Path) -> None:
    scen = data["scenarios"].get("e2e_assistant_inference")
    if not scen:
        return
    levels = scen["levels"]
    cs = [lv["concurrency"] for lv in levels]
    xs = np.arange(len(cs))
    p50 = [lv["p50_ms_median"] / 1000.0 for lv in levels]
    p95 = [lv["p95_ms_median"] / 1000.0 for lv in levels]
    rpm_med = [lv["rps_median"] * 60.0 for lv in levels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel 1: Clean p50 / p95 curves + queue zone beyond 4 slots
    over_idx = next((i for i, c in enumerate(cs) if c > 4), None)
    if over_idx is not None:
        ax1.axvspan(over_idx - 0.45, len(cs) - 0.55, color="#fff4e6", alpha=0.85, zorder=0)
        ax1.axvline(over_idx - 0.45, color=ORANGE, linestyle=":", linewidth=1.5)
        ax1.text(
            over_idx + 0.04,
            38.2,
            "Очередь\n> 4 слотов",
            ha="center",
            va="top",
            fontsize=8.4,
            fontweight="bold",
            color="#d9480f",
        )

    ax1.axhline(25.0, color=BLUE, linestyle=":", linewidth=1.4, alpha=0.65, label="Цель p50 (25 с)")
    ax1.fill_between(xs, p50, p95, color=ORANGE, alpha=0.12, zorder=2)
    ax1.plot(xs, p50, marker="o", linewidth=2.3, color=BLUE, label="Медиана p50", zorder=4)
    ax1.plot(xs, p95, marker="s", linewidth=2.3, color=ORANGE, label="p95 (цель 60 с)", zorder=4)

    for i, (y50, y95) in enumerate(zip(p50, p95, strict=True)):
        ax1.annotate(
            f"{y95:.1f} с",
            (i, y95),
            textcoords="offset points",
            xytext=(0, 11 if i == 2 else 9),
            ha="center",
            fontsize=8.6,
            fontweight="bold",
            color="#d9480f",
        )
        ax1.annotate(
            f"{y50:.1f} с",
            (i, y50),
            textcoords="offset points",
            xytext=(0, -15),
            ha="center",
            fontsize=8.4,
            fontweight="bold",
            color=BLUE,
        )

    ax1.set_title(
        "Задержка сквозного инференса (40/40 SHA-256)",
        fontsize=10.8,
        fontweight="bold",
        color=INK,
        pad=10,
    )
    ax1.set_xlabel("Параллельные запросы к ассистенту", fontsize=9.5, color=INK)
    ax1.set_ylabel("Время ответа (с)", fontsize=9.5, color=INK)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([str(c) for c in cs])
    ax1.set_ylim(0, 40.5)
    ax1.legend(frameon=False, fontsize=8.5, loc="lower left")
    _style_ax(ax1)

    # Panel 2: Clean Throughput vs Latency Operating Curve (4 clear points, no stray dots)
    ax2.axhline(60.0, color=RED, linestyle=":", linewidth=1.4, label="Порог p95 (60 с)")

    for i in range(len(cs) - 1):
        ax2.annotate(
            "",
            xy=(rpm_med[i + 1], p95[i + 1]),
            xytext=(rpm_med[i], p95[i]),
            arrowprops={
                "arrowstyle": "->,head_width=0.25,head_length=0.35",
                "color": "#868e96",
                "lw": 1.6,
                "shrinkA": 9,
                "shrinkB": 9,
            },
            zorder=3,
        )

    for c, x_r, y_l in zip(cs, rpm_med, p95, strict=True):
        col = BLUE if c <= 4 else ORANGE
        ax2.scatter([x_r], [y_l], color=col, s=115, edgecolors="white", linewidth=1.6, zorder=5)

    label_offsets = {
        1: (0, 12, "center"),
        2: (0, -24, "center"),
        4: (10, -14, "left"),
        8: (0, 12, "center"),
    }
    for c, x_r, y_l in zip(cs, rpm_med, p95, strict=True):
        dx, dy, ha = label_offsets.get(c, (8, 8, "left"))
        tag = f"c={c} (очередь)" if c > 4 else f"c={c}"
        ax2.annotate(
            f"{tag}\n{x_r:.1f}/мин, {y_l:.1f} с",
            (x_r, y_l),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=8.4,
            fontweight="bold",
            color="#d9480f" if c > 4 else "#1864ab",
        )

    ax2.scatter([], [], color=BLUE, s=65, label="В пределах 4 слотов")
    ax2.scatter([], [], color=ORANGE, s=65, label="Очередь > 4 слотов")

    ax2.set_title(
        "Скорость и задержка p95 (шлюз 1,7% CPU)",
        fontsize=10.8,
        fontweight="bold",
        color=INK,
        pad=10,
    )
    ax2.set_xlabel("Пропускная способность (запросов в минуту)", fontsize=9.5, color=INK)
    ax2.set_ylabel("Задержка p95 (с)", fontsize=9.5, color=INK)
    ax2.set_xlim(1.5, 17.5)
    ax2.set_ylim(8.0, 65.0)
    ax2.legend(frameon=False, fontsize=8.4, loc="upper left", bbox_to_anchor=(0.01, 0.88))
    _style_ax(ax2, axis="both")

    fig.tight_layout(pad=1.6)
    fig.savefig(out_dir / "loadtest_e2e_inference.svg", format="svg", bbox_inches="tight")
    fig.savefig(out_dir / "loadtest_e2e_inference.png", format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_skill_generator(data: dict[str, Any], out_dir: Path) -> None:
    scen = data["scenarios"].get("skill_generator_sessions")
    if not scen:
        return
    levels = scen["levels"]
    cs = [lv["concurrency"] for lv in levels]
    xs = np.arange(len(cs))

    base_gb = [lv["peak_resources"]["skillfactory_base_mem_mb"] / 1024.0 for lv in levels]
    exec_gb = [lv["peak_resources"]["executor_mem_mb"] / 1024.0 for lv in levels]
    sbx_gb = [lv["peak_resources"]["sandboxes_mem_mb"] / 1024.0 for lv in levels]
    tot_gb = [b + e + s for b, e, s in zip(base_gb, exec_gb, sbx_gb, strict=True)]

    prov_med = [lv["provision_s_median"] for lv in levels]
    # Plot LLM exploration latency only for levels within the single-key provider quota (0% err)
    clean_xs = [i for i, lv in enumerate(levels) if lv["error_rate"] == 0.0]
    clean_probe = [levels[i]["first_probe_s_median"] for i in clean_xs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel 1: Real measured stack RAM vs concurrent generator sessions (1, 2, 3)
    w = 0.48
    ax1.axhline(8.0, color=MUTED, linestyle="--", linewidth=1.3, label="Профиль 8 ГБ (штатный)")
    ax1.bar(xs, base_gb, width=w, color=TEAL, label="База SkillFactory (0,8 ГБ)", zorder=3)
    ax1.bar(
        xs,
        exec_gb,
        width=w,
        bottom=base_gb,
        color="#74c0fc",
        label="Контейнер исполнителя (1,2 ГБ)",
        zorder=3,
    )
    bot2 = [b + e for b, e in zip(base_gb, exec_gb, strict=True)]
    ax1.bar(
        xs,
        sbx_gb,
        width=w,
        bottom=bot2,
        color=BLUE,
        label="Песочницы генератора (~1,4 ГБ/шт)",
        zorder=3,
    )
    for x, tot, sbx in zip(xs, tot_gb, sbx_gb, strict=True):
        ax1.annotate(
            f"{tot:.1f} ГБ\n(песочн. {sbx:.1f})",
            (x, tot),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color=INK,
        )

    ax1.set_title(
        "Фактическое потребление RAM генератором навыков",
        fontsize=10.6,
        fontweight="bold",
        color=INK,
        pad=10,
    )
    ax1.set_xlabel("Одновременные сессии генератора", fontsize=9.5, color=INK)
    ax1.set_ylabel("Память (ГБ)", fontsize=9.5, color=INK)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([str(c) for c in cs])
    ax1.set_ylim(0, 9.4)
    ax1.legend(frameon=False, fontsize=8.0, loc="upper left", ncol=2, columnspacing=0.8)
    _style_ax(ax1)

    # Panel 2: Sandbox startup (1..3 sessions) & first assistant probe (1..2 sessions within quota)
    if len(levels) >= 3:
        ax2.axvspan(1.55, 2.45, color="#f1f3f5", alpha=0.75, zorder=0)
        ax2.text(
            2.0,
            52.0,
            "Выше 2 сессий\nлимит квоты ключа\nвнешней модели",
            ha="center",
            va="top",
            fontsize=8.3,
            color=MUTED,
            style="italic",
        )

    ax2.plot(
        xs,
        prov_med,
        marker="o",
        linewidth=2.3,
        color=TEAL,
        label="Поднятие песочницы (3/3 ОК)",
        zorder=4,
    )
    ax2.plot(
        clean_xs,
        clean_probe,
        marker="s",
        linewidth=2.3,
        color=ORANGE,
        label="До первого запуска ассистента (0% ошибок)",
        zorder=4,
    )
    for x, y_p in zip(xs, prov_med, strict=True):
        ax2.annotate(
            f"{y_p:.1f} с",
            (x, y_p),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.6,
            fontweight="bold",
            color="#087f5b",
        )
    for x, y_pr in zip(clean_xs, clean_probe, strict=True):
        ax2.annotate(
            f"{y_pr:.0f} с",
            (x, y_pr),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.6,
            fontweight="bold",
            color="#d9480f",
        )

    ax2.set_title(
        "Старт песочниц и выход на работу с ассистентом",
        fontsize=10.6,
        fontweight="bold",
        color=INK,
        pad=10,
    )
    ax2.set_xlabel("Одновременные сессии генератора", fontsize=9.5, color=INK)
    ax2.set_ylabel("Время (с)", fontsize=9.5, color=INK)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(c) for c in cs])
    ax2.set_ylim(0, 62.0)
    ax2.legend(frameon=False, fontsize=8.3, loc="lower left")
    _style_ax(ax2)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_dir / "loadtest_skill_generator.svg", format="svg", bbox_inches="tight")
    fig.savefig(
        out_dir / "loadtest_skill_generator.png", format="png", dpi=180, bbox_inches="tight"
    )
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Plot SkillFactory load test results as SVG and PNG.")
    p.add_argument("--input", type=Path, default=Path("loadtest/results.json"))
    p.add_argument("--out-dir", type=Path, default=Path("loadtest/figures"))
    args = p.parse_args(argv)
    data = json.loads(args.input.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_control_plane(data, args.out_dir)
    plot_e2e(data, args.out_dir)
    plot_skill_generator(data, args.out_dir)
    print(f"Generated figures in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
