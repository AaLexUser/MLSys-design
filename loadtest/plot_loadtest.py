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

    sat_idx = next((i for i, c in enumerate(cs) if c >= 10), None)
    if sat_idx is not None:
        for ax in (ax1, ax2):
            ax.axvspan(sat_idx - 0.35, len(cs) - 0.65, color="#f1f3f5", alpha=0.72, zorder=0)

    # Panel 1: Clean Throughput curves (median of 5 runs)
    gw_rps = [lv["rps_median"] for lv in gw]
    core_rps = [lv["rps_median"] for lv in core] if core is not None else None

    ax1.axhline(50.0, color=MUTED, linestyle=":", linewidth=1.3, label="Цель (50 RPS)")
    ax1.plot(
        xs,
        gw_rps,
        marker="o",
        linewidth=2.3,
        color=BLUE,
        label="Шлюз инференса",
        zorder=4,
    )
    for i, (x, y) in enumerate(zip(xs, gw_rps, strict=True)):
        above = core_rps is not None and y > core_rps[i]
        ax1.annotate(
            f"{y:.0f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 10 if above else -16),
            ha="center",
            fontsize=8.6,
            fontweight="bold",
            color=BLUE,
        )

    top_y = max(gw_rps)
    if core is not None and core_rps is not None:
        top_y = max(top_y, max(core_rps))
        ax1.plot(
            xs,
            core_rps,
            marker="s",
            linewidth=2.3,
            color=TEAL,
            label="Реестр и сервер сессий",
            zorder=4,
        )
        for i, (x, y) in enumerate(zip(xs, core_rps, strict=True)):
            below = gw_rps[i] > y
            ax1.annotate(
                f"{y:.0f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, -17 if below else 9),
                ha="center",
                fontsize=8.6,
                fontweight="bold",
                color=TEAL,
            )

    if sat_idx is not None:
        ax1.text(
            (sat_idx - 0.35 + len(cs) - 0.65) / 2.0,
            top_y * 1.15,
            "Генератор Python (83-89% CPU)",
            ha="center",
            va="top",
            fontsize=8.3,
            color=MUTED,
            style="italic",
        )

    ax1.set_title(
        "Пропускная способность (медиана 5 прогонов)",
        fontsize=11.0,
        fontweight="bold",
        color=INK,
        pad=10,
    )
    ax1.set_xlabel("Параллельные клиенты", fontsize=9.5, color=INK)
    ax1.set_ylabel("Запросов в секунду (RPS)", fontsize=9.5, color=INK)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([str(c) for c in cs])
    ax1.set_ylim(0, top_y * 1.24)
    ax1.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#dee2e6",
        framealpha=0.92,
        fontsize=8.5,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.08),
    )
    _style_ax(ax1)

    # Panel 2: Clean p50 & p95 latency band (no nested chart clutter)
    p50 = [lv["p50_ms_median"] for lv in gw]
    p95 = [lv["p95_ms_median"] for lv in gw]

    ax2.axhline(200.0, color=RED, linestyle=":", linewidth=1.4, label="Порог p95 (200 мс)")
    ax2.fill_between(xs, p50, p95, color=ORANGE, alpha=0.14, zorder=2)
    ax2.plot(xs, p50, marker="o", linewidth=2.2, color=TEAL, label="p50 (через прокси)", zorder=4)
    ax2.plot(xs, p95, marker="s", linewidth=2.3, color=ORANGE, label="p95 (через прокси)", zorder=4)

    for x, y in zip(xs, p95, strict=True):
        if x == 3:
            offset, align = (10, -12), "left"
        elif x == 4:
            offset, align = (0, -16), "center"
        else:
            offset, align = (0, 9), "center"
        ax2.annotate(
            f"{y:.1f}",
            (x, y),
            textcoords="offset points",
            xytext=offset,
            ha=align,
            fontsize=8.6,
            fontweight="bold",
            color="#d9480f",
        )

    ax2.text(
        0.04,
        0.64,
        "Внутри шлюза (сервер 7% CPU)\nкаталог p95 = 1,1 мс, валидация p95 = 3,9 мс",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
        color=MUTED,
    )

    ax2.set_title(
        "Задержка шлюза API (0% ошибок)",
        fontsize=11.0,
        fontweight="bold",
        color=INK,
        pad=10,
    )
    ax2.set_xlabel("Параллельные клиенты", fontsize=9.5, color=INK)
    ax2.set_ylabel("Время ответа (мс)", fontsize=9.5, color=INK)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(c) for c in cs])
    ax2.set_ylim(0, 228.0)
    ax2.legend(frameon=False, fontsize=8.6, loc="upper left")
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Plot SkillFactory load test results as SVG and PNG.")
    p.add_argument("--input", type=Path, default=Path("loadtest/results.json"))
    p.add_argument("--out-dir", type=Path, default=Path("loadtest/figures"))
    args = p.parse_args(argv)
    data = json.loads(args.input.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_control_plane(data, args.out_dir)
    plot_e2e(data, args.out_dir)
    print(f"Generated figures in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
