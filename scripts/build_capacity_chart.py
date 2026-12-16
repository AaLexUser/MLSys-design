from __future__ import annotations

import argparse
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
GRID = "#e6ebf1"


def _clean_ax(ax: Any, axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#c9d1d9")
    ax.spines["bottom"].set_color("#c9d1d9")
    ax.grid(True, axis=axis, linestyle="--", linewidth=0.75, color=GRID, alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK, labelsize=9.4)


def build_capacity_chart(out_dir: Path) -> None:
    fig, (ax_scale, ax_db) = plt.subplots(
        1, 2, figsize=(13.0, 4.6), dpi=160, gridspec_kw={"width_ratios": [1.1, 1.0], "wspace": 0.28}
    )
    fig.patch.set_facecolor("white")

    # Left: Measured RAM scaling vs concurrent sessions (0.75 GB base + 1.5 GB per sandbox)
    sessions = np.arange(1, 16)
    base_gb = np.full_like(sessions, 0.75, dtype=float)
    total_gb = base_gb + sessions * 1.5

    ax_scale.fill_between(
        sessions, 0, base_gb, color=TEAL, alpha=0.85, label="Базовые сервисы (0,8 ГБ по замерам)"
    )
    ax_scale.fill_between(
        sessions,
        base_gb,
        total_gb,
        color=BLUE,
        alpha=0.68,
        label="Песочницы агента (+1,5 ГБ/сессия по замерам)",
    )
    ax_scale.plot(sessions, total_gb, color="#1864ab", linewidth=2.0)

    ax_scale.axhline(8.0, color=TEAL, linestyle="--", linewidth=1.3, alpha=0.9)
    ax_scale.axhline(32.0, color=ORANGE, linestyle="--", linewidth=1.3, alpha=0.9)
    ax_scale.scatter([2, 15], [total_gb[1], total_gb[14]], color=[TEAL, ORANGE], s=55, zorder=5)

    ax_scale.text(
        1.2,
        8.9,
        "Лимит 8 ГБ\n(до 2 сессий)",
        ha="left",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color="#087f5b",
    )
    ax_scale.text(
        15.2,
        32.7,
        "Лимит 32 ГБ (высокий, до 15 сессий)",
        ha="right",
        va="bottom",
        fontsize=8.4,
        fontweight="bold",
        color="#d9480f",
    )
    ax_scale.annotate(
        "3,8 ГБ",
        (2, total_gb[1]),
        textcoords="offset points",
        xytext=(-12, 9),
        ha="left",
        fontsize=8.5,
        fontweight="bold",
        color="#087f5b",
    )
    ax_scale.annotate(
        "23,3 ГБ",
        (15, total_gb[14]),
        textcoords="offset points",
        xytext=(-4, 9),
        ha="right",
        fontsize=8.5,
        fontweight="bold",
        color="#d9480f",
    )

    ax_scale.set_title(
        "Потребление RAM от числа сессий (по замерам)",
        fontsize=10.8,
        fontweight="bold",
        color=INK,
        pad=10,
    )
    ax_scale.set_xlabel("Активные сессии методологов", fontsize=9.4, color=INK)
    ax_scale.set_ylabel("Память (ГБ)", fontsize=9.4, color=INK)
    ax_scale.set_xlim(1, 15.6)
    ax_scale.set_xticks([1, 2, 5, 10, 15])
    ax_scale.set_ylim(0, 38.0)
    ax_scale.set_yticks([0, 8, 16, 24, 32])
    ax_scale.legend(frameon=False, fontsize=8.3, loc="upper left", bbox_to_anchor=(0.0, 0.78))
    _clean_ax(ax_scale, axis="y")

    # Right: Clean Dumbbell comparison (Normal vs High Load, grounded in real microVM measurements)
    rows = [
        ("Процессор", 4, 16, "4 vCPU", "16 vCPU", "×4"),
        ("Память RAM", 8, 32, "8 ГБ", "32 ГБ", "×4"),
        ("Диск SSD", 15, 50, "15 ГБ", "50 ГБ", "×3,3"),
        ("Сеть", 20, 100, "20 Мбит/с", "100 Мбит/с", "×5"),
    ]
    y_pos = np.arange(len(rows))

    for i, (_lbl, norm, peak, norm_txt, peak_txt, mult) in enumerate(rows):
        x_norm = (norm / peak) * 100.0
        x_peak = 100.0
        ax_db.plot(
            [0, 100], [i, i], color="#f1f3f5", linewidth=10, solid_capstyle="round", zorder=1
        )
        ax_db.plot(
            [x_norm, x_peak],
            [i, i],
            color="#ffd8a8",
            linewidth=6.5,
            solid_capstyle="round",
            zorder=2,
        )
        ax_db.scatter([x_norm], [i], color=TEAL, s=120, zorder=4, edgecolors="white", linewidth=1.5)
        ax_db.scatter(
            [x_peak], [i], color=ORANGE, s=120, zorder=4, edgecolors="white", linewidth=1.5
        )
        ax_db.annotate(
            norm_txt,
            (x_norm, i),
            textcoords="offset points",
            xytext=(0, -17),
            ha="center",
            fontsize=8.8,
            fontweight="bold",
            color="#087f5b",
        )
        ax_db.annotate(
            peak_txt,
            (x_peak, i),
            textcoords="offset points",
            xytext=(0, -17),
            ha="center",
            fontsize=8.8,
            fontweight="bold",
            color="#d9480f",
        )
        ax_db.text(
            (x_norm + x_peak) / 2.0,
            i,
            mult,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#d9480f",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#ffa94d"},
            zorder=5,
        )

    ax_db.scatter([], [], color=TEAL, s=80, label="Штатный (до 2 сессий)")
    ax_db.scatter([], [], color=ORANGE, s=80, label="Высокий (до 15 сессий)")

    ax_db.set_yticks(y_pos)
    ax_db.set_yticklabels([r[0] for r in rows], fontsize=9.6, fontweight="bold", color=INK)
    ax_db.invert_yaxis()
    ax_db.set_xlim(-4, 114)
    ax_db.set_ylim(len(rows) - 0.35, -0.7)
    ax_db.set_xticks([])
    ax_db.set_title(
        "Профиль сервера (без GPU)",
        fontsize=11.0,
        fontweight="bold",
        color=INK,
        pad=10,
    )
    ax_db.legend(
        frameon=False,
        fontsize=8.6,
        loc="upper center",
        bbox_to_anchor=(0.48, 1.01),
        ncol=2,
        handletextpad=0.4,
    )
    for sp in ("top", "right", "left", "bottom"):
        ax_db.spines[sp].set_visible(False)
    ax_db.tick_params(axis="y", length=0)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.14)
    fig.savefig(out_dir / "skill-factory-capacity-profile.svg", format="svg", bbox_inches="tight")
    fig.savefig(
        out_dir / "skill-factory-capacity-profile.png", format="png", dpi=180, bbox_inches="tight"
    )
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description="Build vector capacity profile chart.")
    p.add_argument("--out-dir", type=Path, default=Path("docs/diagrams"))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    build_capacity_chart(args.out_dir)
    print(f"Generated capacity chart in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
