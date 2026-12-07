"""Build the two README figures from the CSVs in reports/figures/ (values taken from reports/experiment_log.md).

Run from the project root: python reports/make_figures.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parent / "figures"
BASELINE_PUBLIC = 0.5935
MIN_GAIN = 0.002

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
KEPT = "#257de0"
DROPPED = "#9a9a9a"
REFERENCE = "#f47230"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
    "ytick.color": TEXT, "axes.titlecolor": TEXT, "figure.facecolor": "white", "axes.facecolor": "white",
})


def read(name: str) -> list[dict]:
    with open(FIG_DIR / name, newline="") as f:
        return list(csv.DictReader(f))


def holdout_figure() -> None:
    rows = sorted(read("holdout_vs_b2.csv"), key=lambda r: float(r["delta"]))
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=150)
    colors = {"kept": KEPT, "dropped": DROPPED, "reference": REFERENCE}
    for y, r in enumerate(rows):
        d, lo, hi = float(r["delta"]), float(r["ci_low"]), float(r["ci_high"])
        c = colors[r["outcome"]]
        ax.plot([lo * 1e3, hi * 1e3], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(d * 1e3, y, "o", ms=7, color=c, mec="white", mew=1.5, zorder=3)
    labels = [r["change"] + (" *" if r["judge"] == "fold 0 rest" else "") for r in rows]
    ax.set_yticks(range(len(rows)), labels)
    ax.axvline(0, color=TEXT_2, lw=1)
    ax.axvline(MIN_GAIN * 1e3, color=TEXT_2, lw=1, ls=(0, (3, 3)))
    ax.text(MIN_GAIN * 1e3 + 0.15, 4.5, "+0.002: smallest gain\ntreated as real", color=TEXT_2,
            fontsize=8.5, va="center")
    ax.set_xlabel("Change in holdout weighted Pearson vs the first full GRU run\n(×10⁻³, dot = estimate, line = 95% bootstrap CI)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], marker="o", ls="", color=colors[k], ms=7, label=lab)
               for k, lab in (("kept", "kept"), ("dropped", "dropped"), ("reference", "seed-noise control"))]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=9)
    ax.set_title("What changed the score: one change at a time", loc="left", fontsize=12, pad=10)
    fig.text(0.01, 0.01, "* judged on the 1,822 fold-0 sequences not used for check-ups (the run trained on valid)",
             color=TEXT_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG_DIR / "experiments_holdout.png")
    plt.close(fig)


def leaderboard_figure() -> None:
    rows = read("public_leaderboard.csv")
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=150)
    ys = list(range(len(rows)))[::-1]
    scores = [float(r["public_wp"]) for r in rows]
    best = max(range(len(rows)), key=lambda i: scores[i])
    for y, s in zip(ys, scores):
        ax.plot([BASELINE_PUBLIC, s], [y, y], color=GRID, lw=2, solid_capstyle="round", zorder=1)
        ax.plot(s, y, "o", ms=8, color=KEPT, mec="white", mew=1.5, zorder=3)
    for i in (0, best, len(rows) - 1):
        ax.text(scores[i] + 0.0012, ys[i], f"{scores[i]:.4f}", va="center", color=TEXT, fontsize=9)
    ax.axvline(BASELINE_PUBLIC, color=TEXT_2, lw=1, ls=(0, (3, 3)))
    ax.text(BASELINE_PUBLIC + 0.0008, -0.85, f"organisers' GRU baseline ≈ {BASELINE_PUBLIC}",
            color=TEXT_2, fontsize=8.5, va="center")
    ax.set_ylim(-1.2, len(rows) - 0.5)
    ax.set_yticks(ys, [f"{r['date'][5:]}  {r['submission']}" for r in rows])
    ax.set_xlim(BASELINE_PUBLIC - 0.004, 0.662)
    ax.set_xlabel("Public leaderboard score (weighted Pearson)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Public leaderboard, upload by upload", loc="left", fontsize=12, pad=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "public_leaderboard.png")
    plt.close(fig)


if __name__ == "__main__":
    holdout_figure()
    leaderboard_figure()
    print("wrote", FIG_DIR / "experiments_holdout.png", "and", FIG_DIR / "public_leaderboard.png")
