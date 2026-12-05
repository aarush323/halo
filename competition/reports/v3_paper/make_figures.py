#!/usr/bin/env python3
"""Headline figures for the v3 paper: Base Gemma against V3 epoch 1.

Every bar length is read from the run file printed under the figure. Nothing is
typed in by hand, so a rerun after a new eval picks up the new numbers.

Run from anywhere:

    python3 competition/reports/v3_paper/make_figures.py

Outputs land next to this file unless --out-dir says otherwise. The four names
below are new, so the script never overwrites fig_pipeline, fig_headline,
fig_deltas, fig_bylevel or fig_computeval.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

BLUE = "#3B6FF0"
TEAL = "#2ED3C1"
INK = "#1A1A1A"
MUTED = "#6B7280"

REPO = Path(__file__).resolve().parents[3]

KB197 = "runs/wave3b/rft/kb_eval_v3/comparison.json"
DEV48_BASE = "runs/wave3b/dev48-vllm-r01-01/eval_kernels_base.json"
DEV48_V3 = "runs/wave3b/rft/dev_eval_v3/ck127/kernels.json"
CE24 = "runs/wave3b/rft/compute_eval_v3/v3-ck127-full24/report.json"
CE24_CONFIG = "competition/configs/compute_eval_diagnostic.json"

KB_METRICS = [
    ("compiled", "Compiled"),
    ("correct", "Correct"),
    ("fast_gt_1x", "Faster than reference"),
    ("fast_gt_1_5x", "Above 1.5x"),
]

CE_METRICS = [
    ("extracted", "Code extracted"),
    ("compiled", "Compiled"),
    ("passed", "Passed"),
]

FIG_W = 3.9
FIG_H = 2.8
AXES_RECT = (0.37, 0.13, 0.60, 0.58)
BAR_HEIGHT = 0.34
BAR_OFFSET = 0.20


def load(rel):
    with open(REPO / rel) as handle:
        return json.load(handle)


def dev48_counts(rel):
    """Count the four headline metrics from the per-task rows of one dev48 file."""
    rows = load(rel)["tasks"]
    return {
        "compiled": sum(1 for r in rows if r.get("compiled")),
        "correct": sum(1 for r in rows if r.get("correct")),
        "fast_gt_1x": sum(1 for r in rows if r.get("correct") and (r.get("speedup") or 0) > 1.0),
        "fast_gt_1_5x": sum(1 for r in rows if r.get("correct") and (r.get("speedup") or 0) > 1.5),
    }


def rounded_bar(ax, y_center, width, m_aspect, radius, color):
    """Draw one horizontal bar with rounded ends, or nothing when the value is zero."""
    if width <= 0:
        return
    radius = min(radius, 0.45 * width)
    y_radius = radius * m_aspect
    if y_radius > 0.45 * BAR_HEIGHT:
        radius *= (0.45 * BAR_HEIGHT) / y_radius
    ax.add_patch(
        FancyBboxPatch(
            (0.0, y_center - BAR_HEIGHT / 2.0),
            width,
            BAR_HEIGHT,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            mutation_aspect=m_aspect,
            facecolor=color,
            edgecolor="none",
            zorder=3,
            clip_on=False,
        )
    )


def grouped_bars(ax, labels, base_vals, v3_vals):
    """Lay out the paired bars and return the geometry the caller needs for labels."""
    n = len(labels)
    centers = [n - 1 - g for g in range(n)]
    xmax = max(max(base_vals), max(v3_vals)) * 1.16

    ax.set_xlim(0.0, xmax)
    ax.set_ylim(-0.55, n - 1 + 0.55)

    pos = ax.get_position()
    px_per_x = pos.width * FIG_W / (xmax - 0.0)
    px_per_y = pos.height * FIG_H / ((n - 1 + 0.55) - (-0.55))
    m_aspect = px_per_x / px_per_y
    radius = 0.42 * BAR_HEIGHT * px_per_y / px_per_x

    for center, base, v3 in zip(centers, base_vals, v3_vals, strict=True):
        rounded_bar(ax, center + BAR_OFFSET, base, m_aspect, radius, BLUE)
        rounded_bar(ax, center - BAR_OFFSET, v3, m_aspect, radius, TEAL)

    ax.set_yticks(centers)
    ax.set_yticklabels(labels)
    ax.set_xticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6, labelsize=8, labelcolor=INK)
    return centers, xmax


def value_labels(ax, centers, base_vals, v3_vals, xmax):
    pad = 0.014 * xmax
    for center, base, v3 in zip(centers, base_vals, v3_vals, strict=True):
        ax.text(base + pad, center + BAR_OFFSET, str(base), va="center", ha="left",
                fontsize=8, color=INK, zorder=4)
        ax.text(v3 + pad, center - BAR_OFFSET, str(v3), va="center", ha="left",
                fontsize=8, color=INK, zorder=4)


def frame(fig, title, sources):
    fig.text(0.02, 0.94, title, fontsize=9.5, fontweight="bold", color=INK,
             ha="left", va="top")
    handles = [
        Patch(facecolor=BLUE, edgecolor="none", label="Base Gemma"),
        Patch(facecolor=TEAL, edgecolor="none", label="V3 epoch 1"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.855), ncol=2,
               frameon=False, fontsize=8, handlelength=1.0, handleheight=0.9,
               columnspacing=1.6, handletextpad=0.5, borderpad=0.0)
    fig.text(0.02, 0.035, sources, fontsize=6, color=MUTED, ha="left", va="bottom",
             linespacing=1.35)


def render(title, labels, base_vals, v3_vals, sources, out_stem):
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
    ax = fig.add_axes(AXES_RECT)
    ax.set_facecolor("white")
    centers, xmax = grouped_bars(ax, labels, base_vals, v3_vals)
    value_labels(ax, centers, base_vals, v3_vals, xmax)
    frame(fig, title, sources)
    fig.savefig(out_stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, facecolor="white")
    plt.close(fig)
    return out_stem


def figure_kb197(out_dir):
    data = load(KB197)
    base = data["counts"]["base"]
    v3 = data["counts"]["v3"]
    labels = [name for _, name in KB_METRICS]
    return render(
        "KernelBench-Verified \u00b7 197 tasks on H200",
        labels,
        [base[key] for key, _ in KB_METRICS],
        [v3[key] for key, _ in KB_METRICS],
        f"Source: {KB197}",
        out_dir / "fig_kb197",
    )


def figure_kb_level2(out_dir):
    data = load(KB197)
    base = data["by_level"]["level2"]["base"]
    v3 = data["by_level"]["level2"]["v3"]
    labels = [name for _, name in KB_METRICS]
    return render(
        "KernelBench-Verified level 2 \u00b7 97 tasks on H200",
        labels,
        [base[key] for key, _ in KB_METRICS],
        [v3[key] for key, _ in KB_METRICS],
        f"Source: {KB197} (by_level.level2)",
        out_dir / "fig_kb_level2",
    )


def figure_dev48(out_dir):
    base = dev48_counts(DEV48_BASE)
    v3 = dev48_counts(DEV48_V3)
    labels = [name for _, name in KB_METRICS]
    return render(
        "dev48 under our prompt \u00b7 48 tasks",
        labels,
        [base[key] for key, _ in KB_METRICS],
        [v3[key] for key, _ in KB_METRICS],
        f"Sources: {DEV48_BASE}\n{DEV48_V3}",
        out_dir / "fig_dev48",
    )


def figure_ce24(out_dir):
    data = load(CE24)
    base = data["arms"]["base_think_on"]
    v3 = data["arms"]["v3_think_on"]
    labels = [name for _, name in CE_METRICS]
    return render(
        "NVIDIA ComputeEval \u00b7 fixed 24-task set",
        labels,
        [base[key] for key, _ in CE_METRICS],
        [v3[key] for key, _ in CE_METRICS],
        f"Source: {CE24}\nTask IDs pinned in {CE24_CONFIG}",
        out_dir / "fig_ce24",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=Path(__file__).resolve().parent,
                        type=Path, help="where the PDF and PNG pairs are written")
    args = parser.parse_args()

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for builder in (figure_kb197, figure_kb_level2, figure_dev48, figure_ce24):
        print("wrote", builder(args.out_dir))


if __name__ == "__main__":
    main()
