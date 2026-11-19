"""Plot test accuracy and output error against sparsity for the baseline sweep.

Run:  .venv/bin/python experiments/plot_baselines.py [path/to/results.csv]
"""
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evaluate import read_rows
from train_nets import CBS_NAME

CSV = ROOT / "results" / "baselines.csv"
OUT_DIR = ROOT / "results"

METHOD_STYLES = {"random": ("#2a78d6", "o"), "magnitude": ("#eb6834", "s"),
                 "wanda": ("#1baf7a", "^"), "greedy": ("#eda100", "D")}
MODE_TITLES = {("none", "False"): "no fix", ("none", "True"): "fix",
               ("simple", "False"): "sequential", ("simple", "True"): "sequential + fix",
               ("error_correcting", "True"): "error-correcting + fix"}
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"


def network_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["net"] == CBS_NAME:
            groups["cbs_mnist"].append(row)
        elif row["dataset"] == "mnist14":
            groups["tiny_mnist14"].append(row)
        elif row["hidden"] == "128-64" and row["activation"] == "relu":
            groups[f"{row['dataset']}_relu128"].append(row)
    return groups


def mode_of(row):
    return row["sequential"], row["fix"]


def mean_std(values):
    values = torch.tensor(values, dtype=torch.float64)
    return values.mean().item(), (values.std().item() if len(values) > 1 else 0.0)


def plot_method(ax, rows, column, method):
    """Draw one method's mean line and std band, and return where the line ends."""
    by_sparsity = defaultdict(list)
    for row in rows:
        by_sparsity[float(row["sparsity"])].append(float(row[column]))

    sparsities = sorted(by_sparsity)
    stats = [mean_std(by_sparsity[sparsity]) for sparsity in sparsities]
    x = [100 * sparsity for sparsity in sparsities]
    means = [mean for mean, _ in stats]

    color, marker = METHOD_STYLES[method]
    ax.plot(x, means, color=color, marker=marker, lw=2, ms=6, label=method,
            markeredgecolor="white", markeredgewidth=1)
    ax.fill_between(x, [mean - std for mean, std in stats], [mean + std for mean, std in stats],
                    color=color, alpha=0.15, lw=0)
    return x[-1], means[-1], method


def label_line_ends(ax, ends, min_gap_px=12):
    placed = sorted((ax.transData.transform((x, y))[1], x, y, text) for x, y, text in ends)
    previous = -float("inf")
    for y_px, x, y, text in placed:
        target = max(y_px, previous + min_gap_px)
        ax.annotate(text, (x, y), xytext=(8, target - y_px), textcoords="offset pixels",
                    va="center", fontsize=8, color=TEXT)
        previous = target


def style_axes(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def plot_mode(ax_acc, ax_err, rows, title, label_lines):
    dense_acc = mean_std([float(row["dense_acc"]) for row in rows])[0]
    ax_acc.axhline(dense_acc, color=MUTED, lw=1, ls="--")

    acc_ends, err_ends = [], []
    for method in METHOD_STYLES:
        method_rows = [row for row in rows if row["method"] == method]
        if method_rows:
            acc_ends.append(plot_method(ax_acc, method_rows, "test_acc", method))
            err_ends.append(plot_method(ax_err, method_rows, "output_error_total", method))

    ax_acc.set_title(title, fontsize=10, color=TEXT)
    ax_err.set_yscale("log")
    if label_lines:
        label_line_ends(ax_acc, acc_ends)
        label_line_ends(ax_err, err_ends)
    ax_err.set_xlabel("sparsity (%)", color=MUTED)
    style_axes(ax_acc)
    style_axes(ax_err)


def plot_group(group, rows, path):
    modes = [mode for mode in MODE_TITLES if any(mode_of(row) == mode for row in rows)]
    fig, axes = plt.subplots(2, len(modes), figsize=(3.3 * len(modes) + 0.8, 6.2),
                             sharex=True, sharey="row", squeeze=False)
    for col, mode in enumerate(modes):
        mode_rows = [row for row in rows if mode_of(row) == mode]
        plot_mode(axes[0, col], axes[1, col], mode_rows, MODE_TITLES[mode], label_lines=col == len(modes) - 1)

    axes[0, 0].set_ylabel("test accuracy (%)", color=MUTED)
    axes[1, 0].set_ylabel("output error vs dense\n(sum over layers)", color=MUTED)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, lw=1, ls="--"))
    labels.append("dense")
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, 0.99), fontsize=9)

    n_nets = len({row["net"] for row in rows})
    fig.suptitle(f"{group}: baselines (mean ± std over {n_nets} net{'s' if n_nets > 1 else ''})",
                 y=1.04, fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    plt.switch_backend("Agg")
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else CSV
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for group, rows in network_groups(read_rows(csv_path)).items():
        path = OUT_DIR / f"baselines_{group}.png"
        plot_group(group, rows, path)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
