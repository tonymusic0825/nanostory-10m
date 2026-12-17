"""Draw loss curves from the training logs, for the README.

Run from the repo root:
    python -m nanostory.plot

With no run names, every run in runs/ is plotted. Runs named <group>_s<seed>
are grouped: each seed is drawn as a thin faint line, and the mean over seeds
as a bold line in the group's color.

Saves:
    figures/val_loss.png    validation loss: full training + zoom on the end
    figures/train_loss.png  training loss
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np

RUNS_DIR = Path("runs")
FIG_DIR = Path("figures")

# One fixed color per group, assigned in order (baseline first, then the next).
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#008a17"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def read_csv(path, x="tokens", y="val_loss"):
    xs, ys = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            if row[y]:
                xs.append(int(row[x]) / 1e6)  # millions of tokens
                ys.append(float(row[y]))
    return np.array(xs), np.array(ys)


def group_runs(runs):
    groups = {}
    for run in runs:
        groups.setdefault(re.sub(r"_s\d+$", "", run), []).append(run)
    return groups


def style(ax, title, ylabel=True):
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel("tokens seen (millions)", color=TEXT_2)
    if ylabel:
        ax.set_ylabel("loss", color=TEXT_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_2)


def plot_group(ax, color, curves, label, smooth=1):
    """Faint line per seed, bold line for the mean over seeds."""
    n = min(len(c[0]) for c in curves)  # align in case a run is shorter
    xs = curves[0][0][:n]
    ys = np.array([c[1][:n] for c in curves])
    if smooth > 1:  # moving average, for noisy training loss
        kernel = np.ones(smooth) / smooth
        ys = np.array([np.convolve(y, kernel, mode="valid") for y in ys])
        xs = xs[smooth - 1 :]
    if len(curves) > 1:
        for y in ys:
            ax.plot(xs, y, color=color, linewidth=0.8, alpha=0.35)
    seeds = f" (mean of {len(curves)} seeds)" if len(curves) > 1 else ""
    ax.plot(xs, ys.mean(axis=0), color=color, linewidth=2, label=label + seeds)
    return xs, ys.mean(axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*", help="run names (default: all in runs/)")
    args = parser.parse_args()

    runs = args.runs or sorted(p.name for p in RUNS_DIR.iterdir() if (p / "log.csv").exists())
    groups = group_runs(runs)
    FIG_DIR.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

    # ---- validation loss: full curve + zoom on the second half ----
    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(11, 4.2))
    zoom_ys = []
    for i, (g, rs) in enumerate(groups.items()):
        curves = [read_csv(RUNS_DIR / r / "log.csv") for r in rs]
        plot_group(ax_full, COLORS[i % len(COLORS)], curves, g)
        xs, mean = plot_group(ax_zoom, COLORS[i % len(COLORS)], curves, g)
        half = xs >= xs[-1] / 2
        zoom_ys.extend(mean[half])
        ax_zoom.set_xlim(xs[-1] / 2, xs[-1] * 1.01)
    if zoom_ys:  # fit the zoomed y-axis to the second half of the curves
        lo, hi = min(zoom_ys), max(zoom_ys)
        pad = (hi - lo) * 0.15 or 0.01
        ax_zoom.set_ylim(lo - pad, hi + pad)
    style(ax_full, "Validation loss")
    style(ax_zoom, "Validation loss, second half of training (zoomed)", ylabel=False)
    ax_full.legend(frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "val_loss.png", facecolor="white")
    print(f"saved {FIG_DIR / 'val_loss.png'}")

    # ---- training loss ----
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (g, rs) in enumerate(groups.items()):
        curves = [read_csv(RUNS_DIR / r / "train_log.csv", y="train_loss") for r in rs]
        plot_group(ax, COLORS[i % len(COLORS)], curves, g, smooth=5)
    style(ax, "Training loss (moving average over 5 log points)")
    ax.legend(frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "train_loss.png", facecolor="white")
    print(f"saved {FIG_DIR / 'train_loss.png'}")


if __name__ == "__main__":
    main()