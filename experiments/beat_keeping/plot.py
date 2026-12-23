"""Draw learning curves, held-out rates and two example trials without training."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import PercentFormatter

from .data import make_trials
from .evaluate import load_model

REFERENCE = Path(__file__).resolve().parent / "reference"
TEAL = "#007469"
BLUE = "#305A9B"
INK = "#162E42"


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plot_history(ax, paths):
    errors = defaultdict(list)
    for path in paths:
        for r in read_rows(path):
            errors[int(r["step"])].append([float(r["train_mse"]), float(r["val_mse"])])
    steps = sorted(errors)
    train, validation = np.array([np.mean(errors[i], axis=0) for i in steps]).T
    ax.plot(steps, train, color=TEAL, label="Training")
    ax.plot(steps, validation, color=BLUE, linestyle="--", label="Validation")
    ax.set(xlabel="Updates", ylabel="Full-trial waveform MSE")
    ax.legend(frameon=False)


def plot_rates(ax, rows):
    groups = defaultdict(list)
    for row in rows:
        groups[float(row["hz"])].append(int(row["first4"]))
    hz = sorted(groups)
    rates = [np.mean(groups[f]) for f in hz]
    ax.bar(range(len(hz)), rates, color=TEAL, width=0.7)
    ax.set_xticks(range(len(hz)), [f"{f:g}" for f in hz], rotation=45)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(xlabel="Unseen tempo (Hz)", ylabel="Four-beat pass rate", ylim=(0, 1))


@torch.inference_mode()
def plot_examples(axes, path):
    model, seed, step = load_model(path, "cpu")
    frequencies = np.array([2.5, 6.5])
    batch = make_trials(1000 / frequencies, [50, 50], 3000)
    predictions = model(batch.clicks)
    times = np.arange(3000) / 1000
    for i, ax in enumerate(axes):
        ax.axvspan(1.05, 3, color="#EDF4F7")
        ax.plot(times, batch.target[i], ls="--", color="#657988", label="Target")
        ax.plot(times, predictions[i], color=TEAL, label="Prediction")
        ax.set(ylabel=f"{frequencies[i]} Hz", xlim=(0, 3))
    axes[0].set_title(
        f"Seed {seed} at {step:,} updates   ·   Shading marks silence",
        loc="left",
        color=INK,
    )
    axes[-1].set_xlabel("Time (s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=REFERENCE / "trials.csv")
    parser.add_argument(
        "--history", nargs="+", type=Path, default=[REFERENCE / "history.csv"]
    )
    parser.add_argument("--model", type=Path, default=REFERENCE / "seed41.pt")
    parser.add_argument("--output", type=Path, default=Path("runs/beat-report.png"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    fig = plt.figure(figsize=(11, 7.6), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=(1.7, 1, 1), hspace=0.08)
    plot_history(fig.add_subplot(grid[0, 0]), args.history)
    plot_rates(fig.add_subplot(grid[0, 1]), read_rows(args.trials))
    examples = [fig.add_subplot(grid[i, :]) for i in (1, 2)]
    plot_examples(examples, args.model)
    examples[0].legend(loc="lower right", bbox_to_anchor=(1, 1), frameon=False, ncol=2)
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
