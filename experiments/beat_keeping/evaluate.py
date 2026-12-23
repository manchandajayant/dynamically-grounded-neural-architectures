"""Replay saved models on the 12 unseen tempos without training or labels."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .data import TEST_HZ, TEST_MS, TEST_ONSETS, grid, make_trials
from .metrics import score_trial
from .model import BeatNetwork


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = BeatNetwork()
    model.load_state_dict(checkpoint["model"])
    return model.eval().to(device), checkpoint["seed"], checkpoint["step"]


@torch.inference_mode()
def evaluate(path, device="cpu", batch_size=None):
    """Evaluate one checkpoint on 12 tempos x 17 onsets. Never read a training log."""
    model, seed, step = load_model(path, device)
    periods, onsets = grid(1000 / TEST_HZ, TEST_ONSETS)
    if batch_size is None:
        batch_size = 34 if model.wi.is_cuda else len(periods)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    rows = []
    for start in range(0, len(periods), batch_size):
        stop = start + batch_size
        p, o = periods[start:stop], onsets[start:stop]
        trials = make_trials(p, o, TEST_MS, device)
        if trials.clicks[:, 1100:].count_nonzero():
            raise ValueError("Expected silence from 1.1 seconds")
        waves = model(trials.clicks).cpu().numpy()
        for wave, target, period, onset in zip(
            waves, trials.target.cpu().numpy(), p, o
        ):
            rows.append(
                {"seed": seed, "step": step, **score_trial(wave, target, period, onset)}
            )
    return rows


def summary(rows):
    n = len(rows)
    count = sum(r["first4"] for r in rows)
    long = sum(r["long"] for r in rows)
    mse = np.mean([r["cont_mse"] for r in rows])
    return f"4 beats {count}/{n} ({count / n:.1%}), 10 s {long}/{n}, continuation MSE {mse:.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output", type=Path, help="New per-trial CSV")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error(f"Choose a new output path. {args.output} already exists.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    seeds = set()
    for path in args.checkpoints:
        part = evaluate(path, args.device, args.batch_size)
        seed, step = part[0]["seed"], part[0]["step"]
        if seed in seeds or (rows and step != rows[0]["step"]):
            parser.error("Pool distinct seeds at the same step only.")
        seeds.add(seed)
        rows.extend(part)
        print(f"Seed {seed} at {step} updates: {summary(part)}", flush=True)
    if len(seeds) > 1:
        print(f"All seeds: {summary(rows)}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
