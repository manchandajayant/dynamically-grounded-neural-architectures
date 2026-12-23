"""Train the 64-oscillator pilot with BPTT. Write each seed to a new directory."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import (
    FIXED_PERIODS,
    VALID_HZ,
    VALID_ONSETS,
    Trials,
    grid,
    make_trials,
    sample_continuous,
)
from .loss import combined_loss, predict_hz
from .model import UNITS, BeatNetwork

LEARNING_RATE = 0.001
CHECKPOINT_STEPS = {2000, 5000, 10000}


def training_batches(seed, batch_size, continuous, device):
    """Use the original RNGs for fixed-grid resampling and continuous draws."""
    if continuous:
        rng = np.random.default_rng(seed + 1000)
        while True:
            yield make_trials(*sample_continuous(rng, batch_size), device=device)
    else:
        generator = torch.Generator(device=device).manual_seed(seed + 1000)
        pool = make_trials(*grid(FIXED_PERIODS, np.arange(100)), device=device)
        while True:
            index = torch.randint(
                len(pool.period), (batch_size,), device=device, generator=generator
            )
            yield Trials(
                pool.clicks[index],
                pool.target[index],
                pool.period[index],
                pool.onset[index],
            )


def tempo_head(device):
    head = nn.Linear(UNITS, 1, device=device)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    return head


@torch.no_grad()
def validate(model, batch, head):
    model.eval()
    wave, drive = model(batch.clicks, return_drive=True)
    errors = (wave - batch.target).square()
    scores = {
        "val_mse": errors.mean().item(),
        "val_cont_mse": errors[:, 1100:].mean().item(),
    }
    if head is not None:
        estimate = predict_hz(head, drive[:, 1100::10])
        label = (1000 / batch.period).float()[:, None]
        scores["val_hz_mae"] = (estimate - label).abs().mean().item()
    if not all(np.isfinite(v) for v in scores.values()):
        raise FloatingPointError("Non-finite validation metric")
    return scores


def save_checkpoint(path, model, head, seed, step):
    checkpoint = {"model": model.state_dict(), "seed": seed, "step": step}
    if head is not None:
        checkpoint["head"] = head.state_dict()
    staging = path.with_suffix(".partial")
    torch.save(checkpoint, staging)
    staging.replace(path)


def train_step(model, head, optimizer, parameters, batch, *, update=True):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    wave, drive = model(batch.clicks, return_drive=True)
    total, terms = combined_loss(wave, drive, batch, head)
    norm = 0.0
    if update:
        total.backward()
        norm = nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()

    return total.detach(), {key: v.detach() for key, v in terms.items()}, norm


def train_seed(directory, seed, *, device, steps, batch_size, condition):
    directory.mkdir(parents=True, exist_ok=False)
    config = {
        "seed": seed,
        "device": device,
        "steps": steps,
        "batch_size": batch_size,
        "condition": condition,
        "learning_rate": LEARNING_RATE,
        "torch": str(torch.__version__),
    }
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    model = BeatNetwork(seed).to(device)
    head = None if condition == "fixed" else tempo_head(device)
    parameters = list(model.parameters())
    if head is not None:
        parameters.extend(head.parameters())
    optimizer = torch.optim.Adam(parameters, lr=LEARNING_RATE)
    batches = training_batches(seed, batch_size, condition == "continuous", device)
    validation = make_trials(*grid(1000 / VALID_HZ, VALID_ONSETS), device=device)
    best = float("inf")
    with (directory / "history.csv").open("x", newline="") as log:
        for step in range(steps + 1):
            # Step zero records the initial model and consumes the original first draw.
            batch = next(batches)
            total, terms, norm = train_step(
                model, head, optimizer, parameters, batch, update=step > 0
            )

            if step % 25 == 0 or step in (1, 5, 10, steps):
                scores = validate(model, validation, head)
                row = {
                    "step": step,
                    "total": total.item(),
                    **{k: v.item() for k, v in terms.items()},
                    **scores,
                    "grad_norm": float(norm),
                }
                if step == 0:
                    writer = csv.DictWriter(log, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                log.flush()
                if scores["val_cont_mse"] < best:
                    best = scores["val_cont_mse"]
                    save_checkpoint(directory / "best.pt", model, head, seed, step)
                if step % 100 == 0 or step == steps:
                    print(
                        f"Seed {seed}, step {step}, validation continuation MSE {scores['val_cont_mse']:.5f}",
                        flush=True,
                    )
            if step in CHECKPOINT_STEPS or step == steps:
                save_checkpoint(directory / f"step{step}.pt", model, head, seed, step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--condition",
        choices=["fixed", "fixed-aux", "continuous"],
        default="continuous",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--steps", type=int, help="Defaults to 2,000 fixed or 10,000 continuous updates"
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 10000 if args.condition == "continuous" else 2000
    if args.batch_size < 1 or args.steps < 1:
        parser.error("Steps and batch size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for small checks.")
    targets = [args.output / f"seed{seed}" for seed in args.seeds]
    if len(set(targets)) != len(targets) or any(path.exists() for path in targets):
        parser.error("Each run requires a distinct, unused seed directory.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    for seed, directory in zip(args.seeds, targets):
        train_seed(
            directory,
            seed,
            device=args.device,
            steps=args.steps,
            batch_size=args.batch_size,
            condition=args.condition,
        )


if __name__ == "__main__":
    main()
