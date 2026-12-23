"""Synthetic 1 ms click trains, target waves and disjoint tempo grids."""

from dataclasses import dataclass

import numpy as np
import torch

TRAIN_MS = 2000
TEST_MS = 11400  # Includes the last half-window of the 10 s test.
FIXED_PERIODS = np.array([500, 333, 250, 200, 166, 143, 125], dtype=float)
VALID_HZ = np.arange(2.25, 8, 1)
TEST_HZ = np.sort(np.r_[np.arange(2.5, 8, 1), np.arange(2.75, 8, 1)])
VALID_ONSETS = np.array([3, 16, 28, 39, 50, 62, 75, 93])
TEST_ONSETS = np.arange(2, 99, 6)
MARGIN_HZ = 0.05


@dataclass
class Trials:
    clicks: torch.Tensor
    target: torch.Tensor
    period: torch.Tensor
    onset: torch.Tensor


def sample_continuous(rng: np.random.Generator, size: int):
    """Uniformly sample the allowed intervals by their combined length."""
    reserved = np.sort(np.r_[TEST_HZ, VALID_HZ])
    left = np.r_[2.0, reserved + MARGIN_HZ]
    right = np.r_[reserved - MARGIN_HZ, 8.0]
    ends = np.cumsum(right - left)
    draws = rng.random(size) * ends[-1]
    index = np.searchsorted(ends, draws)
    hz = right[index] - (ends[index] - draws)
    return 1000 / hz, rng.integers(0, 100, size)


def grid(periods, onsets):
    return np.repeat(periods, len(onsets)), np.tile(onsets, len(periods))


def make_trials(periods, onsets, duration=TRAIN_MS, device="cpu") -> Trials:
    """Create aligned sequences. Only clicks are passed to the network.

    All intervals and onsets are in milliseconds. A pulse may finish after
    the one-second listening window if it started within the window.
    """
    period = torch.as_tensor(periods, dtype=torch.float64, device=device)
    onset = torch.as_tensor(onsets, dtype=torch.long, device=device)
    if period.ndim != 1 or onset.shape != period.shape or duration <= 0:
        raise ValueError("Expected paired period/onset vectors and a positive duration")
    t = torch.arange(duration, device=device)[None, :] - onset[:, None]
    phase = t * (2 * torch.pi / period[:, None])
    target = torch.where(t >= 0, 0.5 + 0.5 * phase.cos(), 0.0).float()

    # At most eight pulses start within one second at 2–8 Hz.
    starts = period[:, None] * torch.arange(8, device=device)
    indices = onset[:, None] + starts.ceil().long()
    positions = indices[:, :, None] + torch.arange(10, device=device)
    # Redirect padding to a disposable column, never to the final time step.
    positions = torch.where((starts < 1000)[:, :, None], positions, duration)
    clicks = target.new_zeros(len(period), duration + 1)
    clicks.scatter_(1, positions.flatten(1).clamp_max(duration), 1.0)
    return Trials(clicks[:, :-1].contiguous(), target, period, onset)
