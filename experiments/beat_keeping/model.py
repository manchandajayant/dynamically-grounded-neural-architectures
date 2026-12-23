"""Reduced Zemlianova dynamics with a learned drive and velocity coupling."""

import math

import torch
from torch import nn
from torch.nn import functional as F

UNITS = 64
DRIVE_STEP = -math.expm1(-1 / 500)  # 1 ms steps, 500 ms time constant.


def derivatives(x, y, z, drive, stimulus):
    """Excitation, fast inhibition and slow inhibition per millisecond."""
    excitatory = 0.007 * F.softplus(150.134 * x + 0.476)
    fast = 0.016 * F.softplus(62.873 * y - 0.481)
    slow = 0.012 * F.softplus(87 * z + 0.781)
    return (
        0.1
        * (
            -x
            + 8.949 * excitatory
            - 7.4 * fast
            - 2.952 * slow
            + 0.048 * drive
            + stimulus
        ),
        0.1 * (-y + 9.123 * excitatory - 7.386 * fast - 3.072 * slow + 0.055 * drive),
        0.02 * (-z + 8.935 * excitatory - 4 * fast - slow + 0.068 * drive - 0.1),
    )


def rk4(state, drive, stimulus):
    """Hold the drive and external input fixed across all four stages."""

    def stage(slope, scale):
        midpoint = (v + scale * d for v, d in zip(state, slope))
        return derivatives(*midpoint, drive, stimulus)

    k1 = derivatives(*state, drive, stimulus)
    k2 = stage(k1, 0.5)
    k3 = stage(k2, 0.5)
    k4 = stage(k3, 1.0)
    return tuple(
        v + (a + 2 * b + 2 * c + d) / 6 for v, a, b, c, d in zip(state, k1, k2, k3, k4)
    )


class BeatNetwork(nn.Module):
    """Each trial starts from rest. No tempo label enters the forward pass."""

    def __init__(self, seed=41):
        super().__init__()
        # Keep parameter names and initialisation order compatible with the pilot.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.register_buffer("mask", 1 - torch.eye(UNITS))
            self.wi = nn.Parameter(0.35 * torch.randn(UNITS))
            self.wr = nn.Parameter(0.08 * torch.randn(UNITS, UNITS))
            self.read = nn.Linear(3 * UNITS, 1)
            self.ui = nn.Parameter(0.35 * torch.randn(UNITS))
            self.ur = nn.Parameter(0.08 * torch.randn(UNITS, UNITS))
            self.bias = nn.Parameter(math.log(0.22 / 0.78) + 0.05 * torch.randn(UNITS))
        with torch.no_grad():
            self.read.weight.zero_()
            self.read.weight[:, :UNITS] = 4 / UNITS
            self.read.bias.fill_(0.5)

    def _steps(self, clicks):
        """Yield the post-RK4 state and pre-update drive for each sample."""
        velocity_weights = self.wr * self.mask
        drive_weights = self.ur * self.mask
        zero = clicks.new_zeros(len(clicks), UNITS)
        state = (zero, zero, zero)
        velocity, drive = zero, zero + 0.22
        for pulse in clicks.T:
            x = state[0]
            stimulus = 0.004 * torch.tanh(
                pulse[:, None] * self.wi + velocity @ velocity_weights.T
            )
            target = torch.sigmoid(
                self.bias + pulse[:, None] * self.ui + x @ drive_weights.T
            )
            state = rk4(state, drive, stimulus)
            yield torch.cat(state, dim=1), drive
            velocity = 10 * (state[0] - x)
            drive = drive + DRIVE_STEP * (target - drive)

    def forward(self, clicks, *, return_drive=False):
        if clicks.ndim != 2 or not clicks.numel() or clicks.dtype != self.wi.dtype:
            raise ValueError(
                "Expected nonempty [batch, time] clicks with the model dtype"
            )
        if clicks.device != self.wi.device:
            raise ValueError("Model and clicks must be on the same device")
        if clicks.is_cuda:
            from .cuda import Oscillators

            states, drives = Oscillators.apply(
                clicks.contiguous(),
                self.wi,
                self.wr * self.mask,
                self.ui,
                self.ur * self.mask,
                self.bias,
                DRIVE_STEP,
            )
            wave = self.read(states).squeeze(-1)
            return (wave, drives) if return_drive else wave

        if not return_drive and not torch.is_grad_enabled():
            # Stream long test sequences without retaining all 192 states.
            return torch.cat(
                [self.read(state) for state, _ in self._steps(clicks)], dim=1
            )
        states, drives = zip(*self._steps(clicks))
        wave = self.read(torch.stack(states, dim=1)).squeeze(-1)
        return (wave, torch.stack(drives, dim=1)) if return_drive else wave
