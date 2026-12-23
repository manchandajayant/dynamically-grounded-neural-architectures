"""Four supervised losses for two-second trials."""

import torch
from torch.nn import functional as F

TEMPERATURE = 0.06
PHASE_WEIGHT = 0.35
PERIOD_WEIGHT = 0.05
AUX_WEIGHT = 0.25


def interpolate(wave, times):
    """Evaluate each trial at fractional millisecond positions."""
    left = times.long()
    right = (left + 1).clamp_max(wave.size(1) - 1)
    return torch.lerp(wave.gather(1, left), wave.gather(1, right), times - left)


def phase_loss(wave, periods, onsets):
    """KL divergence of peak locations, weighted equally across trials."""
    p = periods[:, None].float()
    onset = onsets[:, None]
    first = onset + torch.ceil((850 - onset) / p) * p
    centres = first + p * torch.arange(10, device=wave.device)
    valid = centres + 0.5 * p <= 1999
    weights = valid.float() / valid.sum(1, keepdim=True)
    grid = torch.arange(-64, 64, device=wave.device) / 128
    times = (centres[:, :, None] + p[:, :, None] * grid).clamp(0, 1999)
    samples = interpolate(wave, times.flatten(1)).reshape_as(times)
    reference = F.log_softmax(0.5 * torch.cos(2 * torch.pi * grid) / TEMPERATURE, dim=0)
    predicted = F.log_softmax(samples / TEMPERATURE, dim=-1)
    kl = (reference.exp() * (reference - predicted)).sum(-1)
    return TEMPERATURE * (kl * weights).sum(1).mean()


def correlation(a, b):
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    power = (a.square().mean(1) + 1e-6) * (b.square().mean(1) + 1e-6)
    return (a * b).mean(1) / power.sqrt()


def period_loss(wave, periods):
    """Prefer repetition after one cycle and inversion after half a cycle."""
    times = torch.arange(1100, 2000, device=wave.device)[None, :]
    period = periods[:, None].float()
    tail = wave[:, 1100:]
    full = correlation(tail, interpolate(wave, times - period))
    half = correlation(tail, interpolate(wave, times - period * 0.5))
    return (1 - 0.5 * (full - half)).mean()


def predict_hz(head, drive):
    return 5 + 3 * head((drive - 0.22) * 100).squeeze(-1)


def combined_loss(wave, drive, batch, head=None):
    """The optional supervised readout never controls the beat output."""
    mse = F.mse_loss(wave, batch.target)
    phase = phase_loss(wave, batch.period, batch.onset)
    period = period_loss(wave, batch.period)
    total = mse + PHASE_WEIGHT * phase + PERIOD_WEIGHT * period
    aux = wave.new_zeros(())
    if head is not None:
        estimate = predict_hz(head, drive[:, 650:2000:10])
        label = (1000 / batch.period).float()[:, None]
        aux = ((estimate - label) / 3).square().mean()
        total = total + AUX_WEIGHT * aux
    return total, {"train_mse": mse, "phase": phase, "period": period, "aux": aux}
