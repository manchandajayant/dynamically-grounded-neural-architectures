"""Score complete beat windows after the clicks have stopped."""

import numpy as np


def peak_metrics(wave, period, onset):
    """Time the largest peak in each window centred in [1100, 11100) ms."""
    centres = np.arange(onset, onset + 12000, period)
    centres = centres[(centres >= 1100) & (centres < 11100)]
    peaks, swings = [], []
    for centre in centres:
        left, right = np.ceil([centre - period / 2, centre + period / 2]).astype(int)
        if right > len(wave):
            raise ValueError("Incomplete beat window: extend the silent input")
        window = wave[left:right]
        peaks.append(left + np.argmax(window))
        swings.append(np.ptp(window))
    peaks = np.asarray(peaks)
    phase = np.abs((peaks - centres) / period)

    def errors(count):
        ratio = (count - 1) * period / (peaks[count - 1] - peaks[0])
        return abs(ratio - 1), max(phase[:count]), min(swings[:count])

    def passes(tempo, timing, swing):
        return int(tempo <= 0.05 and timing <= 0.1 and swing >= 0.25)

    tempo, timing, swing = errors(4)
    return {
        "first4": passes(tempo, timing, swing),
        "long": passes(*errors(len(centres))),
        "tempo_error": tempo,
        "max_phase_error": timing,
        "min_swing": swing,
    }


def score_trial(wave, target, period, onset):
    if not np.isfinite(wave).all():
        raise ValueError("Non-finite prediction")
    mse = (wave - target) ** 2
    return {
        "hz": round(1000 / period, 5),
        "onset_ms": int(onset),
        "cont_mse": mse[1100:2000].mean(),
        "late_mse": mse[9100:11100].mean(),
        **peak_metrics(wave, period, onset),
    }
