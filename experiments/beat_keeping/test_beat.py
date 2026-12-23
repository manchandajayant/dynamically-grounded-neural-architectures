"""Fast CPU regression tests plus a CUDA parity test on supported GPUs."""

import csv
import unittest
from pathlib import Path

import numpy as np
import torch

from .data import (
    MARGIN_HZ,
    TEST_HZ,
    TEST_ONSETS,
    VALID_HZ,
    grid,
    make_trials,
    sample_continuous,
)
from .evaluate import load_model
from .loss import combined_loss, period_loss, phase_loss
from .metrics import peak_metrics
from .model import BeatNetwork
from .train import tempo_head, training_batches

REFERENCE = Path(__file__).resolve().parent / "reference"


def setUpModule():
    torch.set_num_threads(1)


class DataTests(unittest.TestCase):
    def test_continuous_sampler_and_click_grid(self):
        periods, onsets = sample_continuous(np.random.default_rng(1041), 10000)
        hz = 1000 / periods
        self.assertTrue(np.all((hz >= 2) & (hz <= 8)))
        self.assertGreaterEqual(
            np.abs(hz[:, None] - np.r_[TEST_HZ, VALID_HZ]).min(), MARGIN_HZ
        )
        self.assertTrue(np.all((onsets >= 0) & (onsets < 100)))
        batch = make_trials(periods[:64], onsets[:64])
        time = np.arange(2000)
        for p, o, raw in zip(periods, onsets, batch.clicks.numpy()):
            starts = [o + j * p for j in range(8) if j * p < 1000]
            expected = np.logical_or.reduce(
                [(time >= s) & (time < s + 10) for s in starts]
            )
            np.testing.assert_array_equal(raw, expected)

    def test_test_grid(self):
        trials = make_trials(*grid(1000 / TEST_HZ, TEST_ONSETS))
        self.assertEqual(trials.clicks.shape, (204, 2000))
        self.assertEqual(trials.clicks[:, 1100:].count_nonzero(), 0)
        self.assertEqual(trials.clicks.unique(dim=0).shape[0], 204)

    def test_fixed_sampler(self):
        batch = next(training_batches(41, 128, False, "cpu"))
        self.assertEqual(len(batch.period.unique()), 7)
        self.assertEqual(batch.clicks.shape, (128, 2000))


def gradient_probe(model, batch, steps):
    wave, drive = model(batch.clicks.to(model.wi), return_drive=True)
    mse = (wave - batch.target.to(wave)).square().mean()
    aux = ((drive[:, steps // 2 :: 10] - 0.22) * 100).square().mean()
    loss = mse if steps == 150 else aux if steps == 600 else mse + 0.25 * aux
    loss.backward()
    return wave.detach().cpu().double(), drive.detach().cpu().double()


class ModelTests(unittest.TestCase):
    def test_prefix_and_mask(self):
        net = BeatNetwork()
        trials = make_trials([500, 333], [40, 40], 400)
        self.assertFalse(torch.equal(trials.target[0], trials.target[1]))
        with torch.no_grad():
            wave, drives = net(trials.clicks, return_drive=True)
            torch.testing.assert_close(wave[0, :373], wave[1, :373])
            torch.testing.assert_close(drives[0, :373], drives[1, :373])
            net.wr.diagonal().fill_(10)
            net.ur.diagonal().fill_(10)
            torch.testing.assert_close(net(trials.clicks), wave)

    def test_pilot_initial_loss(self):
        # The published step-zero GPU batch includes all four losses.
        batch = next(training_batches(41, 128, True, "cpu"))
        with torch.no_grad():
            wave, drive = BeatNetwork(41)(batch.clicks, return_drive=True)
            loss, terms = combined_loss(wave, drive, batch, tempo_head("cpu"))
        self.assertAlmostEqual(loss.item(), 0.3007963, places=5)
        self.assertAlmostEqual(terms["period"].item(), 0.9059607, places=5)

    def test_gradient_flow(self):
        model = BeatNetwork()
        head = tempo_head("cpu")
        batch = make_trials([250, 500], [0, 50], 150)
        wave, drive = model(batch.clicks, return_drive=True)
        loss = wave.square().mean() + drive.square().mean() + head(drive).mean()
        loss.backward()
        for p in [*model.parameters(), *head.parameters()]:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.norm().item(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA 12 and NVRTC")
    def test_cuda_parity(self):
        torch.backends.cuda.matmul.allow_tf32 = False
        for steps in [150, 600, 800]:
            batch = make_trials([125, 200, 333], [0, 27, 78], steps)
            reference = BeatNetwork().double()
            accelerated = BeatNetwork().cuda()

            y, c = gradient_probe(reference, batch, steps)
            yg, cg = gradient_probe(accelerated, batch, steps)
            torch.testing.assert_close(y, yg, atol=0.002, rtol=0.002)
            torch.testing.assert_close(c, cg, atol=1e-5, rtol=1e-5)
            for (name, p), q in zip(
                reference.named_parameters(), accelerated.parameters()
            ):
                if p.grad is None:
                    self.assertIsNone(q.grad)
                else:
                    relative = (p.grad - q.grad.cpu()).norm() / p.grad.norm().clamp_min(
                        1e-10
                    )
                    self.assertLess(relative.item(), 0.02, name)


class TimingTests(unittest.TestCase):
    def test_losses_distinguish_timing_from_repetition(self):
        trial = make_trials([200], [0])
        target = trial.target

        def phase(signal):
            return phase_loss(signal, trial.period, trial.onset).item()

        self.assertLess(phase(target), 1e-4)
        self.assertLess(period_loss(target, trial.period), 1e-4)
        self.assertGreater(phase(target.roll(50, 1)), 0.2)
        self.assertGreater(period_loss(target * 0, trial.period), 0.9)

    def test_timing_rules(self):
        t = np.arange(11400)
        wave = 0.5 + 0.5 * np.cos(2 * np.pi * t / 200)
        self.assertEqual(peak_metrics(wave, 200, 0)["long"], 1)
        self.assertEqual(peak_metrics(wave * 0.1, 200, 0)["first4"], 0)
        self.assertEqual(peak_metrics(np.roll(wave, 21), 200, 0)["first4"], 0)
        wave[2400:] = 0
        self.assertEqual(peak_metrics(wave, 200, 0)["first4"], 1)
        self.assertEqual(peak_metrics(wave, 200, 0)["long"], 0)

    def test_reference(self):
        with (REFERENCE / "trials.csv").open() as f:
            rows = list(csv.DictReader(f))
        keys = {(r["seed"], r["hz"], r["onset_ms"]) for r in rows}
        self.assertEqual(len(keys), 612)
        self.assertEqual(sum(int(r["first4"]) for r in rows), 111)
        self.assertEqual(sum(int(r["long"]) for r in rows), 0)
        for seed in [41, 42, 43]:
            _, saved, step = load_model(REFERENCE / f"seed{seed}.pt", "cpu")
            self.assertEqual((saved, step), (seed, 10000))
