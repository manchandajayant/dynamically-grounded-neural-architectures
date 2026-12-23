"""Run with python3 -m unittest from experiments/znn."""
import unittest
from types import SimpleNamespace

import numpy as np

import engine
from zrnn.datasets import generate_stimuli


class StimuliTest(unittest.TestCase):
    def test_reproduce_reference_trials(self):
        inputs, targets, periods, onsets = engine.samples(1)
        self.assertEqual(set(periods), set(engine.PERIODS))
        for j, (period, onset) in enumerate(zip(periods, onsets)):
            _, clicks, cue, target = generate_stimuli(period, onset)
            np.testing.assert_array_equal(inputs[:, j, 0], clicks)
            np.testing.assert_allclose(inputs[:, j, 1], cue, atol=1e-7)
            np.testing.assert_allclose(targets[:, j], target, atol=1e-7)

    def test_seeded_sampling(self):
        first = engine.samples(19)
        for a, b in zip(first, engine.samples(19)):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(first[3], engine.samples(20)[3]))


class RecurrenceTest(unittest.TestCase):
    def setUp(self):
        # Exercise the graph bodies on CPU without a CUDA runtime.
        from unittest.mock import patch
        import torch
        from zrnn.models import ZemlianovaRNN

        t, b, n = 31, 6, 12
        dims = patch.multiple(engine, T=t, B=b, N=n)
        dims.start()
        self.addCleanup(dims.stop)
        torch.manual_seed(41)
        self.model = m = ZemlianovaRNN(2, n, 1, .001, .01, .8, 0., 0.).cpu()
        m.EI_mask = m.EI_mask.cpu()
        self.inputs = torch.rand(t, b, 2)
        self.net = net = engine.Engine.__new__(engine.Engine)
        net.m = m
        net.a = m.dt / m.tau
        net.sign = m.EI_mask[None, :] * m.zero_diag_mask
        net.W = torch.empty_like(m.w_hh)
        net.x = self.inputs
        net.v = m.w_ho
        net.drive = torch.empty(t, b, n)
        net.r = torch.zeros(t + 1, b, n)
        net.forward_graph = SimpleNamespace(replay=net.forward)

    def reference(self):
        import torch

        h = torch.zeros(engine.B, engine.N)
        ys = []
        for sample in self.inputs:
            y, h = self.model(sample, h)
            ys.append(y[:, 0])
        return torch.stack(ys)

    def test_forward(self):
        import torch

        expected = self.reference()
        with torch.no_grad():
            actual = self.net.simulate(noisy=False)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_bptt_matches_autograd(self):
        import torch

        expected = self.reference()
        target = torch.rand_like(expected)
        (expected - target).square().mean().backward()
        grads = {name: p.grad for name, p in self.model.named_parameters()}
        self.model.zero_grad(set_to_none=True)

        net = self.net
        net.direct = torch.empty_like(net.drive)
        net.ds = torch.empty_like(net.drive)
        net.backward_graph = SimpleNamespace(replay=net.reverse)
        with torch.no_grad():
            net.backprop(net.simulate(noisy=False) - target)

        for name, param in self.model.named_parameters():
            with self.subTest(name=name):
                if name == "b_ih":  # Unused in the upstream forward pass.
                    self.assertIsNone(grads[name])
                    self.assertIsNone(param.grad)
                else:
                    torch.testing.assert_close(param.grad, grads[name], atol=1e-7, rtol=1e-4)
