"""Run with python3 -m unittest from experiments/znn."""
import unittest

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
