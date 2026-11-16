from __future__ import annotations

import unittest

import numpy as np

from pocs.melodyt5.sampling_compat import (
    temperature_sampling,
    top_k_sampling,
    top_p_sampling,
)


class MelodyT5SamplingTests(unittest.TestCase):
    def test_top_k_keeps_only_requested_choices(self):
        filtered = top_k_sampling([0.1, 0.2, 0.7], top_k=2, return_probs=True)
        self.assertEqual(filtered[0], 0.0)
        self.assertAlmostEqual(float(filtered.sum()), 1.0)

    def test_top_p_keeps_at_least_one_choice(self):
        filtered = top_p_sampling([0.1, 0.2, 0.7], top_p=0.5, return_probs=True)
        np.testing.assert_allclose(filtered, [0.0, 0.0, 1.0])

    def test_temperature_sampling_is_seeded(self):
        first = temperature_sampling([0.2, 0.8], temperature=1.0, seed=12)
        second = temperature_sampling([0.2, 0.8], temperature=1.0, seed=12)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
