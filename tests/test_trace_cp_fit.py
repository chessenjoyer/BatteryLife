import unittest
from unittest.mock import patch

import numpy as np
import torch

from models import TraceCPFit as cp


class PrefixSum(torch.nn.Module):
    """Ignore the mask as CPMLP does, so unmasked inputs would affect predictions."""

    def __init__(self, cfg):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(()))

    def forward(self, curves, mask):
        return 0.1 * curves[:, :, 0, 0].sum(1) + self.bias


def example(life):
    curves = np.full((2, 100, 3, 300), 9999, dtype=np.float32)
    curves[0, 0], curves[1, 0], curves[1, 1] = 1, 2, 3
    return curves, np.asarray(life), np.array([1, 2])


@patch("torch.cuda.is_available", return_value=False)
class CPFitTests(unittest.TestCase):
    def setUp(self):
        self.train = example([120, 480])
        self.val = example([101, 105])

    def test_select_lowest_validation_mape_with_equal_initialization(self, _):
        samples = []

        def candidate(config, train, val, name):
            samples.append(torch.rand(1).item())
            score = {"raw": 0.4, "scaled": 0.2, "log": 0.1, "scaled_log": 0.3}[name]
            return score, name, None, None

        before = torch.get_rng_state()
        with patch.object(cp, "_fit_arm", side_effect=candidate):
            choice, _, _ = cp.fit(self.train, self.val, 2021, dataset="MIX_large")
        self.assertEqual(choice, "log")
        self.assertEqual(len(samples), 4)
        self.assertEqual(len(set(samples)), 1)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_fixed_choice_restores_best_epoch_and_masks_scaled_padding(self, _):
        with patch.object(cp.CPMLP, "Model", side_effect=PrefixSum) as build:
            arm, pred, query = cp.fit(self.train, self.val, 42, "scaled_log", dataset="CALB")
        self.assertEqual(arm, "scaled_log")
        self.assertEqual(build.call_count, 1)
        self.assertEqual(build.call_args.args[0].batch_size, 8)

        # Training pushes the bias up. The smaller validation labels prefer epoch 1.
        z = np.array([-1, 0, 1]) / np.std([1, 2, 3])
        expected = np.exp(np.log(240) + (0.1 * z + 5e-5) * np.log(2))
        np.testing.assert_allclose(pred, expected, rtol=1e-6)
        x, _, lengths = self.val
        np.testing.assert_array_equal(query(x, lengths), pred)
        x[0, 1:] = 1e6
        x[1, 1:] = -1e6
        np.testing.assert_array_equal(query(x, lengths)[:2], pred[:2])

    def test_reject_invalid_selection_and_targets(self, _):
        with self.assertRaisesRegex(ValueError, "transform"):
            cp.fit(self.train, self.val, 42, choice="other")
        with self.assertRaisesRegex(ValueError, "positive"):
            cp.fit(example([120, 0]), self.val, 42)
        with self.assertRaisesRegex(ValueError, "vary"):
            cp.fit(example([120, 120]), self.val, 42)
        with self.assertRaisesRegex(ValueError, "length"):
            cp.fit((*self.train[:2], [1, 101]), self.val, 42)
