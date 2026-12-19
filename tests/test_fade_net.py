import unittest
from unittest.mock import patch

import numpy as np
import torch

from models.FadeNet import ARMS, _train_one, fit_fade
from models.TraceProfiles import encode, predict


def curves(cells, steps):
    t = np.linspace(0, 1, 150)
    raw = np.empty((cells, steps, 3, 300), dtype=np.float32)
    raw[:, :, 0] = np.r_[.6 + .4 * t, 1 - .4 * t]
    raw[:, :, 1] = np.r_[np.ones(150), -np.ones(150)]
    fade = .01 * np.arange(1, cells + 1)[:, None] * np.arange(steps)
    raw[:, :, 2] = (1 - fade[..., None]) * np.tile(t, 2)
    return raw


class TraceProfileTests(unittest.TestCase):
    def test_margin_prefix_order_and_padding(self):
        x = curves(2, 8)
        x[0, 6:] = np.nan
        feat = encode(x, [6, 8])
        np.testing.assert_array_equal(feat["k"], np.r_[1:7, 1:9])
        np.testing.assert_allclose(feat["margin"][:, :5], .2)
        self.assertAlmostEqual(float(feat["margin"][0, 5]), .97 / .98 - .8, places=6)
        with self.assertRaises(ValueError):
            encode(x, [7, 8])
        with self.assertRaises(ValueError):
            encode(x, [6, 9])

    def test_profiles_exclude_future_and_other_cells(self):
        x = curves(3, 12)
        full = encode(x, [12, 12, 12])
        for n in (1, 4, 5, 6, 10):
            observed = encode(x[:1, :n], [n])
            for key in ("full", "core", "margin", "v", "drift"):
                np.testing.assert_array_equal(observed[key], full[key][:1, :n])

    def test_selected_profile_matches_the_full_pool(self):
        train = encode(curves(4, 8), [7, 8, 8, 8])
        query = encode(curves(2, 8), [8, 6])
        life = [400, 300, 200, 150]
        pool = predict(train, life, query, 42)
        self.assertEqual(len(pool), 9)
        for name in ("rate_median", "physical_neighbors"):
            fixed = predict(train, life, query, 42, only=name)
            self.assertEqual(list(fixed), [name])
            np.testing.assert_array_equal(fixed[name], pool[name])
            self.assertTrue((fixed[name] > query["k"]).all())
        with self.assertRaises(ValueError):
            predict(train, life, query, 42, only="unknown")


class FadeNetTests(unittest.TestCase):
    def setUp(self):
        self.train = encode(curves(4, 12), [11, 12, 11, 12])
        self.val = encode(curves(2, 12), [12, 10])
        self.args = (self.train, [480, 340, 240, 170], self.val, [450, 320], 42)

    def test_invalid_labels_or_arms(self):
        with self.assertRaises(ValueError):
            fit_fade(*self.args, arm="missing")
        for invalid in ([100], [100, 12, 110, 150], [np.nan, 200, 300, 400]):
            with self.assertRaises(ValueError):
                fit_fade(self.train, invalid, *self.args[2:])

    def test_validation_selection_and_fixed_arm_replay(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        state = torch.random.get_rng_state()
        with patch("models.FadeNet._train_one", wraps=_train_one) as train:
            name, val, forecast = fit_fade(*self.args)
            self.assertEqual([call.args[-1] for call in train.call_args_list], list(ARMS))
            train.reset_mock()
            fixed, replay, _ = fit_fade(*self.args, arm=name)
            train.assert_called_once()
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(fixed, name)
        self.assertEqual(val.shape, (22,))
        np.testing.assert_array_equal(val, replay)
        np.testing.assert_array_equal(val, forecast(self.val))
        changed = curves(2, 12)
        changed[0, 8:] *= 2
        changed[1] *= 3
        actual = forecast(encode(changed, [12, 10]))
        np.testing.assert_array_equal(val[:8], actual[:8])

if __name__ == "__main__":
    unittest.main()
