import unittest

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor

from models import TracePosterior, TraceRetrieval


class TraceCandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        cls.train = (rng.normal(size=(8, 6, 3, 300)).astype("float32"),
                     np.arange(120, 920, 100), np.array([6, 6, 6, 6, 5, 5, 4, 3]))
        cls.val = (rng.normal(size=(3, 6, 3, 300)).astype("float32"),
                   np.array([330, 510, 410]), np.array([6, 4, 5]))

    def test_only_observed_prefixes_in_cell_order(self):
        x, _, lengths = self.val
        different = x.copy()
        different[0, 3:] *= -100
        different[1:] *= 10
        for module in (TraceRetrieval, TracePosterior):
            with self.subTest(module=module.__name__):
                state = torch.random.get_rng_state()
                choice, val_pred, predict = module.fit(self.train, self.val, seed=42)
                self.assertIsInstance(choice, str)
                self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
                self.assertEqual(val_pred.shape, (15,))
                self.assertTrue(np.all(np.isfinite(val_pred) & (val_pred > 0)))
                np.testing.assert_allclose(predict(different, lengths)[:3], val_pred[:3], rtol=1e-6)
                separate = [predict(x[i:i+1, :n], [n]) for i, n in enumerate(lengths)]
                np.testing.assert_allclose(np.concatenate(separate), val_pred, rtol=1e-6)

    def test_retrieval_excludes_its_own_lifetime_and_missing_references(self):
        x, y, lengths = self.train
        inputs = TraceRetrieval._curves(x, lengths)
        features, lives = TraceRetrieval._neighbours(inputs, inputs, torch.tensor(y), exclude_self=True)
        self.assertTrue(torch.isfinite(features).all())
        self.assertFalse((lives.numpy() == np.repeat(y, lengths)[:, None]).any())
        for i, prefix in enumerate(np.concatenate([np.arange(1, n+1) for n in lengths])):
            self.assertTrue(np.isin(lives[i].numpy(), y[lengths >= prefix]).all())

    def test_fixed_readout_is_reused_and_does_not_depend_on_validation_labels(self):
        x, _, lengths = self.val
        chosen, p, _ = TracePosterior.fit(self.train, self.val, 42, choice="risk_0.25")
        self.assertEqual(chosen, "risk_0.25")
        _, q, _ = TracePosterior.fit(self.train, (x, np.full(3, 5000), lengths), 42, choice=chosen)
        np.testing.assert_array_equal(p, q)

    def test_leaf_aggregation_accounts_for_multiple_prefixes_per_cell(self):
        # A single constant leaf with one sample from the first cell and three from the second.
        forest = ExtraTreesRegressor(n_estimators=2, random_state=42)
        x = np.ones((4, 1))
        forest.fit(x, np.array([100, 400, 400, 400]))
        w = TracePosterior._distribution(forest, x, np.array([0, 1, 1, 1]), 2, x[:1])
        np.testing.assert_allclose(w, [[.25, .75]])
        outputs = TracePosterior._readouts(np.array([100, 400]), w)
        np.testing.assert_array_equal(outputs["median"], [400])
        np.testing.assert_array_equal(outputs["weighted"], [100])
        np.testing.assert_allclose(outputs["geometric"], [100**.25 * 400**.75])

    def test_invalid_prefix_counts_and_unknown_models(self):
        for module in (TraceRetrieval, TracePosterior):
            with self.subTest(module=module.__name__):
                with self.assertRaises(ValueError):
                    module.fit(self.train, self.val, 42, choice="unknown")
                with self.assertRaises(ValueError):
                    module.fit((*self.train[:2], np.zeros(8, dtype=int)), self.val, 42)


if __name__ == "__main__":
    unittest.main()
