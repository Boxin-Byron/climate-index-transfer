"""Synthetic tests of the locked source and member-holdout scoring conventions."""

import json
import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("Source scores require NumPy") from exc

from ocean_fusion import selection as s


def source_predictions(cells=12):
    return np.full((cells, 5, 8, 18, 25), 4., dtype=np.float32), np.zeros((cells, 18, 25))


def holdout_predictions(years, offsets, cells=12):
    truth = np.broadcast_to(np.linspace(-1, 1, years), (cells, 3, years)).copy()
    offsets = np.asarray(offsets)
    predictions = truth[:, None, None] + offsets[None, None, :, :, None]
    return np.broadcast_to(predictions, (cells, 5, 2, 3, years)).copy(), truth


class SourceSelectionTests(unittest.TestCase):
    def test_ensemble_not_average_single_seed_selection(self):
        pred, truth = source_predictions()
        pred[:, :, 0] = np.array([-4, -2, 0, 2, 4])[None, :, None, None]
        pred[:, :, 1] = 0.5
        result = s.select_source(pred, truth)
        self.assertEqual(result['e16'], 1)
        self.assertEqual(result['e32'], 1)
        np.testing.assert_allclose(result['ensemble_rmse'][:2], [0, 0.5])
        np.testing.assert_allclose(result['single_seed_rmse'][:2], [2.4, 0.5])
        json.dumps(result, allow_nan=False)

    def test_exact_ties_take_earliest_within_each_budget(self):
        pred, truth = source_predictions(24)
        pred[:, :, 2:4] = 0.5
        pred[:, :, 6:8] = 0.25
        result = s.select_source(pred, truth)
        self.assertEqual(result['e16'], 4)
        self.assertEqual(result['e32'], 24)
        self.assertEqual(result['epochs'], [1, 2, 4, 8, 12, 16, 24, 32])

    def test_member_cell_rmse_can_reverse_pooled_ranking(self):
        pred, truth = source_predictions()
        pred[:, :, 0] = 0
        pred[0, :, 0, 0] = 100
        pred[:, :, 1] = 1
        pooled = np.sqrt((pred.mean(axis=1) ** 2).mean(axis=(0, 2, 3)))
        self.assertEqual(int(np.argmin(pooled)), 1)
        result = s.select_source(pred, truth)
        self.assertEqual(result['e16'], 1)
        self.assertEqual(result['e32'], 1)
        self.assertAlmostEqual(result['ensemble_rmse'][0], 100 / (12 * 18))

    def test_reject_missing_or_invalid_source_scores(self):
        pred, truth = source_predictions()
        for malformed in (pred[:, :4], pred[:, :, :7], pred[..., :24],
                          pred[:-1], pred.astype(np.complex64)):
            with self.subTest(shape=malformed.shape, dtype=malformed.dtype):
                with self.assertRaises(ValueError):
                    s.select_source(malformed, truth)
        for nonfinite in (np.nan, np.inf, -np.inf):
            pred[0, 0, 0, 0, 0] = nonfinite
            with self.assertRaises(ValueError):
                s.select_source(pred, truth)
        pred[0, 0, 0, 0, 0] = 0
        truth[-1, -1, -1] = np.nan
        with self.assertRaises(ValueError):
            s.select_source(pred, truth)


class BudgetAuditTests(unittest.TestCase):
    def test_equal_periods_and_member_directions(self):
        early, early_y = holdout_predictions(109, [[1, 2, 3], [0.5, 1, 1.5]])
        late, late_y = holdout_predictions(25, [[4, 5, 6], [5, 6, 7]])
        result = s.budget_audit(early, late, early_y, late_y, 8, 24)
        self.assertEqual(result['members'], [7, 14, 21])
        self.assertAlmostEqual(result['J16'], 3.5)
        self.assertAlmostEqual(result['J32'], 3.5)
        self.assertAlmostEqual(result['D'], 0.)
        np.testing.assert_allclose(result['member_D'], [-0.25, 0., 0.25], atol=1e-12)
        self.assertAlmostEqual(result['early']['D'], 1.)
        self.assertAlmostEqual(result['late']['D'], -1.)
        self.assertAlmostEqual(result['final_r'], 1.)
        self.assertAlmostEqual(result['final_center'], 0.)
        json.dumps(result, allow_nan=False)

    def test_undefined_correlations_propagate_without_losing_rmse_or_center(self):
        early, early_y = holdout_predictions(109, [[0, 0, 0], [0, 0, 0]])
        late, late_y = holdout_predictions(25, [[0, 0, 0], [0, 0, 0]])
        early[0, :, 1, 0] = 0.1
        late_y[1, 1] = 0.1
        result = s.budget_audit(early, late, early_y, late_y, 1, 32)
        self.assertIsNone(result['final_r'])
        self.assertIsNone(result['early']['member_final_r'][0])
        self.assertIsNone(result['late']['member_final_r'][1])
        self.assertAlmostEqual(result['late']['member_final_r'][2], 1.)
        self.assertEqual(result['undefined_r_count'], 2)
        self.assertGreater(result['final_center'], 0.)
        self.assertGreater(result['J32'], 0.)
        json.dumps(result, allow_nan=False)

    def test_same_snapshot_and_invalid_epochs_or_data(self):
        early, early_y = holdout_predictions(109, [[1, 2, 3], [1, 2, 3]])
        late, late_y = holdout_predictions(25, [[4, 5, 6], [4, 5, 6]])
        result = s.budget_audit(early, late, early_y, late_y, 8, 8)
        self.assertEqual(result['D'], 0.)
        self.assertEqual(result['member_D'], [0., 0., 0.])
        for epochs in ((24, 32), (8, 12), (1.0, 32), (True, 32)):
            with self.assertRaises(ValueError):
                s.budget_audit(early, late, early_y, late_y, *epochs)
        early[0, 0, 1, 0, 0] += 1
        with self.assertRaises(ValueError):
            s.budget_audit(early, late, early_y, late_y, 8, 8)
        with self.assertRaises(ValueError):
            s.budget_audit(early[..., :-1], late, early_y, late_y, 8, 32)
        late[0, 0, 0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            s.budget_audit(early, late, early_y, late_y, 8, 32)


if __name__ == '__main__':
    unittest.main()
