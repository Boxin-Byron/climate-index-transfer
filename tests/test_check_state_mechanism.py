"""Synthetic checks for the independent seventh-round mechanism tables."""

import importlib.util
import unittest

if all(importlib.util.find_spec(name) for name in ("numpy", "scipy", "torch")):
    import numpy as np
    from validation import check_state_mechanism as check
else:
    check = None


def fixture():
    models = "ABC"
    arms = ("R", "U", "UG", "V", "VG")
    center = np.arange(12)[None, :, None] + 10.0
    time = np.arange(79)[:, None, None] - 67.0
    y = np.broadcast_to(center + time, (79, 12, 22))
    p = 0.5 * time + center + np.zeros((1, 1, 22))
    seeds = np.arange(-2.0, 3.0)[:, None, None, None]
    # Each learned increment equals 0.25*t plus an epoch-dependent offset.
    components = np.zeros((3, 5, 5, 2, 3, 79, 12, 22))
    for mi in range(3):
        for ai in range(5):
            for ep in range(2):
                components[mi, ai, :, ep, 0] = 0.1 * time + seeds + ep
                components[mi, ai, :, ep, 1] = 0.05 * time
                components[mi, ai, :, ep, 2] = 0.1 * time
    w = np.zeros((3, 2, 12, 22))
    w[:, 0] = 0.25
    w[:, 1] = 0.5
    preds = {}
    forecasts = {"p": p}
    for mi, model in enumerate(models):
        for ai, arm in enumerate(arms):
            preds[model, arm] = components[mi, ai].sum(axis=2) + (0 if arm == "R" else p)
        preds[model, "W"] = p + w[mi][None, :, None] * components[mi, 4].sum(axis=2)
        for arm in (*arms, "W"):
            epochs = preds[model, arm].mean(axis=0)
            f = epochs[0].copy()
            if model != "A":
                f[..., :5] = epochs[1, ..., :5]
            forecasts[model + "_" + arm] = f
    # The mixed response varies by time and season, so averaging absolute values matters.
    sign = (2 * (np.arange(23) % 2) - 1.0)[:, None, None]
    thermal = np.empty((3, 5, 5, 2, 4, 23, 12, 22))
    exchange = np.empty((3, 5, 5, 2, 38, 12, 22))
    for mi, model in enumerate(models):
        for ai, arm in enumerate(arms):
            for group, tilt in enumerate((4.0, 6.0)):
                for corner, (h, d) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
                    # Seed-specific mixed effects cancel before the absolute-value operation.
                    interaction = 0.04 * h * d * (group * 5 * sign + seeds)
                    thermal[mi, ai, :, group, corner] = 0.2 * h * 2 + 0.2 * d * tilt + interaction
            swapped = np.concatenate((np.full((15, 1, 1), 4.0), np.full((23, 1, 1), -2.0)))
            exchange[mi, ai, :, 0] = forecasts[model + "_" + arm][-38:] + swapped
            exchange[mi, ai, :, 1] = forecasts[model + "_" + arm][-38:] - swapped
    fit_truth = np.broadcast_to(center + (2 * (np.arange(70) % 2) - 1.0)[:, None, None], (70, 12, 22))
    reference = np.stack((np.broadcast_to(center[0], (12, 22)), np.full((12, 22), 2.0)))
    theta = np.zeros((7, 12, 22))
    theta[[2, 3, 6]] = np.array([1.0, 2.0, 3.0])[:, None, None]
    return (
        dict(
            truth=y,
            p=p,
            fit_truth=fit_truth,
            reference=reference,
            thermal=thermal,
            exchange=exchange,
            components=components,
            theta=theta,
        ),
        w,
        preds,
        forecasts,
    )


@unittest.skipIf(check is None, "NumPy, SciPy and Torch required")
class StateMechanismReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arrays, cls.w, cls.preds, cls.forecasts = fixture()
        cls.result = check.tables(cls.arrays, cls.w, cls.preds, cls.forecasts)

    def row(self, table, **keys):
        return next(r for r in self.result[table] if all(r[key] == value for key, value in keys.items()))

    def test_table_coverage_and_drift(self):
        self.assertEqual({k: len(v) for k, v in self.result.items()}, check.ROWS)
        row = self.row("drift", model="A", arm="p", transition="early-middle", band="2-6")
        self.assertAlmostEqual(row["forecast_change"], 14.0)
        self.assertAlmostEqual(row["target_change"], 28.0)
        self.assertAlmostEqual(row["bias_change"], -14.0)
        self.assertAlmostEqual(row["gap_ms"], 196.0)
        self.assertAlmostEqual(row["gap_abs"], 14.0)

    def test_components_and_locked_checkpoint(self):
        row = self.row("components", model="B", arm="W", period="1950-1972", band="2-6")
        self.assertAlmostEqual(row["base_mean"], 0.5)
        self.assertAlmostEqual(row["direct_mean"], 0)
        self.assertAlmostEqual(row["total_mean"], 16.0)
        variance = np.var(np.arange(23))
        self.assertAlmostEqual(row["inc_var"], 0.125**2 * variance)
        self.assertAlmostEqual(row["inc_error_cov"], 0.125 * 0.5 * variance)
        self.assertAlmostEqual(row["delta_centered"], (0.125**2 - 2 * 0.125 * 0.5) * variance)
        self.assertAlmostEqual(row["p_inc_cov"], 0.125 * 0.5 * variance)
        self.assertAlmostEqual(row["gate_sd"], 0.075 * np.sqrt(variance))

    def test_physical_anchor_slope_and_exchange(self):
        row = self.row("physics", model="A", arm="W", band="2-6")
        self.assertAlmostEqual(row["heat_gain"], 1.25)
        self.assertAlmostEqual(row["static_gain"], 2.5)
        self.assertAlmostEqual(row["tendency_gain"], 3.75)
        self.assertAlmostEqual(row["static_mixed"], 0)
        self.assertAlmostEqual(row["dynamic_mixed"], -1.25 / 23)
        self.assertAlmostEqual(row["dynamic_abs"], 1.25)
        self.assertAlmostEqual(row["window_response"], 0.75)
        self.assertAlmostEqual(row["paired_response"], -0.75)
        self.assertAlmostEqual(row["window_abs"], 0.75)
        self.assertAlmostEqual(row["paired_abs"], 0.75)

    def test_extremes_and_signals_have_different_selection(self):
        extreme = self.row("extremes", model="A", arm="p", band="2-6", state="warm")
        self.assertEqual((extreme["n_windows"], extreme["n_seasons"]), (120, 12))
        self.assertAlmostEqual(extreme["observed"], 6.5)
        self.assertAlmostEqual(extreme["forecast"], 3.25)
        self.assertAlmostEqual(extreme["mae"], 3.25)
        signal = self.row("signals", model="A", arm="p", band="2-6", state="warm")
        self.assertEqual((signal["n_samples"], signal["n_cells"]), (8 * 60, 60))
        self.assertAlmostEqual(signal["observed"], 7.5)
        self.assertAlmostEqual(signal["forecast"], 3.75)
        self.assertAlmostEqual(signal["mae"], 3.75)

    def test_seed_ensemble_and_pooled_amplitude(self):
        row = self.row("seeds", model="A", arm="p", band="2-6")
        self.assertAlmostEqual(row["mean_seed_rmse"], row["ensemble_rmse"])
        self.assertAlmostEqual(row["mean_seed_ratio"], 0.5)
        self.assertEqual(row["scale_over"], 0)
        self.assertAlmostEqual(row["pooled_slope"], 2)
        self.assertAlmostEqual(row["pooled_gain"], 0.25 * np.var(np.arange(23)))
        row = self.row("seeds", model="A", arm="U", band="2-6")
        self.assertGreater(row["mean_seed_rmse"], row["ensemble_rmse"])
        self.assertAlmostEqual(row["ensemble_ratio"], 0.75)
