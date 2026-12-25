"""Tests for scripts/fno_winter_aux.py (synthetic data only; no climate files)."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fno_winter_aux as fwa  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

aux = fwa.aux
N = aux.N_FULL_YEARS
YEARS = aux.FULL_YEARS


def make_truth(rng):
    return [float(v) for v in 1.2 * np.sin(np.arange(N) * 0.9) + 0.3 * rng.randn(N)]


# Literal names of load_atmospheric_features' return keys (not taken from fwa).
ATM_LITERAL_KEYS = (
    "soi_mam",
    "slp_grad_mam",
    "olr_w_mam",
    "olr_c_mam",
    "olr_e_mam",
    "olr_idx_mam",
)


def make_atm(rng):
    return {k: [float(v) for v in rng.randn(N)] for k in ATM_LITERAL_KEYS}


def make_seed_preds(truth, rng, offsets=(0.0, 0.0, 0.0)):
    return {
        s: [float(t + o + 0.4 * e) for t, e in zip(truth, rng.randn(N))]
        for s, o in zip(fwa.SEEDS, offsets)
    }


def make_sealed(truth, seed_preds, poison_value=99.0):
    """Sealed-manifest-like dict; every non-FNO-Transformer entry is poisoned."""
    predictions = {}
    for sp in score_spatials():
        for tp in score_temporals():
            predictions[(sp, tp)] = {}
            for stage in ("pre", "post", "scratch"):
                predictions[(sp, tp)][stage] = {
                    s: [poison_value] * N for s in fwa.SEEDS
                }
    # FNO+Transformer: real post, poisoned pre/scratch
    predictions[("fno", "transformer")]["post"] = {
        s: list(v) for s, v in seed_preds.items()
    }
    return {"truth": list(truth), "predictions": predictions}


def score_spatials():
    return ("cnn", "unet", "fno")


def score_temporals():
    return ("lstm", "transformer")


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.truth = [0.1 * i for i in range(N)]
        self.seed_preds = {
            s: [0.1 * i + 0.01 * s for i in range(N)] for s in fwa.SEEDS
        }

    def test_only_fno_transformer_post_is_used(self):
        """(a) Poisoning every other model/stage leaves the selection unchanged."""
        clean = make_sealed(self.truth, self.seed_preds, poison_value=0.0)
        dirty = make_sealed(self.truth, self.seed_preds, poison_value=float("nan"))
        dirty["predictions"][("fno", "transformer")]["pre"] = {
            s: [-77.0] * N for s in fwa.SEEDS
        }
        dirty["predictions"][("fno", "transformer")]["scratch"] = {
            s: [77.0] * N for s in fwa.SEEDS
        }
        dirty["predictions"][("fno", "lstm")]["post"] = {
            s: [1e6] * N for s in fwa.SEEDS
        }
        a = fwa.select_fno_transformer_post(clean)
        b = fwa.select_fno_transformer_post(dirty)
        self.assertEqual(a, b)
        self.assertEqual(sorted(a[1]), list(fwa.SEEDS))
        self.assertEqual(a[1][43], self.seed_preds[43])

    def test_extra_seed_ignored_missing_seed_errors(self):
        sealed = make_sealed(self.truth, self.seed_preds)
        sealed["predictions"][("fno", "transformer")]["post"][45] = [5.0] * N
        _, members = fwa.select_fno_transformer_post(sealed)
        self.assertEqual(tuple(sorted(members)), fwa.SEEDS)
        del sealed["predictions"][("fno", "transformer")]["post"][44]
        with self.assertRaisesRegex(ValueError, "Missing seed 44"):
            fwa.select_fno_transformer_post(sealed)

    def test_wrong_length_and_nonfinite_error(self):
        sealed = make_sealed(self.truth, self.seed_preds)
        sealed["predictions"][("fno", "transformer")]["post"][42] = [0.0] * (N - 1)
        with self.assertRaisesRegex(ValueError, "expected 34"):
            fwa.select_fno_transformer_post(sealed)
        sealed = make_sealed(self.truth, self.seed_preds)
        sealed["predictions"][("fno", "transformer")]["post"][43][3] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            fwa.select_fno_transformer_post(sealed)
        sealed = make_sealed(self.truth[:-1], self.seed_preds)
        with self.assertRaisesRegex(ValueError, "truth"):
            fwa.select_fno_transformer_post(sealed)

    def test_missing_model_key_errors(self):
        sealed = make_sealed(self.truth, self.seed_preds)
        del sealed["predictions"][("fno", "transformer")]
        with self.assertRaises(ValueError):
            fwa.select_fno_transformer_post(sealed)

    def test_seed_set_consistency_checked(self):
        sealed = make_sealed(self.truth, self.seed_preds)
        self.assertEqual(tuple(aux.SEEDS), tuple(fwa.score_djf.SEEDS))
        self.assertEqual(tuple(aux.SEEDS), (42, 43, 44))
        with mock.patch.object(fwa.score_djf, "SEEDS", (42, 43, 45)):
            with self.assertRaisesRegex(ValueError, "Seed sets"):
                fwa.select_fno_transformer_post(sealed)

    def test_registry_has_nine_experiments(self):
        names = [n for n, _, _ in fwa.EXPERIMENTS]
        self.assertEqual(len(names), 9)
        self.assertEqual(
            fwa.EXPERIMENTS[-1],
            ("B12_pressure", ("ocean", "soi_mam", "slp_grad_mam"), "ridge"),
        )
        self.assertEqual(fwa.EXPERIMENTS[:8], tuple(aux.EXPERIMENTS))


@unittest.skipIf(np is None, "numpy not installed")
class NumericTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.RandomState(7)
        self.truth = make_truth(self.rng)
        self.atm = make_atm(self.rng)

    def test_mean_then_score(self):
        """(b) Main result scores the seed-mean forecast, not mean of seed scores."""
        seeds = make_seed_preds(self.truth, self.rng, offsets=(1.0, -1.0, 0.0))
        res = fwa.compute_all(self.truth, seeds, self.atm, n_boot=50)
        mean = [sum(seeds[s][i] for s in fwa.SEEDS) / 3.0 for i in range(N)]
        t_eval = np.asarray(self.truth[aux.FULL_YEARS.index(2000):])
        p_eval = np.asarray(mean[aux.FULL_YEARS.index(2000):])
        rmse_mean = float(np.sqrt(np.mean((p_eval - t_eval) ** 2)))

        rows = {(r[0], r[3]): r for r in res["metrics_rows"]}
        main_raw = float(rows[(fwa.MAIN_MEMBER, "B0_raw")][8])
        self.assertAlmostEqual(main_raw, rmse_mean, places=7)
        seed_rmse = [float(rows[("seed_%d" % s, "B0_raw")][8]) for s in fwa.SEEDS]
        self.assertGreater(sum(seed_rmse) / 3.0, main_raw + 0.3)  # differs materially
        # Calibrated main result == expanding-window ridge on the averaged series.
        expect = aux.run_expanding_experiment(
            aux.FULL_YEARS, self.truth, mean,
            np.column_stack([mean]), "ridge", aux.EVAL_YEARS, 0.1,
        )
        np.testing.assert_allclose(
            res["preds"][fwa.MAIN_MEMBER]["B0_cal"], expect, atol=1e-12
        )
        self.assertEqual(len(res["metrics_rows"]), 4 * 9)
        self.assertEqual(len(res["yearly_rows"]), 4 * 9 * 18)

    def test_training_cutoff_no_future_leak(self):
        """(c) Year Y fit uses <= Y-2 only (plus year-Y predictors)."""
        ocean = make_seed_preds(self.truth, self.rng)[42]
        base = fwa.run_experiments(self.truth, ocean, self.atm)
        year = 2005
        idx = YEARS.index(year)
        eidx = aux.EVAL_YEARS.index(year)

        def poisoned(series, from_year, keep_year=None):
            a = np.array(series, dtype=float)
            for i, yr in enumerate(YEARS):
                if yr >= from_year and yr != keep_year:
                    a[i] += 1000.0 + i
            return a

        # Contaminate Y-1, Y+1.. everywhere; truth from Y-1 onward incl. Y.
        t2 = poisoned(self.truth, year - 1)
        o2 = poisoned(ocean, year - 1, keep_year=year)
        a2 = {k: poisoned(v, year - 1, keep_year=year) for k, v in self.atm.items()}
        dirty = fwa.run_experiments(t2, o2, a2)
        for name, _, mode in fwa.EXPERIMENTS:
            self.assertAlmostEqual(
                float(dirty[name][eidx]), float(base[name][eidx]), places=9, msg=name
            )
        # Power check: contaminating Y-2 (a legal training year) must change it.
        t3 = poisoned(self.truth, year - 2)
        t3[idx - 1:] = np.asarray(self.truth)[idx - 1:]
        changed = fwa.run_experiments(t3, ocean, self.atm)
        self.assertNotAlmostEqual(
            float(changed["B0_cal"][eidx]), float(base["B0_cal"][eidx]), places=3
        )
        # Raw mode is the unmodified year-Y forecast.
        self.assertAlmostEqual(float(base["B0_raw"][eidx]), ocean[idx])

    def test_atm_keys_match_loader_keys(self):
        self.assertEqual(set(fwa.ATM_KEYS), set(ATM_LITERAL_KEYS))
        self.assertEqual(set(self.atm), set(fwa.ATM_KEYS))

    def test_loo_matches_brute_force(self):
        e1 = self.rng.randn(18)
        e0 = self.rng.randn(18)
        loo = fwa.loo_rmse_diffs(e1, e0)
        for j in range(18):
            m = np.arange(18) != j
            ref = np.sqrt(np.mean(e1[m] ** 2)) - np.sqrt(np.mean(e0[m] ** 2))
            self.assertAlmostEqual(float(loo[j]), float(ref), places=12)
        j15 = aux.EVAL_YEARS.index(2015)
        self.assertAlmostEqual(
            fwa.omit_year_rmse_diff(e1, e0, 2015), float(loo[j15]), places=12
        )

    def test_paired_structure_and_determinism(self):
        seeds = make_seed_preds(self.truth, self.rng)
        r1 = fwa.compute_all(self.truth, seeds, self.atm, n_boot=60, boot_seed=5)
        r2 = fwa.compute_all(self.truth, seeds, self.atm, n_boot=60, boot_seed=5)
        self.assertEqual(r1["paired_rows"], r2["paired_rows"])
        rows = r1["paired_rows"]
        self.assertEqual(len(rows), 4 * 16)
        self.assertEqual({r[2] for r in rows}, {"B0_raw", "B0_cal", "B4_joint_negctrl"})
        self.assertIn(
            (fwa.MAIN_MEMBER, "B4_joint", "B4_joint_negctrl"),
            {(r[0], r[1], r[2]) for r in rows},
        )
        self.assertIn(
            (fwa.MAIN_MEMBER, "B0_cal", "B0_raw"), {(r[0], r[1], r[2]) for r in rows}
        )
        for r in rows:
            self.assertEqual(len(r), len(fwa.PAIRED_HEADER))
            self.assertLessEqual(float(r[5]), float(r[6]))  # CI ordered

    def test_features_interface_end_to_end(self):
        """(d) Mocked loaders with the real return structure drive the full CLI path."""
        seeds = make_seed_preds(self.truth, self.rng)
        sealed = make_sealed(self.truth, seeds)
        calls = []

        def fake_load(data_dir, audit_csv, years=aux.FULL_YEARS):
            calls.append(tuple(years))
            return {k: list(v) for k, v in self.atm.items()}, {
                "soi.long.data": "0" * 64
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit = root / "audit.csv"
            audit.write_text("source,sha256\n", encoding="utf-8")
            out = root / "out"
            with mock.patch.object(
                fwa.score_djf,
                "load_factorial_runs",
                autospec=True,
                side_effect=lambda runs_root: sealed,
            ), mock.patch.object(
                aux, "load_atmospheric_features", autospec=True, side_effect=fake_load
            ):
                fwa.run_pipeline(root / "runs", out, root / "d", audit, n_boot=40)
                self.assertEqual(calls, [tuple(aux.FULL_YEARS)])
                self.assertEqual(
                    sorted(p.name for p in out.iterdir()),
                    ["metrics.csv", "paired.csv", "run_meta.json", "yearly_predictions.csv"],
                )
                with (out / "metrics.csv").open(encoding="utf-8") as fh:
                    rows = list(csv.reader(fh))
                self.assertEqual(tuple(rows[0]), fwa.METRICS_HEADER)
                self.assertEqual(len(rows), 1 + 36)
                # Numeric check: CSV main raw RMSE == RMSE of the 3-seed mean series
                # (other models are poisoned to 99 in the sealed dict).
                mean = [sum(seeds[s][i] for s in fwa.SEEDS) / 3.0 for i in range(N)]
                k = aux.FULL_YEARS.index(aux.EVAL_FIRST_YEAR)
                diff = np.asarray(mean[k:]) - np.asarray(self.truth[k:])
                want = float(np.sqrt(np.mean(diff ** 2)))
                hit = [r for r in rows[1:] if r[0] == fwa.MAIN_MEMBER and r[3] == "B0_raw"]
                self.assertEqual(len(hit), 1)
                self.assertAlmostEqual(float(hit[0][8]), want, places=7)
                with (out / "paired.csv").open(encoding="utf-8") as fh:
                    self.assertEqual(tuple(next(csv.reader(fh))), fwa.PAIRED_HEADER)
                meta_text = (out / "run_meta.json").read_text(encoding="utf-8")
                meta = json.loads(meta_text)
                self.assertEqual(meta["backbone"]["seeds"], [42, 43, 44])
                self.assertEqual(meta["bootstrap"]["n_resamples"], 40)
                self.assertEqual(len(meta["experiments"]), 9)
                for secret in (tmp, str(root.name), "\\\\", "C:/", "/home/", "TOKEN"):
                    self.assertNotIn(secret, meta_text)
                # Non-empty output dir is refused, and nothing is loaded first.
                with mock.patch.object(
                    fwa.score_djf,
                    "load_factorial_runs",
                    side_effect=AssertionError,
                ):
                    with self.assertRaises(FileExistsError):
                        fwa.run_pipeline(root / "runs", out, root / "d", audit, n_boot=40)

    def test_bad_features_rejected(self):
        short = {k: list(v) for k, v in self.atm.items()}
        short["olr_c_mam"] = short["olr_c_mam"][:-1]
        with self.assertRaisesRegex(ValueError, "olr_c_mam"):
            fwa.check_atm_features(short)
        missing = {k: list(v) for k, v in self.atm.items() if k != "soi_mam"}
        self.assertEqual(len(missing), 5)
        with self.assertRaisesRegex(ValueError, "soi_mam"):
            fwa.check_atm_features(missing)
        fwa.check_atm_features(self.atm)  # complete dict passes


if __name__ == "__main__":
    unittest.main()
