"""Synthetic tests for scripts/fno_feature_fusion.py (no real data, no network).

Run from the project root, e.g. ``python -m unittest tests.test_feature_fusion`` or
``python tests/test_feature_fusion.py``.  The module is skipped cleanly when numpy or
torch (needed by models/factorial.py) are missing; scipy and netCDF4 are only needed by the
real-data pipeline, not by these tests.
"""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "scripts"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import numpy as np
    import torch

    fff = None
    _IMPORT_ERROR = ""
    try:
        import fno_feature_fusion as fff  # type: ignore
    except ImportError as exc:  # pragma: no cover
        _IMPORT_ERROR = str(exc)
    HAVE_DEPS = fff is not None
except ImportError as exc:  # pragma: no cover
    HAVE_DEPS = False
    _IMPORT_ERROR = str(exc)

SKIP_MSG = "numpy/torch (and the project modules) are required: %s" % (
    _IMPORT_ERROR if not HAVE_DEPS else ""
)
YEARS = list(range(1984, 2018))


@unittest.skipUnless(HAVE_DEPS, SKIP_MSG)
class FusionSyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        seasonal_forecaster, _ = fff.import_factorial()
        cls.models = [
            fff.freeze(seasonal_forecaster("fno", "transformer", months=3)) for _ in range(3)
        ]
        gen = torch.Generator().manual_seed(1)
        cls.x = torch.randn(34, 3, 2, 24, 72, generator=gen)
        cls.z = [fff.encode_months(m, cls.x) for m in cls.models]
        rng = np.random.RandomState(2)
        cls.aux = rng.normal(size=(34, 3, 5))
        cls.truth = rng.normal(size=34)

    # -- constants / registry -------------------------------------------------
    def assertClose(self, a, b, tol=1e-12):
        a_arr = np.asarray(a, dtype=np.float64)
        b_arr = np.asarray(b, dtype=np.float64)
        self.assertEqual(a_arr.shape, b_arr.shape)
        self.assertLessEqual(float(np.max(np.abs(a_arr - b_arr))) if a_arr.size else 0.0, tol)

    def test_registry_and_constants(self):
        fff.validate_constants()
        self.assertEqual(fff.N_STEPS, 100)
        self.assertEqual(fff.LEARNING_RATE, 0.03)
        self.assertEqual(fff.L2_WEIGHT, 0.01)
        self.assertEqual(fff.GATE_SCALE, 0.20)
        ncoef = {n: (None if c is None else 1 + len(c)) for n, c, _ in fff.SCHEMES}
        self.assertEqual(
            ncoef,
            {fff.RAW: None, fff.BIAS: 1, fff.PRESSURE: 3, fff.OLR: 4, fff.JOINT: 6,
             fff.JOINT_SHIFT: 6},
        )
        pairs = fff.pair_list()
        for exp in (fff.JOINT, fff.JOINT_SHIFT, fff.PRESSURE, fff.OLR):
            self.assertIn((exp, fff.RAW), pairs)
            self.assertIn((exp, fff.BIAS), pairs)
        self.assertIn((fff.BIAS, fff.RAW), pairs)
        self.assertIn((fff.JOINT, fff.JOINT_SHIFT), pairs)

    # -- all-zero recovery ------------------------------------------------------
    def test_all_zero_recovery(self):
        g0 = fff.gate_factors(
            torch.zeros(()), torch.zeros(5), torch.randn(34, 3, 5)
        )
        self.assertTrue(torch.equal(g0, torch.ones(34, 3)))
        self.assertTrue(torch.equal(fff.modulate(self.z[0], g0), self.z[0]))
        archived = {}
        for i, (seed, model) in enumerate(zip(fff.SEEDS, self.models)):
            with torch.no_grad():
                full = model(self.x)
                zero = fff.forward_from_modulated(model, fff.modulate(self.z[i], g0))
            self.assertLessEqual(float((full - zero).abs().max()), 1e-5)
            archived[seed] = [float(v) for v in full.double().tolist()]
        report = fff.check_zero_gate(self.models, self.z, archived)
        self.assertEqual(set(report), {"seed_42", "seed_43", "seed_44", "ensemble"})
        self.assertTrue(all(v <= fff.ZERO_GATE_TOL for v in report.values()))
        bad = copy.deepcopy(archived)
        bad[43][7] += 1e-3
        with self.assertRaises(ValueError):
            fff.check_zero_gate(self.models, self.z, bad)

    # -- gradient exists, backbone frozen ----------------------------------------
    def test_gradient_flows_and_backbone_frozen(self):
        b = torch.zeros((), requires_grad=True)
        w = torch.zeros(5, requires_grad=True)
        a = torch.randn(34, 3, 5, generator=torch.Generator().manual_seed(3))
        g = fff.gate_factors(b, w, a)
        h = fff.modulate(self.z[0], g)
        self.assertTrue(h.requires_grad)
        h.retain_grad()
        out = fff.forward_from_modulated(self.models[0], h)
        self.assertTrue(out.requires_grad)
        ((out - 1.0) ** 2).mean().backward()
        self.assertIsNotNone(h.grad)
        self.assertGreater(float(h.grad.abs().sum()), 0.0)
        for p in (b, w):
            self.assertIsNotNone(p.grad)
            self.assertGreater(float(p.grad.abs().sum()), 0.0)
        for model in self.models:
            self.assertFalse(model.training)
            for param in model.parameters():
                self.assertFalse(param.requires_grad)
                self.assertIsNone(param.grad)
        big = fff.gate_factors(torch.full((), 50.0), None, torch.zeros(2, 3, 0))
        self.assertTrue(torch.allclose(big, torch.full((2, 3), 1.2)))
        low = fff.gate_factors(torch.full((), -50.0), None, torch.zeros(2, 3, 0))
        self.assertTrue(torch.allclose(low, torch.full((2, 3), 0.8)))

    def test_fit_keeps_backbone_untouched_and_loss_definition(self):
        before = [copy.deepcopy(m.state_dict()) for m in self.models]
        idx = torch.arange(15)
        a = torch.as_tensor(self.aux[:15].astype(np.float32))
        y = torch.as_tensor(self.truth[:15].astype(np.float32))
        res = fff.fit_gate(self.models, [z[idx] for z in self.z], a, y)
        for m, sd in zip(self.models, before):
            for key, val in m.state_dict().items():
                self.assertTrue(torch.equal(val, sd[key]))
        fff.assert_frozen(self.models)
        self.assertIsNotNone(res["w"])
        # step-0 loss: zero coefficients -> mean-of-seeds forecast, plain MSE, no penalty
        with torch.no_grad():
            ens = torch.stack(
                [fff.forward_from_modulated(m, z[idx]) for m, z in zip(self.models, self.z)]
            ).mean(dim=0)
            expected = float(torch.mean((ens - y) ** 2))
        self.assertAlmostEqual(res["loss_history"][0], expected, places=5)
        # loss_final = one extra no_grad evaluation at the final coefficients
        with torch.no_grad():
            g_fin = fff.gate_factors(res["b"], res["w"], a)
            ens_fin = fff.ensemble_forward(self.models, [z[idx] for z in self.z], g_fin)
            pen = res["b"] ** 2 + (res["w"] ** 2).sum()
            fin = float(torch.mean((ens_fin - y) ** 2) + 0.01 * pen)
        self.assertAlmostEqual(res["loss_final"], fin, places=6)
        # members and encodings must be exactly three (no silent zip truncation)
        with self.assertRaises(ValueError):
            fff.ensemble_forward(self.models[:2], self.z[:2], torch.ones(1, 3))
        with self.assertRaises(ValueError):
            fff.ensemble_forward(self.models, self.z[:2], torch.ones(1, 3))

    # -- the fixed 100 training steps ----------------------------------------------
    def test_one_hundred_fixed_steps(self):
        class CountingAdam(torch.optim.Adam):
            instances = []

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.calls = 0
                self.lr_seen = kwargs.get("lr")
                CountingAdam.instances.append(self)

            def step(self, *args, **kwargs):
                self.calls += 1
                return super().step(*args, **kwargs)

        idx = torch.arange(15)
        a = torch.as_tensor(self.aux[:15].astype(np.float32))
        y = torch.as_tensor(self.truth[:15].astype(np.float32))
        with mock.patch.object(torch.optim, "Adam", CountingAdam):
            res = fff.fit_gate(self.models, [z[idx] for z in self.z], a, y)
        self.assertEqual(len(CountingAdam.instances), 1)
        self.assertEqual(CountingAdam.instances[0].calls, 100)
        self.assertEqual(CountingAdam.instances[0].lr_seen, 0.03)
        self.assertEqual(res["n_steps"], 100)
        self.assertEqual(len(res["loss_history"]), 100)

    def test_training_window_is_1984_to_year_minus_2(self):
        self.assertEqual(fff.training_years(2000, YEARS), list(range(1984, 1999)))
        self.assertEqual(fff.training_years(2017, YEARS), list(range(1984, 2016)))
        for year, n_expected in ((2000, 15), (2017, 32)):
            rec = fff.run_fold(
                self.models, self.z, self.aux, self.truth, year, scheme_names=(fff.BIAS,)
            )[fff.BIAS]
            self.assertEqual(rec["n_train"], n_expected)
            self.assertEqual(rec["n_steps"], 100)

    # -- monthly alignment ---------------------------------------------------------
    def test_monthly_alignment(self):
        monthly = {}
        for v, key in enumerate(fff.AUX_KEYS):
            monthly[key] = {
                fff.aux.stamp(y, m): float(y * 10000 + m * 100 + v)
                for y in range(1980, 2019) for m in range(1, 13)
            }
        arr = fff.build_aux_array(monthly, YEARS)
        self.assertEqual(arr.shape, (34, 3, 5))
        for i in (0, 16, 33):
            for j, month in enumerate((3, 4, 5)):
                for v in range(5):
                    self.assertEqual(arr[i, j, v], (1984 + i) * 10000 + month * 100 + v)
        # every auxiliary month is exactly one month before its paired ocean month
        self.assertEqual(fff.OCEAN_MONTHS, (4, 5, 6))
        self.assertEqual([m + 1 for m in fff.AUX_MONTHS], list(fff.OCEAN_MONTHS))
        # gating acts month-wise: only the month index with a non-zero aux value is scaled
        a = torch.zeros(2, 3, 5)
        a[:, 1, :] = 1.0
        g = fff.gate_factors(torch.zeros(()), torch.ones(5), a)
        self.assertTrue(torch.equal(g[:, 0], torch.ones(2)))
        self.assertTrue(torch.equal(g[:, 2], torch.ones(2)))
        self.assertTrue(bool((g[:, 1] > 1.0).all()))
        zm = fff.modulate(self.z[0][:2], g)
        self.assertTrue(torch.equal(zm[:, 0], self.z[0][:2, 0]))
        self.assertFalse(torch.equal(zm[:, 1], self.z[0][:2, 1]))
        # missing / sentinel months fail loudly
        broken = {k: dict(v) for k, v in monthly.items()}
        broken["olr_c_mam"][fff.aux.stamp(1990, 4)] = None
        with self.assertRaises(ValueError):
            fff.build_aux_array(broken, YEARS)

    # -- training-period misalignment (negative control) -----------------------------
    def test_negative_control_shifts_training_fold_only(self):
        a_train = np.random.RandomState(4).normal(size=(15, 3, 5))
        shifted = fff.shift_training_years(a_train, 1)
        self.assertTrue(np.array_equal(shifted[1:], a_train[:-1]))
        self.assertTrue(np.array_equal(shifted[0], a_train[-1]))
        self.assertFalse(np.array_equal(shifted, a_train))
        captured = {}
        real_fit = fff.fit_gate

        def spy(models, z_train, a, y, **kw):
            captured.setdefault("calls", []).append(
                (a.clone().numpy(), y.clone().numpy(), [z.clone() for z in z_train])
            )
            return real_fit(models, z_train, a, y, **kw)

        with mock.patch.object(fff, "fit_gate", side_effect=spy):
            res = fff.run_fold(
                self.models, self.z, self.aux, self.truth, 2008,
                scheme_names=(fff.JOINT, fff.JOINT_SHIFT),
            )
        (a_j, y_j, z_j), (a_s, y_s, z_s) = captured["calls"]
        self.assertTrue(np.array_equal(a_s[1:], a_j[:-1]))
        self.assertTrue(np.array_equal(a_s[0], a_j[-1]))
        self.assertTrue(np.array_equal(y_j, y_s))
        for u, v in zip(z_j, z_s):
            self.assertTrue(torch.equal(u, v))
        # identical at zero coefficients, different after fitting; test row never shifted
        self.assertAlmostEqual(
            res[fff.JOINT]["loss_history"][0], res[fff.JOINT_SHIFT]["loss_history"][0], delta=1e-12
        )
        self.assertNotEqual(res[fff.JOINT]["w"], res[fff.JOINT_SHIFT]["w"])

    # -- fold-local standardisation and future contamination -------------------------
    def test_standardisation_uses_training_fold_only(self):
        train = self.aux[:15]
        mean, std = fff.fold_statistics(train)
        self.assertTrue(np.allclose(mean, train.mean(axis=0)))
        self.assertTrue(np.allclose(std, train.std(axis=0, ddof=0)))
        self.assertFalse(np.allclose(mean, self.aux.mean(axis=0)))
        self.assertEqual(mean.shape, (3, 5))  # per calendar month and variable
        const = train.copy()
        const[:, 1, 2] = 3.0
        with self.assertRaises(ValueError):
            fff.fold_statistics(const)

    def test_future_contamination_does_not_touch_the_fold(self):
        year = 2005
        ti = YEARS.index(year)
        names = (fff.BIAS, fff.JOINT, fff.JOINT_SHIFT)
        base = fff.run_fold(self.models, self.z, self.aux, self.truth, year, scheme_names=names)

        future = [i for i in range(34) if i > ti - 2 and i != ti]  # Y-1 and all after Y
        aux2 = self.aux.copy()
        truth2 = self.truth.copy()
        z2 = [z.clone() for z in self.z]
        aux2[future] = 1.0e3
        z2_rows = torch.as_tensor(future)
        for z in z2:
            z[z2_rows] = 1.0e3
        truth2[future + [ti]] = -1.0e3  # incl. the test winter's own label
        again = fff.run_fold(self.models, z2, aux2, truth2, year, scheme_names=names)
        for name in names:
            self.assertClose(base[name]["w"], again[name]["w"])
            self.assertClose(base[name]["b"], again[name]["b"])
            self.assertClose(base[name]["loss_history"], again[name]["loss_history"])
            self.assertClose(base[name]["pred"], again[name]["pred"])

        # the test winter's own auxiliary features change the forecast, not the fit
        aux3 = self.aux.copy()
        aux3[ti] += 5.0
        moved = fff.run_fold(self.models, self.z, aux3, self.truth, year, scheme_names=names)
        self.assertClose(base[fff.JOINT]["w"], moved[fff.JOINT]["w"])
        self.assertGreater(abs(base[fff.JOINT]["pred"] - moved[fff.JOINT]["pred"]), 1e-9)

        # sanity: a genuine training row does matter
        aux4 = self.aux.copy()
        aux4[3] += 5.0
        other = fff.run_fold(self.models, self.z, aux4, self.truth, year, scheme_names=names)
        self.assertNotEqual(base[fff.JOINT]["w"], other[fff.JOINT]["w"])

    # -- sealed digests, tables, output -----------------------------------------------
    def test_code_digest_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "models").mkdir()
            (root / "scripts" / "train_djf.py").write_text("a = 1\n", encoding="utf-8")
            (root / "models" / "factorial.py").write_text("b = 2\n", encoding="utf-8")
            digests = fff.train_djf.compute_code_sha256(root, strict=True)
            sealed = {"train_code_sha256": dict(digests)}
            self.assertEqual(fff.check_code_digests(sealed, root), digests)
            (root / "models" / "factorial.py").write_text("b = 3\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                fff.check_code_digests(sealed, root)

    def test_tables_and_private_outputs(self):
        rng = np.random.RandomState(5)
        truth_eval = rng.normal(size=18)
        preds = {n: truth_eval + 0.3 * rng.normal(size=18) for n in fff.SCHEME_NAMES}
        details = {}
        for name, cols, _ in fff.SCHEMES:
            if cols is None:
                continue
            details[name] = [
                {"cols": cols, "w": [0.1] * len(cols), "b": 0.05, "n_train": 15 + i,
                 "loss_first": 1.0, "loss_step100_pre_update": 0.5, "loss_final": 0.49}
                for i in range(18)
            ]
        rows = fff.assemble_outputs(truth_eval, preds, details, n_boot=200, boot_seed=1)
        self.assertEqual(len(rows["metrics"]), 6)
        self.assertEqual(list(fff.METRICS_HEADER[:-1]), list(fff.fwa.METRICS_HEADER))
        self.assertEqual(fff.METRICS_HEADER[-1], "n_coefficients")
        self.assertEqual([r[-1] for r in rows["metrics"]], [0, 1, 3, 4, 6, 6])
        self.assertEqual(
            [r[fff.METRICS_HEADER.index("n_features")] for r in rows["metrics"]],
            [0, 0, 2, 3, 5, 5],
        )
        self.assertIn("loss_step100_pre_update", fff.YEARLY_HEADER)
        self.assertIn("loss_final", fff.YEARLY_HEADER)
        self.assertNotIn("loss_last", fff.YEARLY_HEADER)
        self.assertEqual(len(rows["paired"]), len(fff.pair_list()))
        self.assertEqual(len(rows["yearly"]), 6 * 18)
        self.assertTrue(all(len(r) == len(fff.METRICS_HEADER) for r in rows["metrics"]))
        self.assertTrue(all(len(r) == len(fff.PAIRED_HEADER) for r in rows["paired"]))
        self.assertTrue(all(len(r) == len(fff.YEARLY_HEADER) for r in rows["yearly"]))
        primary = [r for r in rows["paired"] if r[-1] == "true"]
        self.assertEqual(len(primary), 2)
        for header, key in ((fff.METRICS_HEADER, "metrics"), (fff.PAIRED_HEADER, "paired")):
            text = fff.aux.format_csv_text(header, rows[key])
            self.assertNotIn("/", text)
            self.assertNotIn("\\", text)
            self.assertNotIn("truth", text.split("\n", 1)[0])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fusion"
            texts = {
                "metrics.csv": "a\n", "paired.csv": "b\n", "yearly_predictions.csv": "c\n",
            }
            fff.write_outputs(out, texts, {"k": 1})
            self.assertEqual(
                sorted(p.name for p in out.iterdir()),
                sorted(fff.OUTPUT_FILES),
            )
            self.assertEqual(json.loads((out / "run_meta.json").read_text())["k"], 1)
            with self.assertRaises(FileExistsError):
                fff.write_outputs(out, texts, {"k": 2})

    # -- sealing / IO paths --------------------------------------------------------
    def test_load_frozen_model_weights_only_roundtrip(self):
        src = self.models[0]
        self.assertTrue(any(p.is_complex() for p in src.parameters()))  # spectral weights
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "fno-transformer-42"
            run_dir.mkdir()
            torch.save(src.state_dict(), str(run_dir / "post.pt"))
            loaded = fff.load_frozen_model(run_dir)
            self.assertIsNot(loaded, src)
            self.assertFalse(loaded.training)
            for p in loaded.parameters():
                self.assertFalse(p.requires_grad)
            with torch.no_grad():
                diff = (loaded(self.x[:4]) - src(self.x[:4])).abs().max()
            self.assertLessEqual(float(diff), 1e-6)
            for k, v in src.state_dict().items():
                self.assertTrue(torch.equal(loaded.state_dict()[k], v))
            partial = dict(src.state_dict())
            partial.pop(next(iter(partial)))
            torch.save(partial, str(run_dir / "post.pt"))
            with self.assertRaises(RuntimeError):  # strict loading
                fff.load_frozen_model(run_dir)

    def test_member_file_digests_scope_and_change_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for _tid, spatial, temporal, seed in fff.score_djf.canonical_run_specs():
                d = root / ("%s-%s-%d" % (spatial, temporal, seed))
                d.mkdir()
                (d / "run.json").write_text("{}", encoding="utf-8")
                (d / "predictions.csv").write_text("year\n", encoding="utf-8")
                if spatial == "fno" and temporal == "transformer":
                    (d / "post.pt").write_bytes(b"weights-%d" % seed)
                # other members get no post.pt: reading it would raise FileNotFoundError
            digests = fff.member_file_digests(root)
            self.assertEqual(len(digests), 18 * 2 + 3)
            for key in digests:
                self.assertFalse(key.startswith(str(root)))
                self.assertNotIn("\\", key)
            post_keys = sorted(k for k in digests if k.endswith("post.pt"))
            self.assertEqual(
                post_keys,
                ["fno-transformer-%d/post.pt" % s for s in (42, 43, 44)],
            )
            self.assertEqual(digests, fff.member_file_digests(root))
            (root / "cnn-lstm-42" / "predictions.csv").write_text("year\n1\n", encoding="utf-8")
            self.assertNotEqual(digests, fff.member_file_digests(root))

    def test_build_run_meta_is_strict_json_without_paths(self):
        import os
        import re

        zero = {"seed_42": 1e-7, "seed_43": 2e-7, "seed_44": 3e-7, "ensemble": 1e-7}
        meta = fff.build_run_meta(
            zero, {"train_djf.py": "a" * 64, "factorial.py": "b" * 64},
            {"fno-transformer-42/post.pt": "c" * 64}, {"soi.long.data": "d" * 64},
            "e" * 64, 1, 10000, 20260417, 12345,
        )
        json.dumps(meta, allow_nan=False)
        self.assertEqual(meta["zero_gate_check"]["max_abs_error"]["ensemble"], 1e-7)
        self.assertIn("seed + 2", meta["bootstrap"]["seed_rule"])
        self.assertIn("seed + 5", meta["bootstrap"]["seed_rule"])
        self.assertTrue(any("excl_2015" in s for s in meta["bootstrap"]["inherited_non_prespecified"]))
        strings = []

        def walk(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    strings.append(str(k))
                    walk(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    walk(v)
            elif isinstance(obj, str):
                strings.append(obj)

        walk(meta)
        root_str = str(ROOT)
        for s in strings:
            self.assertFalse(os.path.isabs(s), s)
            self.assertIsNone(re.match(r"^[A-Za-z]:[\\/]", s), s)
            self.assertNotIn(root_str, s)

    @unittest.skipIf(sys.platform.startswith("win"), "POSIX permission bits")
    def test_write_outputs_permissions_are_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fusion"
            texts = {"metrics.csv": "a\n", "paired.csv": "b\n", "yearly_predictions.csv": "c\n"}
            fff.write_outputs(out, texts, {"k": 1})
            self.assertEqual(out.stat().st_mode & 0o077, 0)
            for p in out.iterdir():
                self.assertEqual(p.stat().st_mode & 0o077, 0, p.name)


if __name__ == "__main__":
    unittest.main()
