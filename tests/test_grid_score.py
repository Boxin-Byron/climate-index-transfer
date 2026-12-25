"""Synthetic-data tests for scripts/score_grid.py (stdlib unittest; run by the user).

run.json records are built with the REAL scripts/train_grid.py (_initial_record, window_spec,
compute_code_sha256, _rows_for) and predictions.csv / run.json are written with train_djf's own
atomic writers.  train_grid imports only the standard library plus train_djf at top level, so no
torch is needed; if the import fails, the trainer-dependent tests are skipped.
"""
import contextlib
import csv
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
    from scipy.io import netcdf_file
    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
tg = None
TRAINER_SKIP = "train_grid.py not importable"
if HAVE_DEPS:
    sys.path.insert(0, str(SCRIPTS))
    import score_grid as sg
    try:
        _spec = importlib.util.spec_from_file_location("train_grid_under_test", str(SCRIPTS / "train_grid.py"))
        tg = importlib.util.module_from_spec(_spec)
        sys.modules["train_grid_under_test"] = tg
        _spec.loader.exec_module(tg)
    except ModuleNotFoundError as exc:  # pragma: no cover  (other errors fail loudly)
        tg = None
        TRAINER_SKIP = "train_grid.py needs a missing module: %s" % exc.name

NEEDS = unittest.skipUnless(HAVE_DEPS, "numpy/scipy required")
NEEDS_TRAINER = unittest.skipUnless(HAVE_DEPS and tg is not None, TRAINER_SKIP)


def make_repo(root):
    """Fake repo holding the four hashed source files (distinct contents)."""
    repo = Path(root) / "repo"
    for name, rel in sg.CODE_FILES.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# fake %s\n" % name, encoding="utf-8")
    return repo


def make_record(L, M, S, repo):
    """A completed run.json built by the trainer's own record builder + completion fields."""
    task = tg.decode_task(tg.encode_task(L, M, S))
    spec = tg.window_spec(L, M)
    rec = tg._initial_record(task, spec, False, 1, tg.djf.DEFAULT_PRE_EPOCHS, tg.djf.DEFAULT_FT_EPOCHS)
    rec["code_sha256"] = tg.compute_code_sha256(repo)
    rec["versions"] = {"python": "3.9"}
    rec["parameters"] = 1234
    rec["n_train"] = {s: len(tg._rows_for(s, task, False)) for s in ("CMIP5", "SODA")}
    rec["train_mse"] = {"pre": [0.1] * 24, "post": [0.2] * 10, "scratch": [0.3] * 10}
    rec["final_train_mse"] = {s: rec["train_mse"][s][-1] for s in tg.djf.STAGES}
    rec["weights"] = dict(tg.djf.WEIGHT_FILENAMES)
    rec["weights_saved_before_eval"] = True
    rec["elapsed_seconds"]["total"] = 1.0
    rec["status"] = "completed"
    return rec, task


def write_nc(path, arr):
    with netcdf_file(str(path), "w") as f:
        for name, size in (("time", 36), ("lev", 12), ("lat", 1), ("lon", 1)):
            f.createDimension(name, size)
        v = f.createVariable("pr", "f", ("time", "lev", "lat", "lon"))
        v[:] = arr.reshape(36, 12, 1, 1)


def build_world(root):
    """Data dir, fake repo, 828 trainer-format run dirs, Ham tree and Ham_scores.json."""
    rng = np.random.RandomState(7)
    root = Path(root)
    w = {"root": root, "data": root / "data", "runs": root / "runs", "ham": root / "ham",
         "repo": make_repo(root)}
    w["data"].mkdir()
    w["runs"].mkdir()
    lab2 = rng.randn(36, 12).astype(np.float32)
    lab3 = rng.randn(36, 12).astype(np.float32)
    write_nc(w["data"] / "GODAS.label.12mn_2mv.1982_2017.nc", lab2)
    write_nc(w["data"] / "GODAS.label.12mn_3mv.1982_2017.nc", lab3)
    truth = np.stack([(lab2 if L == 1 else lab3)[2:].T.astype(np.float64) for L in sg.LEADS])
    w["truth"] = truth
    w["seed_preds"] = {s: np.empty((23, 12, 3, 34)) for s in sg.STAGES}
    for L, M, S, tid, name in sg.expected_tasks():
        rec, task = make_record(L, M, S, w["repo"])
        d = w["runs"] / tg.run_dir_name(task)
        assert d.name == name
        d.mkdir()
        tg.djf.atomic_write_json(d / "run.json", rec)
        for f in sg.WEIGHT_FILES:
            (d / f).write_bytes(b"w")
        preds = {s: truth[L - 1, M - 1] + 0.7 * rng.randn(34) for s in sg.STAGES}
        for s in sg.STAGES:
            w["seed_preds"][s][L - 1, M - 1, S - 42] = preds[s]
        tg.djf.atomic_write_predictions_csv(d / "predictions.csv", tg.djf.GODAS_YEARS,
                                            truth[L - 1, M - 1], preds)
    per = np.empty((23, 12))
    for L in sg.LEADS:
        for M in sg.MONTHS:
            d = w["ham"] / "CNN" / "output" / ("nino34_%dmonth_%d" % (L, M))
            d.mkdir(parents=True)
            lab = lab2 if L == 1 else lab3
            v = (lab[:, M - 1] + 0.8 * rng.randn(36)).astype("<f4")
            v.tofile(str(d / "combination.gdat"))
            per[L - 1, M - 1] = np.corrcoef(v[2:].astype(np.float64), truth[L - 1, M - 1])[0, 1]
    w["per"] = per
    w["scores"] = root / "Ham_scores.json"
    w["scores"].write_text(json.dumps({"mean": per.mean(1).tolist(), "per_season": per.tolist()}),
                           encoding="utf-8")
    return w


@contextlib.contextmanager
def patched(path, data):
    """Temporarily replace a file's bytes."""
    old = Path(path).read_bytes()
    Path(path).write_bytes(data)
    try:
        yield
    finally:
        Path(path).write_bytes(old)


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def synth(seed=0):
    """Random [23,12,34] method arrays and [23,12,3,34] seed arrays."""
    rng = np.random.RandomState(seed)
    truth = rng.randn(23, 12, 34)
    arrays = {"truth": truth}
    for m in ("pre", "post", "scratch", "ham", "persistence"):
        arrays[m] = truth + 0.8 * rng.randn(23, 12, 34)
    seeds = {s: arrays[s][:, :, None, :] + 0.1 * rng.randn(23, 12, 3, 34) for s in sg.STAGES}
    return arrays, seeds


def walk_json(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            for x in walk_json(v):
                yield x
    elif isinstance(obj, list):
        yield obj
        for v in obj:
            for x in walk_json(v):
                yield x
    else:
        yield obj


@NEEDS
class PureCoreTests(unittest.TestCase):
    def test_task_ids_and_names(self):
        tasks = sg.expected_tasks()
        self.assertEqual([t[3] for t in tasks], list(range(828)))
        self.assertEqual(sg.task_id(1, 1, 42), 0)
        self.assertEqual(sg.task_id(23, 12, 44), 827)
        self.assertEqual(sg.task_id(7, 12, 43), ((6 * 12) + 11) * 3 + 1)
        self.assertEqual(sg.run_name(7, 12, 42), "L07-M12-S42")
        self.assertEqual(len(set(t[4] for t in tasks)), 828)

    def test_slices_target_lists_and_n_train(self):
        self.assertEqual(sg.input_slice(7, 11), (27, 30))
        self.assertEqual(sg.input_slice(23, 0), (0, 3))
        self.assertEqual(sg.input_slice(1, 0), (21, 24))
        self.assertEqual(sg.target_month_list(7, 12), [12, 1, 2])
        self.assertEqual(sg.target_month_list(1, 12), [12, 1])
        self.assertEqual(sg.target_months(1), 2)
        self.assertEqual(sg.expected_n_train(1, 12), {"CMIP5": 2940, "SODA": 99})
        for L, M in ((1, 11), (2, 12), (7, 12), (23, 1)):
            self.assertEqual(sg.expected_n_train(L, M), {"CMIP5": 2961, "SODA": 100})

    def test_persistence_worked_examples(self):
        lab3 = np.arange(432, dtype=float).reshape(36, 12)
        lab2 = lab3 + 1000
        p = sg.persistence_array(lab2, lab3)
        self.assertEqual(p.shape, (23, 12, 34))
        self.assertEqual(p[6, 11, 0], lab3[2, 3])      # DJF 1984, L=7 -> AMJ same year
        self.assertEqual(p[6, 11, 5], lab3[7, 3])
        self.assertEqual(p[0, 0, 0], lab2[1, 10])      # L=1, JF 1984 <- Nov-Dec 1983
        self.assertEqual(p[22, 0, 0], lab3[0, 0])      # 1984 reaches row 0
        self.assertEqual(p[22, 11, 0], lab3[0, 11])
        self.assertEqual(p[11, 0, 0], lab3[0, 11])
        self.assertEqual(p[9, 0, 0], lab3[1, 1])       # ... and row 1
        self.assertEqual(p[22].min(), 0.0)
        self.assertEqual(sg.persistence_index(7, 11, 0), 27)
        # lead-definition check, written out by hand: DJF L=7 -> last input month = Jun
        self.assertEqual(sg.last_input_month(7, 24 + 11), 24 + 11 + 1 - 7)

    def test_persistence_equals_mean_of_input_months(self):
        m = np.random.RandomState(1).randn(436)
        lab3 = np.array([[m[r * 12 + c:r * 12 + c + 3].mean() for c in range(12)] for r in range(36)])
        lab2 = np.array([[m[r * 12 + c:r * 12 + c + 2].mean() for c in range(12)] for r in range(36)])
        p = sg.persistence_array(lab2, lab3)
        for L in sg.LEADS:
            for k in range(12):
                s0, s1 = sg.input_slice(L, k)
                for i in (0, 1, 17, 33):
                    base = i * 12  # record origin (row-2)*12 with row = 2+i
                    lo, hi = (base + s0, base + s1) if L > 1 else (base + s1 - 2, base + s1)
                    self.assertAlmostEqual(p[L - 1, k, i], m[lo:hi].mean(), places=12)

    def test_metrics_and_zero_baseline(self):
        rng = np.random.RandomState(3)
        t, p = rng.randn(4, 34), rng.randn(4, 34)
        m = sg.metrics(p, t)
        for j in range(4):
            self.assertAlmostEqual(m["r"][j], np.corrcoef(p[j], t[j])[0, 1], places=12)
        np.testing.assert_allclose(m["sd_ratio"], p.std(-1) / t.std(-1))
        np.testing.assert_allclose(m["bias"], (p - t).mean(-1))
        z = sg.metrics(np.zeros_like(t), t)
        self.assertTrue(np.isnan(z["r"]).all())
        np.testing.assert_allclose(z["rmse"], np.sqrt((t ** 2).mean(-1)))
        np.testing.assert_allclose(z["mae"], np.abs(t).mean(-1))
        np.testing.assert_allclose(z["bias"], -t.mean(-1))
        np.testing.assert_array_equal(z["sd_ratio"], 0.0)
        t0 = t.copy()
        t0[1] = 2.0
        with self.assertRaises(ValueError):
            sg.metrics(p, t0)  # zero-variance truth is always fatal

    def test_bootstrap_blocks_and_determinism(self):
        idx = sg.block_indices(34, 3, 50, 11)
        self.assertEqual(idx.shape, (50, 34))
        self.assertTrue(idx.min() >= 0 and idx.max() < 34)
        runs = idx[:, :33].reshape(50, 11, 3)
        self.assertTrue((np.diff(runs, axis=2) % 34 == 1).all())
        np.testing.assert_array_equal(idx, sg.block_indices(34, 3, 50, 11))
        self.assertFalse(np.array_equal(idx, sg.block_indices(34, 3, 50, 12)))
        self.assertFalse(np.array_equal(idx, sg.block_indices(34, 2, 50, 11)))
        for bad in ((34, 0, 5, 1), (34, 35, 5, 1), (34, 3, 0, 1)):
            with self.assertRaises(ValueError):
                sg.block_indices(*bad)

    def test_boot_metrics_and_constant_forecast(self):
        rng = np.random.RandomState(5)
        t, p = rng.randn(12, 34), rng.randn(12, 34)
        idx = sg.block_indices(34, 3, 40, 1)
        r1, m1 = sg.boot_metrics(p, t, idx, chunk=500)
        r2, m2 = sg.boot_metrics(p, t, idx, chunk=7)
        np.testing.assert_allclose(r1, r2)
        np.testing.assert_allclose(m1, m2)
        self.assertAlmostEqual(r1[3, 4], np.corrcoef(p[4, idx[3]], t[4, idx[3]])[0, 1], places=12)
        p[2] = 0.5  # constant forecast in one season: r undefined, RMSE still computed
        r, m = sg.boot_metrics(p, t, idx)
        self.assertTrue(np.isnan(r[:, 2]).all() and np.isfinite(m).all())
        self.assertTrue(np.isfinite(np.delete(r, 2, axis=1)).all())
        t[3] = 1.0
        with self.assertRaises(ValueError):
            sg.boot_metrics(p, t, idx)

    def test_constant_forecasts_propagate_as_blank_r(self):
        arrays, seeds = synth(2)
        arrays["scratch"][2, 3] = 0.5       # lead 3, month 4 (seed-averaged scratch constant)
        seeds["scratch"][2, 3, 1] = 0.5     # lead 3, month 4, seed 43 alone constant
        arrays["ham"][5, 7] = 0.3           # lead 6, month 8
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(tmp), True)
        sg.write_outputs(tmp, arrays, seeds, {}, draws=20, seed=1, chunk=8)
        _, cells = read_csv(tmp / "cells.csv")
        row = [r for r in cells if r[:2] == ["3", "4"] and r[4] == "scratch"][0]
        self.assertEqual(row[6], "")
        want = float(np.sqrt(((0.5 - arrays["truth"][2, 3]) ** 2).mean()))
        self.assertAlmostEqual(float(row[7]), want, places=10)
        self.assertEqual(float(row[10]), 0.0)
        self.assertEqual(sum(r[6] == "" for r in cells if r[4] != "zero"), 2)
        _, leads = read_csv(tmp / "leads.csv")
        blank = sorted((r[0], r[1]) for r in leads if r[4] == "" and r[1] != "zero")
        self.assertEqual(blank, [("3", "scratch"), ("6", "ham")])
        self.assertTrue(all(r[5] != "" for r in leads))
        _, paired = read_csv(tmp / "paired.csv")
        self.assertEqual(len(paired), 276)
        blank = sorted(set((r[0], r[2]) for r in paired if r[4] == r[5] == r[6] == ""))
        self.assertEqual(blank, [("3", "scratch"), ("6", "ham")])
        self.assertTrue(all("" not in r[7:] for r in paired))
        _, pc = read_csv(tmp / "paired_cells.csv")
        self.assertEqual([r[:2] for r in pc if r[5] == r[6] == r[7] == ""], [["6", "8"]])
        self.assertTrue(all("" not in r[8:] for r in pc))
        _, srows = read_csv(tmp / "seeds.csv")
        blank = [r[:6] for r in srows if r[7] == ""]
        self.assertEqual(blank, [["3", "4", "AMJ", "3", "43", "scratch"]])
        audit = json.loads((tmp / "audit.json").read_text())
        self.assertEqual(audit["undefined_r_cells"],
                         {"pre": 0, "post": 0, "scratch": 1, "ham": 1, "persistence": 0, "zero": 276})
        self.assertEqual(audit["undefined_r_seed_cells"], {"pre": 0, "post": 0, "scratch": 1})
        with np.load(str(tmp / "grid.npz")) as z:
            self.assertEqual(set(z.files), set(sg.ARRAY_KEYS))


@NEEDS_TRAINER
class TrainerContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.repo = make_repo(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def check(self, L, M, S, edit=None):
        rec, _ = make_record(L, M, S, self.repo)
        rec = json.loads(json.dumps(rec))
        if edit:
            edit(rec)
        sg.validate_manifest(rec, L, M, S, sg.task_id(L, M, S))

    def test_scorer_mirrors_trainer(self):
        self.assertEqual(tg.compute_code_sha256(self.repo), sg.disk_code_hashes(self.repo))
        self.assertEqual(tg.SCHEMA_VERSION, sg.SCHEMA_VERSION)
        for L in sg.LEADS:
            for M in sg.MONTHS:
                spec = tg.window_spec(L, M)
                self.assertEqual(tuple(spec["input_slice"]), sg.input_slice(L, M - 1))
                self.assertEqual(spec["target_months"], sg.target_month_list(L, M))
                task = tg.decode_task(tg.encode_task(L, M, 43))
                self.assertEqual(task.task_id, sg.task_id(L, M, 43))
                self.assertEqual(tg.run_dir_name(task), sg.run_name(L, M, 43))
                want = {s: len(tg._rows_for(s, task, False)) for s in ("CMIP5", "SODA")}
                self.assertEqual(sg.expected_n_train(L, M), want)
        self.assertEqual(sg.expected_n_train(1, 12), {"CMIP5": 2940, "SODA": 99})

    def test_real_records_pass(self):
        for L, M, S in ((1, 1, 42), (1, 12, 44), (2, 12, 43), (7, 12, 42), (23, 1, 44)):
            self.check(L, M, S)
        rec, _ = make_record(7, 12, 42, self.repo)
        self.assertEqual(rec["target_months"], [12, 1, 2])
        self.assertEqual(rec["input_slice"], [27, 30])

    def test_manifest_rejections(self):
        cases = {
            "int target_months": lambda r: r.update(target_months=3),
            "wrong target list": lambda r: r.update(target_months=[2, 4, 3]),
            "wrong pre_epochs": lambda r: r.update(pre_epochs=23),
            "wrong ft_epochs": lambda r: r.update(ft_epochs=1),
            "schema": lambda r: r.update(schema_version="djf_v1"),
            "spatial": lambda r: r.update(spatial="cnn"),
            "temporal": lambda r: r.update(temporal="lstm"),
            "failed": lambda r: r.update(status="failed"),
            "smoke": lambda r: r.update(smoke=True),
            "synthetic": lambda r: r.update(synthetic=True),
            "error": lambda r: r.update(error="boom"),
            "slice": lambda r: r.update(input_slice=[27, 30]),
            "months": lambda r: r.update(months=2),
            "task_id": lambda r: r.update(task_id=5),
            "lead": lambda r: r.update(lead=8),
            "n_eval": lambda r: r.update(n_eval=33),
            "lr": lambda r: r.update(ft_lr=0.001),
            "batch": lambda r: r.update(ft_batch_size=32),
            "n_train": lambda r: r.update(n_train={"CMIP5": 2940, "SODA": 99}),
            "label_kind": lambda r: r.update(label_kind="2mv"),
            "label source": lambda r: r.update(train_label_source="sst_reconstructed_2mv"),
            "dropped rule": lambda r: r["dropped_rows"].update(rule="x"),
            "weights flag": lambda r: r.update(weights_saved_before_eval=False),
            "weights map": lambda r: r.update(weights={}),
            "no hash": lambda r: r.pop("code_sha256"),
            "hash string": lambda r: r.update(code_sha256="a" * 64),
            "hash keys": lambda r: r["code_sha256"].pop("train_djf.py"),
            "hash value": lambda r: r["code_sha256"].update({"train_djf.py": "xyz"}),
            "params": lambda r: r.update(parameters=0),
            "mse length": lambda r: r["train_mse"].update(pre=[0.1] * 23),
            "mse nan": lambda r: r["train_mse"].update(post=[None] * 10),
            "mse keys": lambda r: r["train_mse"].pop("scratch"),
        }
        for name, edit in cases.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    self.check(5, 2, 43, edit)
        with self.subTest("L1 needs the 2-month list"):
            with self.assertRaises(ValueError):
                self.check(1, 12, 42, lambda r: r.update(target_months=[12, 1, 2]))
        with self.subTest("L1M12 needs 2940/99"):
            with self.assertRaises(ValueError):
                self.check(1, 12, 42, lambda r: r.update(n_train={"CMIP5": 2961, "SODA": 100}))
        self.check(5, 2, 43, lambda r: (r.pop("synthetic", None), r.pop("error", None)))  # optional


@NEEDS_TRAINER
class GridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.w = build_world(Path(cls.tmp))
        cls.out = Path(cls.tmp) / "scores"
        sg.run_scoring(cls.w["runs"], cls.w["data"], cls.w["ham"], cls.out, cls.w["scores"],
                       draws=40, seed=5, chunk=16, repo_root=cls.w["repo"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def load(self, scores=None, **kw):
        w = self.w
        return sg.load_grid(w["runs"], w["data"], w["ham"], scores or w["scores"],
                            repo_root=w["repo"], **kw)

    def rf(self, name, fname):
        return self.w["runs"] / name / fname

    # ---- loading -------------------------------------------------------
    def test_load_grid_values_and_npz(self):
        g = self.load()
        self.assertEqual(set(g), set(sg.ARRAY_KEYS))
        for v in g.values():
            self.assertEqual(v.shape, (23, 12, 34))
            self.assertEqual(v.dtype, np.float64)
        np.testing.assert_allclose(g["truth"], self.w["truth"], atol=0)
        for s in sg.STAGES:
            np.testing.assert_allclose(g[s], self.w["seed_preds"][s].mean(axis=2), atol=1e-12)
        raw = np.fromfile(str(self.w["ham"] / "CNN/output/nino34_7month_3/combination.gdat"), "<f4")
        np.testing.assert_allclose(g["ham"][6, 2], raw[2:], atol=0)
        with np.load(str(self.out / "grid.npz")) as z:
            self.assertEqual(set(z.files), set(sg.ARRAY_KEYS))
            for key in sg.ARRAY_KEYS:
                self.assertEqual((z[key].shape, z[key].dtype), ((23, 12, 34), np.dtype("float64")))
                np.testing.assert_array_equal(z[key], g[key])

    def test_listing_rules(self):
        runs = self.w["runs"]
        aside = Path(self.tmp) / "aside"
        shutil.move(str(runs / "L05-M03-S43"), str(aside))
        try:
            with self.assertRaises(ValueError):
                self.load()
        finally:
            shutil.move(str(aside), str(runs / "L05-M03-S43"))
        for extra in ("L05-M03-S45", "scratchpad"):
            (runs / extra).mkdir()
            try:
                with self.assertRaises(ValueError):
                    self.load()
            finally:
                (runs / extra).rmdir()
        for ok in sg.IGNORED_DIRS:  # smoke/ and logs/ are the only tolerated extras
            (runs / ok).mkdir()
        try:
            self.load()
        finally:
            for ok in sg.IGNORED_DIRS:
                (runs / ok).rmdir()

    def test_failed_run_message(self):
        d = self.w["runs"] / "L06-M06-S42"
        (d / "run.json").rename(d / "failed.json")
        try:
            with self.assertRaisesRegex(ValueError, "failed run"):
                self.load()
        finally:
            (d / "failed.json").rename(d / "run.json")

    def test_run_file_rejections(self):
        name = "L05-M03-S43"
        path = self.rf(name, "run.json")
        info = json.loads(path.read_text())
        edits = {"failed": {"status": "failed"}, "smoke": {"smoke": True},
                 "int target_months": {"target_months": 3}, "epochs": {"pre_epochs": 12},
                 "schema": {"schema_version": "djf_v1"}, "slice": {"input_slice": [18, 21]},
                 "hash": {"code_sha256": dict(info["code_sha256"], **{"train_djf.py": "b" * 64})}}
        for label, change in edits.items():
            with self.subTest(label):
                with patched(path, json.dumps(dict(info, **change)).encode()):
                    with self.assertRaises(ValueError):
                        self.load()
        for fname in sg.WEIGHT_FILES:
            with self.subTest(fname):
                with patched(self.rf(name, fname), b""):
                    with self.assertRaises(ValueError):
                        self.load()

    def test_code_hash_must_match_disk_unless_allowed(self):
        target = self.w["repo"] / sg.CODE_FILES["train_grid.py"]
        with patched(target, b"# edited later\n"):
            with self.assertRaises(ValueError):
                self.load()
            self.load(allow_code_hash_drift=True)
            w = self.w
            audit = sg._load_all(w["runs"], w["data"], w["ham"], w["scores"], sg.observed_labels,
                                 w["repo"], True)[2]
            self.assertTrue(audit["code_hash_drift"])
            self.assertNotEqual(audit["code_sha256"], audit["code_sha256_on_disk"])

    def test_prediction_rejections(self):
        p = self.rf("L09-M12-S44", "predictions.csv")
        lines = p.read_text().splitlines()

        def edit(fn):
            rows = fn([l.split(",") for l in lines])
            return ("\n".join(",".join(r) for r in rows) + "\n").encode()

        cases = {
            "year_shift": lambda r: [r[0]] + [[str(int(x[0]) + 1)] + x[1:] for x in r[1:]],
            "short": lambda r: r[:-1],
            "header": lambda r: [["year", "truth", "post", "pre", "scratch"]] + r[1:],
            "truth_off": lambda r: [r[0], [r[1][0], repr(float(r[1][1]) + 1e-3)] + r[1][2:]] + r[2:],
            "nan": lambda r: [r[0], r[1][:2] + ["nan"] + r[1][3:]] + r[2:],
        }
        for label, fn in cases.items():
            with self.subTest(label):
                with patched(p, edit(fn)):
                    with self.assertRaises(ValueError):
                        self.load()

    def test_truth_must_match_across_seeds(self):
        p = self.rf("L02-M02-S43", "predictions.csv")
        rows = [l.split(",") for l in p.read_text().splitlines()]
        rows[1][1] = repr(float(rows[1][1]) + 5e-7)  # inside archive tolerance, not identical
        with patched(p, ("\n".join(",".join(r) for r in rows) + "\n").encode()):
            with self.assertRaises(ValueError):
                self.load()

    def test_ham_checks(self):
        gdat = self.w["ham"] / "CNN/output/nino34_4month_6/combination.gdat"
        with patched(gdat, np.zeros(35, "<f4").tobytes()):
            with self.assertRaises(ValueError):
                self.load()
        per = self.w["per"].copy()
        f = Path(self.tmp) / "bumped.json"
        for delta, ok in ((1e-6, True), (3e-6, False)):
            bumped = per.copy()
            bumped[10, 4] += delta
            f.write_text(json.dumps({"mean": per.mean(1).tolist(), "per_season": bumped.tolist()}))
            if ok:
                self.load(f)
            else:
                with self.assertRaises(ValueError):
                    self.load(f)
        f.write_text(json.dumps({"mean": (per.mean(1) + 3e-6).tolist(), "per_season": per.tolist()}))
        with self.assertRaises(ValueError):
            self.load(f)

    # ---- outputs -------------------------------------------------------
    def test_output_files_shapes_and_cleanliness(self):
        names = sorted(p.name for p in self.out.iterdir())
        self.assertEqual(names, ["audit.json", "cells.csv", "grid.npz", "leads.csv",
                                 "paired.csv", "paired_cells.csv", "seeds.csv"])
        sizes = {"cells.csv": 1656, "leads.csv": 138, "seeds.csv": 2484,
                 "paired.csv": 276, "paired_cells.csv": 276}
        for name, n in sizes.items():
            header, rows = read_csv(self.out / name)
            self.assertEqual(len(rows), n, name)
            self.assertTrue(all(len(r) == len(header) for r in rows))
            self.assertIn([c for c in header if "year" in c], ([], ["block_years"]))
            self.assertFalse({"truth", "pred", "forecast"} & set(header))
            text = (self.out / name).read_text()
            self.assertNotIn(self.tmp, text)
            self.assertNotIn("\\", text)
            self.assertNotIn("/", text)
        self.assertEqual(read_csv(self.out / "paired.csv")[0], sg.PAIRED_HEADER)
        self.assertEqual(read_csv(self.out / "cells.csv")[0], sg.CELLS_HEADER)
        text = (self.out / "audit.json").read_text()
        audit = json.loads(text)
        self.assertNotIn(self.tmp, text)
        self.assertTrue(all(not isinstance(x, list) or len(x) < 30 for x in walk_json(audit)))
        self.assertTrue(all(not isinstance(x, str) or not ("/" in x or "\\" in x) for x in walk_json(audit)))
        self.assertIsInstance(audit["code_sha256"], dict)
        self.assertEqual(set(audit["code_sha256"]), set(sg.CODE_FILES))
        self.assertEqual(audit["code_sha256"], audit["code_sha256_on_disk"])
        self.assertFalse(audit["code_hash_drift"])
        self.assertEqual(audit["unique_code_sha256_variants"], 1)
        self.assertEqual(audit["undefined_r_cells"]["zero"], 276)

    def test_input_fingerprint(self):
        items = []
        for L, M, S, tid, name in sg.expected_tasks():
            d = self.w["runs"] / name
            items.append((name, hashlib.sha256((d / "run.json").read_bytes()).hexdigest(),
                          hashlib.sha256((d / "predictions.csv").read_bytes()).hexdigest()))
        h = hashlib.sha256()
        for it in sorted(items):
            h.update(("\0".join(it) + "\n").encode("utf-8"))
        self.assertEqual(json.loads((self.out / "audit.json").read_text())["input_fingerprint"],
                         h.hexdigest())

    def test_cells_content_and_seed_averaging(self):
        _, rows = read_csv(self.out / "cells.csv")
        self.assertEqual(set(r[4] for r in rows), set(sg.METHODS))
        for r in rows:
            lead, month = int(r[0]), int(r[1])
            names, tm = (sg.SEASONS_2, "2") if lead == 1 else (sg.SEASONS_3, "3")
            self.assertEqual((r[2], r[3], r[5]), (names[month - 1], tm, "34"))
            self.assertEqual(r[6] == "", r[4] == "zero")
        zero = [r for r in rows if r[4] == "zero"][0]
        self.assertEqual(float(zero[10]), 0.0)
        g, seeds = self.load(), self.w["seed_preds"]["pre"]
        want = np.corrcoef(g["pre"][4, 2], g["truth"][4, 2])[0, 1]
        cell = [r for r in rows if (r[0], r[1], r[4]) == ("5", "3", "pre")][0]
        self.assertAlmostEqual(float(cell[6]), want, places=10)
        per_seed = [np.corrcoef(seeds[4, 2, s], g["truth"][4, 2])[0, 1] for s in range(3)]
        self.assertGreater(abs(float(cell[6]) - np.mean(per_seed)), 1e-6)
        _, srows = read_csv(self.out / "seeds.csv")
        got = [float(r[7]) for r in srows if (r[0], r[1], r[5]) == ("5", "3", "pre")]
        np.testing.assert_allclose(got, per_seed, atol=1e-10)

    def test_paired_consistency_with_leads_and_independent_ci(self):
        _, lrows = read_csv(self.out / "leads.csv")
        lead_r = {(int(r[0]), r[1]): float(r[4]) for r in lrows if r[4] != ""}
        lead_m = {(int(r[0]), r[1]): float(r[5]) for r in lrows}
        _, prows = read_csv(self.out / "paired.csv")
        self.assertEqual(set((r[1], r[2]) for r in prows), set(("post", b) for b in sg.PAIRED_B))
        self.assertEqual(set(r[3] for r in prows), {"3", "2", "5"})
        for r in prows:
            L, b = int(r[0]), r[2]
            self.assertAlmostEqual(float(r[4]), lead_r[(L, "post")] - lead_r[(L, b)], places=10)
            self.assertAlmostEqual(float(r[7]), lead_m[(L, "post")] - lead_m[(L, b)], places=10)
            self.assertLessEqual(float(r[5]), float(r[6]))
            self.assertLessEqual(float(r[8]), float(r[9]))
        # one CI recomputed from the shared index matrix with np.corrcoef
        g = self.load()
        idx = sg.block_indices(34, 3, 40, 5)

        def per_draw(method):
            out = []
            for j in idx:
                x, y = g[method][4][:, j], g["truth"][4][:, j]
                out.append((np.mean([np.corrcoef(x[k], y[k])[0, 1] for k in range(12)]),
                            np.mean(np.sqrt(((x - y) ** 2).mean(1)))))
            return np.array(out)

        d = per_draw("post") - per_draw("ham")
        row = [r for r in prows if (r[0], r[2], r[3]) == ("5", "ham", "3")][0]
        np.testing.assert_allclose([float(row[5]), float(row[6])], np.percentile(d[:, 0], [2.5, 97.5]),
                                   atol=1e-9)
        np.testing.assert_allclose([float(row[8]), float(row[9])], np.percentile(d[:, 1], [2.5, 97.5]),
                                   atol=1e-9)
        _, crows = read_csv(self.out / "paired_cells.csv")
        self.assertEqual(set(r[4] for r in crows), {"3"})

    def test_leads_have_no_pooled_row(self):
        _, rows = read_csv(self.out / "leads.csv")
        self.assertEqual([int(r[0]) for r in rows[::6]], list(range(1, 24)))
        self.assertTrue(all(r[3] == "12" for r in rows))

    def test_output_directory_rules(self):
        w = self.w
        kw = dict(ham_scores=w["scores"], draws=5, repo_root=w["repo"])
        with self.assertRaises(FileExistsError):
            sg.run_scoring(w["runs"], w["data"], w["ham"], self.out, **kw)
        with self.assertRaises(ValueError):
            sg.run_scoring(w["runs"], w["data"], w["ham"], sg.ROOT / "results" / "grid_test_x", **kw)
        self.assertFalse((sg.ROOT / "results" / "grid_test_x").exists())
        bad = Path(self.tmp) / "failed_out"
        with self.assertRaises(Exception):
            sg.run_scoring(w["runs"], w["data"], Path(self.tmp) / "no_ham", bad, **kw)
        self.assertFalse(bad.exists())
        self.assertFalse(Path(str(bad) + ".partial").exists())

    def test_write_failure_removes_partial(self):
        w = self.w
        out = Path(self.tmp) / "write_fail"
        with mock.patch.object(sg, "write_outputs", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                sg.run_scoring(w["runs"], w["data"], w["ham"], out, w["scores"], draws=5,
                               repo_root=w["repo"])
        self.assertFalse(out.exists())
        self.assertFalse(Path(str(out) + ".partial").exists())

    def test_stale_partial_blocks_rerun(self):
        w = self.w
        out = Path(self.tmp) / "stale"
        stale = Path(str(out) + ".partial")
        stale.mkdir()
        with self.assertRaises(FileExistsError):
            sg.run_scoring(w["runs"], w["data"], w["ham"], out, w["scores"], draws=5,
                           repo_root=w["repo"])
        self.assertTrue(stale.is_dir())
        self.assertFalse(out.exists())
        stale.rmdir()


if __name__ == "__main__":
    unittest.main()
