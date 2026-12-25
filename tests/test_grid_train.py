"""Unit tests for scripts/train_grid.py (stdlib unittest; numpy/scipy/torch optional)."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("train_grid", ROOT / "scripts" / "train_grid.py")
tg = importlib.util.module_from_spec(_spec)
sys.modules["train_grid"] = tg
_spec.loader.exec_module(tg)
djf = tg.djf

try:
    import numpy as np
except ImportError:  # tests needing numpy are skipped
    np = None
try:
    from scipy.io import netcdf_file
except ImportError:
    netcdf_file = None

try:
    import torch
except ImportError:
    torch = None

NEED_NP = unittest.skipUnless(np is not None, "numpy required")
NEED_TORCH = unittest.skipUnless(np is not None and torch is not None, "numpy+torch required")
NEED_NC = unittest.skipUnless(np is not None and netcdf_file is not None, "numpy+scipy required")
LAT, LON = (np.arange(-55, 61, 5), np.arange(0, 360, 5)) if np is not None else (None, None)


def make_task(lead, month, seed=42):
    return tg.decode_task(tg.encode_task(lead, month, seed))


# ------------------------------------------------------------------ (1) task mapping
class TaskMappingTests(unittest.TestCase):
    def test_bijection_and_ranges(self):
        self.assertEqual(tg.N_TASKS, 828)
        seen = set()
        for tid in range(tg.N_TASKS):
            t = tg.decode_task(tid)
            self.assertEqual((t.task_id, t.k), (tid, t.month - 1))
            self.assertTrue(1 <= t.lead <= 23 and 1 <= t.month <= 12 and t.seed in (42, 43, 44))
            self.assertEqual(tg.encode_task(t.lead, t.month, t.seed), tid)
            self.assertEqual(tid, ((t.lead - 1) * 12 + t.k) * 3 + (t.seed - 42))
            seen.add((t.lead, t.month, t.seed))
        self.assertEqual(len(seen), 828)

    def test_boundaries(self):
        self.assertEqual(tuple(tg.decode_task(0)), (0, 1, 1, 42))
        self.assertEqual(tuple(tg.decode_task(827)), (827, 23, 12, 44))

    def test_invalid_ids(self):
        for bad in (-1, 828, 1.0, 1.5, "3", None, True, False):
            with self.assertRaises(ValueError, msg=repr(bad)):
                tg.decode_task(bad)
        for args in ((0, 1, 42), (24, 1, 42), (1, 0, 42), (1, 13, 42), (1, 1, 41), (1, 1, 45),
                     (True, 1, 42), (1, 1.0, 42), (1, 1, True)):
            with self.assertRaises(ValueError, msg=repr(args)):
                tg.encode_task(*args)

    def test_run_dir_name(self):
        self.assertEqual(tg.run_dir_name(make_task(7, 12)), "L07-M12-S42")
        self.assertEqual(tg.run_dir_name(make_task(23, 1, 44)), "L23-M01-S44")


# ------------------------------------------------------------------ (2)(3) windows
class WindowTests(unittest.TestCase):
    def test_all_windows(self):
        for lead in range(1, 24):
            for month in range(1, 13):
                k = month - 1
                w = tg.window_spec(lead, month)
                a, b = w["input_slice"]
                tag = (lead, month)
                self.assertEqual(b - a, 3, tag)
                self.assertTrue(0 <= a < b <= 36, tag)
                self.assertEqual(w["last_input_index"], b - 1, tag)
                self.assertEqual(w["label_column"], k, tag)
                n_target = 3 if lead >= 2 else 2
                self.assertEqual(w["label_kind"], "3mv" if lead >= 2 else "2mv", tag)
                self.assertEqual(w["target_months"], [(k + i) % 12 + 1 for i in range(n_target)], tag)
                first = w["target_first_index"]
                self.assertEqual(first, 24 + k, tag)
                if lead >= 2:
                    self.assertEqual(a, 23 - lead + k, tag)
                    self.assertEqual((first + 1) - w["last_input_index"], lead, tag)  # center - last input
                else:
                    self.assertEqual(a, 21 + k, tag)
                self.assertGreater(first, w["last_input_index"], tag)
                self.assertFalse(set(range(a, b)) & set(range(first, first + n_target)), tag)
                self.assertEqual(w["cross_year"], lead == 1 and month == 12, tag)

    def test_hardcoded_input_slices(self):  # literals, not the formula
        table = {(12, 6): (16, 19), (1, 6): (26, 29), (2, 1): (21, 24), (23, 12): (11, 14),
                 (5, 3): (20, 23), (23, 1): (0, 3), (7, 12): (27, 30), (2, 12): (32, 35),
                 (1, 1): (21, 24), (1, 12): (32, 35)}
        for (lead, month), want in table.items():
            self.assertEqual(tg.window_spec(lead, month)["input_slice"], want, (lead, month))

    def test_special_cases(self):
        w = tg.window_spec(23, 1)
        self.assertEqual((w["input_slice"], w["target_months"]), ((0, 3), [1, 2, 3]))
        self.assertEqual(tg.window_spec(2, 12)["input_slice"], (32, 35))
        self.assertEqual(tg.window_spec(2, 12)["target_months"], [12, 1, 2])
        self.assertEqual(tg.window_spec(1, 1)["input_slice"], (21, 24))
        self.assertEqual(tg.window_spec(1, 1)["target_months"], [1, 2])
        self.assertEqual(tg.window_spec(1, 12)["input_slice"], (32, 35))
        self.assertEqual(tg.window_spec(1, 12)["target_months"], [12, 1])

    def test_winter_matches_train_djf(self):
        w = tg.window_spec(7, 12)
        self.assertEqual(w["input_slice"], (27, 30))
        self.assertEqual(w["input_slice"], (djf.DJF_INPUT_START, djf.DJF_INPUT_END))
        self.assertEqual(w["label_column"], djf.DJF_TARGET_INDEX)
        self.assertEqual(w["target_months"], [12, 1, 2])
        self.assertEqual(w["label_kind"], "3mv")
        self.assertEqual(tg.SPATIAL, "fno")
        self.assertEqual(tg.MONTHS, djf.MONTHS)

    def test_invalid_window_args(self):
        for args in ((0, 1), (24, 1), (1, 0), (1, 13), (True, 1), (1.0, 1)):
            with self.assertRaises(ValueError, msg=repr(args)):
                tg.window_spec(*args)


# ------------------------------------------------------------------ (4) row selection
class SelectRowsTests(unittest.TestCase):
    def test_cmip5_cross_member(self):
        rows = tg.select_rows(2961, 141, True)
        self.assertEqual(len(rows), 2940)
        self.assertTrue(all(r % 141 != 140 for r in rows))
        self.assertTrue(all((r + 1) // 141 == r // 141 for r in rows))
        self.assertEqual(len(tg.select_rows(2961, 141, False)), 2961)

    def test_soda(self):
        self.assertEqual(len(tg.select_rows(100, 100, True)), 99)
        self.assertEqual(tg.select_rows(100, 100, True)[-1], 98)
        self.assertEqual(len(tg.select_rows(100, 100, False)), 100)

    def test_layout_counts_for_every_month(self):
        for month in range(1, 13):
            t = make_task(1, month)
            want = (2940, 99) if month == 12 else (2961, 100)
            self.assertEqual((len(tg._rows_for("CMIP5", t, False)),
                              len(tg._rows_for("SODA", t, False))), want)
            self.assertEqual(len(tg._rows_for("SODA", t, True)), djf.SMOKE_ROWS)
        for lead in range(2, 24):  # archived three-month labels never drop rows
            self.assertEqual(len(tg._rows_for("CMIP5", make_task(lead, 12), False)), 2961)

    def test_limit(self):
        self.assertEqual(tg.select_rows(100, 100, True, 8), list(range(8)))
        self.assertEqual(len(tg.select_rows(100, 100, True, 1000)), 99)
        self.assertEqual(tg.select_rows(8, 4, True, 5), [0, 1, 2, 4, 5])
        self.assertEqual(tg.select_rows(2961, 141, True, 8), list(range(8)))

    def test_bad_args(self):
        for args in ((10, 3, True), (0, 1, False), (4, 0, False), (4, 2, False, 0), (4, 2, False, True)):
            with self.assertRaises(ValueError, msg=repr(args)):
                tg.select_rows(*args)

    def test_layout_constants(self):
        self.assertEqual(tg.SOURCES["CMIP5"]["rows"], 21 * tg.SOURCES["CMIP5"]["segment"])
        self.assertEqual(tg.SOURCES["SODA"]["rows"], tg.SOURCES["SODA"]["segment"])
        self.assertEqual(tg.SOURCES["GODAS"]["label_2mv"], "GODAS.label.12mn_2mv.1982_2017.nc")
        self.assertEqual(tg.SOURCES["GODAS"]["label"], "GODAS.label.12mn_3mv.1982_2017.nc")
        self.assertEqual(tg.SOURCES["CMIP5"]["channels"], ("sst1", "t300"))
        self.assertEqual(tg.SOURCES["SODA"]["channels"], ("sst", "t300"))


# ------------------------------------------------------------------ (5) two-month reconstruction
@NEED_NP
class ReconstructTests(unittest.TestCase):
    def test_pair_uses_next_row_january(self):
        sst = np.empty((6, 36, 24, 72), dtype=np.float32)
        for r in range(6):
            for m in range(36):
                sst[r, m] = r * 100 + m  # value encodes (row, month)
        rows = [0, 1, 3, 4]  # segment 3: rows 2 and 5 are member ends
        first, second = tg.two_month_pair(sst, rows, 11, 3)
        self.assertEqual(first[:, 0, 0].tolist(), [r * 100 + 35 for r in rows])
        self.assertEqual(second[:, 0, 0].tolist(), [(r + 1) * 100 + 24 for r in rows])
        first, second = tg.two_month_pair(sst, [0, 2, 5], 4, 3)  # same row, months 28 and 29
        self.assertEqual(first[:, 0, 0].tolist(), [28.0, 228.0, 528.0])
        self.assertEqual(second[:, 0, 0].tolist(), [29.0, 229.0, 529.0])
        with self.assertRaisesRegex(ValueError, "member boundary"):
            tg.two_month_pair(sst, [2], 11, 3)  # would borrow from the next member
        # segment 7 > 6 rows: row 5 is not a member end, but row 6 would be past the file end
        _, second = tg.two_month_pair(sst, [4], 11, 7)
        self.assertEqual(second[0, 0, 0], 524.0)
        with self.assertRaisesRegex(ValueError, "end of the file"):
            tg.two_month_pair(sst, [5], 11, 7)

    def test_uniform_fields_average(self):
        a = np.stack([np.full((24, 72), v, dtype=np.float32) for v in (1.0, -2.0, 3.5)])
        b = np.stack([np.full((24, 72), v, dtype=np.float32) for v in (3.0, 2.0, -1.5)])
        out = tg.reconstruct_two_month(a, b, LAT, LON)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out, [2.0, 0.0, 1.0], atol=1e-6)

    def test_area_weighted_box(self):
        f = np.zeros((1, 24, 72), dtype=np.float32)
        f[:, :, 38] = 1.0  # lon 190E column: 2.5 of 50 degrees of box width (lat factor cancels)
        np.testing.assert_allclose(tg.reconstruct_two_month(f, f, LAT, LON), [0.05], atol=1e-7)
        g = np.full((1, 24, 72), 50.0, dtype=np.float32)
        g[:, :, 38:49] = 7.0  # lon 190..240E; outside the box must not matter
        np.testing.assert_allclose(tg.reconstruct_two_month(g, g, LAT, LON), [7.0], atol=1e-5)

    def test_rejects_bad_data(self):
        ok = np.ones((2, 24, 72), dtype=np.float32)
        cases = {"all zero": np.zeros_like(ok), "nan": ok.copy(), "too big": ok.copy(), "inf": ok.copy()}
        cases["nan"][0, 5, 5] = np.nan
        cases["inf"][1, 0, 0] = np.inf
        cases["too big"][0, 12, 40] = 100.5
        land = np.full_like(ok, 9.0)
        land[:, 10:14, 38:49] = 0.0  # box all zero, outside nonzero
        cases["land fill in box"] = land
        for name, bad in cases.items():
            with self.assertRaises(ValueError, msg=name):
                tg.reconstruct_two_month(bad, bad, LAT, LON)
        a, b = ok.copy(), ok.copy()  # per-sample: one dead sample among good ones
        a[1, 10:14, 38:49] = 0.0
        b[1, 10:14, 38:49] = 0.0
        with self.assertRaises(ValueError):
            tg.reconstruct_two_month(a, b, LAT, LON)
        a = ok.copy()
        a[1, 10:14, 38:49] = 0.0  # only one of the two months zero: still acceptable
        tg.reconstruct_two_month(a, ok, LAT, LON)
        with self.assertRaises(ValueError):
            tg.reconstruct_two_month(ok, ok[:1], LAT, LON)
        with self.assertRaises(ValueError):
            tg.reconstruct_two_month(ok[:, :, :70], ok[:, :, :70], LAT, LON)


# ------------------------------------------------------------------ synthetic NetCDF helpers
def _write_nc(path, dims, variables):
    f = netcdf_file(str(path), "w")
    for name, size in dims:
        f.createDimension(name, size)
    for name, (dimnames, arr) in variables.items():
        v = f.createVariable(name, "f", dimnames)
        v[:] = arr
    f.close()


def small_layout():
    layout = {s: dict(v) for s, v in tg.SOURCES.items()}
    layout["CMIP5"].update(rows=12, segment=4)
    layout["SODA"].update(rows=10, segment=10)
    return layout


def build_dataset(root, layout, seed=20240101):
    rng = np.random.RandomState(seed)
    arrays = {}
    for src, lay in layout.items():
        n = lay["rows"]
        variables = {"lev": (("lev",), np.arange(1, 37)), "lat": (("lat",), LAT), "lon": (("lon",), LON)}
        for ch in lay["channels"]:
            arrays[(src, ch)] = rng.uniform(-3, 3, (n, 36, 24, 72)).astype("float32")
            variables[ch] = (("time", "lev", "lat", "lon"), arrays[(src, ch)])
        _write_nc(root / lay["input"], [("time", n), ("lev", 36), ("lat", 24), ("lon", 72)], variables)
        for key in ("label", "label_2mv"):
            if key in lay:
                arrays[(src, key)] = rng.uniform(-2, 2, (n, 12, 1, 1)).astype("float32")
                _write_nc(root / lay[key], [("time", n), ("lev", 12), ("lat", 1), ("lon", 1)],
                          {"lev": (("lev",), np.arange(1, 13)),
                           "pr": (("time", "lev", "lat", "lon"), arrays[(src, key)])})
    return arrays


def region_mean(field):
    from indices import climate_indices as ci

    w = ci.area_weights(LAT, LON, tg.NINO34_BOX)
    use = w > 0
    return np.average(field.astype(np.float64)[..., use], axis=-1, weights=w[use])


def expected_xy(arrays, layout, src, task, rows):
    lay, w = layout[src], tg.window_spec(task.lead, task.month)
    a, b = w["input_slice"]
    x = np.stack([arrays[(src, ch)][rows][:, a:b] for ch in lay["channels"]], axis=2)
    k = task.k
    if task.lead >= 2:
        return x, arrays[(src, "label")][rows, k, 0, 0]
    sst = arrays[(src, lay["channels"][0])]
    r = np.asarray(rows)
    m2 = sst[r, 25 + k] if k < 11 else sst[r + 1, 24]
    return x, (region_mean(sst[r, 24 + k]) + region_mean(m2)) / 2


_wrap_numpy = lambda x, y: (x, y, len(y))  # noqa: E731


# ------------------------------------------------------------------ (6) real-file loaders
@NEED_NC
class LoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name)
        cls.layout = small_layout()
        cls.arrays = build_dataset(cls.dir, cls.layout)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        for p in (mock.patch.object(tg, "SOURCES", self.layout), mock.patch.object(tg, "_wrap", _wrap_numpy)):
            p.start()
            self.addCleanup(p.stop)

    def test_random_non_winter_slices(self):
        pick = random.Random(7)
        combos = [(pick.randint(2, 23), pick.randint(0, 9)) for _ in range(8)]
        combos += [(1, 0), (1, 5), (1, 10), (1, 11), (2, 11), (23, 0)]
        for lead, k in combos:
            task = make_task(lead, k + 1, 43)
            for src in ("CMIP5", "SODA"):
                for smoke in (False, True):
                    rows = tg._rows_for(src, task, smoke)
                    x, y, n = tg.load_training_source(self.dir, src, task, smoke)
                    ex, ey = expected_xy(self.arrays, self.layout, src, task, rows)
                    tag = (lead, k, src, smoke)
                    self.assertEqual((n, x.shape, x.dtype), (len(rows), (len(rows), 3, 2, 24, 72), np.float32), tag)
                    np.testing.assert_array_equal(x, ex, err_msg=str(tag))
                    self.assertEqual((y.shape, y.dtype), ((len(rows),), np.float32), tag)
                    np.testing.assert_allclose(y, ey, atol=2e-6, err_msg=str(tag))

    def test_row_counts(self):
        t = make_task(1, 12)
        self.assertEqual(tg.load_training_source(self.dir, "CMIP5", t, False)[2], 9)  # 12 rows, 3 members
        self.assertEqual(tg.load_training_source(self.dir, "SODA", t, False)[2], 9)
        self.assertEqual(tg.load_training_source(self.dir, "CMIP5", t, True)[2], 8)
        self.assertEqual(tg.load_training_source(self.dir, "CMIP5", make_task(5, 12), False)[2], 12)

    def test_godas_rows_and_label_files(self):
        self.assertEqual(djf.GODAS_YEARS[0], 1984)
        self.assertEqual(djf.GODAS_YEARS[-1], 2017)
        for lead, month, key in ((1, 6, "label_2mv"), (1, 12, "label_2mv"), (4, 6, "label"), (7, 12, "label")):
            task = make_task(lead, month)
            x, y, n = tg.load_godas(self.dir, task)
            a, b = tg.window_spec(lead, month)["input_slice"]
            self.assertEqual((n, len(djf.GODAS_YEARS)), (34, 34))
            self.assertEqual(x.shape, (34, 3, 2, 24, 72))
            np.testing.assert_array_equal(x[:, :, 0], self.arrays[("GODAS", "sst")][2:36, a:b])
            np.testing.assert_array_equal(x[:, :, 1], self.arrays[("GODAS", "t300")][2:36, a:b])
            np.testing.assert_array_equal(y, self.arrays[("GODAS", key)][2:36, month - 1, 0, 0])
        self.assertFalse(np.array_equal(self.arrays[("GODAS", "label")], self.arrays[("GODAS", "label_2mv")]))

    def test_layout_mismatch_rejected(self):
        bad = {s: dict(v) for s, v in self.layout.items()}
        bad["CMIP5"]["rows"] = 16
        with mock.patch.object(tg, "SOURCES", bad):
            with self.assertRaises(ValueError):
                tg.load_training_source(self.dir, "CMIP5", make_task(3, 3), False)
            with self.assertRaises(ValueError):
                tg.load_training_source(self.dir, "CMIP5", make_task(1, 3), False)
        with self.assertRaises(ValueError):
            tg.load_training_source(self.dir, "GODAS", make_task(3, 3), False)

    def test_training_never_reads_godas_and_formal_order(self):
        for lead, month, labels in ((3, 5, ("CMIP5", "SODA")), (1, 12, ())):
            for smoke in (True, False):
                with self.subTest(lead=lead, smoke=smoke), tempfile.TemporaryDirectory() as out:
                    task = make_task(lead, month, 43)
                    events, opened = [], []
                    run_dir = (Path(out) / "smoke" if smoke else Path(out)) / tg.run_dir_name(task)
                    real_open = tg._open_nc

                    def recording_open(path):
                        opened.append((Path(path).name, sorted(p.name for p in run_dir.glob("*.pt"))))
                        return real_open(path)

                    with mock.patch.object(tg, "_open_nc", recording_open):
                        tg.run_task(task.task_id, out, self.dir, 1, smoke, backend=FakeBackend(events))
                    names = [n for n, _ in opened]
                    lay = self.layout
                    wanted = {lay["CMIP5"]["input"], lay["SODA"]["input"]}
                    wanted |= {lay[s]["label"] for s in labels}
                    if not smoke:
                        wanted |= {lay["GODAS"]["input"],
                                   lay["GODAS"]["label_2mv"] if lead == 1 else lay["GODAS"]["label"]}
                    self.assertEqual(set(names), wanted)
                    godas = [i for i, (n, _) in enumerate(opened) if n.startswith("GODAS")]
                    if smoke:
                        self.assertEqual(godas, [])
                        self.assertFalse((run_dir / "predictions.csv").exists())
                        self.assertEqual(events[-1][0], "freeze")
                        self.assertEqual([e[6] for e in events if e[0] == "fit"], [8, 8, 8])
                    else:
                        self.assertEqual(godas, list(range(len(opened) - len(godas), len(opened))))
                        for i in godas:
                            self.assertEqual(opened[i][1], ["post.pt", "pre.pt", "scratch.pt"])
                        for i in range(len(opened) - len(godas)):
                            self.assertEqual(opened[i][1], [])  # no weights yet during training
                        self.check_formal_outputs(run_dir, task)

    def check_formal_outputs(self, run_dir, task):
        info = tg.load_completed(run_dir, False)
        lines = (run_dir / "predictions.csv").read_text().splitlines()
        self.assertEqual(lines[0], "year,truth,pre,post,scratch")
        self.assertEqual([int(r.split(",")[0]) for r in lines[1:]], list(range(1984, 2018)))
        key = "label_2mv" if task.lead == 1 else "label"
        truth = self.arrays[("GODAS", key)][2:36, task.k, 0, 0]
        np.testing.assert_allclose([float(r.split(",")[1]) for r in lines[1:]], truth, rtol=1e-6)
        want = {"CMIP5": 9, "SODA": 9} if task.lead == 1 else {"CMIP5": 12, "SODA": 10}
        self.assertEqual(info["n_train"], want)
        self.assertEqual(info["n_eval"], 34)


# ------------------------------------------------------------------ (7) orchestration (no data, no torch)
class FakeBackend:
    def __init__(self, events, fail_in=None):
        self.events, self.fail_in, self._ids = events, fail_in, 0

    def _new(self, parent):
        self._ids += 1
        return {"id": self._ids, "parent": parent}

    def get_versions(self):
        self.events.append(("versions",))
        return {"python": "fake"}

    def configure_runtime(self, threads, seed):
        self.events.append(("runtime", threads, seed))

    def build_model(self, spatial, temporal, months, seed):
        self.events.append(("build", spatial, temporal, months, seed))
        return self._new(None), 123

    def clone_model(self, model):
        clone = self._new(model["id"])
        self.events.append(("clone", model["id"], clone["id"]))
        return clone

    def fit_stage(self, model, dataset, stage_name, epochs, lr, batch_size, weight_decay, grad_clip,
                  order_seed):
        self.events.append(("fit", stage_name, epochs, lr, batch_size, order_seed, dataset[2],
                            weight_decay, grad_clip, model["id"]))
        if self.fail_in == stage_name:
            raise RuntimeError("boom")
        return [1.0 / (i + 1) for i in range(epochs)]

    def freeze_and_save_weights(self, models, run_dir):
        self.events.append(("freeze", {s: m["id"] for s, m in models.items()}))
        for fname in djf.WEIGHT_FILENAMES.values():
            (Path(run_dir) / fname).write_bytes(b"w")
        return dict(djf.WEIGHT_FILENAMES)

    def extract_truth(self, dataset):
        self.events.append(("truth",))
        return [float(v) for v in dataset[1]]

    def predict(self, model, dataset, batch_size):
        self.events.append(("predict", batch_size, model["id"]))
        return [0.25] * dataset[2]


class OrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.events = []
        self.godas_fail = False

        def fake_train(data_dir, source, task, smoke):
            self.events.append(("load", source, smoke))
            return ("x", "y", len(tg._rows_for(source, task, smoke)))

        def fake_godas(data_dir, task):
            run_dir = self.out / tg.run_dir_name(task)
            self.events.append(("godas", sorted(p.name for p in run_dir.glob("*.pt"))))
            if self.godas_fail:
                raise OSError("godas unreadable")
            return ("x", [0.1 * i for i in range(34)], 34)

        for p in (mock.patch.object(tg, "load_training_source", fake_train),
                  mock.patch.object(tg, "load_godas", fake_godas)):
            p.start()
            self.addCleanup(p.stop)

    def run_task(self, lead, month, seed=42, smoke=False, backend=None):
        tid = tg.encode_task(lead, month, seed)
        return tg.run_task(tid, self.out, "data", 1, smoke, backend=backend or FakeBackend(self.events))

    def test_formal_order_and_hyperparameters(self):
        info = self.run_task(7, 12, 43)
        tags = [e[0] for e in self.events]
        self.assertEqual(tags, ["versions", "runtime", "build", "clone", "load", "fit", "clone", "load",
                                "fit", "fit", "freeze", "godas", "truth", "predict", "predict", "predict"])
        self.assertEqual(self.events[1], ("runtime", 1, 43))
        self.assertEqual(self.events[2], ("build", "fno", "transformer", 3, 43))
        fits = [e for e in self.events if e[0] == "fit"]
        self.assertEqual(fits[0][1:9], ("pre", 24, 0.002, 128, 43, 2961, 0.0001, 1.0))
        self.assertEqual(fits[1][1:9], ("post", 10, 0.0005, 20, 44, 100, 0.0001, 1.0))
        self.assertEqual(fits[2][1:9], ("scratch", 10, 0.0005, 20, 44, 100, 0.0001, 1.0))
        self.assertEqual([e for e in self.events if e[0] == "godas"][0][1], ["post.pt", "pre.pt", "scratch.pt"])
        run_dir = self.out / "L07-M12-S43"
        self.assertEqual(sorted(p.name for p in run_dir.iterdir()),
                         ["post.pt", "pre.pt", "predictions.csv", "run.json", "scratch.pt"])
        on_disk = json.loads((run_dir / "run.json").read_text())
        self.assertEqual(on_disk, info)
        want = {"schema_version": "grid_v1", "status": "completed", "task_id": tg.encode_task(7, 12, 43),
                "lead": 7, "month": 12, "seed": 43, "spatial": "fno", "temporal": "transformer",
                "months": 3, "target_months": [12, 1, 2], "input_slice": [27, 30], "label_kind": "3mv",
                "train_label_source": "archive_3mv", "cross_year": False,
                "godas_label_file": "GODAS.label.12mn_3mv.1982_2017.nc",
                "n_train": {"CMIP5": 2961, "SODA": 100}, "n_eval": 34, "parameters": 123,
                "pre_epochs": 24, "ft_epochs": 10, "pre_lr": 0.002, "ft_lr": 0.0005,
                "pre_batch_size": 128, "ft_batch_size": 20, "weight_decay": 0.0001, "grad_clip": 1.0,
                "weights": djf.WEIGHT_FILENAMES, "weights_saved_before_eval": True, "smoke": False,
                "threads": 1}
        for key, value in want.items():
            self.assertEqual(on_disk[key], value, key)
        self.assertEqual({s: len(v) for s, v in on_disk["train_mse"].items()},
                         {"pre": 24, "post": 10, "scratch": 10})
        self.assertEqual(on_disk["final_train_mse"], {"pre": 1 / 24, "post": 0.1, "scratch": 0.1})
        for key in ("versions", "slurm_job_id", "slurm_array_task_id", "elapsed_seconds", "dropped_rows"):
            self.assertIn(key, on_disk)
        self.assertEqual(set(on_disk["code_sha256"]),
                         {"factorial.py", "train_djf.py", "train_grid.py", "climate_indices.py"})
        self.assertEqual(len((run_dir / "predictions.csv").read_text().splitlines()), 35)

    def test_model_lineage(self):
        self.run_task(6, 6)
        ev = self.events
        i_clone = [i for i, e in enumerate(ev) if e[0] == "clone"]
        i_fit = {e[1]: i for i, e in enumerate(ev) if e[0] == "fit"}
        fit_id = {e[1]: e[9] for e in ev if e[0] == "fit"}
        frozen = next(e for e in ev if e[0] == "freeze")[1]
        preds = [e[2] for e in ev if e[0] == "predict"]
        init_id = 1  # first object created by the fake backend is the built model
        c_scratch, c_pre = ev[i_clone[0]], ev[i_clone[1]]
        scratch_id, pre_id = c_scratch[2], c_pre[2]
        # scratch: cloned from the freshly built model, before any training
        self.assertEqual(c_scratch[1], init_id)
        self.assertLess(i_clone[0], i_fit["pre"])
        # pre: independent copy of the pretrained object, taken between pretraining and fine-tuning
        self.assertLess(i_fit["pre"], i_clone[1])
        self.assertLess(i_clone[1], i_fit["post"])
        self.assertEqual(c_pre[1], fit_id["pre"])
        self.assertNotEqual(pre_id, fit_id["post"])
        self.assertNotIn(pre_id, [e[9] for e in ev if e[0] == "fit"])  # never trained afterwards
        # post is the very object that was pretrained; scratch is a different one
        self.assertEqual(fit_id["post"], fit_id["pre"])
        self.assertEqual(fit_id["pre"], init_id)
        self.assertEqual(fit_id["scratch"], scratch_id)
        self.assertNotEqual(fit_id["post"], fit_id["scratch"])
        # frozen mapping, and the three predictions use exactly those objects in stage order
        self.assertEqual(frozen, {"pre": pre_id, "post": init_id, "scratch": scratch_id})
        self.assertEqual(len(set(frozen.values())), 3)
        self.assertEqual(preds, [frozen[s] for s in djf.STAGES])

    def test_lead1_december_record(self):
        info = self.run_task(1, 12)
        self.assertEqual((info["input_slice"], info["target_months"]), ([32, 35], [12, 1]))
        self.assertEqual((info["label_kind"], info["train_label_source"], info["cross_year"]),
                         ("2mv", "sst_reconstructed_2mv", True))
        self.assertEqual(info["godas_label_file"], "GODAS.label.12mn_2mv.1982_2017.nc")
        self.assertEqual(info["n_train"], {"CMIP5": 2940, "SODA": 99})
        self.assertEqual(info["dropped_rows"]["CMIP5"], 21)
        self.assertEqual(info["dropped_rows"]["SODA"], 1)

    def test_smoke_never_loads_godas_and_is_separate(self):
        info = self.run_task(5, 3, smoke=True)
        self.assertFalse(any(e[0] in ("godas", "truth", "predict") for e in self.events))
        self.assertEqual([e[6] for e in self.events if e[0] == "fit"], [8, 8, 8])
        self.assertEqual([e[2] for e in self.events if e[0] == "fit"], [1, 1, 1])
        run_dir = self.out / "smoke" / "L05-M03-S42"
        self.assertEqual(sorted(p.name for p in run_dir.iterdir()),
                         ["post.pt", "pre.pt", "run.json", "scratch.pt"])
        self.assertFalse((self.out / "L05-M03-S42").exists())
        self.assertTrue(info["smoke"] and info["n_eval"] is None)
        self.assertEqual(info["n_train"], {"CMIP5": 8, "SODA": 8})
        self.assertEqual(tg.load_completed(run_dir, True)["smoke"], True)
        with self.assertRaises(ValueError):
            tg.load_completed(run_dir, False)
        self.run_task(5, 3)  # formal run in the same root does not collide with smoke
        self.assertEqual(tg.load_completed(self.out / "L05-M03-S42", False)["smoke"], False)
        with self.assertRaises(ValueError):
            tg.load_completed(self.out / "L05-M03-S42", True)

    def test_existing_directory_is_never_overwritten(self):
        self.run_task(2, 2)
        run_dir = self.out / "L02-M02-S42"
        before = {p.name: p.read_bytes() for p in run_dir.iterdir()}
        self.events.clear()
        with self.assertRaises(FileExistsError):
            self.run_task(2, 2)
        self.assertEqual(self.events, [])  # nothing ran
        self.assertEqual({p.name: p.read_bytes() for p in run_dir.iterdir()}, before)

    def test_training_failure_writes_only_failed_json(self):
        with self.assertRaises(RuntimeError):
            self.run_task(9, 9, backend=FakeBackend(self.events, fail_in="post"))
        run_dir = self.out / "L09-M09-S42"
        names = sorted(p.name for p in run_dir.iterdir())
        self.assertEqual(names, ["failed.json"])
        failed = json.loads((run_dir / "failed.json").read_text())
        self.assertEqual((failed["status"], failed["task_id"]), ("failed", tg.encode_task(9, 9, 42)))
        self.assertIn("boom", failed["error"])
        self.assertFalse(any(e[0] == "godas" for e in self.events))
        before = (run_dir / "failed.json").read_bytes()
        with self.assertRaises(FileExistsError):  # a failed directory is not reused either
            self.run_task(9, 9)
        self.assertEqual((run_dir / "failed.json").read_bytes(), before)

    def test_godas_failure_keeps_weights_but_no_run_json(self):
        self.godas_fail = True
        with self.assertRaises(OSError):
            self.run_task(4, 4)
        run_dir = self.out / "L04-M04-S42"
        self.assertEqual(sorted(p.name for p in run_dir.iterdir()),
                         ["failed.json", "post.pt", "pre.pt", "scratch.pt"])
        failed = json.loads((run_dir / "failed.json").read_text())
        self.assertTrue(failed["weights_saved_before_eval"])

    def test_wrong_n_train_is_rejected(self):
        with mock.patch.object(tg, "load_training_source", lambda d, s, t, sm: ("x", "y", 5)):
            with self.assertRaises(ValueError):
                self.run_task(3, 3)
        self.assertEqual([p.name for p in (self.out / "L03-M03-S42").iterdir()], ["failed.json"])

    def test_invalid_task_creates_nothing(self):
        with self.assertRaises(ValueError):
            tg.run_task(828, self.out, "data", 1, False, backend=FakeBackend(self.events))
        self.assertEqual(list(self.out.iterdir()), [])


# ------------------------------------------------------------------ torch (skipped when absent)
@NEED_TORCH
class TorchTests(unittest.TestCase):
    def test_wrap_uses_from_numpy(self):
        rng = np.random.RandomState(0)
        x, y = rng.randn(3, 3, 2, 24, 72).astype("float32"), rng.randn(3).astype("float32")
        tx, ty, n = tg._wrap(x, y)
        self.assertEqual((tx.dtype, ty.dtype, n), (torch.float32, torch.float32, 3))
        self.assertEqual((tuple(tx.shape), tuple(ty.shape)), (x.shape, y.shape))
        np.testing.assert_array_equal(tx.numpy(), x)
        np.testing.assert_array_equal(ty.numpy(), y)

    def test_tiny_real_backend_weight_independence(self):
        gen = torch.Generator().manual_seed(0)

        def fake_train(data_dir, source, task, smoke):
            n = len(tg._rows_for(source, task, smoke))
            return torch.randn(n, 3, 2, 24, 72, generator=gen), torch.randn(n, generator=gen), n

        class Spy(djf.TorchBackend):
            n_clones, pre_snapshot = 0, None

            def clone_model(self, model):
                clone = super().clone_model(model)
                self.n_clones += 1
                if self.n_clones == 2:  # the CMIP5-pretrained snapshot
                    self.pre_snapshot = {k: v.detach().clone() for k, v in clone.state_dict().items()}
                return clone

        def same(a, b):
            return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)

        with tempfile.TemporaryDirectory() as out:
            spy = Spy(repo_root=ROOT)
            try:
                with mock.patch.object(tg, "load_training_source", fake_train):
                    tg.run_task(tg.encode_task(4, 4, 42), out, "data", 1, True, backend=spy)
            except RuntimeError as exc:
                if "interop" in str(exc):
                    self.skipTest(f"torch runtime cannot be configured in this process: {exc}")
                raise
            run_dir = Path(out) / "smoke" / "L04-M04-S42"
            sd = {s: torch.load(run_dir / f"{s}.pt", map_location="cpu", weights_only=True)
                  for s in djf.STAGES}
        self.assertTrue(same(spy.pre_snapshot, sd["pre"]))  # pre unchanged by SODA fine-tuning
        for a, b in (("pre", "post"), ("pre", "scratch"), ("post", "scratch")):
            self.assertFalse(same(sd[a], sd[b]), (a, b))


class CliTests(unittest.TestCase):
    def test_defaults_and_flags(self):
        args = tg.build_arg_parser().parse_args(["--task-id", "827", "--out-root", "runs/x"])
        self.assertEqual((args.task_id, args.data, args.threads, args.smoke),
                         (827, Path("data"), 1, False))
        self.assertTrue(tg.build_arg_parser().parse_args(
            ["--task-id", "0", "--out-root", "o", "--smoke", "--threads", "2"]).smoke)

    def test_out_of_range_ids_rejected(self):
        for bad in ("828", "-1", "x", "1.5"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                tg.build_arg_parser().parse_args(["--task-id", bad, "--out-root", "o"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            tg.build_arg_parser().parse_args(["--out-root", "o"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            tg.build_arg_parser().parse_args(["--task-id", "1", "--out-root", "o", "--threads", "0"])

    def test_main_dispatch(self):
        with mock.patch.object(tg, "run_task") as run:
            self.assertEqual(tg.main(["--task-id", "5", "--out-root", "o", "--smoke"]), 0)
        run.assert_called_once_with(5, Path("o"), Path("data"), 1, True)


class ShellScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (ROOT / "scripts" / "train_grid.sh").read_bytes()
        cls.text = cls.raw.decode("utf-8")
        cls.code = [ln for ln in cls.text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]

    def test_directives(self):
        self.assertNotIn(b"\r", self.raw)
        lines = self.text.splitlines()
        for want in ("#SBATCH --array=0-827%16", "#SBATCH --ntasks=1", "#SBATCH --cpus-per-task=1",
                     "#SBATCH --mem=3G", "#SBATCH --time=01:00:00", "#SBATCH --job-name=grid",
                     "#SBATCH --no-requeue",
                     "#SBATCH --output=logs/%x_%A_%a.out", "#SBATCH --error=logs/%x_%A_%a.err"):
            self.assertIn(want, lines)
        self.assertIn("logs/", " ".join(ln for ln in lines if ln.startswith("# ")))
        header = " ".join(ln for ln in lines if ln.startswith("#") and not ln.startswith("#SBATCH"))
        for phrase in ("NEW OUT_ROOT", "failed", "never resumed", "--no-requeue"):
            self.assertIn(phrase, header)
        self.assertNotIn("trap", "\n".join(self.code))  # no signal handler

    def test_body(self):
        body = "\n".join(self.code)
        self.assertIn("set -eu -o pipefail", body)
        self.assertNotIn("--array", body)
        self.assertNotIn("--smoke", body)
        for banned in ("rm ", " mv ", "BASH_SOURCE", "/home", "scp ", "ssh "):
            self.assertNotIn(banned, body)
        for needed in ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_SUBMIT_DIR", "scripts/train_grid.py",
                       ".venv/bin/python", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1",
                       "OPENBLAS_NUM_THREADS=1", "NUMEXPR_NUM_THREADS=1", "--data data",
                       "--threads 1", '--out-root "$OUT_ROOT"', '--task-id "$SLURM_ARRAY_TASK_ID"'):
            self.assertIn(needed, body)


if __name__ == "__main__":
    unittest.main()
