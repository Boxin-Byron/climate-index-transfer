"""Independent sensitivity replay checks with synthetic data only."""

import csv
import hashlib
import itertools
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from validation import replay_cell_physics as replay

try:
    import numpy as np
except ImportError:
    np = None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding="utf-8")
    return sha(path)


def write_seal(root, name, value):
    digest = write_json(root / f"{name}.json", value)
    (root / f"{name}.sha256").write_text(digest + "\n", encoding="ascii")
    return digest


@unittest.skipUnless(np is not None, "NumPy required")
class PhysicsGeometryTests(unittest.TestCase):
    def test_wet_masks_longitude_boundary_and_analytic_tilt(self):
        lat = np.array([0, 5, 10])
        lon = np.array([119, 120, -170, -160, -120, -80, -79])
        wet = np.ones((2, 3, 7), dtype=bool)
        wet[0, 0, 2] = False
        wet[1, 1, 1] = False
        sw, hw, shapes = replay.spatial_geometry(lat, lon, wet)
        surface = np.zeros((3, 7), dtype=bool)
        surface[:2, 2:5] = True
        surface[0, 2] = False
        domain = np.zeros((3, 7), dtype=bool)
        domain[:2, 1:6] = True
        domain[1, 1] = False
        np.testing.assert_array_equal(sw > 0, surface)
        np.testing.assert_array_equal(hw > 0, domain)
        np.testing.assert_array_equal(shapes["heat"], domain)
        c = np.cos(np.radians(5.0))
        western_area, eastern_area = 2 + c, 3 + 3 * c
        self.assertAlmostEqual(hw[0, 1], 1 / (western_area + eastern_area))
        self.assertAlmostEqual(hw[1, 2], c / (western_area + eastern_area))
        self.assertAlmostEqual(shapes["tilt"][0, 2], np.sqrt(eastern_area / western_area))
        self.assertAlmostEqual(shapes["tilt"][0, 3], -np.sqrt(western_area / eastern_area))
        self.assertAlmostEqual(np.sum(hw * shapes["tilt"]), 0.0, places=13)
        self.assertAlmostEqual(np.sum(hw * shapes["tilt"] ** 2), 1.0, places=13)

        # Only the last month and the independently weighted wet channel contribute.
        x = np.full((2, 3, 2, 3, 7), 50.0, dtype=np.float32)
        for i, (s, h, z) in enumerate(((3.0, 4.0, -2.0), (-1.0, 6.0, 1.0))):
            x[i, -1, 0, surface] = s
            x[i, -1, 1, domain] = (h + z * shapes["tilt"])[domain]
        observed = replay.annual_proxies(x, (sw, hw, shapes))
        for label, value in dict(S=[3, -1], H=[4, 6], Z=[-2, 1]).items():
            np.testing.assert_allclose(observed[label], value, atol=3e-7, rtol=0)

        modified = replay.perturbed_inputs(x, shapes)
        for field, values in modified.items():
            pattern, sign = field.rsplit("_", 1)
            amount = (1 if sign == "plus" else -1) * replay.DELTA
            expected = x.copy()
            expected[:, :, 1] += (amount * shapes[pattern]).astype(np.float32)
            np.testing.assert_array_equal(values, expected)
            np.testing.assert_array_equal(values[:, :, 0], x[:, :, 0])
            np.testing.assert_array_equal(values[:, :, 1, ~domain], x[:, :, 1, ~domain])
        self.assertFalse(np.shares_memory(modified["heat_plus"], x))
        wet[1, :, 3:] = False
        with self.assertRaisesRegex(ValueError, "degenerate"):
            replay.spatial_geometry(lat, lon, wet)

    def test_replay_checks_four_variants_and_all_seed_positions(self):
        selected_leads, selected_seasons = (2, 23), (1, 12)
        expected_tasks = tuple(
            itertools.product(replay.cells.MODELS, selected_leads, selected_seasons, replay.cells.SEEDS)
        )
        archive = SimpleNamespace(
            lat=np.array([0.0]),
            lon=np.array([120.0, 190.0, 200.0, 240.0]),
            wet=np.ones((1, 2, 1, 4), dtype=bool),
        )
        _, raw_specs = replay.array_specs()
        raw = {key: np.zeros(shape, dtype=dtype) for key, (shape, dtype) in raw_specs.items()}
        frozen = {
            "refit": {replay.cells.identity(task): {"model_sha256": "a" * 64} for task in expected_tasks}
        }

        def base(lead, season):
            return np.arange(34, dtype=np.float32) / 8 + lead / 4 + season / 2

        def get_input(_, first, stop, season, lead):
            self.assertEqual((first, stop), (2, 36))
            x = np.broadcast_to(base(lead, season)[:, None, None, None, None], (34, 3, 2, 1, 4)).copy()
            return x, np.ones((34, 2, 1, 4), dtype=bool)

        def get_network(path, signature, model):
            self.assertEqual(signature, "a" * 64)
            return ord(model) - ord("A"), int(path.parent.name)

        def predict(network, x, wet):
            self.assertTrue(wet.all())
            name, seed = network
            return name + seed + x[:, 0, 1, 0, 0] + 2 * x[:, 1, 1, 0, 2] + 3 * x[:, 2, 1, 0, 0]

        for lead, season in itertools.product(selected_leads, selected_seasons):
            value = base(lead, season)
            raw["S"][:, season - 1, lead - 2] = value
            raw["H"][:, season - 1, lead - 2] = value
            for model, seed in itertools.product(replay.cells.MODELS, replay.cells.SEEDS):
                center = (ord(model) - ord("A")) + seed + 6 * value
                index = (seed - 42, slice(None), season - 1, lead - 2)
                for label, offset in (
                    ("heat_plus", 1.2),
                    ("heat_minus", -1.2),
                    ("tilt_plus", 0.4),
                    ("tilt_minus", -0.4),
                ):
                    raw[f"{model}_{label}"][index] = center + offset
        with (
            mock.patch.multiple(
                replay.cells, LEADS=selected_leads, SEASONS=selected_seasons, TASKS=expected_tasks
            ),
            mock.patch.object(replay.cells, "cell_input", side_effect=get_input),
            mock.patch.object(replay.cells, "load_network", side_effect=get_network) as load,
            mock.patch.object(replay.cells, "predict_network", side_effect=predict) as infer,
        ):
            count, proxy_error, network_error = replay.replay_probes(
                Path("synthetic"), archive, frozen, raw
            )
            self.assertEqual(count, len(expected_tasks))
            self.assertEqual(load.call_count, count)
            self.assertEqual(infer.call_count, 4 * count)
            self.assertLess(proxy_error, 1e-10)
            self.assertLess(network_error, replay.PREDICTION_TOL)
            raw["C_tilt_minus"][4, -1, 11, 21] += 0.01
            with self.assertRaisesRegex(ValueError, "pointwise replay mismatch"):
                replay.replay_probes(Path("synthetic"), archive, frozen, raw)
            raw["C_tilt_minus"][4, -1, 11, 21] -= 0.01
            raw["Z"][-1, 11, 21] = 0.001
            with self.assertRaisesRegex(ValueError, "pointwise replay mismatch Z"):
                replay.replay_probes(Path("synthetic"), archive, frozen, raw)


@unittest.skipUnless(np is not None, "NumPy required")
class PhysicsStatisticsTests(unittest.TestCase):
    def factors(self):
        s = np.linspace(-1.0, 1.0, 34)
        s[:3], s[-3:] = (-1.0, -0.6, -0.5), (0.5, 0.6, 1.0)
        year = np.arange(34, dtype=float)
        h, z = np.sin(year / 4), np.cos(year / 3)
        return s, h, z

    def test_regression_thresholds_responses_and_reference_undefined(self):
        s, h, z = self.factors()
        truth = -0.4 + 2 * s + 3 * h - 4 * z
        target = 0.5 - s + 2 * h + 0.5 * z
        heat = np.arange(5)[:, None] + 1 + s[None, :] / 2
        tilt = np.broadcast_to(np.arange(-2, 3)[:, None], (5, 34)).copy()
        shifts = dict(
            heat_plus=0.4 * heat,
            heat_minus=np.zeros_like(heat),
            tilt_plus=np.zeros_like(tilt),
            tilt_minus=-0.4 * tilt,
        )
        row = replay.cell_statistics(s, h, z, truth, target, "A", shifts)
        self.assertEqual(row["paired"], 1)
        self.assertEqual(row["n_warm"], int(np.sum(s >= 0.5)))
        self.assertEqual(row["n_cold"], int(np.sum(s <= -0.5)))
        for key, value in zip(replay.SLOPES, [-1, 2, 0.5]):
            self.assertAlmostEqual(row[key], value, places=12)
        self.assertAlmostEqual(row["heat_gain"], 3 + np.mean(s) / 2)
        self.assertEqual(row["heat_unanimous"], 1)
        self.assertEqual(row["tilt_unanimous"], 0)
        for regime, mask in (("warm", s >= 0.5), ("cold", s <= -0.5)):
            self.assertAlmostEqual(row[f"bias_{regime}"], (target - truth)[mask].mean())
            self.assertAlmostEqual(row[f"heat_{regime}"], heat[:, mask].mean())
            self.assertAlmostEqual(row[f"tilt_{regime}"], 0.0)
        shifts["heat_plus"] *= -1
        negative = replay.cell_statistics(s, h, z, truth, target, "C", shifts)
        self.assertEqual(negative["heat_unanimous"], 1)
        self.assertLess(negative["heat_gain"], 0)
        observation = replay.cell_statistics(s, h, z, truth, truth, "observed")
        self.assertTrue(all(observation[field] is None for field in replay.RESPONSES + replay.CONDITIONAL))
        reference = replay.cell_statistics(s, h, z, truth, target, "Hu")
        self.assertTrue(all(reference[field] is None for field in replay.RESPONSES))
        self.assertIsNotNone(reference["bias_warm"])
        only_two_cold = np.where(s < 0.0, 0.0, s)
        only_two_cold[:2] = -0.5
        unpaired = replay.cell_statistics(only_two_cold, h, z, truth, target, "B", shifts)
        self.assertEqual(unpaired["n_cold"], 2)
        self.assertEqual(unpaired["paired"], 0)
        self.assertTrue(all(unpaired[field] is None for field in replay.CONDITIONAL))
        self.assertIsNotNone(unpaired["heat_gain"])
        singular = replay.cell_statistics(s, h, h, truth, target, "Ham")
        self.assertTrue(all(singular[field] is None for field in replay.SLOPES))

    def test_equal_cell_groups_undefined_and_strict_csv(self):
        s, h, z = self.factors()
        prediction_specs, raw_specs = replay.array_specs()
        predictions = {k: np.zeros(shape, dtype=dtype) for k, (shape, dtype) in prediction_specs.items()}
        raw = {k: np.zeros(shape, dtype=dtype) for k, (shape, dtype) in raw_specs.items()}
        for name, vec in zip(replay.PROXIES, (s, h, z)):
            raw[name][:] = vec[:, None, None]
        # A singular cell and an unpaired cell have separate missing denominators.
        raw["Z"][:, 0, 0] = h
        raw["S"][:, 1, 0] = np.abs(s)
        # Ensemble mean bias is 1, except in the unpaired cell. Five seeds differ.
        for model in replay.cells.MODELS + ("Hu",):
            predictions[model][:] = np.arange(-1, 4)[:, None, None, None]
            predictions[model][:, :, 1, 0] += 10
        for model in replay.cells.MODELS:
            raw[model + "_heat_plus"][:] = 0.4
            raw[model + "_heat_plus"][:, :, 2, 0] = 0.8
        rows, groups = replay.compute_tables(predictions, raw)
        self.assertEqual(len(rows), 6 * 264)
        self.assertEqual(len(groups), 6 * 29)
        row = groups["A", "lead", "2"]
        self.assertEqual(row["n_cells"], 12)
        self.assertEqual(row["paired_cells"], 11)
        self.assertEqual(row["paired_warm_years"], 11 * np.sum(s >= 0.5))
        self.assertEqual(row["paired_cold_years"], 11 * np.sum(s <= -0.5))
        self.assertEqual(row["b_sst_cells"], 11)
        self.assertIsNone(row["b_sst"])
        self.assertEqual(row["bias_warm_cells"], 11)
        self.assertAlmostEqual(row["bias_warm"], 1.0)
        self.assertAlmostEqual(row["heat_gain"], 13 / 12)
        self.assertAlmostEqual(row["heat_warm"], 12 / 11)
        observed = groups["observed", "lead", "2"]
        self.assertEqual(observed["heat_warm_cells"], 0)
        self.assertIsNone(observed["heat_warm"])
        self.assertIsNone(observed["bias_warm"])

        key = ("A", "lead", "2")
        keyed = {key: row}
        keys = ("model", "scope", "group")
        values = {**dict(zip(keys, key)), **{k: "" if v is None else v for k, v in row.items()}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stats.csv"

            def write():
                with path.open("w", newline="", encoding="utf-8") as out:
                    writer = csv.DictWriter(out, fieldnames=list(values))
                    writer.writeheader()
                    writer.writerow(values)

            write()
            self.assertEqual(replay.verify_table(path, keys, keyed), 1)
            values["b_sst"] = "nan"
            write()
            with self.assertRaisesRegex(ValueError, "undefined statistic must be empty"):
                replay.verify_table(path, keys, keyed)
            values["b_sst"] = ""
            values["paired_cells"] = 12
            write()
            with self.assertRaisesRegex(ValueError, "count or sign disagreement"):
                replay.verify_table(path, keys, keyed)
            values["paired_cells"] = 11
            values["heat_gain"] = 2.0
            write()
            with self.assertRaisesRegex(ValueError, "statistic mismatch"):
                replay.verify_table(path, keys, keyed)


@unittest.skipUnless(np is not None, "NumPy required")
class PhysicsReceiptTests(unittest.TestCase):
    def test_authenticated_arrays_dtype_and_receipt_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            root, repo = parent / "run", parent / "repo"
            for folder in (root / "eval", root / "probes", root / "physics", repo):
                folder.mkdir(parents=True)
            code = {}
            for name in replay.cells.CORE | replay.cells.EVAL_SOURCE | replay.PROBE_CODE:
                path = repo / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name, encoding="utf-8")
                code[name] = sha(path)
            core = {name: code[name] for name in replay.cells.CORE}
            formal = {name: code[name] for name in replay.cells.CORE | replay.cells.EVAL_SOURCE}
            protocol = dict(
                models=list(replay.cells.MODELS),
                leads=list(replay.cells.LEADS),
                seasons=list(replay.cells.SEASONS),
                seeds=list(replay.cells.SEEDS),
                params=replay.cells.PARAMS,
                months=3,
                threads=1,
                code_sha256=core,
            )
            ph = write_seal(root, "protocol", protocol)
            chosen = {model: dict(pre_epoch=1, ft_epoch=0) for model in replay.cells.MODELS}
            selection = dict(
                protocol_sha256=ph,
                primary="A",
                chosen=chosen,
                selector_sha256=formal["ocean_cell/select.py"],
            )
            sh = write_seal(root, "selection", selection)
            baseline = dict(audit_sha256="a" * 64, artifact_digests=dict(predictions_sha256="b" * 64))
            refits = {
                replay.cells.identity(task): dict(done_sha256="c" * 64, model_sha256=f"{i:064x}")
                for i, task in enumerate(replay.cells.TASKS)
            }
            frozen = dict(
                protocol_sha256=ph,
                selection_sha256=sh,
                primary="A",
                chosen=chosen,
                models=protocol["models"],
                leads=protocol["leads"],
                seasons=protocol["seasons"],
                seeds=protocol["seeds"],
                counts=dict(refit_models=3960),
                threads=1,
                code_sha256=formal,
                baseline=baseline,
                refit=refits,
            )
            fh = write_seal(root, "freeze", frozen)
            prediction_specs, raw_specs = replay.array_specs()
            predictions = root / "eval/predictions.npz"
            np.savez_compressed(
                predictions,
                **{k: np.zeros(shape, dtype=dtype) for k, (shape, dtype) in prediction_specs.items()},
            )
            summary = dict(
                version=1,
                primary="A",
                freeze_sha256=fh,
                protocol_sha256=ph,
                selection_sha256=sh,
                baseline_audit_sha256="a" * 64,
                baseline_predictions_sha256="b" * 64,
                code_sha256=formal,
                shapes={k: list(v[0]) for k, v in prediction_specs.items()},
                threads=1,
                batch_size=32,
                counts=dict(refit_models=3960, unique_windows=429, years=34, forecast_points=3960 * 34),
                predictions_sha256=sha(predictions),
            )
            summary_sha = write_json(root / "eval/summary.json", summary)
            raw_path = root / replay.OUTPUTS[0]
            arrays = {k: np.zeros(shape, dtype=dtype) for k, (shape, dtype) in raw_specs.items()}
            np.savez_compressed(raw_path, **arrays)
            for name in replay.OUTPUTS[1:]:
                (root / name).write_text(name, encoding="utf-8")
            receipt = dict(
                freeze_sha256=fh,
                summary_sha256=summary_sha,
                delta=0.2,
                max_error=1e-6,
                n_networks=3960,
                n_responses=4 * 3960 * 34,
                code={k: code[k] for k in replay.PROBE_CODE},
                outputs={k: sha(root / k) for k in replay.OUTPUTS},
            )
            write_seal(root / "probes", "receipt", receipt)
            self.assertEqual(len(replay.load_inputs(root, repo)[0]["refit"]), 3960)
            (root / replay.OUTPUTS[2]).write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                replay.load_inputs(root, repo)
            (root / replay.OUTPUTS[2]).write_text(replay.OUTPUTS[2], encoding="utf-8")
            receipt["n_responses"] -= 1
            write_seal(root / "probes", "receipt", receipt)
            with self.assertRaisesRegex(ValueError, "probe receipt differs"):
                replay.load_inputs(root, repo)
            receipt["n_responses"] += 1
            arrays["S"] = arrays["S"].astype("float32")
            np.savez_compressed(raw_path, **arrays)
            receipt["outputs"][replay.OUTPUTS[0]] = sha(raw_path)
            write_seal(root / "probes", "receipt", receipt)
            with self.assertRaisesRegex(ValueError, "invalid array S"):
                replay.load_inputs(root, repo)


if __name__ == "__main__":
    unittest.main()
