"""Synthetic checks for the SODA-only cell branch intervention diagnostic."""

import tempfile
from pathlib import Path
import unittest
from unittest import mock

from ocean_cell import contract as c
from validation import cell_branches as audit

try:
    import numpy as np
except ImportError:
    np = None
try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(np is not None and torch is not None, "NumPy and PyTorch required")
class HookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ocean_cell.training import configure_cpu

        configure_cpu(1)
        torch.use_deterministic_algorithms(True)

    def test_slices_preserve_month_order_groups_and_unmodified_channels(self):
        groups = 3
        years = audit.YEARS
        group = torch.arange(groups)[:, None, None, None, None, None] * 100000
        year = torch.arange(years)[None, :, None, None, None, None] * 1000
        month = torch.arange(3)[None, None, :, None, None, None] * 100
        channel = torch.arange(32)[None, None, None, :, None, None]
        original = (group + year + month + channel).expand(groups, years, 3, 32, 12, 36)
        flattened = original.reshape(groups * years * 3, 32, 12, 36)
        (shifted,) = audit.shift_inputs((flattened,), groups, [(1, 0, 16), (2, 16, 24)])
        shifted = shifted.reshape_as(original)
        source = (torch.arange(years) - audit.SHIFT) % years
        self.assertTrue(torch.equal(shifted[0], original[0]))
        self.assertTrue(torch.equal(shifted[1, :, :, :16], original[1, source, :, :16]))
        self.assertTrue(torch.equal(shifted[1, :, :, 16:], original[1, :, :, 16:]))
        self.assertTrue(torch.equal(shifted[2, :, :, :16], original[2, :, :, :16]))
        self.assertTrue(torch.equal(shifted[2, :, :, 16:24], original[2, source, :, 16:24]))
        self.assertTrue(torch.equal(shifted[2, :, :, 24:], original[2, :, :, 24:]))
        self.assertTrue(torch.equal(flattened.reshape_as(original), original))

    def test_network_single_paths_and_all_paths_roll(self):
        from ocean_cell.models import build

        torch.manual_seed(213)
        x = torch.randn(audit.YEARS, 3, 2, 24, 72)
        wet = (torch.rand(1, 2, 24, 72) > 0.3).expand(audit.YEARS, -1, -1, -1)
        for model in c.MODELS:
            with self.subTest(model=model):
                network = build(model).eval()
                with torch.no_grad():
                    original = network(x, wet).numpy()
                experiments = audit.EXPERIMENTS + (tuple(audit.PATHS),)
                actual = audit.predict_paths(network, x, wet, experiments)
                np.testing.assert_allclose(actual[0], original, rtol=0, atol=1e-5)
                np.testing.assert_allclose(actual[-1], np.roll(original, audit.SHIFT), rtol=0, atol=1e-5)

                # Independently construct each single-path intervention with an explicit source index.
                source = (torch.arange(audit.YEARS) - audit.SHIFT) % audit.YEARS
                for i, (layer, first, stop) in enumerate(audit.PATHS.values(), 1):

                    def independent_hook(module, args):
                        old = args[0].reshape(audit.YEARS, 3, 32, 12, 36)
                        new = old.clone()
                        new[:, :, first:stop] = old[source, :, first:stop]
                        return (new.reshape_as(args[0]),)

                    hook = getattr(network, layer).register_forward_pre_hook(independent_hook)
                    try:
                        with torch.no_grad():
                            expected = network(x, wet).numpy()
                    finally:
                        hook.remove()
                    np.testing.assert_allclose(actual[i], expected, rtol=0, atol=1e-5)
                self.assertFalse(network.fusion._forward_pre_hooks)
                self.assertFalse(network.patch_merge._forward_pre_hooks)

    def test_nonstatic_wet_rejected(self):
        from ocean_cell.models import build

        x = torch.zeros(audit.YEARS, 3, 2, 24, 72)
        wet = torch.ones(audit.YEARS, 2, 24, 72, dtype=torch.bool)
        wet[1, 0, 0, 0] = False
        with self.assertRaisesRegex(ValueError, "wet mask varies"):
            audit.predict_paths(build("C").eval(), x, wet)

    def test_exact_fresh_initialization_and_complex_parameter_change(self):
        from ocean_cell import models, training

        for model in c.MODELS:
            key = training.CellKey(model, 2, 1, 42)
            net = training.fresh_model(key, models.build)
            delta, norm, relative, changed, count = audit.init_branch_change(net, key)
            self.assertEqual((delta, relative, changed), (0, 0, 0))
            self.assertGreater(norm, 0)
            param = next(iter(net.branch.parameters()))
            with torch.no_grad():
                param.reshape(-1)[0] += 1
            delta, norm, relative, changed, observed_count = audit.init_branch_change(net, key)
            self.assertAlmostEqual(delta, 1, places=6)
            self.assertAlmostEqual(relative, delta / norm, places=12)
            self.assertEqual((changed, observed_count), (1, count))


@unittest.skipUnless(np is not None, "NumPy required")
class SummaryTests(unittest.TestCase):
    def test_member_average_precedes_rms_and_skill(self):
        truth = np.arange(audit.YEARS, dtype=np.float64)
        members = np.broadcast_to(truth, (5, 5, audit.YEARS)).copy()
        # Member shifts cancel for patch_raw. The raw fusion path reverses the signal.
        members[:, 1, :] += np.array([-2, -1, 0, 1, 2])[:, None]
        members[:, 2, :] = -truth
        members[:, 3, :] = 4.0
        values = audit.cell_metrics(members, truth)
        self.assertEqual(values["patch_raw"]["forecast_change_rms"], 0)
        self.assertEqual(values["fusion_raw"]["delta_rmse"], np.sqrt(np.mean((2 * truth) ** 2)))
        self.assertAlmostEqual(values["fusion_raw"]["delta_r"], -2)
        self.assertEqual(values["fusion_local"]["delta_sd_ratio"], -1)
        self.assertIsNone(values["fusion_local"]["delta_r"])
        self.assertEqual(values["fusion_special"]["delta_rmse"], 0)

    def test_bands_are_cell_equal_and_summary_size_bounded(self):
        shape = (3, 2, 22, 12, 5, 5, audit.YEARS)
        truth = np.broadcast_to(np.arange(audit.YEARS)[:, None], (audit.YEARS, 12))
        pred = np.broadcast_to(truth[:, 0], shape).copy()
        pred[:, :, :, :, :, 1, :] += np.arange(2, 24)[None, None, :, None, None, None]
        change = np.ones(shape[:5] + (len(audit.INIT_METRICS),))
        cells, bands = audit.compute_tables(pred, truth, change)
        self.assertEqual(len(cells), 3 * 2 * 22 * 12 * 4)
        self.assertEqual(len(bands), 3 * 2 * 7 * 4)
        short = next(
            row
            for row in bands
            if row["model"] == "A"
            and row["pre_epoch"] == 1
            and row["band"] == "2-6"
            and row["path"] == "patch_raw"
        )
        self.assertEqual(short["forecast_change_rms"], 4)
        self.assertEqual(short["delta_rmse"], 4)
        self.assertEqual(short["n_cells"], 60)
        self.assertEqual(short["delta_r_cells"], 60)
        self.assertIsNone(short["branch_init_rel_l2"])
        self.assertLess(len(audit.csv_payload(cells)), 2 * 1024 * 1024)
        self.assertLess(len(audit.csv_payload(bands)), 2 * 1024 * 1024)

    def test_replay_checks_every_year(self):
        reference = np.zeros(audit.YEARS)
        actual = reference.copy()
        actual[14] += 0.00005
        self.assertEqual(audit.check_replay(actual, reference), 0.00005)
        actual[14] += 0.00006
        with self.assertRaisesRegex(ValueError, "differs from signed archive"):
            audit.check_replay(actual, reference)

    def test_development_receipt_and_data_tamper_fails(self):
        task = ("C", 23, 12, 46)
        truth = np.arange(audit.YEARS, dtype=np.float32)
        protocol = dict(config=c.CONFIG)
        protocol_sha = "a" * 64
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = c.cell_dir(root, "develop", *task)
            directory.mkdir(parents=True)
            pred = np.broadcast_to(truth + 1, (6, 6, audit.YEARS)).astype(np.float64)
            errors = np.ones((6, 6), dtype=np.float64)
            np.savez(
                directory / "dev.npz",
                pred=pred,
                truth=truth,
                fit_rmse=errors,
                val_rmse=errors,
                cmip_mse=np.ones(16),
            )
            for filename in audit.replay.PRE_FILES:
                (directory / filename).write_bytes(filename.encode())
            artifacts = {p.name: c.digest(p) for p in directory.iterdir()}
            done = dict(
                model="C",
                lead=23,
                season=12,
                seed=46,
                stage="develop",
                protocol_sha256=protocol_sha,
                params=audit.replay.PARAMS["C"],
                threads=1,
                elapsed_sec=1.0,
                artifacts=artifacts,
            )
            (directory / "done.json").write_bytes(c.encode(done))
            done_sha = c.digest(directory / "done.json")
            selection = {"development": {c.key(*task): done_sha}}
            _, receipt, hashes, actual = audit.read_cell(
                root, protocol, protocol_sha, selection, task, truth
            )
            self.assertEqual(receipt, done_sha)
            self.assertEqual(hashes, artifacts)
            np.testing.assert_array_equal(actual, pred)
            with self.assertRaisesRegex(ValueError, "truth differs"):
                audit.read_cell(root, protocol, protocol_sha, selection, task, truth + 1)
            (directory / "pre04.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                audit.read_cell(root, protocol, protocol_sha, selection, task, truth)

    def test_soda_only_raw_and_decoded_identity(self):
        sources = {"source.nc": dict(size=1, sha256="a" * 64, md5="b" * 32)}
        receipt = {
            name: dict(values, size_ok=True, sha256_ok=True, md5_ok=True)
            for name, values in sources.items()
        }
        fingerprint = {"name": "SODA", "sha256": "c" * 64}
        protocol = dict(data_files=receipt, archives={"SODA": fingerprint})
        with (
            mock.patch.object(audit.replay, "verify_sources", return_value=sources) as verify,
            mock.patch("ocean.data.load_archive", return_value="soda") as load,
            mock.patch.object(audit.replay, "archive_fingerprint", return_value=fingerprint),
        ):
            result, received = audit.verified_soda(Path("fake"), protocol)
            self.assertEqual((result, received), ("soda", sources))
            verify.assert_called_once_with(Path("fake"), c.REPO, ("SODA",))
            load.assert_called_once_with(Path("fake"), "SODA")


if __name__ == "__main__":
    unittest.main()
