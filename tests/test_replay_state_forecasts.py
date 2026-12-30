import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch
    from validation import replay_state_forecasts as replay
except ImportError:
    replay = None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipIf(replay is None, "NumPy/PyTorch unavailable")
class ForecastReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_partition_exact_fit_and_checkpoint_coverage(self):
        cells, fits, states = set(), set(), 0
        for part in range(4):
            jobs = replay.jobs_for(part)
            self.assertEqual(len(jobs), 66)
            self.assertFalse(cells & set(jobs))
            cells.update(jobs)
            for job in jobs:
                tasks = replay.fit_tasks(job)
                self.assertFalse(fits & set(tasks))
                fits.update(tasks)
                states += sum(len(replay.fit.ARMS[g]) * len(replay.PRE) for g, _ in tasks.values())
        self.assertEqual(cells, set(replay.JOBS))
        self.assertEqual(fits, replay.fit.index_keys())
        self.assertEqual(states, 58320)
        self.assertEqual(
            [replay.frozen_epoch(m, l) for m, l in (("A", 2), ("B", 2), ("C", 6), ("C", 7))], [1, 4, 4, 1]
        )
        self.assertIn("src", replay.shapes(13))
        self.assertNotIn("src", replay.shapes(14))
        with self.assertRaises(ValueError):
            replay.jobs_for(4)

    def test_member_order_and_independent_ridges(self):
        rng = np.random.default_rng(541)
        coords = rng.normal(size=(21, 130, 6))
        labels = coords[..., 0] * 0.4 + coords[..., 5] * 1.1 + np.arange(21)[:, None]
        labels[:, 88:] += 1000

        def fixture(source, ids, span, lead, season):
            (m,) = ids
            self.assertEqual(span, (11, 141))
            years = np.arange(11, 141) + m * 1000
            return SimpleNamespace(
                x=years[:, None],
                raw=years[:, None],
                relative=years[:, None],
                member=np.full(130, m, np.int64),
                coords=coords[m],
                truth=labels[m],
            )

        with patch.object(replay.reference, "fields", fixture):
            stats, cal, members = replay.source_inputs(None, 13, 1)
            _, _, omitted = replay.source_inputs(None, 14, 1)
        self.assertIsNone(omitted)
        np.testing.assert_array_equal(cal.member.reshape(6, 88)[:, 0], replay.fit.CAL)
        np.testing.assert_array_equal(cal.truth.reshape(6, 88), labels[list(replay.fit.CAL), :88])
        np.testing.assert_array_equal(members.member, np.repeat(np.arange(21), 115))
        np.testing.assert_array_equal(members.truth.reshape(21, 115), labels[:, np.r_[0:88, 103:130]])
        for group, (ids, (_, end)) in replay.fit.RUNS.items():
            x = coords[list(ids), : end - 11].reshape(-1, 6)
            y = labels[list(ids), : end - 11].reshape(-1)
            expected = replay.reference.ridge(x, y)
            np.testing.assert_allclose(stats[group]["theta"], expected, atol=1e-11, rtol=0)
            np.testing.assert_allclose(
                stats[group]["reference"], [y.mean(), replay.anchor(x, expected).std()]
            )

    def samples(self, n):
        wet = np.ones((1, 2, 24, 72), dtype=bool)
        wet[0, 0, 11, 37] = False
        wet[0, 1, 12, 26:34] = False
        source = SimpleNamespace(wet=wet, lat=np.arange(-55, 65, 5), lon=np.arange(0, 360, 5))
        rng = np.random.default_rng(42)
        x = rng.normal(size=(n, 3, 2, 24, 72)).astype(np.float32) * wet[:, None]
        background = rng.normal(size=(n, 2, 24, 72)).astype(np.float32) * wet
        member = np.zeros(n, dtype=np.int64)
        coords, raw, relative = replay.reference.project(x, background, source, member)
        return source, SimpleNamespace(
            x=x,
            background=background,
            member=member,
            coords=coords,
            raw=raw,
            relative=relative,
            truth=np.zeros(n),
        )

    def test_signed_thermal_and_paired_exchange_fields(self):
        source, data = self.samples(38)
        # The new late-period signal lies outside the equatorial physical modes.
        data.x[15:, :, 1, 1, 5] += 4
        data.coords, data.raw, data.relative = replay.reference.project(
            data.x, data.background, source, data.member
        )
        recent = replay.subset(data, slice(-23, None), (*replay.SAMPLE_FIELDS, "background"))
        thermal = replay.thermal_inputs(source, recent)
        for i, side in enumerate(thermal):
            for (h, d), changed in zip(replay.CORNERS, side):
                expected = np.zeros((23, 6))
                expected[:, 1] = 0.2 * h
                expected[:, 2 if i == 0 else 5] = 0.2 * d
                np.testing.assert_allclose(changed.coords - recent.coords, expected, atol=1e-7, rtol=0)
                np.testing.assert_array_equal(changed.x[:, :, 0], recent.x[:, :, 0])
                np.testing.assert_array_equal(changed.x[..., ~source.wet[0]], recent.x[..., ~source.wet[0]])
                np.testing.assert_allclose(changed.raw, recent.raw, atol=1e-6, rtol=0)
                np.testing.assert_allclose(changed.relative, recent.relative, atol=1e-6, rtol=0)
        current, paired = replay.exchange_inputs(source, data)
        delta = data.raw[15:].mean((0, 1), dtype=np.float64) - data.raw[:15].mean((0, 1), dtype=np.float64)
        self.assertGreater(delta[1, 1, 5], 3.5)
        np.testing.assert_allclose(current.x[0, 0] - data.x[0, 0], delta, atol=1e-6, rtol=0)
        np.testing.assert_allclose(current.x[-1, -1] - data.x[-1, -1], -delta, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(current.x, paired.x)
        self.assertGreater(np.max(np.abs(current.relative - data.relative)), 3.5)
        np.testing.assert_allclose(paired.relative, data.relative, atol=1e-6, rtol=0)

    def test_mixed_response_and_absolute_anchor(self):
        source, data = self.samples(79)
        fields = (*replay.SAMPLE_FIELDS, "background")
        corners = replay.thermal_inputs(source, replay.subset(data, slice(-23, None), fields))
        exchanges = replay.exchange_inputs(source, replay.subset(data, slice(-38, None), fields))
        combined = replay.merge_samples(
            [v for side in corners for v in side] + exchanges, ("x", "coords", "raw", "relative", "member")
        )
        mixed = SimpleNamespace(main=data, interventions=combined)
        theta = np.arange(1, 8, dtype=float) / 3
        net = SimpleNamespace(gate=torch.tensor([0.8]))

        def bare(_net, arm, sample, _geom):
            x = sample.raw if arm in ("U", "UG") else sample.relative if arm in ("V", "VG") else sample.x
            base = 0.1 * x[:, :, 0, 0, 1].astype(float).sum(axis=1) ** 2
            heat = np.tanh(sample.coords[:, 1])
            zero = np.zeros(len(base))
            direct = float(net.gate[0]) * heat * sample.coords[:, 5] if arm.endswith("G") else zero
            spatial = heat * x[:, 1, 0, 4, 5] if arm.endswith("G") else zero
            return np.stack((base, direct, spatial))

        with patch.object(replay, "components", bare):
            for arm in replay.ARMS:
                baseline = replay.full_prediction(net, arm, data, None, theta)
                corners, exchange, alpha = replay.diagnostics(net, arm, mixed, None, theta, baseline)
                self.assertEqual(corners.shape, (2, 4, 23))
                self.assertEqual(exchange.shape, (2, 38))
                self.assertEqual(alpha, float(net.gate[0]) if arm.endswith("G") else 0)
                if arm != "R":
                    np.testing.assert_allclose(
                        baseline,
                        bare(net, arm, data, None).sum(0) + replay.anchor(data.coords, theta),
                        atol=1e-12,
                        rtol=0,
                    )
                if arm in ("V", "VG"):
                    np.testing.assert_allclose(exchange[1], baseline[-38:], atol=2e-6, rtol=0)

    def test_read_result_checks_receipt_arrays_and_controls(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "outputs" / "L03" / "S02"
            folder.mkdir(parents=True)
            control = {"design": "fixture"}
            data = {k: np.zeros(v, dtype=np.float64) for k, v in replay.shapes(3).items()}
            data["reference"][1] = 1

            def write(data):
                np.savez(folder / "pred.npz", **data)
                doc = dict(version=1, id="L03/S02", control=control, pred=digest(folder / "pred.npz"))
                import json

                (folder / "done.json").write_text(json.dumps(doc), encoding="utf-8")
                return {"L03/S02": digest(folder / "done.json")}

            index = write(data)
            found = replay.read_result(root, control, index, 3, 2)
            self.assertEqual(replay.compare(found, data), 0)
            with self.assertRaises(ValueError):
                replay.read_result(root, {"design": "changed"}, index, 3, 2)
            with (folder / "pred.npz").open("ab") as file:
                file.write(b"tamper")
            with self.assertRaises(ValueError):
                replay.read_result(root, control, index, 3, 2)
            data["components"][0, 0, 0, 0, 1, 0] = 1e-8
            with self.assertRaisesRegex(ValueError, "gate"):
                replay.read_result(root, control, write(data), 3, 2)
            data["components"].fill(0)
            data["exchange"][0, 4, 0, 1, 0] = 2e-5
            with self.assertRaisesRegex(ValueError, "paired"):
                replay.read_result(root, control, write(data), 3, 2)

    def test_duplicate_state_evidence_is_rejected(self):
        first = dict(fits={"main/A": dict(states=[["i", "a", "b"]])}, max_abs=1e-7)
        second = dict(fits={"main/B": dict(states=[["i", "c", "d"]])}, max_abs=2e-7)
        report, found = replay.summarize({"one": first, "two": second})
        self.assertEqual(report, dict(cells=2, states=2, max_abs=2e-7))
        self.assertEqual(found, {"main/A", "main/B"})
        second["fits"]["main/B"]["states"][0][2] = "b"
        with self.assertRaisesRegex(ValueError, "duplicate"):
            replay.summarize({"one": first, "two": second})


if __name__ == "__main__":
    unittest.main()
