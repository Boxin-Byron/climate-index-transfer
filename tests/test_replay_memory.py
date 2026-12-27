"""Small independent fixtures for the Phase 1.2 replay verifier."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from validation import replay_memory as replay

try:
    import numpy as np
except ImportError:
    np = None

try:
    import torch
except ImportError:
    torch = None


class ManifestTests(unittest.TestCase):
    @unittest.skipIf(np is None, 'NumPy unavailable')
    def test_archive_receipt_matches_in_memory_coordinate_types(self):
        from ocean import train

        archive = SimpleNamespace(
            name='GODAS',
            fields=np.zeros((1, 456, 2, 24, 72), dtype=np.float32),
            labels=np.zeros((1, 36, 12), dtype=np.float32),
            wet=np.ones((1, 2, 24, 72), dtype=bool),
            lat=np.arange(-55, 65, 5, dtype=np.float32),
            lon=np.arange(0, 360, 5, dtype=np.float32),
        )
        counts = {'hindcast': 429}
        record = train.build_data_digest([archive], counts)
        replay.data_check(record, counts, ('GODAS',))
        self.assertEqual(record['archives']['GODAS']['sha256'], replay.raw_data_hash(archive))
        for name in ('lat', 'lon'):
            with self.subTest(coordinate=name):
                changed = SimpleNamespace(**vars(archive))
                setattr(changed, name, getattr(archive, name).astype(np.float64))
                wrong = train.build_data_digest([changed], counts)
                with self.assertRaisesRegex(ValueError, 'invalid array metadata'):
                    replay.data_check(wrong, counts, ('GODAS',))

    def test_duplicate_and_nonfinite_json_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'done.json'
            for value in ('{"seed": 42, "seed": 43}', '{"loss": NaN}', '{"loss": 1e999}'):
                path.write_text(value, encoding='utf-8')
                with self.assertRaises(ValueError):
                    replay.json_file(path)
            path.write_text(json.dumps({'seed': 42}), encoding='utf-8')
            self.assertEqual(replay.json_file(path), {'seed': 42})

    def test_digest_and_duplicate_table_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'summary.csv'
            path.write_text('model,epoch\nD0,2\nD0,2\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                replay.rows_by(path, ('model', 'epoch'))
            digest = replay.hash_file(path)
            path.write_text('model,epoch\nD1,4\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                replay.signed(path, digest)

    def test_rank_uses_architecture_eligibility_and_all_tie_rules(self):
        choices = {('B', 4, 'full', 72): 0.01, ('D3', 4, 'head', 0): 0.2,
                   ('D0', 2, 'head', 24): 0.2, ('D0', 2, 'full', 0): 0.2,
                   ('D1', 2, 'head', 0): 0.2, ('D2', 2, 'head', 0): 0.2}
        winner, runs = replay.ranked(choices)
        self.assertEqual(winner, ('D1', 2, 'head', 0))
        self.assertEqual(set(runs), set(replay.LABELS))
        self.assertEqual(runs['Dalt'], dict(model='D1', epoch=2, mode='full', step=0))
        self.assertEqual(runs['BR'], dict(model='B', epoch=4, mode='full', step=72))
        self.assertEqual(runs['CH'], dict(model='C', epoch=4, mode='head', step=72))


@unittest.skipIf(np is None, 'NumPy unavailable')
class NumericalTests(unittest.TestCase):
    def test_exact_origin_calendar(self):
        unique, slots = replay.calendar_indices()
        self.assertEqual((len(unique), unique[0], unique[-1]), (429, 26, 454))
        self.assertEqual(unique[slots[0, 0, 0]], 47)   # December 1983, lead 2
        self.assertEqual(unique[slots[0, 0, 21]], 26)  # March 1982, lead 23
        self.assertEqual(unique[slots[-1, -1, 0]], 454)  # November 2017
        self.assertEqual(slots.shape, (34, 12, 22))

    def test_rmse_averages_years_before_cells(self):
        truth = np.zeros((2, 2, 2))
        pred = np.array([[[0., 2.], [0., 0.]], [[0., 2.], [4., 0.]]])
        expected = [[0., 2.], [np.sqrt(8), 0.]]
        np.testing.assert_allclose(replay.development_statistics(pred, truth), expected)
        self.assertNotAlmostEqual(float(replay.development_statistics(pred, truth).mean()), float(np.sqrt(np.mean(pred ** 2))))

    def test_per_year_moments_and_coverage(self):
        years = np.arange(34, dtype=np.float64).reshape(34, 1, 1)
        truth = np.broadcast_to(years, (34, 12, 22))
        # Candidate is truth plus a fixed offset. Reference is anticorrelated.
        candidate = replay.skill_cells(truth + 0.5, truth)
        reference = replay.skill_cells(33. - truth, truth)
        np.testing.assert_allclose(candidate['r'], 1.)
        np.testing.assert_allclose(candidate['rmse'], 0.5)
        np.testing.assert_allclose(candidate['mse_bias2'], 0.25)
        np.testing.assert_allclose(candidate['mse_decomp_err'], 0., atol=1e-12)
        global_row = replay.coverage(candidate, reference, '2-23')
        self.assertTrue(global_row['coverage_met'])
        self.assertEqual(global_row['cell_wins'], 264)
        self.assertEqual(replay.coverage(candidate, reference, '8-19')['cell_total'], 144)
        self.assertEqual(replay.coverage(candidate, reference, '13-23')['lead_wins'], 11)
        self.assertFalse(replay.coverage(candidate, candidate, '2-23')['coverage_met'])
        constant = replay.skill_cells(np.zeros_like(truth), truth)
        self.assertTrue(np.isnan(constant['r']).all())
        np.testing.assert_array_equal(constant['sd_ratio'], 0.)
        no_gate = replay.coverage(constant, reference, '2-23')
        self.assertEqual(no_gate['n_cell_r_undef'], 264)
        self.assertEqual(no_gate['lead_wins'], 0)
        self.assertFalse(no_gate['coverage_met'])
        const_obs = replay.skill_cells(truth, np.full_like(truth, 0.1))
        self.assertTrue(np.isnan(const_obs['sd_ratio']).all())
        self.assertTrue(np.isnan(const_obs['nrmse']).all())
        self.assertTrue(np.isfinite(const_obs['rmse']).all())
        invalid = truth.copy()
        invalid[0, 0, 0] = np.inf
        with np.errstate(invalid='ignore'), self.assertRaises(ValueError):
            replay.skill_cells(invalid, truth)

    def test_bootstrap_replays_synchronous_annual_samples(self):
        rng = np.random.default_rng(8)
        truth = rng.normal(size=(34, 12, 22))
        ensembles = {'D0': truth + .5, 'Ham': truth + 1.5, 'Hu': truth - 1.}
        boot = replay.paired_bootstrap(ensembles, truth, 'D0', n_boot=4, seed=10)
        np.testing.assert_allclose(boot[('Ham', '8-19', 'rmse')]['bounds'], -1.)
        np.testing.assert_allclose(boot[('Hu', '13-23', 'rmse')]['bounds'], -.5)
        np.testing.assert_allclose(boot[('Ham', '2-23', 'r')]['bounds'], 0., atol=1e-13)

    def test_bootstrap_uses_defined_draws_only(self):
        truth = np.zeros((34, 12, 22), dtype=np.float64)
        truth[0] = 1.0
        ensembles = {'D0': truth.copy(), 'Ham': np.zeros_like(truth), 'Hu': -truth}
        n_boot, seed = 40, 14
        index = ((np.random.default_rng(seed).integers(0, 34, (n_boot, 12))[..., None]
                  + np.arange(3)) % 34).reshape(n_boot, 36)[:, :34]
        # Truth and Hu are both variable iff a resample contains year zero and another year.
        n_undef = int(np.count_nonzero(~np.any(index == 0, axis=1) | np.all(index == 0, axis=1)))
        self.assertGreater(n_undef, 0)
        self.assertLess(n_undef, n_boot)
        boot = replay.paired_bootstrap(ensembles, truth, 'D0', n_boot=n_boot, seed=seed)
        partial = boot[('Hu', '2-23', 'r')]
        self.assertEqual(partial['n_undef'], n_undef)
        np.testing.assert_allclose(partial['bounds'], 2.)
        absent = boot[('Ham', '2-23', 'r')]
        self.assertEqual(absent['n_undef'], n_boot)
        self.assertTrue(np.isnan(absent['bounds']).all())
        self.assertEqual(boot[('Ham', '2-23', 'rmse')]['n_undef'], 0)

    def test_development_correlation_can_be_undefined(self):
        z = np.broadcast_to(np.arange(23, dtype=float)[:, None, None], (23, 12, 22))
        pred = z.copy()
        pred[:, 0, 0] = 0.1
        result = replay.pearson(pred, z)
        self.assertTrue(np.isnan(result[0, 0]))
        self.assertAlmostEqual(result[1, 0], 1.)


@unittest.skipIf(np is None or torch is None, 'NumPy or torch unavailable')
class ForecastTests(unittest.TestCase):
    def test_scatter_uses_distinct_frames_month_and_selected_lead(self):
        class Toy(torch.nn.Module):
            def forward(self, x, month, wet):
                assert x.shape[1:] == (3, 2, 24, 72)
                assert bool(wet[:, 0, 0, 0].all())
                value = 10 * x[:, 0, 0, 0, 0] + x[:, 2, 0, 0, 0] + month
                return value[:, None] + 10000 * torch.arange(22)[None, :]

        # Populate only one location to distinguish every raw frame.
        archive = SimpleNamespace(fields=np.zeros((1, 456, 2, 24, 72), dtype=np.float32),
                                  wet=np.zeros((1, 2, 24, 72), dtype=bool))
        archive.fields[0, :, 0, 0, 0] = np.arange(456)
        archive.wet[0, 0, 0, 0] = True
        unique, slots = replay.calendar_indices()
        result = replay.raw_forecast(Toy(), archive, unique, slots, 31)
        for year, month, lead in ((1984, 1, 23), (2000, 2, 8), (2017, 12, 2)):
            origin = (year - 1980) * 12 + month - lead
            expected = 10 * (origin - 2) + origin + origin % 12 + 10000 * (lead - 2)
            self.assertEqual(result[year - 1984, month - 1, lead - 2], expected)


if __name__ == '__main__':
    unittest.main()
