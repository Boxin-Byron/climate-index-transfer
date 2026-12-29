"""Synthetic origin-month re-indexing, locked-period pooling, and signed-table tests."""

import csv
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if all(importlib.util.find_spec(name) for name in ("numpy", "scipy", "torch")):
    from validation import check_rank_origin as check
    from ocean_geo.report import csv_bytes
    from ocean_rank import origin
    import numpy as np
else:
    check = None


def calendar_fixture():
    def month(value):
        year, m = divmod(value, 12)
        return f"{year:04d}-{m + 1:02d}"

    rows = []
    for split, begin, end in (("SODA_fit", 1875, 1944), ("SODA_validation", 1950, 1972)):
        for season in range(1, 13):
            for lead in range(2, 24):
                row = dict(
                    split=split,
                    season=season,
                    lead=lead,
                    members=1,
                    years=end - begin + 1,
                    samples=end - begin + 1,
                    raw_boundary_checks=2,
                    passed=1,
                    end_input_to_target_start_months=lead - 1,
                    end_input_to_target_center_months=lead,
                )
                for prefix, year in (("first", begin), ("last", end)):
                    target = 12 * year + season - 1
                    input_end = target + 1 - lead
                    for label, value in (
                        ("input_start", input_end - 2),
                        ("input_end", input_end),
                        ("target_start", target),
                        ("target_end", target + 2),
                    ):
                        row[prefix + "_" + label] = month(value)
                rows.append(row)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


@unittest.skipIf(check is None, "NumPy, SciPy and Torch required")
class OriginReview(unittest.TestCase):
    def test_all_three_periods_against_production(self):
        rng = np.random.default_rng(1945)
        months = check.calendar_months(calendar_fixture())
        self.assertEqual(months[0, 0], 12)
        self.assertEqual(months[4, 0], 4)
        self.assertEqual(months[3, 12], 3)
        rows = []
        for period, n in zip(check.PERIODS, (50, 15, 23)):
            y = rng.normal(size=(n, 12, 1))
            if n == 15:
                y[:, 1] = 0.2
            y = np.repeat(y, 22, axis=2)
            errors = rng.normal(size=(3, n, 12, 22))
            p = np.stack((y + errors, y + errors * np.where(months == 4, 0.4, 1.2), y + 0.8 * errors))
            independent = check.tables(y, p, period, months, draws=37)
            check.geo.check_table(csv_bytes(origin.tables(y, p, period, draws=37)), independent, "origin")
            rows.extend(independent)
            for row in independent:
                expected = row["n_cells"] if row["width"] == 8 or row["month"] == 4 else 0
                self.assertEqual(row["rmse_wins"], expected)
                self.assertAlmostEqual(
                    row["delta_mse"], row["delta_bias2"] + row["delta_centered"], places=10
                )
        self.assertEqual(len(rows), check.ROWS)
        self.assertTrue(any(np.isnan(row["delta_r"]) for row in rows))
        self.assertTrue(any(np.isfinite(row["delta_r"]) for row in rows))

    def test_calendar_coverage_and_bootstrap(self):
        payload = calendar_fixture()
        self.assertEqual(check.calendar_months(payload).shape, (12, 22))
        damaged = payload.replace(b"1874-12", b"1874-11", 1)
        with self.assertRaisesRegex(ValueError, "audited input/target dates differ"):
            check.calendar_months(damaged)
        for years in (15, 23, 50):
            indices = check.bootstrap_indices(years, 37)
            self.assertEqual(indices.shape, (37, years))
            self.assertTrue(np.all((indices[:, 1:3] - indices[:, :2]) % years == 1))
            self.assertEqual(indices.tolist(), check.bootstrap_indices(years, 37).tolist())

    def test_locked_learning_epochs_and_raw_truth(self):
        early = np.broadcast_to(
            1000 * np.arange(3)[:, None, None, None, None, None, None]
            + 100 * np.arange(3)[None, :, None, None, None, None, None]
            + 10 * np.arange(2)[None, None, :, None, None, None, None]
            + np.arange(5)[None, None, None, :, None, None, None],
            (3, 3, 2, 5, 65, 12, 22),
        ).astype(float)
        truth_fit = np.broadcast_to(np.arange(70)[:, None, None], (70, 12, 22)).astype(float)
        truth = np.concatenate((truth_fit[:50, :, 0], truth_fit[55:, :, 0]))
        truth_val = np.zeros((23, 12, 22))
        outer = dict(
            fit_truth=truth_fit,
            truth=truth_val,
            forecast=np.broadcast_to(
                np.arange(5)[None, None, :, None, None, None], (3, 3, 5, 23, 12, 22)
            ).astype(float),
        )
        chosen = check.learning.rank.schedule()
        first, last, val = check.period_arrays(early, truth, chosen, outer)
        self.assertEqual(first[1][1, 0, 0, 0, 0], 102)
        self.assertEqual(first[1][2, 1, 0, 0, 0], 1212)
        self.assertEqual(first[1][2, 1, 0, 0, 5], 1202)
        self.assertEqual(last[0][0, 0, 0], 55)
        np.testing.assert_equal(val[1], 2)
        bad = truth.copy()
        bad[50, 0] += 1
        with self.assertRaisesRegex(ValueError, "inner truth differs"):
            check.period_arrays(early, bad, chosen, outer)

    def test_signed_origin_and_prior_review_bindings(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ph, sh, ih, lh, rh = (letter * 64 for letter in "abcde")
            ldoc = dict(
                version=1,
                learning=lh,
                rows=check.learning.ROWS,
                max_initial_error=0.0,
                checker=check.audit.hash_file(check.REPO / "validation/check_rank_learning.py"),
                dependencies={
                    "validation/check_geo_scores.py": check.audit.hash_file(
                        check.REPO / "validation/check_geo_scores.py"
                    )
                },
            )
            lrh = check.rank.old.write_seal(root, "learning_review", ldoc)
            sdoc = dict(
                version=1,
                report=rh,
                rows=check.rank.ROWS,
                draws=10000,
                checker=check.audit.hash_file(check.REPO / "validation/check_rank_scores.py"),
                dependencies={
                    name: check.audit.hash_file(check.REPO / name) for name in check.rank.DEPENDENCIES
                },
            )
            srh = check.rank.old.write_seal(root, "score_review", sdoc)
            tickets = dict(report=rh, score_review=srh, learning=lh, learning_review=lrh)
            report = dict(inputs=dict(protocol=ph, selection=sh, inner_review=ih))
            with (
                patch.object(check.learning.rank, "attest", return_value=(ph, sh, {}, {}, {})),
                patch.object(check.learning, "review", return_value=ih),
                patch.object(check.learning, "learning", return_value=(lh, b"learning")),
                patch.object(check.rank, "read_report", return_value=(report, rh, {})),
            ):
                self.assertEqual(check.prior_reviews(root, root)[-1], tickets)
                report["inputs"]["selection"] = "f" * 64
                with self.assertRaisesRegex(ValueError, "input binding differs"):
                    check.prior_reviews(root, root)
            payload = b"synthetic origin table\n"
            path = root / "origin.csv"
            path.write_bytes(payload)
            doc = dict(
                version=1,
                **tickets,
                rows=check.ROWS,
                csv=check.audit.hash_file(path),
                code={name: check.audit.hash_file(check.REPO / name) for name in check.SOURCES},
            )
            digest = check.rank.old.write_seal(root, "origin", doc)
            self.assertEqual(check.read_origin(root, tickets), (digest, payload))
            path.write_bytes(payload + b"\n")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                check.read_origin(root, tickets)


if __name__ == "__main__":
    unittest.main()
