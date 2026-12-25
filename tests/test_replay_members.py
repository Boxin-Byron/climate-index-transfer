"""Unit and synthetic end-to-end tests for validation/replay_members.py.

Pure-stdlib contract tests always run with zero third-party dependencies.
Synthetic NetCDF + PyTorch CPU end-to-end tests raise unittest.SkipTest inside
setUp when numpy, scipy, or torch is unavailable. Python 3.9 compatible.
"""

import ast
from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation import replay_members as replay  # noqa: E402


def _run_main_captured(argv: Sequence[str]) -> Tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        rc = replay.main(list(argv))
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _write_score_csv(path: Path, header: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    def _fmt(v: Any) -> str:
        if v is None:
            return ""
        if isinstance(v, float):
            return repr(v)
        return str(v)

    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(list(header))
        for row in rows:
            w.writerow([_fmt(row[c]) for c in header])


def _write_all_score_csvs(scores_dir: Path, tables: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    scores_dir.mkdir(parents=True, exist_ok=True)
    _write_score_csv(scores_dir / "curves.csv", replay.CURVES_CSV_HEADER, tables["curves"])
    _write_score_csv(scores_dir / "deltas.csv", replay.DELTAS_CSV_HEADER, tables["deltas"])
    _write_score_csv(scores_dir / "members.csv", replay.MEMBERS_CSV_HEADER, tables["members"])


class TestReplayMembersContractStdlib(unittest.TestCase):
    """Pure-stdlib contract tests (always run without numpy, scipy, or torch)."""

    def test_ast_import_isolation_and_no_personal_paths(self) -> None:
        src_path = REPO_ROOT / "validation" / "replay_members.py"
        text = src_path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(src_path))

        allowed_top = {
            "argparse", "csv", "json", "math", "pathlib", "re", "sys", "typing",
        }
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], allowed_top)
            elif isinstance(node, ast.ImportFrom):
                self.assertIsNotNone(node.module)
                self.assertIn(str(node.module).split(".")[0], allowed_top)

        forbidden_roots = {"scripts", "indices", "validation", "glob"}
        repo_imports: List[Tuple[str, List[str]]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertNotIn(root, forbidden_roots)
                    self.assertNotEqual(root, "models")
            elif isinstance(node, ast.ImportFrom):
                mod = str(node.module or "")
                root = mod.split(".")[0]
                self.assertNotIn(root, forbidden_roots)
                if root == "models":
                    self.assertEqual(mod, "models.lead_controls")
                    names = [a.name for a in node.names]
                    self.assertEqual(names, ["make_model"])
                    repo_imports.append((mod, names))
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, ("glob", "rglob"))
            elif isinstance(node, ast.Name):
                self.assertNotIn(node.id, ("glob", "rglob"))

        self.assertEqual(repo_imports, [("models.lead_controls", ["make_model"])])
        for forbidden_substr in ("C:\\Users", "/home/", "/Users/", "D:\\"):
            self.assertNotIn(forbidden_substr, text)

    def test_production_21x141_splits_and_physical_month_isolation(self) -> None:
        self.assertEqual((replay.N_MEMBERS, replay.MEMBER_ROWS), (21, 141))
        self.assertEqual(replay.HELD_OUT_MEMBERS, (7, 14, 21))
        self.assertEqual((replay.TRAIN_YEARS, replay.GAP_YEARS, replay.TRAIN_MON_YEARS), (111, 3, 20))

        sp = replay.build_splits()
        self.assertEqual(sp["total_rows"], 2961)
        self.assertEqual(sp["held_out_members"], (7, 14, 21))
        self.assertEqual(
            sp["train_members"],
            (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20),
        )
        self.assertEqual(len(sp["train_members"]), 18)
        self.assertEqual(sp["gap_local_rows"], (111, 112, 113))

        self.assertEqual(sp["train"]["local_rows"], tuple(range(0, 111)))
        self.assertEqual(sp["train_mon"]["local_rows"], tuple(range(0, 20)))
        self.assertEqual(sp["time_val"]["local_rows"], tuple(range(114, 141)))
        self.assertEqual(sp["member_val"]["local_rows"], tuple(range(0, 111)))
        self.assertEqual(sp["member_late"]["local_rows"], tuple(range(114, 141)))

        self.assertEqual(sp["train"]["n_rows"], 1998)
        self.assertEqual(sp["train_mon"]["n_rows"], 360)
        self.assertEqual(sp["time_val"]["n_rows"], 486)
        self.assertEqual(sp["member_val"]["n_rows"], 333)
        self.assertEqual(sp["member_late"]["n_rows"], 81)

        # Verify non-crossing segment invariant on every global row.
        for g in ("train", "train_mon", "time_val", "member_val", "member_late"):
            mems, locs, rows_2d = sp[g]["members"], sp[g]["local_rows"], sp[g]["rows_2d"]
            for mi, m in enumerate(mems):
                for yi, lr in enumerate(locs):
                    gr = rows_2d[mi][yi]
                    self.assertEqual(gr, (m - 1) * 141 + lr)
                    self.assertEqual(gr // 141, m - 1)
                    self.assertEqual(gr % 141, lr)

        # Disjointness and train_mon subset invariant.
        self.assertTrue(set(sp["train_mon"]["rows"]).issubset(set(sp["train"]["rows"])))
        for a, b in (
            ("train", "time_val"), ("train", "member_val"), ("train", "member_late"),
            ("time_val", "member_val"), ("time_val", "member_late"), ("member_val", "member_late"),
        ):
            self.assertTrue(set(sp[a]["rows"]).isdisjoint(set(sp[b]["rows"])))

        # Physical-month isolation across all 16 (lead, month) cells.
        for lead in replay.LEADS:
            for month in replay.START_MONTHS:
                gap = replay.verify_physical_month_isolation(
                    lead, month, sp["train"]["local_rows"], sp["time_val"]["local_rows"]
                )
                self.assertEqual(gap, 45 - lead)
                self.assertGreater(gap, 0)

        # Overlap and invalid-span rejections.
        with self.assertRaises(ValueError):
            replay.verify_physical_month_isolation(22, 12, range(0, 111), range(111, 141))
        with self.assertRaises(ValueError):
            replay.verify_physical_month_isolation(22, 12, range(0, 111), range(112, 141))
        with self.assertRaises(ValueError):
            replay.verify_physical_month_isolation(3, 3, [120], [10])
        with self.assertRaises(ValueError):
            replay.verify_physical_month_isolation(3, 3, [], [114])

    def test_calendar_all_16_cells_and_invalid_rejection(self) -> None:
        self.assertEqual(replay.calendar_spec(3, 3)["input_slice"], [22, 25])
        self.assertEqual(replay.calendar_spec(3, 3)["target_months"], [3, 4, 5])
        self.assertEqual(replay.calendar_spec(22, 3)["input_slice"], [3, 6])
        self.assertEqual(replay.calendar_spec(3, 12)["input_slice"], [31, 34])
        self.assertEqual(replay.calendar_spec(3, 12)["target_months"], [12, 1, 2])
        self.assertEqual(replay.calendar_spec(22, 12)["input_slice"], [12, 15])

        for lead in replay.LEADS:
            for month in replay.START_MONTHS:
                spec = replay.calendar_spec(lead, month)
                s0, s1 = spec["input_slice"]
                self.assertEqual(s1 - s0, 3)
                self.assertGreaterEqual(s0, 0)
                self.assertLessEqual(s1, 36)
                self.assertEqual(spec["col"], month - 1)
                self.assertEqual(len(spec["target_months"]), 3)

        for bad_l, bad_m in ((1, 3), (2, 3), (10, 3), (23, 3), (24, 3), (3, 0), (3, 1), (3, 13), (True, 3)):
            with self.assertRaises(ValueError):
                replay.calendar_spec(bad_l, bad_m)  # type: ignore[arg-type]

    def test_task_encoding_decoding_cli_defaults_and_sanitize(self) -> None:
        tasks = replay.expected_tasks()
        self.assertEqual(len(tasks), 144)
        self.assertEqual(len({t.run_rel for t in tasks}), 144)

        expected_tid = 0
        for v in ("fno_tf", "drop_tf", "ham30"):
            for l in (3, 7, 15, 22):
                for m in (3, 6, 9, 12):
                    for s in (42, 43, 44):
                        tid = replay.encode_task_id(v, l, m, s)
                        self.assertEqual(tid, expected_tid)
                        dec = replay.decode_task_id(tid)
                        self.assertEqual(dec, replay.TaskSpec(tid, v, l, m, s, "%s/L%02d-M%02d-S%d" % (v, l, m, s)))
                        expected_tid += 1

        self.assertEqual(replay.decode_task_id(0).run_rel, "fno_tf/L03-M03-S42")
        self.assertEqual(replay.decode_task_id(48).run_rel, "drop_tf/L03-M03-S42")
        self.assertEqual(replay.decode_task_id(96).run_rel, "ham30/L03-M03-S42")
        self.assertEqual(replay.decode_task_id(143).run_rel, "ham30/L22-M12-S44")

        for bad_tid in (-1, 144, True, False, "0"):
            with self.assertRaises(ValueError):
                replay.decode_task_id(bad_tid)  # type: ignore[arg-type]
        for bad_args in (("cnn_tf", 3, 3, 42), ("fno_tf", 2, 3, 42), ("fno_tf", 3, 1, 42), ("fno_tf", 3, 3, 41)):
            with self.assertRaises(ValueError):
                replay.encode_task_id(*bad_args)

        args = replay.build_arg_parser().parse_args([])
        self.assertEqual(args.runs_root, Path("runs/member-v1"))
        self.assertEqual(args.data, Path("data"))
        self.assertEqual(args.scores, Path("runs/member-scores-v1"))
        self.assertEqual(args.atol, 2e-5)
        self.assertEqual(args.metric_atol, 1e-9)

        msg = replay.sanitize_message("Bad file C:\\temp\\alice\\x.pt and /opt/bob/y.nc for fno_tf/L03-M03-S42")
        self.assertNotIn("alice", msg)
        self.assertNotIn("bob", msg)
        self.assertIn("<path>", msg)
        self.assertIn("fno_tf/L03-M03-S42", msg)

    def test_pure_float64_aggregation_and_score_csv_audit(self) -> None:
        small_splits: Dict[str, Any] = {
            "train_mon": {"members": (1, 2), "n_members": 2, "n_years": 4},
            "time_val": {"members": (1, 2), "n_members": 2, "n_years": 4},
            "member_val": {"members": (7, 14), "n_members": 2, "n_years": 4},
            "member_late": {"members": (7, 14), "n_members": 2, "n_years": 4},
        }
        truth_vec = [-1.0, 1.0, -1.0, 1.0]
        orth_vec = [1.0, 1.0, -1.0, -1.0]

        cell_truth: Dict[Tuple[int, int, str], List[List[float]]] = {}
        cell_preds: Dict[Tuple[str, int, int, int, str], List[List[List[float]]]] = {}
        for l in replay.LEADS:
            for m in replay.START_MONTHS:
                for g in replay.EVAL_GROUPS:
                    cell_truth[(l, m, g)] = [list(truth_vec), list(truth_vec)]
                    for v in replay.VARIANTS:
                        for s in replay.SEEDS:
                            ep_list = []
                            for ep in replay.CHECKPOINT_EPOCHS:
                                if ep == 8:
                                    c0 = 1.0 if s == 42 else (-1.0 if s == 43 else 0.0)
                                    c1 = 0.5
                                elif ep == 24:
                                    c0 = 0.75 if s == 42 else (-0.75 if s == 43 else 0.375)
                                    c1 = 0.125
                                else:
                                    c0, c1 = 0.25, 0.25
                                p0 = [truth_vec[y] + c0 * orth_vec[y] for y in range(4)]
                                p1 = [truth_vec[y] + c1 * orth_vec[y] for y in range(4)]
                                ep_list.append([p0, p1])
                            cell_preds[(v, l, m, s, g)] = ep_list

        # Inject one constant prediction cell so r=None -> blank "" CSV handling is tested too.
        for s in replay.SEEDS:
            cell_preds[("ham30", 22, 12, s, "member_late")][5][0] = [0.25, 0.25, 0.25, 0.25]

        tables = replay.aggregate_scores(cell_truth, cell_preds, splits=small_splits)
        self.assertEqual(len(tables["deltas"]), 72)
        self.assertEqual(len(tables["curves"]), 432)
        self.assertEqual(len(tables["members"]), 3 * 6 * (2 + 2 + 2 + 2))

        c_idx = {(r["variant"], r["lead_group"], r["eval_group"], r["epoch"]): r for r in tables["curves"]}
        d_idx = {(r["variant"], r["lead_group"], r["eval_group"]): r for r in tables["deltas"]}

        # Seed-averaging FIRST gives member0 RMSE=0.0 at ep8 -> mean=(0.0+0.5)/2=0.25 (NOT 7/12!).
        self.assertAlmostEqual(c_idx[("fno_tf", "L03", "member_val", 8)]["rmse"], 0.25, places=12)
        self.assertAlmostEqual(c_idx[("fno_tf", "L03", "member_val", 24)]["rmse"], 0.125, places=12)
        d_l03 = d_idx[("fno_tf", "L03", "member_val")]
        self.assertAlmostEqual(d_l03["delta_rmse"], -0.125, places=12)
        self.assertEqual(d_l03["seed_rmse_dirs"], "-/-/0")
        self.assertEqual(d_l03["member_rmse_dirs"], "+/-")
        self.assertEqual(d_l03["n_members_rmse_up"], 1)

        # Constant prediction cell yields None r and '?' direction.
        d_const = d_idx[("ham30", "L22", "member_late")]
        self.assertIsNone(d_const["r_ep24"])
        self.assertIsNone(d_const["delta_r"])
        self.assertEqual(d_const["seed_r_dirs"], "?/?/?")
        self.assertEqual(d_const["member_r_dirs"], "?/+")

        with tempfile.TemporaryDirectory() as tmp:
            scores_dir = Path(tmp) / "scores"
            _write_all_score_csvs(scores_dir, tables)
            counts, devs = replay.audit_score_csvs(scores_dir, tables, metric_atol=1e-9)
            self.assertEqual(counts["deltas"], 72)
            self.assertEqual(counts["curves"], 432)
            self.assertLessEqual(max(devs.values()), 1e-12)

            orig_deltas = (scores_dir / "deltas.csv").read_text(encoding="utf-8")
            lines = orig_deltas.splitlines()

            # 1) Duplicate row rejected.
            (scores_dir / "deltas.csv").write_text("\n".join(lines + [lines[1]]) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                replay.audit_score_csvs(scores_dir, tables, metric_atol=1e-9)

            # 2) Missing row rejected.
            (scores_dir / "deltas.csv").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                replay.audit_score_csvs(scores_dir, tables, metric_atol=1e-9)

            # 3) Extra unexpected row rejected.
            extra_row = lines[1].replace("fno_tf,", "extra_v,", 1)
            (scores_dir / "deltas.csv").write_text("\n".join(lines + [extra_row]) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                replay.audit_score_csvs(scores_dir, tables, metric_atol=1e-9)

            # 4) Tampered delta_rmse rejected.
            with (scores_dir / "deltas.csv").open("w", encoding="utf-8", newline="") as fh:
                fh.write(orig_deltas)
            with (scores_dir / "deltas.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            dr_idx = rows[0].index("delta_rmse")
            rows[1][dr_idx] = repr(float(rows[1][dr_idx]) + 1e-4)
            with (scores_dir / "deltas.csv").open("w", encoding="utf-8", newline="") as fh:
                csv.writer(fh, lineterminator="\n").writerows(rows)
            with self.assertRaises(ValueError):
                replay.audit_score_csvs(scores_dir, tables, metric_atol=1e-9)

            # 5) "NaN" string where blank "" is expected for r=None rejected.
            with (scores_dir / "deltas.csv").open("w", encoding="utf-8", newline="") as fh:
                fh.write(orig_deltas)
            with (scores_dir / "deltas.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            r24_idx = rows[0].index("r_ep24")
            for row in rows[1:]:
                if row[r24_idx] == "":
                    row[r24_idx] = "NaN"
                    break
            with (scores_dir / "deltas.csv").open("w", encoding="utf-8", newline="") as fh:
                csv.writer(fh, lineterminator="\n").writerows(rows)
            with self.assertRaises(ValueError):
                replay.audit_score_csvs(scores_dir, tables, metric_atol=1e-9)

    def test_honest_epoch24_only_wording(self) -> None:
        doc = replay.__doc__ or ""
        self.assertIn("epoch-24", doc.lower())
        self.assertIn("not saved as weights", doc.lower())
        self.assertIn("4, 8, 12, 16, 20", doc)
        self.assertEqual(replay.SAVED_ONLY_EPOCHS, (4, 8, 12, 16, 20))


# --------------------------------------------------------------------------- Synthetic NetCDF + PyTorch E2E tests
def _write_cmip5_only_nc(data_dir: Path, n_rows: int) -> Tuple[Any, Any]:
    import numpy as np
    from scipy.io import netcdf_file

    rng = np.random.default_rng(1234)
    x_data = rng.normal(0.0, 0.5, size=(n_rows, 36, 2, 24, 72)).astype(np.float32)
    y_data = rng.normal(0.0, 0.8, size=(n_rows, 12)).astype(np.float32)
    # Ensure every member/span has strictly non-constant truth.
    for r in range(n_rows):
        y_data[r] += np.float32(0.4 * math.sin(0.9 * r + 0.3))

    with netcdf_file(str(data_dir / replay.INPUT_FILE), "w") as ds:
        ds.createDimension("t", n_rows)
        ds.createDimension("lev", 36)
        ds.createDimension("lat", 24)
        ds.createDimension("lon", 72)
        ds.createVariable("lev", "i", ("lev",))[:] = np.arange(1, 37, dtype=np.int32)
        ds.createVariable("lat", "i", ("lat",))[:] = np.arange(-55, 61, 5, dtype=np.int32)
        ds.createVariable("lon", "i", ("lon",))[:] = np.arange(0, 360, 5, dtype=np.int32)
        for ci, ch in enumerate(replay.CHANNELS):
            ds.createVariable(ch, "f", ("t", "lev", "lat", "lon"))[:] = x_data[:, :, ci]

    with netcdf_file(str(data_dir / replay.LABEL_FILE), "w") as ds:
        ds.createDimension("t", n_rows)
        ds.createDimension("lev", 12)
        ds.createDimension("lat", 1)
        ds.createDimension("lon", 1)
        ds.createVariable("lev", "i", ("lev",))[:] = np.arange(1, 13, dtype=np.int32)
        ds.createVariable("pr", "f", ("t", "lev", "lat", "lon"))[:] = y_data[:, :, None, None]

    return x_data, y_data


def _build_synthetic_fixture(base: Path) -> Tuple[Path, Path, Path]:
    import numpy as np
    import torch
    from models.lead_controls import make_model

    torch.set_num_threads(1)
    data_dir = base / "data_cmip5_only"
    runs_root = base / "runs"
    scores_dir = base / "scores"
    data_dir.mkdir()
    runs_root.mkdir()
    (runs_root / "logs").mkdir()  # Optional logs/ dir must be accepted.

    splits = replay.build_splits()
    x_all, y_all = _write_cmip5_only_nc(data_dir, splits["total_rows"])
    code_sha = {rel: ("%064x" % (i + 1)) for i, rel in enumerate(replay.CODE_FILES)}
    versions = {"python": "3.9.0", "torch": str(torch.__version__), "numpy": str(np.__version__), "scipy": "1.0"}

    cell_truth: Dict[Tuple[int, int, str], List[List[float]]] = {}
    cell_preds: Dict[Tuple[str, int, int, int, str], List[List[List[float]]]] = {}

    for task in replay.expected_tasks():
        cal = replay.calendar_spec(task.lead, task.month)
        min_gap = replay.verify_physical_month_isolation(
            task.lead, task.month, splits["train"]["local_rows"], splits["time_val"]["local_rows"]
        )
        s0, s1, col = cal["input_slice"][0], cal["input_slice"][1], cal["col"]
        rd = runs_root / task.run_rel
        rd.mkdir(parents=True, exist_ok=False)

        torch.manual_seed(1000 + task.task_id)
        model = make_model(task.variant).eval()
        torch.save(model.state_dict(), str(rd / replay.WEIGHTS_FILE))

        npz_arrays: Dict[str, Any] = {"epochs": np.asarray(replay.CHECKPOINT_EPOCHS, dtype=np.int32)}
        curves_summary: Dict[str, Any] = {"epochs": list(replay.CHECKPOINT_EPOCHS)}

        for g in replay.EVAL_GROUPS:
            n_m, n_y = splits[g]["n_members"], splits[g]["n_years"]
            rows_flat = splits[g]["rows"]
            truth_2d = y_all[rows_flat, col].reshape(n_m, n_y).astype(np.float32)
            x_g = torch.from_numpy(np.ascontiguousarray(x_all[rows_flat, s0:s1], dtype=np.float32))
            with torch.inference_mode():
                ep24_pred = model(x_g).detach().cpu().numpy().astype(np.float32).reshape(n_m, n_y)

            n_ck = len(replay.CHECKPOINT_EPOCHS)
            pred_3d = np.stack(
                [ep24_pred * np.float32(0.6 + 0.08 * i) if i < n_ck - 1 else ep24_pred for i in range(n_ck)],
                axis=0,
            ).astype(np.float32)
            npz_arrays["%s_members" % g] = np.asarray(splits[g]["members"], dtype=np.int32)
            npz_arrays["%s_local_rows" % g] = np.asarray(splits[g]["local_rows"], dtype=np.int32)
            npz_arrays["%s_rows" % g] = np.asarray(splits[g]["rows_2d"], dtype=np.int32)
            npz_arrays["%s_truth" % g] = truth_2d
            npz_arrays["%s_pred" % g] = pred_3d

            t_list, p_list = truth_2d.tolist(), pred_3d.tolist()
            rmses: List[float] = []
            rs: List[Optional[float]] = []
            for ei in range(n_ck):
                rm, rv = replay.member_equal_metrics(p_list[ei], t_list)
                rmses.append(rm)
                rs.append(rv)
            curves_summary[g] = {"rmse": rmses, "r": rs}
            cell_truth[(task.lead, task.month, g)] = t_list
            cell_preds[(task.variant, task.lead, task.month, task.seed, g)] = p_list

        np.savez(str(rd / replay.CURVES_FILE), **npz_arrays)
        losses = [0.5 / float(ep + 1) for ep in range(1, replay.EPOCHS + 1)]
        manifest = {
            "schema_version": replay.SCHEMA_VERSION,
            "status": "completed",
            "task_id": task.task_id,
            "variant": task.variant,
            "lead": task.lead,
            "month": task.month,
            "seed": task.seed,
            "source": "CMIP5",
            "input_file": replay.INPUT_FILE,
            "label_file": replay.LABEL_FILE,
            "target_months": cal["target_months"],
            "input_slice": cal["input_slice"],
            "label_kind": "3mv",
            "split": {
                "n_members": splits["n_members"],
                "member_rows": splits["member_rows"],
                "train_members": list(splits["train_members"]),
                "held_out_members": list(splits["held_out_members"]),
                "train_local_rows": [splits["train"]["local_rows"][0], splits["train"]["local_rows"][-1]],
                "gap_local_rows": list(splits["gap_local_rows"]),
                "time_val_local_rows": [splits["time_val"]["local_rows"][0], splits["time_val"]["local_rows"][-1]],
                "train_mon_local_rows": [splits["train_mon"]["local_rows"][0], splits["train_mon"]["local_rows"][-1]],
                "member_val_local_rows": [splits["member_val"]["local_rows"][0], splits["member_val"]["local_rows"][-1]],
                "member_late_local_rows": [splits["member_late"]["local_rows"][0], splits["member_late"]["local_rows"][-1]],
                "min_physical_month_gap": min_gap,
            },
            "n_train": splits["train"]["n_rows"],
            "n_eval": {g: splits[g]["n_rows"] for g in replay.EVAL_GROUPS},
            "parameters": replay.EXPECTED_PARAMS[task.variant],
            "epochs": replay.EPOCHS,
            "checkpoint_epochs": list(replay.CHECKPOINT_EPOCHS),
            "lr": replay.LR,
            "batch_size": replay.BATCH_SIZE,
            "eval_batch_size": replay.EVAL_BATCH_SIZE,
            "weight_decay": replay.WEIGHT_DECAY,
            "grad_clip": replay.GRAD_CLIP,
            "train_mse": losses,
            "final_train_mse": losses[-1],
            "curves_file": replay.CURVES_FILE,
            "curves_summary": curves_summary,
            "weights_file": replay.WEIGHTS_FILE,
            "threads": 1,
            "versions": versions,
            "elapsed_seconds": {"train": 0.2, "total": 0.3},
            "code_sha256": code_sha,
        }
        (rd / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    tables = replay.aggregate_scores(cell_truth, cell_preds, splits=splits)
    _write_all_score_csvs(scores_dir, tables)
    return data_dir, runs_root, scores_dir


class TestReplayMembersEndToEndSynthetic(unittest.TestCase):
    """CPU synthetic CMIP5-only NetCDF + PyTorch end-to-end positive and negative tests."""

    _tmp_ctx: Any = None
    _data_dir: Path = Path()
    _master_runs: Path = Path()
    _master_scores: Path = Path()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_ctx is not None:
            cls._tmp_ctx.cleanup()
            cls._tmp_ctx = None

    def _layout_patch(self) -> Any:
        return mock.patch.multiple(
            replay,
            N_MEMBERS=3,
            MEMBER_ROWS=8,
            HELD_OUT_MEMBERS=(3,),
            TRAIN_YEARS=3,
            GAP_YEARS=3,
            TRAIN_MON_YEARS=2,
            LEADS=(3, 15),
            START_MONTHS=(3, 12),
        )

    def setUp(self) -> None:
        try:
            import numpy  # noqa: F401
            from scipy.io import netcdf_file  # noqa: F401
            import torch  # noqa: F401
        except Exception as exc:
            raise unittest.SkipTest("requires numpy, scipy, and torch: %s" % exc)

        if self.__class__._tmp_ctx is None:
            self.__class__._tmp_ctx = tempfile.TemporaryDirectory()
            with self._layout_patch():
                d, r, s = _build_synthetic_fixture(Path(self.__class__._tmp_ctx.name))
            self.__class__._data_dir = d
            self.__class__._master_runs = r
            self.__class__._master_scores = s

    def _clone_and_run(self, mutate_fn: Any) -> Tuple[int, str, str]:
        with self._layout_patch(), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_copy = root / "runs"
            scores_copy = root / "scores"
            shutil.copytree(self._master_runs, runs_copy)
            shutil.copytree(self._master_scores, scores_copy)
            mutate_fn(runs_copy, scores_copy)
            return _run_main_captured([
                "--runs-root", str(runs_copy),
                "--data", str(self._data_dir),
                "--scores", str(scores_copy),
            ])

    def test_positive_full_cli_pass_cmip5_only_and_read_only(self) -> None:
        # Confirm strictly NO SODA or GODAS files exist in data_dir.
        self.assertEqual(sorted(p.name for p in self._data_dir.iterdir()), sorted([replay.INPUT_FILE, replay.LABEL_FILE]))

        before_runs = sorted(str(p.relative_to(self._master_runs)) for p in self._master_runs.rglob("*"))
        before_scores = sorted(str(p.relative_to(self._master_scores)) for p in self._master_scores.rglob("*"))

        with self._layout_patch():
            rc, out, err = _run_main_captured([
                "--runs-root", str(self._master_runs),
                "--data", str(self._data_dir),
                "--scores", str(self._master_scores),
            ])
            self.assertEqual(rc, 0, msg="stdout=%r stderr=%r" % (out, err))
            self.assertEqual(err, "")
            self.assertIn("PASS:", out)
            self.assertIn("tasks=36/36", out)
            self.assertIn("replayed_epoch=24_only", out)
            self.assertIn("saved_curves_only_epochs=4,8,12,16,20", out)
            self.assertIn("weights_replayed=36", out)
            self.assertNotIn("all_epochs_replayed", out)

            stats = replay.run_audit(self._master_runs, self._data_dir, self._master_scores)
            self.assertLessEqual(stats["max_replay"]["overall"], 2e-5)
            self.assertLessEqual(max(stats["score_devs"].values()), 1e-9)
            self.assertEqual(stats["row_counts"], {"deltas": 48, "curves": 288, "members": 72})

        after_runs = sorted(str(p.relative_to(self._master_runs)) for p in self._master_runs.rglob("*"))
        after_scores = sorted(str(p.relative_to(self._master_scores)) for p in self._master_scores.rglob("*"))
        self.assertEqual(before_runs, after_runs)
        self.assertEqual(before_scores, after_scores)

    def test_negative_epoch24_prediction_drift_caught_by_weight_replay(self) -> None:
        import numpy as np

        def _mutate(runs_root: Path, _scores: Path) -> None:
            rd = runs_root / "fno_tf" / "L03-M03-S42"
            with np.load(str(rd / replay.CURVES_FILE), allow_pickle=False) as z:
                arrs = {k: np.array(z[k], copy=True) for k in z.files}
            arrs["member_val_pred"][-1, 0, 0] += np.float32(5e-4)
            np.savez(str(rd / replay.CURVES_FILE), **arrs)
            # Update curves_summary so ONLY Epoch-24 weight replay catches the drift.
            rj = json.loads((rd / "run.json").read_text(encoding="utf-8"))
            rm, rv = replay.member_equal_metrics(arrs["member_val_pred"][-1].tolist(), arrs["member_val_truth"].tolist())
            rj["curves_summary"]["member_val"]["rmse"][-1] = rm
            rj["curves_summary"]["member_val"]["r"][-1] = rv
            (rd / "run.json").write_text(json.dumps(rj), encoding="utf-8")

        rc, _, err = self._clone_and_run(_mutate)
        self.assertEqual(rc, 1)
        self.assertIn("FAIL:", err)
        self.assertIn("replay", err.lower())

    def test_negative_missing_or_extra_run_directories(self) -> None:
        def _missing(runs_root: Path, _scores: Path) -> None:
            shutil.rmtree(runs_root / "ham30" / "L15-M12-S44")

        def _extra_run(runs_root: Path, _scores: Path) -> None:
            (runs_root / "fno_tf" / "L07-M03-S42").mkdir()

        def _extra_top(runs_root: Path, _scores: Path) -> None:
            (runs_root / "unexpected_dir").mkdir()

        for fn in (_missing, _extra_run, _extra_top):
            rc, _, err = self._clone_and_run(fn)
            self.assertEqual(rc, 1)
            self.assertIn("FAIL:", err)

    def test_negative_failed_json_present(self) -> None:
        def _mutate(runs_root: Path, _scores: Path) -> None:
            (runs_root / "drop_tf" / "L03-M03-S42" / "failed.json").write_text('{"status": "failed"}', encoding="utf-8")

        rc, _, err = self._clone_and_run(_mutate)
        self.assertEqual(rc, 1)
        self.assertIn("FAIL:", err)
        self.assertIn("failed.json", err)

    def test_negative_nonfinite_complex_fno_and_nan_ham30_weights(self) -> None:
        import torch

        def _fno_complex_nan(runs_root: Path, _scores: Path) -> None:
            wp = runs_root / "fno_tf" / "L03-M03-S42" / replay.WEIGHTS_FILE
            sd = torch.load(str(wp), map_location="cpu", weights_only=True)
            ckey = next(k for k, v in sd.items() if v.is_complex())
            t = sd[ckey].clone()
            t.reshape(-1)[0] = torch.complex(torch.tensor(0.0), torch.tensor(float("nan")))
            sd[ckey] = t
            torch.save(sd, str(wp))

        def _ham30_nan(runs_root: Path, _scores: Path) -> None:
            wp = runs_root / "ham30" / "L03-M03-S42" / replay.WEIGHTS_FILE
            sd = torch.load(str(wp), map_location="cpu", weights_only=True)
            k0 = next(iter(sd.keys()))
            t = sd[k0].clone()
            t.reshape(-1)[0] = float("nan")
            sd[k0] = t
            torch.save(sd, str(wp))

        for fn in (_fno_complex_nan, _ham30_nan):
            rc, _, err = self._clone_and_run(fn)
            self.assertEqual(rc, 1)
            self.assertIn("FAIL:", err)
            self.assertIn("non-finite", err)

    def test_negative_wrong_architecture_weight(self) -> None:
        import torch
        from models.lead_controls import make_model

        def _mutate(runs_root: Path, _scores: Path) -> None:
            wp = runs_root / "fno_tf" / "L03-M03-S42" / replay.WEIGHTS_FILE
            torch.save(make_model("ham30").state_dict(), str(wp))

        rc, _, err = self._clone_and_run(_mutate)
        self.assertEqual(rc, 1)
        self.assertIn("FAIL:", err)

    def test_negative_corrupted_truth_vs_cmip5_netcdf(self) -> None:
        import numpy as np

        def _mutate(runs_root: Path, _scores: Path) -> None:
            rd = runs_root / "drop_tf" / "L15-M12-S44"
            with np.load(str(rd / replay.CURVES_FILE), allow_pickle=False) as z:
                arrs = {k: np.array(z[k], copy=True) for k in z.files}
            arrs["member_late_truth"][0, 0] += np.float32(1e-3)
            np.savez(str(rd / replay.CURVES_FILE), **arrs)

        rc, _, err = self._clone_and_run(_mutate)
        self.assertEqual(rc, 1)
        self.assertIn("FAIL:", err)
        self.assertIn("truth", err.lower())

    def test_negative_deltas_csv_duplicate_missing_and_tampered(self) -> None:
        def _dup(_runs: Path, scores_dir: Path) -> None:
            lines = (scores_dir / "deltas.csv").read_text(encoding="utf-8").splitlines()
            (scores_dir / "deltas.csv").write_text("\n".join(lines + [lines[1]]) + "\n", encoding="utf-8")

        def _missing(_runs: Path, scores_dir: Path) -> None:
            lines = (scores_dir / "deltas.csv").read_text(encoding="utf-8").splitlines()
            (scores_dir / "deltas.csv").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

        def _tampered(_runs: Path, scores_dir: Path) -> None:
            p = scores_dir / "deltas.csv"
            with p.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            idx = rows[0].index("delta_rmse")
            rows[1][idx] = repr(float(rows[1][idx]) + 1e-4)
            with p.open("w", encoding="utf-8", newline="") as fh:
                csv.writer(fh, lineterminator="\n").writerows(rows)

        for fn in (_dup, _missing, _tampered):
            rc, _, err = self._clone_and_run(fn)
            self.assertEqual(rc, 1)
            self.assertIn("FAIL:", err)


if __name__ == "__main__":
    unittest.main()
