"""Unit tests for validation/audit_horizon_stats.py.

Pure-stdlib tests always run (AST import isolation, CSV split/join, run.json
schema, sanitized CLI error output). NumPy-dependent tests are skipped via
unittest.SkipTest when numpy is unavailable. Uses synthetic data only.
"""

import ast
import copy
import csv
import hashlib
import io
import json
import math
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = REPO_ROOT / "validation" / "audit_horizon_stats.py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation import audit_horizon_stats as mod

try:
    import numpy as _np_mod
    HAS_NUMPY = True
except ImportError:
    _np_mod = None
    HAS_NUMPY = False

_FORBIDDEN_IMPORTS = {
    "score_horizon", "train_horizon", "horizon_data", "horizon", "recharge",
    "scripts", "models", "indices", "validation", "replication",
}
_STDLIB_TOP_ALLOWED = {
    "argparse", "csv", "hashlib", "json", "math", "pathlib", "re", "sys", "typing",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_valid_run_json(
    variant: str,
    seed: int,
    weight_hashes: Mapping[str, str],
    output_hashes: Mapping[str, str],
    code_hashes: Mapping[str, str],
    params: int = 12345,
) -> Dict[str, Any]:
    is_distill = variant in mod.DISTILL_VARIANTS
    is_phys = variant in mod.PHYSICS_VARIANTS
    lams = {
        st: mod.expected_lambda_schedule(variant, st, mod.PRE_EPOCHS if st == "pre" else mod.FT_EPOCHS)
        for st in ("pre", "dev", "post")
    }
    epoch_losses: Dict[str, List[Dict[str, Any]]] = {}
    for st in ("pre", "dev", "post"):
        epoch_losses[st] = [
            {
                "epoch": i + 1,
                "lambda": float(lam),
                "loss": 0.4 - 0.005 * i,
                "obs_mse": 0.35 - 0.004 * i,
                "distill_mse": (0.25 - 0.002 * i) if is_distill else None,
            }
            for i, lam in enumerate(lams[st])
        ]
    samples: Dict[str, Any] = dict(mod.EXP_SAMPLES_COMMON)
    for k, val in mod.EXP_PHYS_MONTHS.items():
        samples[k] = val if is_phys else None

    return {
        "schema_version": mod.SCHEMA_VERSION,
        "status": "completed",
        "variant": variant,
        "seed": seed,
        "smoke": False,
        "distill_mode": variant if is_distill else None,
        "parameters": params,
        "model_flags": dict(mod.VARIANT_FLAGS[variant]),
        "hyperparams": {
            **mod.EXP_HYPER_INTS,
            **mod.EXP_HYPER_FLOATS,
            "deterministic": True,
            "lambda_schedule": lams,
            "splits": copy.deepcopy(mod.EXP_SPLITS),
        },
        "samples": samples,
        "epoch_losses": epoch_losses,
        "elapsed_seconds": {k: 1.5 for k in mod.ELAPSED_KEYS},
        "weights": dict(mod.EXP_WEIGHTS),
        "outputs": dict(mod.EXP_OUTPUTS),
        "sha256": {
            "code": dict(code_hashes),
            "weights": dict(weight_hashes),
            "outputs": dict(output_hashes),
        },
        "save_before_eval_proof": {
            "weights_saved_before_eval": True,
            "weights_saved_at_monotonic": 100.0,
            "dev_eval_started_at_monotonic": 101.0,
            "godas_opened": True,
            "godas_opened_at_monotonic": 102.0,
            "pre_eval_weight_sha256": dict(weight_hashes),
            "post_eval_weight_sha256": dict(weight_hashes),
            "weights_unchanged_after_eval": True,
        },
    }


def _default_hashes() -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    w_sha = {fn: _sha256_bytes(fn.encode("utf-8")) for fn in mod.EXP_WEIGHTS.values()}
    o_sha = {fn: _sha256_bytes(fn.encode("utf-8")) for fn in mod.EXP_OUTPUTS.values()}
    c_sha = {fn: _sha256_bytes(fn.encode("utf-8")) for fn in mod.REQUIRED_CODE_FILES}
    return w_sha, o_sha, c_sha


class TestAuditHorizonStdlib(unittest.TestCase):
    """Pure-stdlib tests (must pass even when numpy is not installed)."""

    def test_ast_import_isolation_and_algorithm_independence(self) -> None:
        src = AUDIT_SCRIPT.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(AUDIT_SCRIPT))

        # Top-level imports must be strictly stdlib.
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(top, _STDLIB_TOP_ALLOWED, f"Disallowed top-level import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                top = (node.module or "").split(".")[0]
                self.assertIn(top, _STDLIB_TOP_ALLOWED, f"Disallowed top-level from-import: {node.module}")

        # No import anywhere may reference repository modules or score_horizon.
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    self.assertTrue(parts.isdisjoint(_FORBIDDEN_IMPORTS), f"Forbidden import: {alias.name}")
                    top = alias.name.split(".")[0]
                    self.assertIn(top, _STDLIB_TOP_ALLOWED | {"numpy"})
            elif isinstance(node, ast.ImportFrom):
                parts = set((node.module or "").split("."))
                names = {a.name for a in node.names}
                self.assertTrue(parts.isdisjoint(_FORBIDDEN_IMPORTS), f"Forbidden from-import: {node.module}")
                self.assertTrue(names.isdisjoint(_FORBIDDEN_IMPORTS), f"Forbidden imported name: {names}")

        # Independent algorithm: no bincount moment-matrix or W_loyo shortcuts.
        self.assertNotIn("bincount", src)
        self.assertNotIn("w_loyo", src.lower())

    def test_validate_run_json_physics_vs_non_physics(self) -> None:
        w_sha, o_sha, c_sha = _default_hashes()
        for variant in mod.VARIANTS:
            info = _make_valid_run_json(variant, 42, w_sha, o_sha, c_sha)
            mod.validate_run_json(info, variant, 42)

        # Non-physics variant with integer *_phys_months must be rejected (train_horizon writes None).
        bad_non_phys = _make_valid_run_json("both", 42, w_sha, o_sha, c_sha)
        bad_non_phys["samples"]["cmip_phys_months"] = 1716
        with self.assertRaises(mod.AuditError) as ctx:
            mod.validate_run_json(bad_non_phys, "both", 42)
        self.assertEqual(ctx.exception.code, "RUN_SCHEMA")

        # Shrink is distill but non-physics: *_phys_months must be None.
        bad_shrink = _make_valid_run_json("shrink", 42, w_sha, o_sha, c_sha)
        bad_shrink["samples"]["soda_dev_phys_months"] = 912
        with self.assertRaises(mod.AuditError):
            mod.validate_run_json(bad_shrink, "shrink", 42)

        # Physics variant with None *_phys_months must be rejected.
        bad_phys = _make_valid_run_json("xro", 42, w_sha, o_sha, c_sha)
        bad_phys["samples"]["soda_post_phys_months"] = None
        with self.assertRaises(mod.AuditError):
            mod.validate_run_json(bad_phys, "xro", 42)

    def test_validate_run_json_rejections(self) -> None:
        w_sha, o_sha, c_sha = _default_hashes()
        base = _make_valid_run_json("xro", 43, w_sha, o_sha, c_sha)

        # Bad model_flags
        bad = copy.deepcopy(base)
        bad["model_flags"]["local"] = False
        with self.assertRaises(mod.AuditError):
            mod.validate_run_json(bad, "xro", 43)

        # Non-monotonic save_before_eval_proof timestamps
        bad = copy.deepcopy(base)
        bad["save_before_eval_proof"]["godas_opened_at_monotonic"] = 99.0
        with self.assertRaises(mod.AuditError):
            mod.validate_run_json(bad, "xro", 43)

        # Weight hash changed after eval
        bad = copy.deepcopy(base)
        bad["save_before_eval_proof"]["post_eval_weight_sha256"]["post.pt"] = "0" * 64
        with self.assertRaises(mod.AuditError):
            mod.validate_run_json(bad, "xro", 43)

        # Smoke flag True
        bad = copy.deepcopy(base)
        bad["smoke"] = True
        with self.assertRaises(mod.AuditError):
            mod.validate_run_json(bad, "xro", 43)

        # Bad lambda schedule
        bad = copy.deepcopy(base)
        bad["hyperparams"]["lambda_schedule"]["pre"][0] = 0.25
        with self.assertRaises(mod.AuditError):
            mod.validate_run_json(bad, "xro", 43)

        # Missing distill_mse key in non-distill variant must be rejected
        bad_non_dist = _make_valid_run_json("both", 42, w_sha, o_sha, c_sha)
        del bad_non_dist["epoch_losses"]["pre"][0]["distill_mse"]
        with self.assertRaises(mod.AuditError) as ctx:
            mod.validate_run_json(bad_non_dist, "both", 42)
        self.assertEqual(ctx.exception.code, "RUN_SCHEMA")

    def test_runs_listing_allows_smoke_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for v in mod.VARIANTS:
                for s in mod.SEEDS:
                    (root / v / f"S{s}").mkdir(parents=True)
            (root / "smoke").mkdir()
            (root / "logs").mkdir()
            mod.check_runs_listing(root)

            # Extra unexpected directory fails.
            (root / "extra_variant").mkdir()
            with self.assertRaises(mod.AuditError) as ctx:
                mod.check_runs_listing(root)
            self.assertEqual(ctx.exception.code, "RUNS_LISTING")

    def test_csv_split_and_join_loader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td)
            (sdir / "audit.json").write_text("{}", encoding="utf-8")
            for stem, hdr in mod.TABLE_HEADERS.items():
                line1 = ",".join(hdr) + "\n"
                row_vals = ",".join(["x"] * len(hdr)) + "\n"
                (sdir / f"{stem}.csv").write_text(line1 + row_vals, encoding="utf-8")

            # Single-file discovery and load
            resolved = mod.discover_score_csvs(sdir)
            self.assertEqual(len(resolved["godas_cells"]), 1)
            rows, meta = mod.load_csv_table(resolved["godas_cells"], mod.CELLS_HEADER, "godas_cells")
            self.assertEqual(len(rows), 1)
            self.assertEqual(meta["godas_cells.csv"]["rows"], 1)

            # Multi-part split discovery and load
            (sdir / "godas_cells.csv").unlink()
            hdr_line = ",".join(mod.CELLS_HEADER) + "\n"
            r1 = ",".join(["a"] * len(mod.CELLS_HEADER)) + "\n"
            r2 = ",".join(["b"] * len(mod.CELLS_HEADER)) + "\n"
            (sdir / "godas_cells_part1.csv").write_text(hdr_line + r1, encoding="utf-8")
            (sdir / "godas_cells_part2.csv").write_text(hdr_line + r2, encoding="utf-8")
            resolved_split = mod.discover_score_csvs(sdir)
            self.assertEqual([p.name for p in resolved_split["godas_cells"]], ["godas_cells_part1.csv", "godas_cells_part2.csv"])
            rows_split, meta_split = mod.load_csv_table(resolved_split["godas_cells"], mod.CELLS_HEADER, "godas_cells")
            self.assertEqual(len(rows_split), 2)
            self.assertEqual(rows_split[0][0], "a")
            self.assertEqual(rows_split[1][0], "b")
            self.assertEqual(set(meta_split.keys()), {"godas_cells_part1.csv", "godas_cells_part2.csv"})

            # Reject mixed single + split
            (sdir / "godas_cells.csv").write_text(hdr_line + r1, encoding="utf-8")
            with self.assertRaises(mod.AuditError) as ctx:
                mod.discover_score_csvs(sdir)
            self.assertEqual(ctx.exception.code, "CSV_SPLIT_CONFLICT")
            (sdir / "godas_cells.csv").unlink()

            # Reject part gap (part1 + part3 without part2)
            (sdir / "godas_cells_part2.csv").unlink()
            (sdir / "godas_cells_part3.csv").write_text(hdr_line + r2, encoding="utf-8")
            with self.assertRaises(mod.AuditError) as ctx:
                mod.discover_score_csvs(sdir)
            self.assertEqual(ctx.exception.code, "CSV_PART_GAP")

            # Reject unexpected extra file
            (sdir / "godas_cells_part3.csv").unlink()
            (sdir / "godas_cells_part2.csv").write_text(hdr_line + r2, encoding="utf-8")
            (sdir / "unexpected.csv").write_text("a\n1\n", encoding="utf-8")
            with self.assertRaises(mod.AuditError) as ctx:
                mod.discover_score_csvs(sdir)
            self.assertEqual(ctx.exception.code, "EXTRA_SCORE_FILES")

    def test_cli_sanitized_errors_no_path_leak(self) -> None:
        # Unknown flag containing a fake sensitive path
        out_buf, err_buf = io.StringIO(), io.StringIO()
        secret_token = "UniqueSecretUserPath98765"
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            rc = mod.main(["--bogus-flag", f"/{secret_token}/private_file.npz"])
        self.assertEqual(rc, 2)
        self.assertEqual(out_buf.getvalue(), "")
        err_text = err_buf.getvalue()
        self.assertNotIn(secret_token, err_text)
        self.assertNotIn("private_file.npz", err_text)
        payload = json.loads(err_text)
        self.assertEqual(payload["status"], "FAIL")
        self.assertEqual(payload["code"], "CLI_ERROR")

        # Missing directories must not leak directory paths or filenames
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / f"{secret_token}_missing_runs"
            out_buf2, err_buf2 = io.StringIO(), io.StringIO()
            with redirect_stdout(out_buf2), redirect_stderr(err_buf2):
                rc2 = mod.main([
                    "--runs-root", str(missing),
                    "--grid", str(Path(td) / "secret_grid.npz"),
                    "--scores", str(Path(td) / "secret_scores"),
                ])
            self.assertNotEqual(rc2, 0)
            combined = out_buf2.getvalue() + err_buf2.getvalue()
            self.assertNotIn(secret_token, combined)
            self.assertNotIn(td, combined)
            self.assertNotIn("secret_grid.npz", combined)
            payload2 = json.loads(err_buf2.getvalue())
            self.assertEqual(payload2["status"], "FAIL")


# ------------------------------------ synthetic full-contract helper (numpy) ---
def _fmt_csv_val(v: Any) -> str:
    if isinstance(v, (str, int)):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return repr(0.0 if v == 0.0 else v)
    raise TypeError(f"Unexpected value type: {type(v)}")


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> Dict[str, Any]:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(list(header))
    for r in rows:
        w.writerow([_fmt_csv_val(v) for v in r])
    raw = buf.getvalue().encode("utf-8")
    path.write_bytes(raw)
    return {"rows": len(rows), "bytes": len(raw), "sha256": _sha256_bytes(raw)}


def _build_synthetic_fixture(
    base_dir: Path,
    draws: int = 40,
    seed: int = mod.DEFAULT_SEED,
    constant_blind_cell: bool = False,
) -> Tuple[Path, Path, Path]:
    """Generate a complete synthetic 27-run + grid.npz + 8-CSV + audit.json fixture."""
    np = _np_mod
    rng = np.random.RandomState(20260101)
    runs_root = base_dir / "runs"
    grid_path = base_dir / "grid.npz"
    scores_dir = base_dir / "scores"
    runs_root.mkdir(parents=True)
    scores_dir.mkdir(parents=True)

    # Synthetic float32 truth arrays (distinct non-zero variance in every cell)
    soda_truth_f32 = (rng.normal(0.0, 0.9, size=(mod.N_LEADS, mod.N_SEASONS, mod.N_SODA_YEARS))
                      + np.linspace(-0.2, 0.2, mod.N_SODA_YEARS)[None, None, :]).astype(np.float32)
    grid_truth_full_f32 = (rng.normal(0.0, 1.0, size=(23, mod.N_SEASONS, mod.N_GODAS_YEARS))
                           + np.linspace(-0.3, 0.3, mod.N_GODAS_YEARS)[None, None, :]).astype(np.float32)
    godas_truth_f32 = grid_truth_full_f32[1:].copy()

    # Historical baselines in grid.npz (23, 12, 34)
    grid_arrays = {"truth": grid_truth_full_f32}
    for key, scale in (("pre", 0.55), ("post", 0.45), ("ham", 0.40), ("persistence", 0.70)):
        grid_arrays[key] = (grid_truth_full_f32 * 0.75 + rng.normal(0.0, scale, size=grid_truth_full_f32.shape)).astype(np.float32)
    np.savez(str(grid_path), **grid_arrays)

    _, _, code_hashes = _default_hashes()
    params_by_var = {v: 10000 + 100 * i for i, v in enumerate(mod.VARIANTS)}

    g_seeds: Dict[Tuple[str, str], Any] = {}
    s_seeds: Dict[Tuple[str, str], Any] = {}
    fp_items: List[Tuple[str, str, str, str, str]] = []

    for vi, v in enumerate(mod.VARIANTS):
        g_pre_list, g_post_list, s_pre_list, s_dev_list = [], [], [], []
        skill = 0.50 + 0.04 * vi
        for si, sd in enumerate(mod.SEEDS):
            rdir = runs_root / v / f"S{sd}"
            rdir.mkdir(parents=True)

            w_hashes: Dict[str, str] = {}
            for fn in mod.EXP_WEIGHTS.values():
                raw = f"weights:{v}:{sd}:{fn}".encode("utf-8")
                (rdir / fn).write_bytes(raw)
                w_hashes[fn] = _sha256_bytes(raw)

            s_pre = (soda_truth_f32 * skill + rng.normal(0.0, 0.5, size=soda_truth_f32.shape)).astype(np.float32)
            s_dev = (soda_truth_f32 * (skill + 0.05) + rng.normal(0.0, 0.42, size=soda_truth_f32.shape)).astype(np.float32)
            g_pre = (godas_truth_f32 * skill + rng.normal(0.0, 0.5, size=godas_truth_f32.shape)).astype(np.float32)
            g_post = (godas_truth_f32 * (skill + 0.06) + rng.normal(0.0, 0.40, size=godas_truth_f32.shape)).astype(np.float32)

            if constant_blind_cell and v == "blind":
                # Constant across all 34 GODAS years at cell (L=2, M=1/JFM) in every seed.
                g_post[0, 0, :] = np.float32(0.25)

            dev_p, god_p = rdir / "dev.npz", rdir / "godas.npz"
            np.savez(str(dev_p), truth=soda_truth_f32, pre=s_pre, dev=s_dev)
            np.savez(str(god_p), truth=godas_truth_f32, pre=g_pre, post=g_post)
            o_hashes = {
                "dev.npz": _sha256_bytes(dev_p.read_bytes()),
                "godas.npz": _sha256_bytes(god_p.read_bytes()),
            }
            rj_payload = _make_valid_run_json(v, sd, w_hashes, o_hashes, code_hashes, params=params_by_var[v])
            rj_bytes = (json.dumps(rj_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
            (rdir / "run.json").write_bytes(rj_bytes)
            fp_items.append((v, f"S{sd}", _sha256_bytes(rj_bytes), o_hashes["dev.npz"], o_hashes["godas.npz"]))

            g_pre_list.append(g_pre.astype(np.float64))
            g_post_list.append(g_post.astype(np.float64))
            s_pre_list.append(s_pre.astype(np.float64))
            s_dev_list.append(s_dev.astype(np.float64))

        g_seeds[(v, "pre")] = np.stack(g_pre_list, axis=0)
        g_seeds[(v, "post")] = np.stack(g_post_list, axis=0)
        s_seeds[(v, "pre")] = np.stack(s_pre_list, axis=0)
        s_seeds[(v, "dev")] = np.stack(s_dev_list, axis=0)

    # Compute expected tables and write CSVs + audit.json
    g_truth = godas_truth_f32.astype(np.float64)
    s_truth = soda_truth_f32.astype(np.float64)
    g_ens = {k: arr.mean(axis=0) for k, arr in g_seeds.items()}
    for (name, st), gk in ((("old", "post"), "post"), (("old_pre", "pre"), "pre"), (("ham", "ref"), "ham"), (("persistence", "ref"), "persistence")):
        g_ens[(name, st)] = grid_arrays[gk][1:].astype(np.float64)
    s_ens = {k: arr.mean(axis=0) for k, arr in s_seeds.items()}

    g_met = {k: mod.compute_cell_metrics(g_ens[k], g_truth)[0] for k in mod.GODAS_METHODS}
    s_met = {k: mod.compute_cell_metrics(s_ens[k], s_truth)[0] for k in mod.SODA_METHODS}
    g_smet = {k: mod.compute_cell_metrics(arr, np.broadcast_to(g_truth[None, ...], arr.shape))[0] for k, arr in g_seeds.items()}
    s_smet = {k: mod.compute_cell_metrics(arr, np.broadcast_to(s_truth[None, ...], arr.shape))[0] for k, arr in s_seeds.items()}

    g_c, g_l, g_b, g_mb, g_ml = mod._build_expected_summaries("godas", mod.N_GODAS_YEARS, mod.GODAS_METHODS, ("pre", "post"), g_met, g_smet)
    s_c, s_l, s_b, s_mb, s_ml = mod._build_expected_summaries("soda", mod.N_SODA_YEARS, mod.SODA_METHODS, ("pre", "dev"), s_met, s_smet)
    p_map, pair_map = mod._build_expected_primary_and_paired(
        {"truth": g_truth, "ens": g_ens, "seeds": g_seeds},
        {"truth": s_truth, "ens": s_ens, "seeds": s_seeds},
        g_met, s_met, g_smet, s_smet, draws=draws, seed=seed, chunk=10,
    )

    def _to_rows(mapping: Mapping[Any, Mapping[str, Any]], header: Sequence[str]) -> List[List[Any]]:
        return [[row[col] for col in header] for row in mapping.values()]

    csv_meta: Dict[str, Dict[str, Any]] = {}
    table_payloads = (
        ("godas_cells.csv", mod.CELLS_HEADER, _to_rows(g_c, mod.CELLS_HEADER)),
        ("soda_cells.csv", mod.CELLS_HEADER, _to_rows(s_c, mod.CELLS_HEADER)),
        ("leads.csv", mod.LEADS_HEADER, _to_rows({**g_l, **s_l}, mod.LEADS_HEADER)),
        ("bands.csv", mod.BANDS_HEADER, _to_rows({**g_b, **s_b}, mod.BANDS_HEADER)),
        ("member_bands.csv", mod.MEMBER_BANDS_HEADER, _to_rows({**g_mb, **s_mb}, mod.MEMBER_BANDS_HEADER)),
        ("member_leads.csv", mod.MEMBER_LEADS_HEADER, _to_rows({**g_ml, **s_ml}, mod.MEMBER_LEADS_HEADER)),
        ("primary.csv", mod.PRIMARY_HEADER, _to_rows(p_map, mod.PRIMARY_HEADER)),
        ("paired.csv", mod.PAIRED_HEADER, _to_rows(pair_map, mod.PAIRED_HEADER)),
    )
    for fname, hdr, rows in table_payloads:
        csv_meta[fname] = _write_csv(scores_dir / fname, hdr, rows)

    fp = hashlib.sha256()
    for item in sorted(fp_items):
        fp.update(("\0".join(item) + "\n").encode("utf-8"))

    audit_obj = {
        "schema_version": mod.SCHEMA_VERSION,
        "n_variants": len(mod.VARIANTS),
        "n_seeds": len(mod.SEEDS),
        "n_runs": len(mod.VARIANTS) * len(mod.SEEDS),
        "variants": list(mod.VARIANTS),
        "seeds": list(mod.SEEDS),
        "parameters_by_variant": params_by_var,
        "code_sha256": code_hashes,
        "input_fingerprint": fp.hexdigest(),
        "grid_sha256": _sha256_bytes(grid_path.read_bytes()),
        "max_soda_truth_dev": 0.0,
        "max_godas_truth_dev": 0.0,
        "max_godas_vs_grid_dev": 0.0,
        "truth_tol": mod.TRUTH_TOL,
        "n_godas_years": mod.N_GODAS_YEARS,
        "godas_year_range": [mod.GODAS_FIRST_YEAR, mod.GODAS_FIRST_YEAR + mod.N_GODAS_YEARS - 1],
        "n_soda_years": mod.N_SODA_YEARS,
        "soda_year_range": [mod.SODA_FIRST_YEAR, mod.SODA_FIRST_YEAR + mod.N_SODA_YEARS - 1],
        "csv_files": csv_meta,
        "undefined_r_cells": {
            "godas": {f"{m}:{st}": int(np.isnan(g_met[(m, st)]["r"]).sum()) for m, st in mod.GODAS_METHODS},
            "soda": {f"{m}:{st}": int(np.isnan(s_met[(m, st)]["r"]).sum()) for m, st in mod.SODA_METHODS},
        },
        "undefined_r_seed_cells": {
            "godas": {f"{v}:{st}": int(np.isnan(g_smet[(v, st)]["r"]).sum()) for v in mod.VARIANTS for st in ("pre", "post")},
            "soda": {f"{v}:{st}": int(np.isnan(s_smet[(v, st)]["r"]).sum()) for v in mod.VARIANTS for st in ("pre", "dev")},
        },
        "bootstrap": {
            "generator": "numpy.random.RandomState([seed, block_years])",
            "seed": seed,
            "draws": draws,
            "primary_blocks": list(mod.PRIMARY_BLOCKS),
            "paired_block": mod.PAIRED_BLOCK,
        },
    }
    (scores_dir / "audit.json").write_text(json.dumps(audit_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return runs_root, grid_path, scores_dir


def _tamper_csv_cell(
    scores_dir: Path,
    filename: str,
    col_name: str,
    transform: Any,
    row_filter: Optional[Any] = None,
    update_audit_meta: bool = True,
) -> None:
    csv_path = scores_dir / filename
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    rows = list(csv.reader(lines))
    hdr = rows[0]
    ci = hdr.index(col_name)
    changed = False
    for r in rows[1:]:
        if row_filter is None or row_filter(hdr, r):
            r[ci] = transform(r[ci])
            changed = True
            break
    if not changed:
        raise RuntimeError(f"No matching row found to tamper in {filename}")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerows(rows)
    raw = buf.getvalue().encode("utf-8")
    csv_path.write_bytes(raw)
    if update_audit_meta:
        audit_p = scores_dir / "audit.json"
        audit_obj = json.loads(audit_p.read_text(encoding="utf-8"))
        audit_obj["csv_files"][filename] = {
            "rows": len(rows) - 1,
            "bytes": len(raw),
            "sha256": _sha256_bytes(raw),
        }
        audit_p.write_text(json.dumps(audit_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class TestAuditHorizonNumpy(unittest.TestCase):
    """NumPy-dependent algorithm and full-contract audit tests."""

    _tmp_ctx: Any = None
    _runs_root: Path = Path()
    _grid_path: Path = Path()
    _scores_dir: Path = Path()
    _draws: int = 40

    @classmethod
    def setUpClass(cls) -> None:
        if not HAS_NUMPY:
            raise unittest.SkipTest("numpy is not available")
        cls._tmp_ctx = tempfile.TemporaryDirectory()
        cls._runs_root, cls._grid_path, cls._scores_dir = _build_synthetic_fixture(
            Path(cls._tmp_ctx.name), draws=cls._draws, seed=mod.DEFAULT_SEED, constant_blind_cell=False,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_ctx is not None:
            cls._tmp_ctx.cleanup()

    def test_metrics_against_pure_python_and_zero_var_cases(self) -> None:
        np = _np_mod
        truth = np.array([
            [1.0, -0.5, 0.8, 1.4, -1.1, 0.2, 0.9, -0.7],
            [-0.4, 0.6, 1.2, -0.9, 0.3, 1.1, -0.8, 0.5],
        ], dtype=np.float64)
        pred = np.array([
            [0.9, -0.3, 0.5, 1.1, -0.8, 0.1, 0.7, -0.4],
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],  # constant prediction -> NaN r
        ], dtype=np.float64)

        met, max_resid = mod.compute_cell_metrics(pred, truth)
        self.assertLessEqual(max_resid, 1e-12)

        # Cell 0: compare against brute-force pure Python
        ps, ts = [float(x) for x in pred[0]], [float(x) for x in truth[0]]
        n = len(ts)
        bias = sum(a - b for a, b in zip(ps, ts)) / n
        mse = sum((a - b) ** 2 for a, b in zip(ps, ts)) / n
        rmse = math.sqrt(mse)
        mae = sum(abs(a - b) for a, b in zip(ps, ts)) / n
        mp, mt = sum(ps) / n, sum(ts) / n
        vp = sum((a - mp) ** 2 for a in ps) / n
        vt = sum((b - mt) ** 2 for b in ts) / n
        sp, st = math.sqrt(vp), math.sqrt(vt)
        cov = sum((a - mp) * (b - mt) for a, b in zip(ps, ts)) / n
        r_val = cov / (sp * st)
        exp0 = {
            "r": r_val, "rmse": rmse, "bias": bias, "mae": mae, "sd_ratio": sp / st,
            "obs_sd": st, "pred_sd": sp, "murphy_bias": bias ** 2,
            "murphy_scale": (sp - r_val * st) ** 2, "murphy_unexplained": vt * (1.0 - r_val * r_val),
        }
        for k, v in exp0.items():
            self.assertAlmostEqual(float(met[k][0]), v, places=12)
        self.assertAlmostEqual(
            float(met["murphy_bias"][0] + met["murphy_scale"][0] + met["murphy_unexplained"][0]),
            float(met["rmse"][0] ** 2),
            places=12,
        )

        # Cell 1: constant prediction yields NaN for r, murphy_scale, murphy_unexplained; finite otherwise
        for col in mod.NAN_METRIC_COLS:
            self.assertTrue(math.isnan(float(met[col][1])))
        for col in mod.METRIC_COLS:
            if col not in mod.NAN_METRIC_COLS:
                self.assertTrue(math.isfinite(float(met[col][1])))

        # 1D array input also works cleanly
        met1d, resid1d = mod.compute_cell_metrics(pred[0], truth[0])
        self.assertLessEqual(resid1d, 1e-12)
        self.assertAlmostEqual(float(met1d["rmse"]), rmse, places=12)

        # Zero-variance truth must raise AuditError
        const_truth = np.full_like(truth, 0.3)
        with self.assertRaises(mod.AuditError) as ctx:
            mod.compute_cell_metrics(pred, const_truth)
        self.assertEqual(ctx.exception.code, "ZERO_VAR_TRUTH")

    def test_loyo_and_bootstrap_against_bruteforce_loops(self) -> None:
        np = _np_mod
        rng = np.random.RandomState(77)
        n_l, n_s, n_y = 4, 3, 7
        truth = rng.normal(0.0, 1.0, size=(n_l, n_s, n_y))
        pred = truth * 0.6 + rng.normal(0.0, 0.4, size=(n_l, n_s, n_y))
        bands = (("all", slice(0, 4)), ("tail", slice(2, 4)))

        # LOYO vs pure-Python loop
        loyo = mod.loyo_band_rmse_direct({"m": pred}, truth, bands)
        for bn, sl in bands:
            for y in range(n_y):
                yrs = [k for k in range(n_y) if k != y]
                cell_vals = [
                    math.sqrt(sum((float(pred[l, s, k]) - float(truth[l, s, k])) ** 2 for k in yrs) / len(yrs))
                    for l in range(sl.start, sl.stop) for s in range(n_s)
                ]
                self.assertAlmostEqual(float(loyo["m"][bn][y]), sum(cell_vals) / len(cell_vals), places=12)

        # Circular block bootstrap vs pure-Python loop + chunk invariance
        idx = mod.circular_block_indices(n_y, block=3, draws=9, seed=12345)
        self.assertEqual(idx.shape, (9, n_y))
        for d in range(9):
            for j in range(1, n_y):
                if j % 3 != 0:
                    self.assertEqual(int((idx[d, j] - idx[d, j - 1]) % n_y), 1)

        r_c4, m_c4 = mod.bootstrap_band_stats_direct({"m": pred}, truth, idx, bands, chunk=4, need_r=True)
        r_c9, m_c9 = mod.bootstrap_band_stats_direct({"m": pred}, truth, idx, bands, chunk=9, need_r=True)
        for bn, sl in bands:
            self.assertLessEqual(float(np.max(np.abs(m_c4["m"][bn] - m_c9["m"][bn]))), 1e-14)
            self.assertLessEqual(float(np.max(np.abs(r_c4["m"][bn] - r_c9["m"][bn]))), 1e-14)
            for d in range(9):
                yrs = [int(k) for k in idx[d]]
                rmses, rs = [], []
                for l in range(sl.start, sl.stop):
                    for s in range(n_s):
                        ps = [float(pred[l, s, k]) for k in yrs]
                        ts = [float(truth[l, s, k]) for k in yrs]
                        rmses.append(math.sqrt(sum((a - b) ** 2 for a, b in zip(ps, ts)) / n_y))
                        mp, mt = sum(ps) / n_y, sum(ts) / n_y
                        dp = [a - mp for a in ps]
                        dt = [b - mt for b in ts]
                        sp = math.sqrt(sum(x * x for x in dp) / n_y)
                        st = math.sqrt(sum(x * x for x in dt) / n_y)
                        cov = sum(a * b for a, b in zip(dp, dt)) / n_y
                        rs.append(cov / (sp * st))
                self.assertAlmostEqual(float(m_c4["m"][bn][d]), sum(rmses) / len(rmses), places=12)
                self.assertAlmostEqual(float(r_c4["m"][bn][d]), sum(rs) / len(rs), places=12)

        # Constant prediction in bootstrap produces NaN r without crashing
        const_pred = np.full_like(pred, 0.25)
        r_const, m_const = mod.bootstrap_band_stats_direct({"c": const_pred}, truth, idx, bands, chunk=3, need_r=True)
        self.assertTrue(bool(np.isnan(r_const["c"]["all"]).all()))
        self.assertTrue(bool(np.isfinite(m_const["c"]["all"]).all()))

        # Zero-variance truth in bootstrap resample raises AuditError
        bad_idx = np.zeros((2, n_y), dtype=np.intp)
        with self.assertRaises(mod.AuditError) as ctx:
            mod.bootstrap_band_stats_direct({"m": pred}, truth, bad_idx, bands, chunk=2, need_r=True)
        self.assertEqual(ctx.exception.code, "ZERO_VAR_BOOT_TRUTH")

    def test_full_end_to_end_pass_and_cli_zero_leak(self) -> None:
        summary = mod.audit_scores(
            self._runs_root, self._grid_path, self._scores_dir,
            draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
        )
        self.assertEqual(summary["status"], "PASS")
        self.assertEqual(summary["runs_verified"], 27)
        self.assertEqual(summary["tables_verified"], 8)
        self.assertEqual(summary["total_rows_verified"], 17794)
        self.assertEqual(summary["table_rows_verified"]["godas_cells"], 5808)
        self.assertEqual(summary["table_rows_verified"]["soda_cells"], 4752)
        self.assertEqual(summary["table_rows_verified"]["leads"], 880)
        self.assertEqual(summary["table_rows_verified"]["bands"], 3120)
        self.assertEqual(summary["table_rows_verified"]["member_bands"], 648)
        self.assertEqual(summary["table_rows_verified"]["member_leads"], 2376)
        self.assertEqual(summary["table_rows_verified"]["primary"], 12)
        self.assertEqual(summary["table_rows_verified"]["paired"], 198)
        self.assertLessEqual(summary["max_murphy_identity_residual"], 1e-12)
        for diff in summary["max_abs_diff"].values():
            self.assertLessEqual(diff, 1e-12)

        # CLI execution returns 0 and emits zero-leakage JSON summary
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            rc = mod.main([
                "--runs-root", str(self._runs_root),
                "--grid", str(self._grid_path),
                "--scores", str(self._scores_dir),
                "--draws", str(self._draws),
                "--chunk", "13",
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(err_buf.getvalue(), "")
        out_text = out_buf.getvalue()
        self.assertNotIn(str(self._runs_root), out_text)
        self.assertNotIn(str(self._grid_path), out_text)
        self.assertNotIn(str(self._scores_dir), out_text)
        self.assertNotIn(".csv", out_text)
        self.assertNotIn(".json", out_text)
        self.assertNotIn(".npz", out_text)
        parsed = json.loads(out_text)
        self.assertEqual(parsed["status"], "PASS")
        self.assertEqual(parsed["runs_verified"], 27)

    def test_split_csv_pass_and_constant_prediction_nan_pass(self) -> None:
        # 1. Multi-part split CSV PASS test
        with tempfile.TemporaryDirectory() as td:
            sc_copy = Path(td) / "scores"
            shutil.copytree(self._scores_dir, sc_copy)
            orig = sc_copy / "godas_cells.csv"
            lines = orig.read_text(encoding="utf-8").splitlines()
            hdr, data = lines[0], lines[1:]
            mid = len(data) // 2
            p1_raw = ("\n".join([hdr] + data[:mid]) + "\n").encode("utf-8")
            p2_raw = ("\n".join([hdr] + data[mid:]) + "\n").encode("utf-8")
            orig.unlink()
            (sc_copy / "godas_cells_part1.csv").write_bytes(p1_raw)
            (sc_copy / "godas_cells_part2.csv").write_bytes(p2_raw)
            audit_p = sc_copy / "audit.json"
            audit_obj = json.loads(audit_p.read_text(encoding="utf-8"))
            del audit_obj["csv_files"]["godas_cells.csv"]
            audit_obj["csv_files"]["godas_cells_part1.csv"] = {
                "rows": mid, "bytes": len(p1_raw), "sha256": _sha256_bytes(p1_raw),
            }
            audit_obj["csv_files"]["godas_cells_part2.csv"] = {
                "rows": len(data) - mid, "bytes": len(p2_raw), "sha256": _sha256_bytes(p2_raw),
            }
            audit_p.write_text(json.dumps(audit_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            summary = mod.audit_scores(
                self._runs_root, self._grid_path, sc_copy, draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
            )
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["table_rows_verified"]["godas_cells"], 5808)

        # 2. Constant-prediction NaN-r edge case PASS test
        with tempfile.TemporaryDirectory() as td:
            rr, gp, sc = _build_synthetic_fixture(
                Path(td), draws=25, seed=mod.DEFAULT_SEED, constant_blind_cell=True,
            )
            audit_obj = json.loads((sc / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit_obj["undefined_r_cells"]["godas"]["blind:post"], 1)
            self.assertEqual(audit_obj["undefined_r_seed_cells"]["godas"]["blind:post"], 3)
            summary = mod.audit_scores(rr, gp, sc, draws=25, seed=mod.DEFAULT_SEED, chunk=10)
            self.assertEqual(summary["status"], "PASS")

    def test_tamper_summary_tables(self) -> None:
        cases = (
            ("godas_cells.csv", "rmse"),
            ("leads.csv", "r"),
            ("bands.csv", "murphy_scale"),
            ("member_bands.csv", "bias"),
            ("member_leads.csv", "mae"),
        )
        for fname, col in cases:
            with self.subTest(table=fname, col=col):
                with tempfile.TemporaryDirectory() as td:
                    sc = Path(td) / "scores"
                    shutil.copytree(self._scores_dir, sc)
                    _tamper_csv_cell(sc, fname, col, lambda s: repr(float(s) + 1e-4))
                    with self.assertRaises(mod.AuditError) as ctx:
                        mod.audit_scores(
                            self._runs_root, self._grid_path, sc, draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
                        )
                    self.assertEqual(ctx.exception.code, "CSV_VALUE_MISMATCH")

    def test_tamper_primary_and_paired_tables(self) -> None:
        godas_row = lambda hdr, r: r[hdr.index("dataset")] == "godas"
        primary_cases = (
            ("sim_half_width", lambda s: repr(float(s) + 1e-3), "CSV_VALUE_MISMATCH"),
            ("sim_low", lambda s: repr(float(s) - 1e-3), "CSV_VALUE_MISMATCH"),
            ("loyo_min", lambda s: repr(float(s) + 1e-3), "CSV_VALUE_MISMATCH"),
            ("loyo_min_year", lambda s: str(int(s) + 1 if int(s) < 2017 else int(s) - 1), "CSV_INT_MISMATCH"),
            ("seed42_delta", lambda s: repr(float(s) + 1e-3), "CSV_VALUE_MISMATCH"),
        )
        for col, fn, exp_code in primary_cases:
            with self.subTest(table="primary.csv", col=col):
                with tempfile.TemporaryDirectory() as td:
                    sc = Path(td) / "scores"
                    shutil.copytree(self._scores_dir, sc)
                    _tamper_csv_cell(sc, "primary.csv", col, fn, row_filter=godas_row)
                    with self.assertRaises(mod.AuditError) as ctx:
                        mod.audit_scores(
                            self._runs_root, self._grid_path, sc, draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
                        )
                    self.assertEqual(ctx.exception.code, exp_code)

        for col in ("delta_rmse", "rmse_low", "r_low", "loyo_rmse_min"):
            with self.subTest(table="paired.csv", col=col):
                with tempfile.TemporaryDirectory() as td:
                    sc = Path(td) / "scores"
                    shutil.copytree(self._scores_dir, sc)
                    _tamper_csv_cell(sc, "paired.csv", col, lambda s: repr(float(s) + 1e-3))
                    with self.assertRaises(mod.AuditError) as ctx:
                        mod.audit_scores(
                            self._runs_root, self._grid_path, sc, draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
                        )
                    self.assertEqual(ctx.exception.code, "CSV_VALUE_MISMATCH")

    def test_independent_spot_check_primary_and_paired_fixture(self) -> None:
        """Independently verify primary.csv & paired.csv math without calling mod's table builders."""
        np = _np_mod

        def _load_variant_seeds(variant: str, fname: str, key: str) -> Any:
            arrs = []
            for sd in mod.SEEDS:
                with np.load(str(self._runs_root / variant / f"S{sd}" / fname), allow_pickle=False) as z:
                    arrs.append(np.asarray(z[key], dtype=np.float64))
            return np.stack(arrs, axis=0)

        with np.load(str(self._grid_path), allow_pickle=False) as z:
            g_truth = np.asarray(z["truth"][1:], dtype=np.float64)
            old_post = np.asarray(z["post"][1:], dtype=np.float64)
            ham_ref = np.asarray(z["ham"][1:], dtype=np.float64)
        with np.load(str(self._runs_root / "xro" / "S42" / "dev.npz"), allow_pickle=False) as z:
            s_truth = np.asarray(z["truth"], dtype=np.float64)

        xro_post_s = _load_variant_seeds("xro", "godas.npz", "post")
        both_post_s = _load_variant_seeds("both", "godas.npz", "post")
        xro_dev_s = _load_variant_seeds("xro", "dev.npz", "dev")
        both_dev_s = _load_variant_seeds("both", "dev.npz", "dev")
        xro_post_ens, both_post_ens = xro_post_s.mean(axis=0), both_post_s.mean(axis=0)
        xro_dev_ens, both_dev_ens = xro_dev_s.mean(axis=0), both_dev_s.mean(axis=0)

        def _band13_23_rmse(pred_arr: Any, truth_arr: Any, yrs: Sequence[int]) -> float:
            diff = np.take(pred_arr[11:22], yrs, axis=2) - np.take(truth_arr[11:22], yrs, axis=2)
            return float(np.sqrt((diff * diff).mean(axis=2)).mean())

        with (self._scores_dir / "primary.csv").open("r", encoding="utf-8", newline="") as fh:
            prim_rows = {
                (r["dataset"], r["a"], r["a_stage"], r["b"], r["b_stage"], int(r["block_years"])): r
                for r in csv.DictReader(fh)
            }
        with (self._scores_dir / "paired.csv").open("r", encoding="utf-8", newline="") as fh:
            pair_rows = {
                (r["dataset"], r["band"], r["a"], r["a_stage"], r["b"], r["b_stage"]): r
                for r in csv.DictReader(fh)
            }

        # Synchronized block-3 circular bootstrap draws for GODAS (34y) and SODA (23y)
        def _raw_block_draws(n_yr: int, blk: int) -> Any:
            rng = np.random.RandomState([mod.DEFAULT_SEED, blk])
            n_blk = (n_yr + blk - 1) // blk
            starts = rng.randint(0, n_yr, size=(self._draws, n_blk))
            return ((starts[:, :, None] + np.arange(blk)[None, None, :]) % n_yr).reshape(self._draws, n_blk * blk)[:, :n_yr]

        g_yrs_all = list(range(mod.N_GODAS_YEARS))
        s_yrs_all = list(range(mod.N_SODA_YEARS))
        g_idx3 = _raw_block_draws(mod.N_GODAS_YEARS, 3)
        s_idx3 = _raw_block_draws(mod.N_SODA_YEARS, 3)

        g_specs = (
            ("old", "post", old_post, None),
            ("ham", "ref", ham_ref, None),
            ("both", "post", both_post_ens, both_post_s),
        )
        pt3 = [
            _band13_23_rmse(xro_post_ens, g_truth, g_yrs_all) - _band13_23_rmse(b_ens, g_truth, g_yrs_all)
            for _, _, b_ens, _ in g_specs
        ]
        bt3 = np.empty((self._draws, 3), dtype=np.float64)
        for d in range(self._draws):
            yrs = [int(k) for k in g_idx3[d]]
            rx = _band13_23_rmse(xro_post_ens, g_truth, yrs)
            for j, (_, _, b_ens, _) in enumerate(g_specs):
                bt3[d, j] = rx - _band13_23_rmse(b_ens, g_truth, yrs)
        exp_sim_hw = float(np.percentile([max(abs(bt3[d, j] - pt3[j]) for j in range(3)) for d in range(self._draws)], 95.0))

        for j, (b_name, b_st, b_ens, b_seeds) in enumerate(g_specs):
            row = prim_rows[("godas", "xro", "post", b_name, b_st, 3)]
            self.assertAlmostEqual(float(row["delta"]), pt3[j], places=12)
            ci_lo, ci_hi = (float(x) for x in np.percentile(bt3[:, j], [2.5, 97.5]))
            self.assertAlmostEqual(float(row["ci_low"]), ci_lo, places=12)
            self.assertAlmostEqual(float(row["ci_high"]), ci_hi, places=12)
            self.assertAlmostEqual(float(row["sim_half_width"]), exp_sim_hw, places=12)
            self.assertAlmostEqual(float(row["sim_low"]), pt3[j] - exp_sim_hw, places=12)
            self.assertAlmostEqual(float(row["sim_high"]), pt3[j] + exp_sim_hw, places=12)

            # LOYO check (1984 + idx)
            loyo_d = [
                _band13_23_rmse(xro_post_ens, g_truth, [y for y in g_yrs_all if y != excl])
                - _band13_23_rmse(b_ens, g_truth, [y for y in g_yrs_all if y != excl])
                for excl in g_yrs_all
            ]
            imin = min(range(len(loyo_d)), key=lambda i: loyo_d[i])
            imax = max(range(len(loyo_d)), key=lambda i: loyo_d[i])
            self.assertAlmostEqual(float(row["loyo_min"]), loyo_d[imin], places=12)
            self.assertEqual(int(row["loyo_min_year"]), mod.GODAS_FIRST_YEAR + imin)
            self.assertAlmostEqual(float(row["loyo_max"]), loyo_d[imax], places=12)
            self.assertEqual(int(row["loyo_max_year"]), mod.GODAS_FIRST_YEAR + imax)

            # Per-seed deltas: matched seed for xro-both, archived ensemble for xro-old and xro-ham
            for si, col in enumerate(("seed42_delta", "seed43_delta", "seed44_delta")):
                ra = _band13_23_rmse(xro_post_s[si], g_truth, g_yrs_all)
                rb = _band13_23_rmse(b_seeds[si] if b_seeds is not None else b_ens, g_truth, g_yrs_all)
                self.assertAlmostEqual(float(row[col]), ra - rb, places=12)

            # Spot-check matching paired.csv GODAS band 13-23 row
            prow = pair_rows[("godas", "13-23", "xro", "post", b_name, b_st)]
            self.assertAlmostEqual(float(prow["delta_rmse"]), pt3[j], places=12)
            self.assertAlmostEqual(float(prow["rmse_low"]), ci_lo, places=12)
            self.assertAlmostEqual(float(prow["rmse_high"]), ci_hi, places=12)
            self.assertAlmostEqual(float(prow["loyo_rmse_min"]), loyo_d[imin], places=12)
            self.assertAlmostEqual(float(prow["loyo_rmse_max"]), loyo_d[imax], places=12)

        # SODA primary & paired spot check (sim_* must be blank; LOYO years 1950 + idx; matched seeds)
        s_row = prim_rows[("soda", "xro", "dev", "both", "dev", 3)]
        s_pt = _band13_23_rmse(xro_dev_ens, s_truth, s_yrs_all) - _band13_23_rmse(both_dev_ens, s_truth, s_yrs_all)
        self.assertAlmostEqual(float(s_row["delta"]), s_pt, places=12)
        self.assertEqual(s_row["sim_half_width"], "")
        self.assertEqual(s_row["sim_low"], "")
        self.assertEqual(s_row["sim_high"], "")
        s_bt = [
            _band13_23_rmse(xro_dev_ens, s_truth, [int(k) for k in s_idx3[d]])
            - _band13_23_rmse(both_dev_ens, s_truth, [int(k) for k in s_idx3[d]])
            for d in range(self._draws)
        ]
        s_lo, s_hi = (float(x) for x in np.percentile(s_bt, [2.5, 97.5]))
        self.assertAlmostEqual(float(s_row["ci_low"]), s_lo, places=12)
        self.assertAlmostEqual(float(s_row["ci_high"]), s_hi, places=12)
        s_loyo = [
            _band13_23_rmse(xro_dev_ens, s_truth, [y for y in s_yrs_all if y != excl])
            - _band13_23_rmse(both_dev_ens, s_truth, [y for y in s_yrs_all if y != excl])
            for excl in s_yrs_all
        ]
        s_imin = min(range(len(s_loyo)), key=lambda i: s_loyo[i])
        s_imax = max(range(len(s_loyo)), key=lambda i: s_loyo[i])
        self.assertAlmostEqual(float(s_row["loyo_min"]), s_loyo[s_imin], places=12)
        self.assertEqual(int(s_row["loyo_min_year"]), mod.SODA_FIRST_YEAR + s_imin)
        self.assertAlmostEqual(float(s_row["loyo_max"]), s_loyo[s_imax], places=12)
        self.assertEqual(int(s_row["loyo_max_year"]), mod.SODA_FIRST_YEAR + s_imax)
        for si, col in enumerate(("seed42_delta", "seed43_delta", "seed44_delta")):
            ra = _band13_23_rmse(xro_dev_s[si], s_truth, s_yrs_all)
            rb = _band13_23_rmse(both_dev_s[si], s_truth, s_yrs_all)
            self.assertAlmostEqual(float(s_row[col]), ra - rb, places=12)
        s_prow = pair_rows[("soda", "13-23", "xro", "dev", "both", "dev")]
        self.assertAlmostEqual(float(s_prow["loyo_rmse_min"]), s_loyo[s_imin], places=12)
        self.assertAlmostEqual(float(s_prow["loyo_rmse_max"]), s_loyo[s_imax], places=12)

    def test_swapped_seed_and_shifted_bootstrap_corruption(self) -> None:
        np = _np_mod

        # 1a. Swap raw S42 & S43 godas.npz post arrays (updating run.json sha256 so hashes pass,
        # ensemble mean stays invariant, yet member tables / per-seed deltas must catch it).
        with tempfile.TemporaryDirectory() as td:
            rr = Path(td) / "runs"
            shutil.copytree(self._runs_root, rr)
            p42, p43 = rr / "xro" / "S42" / "godas.npz", rr / "xro" / "S43" / "godas.npz"
            with np.load(str(p42), allow_pickle=False) as z42:
                a42 = {k: z42[k].copy() for k in z42.files}
            with np.load(str(p43), allow_pickle=False) as z43:
                a43 = {k: z43[k].copy() for k in z43.files}
            a42["post"], a43["post"] = a43["post"], a42["post"]
            np.savez(str(p42), **a42)
            np.savez(str(p43), **a43)
            for sd, npz_p in ((42, p42), (43, p43)):
                rj_p = rr / "xro" / f"S{sd}" / "run.json"
                rj = json.loads(rj_p.read_text(encoding="utf-8"))
                rj["sha256"]["outputs"]["godas.npz"] = _sha256_bytes(npz_p.read_bytes())
                rj_p.write_text(json.dumps(rj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaises(mod.AuditError) as ctx:
                mod.audit_scores(
                    rr, self._grid_path, self._scores_dir, draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
                )
            self.assertEqual(ctx.exception.code, "CSV_VALUE_MISMATCH")

        # 1b. Swap seed42_delta and seed43_delta directly in primary.csv
        with tempfile.TemporaryDirectory() as td:
            sc = Path(td) / "scores"
            shutil.copytree(self._scores_dir, sc)
            csv_p = sc / "primary.csv"
            rows = list(csv.reader(csv_p.read_text(encoding="utf-8").splitlines()))
            hdr = rows[0]
            i42, i43 = hdr.index("seed42_delta"), hdr.index("seed43_delta")
            rows[1][i42], rows[1][i43] = rows[1][i43], rows[1][i42]
            buf = io.StringIO()
            csv.writer(buf, lineterminator="\n").writerows(rows)
            raw = buf.getvalue().encode("utf-8")
            csv_p.write_bytes(raw)
            audit_p = sc / "audit.json"
            aobj = json.loads(audit_p.read_text(encoding="utf-8"))
            aobj["csv_files"]["primary.csv"] = {"rows": len(rows) - 1, "bytes": len(raw), "sha256": _sha256_bytes(raw)}
            audit_p.write_text(json.dumps(aobj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaises(mod.AuditError) as ctx:
                mod.audit_scores(
                    self._runs_root, self._grid_path, sc, draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
                )
            self.assertEqual(ctx.exception.code, "CSV_VALUE_MISMATCH")

        # 2a. Shifted bootstrap RNG seed in primary.csv while audit.json still claims DEFAULT_SEED
        with tempfile.TemporaryDirectory() as td:
            sc = Path(td) / "scores"
            shutil.copytree(self._scores_dir, sc)
            g_data, s_data, _ = mod.load_raw_inputs(self._runs_root, self._grid_path)
            g_met = {k: mod.compute_cell_metrics(g_data["ens"][k], g_data["truth"])[0] for k in mod.GODAS_METHODS}
            s_met = {k: mod.compute_cell_metrics(s_data["ens"][k], s_data["truth"])[0] for k in mod.SODA_METHODS}
            g_smet = {k: mod.compute_cell_metrics(arr, np.broadcast_to(g_data["truth"][None, ...], arr.shape))[0] for k, arr in g_data["seeds"].items()}
            s_smet = {k: mod.compute_cell_metrics(arr, np.broadcast_to(s_data["truth"][None, ...], arr.shape))[0] for k, arr in s_data["seeds"].items()}
            p_shifted, _ = mod._build_expected_primary_and_paired(
                g_data, s_data, g_met, s_met, g_smet, s_smet,
                draws=self._draws, seed=mod.DEFAULT_SEED + 1, chunk=10,
            )
            shifted_rows = [[row[c] for c in mod.PRIMARY_HEADER] for row in p_shifted.values()]
            new_meta = _write_csv(sc / "primary.csv", mod.PRIMARY_HEADER, shifted_rows)
            audit_p = sc / "audit.json"
            aobj = json.loads(audit_p.read_text(encoding="utf-8"))
            aobj["csv_files"]["primary.csv"] = new_meta
            audit_p.write_text(json.dumps(aobj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaises(mod.AuditError) as ctx:
                mod.audit_scores(
                    self._runs_root, self._grid_path, sc, draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
                )
            self.assertEqual(ctx.exception.code, "CSV_VALUE_MISMATCH")

        # 2b. Mismatched audit.json bootstrap seed / draws against requested audit parameters
        for field, bad_val in (("seed", mod.DEFAULT_SEED + 1), ("draws", self._draws + 1)):
            with self.subTest(audit_boot_field=field):
                with tempfile.TemporaryDirectory() as td:
                    sc = Path(td) / "scores"
                    shutil.copytree(self._scores_dir, sc)
                    audit_p = sc / "audit.json"
                    aobj = json.loads(audit_p.read_text(encoding="utf-8"))
                    aobj["bootstrap"][field] = bad_val
                    audit_p.write_text(json.dumps(aobj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                    with self.assertRaises(mod.AuditError) as ctx:
                        mod.audit_scores(
                            self._runs_root, self._grid_path, sc, draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
                        )
                    self.assertEqual(ctx.exception.code, "AUDIT_BOOTSTRAP")

    def test_tamper_inputs_and_audit_metadata(self) -> None:
        np = _np_mod

        # 1. Truth mismatch between godas.npz and grid.npz
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "grid.npz"
            with np.load(str(self._grid_path), allow_pickle=False) as z:
                arrs = {k: z[k].copy() for k in z.files}
            arrs["truth"][1, 0, 0] += np.float32(1e-3)
            np.savez(str(gp), **arrs)
            with self.assertRaises(mod.AuditError) as ctx:
                mod.audit_scores(
                    self._runs_root, gp, self._scores_dir, draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
                )
            self.assertEqual(ctx.exception.code, "TRUTH_MISMATCH")

        # 2. Missing run directory
        with tempfile.TemporaryDirectory() as td:
            rr = Path(td) / "runs"
            shutil.copytree(self._runs_root, rr)
            shutil.rmtree(rr / "xro" / "S44")
            with self.assertRaises(mod.AuditError) as ctx:
                mod.audit_scores(
                    rr, self._grid_path, self._scores_dir, draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
                )
            self.assertEqual(ctx.exception.code, "RUNS_LISTING")

        # 3. failed.json present
        with tempfile.TemporaryDirectory() as td:
            rr = Path(td) / "runs"
            shutil.copytree(self._runs_root, rr)
            (rr / "blind" / "S42" / "failed.json").write_text('{"status": "failed"}\n', encoding="utf-8")
            with self.assertRaises(mod.AuditError) as ctx:
                mod.audit_scores(
                    rr, self._grid_path, self._scores_dir, draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
                )
            self.assertEqual(ctx.exception.code, "FAILED_RUN")

        # 4. Corrupted godas.npz SHA-256
        with tempfile.TemporaryDirectory() as td:
            rr = Path(td) / "runs"
            shutil.copytree(self._runs_root, rr)
            g_npz = rr / "xro" / "S42" / "godas.npz"
            g_npz.write_bytes(g_npz.read_bytes() + b"corrupt")
            with self.assertRaises(mod.AuditError) as ctx:
                mod.audit_scores(
                    rr, self._grid_path, self._scores_dir, draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
                )
            self.assertEqual(ctx.exception.code, "HASH_MISMATCH")

        # 5. Mismatched audit.json csv_files SHA-256
        with tempfile.TemporaryDirectory() as td:
            sc = Path(td) / "scores"
            shutil.copytree(self._scores_dir, sc)
            audit_p = sc / "audit.json"
            obj = json.loads(audit_p.read_text(encoding="utf-8"))
            obj["csv_files"]["primary.csv"]["sha256"] = "0" * 64
            audit_p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaises(mod.AuditError) as ctx:
                mod.audit_scores(
                    self._runs_root, self._grid_path, sc, draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
                )
            self.assertEqual(ctx.exception.code, "AUDIT_CSV_META")

        # 6. Path leakage inside audit.json
        with tempfile.TemporaryDirectory() as td:
            sc = Path(td) / "scores"
            shutil.copytree(self._scores_dir, sc)
            audit_p = sc / "audit.json"
            obj = json.loads(audit_p.read_text(encoding="utf-8"))
            obj["leaked_note"] = "/opt/example/private/runs"
            audit_p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaises(mod.AuditError) as ctx:
                mod.audit_scores(
                    self._runs_root, self._grid_path, sc, draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
                )
            self.assertEqual(ctx.exception.code, "JSON_LEAK")

        # 7. Missing required truth dev key and bool/float-as-int loopholes in audit.json
        for desc, mutator, exp_code in (
            ("missing_truth_dev", lambda o: o.pop("max_godas_vs_grid_dev"), "AUDIT_SCHEMA"),
            ("float_seed_in_list", lambda o: o.__setitem__("seeds", [42.0, 43, 44]), "AUDIT_SCHEMA"),
            ("bool_in_undef_r", lambda o: o["undefined_r_cells"]["godas"].__setitem__("xro:post", False), "AUDIT_UNDEF_R"),
        ):
            with self.subTest(audit_strict=desc):
                with tempfile.TemporaryDirectory() as td:
                    sc = Path(td) / "scores"
                    shutil.copytree(self._scores_dir, sc)
                    audit_p = sc / "audit.json"
                    obj = json.loads(audit_p.read_text(encoding="utf-8"))
                    mutator(obj)
                    audit_p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                    with self.assertRaises(mod.AuditError) as ctx:
                        mod.audit_scores(
                            self._runs_root, self._grid_path, sc, draws=self._draws, seed=mod.DEFAULT_SEED, chunk=13,
                        )
                    self.assertEqual(ctx.exception.code, exp_code)


if __name__ == "__main__":
    unittest.main()
