"""Unit tests for validation.replay_horizon using synthetic inputs only.

Top-level imports are pure Python 3.9 stdlib plus validation.replay_horizon so
`python -S -m unittest tests/test_replay_horizon.py` executes and passes all
stdlib/contract/AST tests even when numpy, scipy, or torch are unavailable.
Tests requiring numpy/scipy/torch raise unittest.SkipTest cleanly when absent.
Never touches real climate data or existing project artifacts.
"""

import ast
import contextlib
import copy
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from validation import replay_horizon as rh  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    from scipy.io import netcdf_file
except ImportError:
    netcdf_file = None  # type: ignore[assignment]

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

STDLIB_TOP_ALLOWED = frozenset((
    "argparse", "contextlib", "hashlib", "json", "math", "os", "pathlib", "sys", "typing",
))
FORBIDDEN_IMPORTS = frozenset((
    "scripts", "scripts.train_horizon", "scripts.horizon_data", "scripts.train_grid",
    "scripts.train_djf", "models.recharge", "models.factorial",
    "train_horizon", "horizon_data", "train_grid", "train_djf", "recharge", "factorial",
))
ALLOWED_LAZY_IMPORTS = frozenset((
    "numpy", "scipy.io", "torch", "models.horizon", "indices.climate_indices",
))
EXPECTED_CODE_KEYS = frozenset((
    "train_horizon.py", "horizon_data.py", "horizon.py",
    "recharge.py", "factorial.py", "climate_indices.py",
))


def _sha_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _make_samples_for_variant(variant: str, spec: Mapping[str, Any]) -> Dict[str, Optional[int]]:
    is_phys = variant in rh.PHYSICS_VARIANTS
    out: Dict[str, Optional[int]] = {}
    for k, v in spec["samples"].items():
        if k in rh.PHYS_MONTH_SPLITS:
            out[k] = int(v) if is_phys else None
        else:
            out[k] = int(v)
    return out


def _make_epoch_losses(variant: str, pre_epochs: int, ft_epochs: int) -> Dict[str, List[Dict[str, Any]]]:
    lams = rh.expected_lambda_schedule(variant, pre_epochs, ft_epochs)
    is_dist = variant in rh.DISTILL_VARIANTS
    out: Dict[str, List[Dict[str, Any]]] = {}
    for stg, seq in lams.items():
        rows: List[Dict[str, Any]] = []
        for idx, lam in enumerate(seq, start=1):
            obs_mse = 0.5 + 0.01 * idx
            if is_dist:
                dist_mse = 0.3 + 0.005 * idx
                loss = obs_mse if lam == 0.0 else (1.0 - lam) * obs_mse + lam * dist_mse
            else:
                dist_mse = None
                loss = obs_mse
            rows.append({
                "epoch": idx,
                "lambda": float(lam),
                "loss": float(loss),
                "obs_mse": float(obs_mse),
                "distill_mse": dist_mse,
            })
        out[stg] = rows
    return out


def _make_valid_manifest_dir(
    root: Path,
    variant: str = "xro",
    seed: int = 42,
    *,
    parameters: int = 99999,
    code_sha: Optional[Mapping[str, str]] = None,
    spec: Optional[Mapping[str, Any]] = None,
) -> Tuple[Path, Dict[str, Any], Dict[str, str]]:
    """Create a synthetic run directory with dummy non-empty files and a valid run.json."""
    cfg = rh.FORMAL_SPEC if spec is None else spec
    rdir = Path(root) / variant / f"S{seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    w_hashes: Dict[str, str] = {}
    for fn in ("pre.pt", "dev.pt", "post.pt"):
        payload = f"dummy-{variant}-{seed}-{fn}".encode("utf-8")
        (rdir / fn).write_bytes(payload)
        w_hashes[fn] = _sha_bytes(payload)
    o_hashes: Dict[str, str] = {}
    for fn in ("dev.npz", "godas.npz"):
        payload = f"dummy-{variant}-{seed}-{fn}".encode("utf-8")
        (rdir / fn).write_bytes(payload)
        o_hashes[fn] = _sha_bytes(payload)

    exp_code = (
        {k: _sha_bytes(f"code-{k}".encode("utf-8")) for k in rh.CODE_FILES}
        if code_sha is None
        else dict(code_sha)
    )
    pre_ep, ft_ep = int(cfg["pre_epochs"]), int(cfg["ft_epochs"])
    flags = rh.VARIANT_FLAGS[variant]
    manifest: Dict[str, Any] = {
        "schema_version": rh.SCHEMA_VERSION,
        "status": "completed",
        "variant": variant,
        "seed": seed,
        "smoke": False,
        "distill_mode": variant if variant in rh.DISTILL_VARIANTS else None,
        "parameters": parameters,
        "model_flags": {"local": flags[0], "state": flags[1], "season": flags[2]},
        "hyperparams": {
            "pre_epochs": pre_ep,
            "ft_epochs": ft_ep,
            "pre_lr": 0.002,
            "ft_lr": 0.0005,
            "weight_decay": 0.0001,
            "grad_clip": 1.0,
            "pre_batch_size": 128,
            "ft_batch_size": 20,
            "lambda_schedule": rh.expected_lambda_schedule(variant, pre_ep, ft_ep),
            "splits": {k: list(v) for k, v in cfg["splits"].items()},
            "threads": 1,
            "deterministic": True,
        },
        "samples": _make_samples_for_variant(variant, cfg),
        "epoch_losses": _make_epoch_losses(variant, pre_ep, ft_ep),
        "elapsed_seconds": {k: 1.25 for k in rh.ELAPSED_KEYS},
        "weights": dict(rh.WEIGHT_FILENAMES),
        "outputs": dict(rh.OUTPUT_FILENAMES),
        "sha256": {
            "code": dict(exp_code),
            "weights": dict(w_hashes),
            "outputs": dict(o_hashes),
        },
        "versions": {"python": "3.9.18", "numpy": "1.26.0", "scipy": "1.11.0", "torch": "2.1.0"},
        "save_before_eval_proof": {
            "weights_saved_before_eval": True,
            "weights_saved_at_monotonic": 100.0,
            "weights_saved_at_utc": "2026-01-01T00:00:00+00:00",
            "dev_eval_started_at_monotonic": 101.0,
            "godas_opened": True,
            "godas_opened_at_monotonic": 102.0,
            "pre_eval_weight_sha256": dict(w_hashes),
            "post_eval_weight_sha256": dict(w_hashes),
            "weights_unchanged_after_eval": True,
        },
    }
    (rdir / "run.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return rdir, manifest, exp_code


class TestStdlibContracts(unittest.TestCase):
    """Pure-stdlib tests covering AST import isolation, calendar math, manifests, sharding, and no-overwrite."""

    def test_import_isolation_code_files_and_no_cmip5_in_spec(self) -> None:
        src_path = REPO_ROOT / "validation" / "replay_horizon.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))

        # Top-level imports must be pure Python stdlib only.
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], STDLIB_TOP_ALLOWED)
            elif isinstance(node, ast.ImportFrom):
                self.assertIsNotNone(node.module)
                self.assertIn(str(node.module).split(".")[0], STDLIB_TOP_ALLOWED)

        # Entire module AST must contain NO forbidden repo imports and only allowed lazy imports.
        repo_imports: List[Tuple[str, Tuple[str, ...]]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name, FORBIDDEN_IMPORTS)
                    self.assertNotIn(alias.name.split(".")[0], FORBIDDEN_IMPORTS)
                    self.assertIn(alias.name, STDLIB_TOP_ALLOWED | ALLOWED_LAZY_IMPORTS)
            elif isinstance(node, ast.ImportFrom):
                mod = str(node.module or "")
                names = tuple(a.name for a in node.names)
                self.assertNotIn(mod, FORBIDDEN_IMPORTS)
                self.assertNotIn(mod.split(".")[0], FORBIDDEN_IMPORTS)
                for nm in names:
                    self.assertNotIn(nm, FORBIDDEN_IMPORTS)
                self.assertIn(mod, STDLIB_TOP_ALLOWED | ALLOWED_LAZY_IMPORTS)
                if mod.startswith(("models.", "indices.", "scripts.")):
                    repo_imports.append((mod, names))

        self.assertEqual(
            sorted(repo_imports),
            [("indices.climate_indices", ("area_weights",)), ("models.horizon", ("HorizonNet",))],
        )
        # All 6 hashed code files match train_horizon.py::compute_code_sha256 and exist in repo.
        self.assertEqual(set(rh.CODE_FILES), EXPECTED_CODE_KEYS)
        repo_hashes = rh.compute_expected_code_sha(REPO_ROOT)
        self.assertEqual(set(repo_hashes), EXPECTED_CODE_KEYS)
        for digest in repo_hashes.values():
            self.assertEqual(len(digest), 64)
            int(digest, 16)

        self.assertEqual(set(rh.FORMAL_SPEC["sources"].keys()), {"SODA", "GODAS"})
        for spec in rh.FORMAL_SPEC["sources"].values():
            self.assertNotIn("CMIP5", str(spec["input"]).upper())
            self.assertNotIn("CMIP5", str(spec["label"]).upper())

    def test_calendar_issue_plan_formal_counts_and_bounds(self) -> None:
        dev_plan = rh.build_issue_plan(1224, 77, 100)
        self.assertEqual(len(dev_plan["origins"]), 297)
        self.assertEqual(dev_plan["origins"][0], 926)
        self.assertEqual(dev_plan["origins"][-1], 1222)
        self.assertEqual(len(dev_plan["entries"]), 23 * 12 * 22)
        seen_dev = set()
        for o_idx, l_idx, m, y_idx in dev_plan["entries"]:
            o = dev_plan["origins"][o_idx]
            t = 24 + 12 * (77 + y_idx) + m
            self.assertEqual(o, t + 1 - (l_idx + 2))
            self.assertTrue(2 <= o < t < 1224)
            seen_dev.add((l_idx, m, y_idx))
        self.assertEqual(len(seen_dev), 6072)

        godas_plan = rh.build_issue_plan(456, 2, 36)
        self.assertEqual(len(godas_plan["origins"]), 429)
        self.assertEqual(godas_plan["origins"][0], 26)
        self.assertEqual(godas_plan["origins"][-1], 454)
        self.assertEqual(len(godas_plan["entries"]), 34 * 12 * 22)

        # Truncated n_months: both t >= n_months (455) and o >= n_months (454) must fail.
        for bad_n in (455, 454):
            with self.assertRaises(ValueError):
                rh.build_issue_plan(bad_n, 2, 36)
        with self.assertRaises(ValueError):
            rh.build_issue_plan(456, -1, 36)

    def test_manifest_valid_and_all_negative_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Valid manifests across non-distill, shrink, and physics variants.
            for variant in ("blind", "both", "shrink", "xro"):
                rdir, _, code_sha = _make_valid_manifest_dir(root, variant, 42, parameters=88888)
                info = rh.check_manifest(rdir, variant, 42, code_sha, expected_params=88888)
                self.assertEqual(info["variant"], variant)

            def _assert_bad(mutator: Any, variant: str = "xro", expected_params: int = 88888) -> None:
                with tempfile.TemporaryDirectory() as sub:
                    rdir, mf, code_sha = _make_valid_manifest_dir(Path(sub), variant, 42, parameters=88888)
                    mutator(rdir, mf)
                    (rdir / "run.json").write_text(json.dumps(mf, indent=2), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        rh.check_manifest(rdir, variant, 42, code_sha, expected_params=expected_params)

            # 1. Identity, flags, schema, missing fields, epochs, parameters, lambda_schedule, epoch_losses
            _assert_bad(lambda _d, m: m.__setitem__("schema_version", "horizon_v0"))
            _assert_bad(lambda _d, m: m.__setitem__("smoke", True))
            _assert_bad(lambda _d, m: m.__setitem__("status", "running"))
            _assert_bad(lambda _d, m: m.__setitem__("seed", True))
            _assert_bad(lambda _d, m: m["model_flags"].__setitem__("local", False))
            _assert_bad(lambda _d, m: m.__setitem__("distill_mode", None))
            _assert_bad(lambda _d, m: m.__setitem__("distill_mode", "ro"), variant="both")
            _assert_bad(lambda _d, m: m.pop("parameters"))
            _assert_bad(lambda _d, m: m["hyperparams"].pop("pre_lr"))
            _assert_bad(lambda _d, m: m["hyperparams"].__setitem__("pre_epochs", 12))
            _assert_bad(lambda _d, m: m["hyperparams"].__setitem__("ft_epochs", 5))
            _assert_bad(lambda _d, m: m.__setitem__("parameters", 77777))
            _assert_bad(lambda _d, m: m["hyperparams"]["lambda_schedule"]["dev"].__setitem__(0, 0.25))
            _assert_bad(
                lambda _d, m: m["hyperparams"]["lambda_schedule"]["pre"].__setitem__(0, 0.5),
                variant="both",
            )
            _assert_bad(lambda _d, m: m["epoch_losses"]["pre"][0].__setitem__("loss", 9.99))
            _assert_bad(lambda _d, m: m["epoch_losses"]["dev"][5].__setitem__("loss", 9.99))
            _assert_bad(lambda _d, m: m["epoch_losses"]["pre"][0].__setitem__("distill_mse", 0.1), variant="both")

            # 2. *_phys_months contract: int required on physics variants, None required on non-physics variants
            _assert_bad(lambda _d, m: m["samples"].__setitem__("soda_dev_phys_months", None), variant="xro")
            _assert_bad(lambda _d, m: m["samples"].__setitem__("cmip_phys_months", None), variant="xro")
            _assert_bad(lambda _d, m: m["samples"].__setitem__("soda_dev_phys_months", 924), variant="xro")
            _assert_bad(lambda _d, m: m["samples"].__setitem__("soda_dev_phys_months", 912), variant="both")
            _assert_bad(lambda _d, m: m["samples"].__setitem__("soda_dev_phys_months", 912), variant="shrink")
            _assert_bad(lambda _d, m: m["samples"].__setitem__("cmip_phys_months", 1716), variant="blind")

            # 3. Save-before-eval proof failures (missing, false flags, reversed monotonic, hash mismatch)
            _assert_bad(lambda _d, m: m.pop("save_before_eval_proof"))
            _assert_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("weights_saved_before_eval", False))
            _assert_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("godas_opened", False))
            _assert_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("weights_unchanged_after_eval", False))
            _assert_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("dev_eval_started_at_monotonic", 99.0))
            _assert_bad(lambda _d, m: m["save_before_eval_proof"].__setitem__("godas_opened_at_monotonic", 100.5))
            _assert_bad(
                lambda _d, m: m["save_before_eval_proof"]["post_eval_weight_sha256"].__setitem__("post.pt", "0" * 64)
            )

            # 4. SHA256 mismatches and failed.json present
            _assert_bad(lambda _d, m: m["sha256"]["code"].__setitem__("horizon.py", "0" * 64))
            _assert_bad(lambda _d, m: m["sha256"]["code"].__setitem__("factorial.py", "0" * 64))
            _assert_bad(lambda d, _m: (d / "pre.pt").write_bytes(b"tampered-weight"))
            _assert_bad(lambda d, _m: (d / "godas.npz").write_bytes(b"tampered-output"))
            _assert_bad(lambda d, _m: (d / "failed.json").write_text('{"status":"failed"}', encoding="utf-8"))

            # 5. Non-standard JSON NaN constant rejected
            with tempfile.TemporaryDirectory() as sub:
                rdir, mf, code_sha = _make_valid_manifest_dir(Path(sub), "xro", 42, parameters=88888)
                mf["elapsed_seconds"]["total"] = float("nan")
                (rdir / "run.json").write_text(json.dumps(mf, allow_nan=True), encoding="utf-8")
                with self.assertRaises(ValueError):
                    rh.check_manifest(rdir, "xro", 42, code_sha, expected_params=88888)

    def test_mismatched_fit_splits_and_gap_rejected(self) -> None:
        bad_split_cases = [
            ("soda_dev_train", [0, 75]),       # violates [0, 74]
            ("soda_dev_val", [75, 100]),       # overlaps 1947..1949 gap
            ("soda_dev_val", [76, 100]),       # overlaps 1949 gap year
            ("godas_eval", [0, 36]),           # violates [2, 36]
            ("cmip", [0, 140]),                # violates [0, 141]
        ]
        for key, bad_pair in bad_split_cases:
            with tempfile.TemporaryDirectory() as sub:
                rdir, mf, code_sha = _make_valid_manifest_dir(Path(sub), "xro", 42, parameters=88888)
                mf["hyperparams"]["splits"][key] = bad_pair
                (rdir / "run.json").write_text(json.dumps(mf, indent=2), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"Should reject splits.{key}={bad_pair}"):
                    rh.check_manifest(rdir, "xro", 42, code_sha, expected_params=88888)

        # Even if a custom spec shrinks the gap below 3 years, explicit gap check still rejects it.
        with tempfile.TemporaryDirectory() as sub:
            bad_spec = copy.deepcopy(rh.FORMAL_SPEC)
            bad_spec["splits"]["soda_dev_train"] = [0, 75]
            bad_spec["samples"]["soda_dev_phys_months"] = 24 + 12 * 75
            rdir, _, code_sha = _make_valid_manifest_dir(Path(sub), "xro", 42, parameters=88888, spec=bad_spec)
            with self.assertRaises(ValueError):
                rh.check_manifest(rdir, "xro", 42, code_sha, expected_params=88888, spec=bad_spec)

    def test_sharding_and_strict_no_overwrite(self) -> None:
        self.assertEqual(len(rh.TASKS), 27)
        for parts in (1, 3, 4, 9):
            seen: List[Tuple[int, str, int]] = []
            for part in range(parts):
                shard = rh.select_tasks(part, parts)
                self.assertTrue(len(shard) > 0)
                for idx, v, s in shard:
                    self.assertEqual(idx % parts, part)
                    self.assertEqual((v, s), rh.TASKS[idx])
                seen.extend(shard)
            self.assertEqual(sorted(seen), [(i, v, s) for i, (v, s) in enumerate(rh.TASKS)])

        for bad_part, bad_parts in ((0, 0), (-1, 2), (2, 2), (27, 28)):
            with self.assertRaises(ValueError):
                rh.select_tasks(bad_part, bad_parts)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "audit-out"
            self.assertEqual(rh.resolve_output_path(out_dir, 0, 1), out_dir / "audit.json")
            self.assertEqual(rh.resolve_output_path(out_dir, 1, 3), out_dir / "part_01_of_03.json")

            target = rh.resolve_output_path(out_dir, 0, 1)
            rh.write_json_exclusive(target, {"status": "PASS", "marker": 1})
            original_text = target.read_text(encoding="utf-8")
            with self.assertRaises(FileExistsError):
                rh.write_json_exclusive(target, {"status": "OVERWRITTEN"})
            self.assertEqual(target.read_text(encoding="utf-8"), original_text)

            # CLI main must also refuse immediately before starting and leave file untouched.
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = rh.main(["--out", str(out_dir), "--part", "0", "--parts", "1"])
            self.assertEqual(rc, 1)
            self.assertIn("FAIL:", err_buf.getvalue())
            self.assertEqual(target.read_text(encoding="utf-8"), original_text)


def _write_synthetic_nc(
    data_dir: Path,
    in_name: str,
    lbl_name: str,
    fields: Any,
    labels: Any,
    *,
    corrupt_overlap: bool = False,
) -> None:
    rows = int(labels.shape[0])
    sst_blocks = np.stack([fields[12 * r : 12 * r + 36, 0] for r in range(rows)], axis=0).astype(np.float32)
    t300_blocks = np.stack([fields[12 * r : 12 * r + 36, 1] for r in range(rows)], axis=0).astype(np.float32)
    if corrupt_overlap and rows > 1:
        sst_blocks[1, 0, 10, 40] += np.float32(0.5)

    with netcdf_file(str(Path(data_dir) / in_name), "w") as ds:
        ds.createDimension("time", rows)
        ds.createDimension("lev", 36)
        ds.createDimension("lat", 24)
        ds.createDimension("lon", 72)
        v_lev = ds.createVariable("lev", "i", ("lev",))
        v_lev[:] = np.arange(1, 37, dtype=np.int32)
        v_lat = ds.createVariable("lat", "f", ("lat",))
        v_lat[:] = np.arange(-55, 61, 5, dtype=np.float32)
        v_lon = ds.createVariable("lon", "f", ("lon",))
        v_lon[:] = np.arange(0, 360, 5, dtype=np.float32)
        v_sst = ds.createVariable("sst", "f", ("time", "lev", "lat", "lon"))
        v_sst[:] = sst_blocks
        v_t300 = ds.createVariable("t300", "f", ("time", "lev", "lat", "lon"))
        v_t300[:] = t300_blocks
        del v_lev, v_lat, v_lon, v_sst, v_t300

    with netcdf_file(str(Path(data_dir) / lbl_name), "w") as ds:
        ds.createDimension("time", rows)
        ds.createDimension("lev", 12)
        ds.createDimension("lat", 1)
        ds.createDimension("lon", 1)
        v_lev = ds.createVariable("lev", "i", ("lev",))
        v_lev[:] = np.arange(1, 13, dtype=np.int32)
        v_pr = ds.createVariable("pr", "f", ("time", "lev", "lat", "lon"))
        v_pr[:] = labels[:, :, None, None].astype(np.float32)
        del v_lev, v_pr


def _oracle_cell_by_cell_grid(model: Any, fields: Any, states: Any, first: int, stop: int) -> Any:
    """Independent cell-by-cell (r, m, L) reference oracle (no origin deduplication, no replay_horizon calls)."""
    n_years = stop - first
    coords: List[Tuple[int, int, int]] = []
    xs: List[Any] = []
    os_: List[int] = []
    ss: List[Any] = []
    for r in range(first, stop):
        y_idx = r - first
        for m in range(12):
            t = 24 + 12 * r + m
            for lead in range(2, 24):
                o = t + 1 - lead
                coords.append((lead - 2, m, y_idx))
                xs.append(fields[o - 2 : o + 1])
                os_.append(o)
                ss.append(states[o - 2 : o + 1])

    grid = np.empty((22, 12, n_years), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(coords), 64):
            stop_i = min(start + 64, len(coords))
            out = model(
                torch.from_numpy(np.ascontiguousarray(np.stack(xs[start:stop_i], axis=0), dtype=np.float32)),
                torch.from_numpy(np.asarray(os_[start:stop_i], dtype=np.int64)),
                torch.from_numpy(np.ascontiguousarray(np.stack(ss[start:stop_i], axis=0), dtype=np.float32)),
            ).detach().cpu().numpy()
            for k, (l_idx, m_idx, y_idx) in enumerate(coords[start:stop_i]):
                grid[l_idx, m_idx, y_idx] = out[k, l_idx]
    return np.ascontiguousarray(grid, dtype=np.float32)


@unittest.skipIf(np is None or netcdf_file is None, "numpy and scipy are required for NetCDF/state tests")
class TestNetCDFAndPhysicalStates(unittest.TestCase):
    """Verify raw NetCDF overlap checks, CMIP5 refusal, first-year mask causality, and spherical boxes."""

    def test_overlap_corruption_and_cmip5_refusal(self) -> None:
        rng = np.random.default_rng(2026)
        rows = 4
        fields = rng.normal(0.0, 1.0, size=(12 * rows + 24, 2, 24, 72)).astype(np.float32)
        labels = rng.normal(0.0, 0.8, size=(rows, 12)).astype(np.float32)
        spec = {"input": "SODA.in.nc", "label": "SODA.lbl.nc", "rows": rows}

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            # CMIP5 must always be refused.
            with self.assertRaises(ValueError):
                rh.load_source_nc(data_dir, "CMIP5", spec)

            _write_synthetic_nc(data_dir, "SODA.in.nc", "SODA.lbl.nc", fields, labels, corrupt_overlap=False)
            got_f, got_y, got_s = rh.load_source_nc(data_dir, "SODA", spec)
            self.assertTrue(np.array_equal(got_f, fields))
            self.assertTrue(np.array_equal(got_y, labels))
            self.assertEqual(got_s.shape, (12 * rows + 24, 10))
            self.assertEqual(got_s.dtype, np.float32)

            # Corrupt 24-month overlap -> must reject!
            _write_synthetic_nc(data_dir, "SODA.in.nc", "SODA.lbl.nc", fields, labels, corrupt_overlap=True)
            with self.assertRaises(ValueError):
                rh.load_source_nc(data_dir, "SODA", spec)

    def test_first_year_static_mask_causality_and_exact_spherical_boxes(self) -> None:
        from indices.climate_indices import area_weights

        rng = np.random.default_rng(77)
        lat = np.arange(-55, 61, 5, dtype=np.float32)
        lon = np.arange(0, 360, 5, dtype=np.float32)
        fields_base = rng.normal(0.2, 0.8, size=(48, 2, 24, 72)).astype(np.float32)
        # Force a cell inside NINO34 (lat=0 -> idx 11, lon=210 -> idx 42) and EQ_T300 to be dry (0) in all months.
        fields_base[:, 0, 11, 42] = 0.0
        fields_base[:, 1, 11, 42] = 0.0

        # Mutate those dry cells to large non-zero ONLY AFTER month 11 (months 12..47).
        fields_post12 = fields_base.copy()
        fields_post12[12:, 0, 11, 42] = np.float32(9.5)
        fields_post12[12:, 1, 11, 42] = np.float32(-8.0)

        s_base = rh.compute_states(fields_base, lat, lon, "SODA")
        s_post12 = rh.compute_states(fields_post12, lat, lon, "SODA")
        self.assertTrue(
            np.array_equal(s_base, s_post12),
            "Non-zeros appearing after month 11 must NOT alter the first-year static ocean mask",
        )

        # Mutate the same cell inside months 0..11 (month 5) -> MUST enter static mask and change months 12..47!
        fields_in_yr1 = fields_post12.copy()
        fields_in_yr1[5, 0, 11, 42] = np.float32(1.5)
        s_in_yr1 = rh.compute_states(fields_in_yr1, lat, lon, "SODA")
        self.assertFalse(np.array_equal(s_base[12:, 0], s_in_yr1[12:, 0]))

        # Independently verify all 10 spherical box definitions against indices.climate_indices.area_weights.
        masks = (np.any(fields_base[:12, 0] != 0, axis=0), np.any(fields_base[:12, 1] != 0, axis=0))
        ref_specs = [
            (0, 0, (-5.0, 5.0, 190.0, 240.0), None),
            (1, 1, (-5.0, 5.0, 120.0, 280.0), None),
            (2, 0, (10.0, 25.0, 200.0, 240.0), None),
            (3, 0, (-25.0, -15.0, 250.0, 270.0), None),
            (4, 0, (-20.0, 20.0, 40.0, 100.0), None),
            (5, 0, (-10.0, 10.0, 50.0, 70.0), (-10.0, 0.0, 90.0, 110.0)),
            (6, 0, (-25.0, -10.0, 65.0, 85.0), (-30.0, -5.0, 90.0, 120.0)),
            (7, 0, (5.0, 25.0, 305.0, 345.0), None),
            (8, 0, (-3.0, 3.0, 340.0, 360.0), None),
            (9, 0, (-40.0, -30.0, 330.0, 350.0), (-25.0, -15.0, 340.0, 360.0)),
        ]
        for idx, ch, bw, be in ref_specs:
            w_w = area_weights(lat, lon, bw)
            use_w = (w_w > 0) & masks[ch]
            val = np.average(fields_base[:, ch][:, use_w].astype(np.float64), axis=-1, weights=w_w[use_w])
            if be is not None:
                w_e = area_weights(lat, lon, be)
                use_e = (w_e > 0) & masks[ch]
                val = val - np.average(fields_base[:, ch][:, use_e].astype(np.float64), axis=-1, weights=w_e[use_e])
            self.assertTrue(np.array_equal(s_base[:, idx], val.astype(np.float32)))


@unittest.skipIf(
    np is None or netcdf_file is None or torch is None,
    "numpy, scipy, and torch are required for end-to-end HorizonNet replay tests",
)
class TestEndToEndHorizonReplay(unittest.TestCase):
    """End-to-end synthetic replay with real HorizonNet weights (weights_only=True) vs independent oracle."""

    def _build_synthetic_suite(
        self, root: Path, tasks: Sequence[Tuple[str, int]] = (("xro", 42), ("xro", 43), ("xro", 44)),
    ) -> Tuple[Path, Path, Dict[str, Any], Dict[str, str]]:
        from models.horizon import HorizonNet

        data_dir = root / "data"
        runs_root = root / "runs"
        data_dir.mkdir(parents=True, exist_ok=True)
        runs_root.mkdir(parents=True, exist_ok=True)

        soda_rows, godas_rows = 8, 4
        spec: Dict[str, Any] = {
            "pre_epochs": 2,
            "ft_epochs": 2,
            "splits": {
                "cmip": [0, 4],
                "soda_dev_train": [0, 3],
                "soda_dev_val": [6, 8],   # 3-year causal gap [3, 6)
                "soda_post_train": [0, 8],
                "godas_eval": [2, 4],
            },
            "samples": {
                "cmip_members": 2,
                "pre_issues": 2 * (12 * 4 + 21),
                "pre_valid_targets": 2 * 4 * 12 * 22,
                "cmip_phys_months": 24 + 12 * 4,
                "dev_issues": 12 * 3 + 21,
                "dev_valid_targets": 3 * 12 * 22,
                "soda_dev_phys_months": 24 + 12 * 3,
                "post_issues": 12 * 8 + 21,
                "post_valid_targets": 8 * 12 * 22,
                "soda_post_phys_months": 24 + 12 * 8,
                "dev_val_issues": 12 * 2 + 21,
                "dev_val_valid_targets": 2 * 12 * 22,
                "godas_issues": 12 * 2 + 21,
                "godas_valid_targets": 2 * 12 * 22,
            },
            "sources": {
                "SODA": {"input": "SODA.in.nc", "label": "SODA.lbl.nc", "rows": soda_rows},
                "GODAS": {"input": "GODAS.in.nc", "label": "GODAS.lbl.nc", "rows": godas_rows},
            },
        }
        rng = np.random.default_rng(1234)
        soda_f = rng.normal(0.0, 1.0, size=(12 * soda_rows + 24, 2, 24, 72)).astype(np.float32)
        soda_y = rng.normal(0.0, 0.9, size=(soda_rows, 12)).astype(np.float32)
        godas_f = rng.normal(0.0, 1.0, size=(12 * godas_rows + 24, 2, 24, 72)).astype(np.float32)
        godas_y = rng.normal(0.0, 0.9, size=(godas_rows, 12)).astype(np.float32)
        _write_synthetic_nc(data_dir, "SODA.in.nc", "SODA.lbl.nc", soda_f, soda_y)
        _write_synthetic_nc(data_dir, "GODAS.in.nc", "GODAS.lbl.nc", godas_f, godas_y)
        # Plant a deliberately invalid CMIP5 file to prove CMIP5 is never opened.
        (data_dir / "CMIP5.input.36mon.1861_2001.nc").write_bytes(b"NOT_A_NETCDF_MUST_NOT_OPEN")

        _, _, soda_s = rh.load_source_nc(data_dir, "SODA", spec["sources"]["SODA"])
        _, _, godas_s = rh.load_source_nc(data_dir, "GODAS", spec["sources"]["GODAS"])
        dev_truth = np.ascontiguousarray(
            np.broadcast_to(soda_y[6:8].T[None, :, :], (22, 12, 2)), dtype=np.float32
        )
        godas_truth = np.ascontiguousarray(
            np.broadcast_to(godas_y[2:4].T[None, :, :], (22, 12, 2)), dtype=np.float32
        )

        code_sha = {k: _sha_bytes(f"syn-code-{k}".encode("utf-8")) for k in rh.CODE_FILES}
        torch.set_num_threads(1)

        for variant, seed in tasks:
            flags = rh.VARIANT_FLAGS[variant]
            rdir = runs_root / variant / f"S{seed}"
            rdir.mkdir(parents=True, exist_ok=True)
            models: Dict[str, Any] = {}
            w_hashes: Dict[str, str] = {}
            n_params = 0
            for offset, (stg, fn) in enumerate((("pre", "pre.pt"), ("dev", "dev.pt"), ("post", "post.pt"))):
                torch.manual_seed(seed * 10 + offset)
                net = HorizonNet(*flags)
                net.eval()
                n_params = sum(int(p.numel()) * (2 if p.is_complex() else 1) for p in net.parameters())
                sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                torch.save(sd, str(rdir / fn))
                w_hashes[fn] = rh._file_sha256(rdir / fn)
                models[stg] = net

            # Build saved NPZ grids via independent cell-by-cell (r, m, L) oracle (never calls replay_horizon).
            dev_pre = _oracle_cell_by_cell_grid(models["pre"], soda_f, soda_s, 6, 8)
            dev_dev = _oracle_cell_by_cell_grid(models["dev"], soda_f, soda_s, 6, 8)
            godas_pre = _oracle_cell_by_cell_grid(models["pre"], godas_f, godas_s, 2, 4)
            godas_post = _oracle_cell_by_cell_grid(models["post"], godas_f, godas_s, 2, 4)
            np.savez(str(rdir / "dev.npz"), truth=dev_truth, pre=dev_pre, dev=dev_dev)
            np.savez(str(rdir / "godas.npz"), truth=godas_truth, pre=godas_pre, post=godas_post)
            o_hashes = {"dev.npz": rh._file_sha256(rdir / "dev.npz"), "godas.npz": rh._file_sha256(rdir / "godas.npz")}

            manifest: Dict[str, Any] = {
                "schema_version": rh.SCHEMA_VERSION,
                "status": "completed",
                "variant": variant,
                "seed": seed,
                "smoke": False,
                "distill_mode": variant if variant in rh.DISTILL_VARIANTS else None,
                "parameters": n_params,
                "model_flags": {"local": flags[0], "state": flags[1], "season": flags[2]},
                "hyperparams": {
                    "pre_epochs": 2,
                    "ft_epochs": 2,
                    "pre_lr": 0.002,
                    "ft_lr": 0.0005,
                    "weight_decay": 0.0001,
                    "grad_clip": 1.0,
                    "pre_batch_size": 128,
                    "ft_batch_size": 20,
                    "lambda_schedule": rh.expected_lambda_schedule(variant, 2, 2),
                    "splits": {k: list(v) for k, v in spec["splits"].items()},
                    "threads": 1,
                    "deterministic": True,
                },
                "samples": _make_samples_for_variant(variant, spec),
                "epoch_losses": _make_epoch_losses(variant, 2, 2),
                "elapsed_seconds": {k: 0.5 for k in rh.ELAPSED_KEYS},
                "weights": dict(rh.WEIGHT_FILENAMES),
                "outputs": dict(rh.OUTPUT_FILENAMES),
                "sha256": {"code": dict(code_sha), "weights": dict(w_hashes), "outputs": dict(o_hashes)},
                "versions": {"python": "3.9.18", "numpy": "1.26.0", "scipy": "1.11.0", "torch": "2.1.0"},
                "save_before_eval_proof": {
                    "weights_saved_before_eval": True,
                    "weights_saved_at_monotonic": 10.0,
                    "weights_saved_at_utc": "2026-01-01T00:00:00+00:00",
                    "dev_eval_started_at_monotonic": 11.0,
                    "godas_opened": True,
                    "godas_opened_at_monotonic": 12.0,
                    "pre_eval_weight_sha256": dict(w_hashes),
                    "post_eval_weight_sha256": dict(w_hashes),
                    "weights_unchanged_after_eval": True,
                },
            }
            (rdir / "run.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

        return runs_root, data_dir, spec, code_sha

    @staticmethod
    def _resave_npz_and_hash(run_dir: Path, npz_name: str, arrays: Mapping[str, Any]) -> None:
        npz_path = run_dir / npz_name
        np.savez(str(npz_path), **arrays)
        mf_path = run_dir / "run.json"
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        mf["sha256"]["outputs"][npz_name] = rh._file_sha256(npz_path)
        mf_path.write_text(json.dumps(mf, indent=2, sort_keys=True), encoding="utf-8")

    def test_positive_replay_single_forward_sharding_and_never_opens_cmip5(self) -> None:
        from models.horizon import HorizonNet
        import scipy.io as sio

        with tempfile.TemporaryDirectory() as tmp:
            tasks = [("xro", 42), ("xro", 43), ("xro", 44), ("shrink", 42)]
            runs_root, data_dir, spec, code_sha = self._build_synthetic_suite(Path(tmp), tasks)

            # Record all opened NetCDF paths and count forward batch samples.
            opened_nc: List[str] = []
            real_nc = sio.netcdf_file
            forward_samples: List[int] = []
            real_forward = HorizonNet.forward

            def _spy_nc(filename: Any, *args: Any, **kwargs: Any) -> Any:
                opened_nc.append(str(filename))
                self.assertNotIn("CMIP5", str(filename).upper())
                return real_nc(filename, *args, **kwargs)

            def _spy_forward(net_self: Any, x: Any, origin: Any, states: Any) -> Any:
                forward_samples.append(int(x.shape[0]))
                return real_forward(net_self, x, origin, states)

            with mock.patch.object(sio, "netcdf_file", side_effect=_spy_nc), mock.patch.object(
                HorizonNet, "forward", new=_spy_forward
            ):
                report = rh.audit_runs(
                    runs_root, data_dir, part=0, parts=1, atol=2e-5,
                    expected_code_sha=code_sha, spec=spec, tasks=tasks,
                )

            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["totals"]["tasks_verified"], 4)
            self.assertEqual(report["totals"]["weights_replayed"], 12)
            self.assertEqual(report["totals"]["stage_replays"], 16)
            self.assertLessEqual(report["max_errors"]["overall"], 2e-5)
            self.assertTrue(report["max_errors"]["dev_truth_exact"])
            self.assertTrue(report["max_errors"]["godas_truth_exact"])
            self.assertEqual(set(report["aggregate_checks"]["ensemble_rmse_summary"]), {"xro"})
            # 4 tasks x 4 stage replays x 45 unique origins = 720 issue forwards (NOT 16 * 528 = 8448 cells).
            self.assertEqual(sum(forward_samples), 4 * 4 * 45)
            self.assertEqual(len(opened_nc), 4)  # SODA in/lbl + GODAS in/lbl only.

            # Sharded audit over the 4 tasks (parts=2 -> 2 tasks each).
            p0 = rh.audit_runs(
                runs_root, data_dir, part=0, parts=2, atol=2e-5,
                expected_code_sha=code_sha, spec=spec, tasks=tasks,
            )
            p1 = rh.audit_runs(
                runs_root, data_dir, part=1, parts=2, atol=2e-5,
                expected_code_sha=code_sha, spec=spec, tasks=tasks,
            )
            self.assertEqual([t["task_index"] for t in p0["tasks"]], [0, 2])
            self.assertEqual([t["task_index"] for t in p1["tasks"]], [1, 3])

    def test_tolerance_boundary_calendar_shift_and_unexpected_npz_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tasks = [("xro", 42)]
            runs_root, data_dir, spec, code_sha = self._build_synthetic_suite(Path(tmp), tasks)
            rdir = runs_root / "xro" / "S42"

            with np.load(str(rdir / "dev.npz"), allow_pickle=False) as z:
                orig_dev = {k: np.array(z[k], copy=True) for k in z.files}
            with np.load(str(rdir / "godas.npz"), allow_pickle=False) as z:
                orig_godas = {k: np.array(z[k], copy=True) for k in z.files}

            # 1. Perturbation +1e-5 <= 2e-5 PASSES.
            within = dict(orig_godas, post=(orig_godas["post"] + np.float32(1e-5)).astype(np.float32))
            self._resave_npz_and_hash(rdir, "godas.npz", within)
            rep = rh.audit_runs(
                runs_root, data_dir, atol=2e-5, expected_code_sha=code_sha, spec=spec, tasks=tasks,
            )
            self.assertGreater(rep["max_errors"]["godas_post"], 5e-6)
            self.assertLessEqual(rep["max_errors"]["godas_post"], 2e-5)

            # 2. Perturbation +3e-5 > 2e-5 FAILS.
            exceed = dict(orig_godas, post=(orig_godas["post"] + np.float32(3e-5)).astype(np.float32))
            self._resave_npz_and_hash(rdir, "godas.npz", exceed)
            with self.assertRaises(ValueError):
                rh.audit_runs(
                    runs_root, data_dir, atol=2e-5, expected_code_sha=code_sha, spec=spec, tasks=tasks,
                )
            self._resave_npz_and_hash(rdir, "godas.npz", orig_godas)

            # 3. Wrong month / misaligned calendar (shift dev.npz["dev"] by 1 month) FAILS.
            rolled_dev = np.roll(orig_dev["dev"], 1, axis=1)
            self.assertGreater(float(np.max(np.abs(rolled_dev - orig_dev["dev"]))), 1e-3)
            self._resave_npz_and_hash(rdir, "dev.npz", dict(orig_dev, dev=rolled_dev))
            with self.assertRaises(ValueError):
                rh.audit_runs(
                    runs_root, data_dir, atol=2e-5, expected_code_sha=code_sha, spec=spec, tasks=tasks,
                )
            self._resave_npz_and_hash(rdir, "dev.npz", orig_dev)

            # 4. Swapped months in godas.npz["post"] FAILS.
            swapped = orig_godas["post"].copy()
            swapped[:, 0, :], swapped[:, 1, :] = orig_godas["post"][:, 1, :], orig_godas["post"][:, 0, :]
            self.assertGreater(float(np.max(np.abs(swapped - orig_godas["post"]))), 1e-3)
            self._resave_npz_and_hash(rdir, "godas.npz", dict(orig_godas, post=swapped))
            with self.assertRaises(ValueError):
                rh.audit_runs(
                    runs_root, data_dir, atol=2e-5, expected_code_sha=code_sha, spec=spec, tasks=tasks,
                )
            self._resave_npz_and_hash(rdir, "godas.npz", orig_godas)

            # 5. Shifted truth calendar in godas.npz FAILS.
            self._resave_npz_and_hash(
                rdir, "godas.npz", dict(orig_godas, truth=np.roll(orig_godas["truth"], 1, axis=1)),
            )
            with self.assertRaises(ValueError):
                rh.audit_runs(
                    runs_root, data_dir, atol=2e-5, expected_code_sha=code_sha, spec=spec, tasks=tasks,
                )
            self._resave_npz_and_hash(rdir, "godas.npz", orig_godas)

            # 6. Unexpected extra key in dev.npz FAILS.
            extra_dev = dict(orig_dev, unexpected=np.zeros_like(orig_dev["truth"]))
            self._resave_npz_and_hash(rdir, "dev.npz", extra_dev)
            with self.assertRaises(ValueError):
                rh.audit_runs(
                    runs_root, data_dir, atol=2e-5, expected_code_sha=code_sha, spec=spec, tasks=tasks,
                )


if __name__ == "__main__":
    unittest.main()
