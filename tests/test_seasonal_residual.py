"""Unit and integration tests for scripts/seasonal_residual.py."""

from __future__ import annotations

import calendar
import csv
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import types
from typing import Any, Dict, List, Optional, Tuple
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import multimodal_train as mmt  # noqa: E402
from scripts import seasonal_residual as sr  # noqa: E402

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import torch
    from torch import nn

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False

if HAS_NUMPY:
    try:
        from scripts import score_grid as _REAL_SCORE_GRID

        HAS_SCORE_GRID = True
    except ImportError:
        _REAL_SCORE_GRID = None
        HAS_SCORE_GRID = False
else:
    _REAL_SCORE_GRID = None
    HAS_SCORE_GRID = False

if HAS_TORCH:
    from models import multimodal as real_mm_mod
    from models import physical as real_phys_mod
else:
    real_mm_mod = None
    real_phys_mod = None

_CODE_KEYS_9 = mmt.EXPECTED_CODE_BASENAMES + mmt.PHYSICAL_CODE_BASENAMES + sr.EXTRA_CODE_BASENAMES
_REF_CODE_KEYS_4 = ("factorial.py", "train_djf.py", "train_grid.py", "climate_indices.py")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/]")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ref_run_name(lead: int, month: int, seed: int) -> str:
    return f"L{lead:02d}-M{month:02d}-S{seed:02d}"


def _ref_task_id(lead: int, month: int, seed: int) -> int:
    return ((lead - 1) * 12 + (month - 1)) * 3 + (seed - 42)


def _make_fake_code_files(base: Path) -> Dict[str, Path]:
    code_dir = base / "fake_code"
    code_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Path] = {}
    for name in _CODE_KEYS_9:
        p = code_dir / name
        p.write_text(f"# stub {name}\n", encoding="utf-8")
        out[name] = p
    return out


def _make_pooled_dir(base: Path, ocean_seed: int) -> Path:
    pooled_root = base / "pooled"
    seed_dir = pooled_root / f"S{ocean_seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    post_path = seed_dir / "post.pt"
    post_path.write_bytes(b"fake-pooled-weights")
    meta = {
        "status": "completed",
        "smoke": False,
        "seed": int(ocean_seed),
        "weights_sha256": {"post": _sha256_file(post_path)},
    }
    (seed_dir / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    return pooled_root


def _make_synthetic_arrays(
    seed: int = 7,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Any]:
    """Build compact, valid fields, aux, physical arrays, and reference post [408]."""
    rng = np.random.RandomState(seed)
    year_arr = np.repeat(np.arange(mmt.START_YEAR, mmt.END_YEAR + 1, dtype=np.int64), 12)
    month_arr = np.tile(np.arange(1, 13, dtype=np.int64), mmt.NUM_YEARS)
    row_ids = np.arange(mmt.NUM_ROWS, dtype=np.float32)

    ocean = rng.randn(mmt.NUM_ROWS, 3, 2, 24, 72).astype(np.float32) * 0.2
    # Stamp exact row index in slot (0,0,0,0) for unambiguous train/test boundary checks.
    ocean[:, 0, 0, 0, 0] = row_ids

    truth = (0.8 * np.sin(row_ids * 0.17) + 0.15 * rng.randn(mmt.NUM_ROWS)).astype(np.float32)
    p_ref = (truth + 0.35 * np.cos(row_ids * 0.23) + 0.05 * rng.randn(mmt.NUM_ROWS)).astype(
        np.float32
    )

    # Ensure atmospheric and physical series vary strictly across years so roll(12) != identity.
    year_ramp = (year_arr - mmt.START_YEAR).astype(np.float32) / 10.0
    slp = (rng.randn(mmt.NUM_ROWS, 3, 9, 39).astype(np.float32) * 0.1) + year_ramp[
        :, None, None, None
    ]
    olr = (rng.randn(mmt.NUM_ROWS, 3, 17, 77).astype(np.float32) * 0.1) + year_ramp[
        :, None, None, None
    ] * 0.7
    olr5 = (rng.randn(mmt.NUM_ROWS, 3, 9, 39).astype(np.float32) * 0.1) + year_ramp[
        :, None, None, None
    ] * 0.5
    soi = (rng.randn(mmt.NUM_ROWS, 3, 1).astype(np.float32) * 0.1) + year_ramp[:, None, None] * 1.3

    days = np.empty((mmt.NUM_ROWS, 3), dtype=np.int64)
    base_stamp = 1983 * 12 + 3
    for row_i in range(mmt.NUM_ROWS):
        for slot_j in range(3):
            cal_y, cal_m0 = divmod(base_stamp + row_i + slot_j, 12)
            days[row_i, slot_j] = calendar.monthrange(cal_y, cal_m0 + 1)[1]

    wind = (rng.randn(mmt.NUM_ROWS, 3, 31, 8).astype(np.float32) * 0.2) + year_ramp[
        :, None, None, None
    ] * 0.9
    pad_mask = np.arange(31, dtype=np.int64)[None, None, :] >= days[:, :, None]
    wind[pad_mask] = 0.0
    salt = (rng.randn(mmt.NUM_ROWS, 3, 2, 11, 31).astype(np.float32) * 0.2) + year_ramp[
        :, None, None, None, None
    ] * 0.6

    fields = {"ocean": ocean, "truth": truth, "year": year_arr, "month": month_arr}
    aux = {"slp": slp, "olr": olr, "olr5": olr5, "soi": soi}
    phys = {"wind": wind, "days": days, "salt": salt}
    return fields, aux, phys, p_ref


def _make_reference_manifest(
    month: int, seed: int, code_hex: Optional[str] = None
) -> Dict[str, Any]:
    digest = ("a" * 64) if code_hex is None else code_hex
    k = month - 1
    return {
        "schema_version": "grid_v1",
        "status": "completed",
        "smoke": False,
        "spatial": "fno",
        "temporal": "transformer",
        "lead": 7,
        "month": int(month),
        "seed": int(seed),
        "task_id": _ref_task_id(7, month, seed),
        "target_months": [(k + i) % 12 + 1 for i in range(3)],
        "input_slice": [16 + k, 19 + k],
        "label_kind": "3mv",
        "train_label_source": "archive_3mv",
        "godas_label_file": "GODAS.label.12mn_3mv.1982_2017.nc",
        "cross_year": False,
        "n_train": {"CMIP5": 2961, "SODA": 100},
        "dropped_rows": {"CMIP5": 0, "SODA": 0, "rule": "none"},
        "train_mse": {"pre": [0.5] * 24, "post": [0.3] * 10, "scratch": [0.4] * 10},
        "parameters": 100,
        "weights": {"pre": "pre.pt", "post": "post.pt", "scratch": "scratch.pt"},
        "weights_saved_before_eval": True,
        "code_sha256": {name: digest for name in _REF_CODE_KEYS_4},
        "pre_batch_size": 128,
        "ft_batch_size": 20,
        "pre_epochs": 24,
        "ft_epochs": 10,
        "n_eval": 34,
        "months": 3,
        "pre_lr": 0.002,
        "ft_lr": 0.0005,
        "weight_decay": 0.0001,
        "grad_clip": 1.0,
    }


def _write_reference_tree(
    ref_root: Path,
    ocean_seed: int,
    truth_np: Any,
    p_ref_np: Any,
    code_hex: Optional[str] = None,
) -> None:
    ref_root.mkdir(parents=True, exist_ok=True)
    for month in range(1, 13):
        rdir = ref_root / _ref_run_name(7, month, ocean_seed)
        rdir.mkdir(parents=True, exist_ok=True)
        for wf in ("pre.pt", "post.pt", "scratch.pt"):
            (rdir / wf).write_bytes(b"w")
        manifest = _make_reference_manifest(month, ocean_seed, code_hex=code_hex)
        (rdir / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
        csv_path = rdir / "predictions.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(["year", "truth", "pre", "post", "scratch"])
            for yi in range(mmt.NUM_YEARS):
                row_i = yi * 12 + (month - 1)
                tv = float(truth_np[row_i])
                pv = float(p_ref_np[row_i])
                writer.writerow(
                    [
                        mmt.START_YEAR + yi,
                        f"{tv:.10g}",
                        f"{pv - 0.1:.10g}",
                        f"{pv:.10g}",
                        f"{pv + 0.1:.10g}",
                    ]
                )


class _FallbackScoreGrid:
    """Minimal fallback ONLY used when scripts.score_grid cannot import (no scipy)."""

    WEIGHT_FILES = ("pre.pt", "post.pt", "scratch.pt")

    @staticmethod
    def run_name(lead: int, month: int, seed: int) -> str:
        return _ref_run_name(lead, month, seed)

    @staticmethod
    def task_id(lead: int, month: int, seed: int) -> int:
        return _ref_task_id(lead, month, seed)

    @staticmethod
    def _check_one_run(
        run_dir: Path, lead: int, month: int, seed: int, tid: int
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Tuple[str, str]]:
        run_json = run_dir / "run.json"
        if not run_json.is_file():
            if (run_dir / "failed.json").is_file():
                raise ValueError("failed run")
            raise ValueError("run.json missing")
        info = json.loads(run_json.read_text(encoding="utf-8"))
        if (
            info.get("lead") != lead
            or info.get("month") != month
            or info.get("seed") != seed
            or info.get("task_id") != tid
        ):
            raise ValueError("manifest id mismatch")
        if (
            info.get("schema_version") != "grid_v1"
            or info.get("status") != "completed"
            or info.get("smoke") is not False
        ):
            raise ValueError("manifest header mismatch")
        for wf in _FallbackScoreGrid.WEIGHT_FILES:
            p = run_dir / wf
            if not p.is_file() or p.stat().st_size <= 0:
                raise ValueError(f"missing weight {wf}")
        pred_path = run_dir / "predictions.csv"
        with pred_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        if not rows or rows[0] != ["year", "truth", "pre", "post", "scratch"] or len(rows) != 35:
            raise ValueError("bad predictions.csv")
        years = [int(r[0]) for r in rows[1:]]
        if years != list(range(1984, 2018)):
            raise ValueError("predictions.csv years mismatch")
        pred = {}
        for idx, col in enumerate(("truth", "pre", "post", "scratch"), start=1):
            arr = np.array([float(r[idx]) for r in rows[1:]], dtype=np.float64)
            if not np.isfinite(arr).all():
                raise ValueError(f"non-finite {col}")
            pred[col] = arr
        return info, pred, (_sha256_file(run_json), _sha256_file(pred_path))


def _get_score_grid() -> Any:
    return _REAL_SCORE_GRID if HAS_SCORE_GRID else _FallbackScoreGrid


def _make_fake_backbone(
    seed: int = 0, decode_offset: float = 0.0, watch_adapters: Optional[Path] = None
) -> Any:
    class _FakeBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(1000 + seed)
                self.enc = nn.Linear(2 * 24 * 72, 32)
                self.dec_w = nn.Linear(32, 16)
                self.dec_out = nn.Linear(16, 1)
            self.decode_offset = float(decode_offset)
            self.watch_adapters = watch_adapters
            self.token_records: List[Dict[str, Any]] = []

        def tokens(self, x: Any, m: Any) -> Any:
            saved = self.watch_adapters.is_file() if self.watch_adapters is not None else None
            row_ids = [int(round(v)) for v in x[:, 0, 0, 0, 0].detach().cpu().tolist()]
            self.token_records.append(
                {
                    "batch_size": int(x.shape[0]),
                    "no_grad": not torch.is_grad_enabled(),
                    "inference_mode": torch.is_inference_mode_enabled(),
                    "row_ids": row_ids,
                    "adapters_exists": saved,
                }
            )
            b = x.shape[0]
            flat = x.reshape(b, 3, -1)
            m_feat = (m.to(dtype=x.dtype) / 12.0).reshape(b, 1, 1)
            return torch.tanh(self.enc(flat) + m_feat)

        def decode(self, z: Any) -> Any:
            h = torch.tanh(self.dec_w(z.mean(dim=1)))
            return self.dec_out(h).squeeze(-1) + self.decode_offset

    model = _FakeBackbone()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _make_fake_modules(
    fields: Dict[str, Any], aux: Dict[str, Any], phys: Dict[str, Any], backbone: Any
) -> Tuple[Any, Any, Any]:
    fields_mod = types.SimpleNamespace(
        load_fields=lambda _path: fields,
        make_fold=lambda _fields, test_year: {
            "train": np.arange(0, (test_year - 1985) * 12, dtype=np.int64),
            "test": np.arange((test_year - 1984) * 12, (test_year - 1983) * 12, dtype=np.int64),
            "slp": aux["slp"],
            "olr": aux["olr"],
            "olr5": aux["olr5"],
            "soi": aux["soi"],
        },
    )
    phys_fields_mod = types.SimpleNamespace(
        load_physical=lambda _path: phys,
        make_physical_fold=lambda _phys, test_year: {
            "train": np.arange(0, (test_year - 1985) * 12, dtype=np.int64),
            "test": np.arange((test_year - 1984) * 12, (test_year - 1983) * 12, dtype=np.int64),
            "wind": phys["wind"],
            "days": phys["days"],
            "salt": phys["salt"],
        },
    )
    pooled_mod = types.SimpleNamespace(load_frozen=lambda _seed_dir, expected_seed=None: backbone)
    return fields_mod, phys_fields_mod, pooled_mod


def _make_sentinel_inputs(base: Path) -> Tuple[Path, Path, Path, Path, Dict[str, Path]]:
    fp = base / "fields.npz"
    pfp = base / "physical_fields.npz"
    fp.write_bytes(b"fields")
    pfp.write_bytes(b"phys")
    pooled = _make_pooled_dir(base, 42)
    ref = base / "ref"
    ref.mkdir(parents=True, exist_ok=True)
    return fp, pfp, pooled, ref, _make_fake_code_files(base)


def _read_pred_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _assert_no_leaks(text: str, extra_paths: Tuple[str, ...] = ()) -> None:
    for bad in extra_paths:
        assert bad not in text, f"leaked path substring: {bad!r}"
    assert _WIN_PATH_RE.search(text) is None, f"leaked Windows path in {text!r}"
    try:
        user = getpass.getuser()
    except Exception:
        user = ""
    if user and len(user) >= 2:
        pat = re.compile(r"(?<![A-Za-z0-9])" + re.escape(user) + r"(?![A-Za-z0-9])")
        assert pat.search(text) is None, f"leaked username in {text!r}"


class TestPurePython(unittest.TestCase):
    def test_constants_and_cli_parser(self) -> None:
        self.assertEqual(sr.SCHEMA_VERSION, "seasonal-residual-run-v1")
        self.assertEqual(sr.ADAPTERS_SCHEMA_VERSION, "seasonal-residual-adapters-v1")
        self.assertEqual(sr.VARIANTS, ("ocean", "joint", "both", "shift", "both_shift"))
        self.assertEqual(sr.PHYSICAL_VARIANTS, frozenset(("both", "both_shift")))
        self.assertEqual(sr.EXTRA_CODE_BASENAMES, ("seasonal_residual.py", "score_grid.py"))
        self.assertEqual(sr.TRUTH_TOL, 1e-6)

        parser = sr._build_parser()
        args = parser.parse_args(
            [
                "--task-id",
                "3",
                "--fields",
                "f.npz",
                "--physical-fields",
                "p.npz",
                "--pooled",
                "pooled",
                "--reference",
                "ref",
                "--out-root",
                "out",
            ]
        )
        self.assertEqual(args.task_id, 3)
        self.assertEqual(args.threads, 1)
        self.assertFalse(args.smoke)
        self.assertEqual(args.micro_batch_size, 0)

        args_opt = parser.parse_args(
            [
                "--task-id",
                "0",
                "--fields",
                "f.npz",
                "--physical-fields",
                "p.npz",
                "--pooled",
                "pooled",
                "--reference",
                "ref",
                "--out-root",
                "out",
                "--threads",
                "2",
                "--smoke",
                "--micro-batch-size",
                "16",
            ]
        )
        self.assertEqual(args_opt.threads, 2)
        self.assertTrue(args_opt.smoke)
        self.assertEqual(args_opt.micro_batch_size, 16)

        with self.assertRaises(SystemExit):
            parser.parse_args(["--task-id", "0"])

    def test_resolve_code_sha256_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfiles = _make_fake_code_files(Path(td))
            digests = sr._resolve_code_sha256(cfiles)
            self.assertEqual(set(digests.keys()), set(_CODE_KEYS_9))
            for val in digests.values():
                self.assertTrue(mmt._is_sha256_hex(val))
            bad = dict(cfiles)
            bad.pop("score_grid.py")
            with self.assertRaises(ValueError):
                sr._resolve_code_sha256(bad)
            with self.assertRaises(ValueError):
                sr._resolve_code_sha256(["not", "a", "mapping"])  # type: ignore[arg-type]

    def test_overwrite_refusal_and_protected_out_root(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            fp, pfp, pooled, ref, cfiles = _make_sentinel_inputs(base)
            out_root = base / "out"
            task_name = mmt.format_task_name(2000, 42, 101)

            for smoke, task_dir in (
                (False, out_root / task_name),
                (True, out_root / "smoke" / task_name),
            ):
                task_dir.mkdir(parents=True, exist_ok=True)
                sentinel = task_dir / "keep.txt"
                sentinel.write_text("sentinel", encoding="utf-8")
                with self.assertRaises(FileExistsError):
                    sr.run_task(0, fp, pfp, pooled, ref, out_root, smoke=smoke, code_files=cfiles)
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "sentinel")
                self.assertFalse((task_dir / "failed.json").exists())

            for bad_out in (sr.REPO_ROOT, sr.REPO_ROOT / "scripts"):
                with self.assertRaises(ValueError):
                    sr.run_task(0, fp, pfp, pooled, ref, bad_out, code_files=cfiles)

            for bad_kw in (
                {"threads": 0},
                {"threads": True},
                {"micro_batch_size": -1},
                {"smoke": 1},
            ):
                with self.assertRaises(ValueError):
                    sr.run_task(0, fp, pfp, pooled, ref, out_root, code_files=cfiles, **bad_kw)


@unittest.skipUnless(HAS_NUMPY and HAS_TORCH, "requires numpy and torch")
class TestSeasonalResidual(unittest.TestCase):
    def test_residual_formula_precision_and_step1_loss(self) -> None:
        for p_scale, f_offset in ((1e-3, 1e3), (1e3, 1e-3)):
            backbone = _make_fake_backbone(seed=1, decode_offset=f_offset)
            z = torch.randn(16, 3, 32)
            with torch.no_grad():
                f_base = backbone.decode(z)
            p_base = torch.randn(16) * p_scale
            scale = real_mm_mod.train_scale(z)
            adapter = real_mm_mod.FusionAdapter("joint", init_seed=101)
            slp = torch.randn(16, 3, 9, 39)
            olr = torch.randn(16, 3, 17, 77)
            olr5 = torch.randn(16, 3, 9, 39)
            soi = torch.randn(16, 3, 1)
            adapter.eval()
            with torch.no_grad():
                z_out, delta, pred = sr._forward_residual_validate(
                    torch,
                    backbone,
                    adapter,
                    z,
                    f_base,
                    p_base,
                    slp,
                    olr,
                    olr5,
                    soi,
                    scale,
                    16,
                    "chk",
                )
            self.assertTrue(torch.equal(z_out, z))
            self.assertEqual(float(delta.abs().max().item()), 0.0)
            self.assertTrue(torch.equal(pred, p_base))

        # Verify step-1 train loss == MSE(P_train, y_train) and pred differs from f(Adapter(z)).
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            fields, aux, phys, p_ref = _make_synthetic_arrays(seed=11)
            fp, pfp, pooled, _, cfiles = _make_sentinel_inputs(base)
            ref = base / "ref"
            _write_reference_tree(ref, 42, fields["truth"], p_ref)
            backbone = _make_fake_backbone(seed=2, decode_offset=5.0)
            fm, pfm, pm = _make_fake_modules(fields, aux, phys, backbone)
            recorded_losses: List[float] = []
            orig_mse = torch.nn.functional.mse_loss

            def _spy_mse(inp: Any, tgt: Any, *args: Any, **kwargs: Any) -> Any:
                out = orig_mse(inp, tgt, *args, **kwargs)
                recorded_losses.append(float(out.detach().item()))
                return out

            torch.nn.functional.mse_loss = _spy_mse  # type: ignore[assignment]
            try:
                sr.run_task(
                    0,
                    fp,
                    pfp,
                    pooled,
                    ref,
                    base / "out",
                    smoke=True,
                    fields_mod=fm,
                    pooled_mod=pm,
                    multimodal_mod=real_mm_mod,
                    physical_fields_mod=pfm,
                    physical_mod=real_phys_mod,
                    score_grid_mod=_get_score_grid(),
                    code_files=cfiles,
                )
            finally:
                torch.nn.functional.mse_loss = orig_mse  # type: ignore[assignment]

            n_train = (2000 - 1985) * 12
            expected_step1 = float(np.mean((p_ref[:n_train] - fields["truth"][:n_train]) ** 2))
            # 5 variants x 2 smoke steps = 10 calls; step 1 of each variant is indices 0,2,4,6,8.
            self.assertEqual(len(recorded_losses), 10)
            for idx in (0, 2, 4, 6, 8):
                self.assertAlmostEqual(recorded_losses[idx], expected_step1, places=6)

            rows = _read_pred_csv(
                base / "out" / "smoke" / mmt.format_task_name(2000, 42, 101) / "predictions.csv"
            )
            raw_preds = np.array(
                [float(r["pred"]) for r in rows if r["variant"] == "raw"], dtype=np.float32
            )
            # With decode_offset=5.0, residual raw predictions equal P_test, far from f(z_test).
            np.testing.assert_allclose(raw_preds, p_ref[16 * 12 : 17 * 12], rtol=1e-6, atol=1e-6)

    def test_reference_alignment_isolation_and_rejections(self) -> None:
        fields, aux, phys, p_ref = _make_synthetic_arrays(seed=13)
        sg = _get_score_grid()
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ref = base / "ref"
            _write_reference_tree(ref, 42, fields["truth"], p_ref)
            # Poison seed 43 with NaNs; loading seed 42 must ignore seed 43 completely.
            _write_reference_tree(ref, 43, fields["truth"], np.full_like(p_ref, np.nan))
            loaded_p, sha_map, max_dev = sr._load_reference_forecasts(
                np, sg, ref, 42, fields["truth"], fields["year"], fields["month"]
            )
            np.testing.assert_allclose(loaded_p, p_ref, rtol=1e-6, atol=1e-6)
            self.assertEqual(len(sha_map), 12)
            self.assertLessEqual(max_dev, sr.TRUTH_TOL)

            # Rejection checks on mutated copies.
            def _fresh(name: str) -> Path:
                d = base / name
                _write_reference_tree(d, 42, fields["truth"], p_ref)
                return d

            # 1. failed.json alongside run.json
            d1 = _fresh("r_failed")
            (d1 / _ref_run_name(7, 3, 42) / "failed.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                sr._load_reference_forecasts(
                    np, sg, d1, 42, fields["truth"], fields["year"], fields["month"]
                )

            # 2. wrong seed / month / lead in run.json
            for field, val in (("seed", 43), ("month", 2), ("lead", 6)):
                d2 = _fresh(f"r_bad_{field}")
                rj = d2 / _ref_run_name(7, 1, 42) / "run.json"
                info = json.loads(rj.read_text(encoding="utf-8"))
                info[field] = val
                rj.write_text(json.dumps(info), encoding="utf-8")
                with self.assertRaises(ValueError):
                    sr._load_reference_forecasts(
                        np, sg, d2, 42, fields["truth"], fields["year"], fields["month"]
                    )

            # 3. missing weight file
            d3 = _fresh("r_noweight")
            (d3 / _ref_run_name(7, 4, 42) / "post.pt").unlink()
            with self.assertRaises(ValueError):
                sr._load_reference_forecasts(
                    np, sg, d3, 42, fields["truth"], fields["year"], fields["month"]
                )

            # 4. truth mismatch vs fields["truth"]
            d4 = _fresh("r_truth")
            bad_truth = fields["truth"].copy()
            bad_truth[0] += 0.01
            with self.assertRaises(ValueError):
                sr._load_reference_forecasts(
                    np, sg, d4, 42, bad_truth, fields["year"], fields["month"]
                )

            # 5. wrong year ordering in predictions.csv
            d5 = _fresh("r_years")
            pc = d5 / _ref_run_name(7, 5, 42) / "predictions.csv"
            lines = pc.read_text(encoding="utf-8").splitlines()
            lines[1], lines[2] = lines[2], lines[1]
            pc.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                sr._load_reference_forecasts(
                    np, sg, d5, 42, fields["truth"], fields["year"], fields["month"]
                )

            # 6. non-finite JSON constant in run.json
            d6 = _fresh("r_nanjson")
            rj = d6 / _ref_run_name(7, 6, 42) / "run.json"
            rj.write_text(rj.read_text(encoding="utf-8").replace("0.5", "NaN", 1), encoding="utf-8")
            with self.assertRaises(ValueError):
                sr._load_reference_forecasts(
                    np, sg, d6, 42, fields["truth"], fields["year"], fields["month"]
                )

            # 7. inconsistent code_sha256 across months
            d7 = _fresh("r_codesplit")
            rj = d7 / _ref_run_name(7, 7, 42) / "run.json"
            info = json.loads(rj.read_text(encoding="utf-8"))
            info["code_sha256"]["train_grid.py"] = "b" * 64
            rj.write_text(json.dumps(info), encoding="utf-8")
            with self.assertRaises(ValueError):
                sr._load_reference_forecasts(
                    np, sg, d7, 42, fields["truth"], fields["year"], fields["month"]
                )

            # 8. mismatched train_idx/test_idx between fields and physical_fields
            fp, pfp, pooled, _, cfiles = _make_sentinel_inputs(base)
            fm, pfm, pm = _make_fake_modules(fields, aux, phys, _make_fake_backbone(seed=3))
            bad_pfm = types.SimpleNamespace(
                load_physical=pfm.load_physical,
                make_physical_fold=lambda _p, test_year: {
                    "train": np.arange(1, (test_year - 1985) * 12, dtype=np.int64),
                    "test": np.arange(
                        (test_year - 1984) * 12, (test_year - 1983) * 12, dtype=np.int64
                    ),
                    "wind": phys["wind"],
                    "days": phys["days"],
                    "salt": phys["salt"],
                },
            )
            with self.assertRaises(ValueError):
                sr.run_task(
                    0,
                    fp,
                    pfp,
                    pooled,
                    ref,
                    base / "out_bad_idx",
                    smoke=True,
                    fields_mod=fm,
                    pooled_mod=pm,
                    multimodal_mod=real_mm_mod,
                    physical_fields_mod=bad_pfm,
                    physical_mod=real_phys_mod,
                    score_grid_mod=sg,
                    code_files=cfiles,
                )

            # 9. symlinked reference file (skip only if OS forbids symlinks)
            d9 = _fresh("r_sym")
            target = d9 / _ref_run_name(7, 8, 42) / "post.pt"
            backup = base / "post_target.pt"
            backup.write_bytes(target.read_bytes())
            target.unlink()
            try:
                os.symlink(str(backup), str(target))
            except (OSError, NotImplementedError):
                self.skipTest("symlinks unavailable on this platform")
            with self.assertRaises(ValueError):
                sr._load_reference_forecasts(
                    np, sg, d9, 42, fields["truth"], fields["year"], fields["month"]
                )

    @unittest.skipUnless(HAS_SCORE_GRID, "requires scripts.score_grid (scipy)")
    def test_real_score_grid_accepts_synthetic_reference(self) -> None:
        fields, _, _, p_ref = _make_synthetic_arrays(seed=17)
        with tempfile.TemporaryDirectory() as td:
            ref = Path(td) / "ref"
            _write_reference_tree(ref, 42, fields["truth"], p_ref)
            loaded_p, sha_map, _ = sr._load_reference_forecasts(
                np, _REAL_SCORE_GRID, ref, 42, fields["truth"], fields["year"], fields["month"]
            )
            np.testing.assert_allclose(loaded_p, p_ref, rtol=1e-6, atol=1e-6)
            self.assertEqual(len(sha_map), 12)

    def test_shift_masks_train_and_test(self) -> None:
        fields, aux, phys, p_ref = _make_synthetic_arrays(seed=19)
        train_idx = np.arange(0, 180, dtype=np.int64)
        test_idx = np.arange(192, 204, dtype=np.int64)
        spy_calls: List[Tuple[str, bool, Tuple[Any, ...], Optional[Tuple[Any, Any, Any]]]] = []

        class _SpyFusion(real_mm_mod.FusionAdapter):
            def forward(
                self,
                z: Any,
                slp: Any,
                olr: Any,
                olr5: Any,
                soi: Any,
                scale: Any,
                extra_tokens: Any = None,
            ) -> Any:
                spy_calls.append(
                    (
                        self.variant,
                        self.training,
                        (
                            slp.detach().clone(),
                            olr.detach().clone(),
                            olr5.detach().clone(),
                            soi.detach().clone(),
                        ),
                        None,
                    )
                )
                return super().forward(z, slp, olr, olr5, soi, scale, extra_tokens=extra_tokens)

        class _SpyPhysical(real_phys_mod.PhysicalAdapter):
            def forward(
                self,
                z: Any,
                slp: Any,
                olr: Any,
                olr5: Any,
                soi: Any,
                scale: Any,
                wind: Any,
                days: Any,
                salt: Any,
            ) -> Any:
                spy_calls.append(
                    (
                        self.variant,
                        self.training,
                        (
                            slp.detach().clone(),
                            olr.detach().clone(),
                            olr5.detach().clone(),
                            soi.detach().clone(),
                        ),
                        (wind.detach().clone(), days.detach().clone(), salt.detach().clone()),
                    )
                )
                return super().forward(z, slp, olr, olr5, soi, scale, wind, days, salt)

        spy_mm = types.SimpleNamespace(
            VARIANTS=real_mm_mod.VARIANTS,
            FusionAdapter=_SpyFusion,
            train_scale=real_mm_mod.train_scale,
        )
        spy_phys = types.SimpleNamespace(
            PHYSICAL_VARIANTS=real_phys_mod.PHYSICAL_VARIANTS, PhysicalAdapter=_SpyPhysical
        )
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            fp, pfp, pooled, _, cfiles = _make_sentinel_inputs(base)
            ref = base / "ref"
            _write_reference_tree(ref, 42, fields["truth"], p_ref)
            fm, pfm, pm = _make_fake_modules(fields, aux, phys, _make_fake_backbone(seed=4))
            sr.run_task(
                0,
                fp,
                pfp,
                pooled,
                ref,
                base / "out",
                smoke=True,
                fields_mod=fm,
                pooled_mod=pm,
                multimodal_mod=spy_mm,
                physical_fields_mod=pfm,
                physical_mod=spy_phys,
                score_grid_mod=_get_score_grid(),
                code_files=cfiles,
            )

        atm_tr = tuple(torch.from_numpy(aux[k][train_idx]) for k in ("slp", "olr", "olr5", "soi"))
        atm_tr_sh = tuple(torch.roll(t, 12, 0) for t in atm_tr)
        atm_te = tuple(torch.from_numpy(aux[k][test_idx]) for k in ("slp", "olr", "olr5", "soi"))
        ph_tr = (
            torch.from_numpy(phys["wind"][train_idx]),
            torch.from_numpy(phys["days"][train_idx]),
            torch.from_numpy(phys["salt"][train_idx]),
        )
        ph_tr_sh = tuple(torch.roll(t, 12, 0) for t in ph_tr)
        ph_te = (
            torch.from_numpy(phys["wind"][test_idx]),
            torch.from_numpy(phys["days"][test_idx]),
            torch.from_numpy(phys["salt"][test_idx]),
        )

        for var, is_train, atm_seen, ph_seen in spy_calls:
            if is_train or atm_seen[0].shape[0] == 180:
                if var == "shift":
                    for a_s, a_exp, a_orig in zip(atm_seen, atm_tr_sh, atm_tr):
                        self.assertTrue(torch.equal(a_s, a_exp))
                        self.assertFalse(torch.equal(a_s, a_orig))
                elif var == "both_shift":
                    for a_s, a_exp in zip(atm_seen, atm_tr):
                        self.assertTrue(torch.equal(a_s, a_exp))
                    assert ph_seen is not None
                    for p_s, p_exp, p_orig in zip(ph_seen, ph_tr_sh, ph_tr):
                        self.assertTrue(torch.equal(p_s, p_exp))
                        self.assertFalse(torch.equal(p_s, p_orig))
                elif var == "both":
                    for a_s, a_exp in zip(atm_seen, atm_tr):
                        self.assertTrue(torch.equal(a_s, a_exp))
                    assert ph_seen is not None
                    for p_s, p_exp in zip(ph_seen, ph_tr):
                        self.assertTrue(torch.equal(p_s, p_exp))
                else:
                    for a_s, a_exp in zip(atm_seen, atm_tr):
                        self.assertTrue(torch.equal(a_s, a_exp))
            elif atm_seen[0].shape[0] == 12:
                for a_s, a_exp in zip(atm_seen, atm_te):
                    self.assertTrue(torch.equal(a_s, a_exp))
                if ph_seen is not None:
                    for p_s, p_exp in zip(ph_seen, ph_te):
                        self.assertTrue(torch.equal(p_s, p_exp))

    def test_gradient_flow_and_frozen_backbone(self) -> None:
        backbone = _make_fake_backbone(seed=5)
        snap = {k: v.detach().clone() for k, v in backbone.state_dict().items()}
        z = torch.randn(16, 3, 32)
        with torch.no_grad():
            f_base = backbone.decode(z).detach()
        p_base = torch.randn(16)
        y = torch.randn(16)
        scale = real_mm_mod.train_scale(z)
        slp, olr, olr5, soi = (
            torch.randn(16, 3, 9, 39),
            torch.randn(16, 3, 17, 77),
            torch.randn(16, 3, 9, 39),
            torch.randn(16, 3, 1),
        )
        days = torch.full((16, 3), 30, dtype=torch.long)
        wind = torch.randn(16, 3, 31, 8)
        wind[:, :, 30:, :] = 0.0
        salt = torch.randn(16, 3, 2, 11, 31)

        for adapter, phys_in, prefixes in (
            (
                real_mm_mod.FusionAdapter("joint", 101),
                None,
                ("out_proj", "query_proj", "slp_encoder", "olr_encoder", "soi_encoder"),
            ),
            (
                real_phys_mod.PhysicalAdapter("both", 101),
                (wind, days, salt),
                (
                    "base.out_proj",
                    "base.query_proj",
                    "base.slp_encoder",
                    "base.olr_encoder",
                    "base.soi_encoder",
                    "wind_encoder",
                    "salt_encoder",
                ),
            ),
        ):
            opt = torch.optim.AdamW(adapter.parameters(), lr=mmt.LR, weight_decay=mmt.WEIGHT_DECAY)
            # Step 1 updates zero-initialized out_proj; step 2 backprops non-zero grads upstream.
            for step_idx in range(2):
                opt.zero_grad(set_to_none=True)
                _, _, pred = sr._forward_residual_validate(
                    torch,
                    backbone,
                    adapter,
                    z,
                    f_base,
                    p_base,
                    slp,
                    olr,
                    olr5,
                    soi,
                    scale,
                    16,
                    "grad",
                    phys_in,
                )
                loss = torch.nn.functional.mse_loss(pred, y)
                loss.backward()
                if step_idx == 0:
                    opt.step()
            named = dict(adapter.named_parameters())
            for pref in prefixes:
                grads = [
                    v.grad for k, v in named.items() if k.startswith(pref) and v.grad is not None
                ]
                self.assertTrue(grads and all(bool(torch.isfinite(g).all().item()) for g in grads))
                self.assertTrue(
                    any(float(g.abs().max().item()) > 0.0 for g in grads), f"zero grad for {pref}"
                )
            for t in (z, f_base, p_base):
                self.assertIsNone(t.grad)
            mmt._verify_backbone_unchanged(torch, backbone, snap, "grad_test")

    def test_end_to_end_smoke_and_formal_boundary_and_replay(self) -> None:
        fields, aux, phys, p_ref = _make_synthetic_arrays(seed=23)
        train_set = set(range(0, 180))
        test_set = set(range(192, 204))
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            fp, pfp, pooled, _, cfiles = _make_sentinel_inputs(base)
            ref = base / "ref"
            _write_reference_tree(ref, 42, fields["truth"], p_ref)
            out_root = base / "out"
            task_name = mmt.format_task_name(2000, 42, 101)

            for smoke, expected_rows in ((True, 72), (False, 192)):
                task_dir = (out_root / "smoke" / task_name) if smoke else (out_root / task_name)
                adapters_path = task_dir / "adapters.pt"
                backbone = _make_fake_backbone(seed=6, watch_adapters=adapters_path)
                fm, pfm, pm = _make_fake_modules(fields, aux, phys, backbone)
                meta = sr.run_task(
                    0,
                    fp,
                    pfp,
                    pooled,
                    ref,
                    out_root,
                    smoke=smoke,
                    fields_mod=fm,
                    pooled_mod=pm,
                    multimodal_mod=real_mm_mod,
                    physical_fields_mod=pfm,
                    physical_mod=real_phys_mod,
                    score_grid_mod=_get_score_grid(),
                    code_files=cfiles,
                )
                self.assertEqual(meta["schema_version"], sr.SCHEMA_VERSION)
                self.assertEqual(meta["adapters_schema"], sr.ADAPTERS_SCHEMA_VERSION)
                self.assertEqual(meta["prediction_rows"], expected_rows)
                self.assertEqual(len(meta["reference_sha256"]), 12)
                self.assertEqual(len(meta["code_sha256"]), 9)
                self.assertEqual(
                    meta["backbone_frozen_checks"],
                    {"loaded": True, "pre_save": True, "post_save": True, "post_replay": True},
                )

                # No test rows before adapters.pt exists; all token calls no_grad & not inference_mode & batch <= 32.
                pre_rows, post_rows = set(), set()
                for rec in backbone.token_records:
                    self.assertTrue(rec["no_grad"])
                    self.assertFalse(rec["inference_mode"])
                    self.assertLessEqual(rec["batch_size"], mmt.TOKEN_BATCH_SIZE)
                    if not rec["adapters_exists"]:
                        pre_rows.update(rec["row_ids"])
                    else:
                        post_rows.update(rec["row_ids"])
                self.assertEqual(pre_rows, train_set)
                self.assertEqual(post_rows, test_set)

                run_text = (task_dir / "run.json").read_text(encoding="utf-8")
                _assert_no_leaks(run_text, (str(base), str(Path.home())))

                rows = _read_pred_csv(task_dir / "predictions.csv")
                self.assertEqual(len(rows), expected_rows)
                raw_preds = np.array(
                    [float(r["pred"]) for r in rows if r["variant"] == "raw"], dtype=np.float32
                )
                np.testing.assert_allclose(raw_preds, p_ref[192:204], rtol=1e-6, atol=1e-6)

                # Reload with weights_only=True and confirm exact replay agreement.
                loaded = torch.load(str(adapters_path), map_location="cpu", weights_only=True)
                self.assertEqual(loaded["schema_version"], sr.ADAPTERS_SCHEMA_VERSION)
                with torch.no_grad():
                    z_te = backbone.tokens(
                        torch.from_numpy(fields["ocean"][192:204]),
                        torch.from_numpy(fields["month"][192:204]),
                    )
                    f_te = backbone.decode(z_te)
                p_te = torch.from_numpy(p_ref[192:204])
                atm_te = tuple(
                    torch.from_numpy(aux[k][192:204]) for k in ("slp", "olr", "olr5", "soi")
                )
                ph_te = (
                    torch.from_numpy(phys["wind"][192:204]),
                    torch.from_numpy(phys["days"][192:204]),
                    torch.from_numpy(phys["salt"][192:204]),
                )
                step = mmt.SMOKE_PRIMARY_STEP if smoke else mmt.PRIMARY_STEP
                for var in sr.VARIANTS:
                    ev = mmt._build_adapter(var, 101, real_mm_mod, real_phys_mod)
                    ev.load_state_dict(loaded["adapters"][var][step], strict=True)
                    ev.eval()
                    with torch.no_grad():
                        _, _, pr = sr._forward_residual_validate(
                            torch,
                            backbone,
                            ev,
                            z_te,
                            f_te,
                            p_te,
                            *atm_te,
                            loaded["scale"],
                            12,
                            "rep",
                            ph_te if var in sr.PHYSICAL_VARIANTS else None,
                        )
                    csv_vals = np.array(
                        [
                            float(r["pred"])
                            for r in rows
                            if r["variant"] == var and int(r["step"]) == step
                        ],
                        dtype=np.float32,
                    )
                    np.testing.assert_allclose(csv_vals, pr.numpy(), rtol=1e-6, atol=1e-6)

    def test_future_perturbation_invariance(self) -> None:
        fields_a, aux_a, phys_a, p_ref_a = _make_synthetic_arrays(seed=29)
        fields_b = {k: v.copy() for k, v in fields_a.items()}
        aux_b = {k: v.copy() for k, v in aux_a.items()}
        phys_b = {k: v.copy() for k, v in phys_a.items()}
        p_ref_b = p_ref_a.copy()

        # Perturb all future rows (year >= 2000 -> indices >= 192) consistently in fields + reference.
        fields_b["ocean"][192:] += 3.5
        fields_b["truth"][192:] += 2.0
        p_ref_b[192:] += 4.0
        for k in aux_b:
            aux_b[k][192:] -= 5.0
        phys_b["wind"][192:] += 2.5
        phys_b["salt"][192:] -= 2.5
        pad_mask = np.arange(31, dtype=np.int64)[None, None, :] >= phys_b["days"][:, :, None]
        phys_b["wind"][pad_mask] = 0.0

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            fp, pfp, pooled, _, cfiles = _make_sentinel_inputs(base)
            ref_a, ref_b = base / "ref_a", base / "ref_b"
            _write_reference_tree(ref_a, 42, fields_a["truth"], p_ref_a)
            _write_reference_tree(ref_b, 42, fields_b["truth"], p_ref_b)
            fm_a, pfm_a, pm_a = _make_fake_modules(
                fields_a, aux_a, phys_a, _make_fake_backbone(seed=8)
            )
            fm_b, pfm_b, pm_b = _make_fake_modules(
                fields_b, aux_b, phys_b, _make_fake_backbone(seed=8)
            )
            meta_a = sr.run_task(
                0,
                fp,
                pfp,
                pooled,
                ref_a,
                base / "out_a",
                smoke=True,
                fields_mod=fm_a,
                pooled_mod=pm_a,
                multimodal_mod=real_mm_mod,
                physical_fields_mod=pfm_a,
                physical_mod=real_phys_mod,
                score_grid_mod=_get_score_grid(),
                code_files=cfiles,
            )
            meta_b = sr.run_task(
                0,
                fp,
                pfp,
                pooled,
                ref_b,
                base / "out_b",
                smoke=True,
                fields_mod=fm_b,
                pooled_mod=pm_b,
                multimodal_mod=real_mm_mod,
                physical_fields_mod=pfm_b,
                physical_mod=real_phys_mod,
                score_grid_mod=_get_score_grid(),
                code_files=cfiles,
            )

            self.assertEqual(meta_a["train_losses"], meta_b["train_losses"])
            tn = mmt.format_task_name(2000, 42, 101)
            pa = torch.load(
                str(base / "out_a" / "smoke" / tn / "adapters.pt"),
                map_location="cpu",
                weights_only=True,
            )
            pb = torch.load(
                str(base / "out_b" / "smoke" / tn / "adapters.pt"),
                map_location="cpu",
                weights_only=True,
            )
            self.assertTrue(torch.equal(pa["scale"], pb["scale"]))
            for var in sr.VARIANTS:
                for step in pa["adapters"][var]:
                    for k in pa["adapters"][var][step]:
                        self.assertTrue(
                            torch.equal(pa["adapters"][var][step][k], pb["adapters"][var][step][k])
                        )
            rows_a = [
                float(r["pred"])
                for r in _read_pred_csv(base / "out_a" / "smoke" / tn / "predictions.csv")
            ]
            rows_b = [
                float(r["pred"])
                for r in _read_pred_csv(base / "out_b" / "smoke" / tn / "predictions.csv")
            ]
            self.assertNotEqual(rows_a, rows_b)

    def test_failure_writes_sanitized_failed_json(self) -> None:
        fields, aux, phys, p_ref = _make_synthetic_arrays(seed=31)
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            fp, pfp, pooled, _, cfiles = _make_sentinel_inputs(base)
            ref = base / "ref"
            _write_reference_tree(ref, 42, fields["truth"], p_ref)
            fm, _, pm = _make_fake_modules(fields, aux, phys, _make_fake_backbone(seed=9))
            user = getpass.getuser()

            def _boom(_phys: Any, _year: int) -> Any:
                raise RuntimeError(f"boom path={base} user={user}")

            bad_pfm = types.SimpleNamespace(load_physical=lambda _p: phys, make_physical_fold=_boom)
            with self.assertRaises(RuntimeError):
                sr.run_task(
                    0,
                    fp,
                    pfp,
                    pooled,
                    ref,
                    base / "out",
                    smoke=True,
                    fields_mod=fm,
                    pooled_mod=pm,
                    multimodal_mod=real_mm_mod,
                    physical_fields_mod=bad_pfm,
                    physical_mod=real_phys_mod,
                    score_grid_mod=_get_score_grid(),
                    code_files=cfiles,
                )
            task_dir = base / "out" / "smoke" / mmt.format_task_name(2000, 42, 101)
            self.assertFalse((task_dir / "run.json").exists())
            failed_text = (task_dir / "failed.json").read_text(encoding="utf-8")
            failed_obj = json.loads(failed_text)
            self.assertEqual(failed_obj["status"], "failed")
            self.assertEqual(failed_obj["stage"], "validate_physical_fold")
            _assert_no_leaks(failed_text, (str(base), str(Path.home())))


if __name__ == "__main__":
    unittest.main()
