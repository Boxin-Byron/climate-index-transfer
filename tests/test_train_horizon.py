"""Unit tests for scripts.train_horizon using synthetic inputs only.

Stdlib/contract tests run even when torch/numpy are absent. Torch-dependent
tests skip cleanly when torch is unavailable. Never touches real climate data.
"""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import train_horizon as th  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


def _issue_index(n_members: int, n_rows: int, first: int, stop: int):
    """Use scripts.horizon_data.issue_index when available, else exact NumPy equivalent."""
    try:
        from scripts import horizon_data
        return horizon_data.issue_index(n_members, n_rows, first, stop)
    except Exception:
        origins_1 = np.arange(12 * first + 2, 12 * stop + 23, dtype=np.int64)
        member = np.ascontiguousarray(np.repeat(np.arange(n_members, dtype=np.int64), origins_1.size))
        origin = np.ascontiguousarray(np.tile(origins_1, n_members))
        leads = np.arange(2, 24, dtype=np.int64)
        target_abs = origin[:, None] + leads[None, :] - 1
        raw_row = (target_abs - 24) // 12
        raw_month = target_abs % 12
        valid = np.ascontiguousarray((raw_row >= first) & (raw_row < stop), dtype=np.bool_)
        row = np.ascontiguousarray(np.where(valid, raw_row, np.int64(0)), dtype=np.int64)
        month = np.ascontiguousarray(np.where(valid, raw_month, np.int64(0)), dtype=np.int64)
        return member, origin, row, month, valid


def _make_synthetic_source(
    n_members: int, n_rows: int, seed: int, scale: float = 1.0,
) -> Tuple[Any, Any, Any]:
    rng = np.random.default_rng(seed)
    n_months = 12 * n_rows + 24
    fields = (rng.normal(0.0, 0.5, size=(n_members, n_months, 2, 24, 72)) * scale).astype(np.float32)
    labels = (rng.normal(0.0, 0.8, size=(n_members, n_rows, 12)) * scale).astype(np.float32)
    states = (rng.normal(0.3, 0.7, size=(n_members, n_months, 10)) * scale).astype(np.float32)
    return (
        np.ascontiguousarray(fields, dtype=np.float32),
        np.ascontiguousarray(labels, dtype=np.float32),
        np.ascontiguousarray(states, dtype=np.float32),
    )


class StubRecharge:
    """Deterministic lightweight physics stub recording every call for causality checks."""

    def __init__(self) -> None:
        self.fit_calls: List[Dict[str, Any]] = []
        self.forecast_calls: List[Dict[str, Any]] = []
        self.seasonal_calls: List[Tuple[int, ...]] = []

    def fit_operator(self, series: Any, variant: str = "xro") -> Any:
        arr = np.array(series, dtype=np.float64, copy=True)
        self.fit_calls.append({"shape": arr.shape, "variant": variant, "series": arr})
        v_scale = {"xro": 0.9, "ro": 0.6, "linear": 0.3}[variant]
        coeff = np.zeros((12, 10, 13), dtype=np.float64)
        coeff[:, :, 0] = v_scale * float(np.mean(arr[:, 0])) + 0.05
        return coeff

    def forecast(self, coeff: Any, initial: Any, origin: Any) -> Any:
        init_arr = np.array(initial, dtype=np.float64, copy=True)
        orig_arr = np.array(origin, dtype=np.int64, copy=True)
        self.forecast_calls.append({"initial": init_arr, "origin": orig_arr, "coeff_mean": float(coeff.mean())})
        steps = np.arange(1, 25, dtype=np.float64)[None, :, None]
        decay = np.exp(-0.08 * steps)
        phase = 0.05 * np.sin((orig_arr[:, None, None] + steps) * (np.pi / 6.0))
        traj = init_arr[:, None, :] * decay + phase + 0.1 * float(coeff[0, 0, 0])
        return np.ascontiguousarray(traj, dtype=np.float64)

    def seasonal(self, trajectory: Any) -> Any:
        traj = np.asarray(trajectory, dtype=np.float64)
        self.seasonal_calls.append(tuple(traj.shape))
        nino = traj[:, :, 0]
        seas = (nino[:, 0:22] + nino[:, 1:23] + nino[:, 2:24]) / 3.0
        return np.ascontiguousarray(seas, dtype=np.float32)


if torch is not None:

    class StubHorizonNet(nn.Module):
        """Tiny CPU-fast HorizonNet drop-in recording inputs and flags."""

        def __init__(self, local: bool, state: bool, season: bool = True) -> None:
            super().__init__()
            self.flags = (bool(local), bool(state), bool(season))
            self.field_proj = nn.Linear(6, 22)
            self.state_proj = nn.Linear(30, 22) if state else None
            self.season_emb = nn.Embedding(12, 22) if season else None
            self.local_scale = nn.Parameter(torch.ones(22)) if local else None
            self.seen_states: List[Any] = []

        def forward(self, x: Any, origin: Any, states: Any) -> Any:
            if x.ndim != 5 or x.shape[1:] != (3, 2, 24, 72):
                raise ValueError(f"Unexpected x shape {tuple(x.shape)}")
            if origin.ndim != 1 or origin.dtype != torch.long:
                raise ValueError(f"Unexpected origin {origin.shape}/{origin.dtype}")
            if states.ndim != 3 or states.shape[1:] != (3, 10):
                raise ValueError(f"Unexpected states shape {tuple(states.shape)}")
            self.seen_states.append(states.detach().cpu().numpy().copy())
            feat = x.mean(dim=(-2, -1)).reshape(x.shape[0], 6)
            out = self.field_proj(feat)
            if self.state_proj is not None:
                out = out + self.state_proj(states.reshape(states.shape[0], 30))
            if self.season_emb is not None:
                out = out + self.season_emb(torch.remainder(origin, 12))
            if self.local_scale is not None:
                out = out * self.local_scale
            return out


    class ComplexParamNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.real_w = nn.Parameter(torch.zeros(4))
            self.complex_w = nn.Parameter(torch.zeros(3, 2, dtype=torch.complex64))


# --------------------------------------------------------------------------- 1 & 2: stdlib tests
class TestCLIAndContract(unittest.TestCase):
    """Pure stdlib contract tests; must run even without torch or numpy."""

    def test_cli_accepts_all_variants_seeds_defaults_and_smoke(self) -> None:
        parser = th.build_arg_parser()
        for variant in th.VARIANTS:
            for seed in th.SEEDS:
                args = parser.parse_args(["--variant", variant, "--seed", str(seed)])
                self.assertEqual(args.variant, variant)
                self.assertEqual(args.seed, seed)
                self.assertEqual(args.data, Path("data"))
                self.assertEqual(args.out_root, Path("runs/horizon-v1"))
                self.assertFalse(args.smoke)

        smoke_args = parser.parse_args(
            ["--variant", "xro", "--seed", "43", "--data", "d", "--out-root", "o", "--smoke"]
        )
        self.assertEqual(smoke_args.data, Path("d"))
        self.assertEqual(smoke_args.out_root, Path("o"))
        self.assertTrue(smoke_args.smoke)

    def test_cli_rejects_invalid_variant_and_seed(self) -> None:
        parser = th.build_arg_parser()
        for bad in (
            ["--variant", "unknown", "--seed", "42"],
            ["--variant", "both", "--seed", "41"],
            ["--variant", "both", "--seed", "45"],
            ["--variant", "both"],
            ["--seed", "42"],
        ):
            with self.subTest(argv=bad):
                with self.assertRaises(SystemExit):
                    parser.parse_args(bad)

    def test_resolve_run_dir_formal_and_smoke(self) -> None:
        root = Path("runs/horizon-v1")
        self.assertEqual(th.resolve_run_dir(root, "xro", 42, False), root / "xro" / "S42")
        self.assertEqual(th.resolve_run_dir(root, "xro", 44, True), root / "smoke" / "xro" / "S44")
        with self.assertRaises(ValueError):
            th.resolve_run_dir(root, "bad", 42, False)
        with self.assertRaises(ValueError):
            th.resolve_run_dir(root, "both", 99, False)
        with self.assertRaises(ValueError):
            th.resolve_run_dir(root, "both", True, False)  # type: ignore[arg-type]

    def test_variant_flags_and_distill_mode(self) -> None:
        expected = {
            "blind": (False, False, False),
            "shared": (False, False, True),
            "local": (True, False, True),
            "state": (False, True, True),
            "both": (True, True, True),
            "ro": (True, True, True),
            "xro": (True, True, True),
            "shrink": (True, True, True),
            "linear": (True, True, True),
        }
        for variant, flags in expected.items():
            self.assertEqual(th.variant_flags(variant), flags)
            expected_mode = variant if variant in ("ro", "xro", "linear", "shrink") else None
            self.assertEqual(th.distill_mode(variant), expected_mode)
        with self.assertRaises(ValueError):
            th.variant_flags("nope")

    def test_lambda_schedules(self) -> None:
        expected_ft = [0.5, 0.375, 0.25, 0.125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        for v in ("blind", "shared", "local", "state", "both"):
            self.assertEqual(th.lambda_schedule(v, "pre", 24), [0.0] * 24)
            self.assertEqual(th.lambda_schedule(v, "dev", 10), [0.0] * 10)
            self.assertEqual(th.lambda_schedule(v, "post", 10), [0.0] * 10)
        for v in ("ro", "xro", "linear", "shrink"):
            self.assertEqual(th.lambda_schedule(v, "pre", 24), [0.5] * 24)
            self.assertEqual(th.lambda_schedule(v, "dev", 10), expected_ft)
            self.assertEqual(th.lambda_schedule(v, "post", 10), expected_ft)
            self.assertEqual(th.lambda_schedule(v, "dev", 1), [0.5])
        with self.assertRaises(ValueError):
            th.lambda_schedule("xro", "bad", 1)
        with self.assertRaises(ValueError):
            th.lambda_schedule("xro", "pre", 0)
        with self.assertRaises(ValueError):
            th.lambda_schedule("xro", "pre", True)  # type: ignore[arg-type]

    def test_existing_directory_raises_without_touching_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir)
            existing = th.resolve_run_dir(out_root, "both", 42, False)
            existing.mkdir(parents=True, exist_ok=False)
            sentinel = existing / "sentinel.txt"
            sentinel.write_text("do-not-touch", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                th.run_horizon("both", 42, Path(tmpdir), out_root, smoke=False)

            self.assertEqual(sorted(p.name for p in existing.iterdir()), ["sentinel.txt"])
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "do-not-touch")
            self.assertFalse((existing / "failed.json").exists())

    def test_custom_splits_validation_rejects_leakage_and_bad_bounds_before_mkdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "runs"
            run_dir = th.resolve_run_dir(out_root, "both", 42, False)
            leak_cases = (
                {"soda_dev_train": (0, 10), "soda_dev_val": (12, 15)},  # vf == ds + 2
                {"soda_dev_train": (0, 10), "soda_dev_val": (11, 15)},  # vf == ds + 1
                {"soda_dev_train": (0, 10), "soda_dev_val": (10, 15)},  # vf == ds
                {"soda_dev_train": (0, 75)},  # ds=75 vs default vf=77 (ds + 2)
            )
            for bad_splits in leak_cases:
                with self.subTest(leak=bad_splits):
                    with self.assertRaises(ValueError) as ctx:
                        th.run_horizon("both", 42, Path(tmpdir), out_root, splits=bad_splits)
                    msg = str(ctx.exception)
                    self.assertIn("12*ds+25", msg)
                    self.assertIn("12*vf", msg)
                    self.assertIn("vf >= ds + 3", msg)
                    self.assertFalse(run_dir.exists())

            malformed_cases: Tuple[Any, ...] = (
                {"unknown_key": (0, 5)},
                {"cmip": [0, 6]},
                {"cmip": (0,)},
                {"cmip": (0, 6, 12)},
                {"cmip": (False, 6)},
                {"cmip": (0, True)},
                {"cmip": (0.0, 6)},
                {"cmip": (-1, 6)},
                {"cmip": (6, 6)},
                {"cmip": (7, 6)},
                [("cmip", (0, 6))],
            )
            for bad_splits in malformed_cases:
                with self.subTest(malformed=bad_splits):
                    with self.assertRaises(ValueError):
                        th.run_horizon("both", 42, Path(tmpdir), out_root, splits=bad_splits)
                    self.assertFalse(run_dir.exists())

            ok = th._resolve_splits({"soda_dev_train": (0, 10), "soda_dev_val": (13, 16)})
            self.assertEqual(ok["soda_dev_train"], (0, 10))
            self.assertEqual(ok["soda_dev_val"], (13, 16))


# --------------------------------------------------------------------------- 3, 4, 5: numerics
@unittest.skipIf(torch is None or np is None, "torch is not installed")
class TestModelAndBatchNumerics(unittest.TestCase):
    def test_identical_initial_weights_for_full_variants(self) -> None:
        full_variants = ("both", "ro", "xro", "shrink", "linear")
        for seed in th.SEEDS:
            ref_model, ref_n = th.build_model(StubHorizonNet, "both", seed)
            ref_sd = ref_model.state_dict()
            for v in full_variants[1:]:
                model, n_params = th.build_model(StubHorizonNet, v, seed)
                self.assertEqual(n_params, ref_n)
                sd = model.state_dict()
                self.assertEqual(list(sd.keys()), list(ref_sd.keys()))
                for k in ref_sd:
                    self.assertTrue(torch.equal(sd[k], ref_sd[k]), f"Mismatch on {v} seed={seed} key={k}")

    def test_count_parameters_handles_complex(self) -> None:
        net = ComplexParamNet()
        # 4 real + 3*2 complex (2 real scalars each) = 4 + 12 = 16
        self.assertEqual(th.count_parameters(net), 16)

    def test_vectorized_gather_matches_explicit_slices_raw_states(self) -> None:
        fields, labels, states = _make_synthetic_source(3, 5, seed=11, scale=3.5)
        states = states + 12.5  # Deliberately unstandardized raw offset in degC.
        member, origin, row, month, valid = _issue_index(3, 5, 0, 5)

        idx = np.array([0, 7, 31, len(member) - 1, 12], dtype=np.int64)
        xb, sb, yb = th.gather_batch(
            torch.from_numpy(fields), torch.from_numpy(labels), torch.from_numpy(states),
            torch.from_numpy(member[idx]), torch.from_numpy(origin[idx]),
            torch.from_numpy(row[idx]), torch.from_numpy(month[idx]),
        )
        self.assertEqual(tuple(xb.shape), (len(idx), 3, 2, 24, 72))
        self.assertEqual(tuple(sb.shape), (len(idx), 3, 10))
        self.assertEqual(tuple(yb.shape), (len(idx), 22))
        for k, ii in enumerate(idx):
            m, o = int(member[ii]), int(origin[ii])
            np.testing.assert_array_equal(xb[k].numpy(), fields[m, o - 2 : o + 1])
            np.testing.assert_array_equal(sb[k].numpy(), states[m, o - 2 : o + 1])
            for j in range(22):
                if valid[ii, j]:
                    self.assertEqual(float(yb[k, j]), float(labels[m, row[ii, j], month[ii, j]]))

    def test_batch_loss_obs_physics_shrink_and_invalid_sentinels(self) -> None:
        pred = torch.tensor([[1.0, -2.0, 3.0], [0.5, 4.0, -1.5]], dtype=torch.float32, requires_grad=True)
        valid = torch.tensor([[True, False, True], [False, True, True]], dtype=torch.bool)
        y_obs = torch.tensor([[1.5, float("nan"), 2.0], [1e30, 3.0, -2.0]], dtype=torch.float32)
        y_dist = torch.tensor([[0.0, float("inf"), 1.0], [-1e30, 2.0, -1.0]], dtype=torch.float32)

        # Manual exact values on valid entries: pred=[1, 3, 4, -1.5], obs=[1.5, 2, 3, -2], dist=[0, 1, 2, -1].
        exp_obs = ((1.0 - 1.5) ** 2 + (3.0 - 2.0) ** 2 + (4.0 - 3.0) ** 2 + (-1.5 - (-2.0)) ** 2) / 4.0
        exp_dist = ((1.0 - 0.0) ** 2 + (3.0 - 1.0) ** 2 + (4.0 - 2.0) ** 2 + (-1.5 - (-1.0)) ** 2) / 4.0
        exp_shrink = (1.0 ** 2 + 3.0 ** 2 + 4.0 ** 2 + (-1.5) ** 2) / 4.0

        # 1) Supervised only
        loss, obs, dist = th.compute_batch_loss(pred, y_obs, valid, lam=0.0)
        self.assertIsNone(dist)
        self.assertAlmostEqual(float(loss.item()), exp_obs, places=6)
        self.assertAlmostEqual(float(obs.item()), exp_obs, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue(torch.equal(pred.grad[~valid], torch.zeros(2)))

        # 2) Physics distillation lam=0.375
        pred.grad = None
        lam = 0.375
        loss, obs, dist = th.compute_batch_loss(pred, y_obs, valid, lam=lam, y_distill=y_dist)
        self.assertAlmostEqual(float(obs.item()), exp_obs, places=6)
        self.assertAlmostEqual(float(dist.item()), exp_dist, places=6)
        self.assertAlmostEqual(float(loss.item()), (1.0 - lam) * exp_obs + lam * exp_dist, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue(torch.equal(pred.grad[~valid], torch.zeros(2)))

        # 3) Physics distillation with lam=0.0 -> gradient matches pure obs_mse only
        pred.grad = None
        loss0, _, dist0 = th.compute_batch_loss(pred, y_obs, valid, lam=0.0, y_distill=y_dist)
        self.assertAlmostEqual(float(loss0.item()), exp_obs, places=6)
        self.assertAlmostEqual(float(dist0.item()), exp_dist, places=6)
        loss0.backward()
        grad_lam0 = pred.grad.clone()
        pred.grad = None
        pure_loss, _, _ = th.compute_batch_loss(pred, y_obs, valid, lam=0.0)
        pure_loss.backward()
        self.assertTrue(torch.allclose(grad_lam0, pred.grad, atol=1e-7))

        # 4) Shrinkage target identically zero
        pred.grad = None
        loss_s, obs_s, dist_s = th.compute_batch_loss(pred, y_obs, valid, lam=0.25, shrink=True)
        self.assertAlmostEqual(float(dist_s.item()), exp_shrink, places=6)
        self.assertAlmostEqual(float(loss_s.item()), 0.75 * exp_obs + 0.25 * exp_shrink, places=6)
        loss_s.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue(torch.equal(pred.grad[~valid], torch.zeros(2)))

        # 5) All-invalid batch raises
        with self.assertRaises(ValueError):
            th.compute_batch_loss(pred, y_obs, torch.zeros_like(valid), lam=0.0)


# --------------------------------------------------------------------------- 6: causality & grid
@unittest.skipIf(np is None, "numpy is not installed")
class TestDistillationCausalityAndGrid(unittest.TestCase):
    def test_per_member_isolation_and_soda_dev_912_cutoff(self) -> None:
        # Multi-member isolation (no cross-member concatenation)
        _, _, cmip_states = _make_synthetic_source(2, 6, seed=21)
        member, origin, _, _, _ = _issue_index(2, 6, 0, 6)
        cutoff = 24 + 12 * 6
        rch1 = StubRecharge()
        t1 = th.build_distill_targets(cmip_states, member, origin, cutoff, "xro", rch1)
        self.assertEqual(len(rch1.fit_calls), 2)
        self.assertEqual(rch1.fit_calls[0]["shape"], (cutoff, 10))
        self.assertEqual(rch1.fit_calls[1]["shape"], (cutoff, 10))

        # Mutating member 1 must not change member 0 distillation targets.
        cmip_states2 = cmip_states.copy()
        cmip_states2[1] += 5.0
        rch2 = StubRecharge()
        t2 = th.build_distill_targets(cmip_states2, member, origin, cutoff, "xro", rch2)
        m0 = member == 0
        m1 = member == 1
        np.testing.assert_array_equal(t1[m0], t2[m0])
        self.assertFalse(np.array_equal(t1[m1], t2[m1]))

        # SODA dev strict 912-month cutoff (ending Dec 1946)
        _, _, soda_states = _make_synthetic_source(1, 100, seed=22)
        sm, so, _, _, _ = _issue_index(1, 100, 0, 74)
        self.assertEqual(int(so.max()), 910)
        rch_dev = StubRecharge()
        td1 = th.build_distill_targets(soda_states, sm, so, 912, "ro", rch_dev)
        self.assertEqual(len(rch_dev.fit_calls), 1)
        self.assertEqual(rch_dev.fit_calls[0]["shape"], (912, 10))
        self.assertEqual(rch_dev.fit_calls[0]["variant"], "ro")
        # Initial states must be strictly at origin (never origin+1)
        np.testing.assert_array_equal(rch_dev.forecast_calls[0]["initial"], soda_states[0, so].astype(np.float64))
        np.testing.assert_array_equal(rch_dev.forecast_calls[0]["origin"], so)

        # Mutating months >= 912 (1947..1972) must have zero effect on dev targets.
        soda_mut = soda_states.copy()
        soda_mut[0, 912:] += 100.0
        td2 = th.build_distill_targets(soda_mut, sm, so, 912, "ro", StubRecharge())
        np.testing.assert_array_equal(td1, td2)

        # Origin >= fit_cutoff must raise ValueError
        bad_origin = so.copy()
        bad_origin[-1] = 912
        with self.assertRaises(ValueError):
            th.build_distill_targets(soda_states, sm, bad_origin, 912, "xro", StubRecharge())

    def test_assemble_grid_exact_axes_and_duplicate_or_missing_rejection(self) -> None:
        _, labels, _ = _make_synthetic_source(1, 36, seed=31)
        first, stop = 2, 36
        member, origin, row, month, valid = _issue_index(1, 36, first, stop)

        # Analytical prediction encoding (lead=j+2, target_month=m+1, year_idx=row-first)
        preds = np.zeros((len(member), 22), dtype=np.float32)
        ii, jj = np.nonzero(valid)
        preds[ii, jj] = (1000.0 * (jj + 2) + 10.0 * (month[ii, jj] + 1) + 0.25 * (row[ii, jj] - first)).astype(np.float32)

        truth, grid = th.assemble_grid(preds, labels, member, row, month, valid, first, stop)
        self.assertEqual(truth.shape, (22, 12, 34))
        self.assertEqual(grid.shape, (22, 12, 34))
        self.assertEqual(truth.dtype, np.float32)
        self.assertEqual(grid.dtype, np.float32)

        for j in range(22):
            for m in range(12):
                for y in range(34):
                    expected_val = np.float32(1000.0 * (j + 2) + 10.0 * (m + 1) + 0.25 * y)
                    self.assertEqual(grid[j, m, y], expected_val)
                    self.assertEqual(truth[j, m, y], labels[0, first + y, m])

        # Missing one cell -> must raise
        valid_missing = valid.copy()
        valid_missing[ii[0], jj[0]] = False
        with self.assertRaises(ValueError):
            th.assemble_grid(preds, labels, member, row, month, valid_missing, first, stop)

        # Duplicate one cell -> must raise
        member_dup = np.concatenate([member, member[:1]])
        row_dup = np.concatenate([row, row[:1]], axis=0)
        month_dup = np.concatenate([month, month[:1]], axis=0)
        valid_dup = np.concatenate([valid, valid[:1]], axis=0)
        preds_dup = np.concatenate([preds, preds[:1]], axis=0)
        with self.assertRaises(ValueError):
            th.assemble_grid(preds_dup, labels, member_dup, row_dup, month_dup, valid_dup, first, stop)


# --------------------------------------------------------------------------- 7, 8, 9, 10: end-to-end
@unittest.skipIf(torch is None or np is None, "torch is not installed")
class TestEndToEndPipeline(unittest.TestCase):
    def _make_sources(self) -> Dict[str, Tuple[Any, Any, Any]]:
        return {
            "CMIP5": _make_synthetic_source(2, 6, seed=101),
            "SODA": _make_synthetic_source(1, 100, seed=102),
            "GODAS": _make_synthetic_source(1, 36, seed=103),
        }

    def test_formal_end_to_end_barrier_artifacts_and_xro_isolation(self) -> None:
        sources = self._make_sources()
        events: List[str] = []
        created_models: List[StubHorizonNet] = []

        class TrackingNet(StubHorizonNet):
            def __init__(self, local: bool, state: bool, season: bool = True) -> None:
                super().__init__(local, state, season)
                self.loaded_state: Optional[Dict[str, Any]] = None
                created_models.append(self)

            def load_state_dict(self, state_dict: Any, strict: bool = True) -> Any:
                self.loaded_state = {k: v.detach().cpu().clone() for k, v in state_dict.items()}
                return super().load_state_dict(state_dict, strict=strict)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "runs"
            run_dir = th.resolve_run_dir(out_root, "xro", 42, False)
            rch = StubRecharge()

            def loader(data_dir: Path, source: str):
                events.append(f"load:{source}")
                if source == "GODAS":
                    # All 3 pure state_dict weight files MUST already exist and be non-empty!
                    for fname in ("pre.pt", "dev.pt", "post.pt"):
                        p = run_dir / fname
                        self.assertTrue(p.is_file() and p.stat().st_size > 0, f"{fname} missing before GODAS")
                    self.assertTrue((run_dir / "dev.npz").is_file())
                    events.append("verified_weights_before_godas")
                return sources[source]

            rec = th.run_horizon(
                "xro", 42, Path(tmpdir), out_root, smoke=False,
                load_source_fn=loader, issue_index_fn=_issue_index,
                model_cls=TrackingNet, recharge_mod=rch,
                splits={"cmip": (0, 6)}, pre_epochs=2, ft_epochs=2,
            )

            self.assertEqual(events, ["load:CMIP5", "load:SODA", "load:GODAS", "verified_weights_before_godas"])

            # Verify HorizonNet only ever received raw states (never physics forecasts) and flags==(True,True,True)
            self.assertEqual(len(created_models), 3)  # pre, dev, post
            raw_max = max(float(np.max(np.abs(sources[s][2]))) for s in sources)
            for net in created_models:
                self.assertEqual(net.flags, (True, True, True))
                self.assertFalse(net.training)
                self.assertGreater(len(net.seen_states), 0)
                for seen in net.seen_states:
                    self.assertLessEqual(float(np.max(np.abs(seen))), raw_max + 1e-6)
                for p in net.parameters():
                    self.assertFalse(p.requires_grad)

            # Verify physics operator fit cutoffs: CMIP5 M=2 (2*96), SODA dev (912), SODA post (1224)
            self.assertEqual([c["shape"] for c in rch.fit_calls], [(96, 10), (96, 10), (912, 10), (1224, 10)])
            self.assertTrue(all(c["variant"] == "xro" for c in rch.fit_calls))

            # Verify pure state_dict weight files and branch independence
            sds = {}
            for stage, fname in th.WEIGHT_FILENAMES.items():
                obj = torch.load(run_dir / fname, map_location="cpu")
                self.assertIsInstance(obj, dict)
                self.assertGreater(len(obj), 0)
                for k, v in obj.items():
                    self.assertIsInstance(k, str)
                    self.assertIsInstance(v, torch.Tensor)
                    self.assertEqual(v.device.type, "cpu")
                sds[stage] = obj
            # dev and post started from exact pre.pt weights without mutating pre.pt
            for branch_net in (created_models[1], created_models[2]):
                self.assertIsNotNone(branch_net.loaded_state)
                assert branch_net.loaded_state is not None
                for k in sds["pre"]:
                    self.assertTrue(torch.equal(branch_net.loaded_state[k], sds["pre"][k]))
            # dev and post trained on different SODA splits -> weights differ from pre and each other
            self.assertFalse(all(torch.equal(sds["pre"][k], sds["dev"][k]) for k in sds["pre"]))
            self.assertFalse(all(torch.equal(sds["pre"][k], sds["post"][k]) for k in sds["pre"]))
            self.assertFalse(all(torch.equal(sds["dev"][k], sds["post"][k]) for k in sds["dev"]))

            # Verify dev.npz and godas.npz schemas, shapes, dtypes, and exact truth alignment
            with np.load(run_dir / "dev.npz") as dev_z:
                self.assertEqual(set(dev_z.files), {"truth", "pre", "dev"})
                for k in ("truth", "pre", "dev"):
                    self.assertEqual(dev_z[k].shape, (22, 12, 23))
                    self.assertEqual(dev_z[k].dtype, np.float32)
                    self.assertTrue(np.isfinite(dev_z[k]).all())
                expected_dev_truth = np.broadcast_to(sources["SODA"][1][0, 77:100].T[None, :, :], (22, 12, 23))
                np.testing.assert_array_equal(dev_z["truth"], expected_dev_truth)

            with np.load(run_dir / "godas.npz") as godas_z:
                self.assertEqual(set(godas_z.files), {"truth", "pre", "post"})
                for k in ("truth", "pre", "post"):
                    self.assertEqual(godas_z[k].shape, (22, 12, 34))
                    self.assertEqual(godas_z[k].dtype, np.float32)
                    self.assertTrue(np.isfinite(godas_z[k]).all())
                expected_g_truth = np.broadcast_to(sources["GODAS"][1][0, 2:36].T[None, :, :], (22, 12, 34))
                np.testing.assert_array_equal(godas_z["truth"], expected_g_truth)

                # Reload saved state_dicts into fresh models and verify exact reproduction of dev.npz & godas.npz
                reloaded = {}
                for stage in ("pre", "dev", "post"):
                    fresh = StubHorizonNet(*th.variant_flags("xro"))
                    fresh.load_state_dict(sds[stage], strict=True)
                    fresh.eval()
                    reloaded[stage] = fresh

                sf, sy, ss = sources["SODA"]
                sm, so, sr, smo, sv = _issue_index(1, 100, 77, 100)
                with np.load(run_dir / "dev.npz") as dev_z2:
                    for stage in ("pre", "dev"):
                        _, grid_re = th.assemble_grid(
                            th.predict_issues(reloaded[stage], sf, ss, sm, so), sy, sm, sr, smo, sv, 77, 100
                        )
                        np.testing.assert_array_equal(grid_re, dev_z2[stage])

                gf, gy, gs = sources["GODAS"]
                gm, go, gr, gmo, gv = _issue_index(1, 36, 2, 36)
                for stage in ("pre", "post"):
                    _, grid_re = th.assemble_grid(
                        th.predict_issues(reloaded[stage], gf, gs, gm, go), gy, gm, gr, gmo, gv, 2, 36
                    )
                    np.testing.assert_array_equal(grid_re, godas_z[stage])

            # Verify run.json schema, hashes, and save_before_eval_proof
            run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(run_json, rec)
            self.assertFalse((run_dir / "failed.json").exists())
            self.assertEqual(run_json["schema_version"], "horizon_v1")
            self.assertEqual(run_json["status"], "completed")
            self.assertEqual(run_json["variant"], "xro")
            self.assertEqual(run_json["seed"], 42)
            self.assertFalse(run_json["smoke"])
            self.assertEqual(run_json["samples"]["soda_dev_phys_months"], 912)
            self.assertEqual(run_json["samples"]["soda_post_phys_months"], 1224)
            self.assertEqual(len(run_json["epoch_losses"]["pre"]), 2)
            self.assertEqual(len(run_json["epoch_losses"]["dev"]), 2)
            self.assertEqual(len(run_json["epoch_losses"]["post"]), 2)
            for stage in ("pre", "dev", "post"):
                for ep_rec in run_json["epoch_losses"][stage]:
                    for key in ("epoch", "lambda", "loss", "obs_mse", "distill_mse"):
                        self.assertIn(key, ep_rec)
                    self.assertIsNotNone(ep_rec["distill_mse"])

            proof = run_json["save_before_eval_proof"]
            self.assertTrue(proof["weights_saved_before_eval"])
            self.assertTrue(proof["godas_opened"])
            self.assertTrue(proof["weights_unchanged_after_eval"])
            self.assertGreaterEqual(proof["dev_eval_started_at_monotonic"], proof["weights_saved_at_monotonic"])
            self.assertGreaterEqual(proof["godas_opened_at_monotonic"], proof["weights_saved_at_monotonic"])
            self.assertEqual(proof["pre_eval_weight_sha256"], proof["post_eval_weight_sha256"])
            for fname, digest in run_json["sha256"]["weights"].items():
                self.assertEqual(digest, th.file_sha256(run_dir / fname))
            for fname, digest in run_json["sha256"]["outputs"].items():
                self.assertEqual(digest, th.file_sha256(run_dir / fname))
            self.assertIn("train_horizon.py", run_json["sha256"]["code"])
            self.assertIn("torch", run_json["versions"])
            self.assertIn("slurm_job_id", run_json)
            self.assertIn("slurm_array_task_id", run_json)

    def test_shrink_variant_skips_physics_and_logs_distill_mse(self) -> None:
        sources = self._make_sources()

        class ForbiddenRecharge:
            def fit_operator(self, *args: Any, **kwargs: Any) -> Any:
                raise AssertionError("shrink must never call fit_operator")

        with tempfile.TemporaryDirectory() as tmpdir:
            rec = th.run_horizon(
                "shrink", 43, Path(tmpdir), Path(tmpdir) / "runs", smoke=False,
                load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                model_cls=StubHorizonNet, recharge_mod=ForbiddenRecharge(),
                splits={"cmip": (0, 6)}, pre_epochs=1, ft_epochs=2,
            )
            self.assertEqual(rec["distill_mode"], "shrink")
            self.assertIsInstance(rec["epoch_losses"]["pre"][0]["distill_mse"], float)
            self.assertEqual(rec["hyperparams"]["lambda_schedule"]["dev"], [0.5, 0.375])
            self.assertIsNone(rec["samples"]["cmip_phys_months"])
            self.assertIsNone(rec["samples"]["soda_dev_phys_months"])
            self.assertIsNone(rec["samples"]["soda_post_phys_months"])

    def test_dev_and_post_branch_independence_equal_splits(self) -> None:
        sources = self._make_sources()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "runs"
            rec = th.run_horizon(
                "xro", 42, Path(tmpdir), out_root, smoke=False,
                load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                model_cls=StubHorizonNet, recharge_mod=StubRecharge(),
                splits={"cmip": (0, 6), "soda_dev_train": (0, 20), "soda_post_train": (0, 20)},
                pre_epochs=1, ft_epochs=2,
            )
            run_dir = th.resolve_run_dir(out_root, "xro", 42, False)
            dev_sd = torch.load(run_dir / "dev.pt", map_location="cpu")
            post_sd = torch.load(run_dir / "post.pt", map_location="cpu")
            self.assertEqual(list(dev_sd.keys()), list(post_sd.keys()))
            for k in dev_sd:
                self.assertTrue(torch.equal(dev_sd[k], post_sd[k]), f"dev/post diverged on {k}")
            self.assertEqual(rec["epoch_losses"]["dev"], rec["epoch_losses"]["post"])

    def test_determinism_bitwise_identical_artifacts(self) -> None:
        sources = self._make_sources()
        with tempfile.TemporaryDirectory() as tmpdir:
            root1, root2 = Path(tmpdir) / "r1", Path(tmpdir) / "r2"
            rec1 = th.run_horizon(
                "xro", 42, Path(tmpdir), root1, smoke=False,
                load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                model_cls=StubHorizonNet, recharge_mod=StubRecharge(),
                splits={"cmip": (0, 6)}, pre_epochs=2, ft_epochs=2,
            )
            rec2 = th.run_horizon(
                "xro", 42, Path(tmpdir), root2, smoke=False,
                load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                model_cls=StubHorizonNet, recharge_mod=StubRecharge(),
                splits={"cmip": (0, 6)}, pre_epochs=2, ft_epochs=2,
            )
            d1 = th.resolve_run_dir(root1, "xro", 42, False)
            d2 = th.resolve_run_dir(root2, "xro", 42, False)
            self.assertEqual(rec1["epoch_losses"], rec2["epoch_losses"])
            for fname in ("pre.pt", "dev.pt", "post.pt"):
                sd1 = torch.load(d1 / fname, map_location="cpu")
                sd2 = torch.load(d2 / fname, map_location="cpu")
                self.assertEqual(list(sd1.keys()), list(sd2.keys()))
                for k in sd1:
                    self.assertTrue(torch.equal(sd1[k], sd2[k]))
            for fname in ("dev.npz", "godas.npz"):
                with np.load(d1 / fname) as z1, np.load(d2 / fname) as z2:
                    self.assertEqual(z1.files, z2.files)
                    for k in z1.files:
                        np.testing.assert_array_equal(z1[k], z2[k])

    def test_smoke_mode_never_opens_godas_and_writes_under_smoke_dir(self) -> None:
        cmip = _make_synthetic_source(3, 25, seed=201)
        soda = _make_synthetic_source(1, 100, seed=202)
        rch = StubRecharge()

        def loader(_d: Path, source: str):
            if source == "GODAS":
                raise AssertionError("GODAS must never be loaded in --smoke mode")
            return {"CMIP5": cmip, "SODA": soda}[source]

        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "runs"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rec = th.run_horizon(
                    "linear", 44, Path(tmpdir), out_root, smoke=True,
                    load_source_fn=loader, issue_index_fn=_issue_index,
                    model_cls=StubHorizonNet, recharge_mod=rch,
                    splits={"cmip": (0, 25)},
                )
            run_dir = out_root / "smoke" / "linear" / "S44"
            self.assertTrue((run_dir / "run.json").is_file())
            self.assertTrue((run_dir / "dev.npz").is_file())
            self.assertFalse((run_dir / "godas.npz").exists())
            self.assertTrue(rec["smoke"])
            self.assertFalse(rec["save_before_eval_proof"]["godas_opened"])
            self.assertIsNone(rec["save_before_eval_proof"]["godas_opened_at_monotonic"])
            self.assertEqual(rec["outputs"], {"dev": "dev.npz"})
            self.assertEqual(rec["samples"]["cmip_members"], 2)
            self.assertEqual(rec["samples"]["cmip_phys_months"], 24 + 12 * 20)
            self.assertEqual(rec["samples"]["soda_dev_phys_months"], 24 + 12 * 74)
            self.assertEqual(rec["samples"]["soda_post_phys_months"], 24 + 12 * 100)
            self.assertEqual(len(rec["epoch_losses"]["pre"]), 1)
            self.assertEqual(len(rec["epoch_losses"]["dev"]), 1)
            self.assertEqual(len(rec["epoch_losses"]["post"]), 1)
            out_text = buf.getvalue()
            for stage in ("pre", "dev", "post"):
                self.assertIn(f"[{stage}] epoch 1/1 ", out_text)
            self.assertIn("loss=", out_text)
            self.assertIn("obs_mse=", out_text)
            with np.load(run_dir / "dev.npz") as z:
                self.assertEqual(set(z.files), {"truth", "pre", "dev"})
                self.assertEqual(z["dev"].shape, (22, 12, 23))

    def test_mid_run_exception_writes_failed_json_and_no_run_json(self) -> None:
        sources = self._make_sources()

        def failing_loader(_d: Path, source: str):
            if source == "SODA":
                raise RuntimeError("simulated soda failure")
            return sources[source]

        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "runs"
            with self.assertRaisesRegex(RuntimeError, "simulated soda failure"):
                th.run_horizon(
                    "both", 42, Path(tmpdir), out_root, smoke=False,
                    load_source_fn=failing_loader, issue_index_fn=_issue_index,
                    model_cls=StubHorizonNet, splits={"cmip": (0, 6)},
                    pre_epochs=1, ft_epochs=1,
                )
            run_dir = th.resolve_run_dir(out_root, "both", 42, False)
            self.assertTrue((run_dir / "failed.json").is_file())
            self.assertFalse((run_dir / "run.json").exists())
            failed = json.loads((run_dir / "failed.json").read_text(encoding="utf-8"))
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(failed["variant"], "both")
            self.assertEqual(failed["seed"], 42)
            self.assertFalse(failed["smoke"])
            self.assertIn("RuntimeError: simulated soda failure", failed["error"])

    def test_custom_splits_gap_boundary_e2e_rejects_plus2_accepts_plus3(self) -> None:
        sources = {
            "CMIP5": _make_synthetic_source(2, 6, seed=301),
            "SODA": _make_synthetic_source(1, 16, seed=302),
            "GODAS": _make_synthetic_source(1, 6, seed=303),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "runs"
            run_dir = th.resolve_run_dir(out_root, "both", 42, False)

            # vf = ds + 2 (12 vs 10): must fail fast without creating run_dir
            bad_splits = {
                "cmip": (0, 6), "soda_dev_train": (0, 10), "soda_dev_val": (12, 15),
                "soda_post_train": (0, 16), "godas_eval": (2, 6),
            }
            with self.assertRaisesRegex(ValueError, r"vf >= ds \+ 3"):
                th.run_horizon(
                    "both", 42, Path(tmpdir), out_root, smoke=False,
                    load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                    model_cls=StubHorizonNet, splits=bad_splits, pre_epochs=1, ft_epochs=1,
                )
            self.assertFalse(run_dir.exists())

            # vf = ds + 3 (13 vs 10): must succeed and produce exact (22, 12, 3) dev.npz
            good_splits = {
                "cmip": (0, 6), "soda_dev_train": (0, 10), "soda_dev_val": (13, 16),
                "soda_post_train": (0, 16), "godas_eval": (2, 6),
            }
            with redirect_stdout(io.StringIO()):
                rec = th.run_horizon(
                    "both", 42, Path(tmpdir), out_root, smoke=False,
                    load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                    model_cls=StubHorizonNet, splits=good_splits, pre_epochs=1, ft_epochs=1,
                )
            self.assertEqual(rec["status"], "completed")
            run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(run_json["status"], "completed")
            with np.load(run_dir / "dev.npz") as dev_z:
                self.assertEqual(set(dev_z.files), {"truth", "pre", "dev"})
                for k in ("truth", "pre", "dev"):
                    self.assertEqual(dev_z[k].shape, (22, 12, 3))
                    self.assertEqual(dev_z[k].dtype, np.float32)
                expected_truth = np.broadcast_to(sources["SODA"][1][0, 13:16].T[None, :, :], (22, 12, 3))
                np.testing.assert_array_equal(dev_z["truth"], expected_truth)


if __name__ == "__main__":
    unittest.main()
