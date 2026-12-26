"""Unit tests for models.anchored and scripts.train_anchored using synthetic inputs only.

Pure stdlib/contract tests run even when numpy/torch are unavailable. NumPy/Torch tests
explicitly skip via unittest.SkipTest when either dependency is absent. Never touches real
climate data or external directories.
"""

from contextlib import redirect_stderr, redirect_stdout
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

from scripts import train_anchored as ta  # noqa: E402
from scripts import train_horizon as th  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


def _require_numpy_torch() -> None:
    if np is None or torch is None:
        raise unittest.SkipTest("numpy and torch are required for this test")


def _issue_index(n_members: int, n_rows: int, first: int, stop: int):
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


def _valid_xro_meta(seed: int, pre_sha: str, n_params: int) -> Dict[str, Any]:
    return {
        "schema_version": "horizon_v1",
        "status": "completed",
        "smoke": False,
        "variant": "xro",
        "distill_mode": "xro",
        "seed": int(seed),
        "parameters": int(n_params),
        "model_flags": {"local": True, "state": True, "season": True},
        "hyperparams": {
            "pre_epochs": 24,
            "ft_epochs": 10,
            "pre_lr": 0.002,
            "ft_lr": 0.0005,
            "weight_decay": 0.0001,
            "grad_clip": 1.0,
            "pre_batch_size": 128,
            "ft_batch_size": 20,
            "deterministic": True,
            "threads": 1,
            "splits": {"cmip": [0, 141]},
            "lambda_schedule": {"pre": [0.5] * 24},
        },
        "weights": {"pre": "pre.pt", "dev": "dev.pt", "post": "post.pt"},
        "sha256": {"weights": {"pre.pt": pre_sha}},
        "save_before_eval_proof": {
            "weights_saved_before_eval": True,
            "weights_unchanged_after_eval": True,
            "pre_eval_weight_sha256": {"pre.pt": pre_sha},
            "post_eval_weight_sha256": {"pre.pt": pre_sha},
        },
    }


def _create_source_xro_dir(
    horizon_dir: Path, seed: int, state_dict: Any, n_params: int, *, add_traps: bool = True,
) -> Path:
    src_dir = horizon_dir / "xro" / f"S{seed}"
    src_dir.mkdir(parents=True, exist_ok=True)
    pre_path = src_dir / "pre.pt"
    th.atomic_save_state_dict(pre_path, state_dict)
    pre_sha = th.file_sha256(pre_path)
    meta = _valid_xro_meta(seed, pre_sha, n_params)
    th.atomic_write_json(src_dir / "run.json", meta)
    if add_traps:
        # Directory traps guarantee any attempt to open old dev/post/eval files fails loudly.
        for forbidden in ("dev.pt", "post.pt", "dev.npz", "godas.npz"):
            (src_dir / forbidden).mkdir(exist_ok=True)
    return src_dir


class StubRecharge:
    """Deterministic lightweight physics stub recording every call for causality checks."""

    def __init__(self) -> None:
        self.fit_calls: List[Dict[str, Any]] = []
        self.forecast_calls: List[Dict[str, Any]] = []

    def fit_operator(self, series: Any, variant: str = "xro") -> Any:
        arr = np.array(series, dtype=np.float64, copy=True)
        self.fit_calls.append({"shape": arr.shape, "variant": variant})
        coeff = np.zeros((12, 10, 13), dtype=np.float64)
        coeff[:, :, 0] = 0.9 * float(np.mean(arr[:, 0])) + 0.05
        return coeff

    def forecast(self, coeff: Any, initial: Any, origin: Any) -> Any:
        init_arr = np.array(initial, dtype=np.float64, copy=True)
        orig_arr = np.array(origin, dtype=np.int64, copy=True)
        self.forecast_calls.append({"initial": init_arr, "origin": orig_arr})
        steps = np.arange(1, 25, dtype=np.float64)[None, :, None]
        traj = init_arr[:, None, :] * np.exp(-0.08 * steps) + 0.05 * np.sin((orig_arr[:, None, None] + steps) * (np.pi / 6.0)) + 0.1 * float(coeff[0, 0, 0])
        return np.ascontiguousarray(traj, dtype=np.float64)

    def seasonal(self, trajectory: Any) -> Any:
        nino = np.asarray(trajectory, dtype=np.float64)[:, :, 0]
        return np.ascontiguousarray((nino[:, 0:22] + nino[:, 1:23] + nino[:, 2:24]) / 3.0, dtype=np.float32)


class ForbiddenRecharge:
    def fit_operator(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("labels mode must never call recharge_mod.fit_operator")


if torch is not None:

    class _StubDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("leads", torch.arange(2, 24, dtype=torch.long))
            self.register_buffer("lead_indices", torch.arange(22, dtype=torch.long))
            self.lead_emb = nn.Embedding(22, 8)
            self.fc1 = nn.Linear(16 + 8, 64)
            self.fc2 = nn.Linear(64, 1)

        def forward(self, feat: torch.Tensor) -> torch.Tensor:
            bsz = feat.shape[0]
            le = self.lead_emb(self.lead_indices).unsqueeze(0).expand(bsz, 22, 8)
            fe = feat.unsqueeze(1).expand(bsz, 22, 16)
            h = F.gelu(self.fc1(torch.cat([fe, le], dim=-1)))
            return self.fc2(h).squeeze(-1)

    class FastAnchoredStub(nn.Module):
        """Fast HorizonNet-compatible stub with Dropout(0.25), cfloat param, int64 buffers, and decoder.fc2(64,1)."""

        def __init__(self, local: bool, state: bool, season: bool = True) -> None:
            super().__init__()
            self.flags = (bool(local), bool(state), bool(season))
            self.register_buffer("input_offsets", torch.tensor([-2, -1, 0], dtype=torch.long))
            self.complex_w = nn.Parameter(torch.randn(2, 2, dtype=torch.cfloat) * 0.1)
            self.field_proj = nn.Linear(6, 16)
            self.state_proj = nn.Linear(30, 16)
            self.season_emb = nn.Embedding(12, 16)
            self.input_dropout = nn.Dropout(p=0.25)
            self.temporal_dropout = nn.Dropout(p=0.25)
            self.decoder = _StubDecoder()

        def forward(self, x: torch.Tensor, origin: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
            c_scale = self.complex_w.real.mean() + self.complex_w.imag.mean()
            f_feat = self.field_proj(x.mean(dim=(-2, -1)).reshape(x.shape[0], 6)) * (1.0 + 0.05 * c_scale)
            s_feat = self.state_proj(states.reshape(states.shape[0], 30))
            p_feat = self.season_emb(torch.remainder(origin, 12))
            h = self.temporal_dropout(self.input_dropout(torch.tanh(f_feat + s_feat + p_feat)))
            return self.decoder(h)


# --------------------------------------------------------------------------- Stdlib-only tests
class TestStdlibCLIAndGuards(unittest.TestCase):
    """Pure stdlib contract tests; run even without numpy or torch."""

    def test_cli_accepts_all_modes_seeds_and_defaults(self) -> None:
        parser = ta.build_arg_parser()
        for mode in ta.MODES:
            for seed in ta.SEEDS:
                args = parser.parse_args(["--mode", mode, "--seed", str(seed)])
                self.assertEqual(args.mode, mode)
                self.assertEqual(args.seed, seed)
                self.assertEqual(args.horizon, Path("runs/horizon-v1"))
                self.assertEqual(args.out_root, Path("runs/anchored-v1"))
                self.assertEqual(args.data, Path("data"))
        custom = parser.parse_args([
            "--mode", "adapter", "--seed", "44",
            "--horizon", "h", "--out-root", "o", "--data", "d",
        ])
        self.assertEqual((custom.horizon, custom.out_root, custom.data), (Path("h"), Path("o"), Path("d")))

    def test_cli_rejects_invalid_and_extra_flags(self) -> None:
        parser = ta.build_arg_parser()
        for bad in (
            ["--mode", "unknown", "--seed", "42"],
            ["--mode", "full", "--seed", "41"],
            ["--mode", "full"],
            ["--seed", "42"],
            ["--mode", "full", "--seed", "42", "--smoke"],
            ["--variant", "xro", "--seed", "42"],
        ):
            with self.subTest(argv=bad):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parser.parse_args(bad)

    def test_resolve_run_dir_and_validation(self) -> None:
        root = Path("runs/anchored-v1")
        for mode in ta.MODES:
            for seed in ta.SEEDS:
                self.assertEqual(ta.resolve_run_dir(root, mode, seed), root / mode / f"S{seed}")
        for bad_mode, bad_seed in (("nope", 42), ("full", 99), ("full", True)):
            with self.assertRaises(ValueError):
                ta.resolve_run_dir(root, bad_mode, bad_seed)  # type: ignore[arg-type]

    def test_no_overwrite_and_pre_mkdir_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "out"
            existing = ta.resolve_run_dir(out_root, "full", 42)
            existing.mkdir(parents=True, exist_ok=False)
            sentinel = existing / "sentinel.txt"
            sentinel.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                ta.run_anchored("full", 42, Path(tmpdir), out_root, Path(tmpdir))
            self.assertEqual(sorted(p.name for p in existing.iterdir()), ["sentinel.txt"])
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

            for kwargs in (
                {"ft_epochs": 0},
                {"ft_epochs": True},
                {"splits": {"bad_key": (0, 10)}},
                {"splits": {"soda_dev_train": (0, 6), "soda_dev_val": (8, 12)}},
                {"splits": {"soda_dev_train": (0, 74), "soda_dev_val": (76, 100)}},
                {"early_steps": {"dev": 0}},
                {"early_steps": {"unknown": 5}},
            ):
                with self.assertRaises(ValueError):
                    ta.run_anchored("readout", 43, Path(tmpdir), out_root, Path(tmpdir), **kwargs)
                self.assertFalse(ta.resolve_run_dir(out_root, "readout", 43).exists())

    def test_verify_source_xro_metadata_and_sha_rejections_without_torch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            hdir = Path(tmpdir) / "horizon"
            with self.assertRaises(FileNotFoundError):
                ta.verify_source_xro(hdir, 42, None)

            src = hdir / "xro" / "S42"
            src.mkdir(parents=True)
            pre_path = src / "pre.pt"
            pre_path.write_bytes(b"fake-pre-bytes")
            good_sha = th.file_sha256(pre_path)
            # Directory traps for forbidden files
            for forbidden in ("dev.pt", "post.pt", "dev.npz", "godas.npz"):
                (src / forbidden).mkdir()

            # Missing run.json
            with self.assertRaises(FileNotFoundError):
                ta.verify_source_xro(hdir, 42, None)

            # failed.json present
            (src / "failed.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                ta.verify_source_xro(hdir, 42, None)
            (src / "failed.json").unlink()

            # Mutated metadata fields must all fail before torch load
            mutations: List[Tuple[str, Any]] = [
                ("smoke", lambda m: m.__setitem__("smoke", True)),
                ("variant", lambda m: m.__setitem__("variant", "both")),
                ("distill_mode", lambda m: m.__setitem__("distill_mode", None)),
                ("seed", lambda m: m.__setitem__("seed", 43)),
                ("schema", lambda m: m.__setitem__("schema_version", "other")),
                ("status", lambda m: m.__setitem__("status", "running")),
                ("threads", lambda m: m["hyperparams"].__setitem__("threads", 2)),
                ("cmip", lambda m: m["hyperparams"]["splits"].__setitem__("cmip", [0, 20])),
                ("lambda_pre", lambda m: m["hyperparams"]["lambda_schedule"].__setitem__("pre", [0.0] * 24)),
                ("proof", lambda m: m["save_before_eval_proof"].__setitem__("weights_unchanged_after_eval", False)),
                ("sha_mismatch", lambda m: (
                    m["sha256"]["weights"].__setitem__("pre.pt", "0" * 64),
                    m["save_before_eval_proof"]["pre_eval_weight_sha256"].__setitem__("pre.pt", "0" * 64),
                    m["save_before_eval_proof"]["post_eval_weight_sha256"].__setitem__("pre.pt", "0" * 64),
                )),
            ]
            for label, mut in mutations:
                with self.subTest(case=label):
                    meta = _valid_xro_meta(42, good_sha, 98518)
                    mut(meta)
                    th.atomic_write_json(src / "run.json", meta)
                    with self.assertRaises(ValueError):
                        ta.verify_source_xro(hdir, 42, None)


# --------------------------------------------------------------------------- Category 1 & 2
class TestAnchoredModelAndMidpoint(unittest.TestCase):
    def setUp(self) -> None:
        _require_numpy_torch()
        from models import anchored
        from models.horizon import HorizonNet
        self.anchored = anchored
        self.HorizonNet = HorizonNet
        torch.manual_seed(123)
        self.base_net = HorizonNet(True, True, True)
        self.pre_state = {k: v.detach().cpu().clone() for k, v in self.base_net.state_dict().items()}

    def test_build_model_all_modes_real_horizonnet_params_layout_and_init(self) -> None:
        torch.manual_seed(7)
        x = torch.randn(3, 3, 2, 24, 72, dtype=torch.float32)
        origin = torch.tensor([10, 15, 22], dtype=torch.long)
        states = torch.randn(3, 3, 10, dtype=torch.float32)

        expected_counts = {
            "full": (98518, 98518),
            "labels": (98518, 98518),
            "readout": (98518, 65),
            "adapter": (98518 + 529, 529),
        }
        train_outputs: Dict[str, Any] = {}
        train_rng_after: Dict[str, Any] = {}
        pre_keys = list(self.pre_state.keys())

        for mode in self.anchored.MODES:
            torch.manual_seed(555)
            rng_before = torch.get_rng_state()
            model = self.anchored.build_model(mode, self.pre_state, 42)
            self.assertTrue(torch.equal(rng_before, torch.get_rng_state()), f"RNG perturbed in {mode}")
            self.assertTrue(model.training, f"{mode} must remain in .train() mode")

            n_tot = self.anchored.count_parameters(model)
            n_tr = self.anchored.count_parameters(model, trainable_only=True)
            self.assertEqual((n_tot, n_tr), expected_counts[mode])

            sd = model.state_dict()
            if mode == "adapter":
                self.assertNotIn("decoder.fc2.weight", sd)
                self.assertNotIn("decoder.fc2.bias", sd)
                for suffix in ("base.weight", "base.bias", "down.weight", "down.bias", "up.weight", "up.bias"):
                    self.assertIn(f"decoder.fc2.{suffix}", sd)
                other_keys = [k for k in sd if not k.startswith("decoder.fc2.")]
                self.assertEqual(other_keys, [k for k in pre_keys if not k.startswith("decoder.fc2.")])
            else:
                self.assertEqual(list(sd.keys()), pre_keys)

            # Identical dropout trajectory in .train() across all 4 modes at init!
            torch.manual_seed(888)
            out_train = model(x, origin, states)
            train_rng_after[mode] = torch.get_rng_state().clone()
            self.assertEqual(tuple(out_train.shape), (3, 22))
            self.assertTrue(torch.isfinite(out_train).all())
            train_outputs[mode] = out_train.detach()

        for mode in ("labels", "readout", "adapter"):
            self.assertTrue(torch.equal(train_rng_after["full"], train_rng_after[mode]), f"Post-forward RNG mismatch for {mode}")
        self.assertTrue(torch.equal(train_outputs["full"], train_outputs["labels"]), "Train output mismatch between full and labels")
        self.assertTrue(torch.equal(train_outputs["readout"], train_outputs["adapter"]), "Train output mismatch between readout and adapter")
        # PyTorch CPU may pick a different floating-point kernel/reduction order when backbone
        # params have requires_grad=False while consuming the exact same dropout RNG stream.
        for mode in ("readout", "adapter"):
            self.assertTrue(
                torch.allclose(train_outputs["full"], train_outputs[mode], atol=2e-6, rtol=0.0),
                f"Cross-freeze train output drift exceeded tolerance for {mode}",
            )

        # Zero-init equality of adapter with pretrained model in eval mode
        self.base_net.eval()
        adapter_m = self.anchored.build_model("adapter", self.pre_state, 42)
        adapter_m.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(self.base_net(x, origin, states), adapter_m(x, origin, states)))

        # seed + 20 determinism & distinct seed differentiation
        ad_a = self.anchored.build_model("adapter", self.pre_state, 42)
        ad_b = self.anchored.build_model("adapter", self.pre_state, 42)
        ad_c = self.anchored.build_model("adapter", self.pre_state, 43)
        self.assertTrue(torch.equal(ad_a.decoder.fc2.down.weight, ad_b.decoder.fc2.down.weight))
        self.assertFalse(torch.equal(ad_a.decoder.fc2.down.weight, ad_c.decoder.fc2.down.weight))
        dummy_base = nn.Linear(64, 1)
        torch.manual_seed(42 + 20)
        ref_rr = self.anchored.ResidualReadout(dummy_base, 8)
        self.assertTrue(torch.equal(ad_a.decoder.fc2.down.weight, ref_rr.down.weight))
        self.assertTrue(torch.equal(ad_a.decoder.fc2.down.bias, ref_rr.down.bias))
        self.assertTrue(torch.equal(ad_a.decoder.fc2.up.weight, torch.zeros(1, 8)))
        self.assertTrue(torch.equal(ad_a.decoder.fc2.up.bias, torch.zeros(1)))

    def test_gradient_and_update_masks_for_readout_and_adapter(self) -> None:
        torch.manual_seed(19)
        x = torch.randn(2, 3, 2, 24, 72, dtype=torch.float32)
        origin = torch.tensor([5, 11], dtype=torch.long)
        states = torch.randn(2, 3, 10, dtype=torch.float32)
        target = torch.randn(2, 22, dtype=torch.float32)

        for mode, expected_trainable in (
            ("readout", {"decoder.fc2.weight", "decoder.fc2.bias"}),
            ("adapter", {"decoder.fc2.down.weight", "decoder.fc2.down.bias", "decoder.fc2.up.weight", "decoder.fc2.up.bias"}),
        ):
            model = self.anchored.build_model(mode, self.pre_state, 42)
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
            self.assertEqual(trainable_names, expected_trainable)

            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(x, origin, states), target)
                loss.backward()
                for name, p in model.named_parameters():
                    if name in expected_trainable:
                        self.assertIsNotNone(p.grad, f"Missing grad on {name}")
                    else:
                        self.assertIsNone(p.grad, f"Frozen param {name} received grad")
                opt.step()

            after_sd = model.state_dict()
            for name, init_val in init_sd.items():
                if name in expected_trainable:
                    self.assertFalse(torch.equal(init_val, after_sd[name]), f"Trainable {name} did not update")
                else:
                    self.assertTrue(torch.equal(init_val, after_sd[name]), f"Frozen {name} mutated")

    def test_build_model_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            self.anchored.build_model("bad", self.pre_state, 42)
        with self.assertRaises(ValueError):
            self.anchored.build_model("full", self.pre_state, True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.anchored.build_model("full", {}, 42)
        bad_nan = dict(self.pre_state)
        bad_nan["fno.blocks.0.spectral.weight_pos"] = self.pre_state["fno.blocks.0.spectral.weight_pos"].clone()
        bad_nan["fno.blocks.0.spectral.weight_pos"][0, 0, 0, 0] = complex(0.0, float("nan"))
        with self.assertRaises(ValueError):
            self.anchored.build_model("full", bad_nan, 42)
        bad_dtype = dict(self.pre_state)
        bad_dtype["decoder.fc2.weight"] = self.pre_state["decoder.fc2.weight"].to(torch.float64)
        with self.assertRaises(ValueError):
            self.anchored.build_model("full", bad_dtype, 42)
        bad_shape = dict(self.pre_state)
        bad_shape["decoder.fc2.bias"] = torch.zeros(2, dtype=torch.float32)
        with self.assertRaises(ValueError):
            self.anchored.build_model("full", bad_shape, 42)

    def test_midpoint_float_complex_buffers_identity_and_errors(self) -> None:
        adapted = {}
        for k, v in self.pre_state.items():
            if v.is_complex():
                adapted[k] = v + torch.complex(torch.full_like(v.real, 0.4), torch.full_like(v.imag, -0.6))
            elif v.is_floating_point():
                adapted[k] = v + 0.25
            else:
                adapted[k] = v.clone()

        mid = self.anchored.midpoint(self.pre_state, adapted)
        self.assertEqual(list(mid.keys()), list(self.pre_state.keys()))
        for k, v in self.pre_state.items():
            if v.is_floating_point() or v.is_complex():
                expected = (0.5 * (v + adapted[k])).to(dtype=v.dtype)
                self.assertEqual(mid[k].dtype, v.dtype)
                self.assertTrue(torch.equal(mid[k], expected), f"Midpoint mismatch on {k}")
            else:
                self.assertTrue(torch.equal(mid[k], v))
                self.assertEqual(mid[k].dtype, v.dtype)

        # Identity property
        ident = self.anchored.midpoint(self.pre_state, self.pre_state)
        for k in self.pre_state:
            self.assertTrue(torch.equal(ident[k], self.pre_state[k]))

        # Strict reload into real HorizonNet(True, True, True)
        reloaded = self.HorizonNet(True, True, True)
        reloaded.load_state_dict(mid, strict=True)
        reloaded.eval()
        with torch.no_grad():
            out = reloaded(torch.zeros(1, 3, 2, 24, 72), torch.tensor([4], dtype=torch.long), torch.zeros(1, 3, 10))
        self.assertEqual(tuple(out.shape), (1, 22))
        self.assertTrue(torch.isfinite(out).all())

        # Rejection cases: mismatched int64 buffer, missing key, shape mismatch, dtype mismatch, non-finite complex
        bad_buf = dict(adapted)
        bad_buf["input_offsets"] = adapted["input_offsets"] + 1
        with self.assertRaises(ValueError):
            self.anchored.midpoint(self.pre_state, bad_buf)

        missing_k = dict(adapted)
        missing_k.pop("decoder.fc2.bias")
        with self.assertRaises(ValueError):
            self.anchored.midpoint(self.pre_state, missing_k)

        bad_shape = dict(adapted)
        bad_shape["decoder.fc2.bias"] = torch.zeros(2, dtype=torch.float32)
        with self.assertRaises(ValueError):
            self.anchored.midpoint(self.pre_state, bad_shape)

        bad_dtype = dict(adapted)
        bad_dtype["decoder.fc2.bias"] = adapted["decoder.fc2.bias"].to(torch.float64)
        with self.assertRaises(ValueError):
            self.anchored.midpoint(self.pre_state, bad_dtype)

        bad_cplx = dict(adapted)
        bad_cplx["fno.blocks.0.spectral.weight_pos"] = adapted["fno.blocks.0.spectral.weight_pos"].clone()
        bad_cplx["fno.blocks.0.spectral.weight_pos"][0, 0, 0, 0] = complex(float("inf"), 0.0)
        with self.assertRaises(ValueError):
            self.anchored.midpoint(self.pre_state, bad_cplx)


# --------------------------------------------------------------------------- Category 3
class TestTrajectoryEquivalenceRealHorizonNet(unittest.TestCase):
    def setUp(self) -> None:
        _require_numpy_torch()
        from models.horizon import HorizonNet
        self.HorizonNet = HorizonNet

    def test_full_final_matches_train_horizon_xro_bitwise_and_early_snapshot_non_intrusive(self) -> None:
        sources = {
            "CMIP5": _make_synthetic_source(1, 2, seed=301),
            "SODA": _make_synthetic_source(1, 8, seed=302),
            "GODAS": _make_synthetic_source(1, 4, seed=303),
        }
        splits = {
            "soda_dev_train": (0, 3),   # 57 issues -> 3 steps/ep -> 6 total steps (2 ep)
            "soda_dev_val": (6, 8),     # vf=6 == ds+3 (12*6=72 > 12*3+25=61)
            "soda_post_train": (0, 7),  # 105 issues -> 6 steps/ep -> 12 total steps (2 ep)
            "godas_eval": (2, 4),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            h_root = Path(tmpdir) / "horizon"
            a_root1 = Path(tmpdir) / "anchored1"
            a_root2 = Path(tmpdir) / "anchored2"

            buf = io.StringIO()
            with redirect_stdout(buf):
                h_rec = th.run_horizon(
                    "xro", 42, Path(tmpdir), h_root, smoke=False,
                    load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                    model_cls=self.HorizonNet, recharge_mod=StubRecharge(),
                    splits=dict(splits, cmip=(0, 2)), pre_epochs=1, ft_epochs=2,
                )

            # Promote synthetic 1-epoch pre metadata to formal xro contract while preserving real pre.pt & SHA256.
            src_dir = h_root / "xro" / "S42"
            src_meta = json.loads((src_dir / "run.json").read_text(encoding="utf-8"))
            src_meta["hyperparams"]["pre_epochs"] = 24
            src_meta["hyperparams"]["splits"]["cmip"] = [0, 141]
            src_meta["hyperparams"]["lambda_schedule"]["pre"] = [0.5] * 24
            th.atomic_write_json(src_dir / "run.json", src_meta)

            with redirect_stdout(buf):
                a_rec1 = ta.run_anchored(
                    "full", 42, h_root, a_root1, Path(tmpdir),
                    load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                    model_cls=self.HorizonNet, recharge_mod=StubRecharge(),
                    splits=splits, ft_epochs=2, early_steps={"dev": 2, "post": 3},
                )
                a_rec2 = ta.run_anchored(
                    "full", 42, h_root, a_root2, Path(tmpdir),
                    load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                    model_cls=self.HorizonNet, recharge_mod=StubRecharge(),
                    splits=splits, ft_epochs=2, early_steps={"dev": 4, "post": 7},
                )

            self.assertEqual(a_rec1["epoch_losses"]["dev"], h_rec["epoch_losses"]["dev"])
            self.assertEqual(a_rec1["epoch_losses"]["post"], h_rec["epoch_losses"]["post"])

            a_dir1 = ta.resolve_run_dir(a_root1, "full", 42)
            a_dir2 = ta.resolve_run_dir(a_root2, "full", 42)
            for h_name, a_name in (("dev.pt", "dev_final.pt"), ("post.pt", "post_final.pt")):
                h_sd = torch.load(src_dir / h_name, map_location="cpu", weights_only=True)
                a_sd1 = torch.load(a_dir1 / a_name, map_location="cpu", weights_only=True)
                a_sd2 = torch.load(a_dir2 / a_name, map_location="cpu", weights_only=True)
                self.assertEqual(list(h_sd.keys()), list(a_sd1.keys()))
                for k in h_sd:
                    self.assertTrue(torch.equal(h_sd[k], a_sd1[k]), f"{a_name} != {h_name} on {k}")
                    self.assertTrue(torch.equal(a_sd1[k], a_sd2[k]), f"early_step perturbed final {k}")

            with np.load(src_dir / "dev.npz") as hz, np.load(a_dir1 / "dev.npz") as az:
                np.testing.assert_array_equal(hz["dev"], az["dev_final"])
            with np.load(src_dir / "godas.npz") as hz, np.load(a_dir1 / "godas.npz") as az:
                np.testing.assert_array_equal(hz["post"], az["post_final"])


# --------------------------------------------------------------------------- Categories 4, 5, 6
class TestEndToEndAnchoredModesAndGuards(unittest.TestCase):
    def setUp(self) -> None:
        _require_numpy_torch()
        from models import anchored
        self.anchored = anchored
        torch.manual_seed(401)
        stub = FastAnchoredStub(True, True, True)
        self.stub_pre = {k: v.detach().cpu().clone() for k, v in stub.state_dict().items()}
        self.stub_params = th.count_parameters(stub)

    def _small_sources(self) -> Dict[str, Tuple[Any, Any, Any]]:
        return {
            "SODA": _make_synthetic_source(1, 16, seed=501),
            "GODAS": _make_synthetic_source(1, 10, seed=502),
        }

    def _small_splits(self) -> Dict[str, Tuple[int, int]]:
        return {
            "soda_dev_train": (0, 6),    # 93 issues -> 5 steps/ep -> 10 steps (2 ep), cut=96
            "soda_dev_val": (9, 13),     # vf=9 == ds+3 (12*9=108 > 12*6+25=97)
            "soda_post_train": (0, 12),  # 165 issues -> 9 steps/ep -> 18 steps (2 ep), cut=168
            "godas_eval": (2, 8),
        }

    def test_default_10_epoch_splits_step_counts_and_grid_shapes(self) -> None:
        sources = {
            "SODA": _make_synthetic_source(1, 100, seed=601),
            "GODAS": _make_synthetic_source(1, 36, seed=602),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            h_root, out_root = Path(tmpdir) / "h", Path(tmpdir) / "out"
            _create_source_xro_dir(h_root, 42, self.stub_pre, self.stub_params)
            rch = StubRecharge()
            with redirect_stdout(io.StringIO()):
                rec = ta.run_anchored(
                    "full", 42, h_root, out_root, Path(tmpdir),
                    load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                    model_cls=FastAnchoredStub, recharge_mod=rch,
                )
            self.assertEqual(rec["samples"]["dev_issues"], 909)
            self.assertEqual(rec["samples"]["soda_dev_phys_months"], 912)
            self.assertEqual(rec["steps"]["dev"], {"early_step": 40, "early_epoch": 1, "steps_per_epoch": 46, "total_steps": 460})
            self.assertEqual(rec["samples"]["post_issues"], 1221)
            self.assertEqual(rec["samples"]["soda_post_phys_months"], 1224)
            self.assertEqual(rec["steps"]["post"], {"early_step": 50, "early_epoch": 1, "steps_per_epoch": 62, "total_steps": 620})
            self.assertEqual(rec["hyperparams"]["lambda_schedule"]["dev"], [0.5, 0.375, 0.25, 0.125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            self.assertEqual([c["shape"] for c in rch.fit_calls], [(912, 10), (1224, 10)])

            run_dir = ta.resolve_run_dir(out_root, "full", 42)
            with np.load(run_dir / "dev.npz") as z:
                self.assertEqual(set(z.files), {"truth", "dev_early", "dev_final", "dev_mid"})
                for k in z.files:
                    self.assertEqual(z[k].shape, (22, 12, 23))
                    self.assertEqual(z[k].dtype, np.float32)
            with np.load(run_dir / "godas.npz") as z:
                self.assertEqual(set(z.files), {"truth", "dev_early", "dev_final", "dev_mid", "post_early", "post_final", "post_mid"})
                for k in z.files:
                    self.assertEqual(z[k].shape, (22, 12, 34))
                    self.assertEqual(z[k].dtype, np.float32)

    def test_all_four_modes_end_to_end_artifacts_midpoints_and_masks(self) -> None:
        sources, splits = self._small_sources(), self._small_splits()
        with tempfile.TemporaryDirectory() as tmpdir:
            h_root, out_root = Path(tmpdir) / "h", Path(tmpdir) / "out"
            _create_source_xro_dir(h_root, 43, self.stub_pre, self.stub_params, add_traps=True)

            for mode in ta.MODES:
                with self.subTest(mode=mode):
                    rch: Any = ForbiddenRecharge() if mode == "labels" else StubRecharge()
                    events: List[str] = []
                    run_dir = ta.resolve_run_dir(out_root, mode, 43)

                    def loader(_d: Path, src_name: str) -> Tuple[Any, Any, Any]:
                        events.append(src_name)
                        if src_name == "GODAS":
                            for fn in ta.WEIGHT_FILENAMES.values():
                                p = run_dir / fn
                                self.assertTrue(p.is_file() and p.stat().st_size > 0, f"{fn} missing before GODAS")
                            self.assertTrue((run_dir / "dev.npz").is_file())
                        return sources[src_name]

                    with redirect_stdout(io.StringIO()):
                        rec = ta.run_anchored(
                            mode, 43, h_root, out_root, Path(tmpdir),
                            load_source_fn=loader, issue_index_fn=_issue_index,
                            model_cls=FastAnchoredStub, recharge_mod=rch,
                            splits=splits, ft_epochs=2, early_steps={"dev": 3, "post": 4},
                        )

                    self.assertEqual(events, ["SODA", "GODAS"])
                    self.assertEqual(rec["schema_version"], "anchored_v1")
                    self.assertEqual(rec["status"], "completed")
                    self.assertFalse((run_dir / "failed.json").exists())
                    self.assertEqual(sorted(p.name for p in run_dir.glob("*.pt")), sorted(ta.WEIGHT_FILENAMES.values()))
                    self.assertFalse((run_dir / "dev_mid.pt").exists())
                    self.assertFalse((run_dir / "post_mid.pt").exists())

                    proof = rec["save_before_eval_proof"]
                    self.assertTrue(proof["weights_saved_before_eval"])
                    self.assertTrue(proof["godas_opened"])
                    self.assertTrue(proof["weights_unchanged_after_eval"])
                    self.assertEqual(proof["pre_eval_weight_sha256"], proof["post_eval_weight_sha256"])
                    self.assertGreaterEqual(proof["dev_eval_started_at_monotonic"], proof["weights_saved_at_monotonic"])
                    self.assertGreaterEqual(proof["godas_opened_at_monotonic"], proof["dev_eval_started_at_monotonic"])

                    expected_dev_keys = {"truth", "dev_early", "dev_final"} | ({"dev_mid"} if mode == "full" else set())
                    expected_godas_keys = {"truth", "dev_early", "dev_final", "post_early", "post_final"} | ({"dev_mid", "post_mid"} if mode == "full" else set())
                    with np.load(run_dir / "dev.npz") as dz:
                        self.assertEqual(set(dz.files), expected_dev_keys)
                        for k in dz.files:
                            self.assertFalse(k.startswith("post_"))
                    with np.load(run_dir / "godas.npz") as gz:
                        self.assertEqual(set(gz.files), expected_godas_keys)

                    dev_early_sd = torch.load(run_dir / "dev_early.pt", map_location="cpu", weights_only=True)
                    dev_final_sd = torch.load(run_dir / "dev_final.pt", map_location="cpu", weights_only=True)
                    post_final_sd = torch.load(run_dir / "post_final.pt", map_location="cpu", weights_only=True)

                    init_ref = self.anchored.build_model(mode, self.stub_pre, 43, model_cls=FastAnchoredStub).state_dict()
                    check_keys = (
                        ("decoder.fc2.down.weight", "decoder.fc2.down.bias", "decoder.fc2.up.weight", "decoder.fc2.up.bias")
                        if mode == "adapter" else
                        ("decoder.fc2.weight", "decoder.fc2.bias")
                        if mode == "readout" else
                        ("decoder.fc2.weight", "field_proj.weight")
                    )
                    for ck in check_keys:
                        self.assertFalse(torch.equal(init_ref[ck], dev_early_sd[ck]), f"{mode} dev_early unchanged on {ck}")
                        self.assertFalse(torch.equal(dev_early_sd[ck], dev_final_sd[ck]), f"{mode} dev_early == dev_final on {ck}")

                    if mode == "full":
                        self.assertEqual(len(rch.fit_calls), 2)
                        # Manual midpoint inference reproduces dev_mid and post_mid bitwise
                        dev_mid_net = self.anchored.build_model("full", self.anchored.midpoint(self.stub_pre, dev_final_sd), 43, model_cls=FastAnchoredStub)
                        post_mid_net = self.anchored.build_model("full", self.anchored.midpoint(self.stub_pre, post_final_sd), 43, model_cls=FastAnchoredStub)
                        th._freeze_model(dev_mid_net)
                        th._freeze_model(post_mid_net)
                        sf, sy, ss = sources["SODA"]
                        val_f, val_stop = splits["soda_dev_val"]
                        sm, so, sr, smo, sv = _issue_index(1, 16, val_f, val_stop)
                        _, g_dm = th.assemble_grid(th.predict_issues(dev_mid_net, sf, ss, sm, so), sy, sm, sr, smo, sv, val_f, val_stop)
                        gf, gy, gs = sources["GODAS"]
                        gm, go, gr, gmo, gv = _issue_index(1, 10, 2, 8)
                        _, g_gdm = th.assemble_grid(th.predict_issues(dev_mid_net, gf, gs, gm, go), gy, gm, gr, gmo, gv, 2, 8)
                        _, g_gpm = th.assemble_grid(th.predict_issues(post_mid_net, gf, gs, gm, go), gy, gm, gr, gmo, gv, 2, 8)
                        with np.load(run_dir / "dev.npz") as dz, np.load(run_dir / "godas.npz") as gz:
                            np.testing.assert_array_equal(dz["dev_mid"], g_dm)
                            np.testing.assert_array_equal(gz["dev_mid"], g_gdm)
                            np.testing.assert_array_equal(gz["post_mid"], g_gpm)
                    elif mode == "labels":
                        self.assertEqual(rec["hyperparams"]["lambda_schedule"]["dev"], [0.0, 0.0])
                        self.assertIsNone(rec["samples"]["soda_dev_phys_months"])
                        self.assertIsNone(rec["samples"]["soda_post_phys_months"])
                        self.assertIsNone(rec["epoch_losses"]["dev"][0]["distill_mse"])
                    elif mode == "readout":
                        self.assertEqual(len(rch.fit_calls), 2)
                        self.assertEqual(rec["parameters"]["trainable"], 65)
                        for k, pre_v in self.stub_pre.items():
                            if k in ("decoder.fc2.weight", "decoder.fc2.bias"):
                                self.assertFalse(torch.equal(pre_v, dev_final_sd[k]))
                            else:
                                self.assertTrue(torch.equal(pre_v, dev_final_sd[k]), f"readout mutated {k}")
                    elif mode == "adapter":
                        self.assertEqual(len(rch.fit_calls), 2)
                        self.assertEqual(rec["parameters"]["trainable"], 529)
                        self.assertEqual(rec["hyperparams"]["adapter_init_seed"], 63)
                        self.assertTrue(torch.equal(dev_final_sd["decoder.fc2.base.weight"], self.stub_pre["decoder.fc2.weight"]))
                        self.assertTrue(torch.equal(dev_final_sd["decoder.fc2.base.bias"], self.stub_pre["decoder.fc2.bias"]))
                        init_ad = self.anchored.build_model("adapter", self.stub_pre, 43, model_cls=FastAnchoredStub).state_dict()
                        for ad_k in ("decoder.fc2.down.weight", "decoder.fc2.down.bias", "decoder.fc2.up.weight", "decoder.fc2.up.bias"):
                            self.assertFalse(torch.equal(init_ad[ad_k], dev_final_sd[ad_k]), f"adapter {ad_k} did not update")
                        for k, pre_v in self.stub_pre.items():
                            if not k.startswith("decoder.fc2."):
                                self.assertTrue(torch.equal(pre_v, dev_final_sd[k]), f"adapter mutated {k}")
                        # Strict reload reproduces saved godas.npz["dev_final"] and dev.npz["dev_final"] bitwise
                        reloaded = self.anchored.build_model("adapter", self.stub_pre, 43, model_cls=FastAnchoredStub)
                        reloaded.load_state_dict(dev_final_sd, strict=True)
                        th._freeze_model(reloaded)
                        sf, sy, ss = sources["SODA"]
                        val_f, val_stop = splits["soda_dev_val"]
                        sm, so, sr, smo, sv = _issue_index(1, 16, val_f, val_stop)
                        _, d_re = th.assemble_grid(th.predict_issues(reloaded, sf, ss, sm, so), sy, sm, sr, smo, sv, val_f, val_stop)
                        gf, gy, gs = sources["GODAS"]
                        gm, go, gr, gmo, gv = _issue_index(1, 10, 2, 8)
                        _, g_re = th.assemble_grid(th.predict_issues(reloaded, gf, gs, gm, go), gy, gm, gr, gmo, gv, 2, 8)
                        with np.load(run_dir / "dev.npz") as dz, np.load(run_dir / "godas.npz") as gz:
                            np.testing.assert_array_equal(dz["dev_final"], d_re)
                            np.testing.assert_array_equal(gz["dev_final"], g_re)

    def test_strict_912_causal_cutoff_for_dev_and_mid_run_failure_archiving(self) -> None:
        soda1 = _make_synthetic_source(1, 100, seed=701)
        godas = _make_synthetic_source(1, 36, seed=702)
        # Mutate SODA strictly at months >= 912 (and rows >= 74)
        sf2, sy2, ss2 = soda1[0].copy(), soda1[1].copy(), soda1[2].copy()
        sf2[:, 912:] += 25.0
        ss2[:, 912:] += 25.0
        sy2[:, 74:] += 10.0
        soda2 = (sf2, sy2, ss2)

        with tempfile.TemporaryDirectory() as tmpdir:
            h_root = Path(tmpdir) / "h"
            _create_source_xro_dir(h_root, 44, self.stub_pre, self.stub_params)
            r1, r2, r_fail = Path(tmpdir) / "r1", Path(tmpdir) / "r2", Path(tmpdir) / "rfail"

            with redirect_stdout(io.StringIO()):
                ta.run_anchored(
                    "full", 44, h_root, r1, Path(tmpdir),
                    load_source_fn=lambda _d, s: {"SODA": soda1, "GODAS": godas}[s],
                    issue_index_fn=_issue_index, model_cls=FastAnchoredStub,
                    recharge_mod=StubRecharge(), ft_epochs=2, early_steps={"dev": 10, "post": 10},
                )
                ta.run_anchored(
                    "full", 44, h_root, r2, Path(tmpdir),
                    load_source_fn=lambda _d, s: {"SODA": soda2, "GODAS": godas}[s],
                    issue_index_fn=_issue_index, model_cls=FastAnchoredStub,
                    recharge_mod=StubRecharge(), ft_epochs=2, early_steps={"dev": 10, "post": 10},
                )

            d1, d2 = ta.resolve_run_dir(r1, "full", 44), ta.resolve_run_dir(r2, "full", 44)
            for fn in ("dev_early.pt", "dev_final.pt"):
                sd1 = torch.load(d1 / fn, map_location="cpu", weights_only=True)
                sd2 = torch.load(d2 / fn, map_location="cpu", weights_only=True)
                for k in sd1:
                    self.assertTrue(torch.equal(sd1[k], sd2[k]), f"SODA >=912 leaked into {fn} {k}")
            with np.load(d1 / "godas.npz") as z1, np.load(d2 / "godas.npz") as z2:
                for k in ("dev_early", "dev_final", "dev_mid"):
                    np.testing.assert_array_equal(z1[k], z2[k])
                # Post branch DID see rows >= 74 so post_final must differ
                self.assertFalse(np.array_equal(z1["post_final"], z2["post_final"]))

            # Mid-run exception writes failed.json without run.json
            def failing_loader(_d: Path, src_name: str):
                if src_name == "GODAS":
                    raise RuntimeError("simulated godas failure")
                return soda1

            with redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "simulated godas failure"):
                    ta.run_anchored(
                        "readout", 44, h_root, r_fail, Path(tmpdir),
                        load_source_fn=failing_loader, issue_index_fn=_issue_index,
                        model_cls=FastAnchoredStub, recharge_mod=StubRecharge(),
                        splits=self._small_splits(), ft_epochs=1, early_steps={"dev": 2, "post": 2},
                    )
            dfail = ta.resolve_run_dir(r_fail, "readout", 44)
            self.assertTrue((dfail / "failed.json").is_file())
            self.assertFalse((dfail / "run.json").exists())
            failed = json.loads((dfail / "failed.json").read_text(encoding="utf-8"))
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(failed["mode"], "readout")
            self.assertEqual(failed["seed"], 44)
            self.assertIn("RuntimeError: simulated godas failure", failed["error"])

    def test_verify_source_xro_torch_rejections_and_rng_purity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            h_root = Path(tmpdir) / "h"
            _create_source_xro_dir(h_root, 42, self.stub_pre, self.stub_params, add_traps=True)

            # Valid verification preserves caller CPU RNG state bitwise
            torch.manual_seed(919)
            rng_before = torch.get_rng_state()
            loaded, n_params, info = ta.verify_source_xro(h_root, 42, FastAnchoredStub)
            self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
            self.assertEqual(n_params, self.stub_params)
            self.assertEqual(info["variant"], "xro")
            self.assertEqual(set(loaded.keys()), set(self.stub_pre.keys()))

            # Mismatched parameters count rejected
            h_bad_p = Path(tmpdir) / "h_bad_p"
            _create_source_xro_dir(h_bad_p, 42, self.stub_pre, self.stub_params + 1)
            with self.assertRaises(ValueError):
                ta.verify_source_xro(h_bad_p, 42, FastAnchoredStub)

            # Non-finite (NaN) tensor in pre.pt rejected
            bad_nan = {k: v.clone() for k, v in self.stub_pre.items()}
            bad_nan["decoder.fc2.bias"][0] = float("nan")
            h_nan = Path(tmpdir) / "h_nan"
            _create_source_xro_dir(h_nan, 42, bad_nan, self.stub_params)
            with self.assertRaises(ValueError):
                ta.verify_source_xro(h_nan, 42, FastAnchoredStub)

            # Shape mismatch in pre.pt rejected with ValueError
            bad_shape = {k: v.clone() for k, v in self.stub_pre.items()}
            bad_shape["decoder.fc2.bias"] = torch.zeros(2, dtype=torch.float32)
            h_shape = Path(tmpdir) / "h_shape"
            _create_source_xro_dir(h_shape, 42, bad_shape, self.stub_params)
            with self.assertRaises(ValueError):
                ta.verify_source_xro(h_shape, 42, FastAnchoredStub)

    def test_custom_splits_reject_gap_2_and_accept_gap_3(self) -> None:
        sources = self._small_sources()
        gap_2 = {"soda_dev_train": (0, 6), "soda_dev_val": (8, 12), "soda_post_train": (0, 12), "godas_eval": (2, 8)}
        gap_3 = {"soda_dev_train": (0, 6), "soda_dev_val": (9, 13), "soda_post_train": (0, 12), "godas_eval": (2, 8)}
        with tempfile.TemporaryDirectory() as tmpdir:
            h_root, out_bad, out_ok = Path(tmpdir) / "h", Path(tmpdir) / "bad", Path(tmpdir) / "ok"
            _create_source_xro_dir(h_root, 42, self.stub_pre, self.stub_params)

            with self.assertRaises(ValueError):
                ta.run_anchored(
                    "readout", 42, h_root, out_bad, Path(tmpdir),
                    load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                    model_cls=FastAnchoredStub, recharge_mod=StubRecharge(),
                    splits=gap_2, ft_epochs=1, early_steps={"dev": 2, "post": 2},
                )
            self.assertFalse(ta.resolve_run_dir(out_bad, "readout", 42).exists())

            with redirect_stdout(io.StringIO()):
                rec = ta.run_anchored(
                    "readout", 42, h_root, out_ok, Path(tmpdir),
                    load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                    model_cls=FastAnchoredStub, recharge_mod=StubRecharge(),
                    splits=gap_3, ft_epochs=1, early_steps={"dev": 2, "post": 2},
                )
            self.assertEqual(rec["status"], "completed")
            run_dir = ta.resolve_run_dir(out_ok, "readout", 42)
            with np.load(run_dir / "dev.npz") as dz:
                self.assertEqual(set(dz.files), {"truth", "dev_early", "dev_final"})
                for k in dz.files:
                    self.assertEqual(dz[k].shape, (22, 12, 4))


if __name__ == "__main__":
    unittest.main()
