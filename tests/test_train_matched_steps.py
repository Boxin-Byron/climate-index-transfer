"""Unit tests for scripts.train_matched_steps using synthetic inputs only.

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
from typing import Any, Dict, List, Tuple
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import score_horizon as sh  # noqa: E402
from scripts import train_anchored as ta  # noqa: E402
from scripts import train_horizon as th  # noqa: E402
from scripts import train_matched_steps as tm  # noqa: E402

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


def _valid_horizon_meta(variant: str, seed: int, pre_sha: str, n_params: int) -> Dict[str, Any]:
    flags = th.variant_flags(variant)
    is_distill = variant in sh.DISTILL_VARIANTS
    lams = {
        s: sh.expected_lambda_schedule(variant, s, sh.PRE_EPOCHS if s == "pre" else sh.FT_EPOCHS)
        for s in ("pre", "dev", "post")
    }
    wsha = {"pre.pt": pre_sha, "dev.pt": "b" * 64, "post.pt": "c" * 64}
    return {
        "schema_version": "horizon_v1",
        "status": "completed",
        "smoke": False,
        "variant": variant,
        "distill_mode": variant if is_distill else None,
        "seed": int(seed),
        "parameters": int(n_params),
        "model_flags": dict(zip(("local", "state", "season"), flags)),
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
            "splits": {k: list(v) for k, v in sh.EXP_SPLITS.items()},
            "lambda_schedule": lams,
        },
        "samples": dict(
            sh.EXP_SAMPLES,
            **{k: (w if variant in sh.PHYSICS_VARIANTS else None) for k, w in sh.EXP_PHYS_SAMPLES.items()},
        ),
        "epoch_losses": {
            s: [
                {
                    "epoch": i + 1,
                    "lambda": float(lam),
                    "loss": 0.4,
                    "obs_mse": 0.4,
                    "distill_mse": 0.2 if is_distill else None,
                }
                for i, lam in enumerate(lams[s])
            ]
            for s in ("pre", "dev", "post")
        },
        "elapsed_seconds": {k: 1.0 for k in sh.ELAPSED_KEYS},
        "weights": dict(sh.EXP_WEIGHTS),
        "outputs": dict(sh.EXP_OUTPUTS),
        "sha256": {
            "code": {fn: "a" * 64 for fn in sh.REQUIRED_CODE_FILES},
            "weights": dict(wsha),
            "outputs": {"dev.npz": "d" * 64, "godas.npz": "e" * 64},
        },
        "save_before_eval_proof": {
            "weights_saved_before_eval": True,
            "godas_opened": True,
            "weights_unchanged_after_eval": True,
            "weights_saved_at_monotonic": 10.0,
            "dev_eval_started_at_monotonic": 11.0,
            "godas_opened_at_monotonic": 12.0,
            "pre_eval_weight_sha256": dict(wsha),
            "post_eval_weight_sha256": dict(wsha),
        },
    }


def _create_source_horizon_dir(
    horizon_dir: Path, variant: str, seed: int, state_dict: Any, n_params: int, *, add_traps: bool = True,
) -> Path:
    src_dir = horizon_dir / variant / f"S{seed}"
    src_dir.mkdir(parents=True, exist_ok=True)
    pre_path = src_dir / "pre.pt"
    th.atomic_save_state_dict(pre_path, state_dict)
    pre_sha = th.file_sha256(pre_path)
    th.atomic_write_json(src_dir / "run.json", _valid_horizon_meta(variant, seed, pre_sha, n_params))
    if add_traps:
        # Directory traps guarantee any attempt to open upstream dev/post/eval files fails loudly.
        for forbidden in ("dev.pt", "post.pt", "dev.npz", "godas.npz"):
            (src_dir / forbidden).mkdir(exist_ok=True)
    return src_dir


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
            return self.fc2(F.gelu(self.fc1(torch.cat([fe, le], dim=-1)))).squeeze(-1)

    class FlagAwareStub(nn.Module):
        """Fast HorizonNet-compatible stub whose modules, params, and outputs depend on (local, state, season)."""

        def __init__(self, local: bool, state: bool, season: bool = True) -> None:
            super().__init__()
            self.local = bool(local)
            self.state = bool(state)
            self.season = bool(season)
            self.register_buffer("input_offsets", torch.tensor([-2, -1, 0], dtype=torch.long))
            self.complex_w = nn.Parameter(torch.randn(2, 2, dtype=torch.cfloat) * 0.1)
            self.field_proj = nn.Linear(6, 16)
            self.local_proj = nn.Linear(6, 16) if self.local else None
            self.state_proj = nn.Linear(30, 16) if self.state else None
            self.season_emb = nn.Embedding(12, 16) if self.season else None
            self.input_dropout = nn.Dropout(p=0.25)
            self.temporal_dropout = nn.Dropout(p=0.25)
            self.decoder = _StubDecoder()

        def forward(self, x: torch.Tensor, origin: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
            c_scale = self.complex_w.real.mean() + self.complex_w.imag.mean()
            pooled = x.mean(dim=(-2, -1)).reshape(x.shape[0], 6)
            feat = self.field_proj(pooled) * (1.0 + 0.05 * c_scale)
            if self.local_proj is not None:
                local_stats = x[:, :, :, :12, :36].mean(dim=(-2, -1)).reshape(x.shape[0], 6)
                feat = feat + self.local_proj(local_stats)
            if self.state_proj is not None:
                feat = feat + self.state_proj(states.reshape(states.shape[0], 30))
            if self.season_emb is not None:
                feat = feat + self.season_emb(torch.remainder(origin, 12))
            h = self.temporal_dropout(self.input_dropout(torch.tanh(feat)))
            return self.decoder(h)


def _make_stub_pre(variant: str, init_seed: int = 101) -> Tuple[Dict[str, Any], int]:
    torch.manual_seed(init_seed)
    net = FlagAwareStub(*th.variant_flags(variant))
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, th.count_parameters(net)


# --------------------------------------------------------------------------- 1, 2, 3 (stdlib)
class TestStdlibCLIAndGuards(unittest.TestCase):
    """Pure stdlib contract tests; run even without numpy or torch."""

    def test_cli_accepts_all_variants_seeds_defaults_and_custom_flags(self) -> None:
        parser = tm.build_arg_parser()
        for variant in tm.VARIANTS:
            for seed in tm.SEEDS:
                args = parser.parse_args(["--variant", variant, "--seed", str(seed)])
                self.assertEqual(args.variant, variant)
                self.assertEqual(args.seed, seed)
                self.assertEqual(args.horizon, Path("runs/horizon-v1"))
                self.assertEqual(args.data, Path("data"))
                self.assertEqual(args.out_root, Path("runs/matched-v1"))
        custom = parser.parse_args([
            "--variant", "local", "--seed", "44",
            "--horizon", "h", "--data", "d", "--out-root", "o",
        ])
        self.assertEqual((custom.horizon, custom.data, custom.out_root), (Path("h"), Path("d"), Path("o")))

    def test_cli_rejects_invalid_missing_and_extra_flags(self) -> None:
        parser = tm.build_arg_parser()
        for bad in (
            ["--variant", "unknown", "--seed", "42"],
            ["--variant", "xro", "--seed", "41"],
            ["--variant", "xro"],
            ["--seed", "42"],
            ["--variant", "xro", "--seed", "42", "--smoke"],
            ["--mode", "labels", "--seed", "42"],
        ):
            with self.subTest(argv=bad):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parser.parse_args(bad)

    def test_resolve_run_dir_and_validation(self) -> None:
        root = Path("runs/matched-v1")
        for variant in tm.VARIANTS:
            for seed in tm.SEEDS:
                self.assertEqual(tm.resolve_run_dir(root, variant, seed), root / variant / f"S{seed}")
        for bad_var, bad_seed in (("nope", 42), (123, 42), ("xro", 99), ("xro", True), ("xro", False)):
            with self.assertRaises(ValueError):
                tm.resolve_run_dir(root, bad_var, bad_seed)  # type: ignore[arg-type]

    def test_no_overwrite_and_pre_mkdir_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "out"
            existing = tm.resolve_run_dir(out_root, "xro", 42)
            existing.mkdir(parents=True, exist_ok=False)
            sentinel = existing / "sentinel.txt"
            sentinel.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                tm.run_matched_steps("xro", 42, Path(tmpdir), Path(tmpdir), out_root)
            self.assertEqual(sorted(p.name for p in existing.iterdir()), ["sentinel.txt"])
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

            bad_configs: List[Dict[str, Any]] = [
                {"ft_epochs": 0},
                {"ft_epochs": -2},
                {"ft_epochs": True},
                {"splits": "not-a-map"},
                {"splits": {"bad_key": (0, 10)}},
                {"splits": {"soda_dev_train": (0, 10, 20)}},
                {"splits": {"soda_dev_train": (False, 10)}},
                {"splits": {"soda_dev_train": (1, 10)}},
                {"splits": {"soda_post_train": (1, 20)}},
                {"splits": {"soda_dev_train": (0, 10), "soda_dev_val": (11, 20)}},  # vf == ds + 1
                {"splits": {"soda_dev_train": (0, 10), "soda_dev_val": (12, 20)}},  # vf == ds + 2 leaks DJF target month 145 >= 144
                {"splits": {"soda_dev_train": (0, 6), "soda_dev_val": (8, 12)}},    # vf == ds + 2 leaks DJF target month 97 >= 96
                {"splits": {"soda_dev_train": (0, 74), "soda_dev_val": (76, 100)}}, # vf == ds + 2 leaks DJF target month 913 >= 912
                {"splits": {"soda_dev_val": (20, 20)}},
                {"splits": {"godas_eval": (5, 5)}},
                {"early_steps": "not-a-map"},
                {"early_steps": {"dev": 0}},
                {"early_steps": {"dev": True}},
                {"early_steps": {"unknown": 5}},
            ]
            for kwargs in bad_configs:
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises(ValueError):
                        tm.run_matched_steps("local", 43, Path(tmpdir), Path(tmpdir), out_root, **kwargs)
                    self.assertFalse(tm.resolve_run_dir(out_root, "local", 43).exists())

            # Explicit boundary check on _validate_config: vf == ds + 2 rejected, vf == ds + 3 accepted
            for ds, vf_bad, vf_ok, vs in ((10, 12, 13, 20), (6, 8, 9, 13), (74, 76, 77, 100)):
                with self.subTest(ds=ds, vf_bad=vf_bad, vf_ok=vf_ok):
                    with self.assertRaises(ValueError):
                        tm._validate_config(10, {"soda_dev_train": (0, ds), "soda_dev_val": (vf_bad, vs)}, None)
                    eff_splits, _ = tm._validate_config(10, {"soda_dev_train": (0, ds), "soda_dev_val": (vf_ok, vs)}, None)
                    self.assertEqual(eff_splits["soda_dev_train"], (0, ds))
                    self.assertEqual(eff_splits["soda_dev_val"], (vf_ok, vs))

    def test_verify_source_horizon_stdlib_rejections_and_traps(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            hdir = Path(tmpdir) / "horizon"
            with self.assertRaises(ValueError):
                tm.verify_source_horizon(hdir, "bad", 42, None)
            with self.assertRaises(ValueError):
                tm.verify_source_horizon(hdir, "local", True, None)  # type: ignore[arg-type]
            with self.assertRaises(FileNotFoundError):
                tm.verify_source_horizon(hdir, "local", 42, None)

            src = hdir / "local" / "S42"
            src.mkdir(parents=True)
            for forbidden in ("dev.pt", "post.pt", "dev.npz", "godas.npz"):
                (src / forbidden).mkdir()

            # failed.json rejected even before run.json exists
            (src / "failed.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                tm.verify_source_horizon(hdir, "local", 42, None)
            (src / "failed.json").unlink()

            # Missing pre.pt / run.json
            pre_path = src / "pre.pt"
            pre_path.write_bytes(b"")
            (src / "run.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                tm.verify_source_horizon(hdir, "local", 42, None)
            (src / "run.json").unlink()
            with self.assertRaises(FileNotFoundError):
                tm.verify_source_horizon(hdir, "local", 42, None)

            pre_path.write_bytes(b"fake-pre-bytes")
            good_sha = th.file_sha256(pre_path)

            # Non-finite JSON constant rejected by _load_json_strict
            (src / "run.json").write_text('{"x": NaN}', encoding="utf-8")
            with self.assertRaises(ValueError):
                tm.verify_source_horizon(hdir, "local", 42, None)

            mutations: List[Tuple[str, Any]] = [
                ("smoke", lambda m: m.__setitem__("smoke", True)),
                ("variant", lambda m: m.__setitem__("variant", "shared")),
                ("seed", lambda m: m.__setitem__("seed", 43)),
                ("status", lambda m: m.__setitem__("status", "running")),
                ("schema", lambda m: m.__setitem__("schema_version", "other")),
                ("flags", lambda m: m["model_flags"].__setitem__("state", True)),
                ("tampered_pre_sha", lambda m: (
                    m["sha256"]["weights"].__setitem__("pre.pt", "0" * 64),
                    m["save_before_eval_proof"]["pre_eval_weight_sha256"].__setitem__("pre.pt", "0" * 64),
                    m["save_before_eval_proof"]["post_eval_weight_sha256"].__setitem__("pre.pt", "0" * 64),
                )),
                ("tampered_proof_pre", lambda m: m["save_before_eval_proof"]["pre_eval_weight_sha256"].__setitem__("pre.pt", "0" * 64)),
                ("tampered_proof_post", lambda m: m["save_before_eval_proof"]["post_eval_weight_sha256"].__setitem__("pre.pt", "0" * 64)),
                ("proof_flag_false", lambda m: m["save_before_eval_proof"].__setitem__("weights_unchanged_after_eval", False)),
            ]
            for label, mut in mutations:
                with self.subTest(case=label):
                    meta = _valid_horizon_meta("local", 42, good_sha, 1234)
                    mut(meta)
                    th.atomic_write_json(src / "run.json", meta)
                    with self.assertRaises(ValueError):
                        tm.verify_source_horizon(hdir, "local", 42, None)


# --------------------------------------------------------------------------- 3 (torch), 4, 5, 6, 7
class TestMatchedStepsPipeline(unittest.TestCase):
    def setUp(self) -> None:
        _require_numpy_torch()

    def _small_sources(self) -> Dict[str, Tuple[Any, Any, Any]]:
        return {
            "SODA": _make_synthetic_source(1, 16, seed=501),
            "GODAS": _make_synthetic_source(1, 10, seed=502),
        }

    def _small_splits(self) -> Dict[str, Tuple[int, int]]:
        return {
            "soda_dev_train": (0, 6),    # 93 issues -> 5 steps/ep -> 10 steps (2 ep), last target month=97
            "soda_dev_val": (9, 13),     # vf == ds + 3 (12*9 = 108 > 97), 4 val years
            "soda_post_train": (0, 13),  # 177 issues -> 9 steps/ep -> 18 steps (2 ep)
            "godas_eval": (2, 8),
        }

    def test_verify_source_horizon_torch_checks_and_rng_purity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            h_root = Path(tmpdir) / "h"
            for variant in ("blind", "shared", "local", "state", "xro"):
                pre_sd, n_params = _make_stub_pre(variant, init_seed=200)
                _create_source_horizon_dir(h_root, variant, 42, pre_sd, n_params, add_traps=True)
                torch.manual_seed(919)
                rng_before = torch.get_rng_state()
                loaded, count, hashes = tm.verify_source_horizon(h_root, variant, 42, FlagAwareStub)
                self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
                self.assertEqual(count, n_params)
                self.assertEqual(set(loaded.keys()), set(pre_sd.keys()))
                self.assertEqual(set(hashes.keys()), {"run.json", "pre.pt"})

            # Wrong param count
            pre_sd, n_params = _make_stub_pre("local", init_seed=201)
            h_bad_p = Path(tmpdir) / "h_bad_p"
            _create_source_horizon_dir(h_bad_p, "local", 42, pre_sd, n_params + 1)
            with self.assertRaises(ValueError):
                tm.verify_source_horizon(h_bad_p, "local", 42, FlagAwareStub)

            # Wrong keys (blind weights under local)
            blind_sd, blind_p = _make_stub_pre("blind", init_seed=202)
            h_bad_k = Path(tmpdir) / "h_bad_k"
            _create_source_horizon_dir(h_bad_k, "local", 42, blind_sd, blind_p)
            with self.assertRaises(ValueError):
                tm.verify_source_horizon(h_bad_k, "local", 42, FlagAwareStub)

            # Wrong shape
            bad_shape = {k: v.clone() for k, v in pre_sd.items()}
            bad_shape["decoder.fc2.bias"] = torch.zeros(2, dtype=torch.float32)
            h_shape = Path(tmpdir) / "h_shape"
            _create_source_horizon_dir(h_shape, "local", 42, bad_shape, n_params)
            with self.assertRaises(ValueError):
                tm.verify_source_horizon(h_shape, "local", 42, FlagAwareStub)

            # Wrong dtype
            bad_dtype = {k: v.clone() for k, v in pre_sd.items()}
            bad_dtype["decoder.fc2.bias"] = pre_sd["decoder.fc2.bias"].to(torch.float64)
            h_dtype = Path(tmpdir) / "h_dtype"
            _create_source_horizon_dir(h_dtype, "local", 42, bad_dtype, n_params)
            with self.assertRaises(ValueError):
                tm.verify_source_horizon(h_dtype, "local", 42, FlagAwareStub)

            # Non-finite NaN & Inf (real and complex)
            for label, key, val in (
                ("real_nan", "decoder.fc2.bias", float("nan")),
                ("cplx_inf", "complex_w", complex(0.0, float("inf"))),
            ):
                bad_nf = {k: v.clone() for k, v in pre_sd.items()}
                bad_nf[key].view(-1)[0] = val
                h_nf = Path(tmpdir) / f"h_{label}"
                _create_source_horizon_dir(h_nf, "local", 42, bad_nf, n_params)
                with self.assertRaises(ValueError):
                    tm.verify_source_horizon(h_nf, "local", 42, FlagAwareStub)

    def test_default_10_epoch_step_counts_shapes_and_schema(self) -> None:
        sources = {
            "SODA": _make_synthetic_source(1, 100, seed=601),
            "GODAS": _make_synthetic_source(1, 36, seed=602),
        }
        pre_sd, n_params = _make_stub_pre("state", init_seed=301)
        with tempfile.TemporaryDirectory() as tmpdir:
            h_root, out_root = Path(tmpdir) / "h", Path(tmpdir) / "out"
            src_dir = _create_source_horizon_dir(h_root, "state", 42, pre_sd, n_params, add_traps=True)
            events: List[str] = []
            run_dir = tm.resolve_run_dir(out_root, "state", 42)

            def loader(_d: Path, src_name: str) -> Tuple[Any, Any, Any]:
                events.append(src_name)
                if src_name == "GODAS":
                    for fn in tm.WEIGHT_FILENAMES.values():
                        p = run_dir / fn
                        self.assertTrue(p.is_file() and p.stat().st_size > 0, f"{fn} missing before GODAS")
                    self.assertTrue((run_dir / "dev.npz").is_file() and (run_dir / "dev.npz").stat().st_size > 0)
                return sources[src_name]

            with redirect_stdout(io.StringIO()):
                rec = tm.run_matched_steps(
                    "state", 42, h_root, Path(tmpdir), out_root,
                    load_source_fn=loader, issue_index_fn=_issue_index, model_cls=FlagAwareStub,
                )

            self.assertEqual(events, ["SODA", "GODAS"])
            self.assertEqual(rec["schema_version"], "matched_v1")
            self.assertEqual(rec["status"], "completed")
            self.assertEqual(rec["variant"], "state")
            self.assertEqual(rec["seed"], 42)
            self.assertEqual(rec["model_flags"], {"local": False, "state": True, "season": True})
            self.assertEqual(rec["parameters"], n_params)
            self.assertEqual(rec["steps"], {"dev": [40, 460], "post": [50, 620]})
            self.assertEqual(rec["step_details"]["dev"], {"early_step": 40, "early_epoch": 1, "steps_per_epoch": 46, "total_steps": 460})
            self.assertEqual(rec["step_details"]["post"], {"early_step": 50, "early_epoch": 1, "steps_per_epoch": 62, "total_steps": 620})
            self.assertEqual(rec["samples"]["dev_issues"], 909)
            self.assertEqual(rec["samples"]["dev_valid_targets"], 19536)
            self.assertEqual(rec["samples"]["post_issues"], 1221)
            self.assertEqual(rec["samples"]["post_valid_targets"], 26400)
            self.assertEqual(rec["samples"]["dev_val_issues"], 297)
            self.assertEqual(rec["samples"]["dev_val_valid_targets"], 6072)
            self.assertEqual(rec["samples"]["godas_issues"], 429)
            self.assertEqual(rec["samples"]["godas_valid_targets"], 8976)

            self.assertEqual(rec["source"], {
                "run.json": th.file_sha256(src_dir / "run.json"),
                "pre.pt": th.file_sha256(src_dir / "pre.pt"),
            })
            self.assertEqual(set(rec["sha256"].keys()), {"weights", "outputs", "code"})
            self.assertEqual(set(rec["sha256"]["weights"].keys()), set(tm.WEIGHT_FILENAMES.values()))
            self.assertEqual(set(rec["sha256"]["outputs"].keys()), {"dev.npz", "godas.npz"})
            self.assertIn("train_matched_steps.py", rec["sha256"]["code"])
            for fn, digest in rec["sha256"]["weights"].items():
                self.assertEqual(digest, th.file_sha256(run_dir / fn))
            for fn, digest in rec["sha256"]["outputs"].items():
                self.assertEqual(digest, th.file_sha256(run_dir / fn))

            self.assertTrue(rec["weights_saved_before_eval"])
            proof = rec["save_before_eval_proof"]
            self.assertTrue(proof["weights_saved_before_eval"])
            self.assertTrue(proof["godas_opened"])
            self.assertTrue(proof["weights_unchanged_after_eval"])
            self.assertEqual(proof["pre_eval_weight_sha256"], proof["post_eval_weight_sha256"])
            self.assertEqual(proof["pre_eval_weight_sha256"], rec["sha256"]["weights"])
            self.assertGreaterEqual(proof["dev_eval_started_at_monotonic"], proof["weights_saved_at_monotonic"])
            self.assertGreaterEqual(proof["godas_opened_at_monotonic"], proof["dev_eval_started_at_monotonic"])

            hp = rec["hyperparams"]
            self.assertEqual(hp["ft_epochs"], 10)
            self.assertEqual(hp["order_seed"], 43)
            self.assertEqual(hp["lambda_schedule"], {"dev": [0.0] * 10, "post": [0.0] * 10})
            self.assertEqual(hp["threads"], 1)
            self.assertTrue(hp["deterministic"])
            self.assertEqual(hp["early_steps"], {"dev": 40, "post": 50})
            self.assertEqual(rec["output_keys"], {"dev.npz": ["truth", "early", "final"], "godas.npz": ["truth", "early", "final"]})
            self.assertFalse((run_dir / "failed.json").exists())
            self.assertEqual(json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["schema_version"], "matched_v1")

            with np.load(run_dir / "dev.npz") as dz:
                self.assertEqual(set(dz.files), {"truth", "early", "final"})
                for k in dz.files:
                    self.assertEqual(dz[k].shape, (22, 12, 23))
                    self.assertEqual(dz[k].dtype, np.float32)
                    self.assertTrue(np.isfinite(dz[k]).all())
            with np.load(run_dir / "godas.npz") as gz:
                self.assertEqual(set(gz.files), {"truth", "early", "final"})
                for k in gz.files:
                    self.assertEqual(gz[k].shape, (22, 12, 34))
                    self.assertEqual(gz[k].dtype, np.float32)
                    self.assertTrue(np.isfinite(gz[k]).all())

    def test_strict_causal_isolation_failure_archiving_and_tamper_guard(self) -> None:
        soda1 = _make_synthetic_source(1, 100, seed=701)
        godas = _make_synthetic_source(1, 36, seed=702)
        sf2, sy2, ss2 = soda1[0].copy(), soda1[1].copy(), soda1[2].copy()
        sf2[:, 912:] += 25.0
        ss2[:, 912:] += 25.0
        sy2[:, 74:] += 10.0
        soda2 = (sf2, sy2, ss2)

        pre_sd, n_params = _make_stub_pre("both", init_seed=703)
        with tempfile.TemporaryDirectory() as tmpdir:
            h_root = Path(tmpdir) / "h"
            _create_source_horizon_dir(h_root, "both", 44, pre_sd, n_params, add_traps=True)
            r1, r2, r_fail, r_oob, r_tamp = (Path(tmpdir) / n for n in ("r1", "r2", "rfail", "roob", "rtamp"))

            with redirect_stdout(io.StringIO()):
                tm.run_matched_steps(
                    "both", 44, h_root, Path(tmpdir), r1,
                    load_source_fn=lambda _d, s: {"SODA": soda1, "GODAS": godas}[s],
                    issue_index_fn=_issue_index, model_cls=FlagAwareStub,
                    ft_epochs=2, early_steps={"dev": 10, "post": 10},
                )
                tm.run_matched_steps(
                    "both", 44, h_root, Path(tmpdir), r2,
                    load_source_fn=lambda _d, s: {"SODA": soda2, "GODAS": godas}[s],
                    issue_index_fn=_issue_index, model_cls=FlagAwareStub,
                    ft_epochs=2, early_steps={"dev": 10, "post": 10},
                )

            d1, d2 = tm.resolve_run_dir(r1, "both", 44), tm.resolve_run_dir(r2, "both", 44)
            for fn in ("dev_early.pt", "dev_final.pt"):
                sd1 = torch.load(d1 / fn, map_location="cpu", weights_only=True)
                sd2 = torch.load(d2 / fn, map_location="cpu", weights_only=True)
                for k in sd1:
                    self.assertTrue(torch.equal(sd1[k], sd2[k]), f"SODA >=912 leaked into {fn} {k}")
            post1 = torch.load(d1 / "post_final.pt", map_location="cpu", weights_only=True)
            post2 = torch.load(d2 / "post_final.pt", map_location="cpu", weights_only=True)
            self.assertFalse(torch.equal(post1["decoder.fc2.weight"], post2["decoder.fc2.weight"]))
            with np.load(d1 / "godas.npz") as z1, np.load(d2 / "godas.npz") as z2:
                self.assertFalse(np.array_equal(z1["final"], z2["final"]))

            # Out-of-bounds SODA split & multi-member SODA fail cleanly with failed.json
            small_soda = _make_synthetic_source(2, 10, seed=704)
            with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                tm.run_matched_steps(
                    "both", 44, h_root, Path(tmpdir), r_oob,
                    load_source_fn=lambda _d, s: {"SODA": small_soda, "GODAS": godas}[s],
                    issue_index_fn=_issue_index, model_cls=FlagAwareStub,
                    splits=self._small_splits(), ft_epochs=1, early_steps={"dev": 2, "post": 2},
                )
            d_oob = tm.resolve_run_dir(r_oob, "both", 44)
            self.assertTrue((d_oob / "failed.json").is_file())
            self.assertFalse((d_oob / "run.json").exists())

            # Mid-run GODAS failure archives failed.json without run.json
            def failing_loader(_d: Path, src_name: str):
                if src_name == "GODAS":
                    raise RuntimeError("simulated godas failure")
                return soda1

            with redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "simulated godas failure"):
                    tm.run_matched_steps(
                        "both", 44, h_root, Path(tmpdir), r_fail,
                        load_source_fn=failing_loader, issue_index_fn=_issue_index,
                        model_cls=FlagAwareStub, splits=self._small_splits(),
                        ft_epochs=1, early_steps={"dev": 2, "post": 2},
                    )
            dfail = tm.resolve_run_dir(r_fail, "both", 44)
            self.assertTrue((dfail / "failed.json").is_file())
            self.assertFalse((dfail / "run.json").exists())
            failed = json.loads((dfail / "failed.json").read_text(encoding="utf-8"))
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(failed["variant"], "both")
            self.assertEqual(failed["seed"], 44)
            self.assertIn("RuntimeError: simulated godas failure", failed["error"])

            # Post-eval weight tampering detected and raises RuntimeError
            d_tamp = tm.resolve_run_dir(r_tamp, "both", 44)

            def tampering_loader(_d: Path, src_name: str):
                if src_name == "GODAS":
                    (d_tamp / "dev_early.pt").write_bytes(b"corrupted")
                return {"SODA": soda1, "GODAS": godas}[src_name]

            with redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "SHA256 changed"):
                    tm.run_matched_steps(
                        "both", 44, h_root, Path(tmpdir), r_tamp,
                        load_source_fn=tampering_loader, issue_index_fn=_issue_index,
                        model_cls=FlagAwareStub, splits=self._small_splits(),
                        ft_epochs=1, early_steps={"dev": 2, "post": 2},
                    )
            self.assertTrue((d_tamp / "failed.json").is_file())
            self.assertFalse((d_tamp / "run.json").exists())

    def test_flag_networks_numerics_manual_eval_determinism_and_anchored_equivalence(self) -> None:
        sources, splits = self._small_sources(), self._small_splits()
        variants = ("blind", "shared", "local", "state", "both", "xro")
        sf, sy, ss = sources["SODA"]
        gf, gy, gs = sources["GODAS"]
        val_lo, val_hi = splits["soda_dev_val"]
        self.assertEqual((val_lo, val_hi), (9, 13))
        sm, so, sr, smo, sv = _issue_index(1, 16, val_lo, val_hi)
        gm, go, gr, gmo, gv = _issue_index(1, 10, 2, 8)

        with tempfile.TemporaryDirectory() as tmpdir:
            h_root, out_root = Path(tmpdir) / "h", Path(tmpdir) / "out"
            param_counts: Dict[str, int] = {}

            for variant in variants:
                with self.subTest(variant=variant):
                    pre_sd, n_params = _make_stub_pre(variant, init_seed=800)
                    param_counts[variant] = n_params
                    _create_source_horizon_dir(h_root, variant, 42, pre_sd, n_params, add_traps=True)
                    with redirect_stdout(io.StringIO()):
                        rec = tm.run_matched_steps(
                            variant, 42, h_root, Path(tmpdir), out_root,
                            load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                            model_cls=FlagAwareStub, splits=splits, ft_epochs=2,
                            early_steps={"dev": 3, "post": 4},
                        )

                    self.assertEqual(rec["parameters"], n_params)
                    self.assertEqual(rec["model_flags"], dict(zip(("local", "state", "season"), th.variant_flags(variant))))
                    # Pure label loss even for xro
                    for stage in ("dev", "post"):
                        self.assertEqual(rec["hyperparams"]["lambda_schedule"][stage], [0.0, 0.0])
                        for ep in rec["epoch_losses"][stage]:
                            self.assertEqual(ep["lambda"], 0.0)
                            self.assertIsNone(ep["distill_mse"])
                            self.assertAlmostEqual(ep["loss"], ep["obs_mse"], places=12)

                    run_dir = tm.resolve_run_dir(out_root, variant, 42)
                    dev_early_sd = torch.load(run_dir / "dev_early.pt", map_location="cpu", weights_only=True)
                    dev_final_sd = torch.load(run_dir / "dev_final.pt", map_location="cpu", weights_only=True)
                    post_early_sd = torch.load(run_dir / "post_early.pt", map_location="cpu", weights_only=True)
                    post_final_sd = torch.load(run_dir / "post_final.pt", map_location="cpu", weights_only=True)

                    self.assertFalse(torch.equal(pre_sd["decoder.fc2.weight"], dev_early_sd["decoder.fc2.weight"]))
                    self.assertFalse(torch.equal(dev_early_sd["decoder.fc2.weight"], dev_final_sd["decoder.fc2.weight"]))
                    self.assertFalse(torch.equal(pre_sd["decoder.fc2.weight"], post_early_sd["decoder.fc2.weight"]))
                    self.assertFalse(torch.equal(post_early_sd["decoder.fc2.weight"], post_final_sd["decoder.fc2.weight"]))

                    # Manual reload & inference reproduces dev.npz and godas.npz bitwise
                    def manual_grid(sd: Dict[str, Any], f: Any, y: Any, s: Any, m: Any, o: Any, r: Any, mo: Any, v: Any, lo: int, hi: int):
                        net = th._clone_from_state_dict(FlagAwareStub, variant, sd)
                        th._freeze_model(net)
                        return th.assemble_grid(th.predict_issues(net, f, s, m, o), y, m, r, mo, v, lo, hi)[1]

                    with np.load(run_dir / "dev.npz") as dz, np.load(run_dir / "godas.npz") as gz:
                        self.assertEqual(dz["final"].shape, (22, 12, val_hi - val_lo))
                        pre_dev = manual_grid(pre_sd, sf, sy, ss, sm, so, sr, smo, sv, val_lo, val_hi)
                        pre_godas = manual_grid(pre_sd, gf, gy, gs, gm, go, gr, gmo, gv, 2, 8)
                        self.assertFalse(np.array_equal(pre_dev, dz["early"]))
                        self.assertFalse(np.array_equal(dz["early"], dz["final"]))
                        self.assertFalse(np.array_equal(pre_godas, gz["early"]))
                        self.assertFalse(np.array_equal(gz["early"], gz["final"]))
                        np.testing.assert_array_equal(dz["early"], manual_grid(dev_early_sd, sf, sy, ss, sm, so, sr, smo, sv, val_lo, val_hi))
                        np.testing.assert_array_equal(dz["final"], manual_grid(dev_final_sd, sf, sy, ss, sm, so, sr, smo, sv, val_lo, val_hi))
                        np.testing.assert_array_equal(gz["early"], manual_grid(post_early_sd, gf, gy, gs, gm, go, gr, gmo, gv, 2, 8))
                        np.testing.assert_array_equal(gz["final"], manual_grid(post_final_sd, gf, gy, gs, gm, go, gr, gmo, gv, 2, 8))

            # Flag-specific parameter counts strictly reflect enabled submodules
            self.assertLess(param_counts["blind"], param_counts["shared"])
            self.assertLess(param_counts["shared"], param_counts["local"])
            self.assertLess(param_counts["local"], param_counts["state"])
            self.assertLess(param_counts["state"], param_counts["both"])
            self.assertEqual(param_counts["both"], param_counts["xro"])

            # Bitwise determinism, non-intrusiveness of early_step, seed differentiation, and anchored labels equivalence
            out_dup, out_alt_early, out_s43, out_anc = (Path(tmpdir) / n for n in ("dup", "alt_early", "s43", "anc"))
            xro_pre, xro_params = _make_stub_pre("xro", init_seed=800)
            _create_source_horizon_dir(h_root, "xro", 43, xro_pre, xro_params, add_traps=True)

            with redirect_stdout(io.StringIO()):
                rec_orig = json.loads((tm.resolve_run_dir(out_root, "xro", 42) / "run.json").read_text(encoding="utf-8"))
                rec_dup = tm.run_matched_steps(
                    "xro", 42, h_root, Path(tmpdir), out_dup,
                    load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                    model_cls=FlagAwareStub, splits=splits, ft_epochs=2, early_steps={"dev": 3, "post": 4},
                )
                rec_alt = tm.run_matched_steps(
                    "xro", 42, h_root, Path(tmpdir), out_alt_early,
                    load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                    model_cls=FlagAwareStub, splits=splits, ft_epochs=2, early_steps={"dev": 6, "post": 9},
                )
                tm.run_matched_steps(
                    "xro", 43, h_root, Path(tmpdir), out_s43,
                    load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                    model_cls=FlagAwareStub, splits=splits, ft_epochs=2, early_steps={"dev": 3, "post": 4},
                )
                rec_anc = ta.run_anchored(
                    "labels", 42, h_root, out_anc, Path(tmpdir),
                    load_source_fn=lambda _d, s: sources[s], issue_index_fn=_issue_index,
                    model_cls=FlagAwareStub, splits=splits, ft_epochs=2, early_steps={"dev": 3, "post": 4},
                )

            d_orig = tm.resolve_run_dir(out_root, "xro", 42)
            d_dup = tm.resolve_run_dir(out_dup, "xro", 42)
            d_alt = tm.resolve_run_dir(out_alt_early, "xro", 42)
            d_s43 = tm.resolve_run_dir(out_s43, "xro", 43)
            d_anc = ta.resolve_run_dir(out_anc, "labels", 42)

            # Bitwise determinism & exact equivalence with train_anchored("labels")
            self.assertEqual(rec_orig["epoch_losses"], rec_dup["epoch_losses"])
            self.assertEqual(rec_orig["epoch_losses"], rec_alt["epoch_losses"])
            self.assertEqual(rec_orig["epoch_losses"], rec_anc["epoch_losses"])
            for fn in tm.WEIGHT_FILENAMES.values():
                sd_o = torch.load(d_orig / fn, map_location="cpu", weights_only=True)
                sd_d = torch.load(d_dup / fn, map_location="cpu", weights_only=True)
                sd_a = torch.load(d_anc / fn, map_location="cpu", weights_only=True)
                for k in sd_o:
                    self.assertTrue(torch.equal(sd_o[k], sd_d[k]), f"Determinism mismatch {fn} {k}")
                    self.assertTrue(torch.equal(sd_o[k], sd_a[k]), f"Anchored labels mismatch {fn} {k}")

            # Non-intrusiveness of early_step: finals equal bitwise, early differs
            for fn in ("dev_final.pt", "post_final.pt"):
                sd_o = torch.load(d_orig / fn, map_location="cpu", weights_only=True)
                sd_t = torch.load(d_alt / fn, map_location="cpu", weights_only=True)
                for k in sd_o:
                    self.assertTrue(torch.equal(sd_o[k], sd_t[k]), f"early_step perturbed {fn} {k}")
            sd_eo = torch.load(d_orig / "dev_early.pt", map_location="cpu", weights_only=True)
            sd_et = torch.load(d_alt / "dev_early.pt", map_location="cpu", weights_only=True)
            self.assertFalse(torch.equal(sd_eo["decoder.fc2.weight"], sd_et["decoder.fc2.weight"]))

            # Different seed (order_seed = seed + 1) yields different weights even from same pre.pt
            sd_42 = torch.load(d_orig / "dev_final.pt", map_location="cpu", weights_only=True)
            sd_43 = torch.load(d_s43 / "dev_final.pt", map_location="cpu", weights_only=True)
            self.assertFalse(torch.equal(sd_42["decoder.fc2.weight"], sd_43["decoder.fc2.weight"]))

            # Forecasts match train_anchored("labels") bitwise
            with np.load(d_orig / "dev.npz") as md, np.load(d_anc / "dev.npz") as ad:
                np.testing.assert_array_equal(md["truth"], ad["truth"])
                np.testing.assert_array_equal(md["early"], ad["dev_early"])
                np.testing.assert_array_equal(md["final"], ad["dev_final"])
            with np.load(d_orig / "godas.npz") as mg, np.load(d_anc / "godas.npz") as ag:
                np.testing.assert_array_equal(mg["truth"], ag["truth"])
                np.testing.assert_array_equal(mg["early"], ag["post_early"])
                np.testing.assert_array_equal(mg["final"], ag["post_final"])


if __name__ == "__main__":
    unittest.main()
