"""Unit tests for scripts.train_routed using synthetic inputs only.

Stdlib/contract tests run even when numpy/scipy/torch are unavailable.
Numeric/PyTorch tests skip cleanly via unittest.SkipTest when torch or numpy is
absent. Never touches real climate data or files outside temporary directories.
"""

import ast
import builtins
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import train_horizon as th  # noqa: E402
from scripts import train_routed as tr  # noqa: E402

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
    states = (rng.normal(0.2, 0.7, size=(n_members, n_months, 10)) * scale).astype(np.float32)
    return (
        np.ascontiguousarray(fields, dtype=np.float32),
        np.ascontiguousarray(labels, dtype=np.float32),
        np.ascontiguousarray(states, dtype=np.float32),
    )


if torch is not None:

    class StubOceanNet(nn.Module):
        """Lightweight HorizonNet(True, True, True) stand-in with Dropout for RNG parity."""

        def __init__(self, local: bool, state: bool, season: bool = True) -> None:
            super().__init__()
            if not (local is True and state is True and season is True):
                raise ValueError(f"Expected (True, True, True), got {(local, state, season)}")
            self.field_proj = nn.Linear(6, 22)
            self.state_proj = nn.Linear(30, 22)
            self.season_emb = nn.Embedding(12, 22)
            self.drop = nn.Dropout(p=0.25)

        def forward(self, x: Any, origin: Any, states: Any) -> Any:
            feat = x.mean(dim=(-2, -1)).reshape(x.shape[0], 6)
            h = self.field_proj(feat) + self.state_proj(states.reshape(states.shape[0], 30))
            h = h + self.season_emb(torch.remainder(origin, 12))
            return self.drop(h)


    class StubGate(nn.Module):
        """Contract-compliant 4-expert convex Gate stub (no dropout, no RNG mutation in forward)."""

        def __init__(self, variant: str) -> None:
            super().__init__()
            if variant not in tr.GATE_VARIANTS:
                raise ValueError(f"Unknown gate variant {variant!r}")
            self.variant = variant
            self.logits = nn.Parameter(torch.randn(22, 4) * 0.1)
            self.state_proj = nn.Linear(10, 4)

        def forward(self, ocean: Any, physical: Any, origin: Any, states: Any) -> Tuple[Any, Any]:
            if ocean.ndim != 2 or ocean.shape[1] != 22:
                raise ValueError(f"Unexpected ocean shape {tuple(ocean.shape)}")
            if physical.ndim != 3 or physical.shape[1:] != (22, 2):
                raise ValueError(f"Unexpected physical shape {tuple(physical.shape)}")
            if origin.ndim != 1 or origin.dtype != torch.long:
                raise ValueError(f"Unexpected origin {origin.shape}/{origin.dtype}")
            if states.ndim != 3 or states.shape[1:] != (3, 10):
                raise ValueError(f"Unexpected states shape {tuple(states.shape)}")
            raw = self.logits.unsqueeze(0) + 0.05 * self.state_proj(states[:, -1, :]).unsqueeze(1)
            weights = torch.softmax(raw, dim=-1)
            experts = torch.stack([ocean, physical[:, :, 0], physical[:, :, 1], torch.zeros_like(ocean)], dim=-1)
            return (weights * experts).sum(dim=-1), weights


    class BadWeightsGate(nn.Module):
        """Gate returning configurable invalid outputs to test simplex/NaN rejection."""

        mode = "non_sum"

        def __init__(self, variant: str) -> None:
            super().__init__()
            self.bias = nn.Parameter(torch.zeros(22))

        def forward(self, ocean: Any, physical: Any, origin: Any, states: Any) -> Tuple[Any, Any]:
            bsz = ocean.shape[0]
            pred = ocean + self.bias
            if self.mode == "nan_pred":
                pred = pred.clone()
                pred[0, 0] = float("nan")
                wt = torch.full((bsz, 22, 4), 0.25, dtype=torch.float32)
            elif self.mode == "negative":
                wt = torch.tensor([-0.1, 0.4, 0.4, 0.3], dtype=torch.float32).view(1, 1, 4).expand(bsz, 22, 4).clone()
            else:
                wt = torch.full((bsz, 22, 4), 0.3, dtype=torch.float32)
            return pred, wt


    class StubRoutedForecast:
        """Deterministic in-memory stub for models.routed_forecast recording every call."""

        def __init__(
            self,
            on_crossfit: Optional[Callable[[Any, Any, int], None]] = None,
            on_frozen: Optional[Callable[[Any, Any, Any], None]] = None,
            gate_cls: Any = None,
        ) -> None:
            self.crossfit_calls: List[Dict[str, Any]] = []
            self.frozen_calls: List[Dict[str, Any]] = []
            self.on_crossfit = on_crossfit
            self.on_frozen = on_frozen
            self.Gate = StubGate if gate_cls is None else gate_cls

        def crossfit_states(self, series: Any, origins: Any, folds: int = 10) -> Any:
            ser = np.array(series, dtype=np.float32, copy=True)
            ori = np.array(origins, dtype=np.int64, copy=True)
            self.crossfit_calls.append({"series": ser, "origins": ori, "folds": folds})
            if self.on_crossfit is not None:
                self.on_crossfit(ser, ori, folds)
            leads = np.arange(2, 24, dtype=np.float32)[None, :]
            mean0 = float(np.mean(ser[:, 0]))
            base = ser[ori, 0:1] * np.exp(-0.06 * leads) + 0.1 * mean0
            full = base + 0.02 * np.sin(ori[:, None].astype(np.float32) * 0.5)
            cut = 0.75 * base - 0.01 * np.cos(leads)
            return np.ascontiguousarray(np.stack([full, cut], axis=-1), dtype=np.float32)

        def frozen_states(self, series: Any, initial: Any, origins: Any) -> Any:
            ser = np.array(series, dtype=np.float32, copy=True)
            ini = np.array(initial, dtype=np.float32, copy=True)
            ori = np.array(origins, dtype=np.int64, copy=True)
            self.frozen_calls.append({"series": ser, "initial": ini, "origins": ori})
            if self.on_frozen is not None:
                self.on_frozen(ser, ini, ori)
            leads = np.arange(2, 24, dtype=np.float32)[None, :]
            mean0 = float(np.mean(ser[:, 0]))
            base = ini[:, 0:1] * np.exp(-0.06 * leads) + 0.1 * mean0
            full = base + 0.02 * np.sin(ori[:, None].astype(np.float32) * 0.5)
            cut = 0.75 * base - 0.01 * np.cos(leads)
            return np.ascontiguousarray(np.stack([full, cut], axis=-1), dtype=np.float32)


    def _make_valid_both(
        horizon_dir: Path,
        seed: int = 42,
        model_cls: Any = StubOceanNet,
        meta_patch: Optional[Callable[[Dict[str, Any]], None]] = None,
        state_override: Optional[Any] = None,
        raw_bytes_override: Optional[bytes] = None,
    ) -> Tuple[Path, str, Any]:
        src_dir = Path(horizon_dir) / "both" / f"S{seed}"
        src_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed)
        net = model_cls(True, True, True)
        pre_path = src_dir / "pre.pt"
        if raw_bytes_override is not None:
            pre_path.write_bytes(raw_bytes_override)
        else:
            obj = net.state_dict() if state_override is None else state_override
            torch.save(obj, pre_path)
        pre_sha = th.file_sha256(pre_path)
        meta: Dict[str, Any] = {
            "schema_version": "horizon_v1",
            "status": "completed",
            "smoke": False,
            "variant": "both",
            "seed": int(seed),
            "distill_mode": None,
            "parameters": int(th.count_parameters(net)),
            "model_flags": {"local": True, "state": True, "season": True},
            "hyperparams": {
                "pre_epochs": 24,
                "pre_lr": 0.002,
                "pre_batch_size": 128,
                "weight_decay": 0.0001,
                "grad_clip": 1.0,
                "deterministic": True,
                "splits": {"cmip": [0, 141]},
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
        if meta_patch is not None:
            meta_patch(meta)
        (src_dir / "run.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return src_dir, pre_sha, net


# --------------------------------------------------------------------------- 1 & 2: pure stdlib
class TestCLIAndDirectoryContract(unittest.TestCase):
    """Pure stdlib contract tests; run even without numpy/scipy/torch."""

    def test_top_level_imports_are_stdlib_only(self) -> None:
        src = (REPO_ROOT / "scripts" / "train_routed.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {"numpy", "scipy", "torch", "scripts", "models", "indices"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden)

    def test_cli_accepts_all_variants_seeds_defaults_and_custom_paths(self) -> None:
        parser = tr.build_arg_parser()
        self.assertEqual(
            tr.VARIANTS,
            ("static", "calendar", "dual", "full_only", "cut_only", "shrink", "plain"),
        )
        for variant in tr.VARIANTS:
            for seed in tr.SEEDS:
                args = parser.parse_args(["--variant", variant, "--seed", str(seed)])
                self.assertEqual(args.variant, variant)
                self.assertEqual(args.seed, seed)
                self.assertEqual(args.horizon, Path("runs/horizon-v1"))
                self.assertEqual(args.out_root, Path("runs/routed-v1"))
                self.assertEqual(args.data, Path("data"))

        custom = parser.parse_args([
            "--horizon", "h_dir", "--variant", "dual", "--seed", "43",
            "--out-root", "o_dir", "--data", "d_dir",
        ])
        self.assertEqual(custom.horizon, Path("h_dir"))
        self.assertEqual(custom.variant, "dual")
        self.assertEqual(custom.seed, 43)
        self.assertEqual(custom.out_root, Path("o_dir"))
        self.assertEqual(custom.data, Path("d_dir"))

    def test_cli_rejects_invalid_variant_seed_and_missing_args(self) -> None:
        parser = tr.build_arg_parser()
        for bad in (
            ["--variant", "unknown", "--seed", "42"],
            ["--variant", "both", "--seed", "42"],
            ["--variant", "dual", "--seed", "41"],
            ["--variant", "dual", "--seed", "45"],
            ["--variant", "dual"],
            ["--seed", "42"],
        ):
            with self.subTest(argv=bad):
                with self.assertRaises(SystemExit):
                    parser.parse_args(bad)

    def test_resolve_run_dir_and_invalid_inputs(self) -> None:
        root = Path("runs/routed-v1")
        for v in tr.VARIANTS:
            for s in tr.SEEDS:
                self.assertEqual(tr.resolve_run_dir(root, v, s), root / v / f"S{s}")
        with self.assertRaises(ValueError):
            tr.resolve_run_dir(root, "both", 42)
        with self.assertRaises(ValueError):
            tr.resolve_run_dir(root, "dual", 99)
        with self.assertRaises(ValueError):
            tr.resolve_run_dir(root, "dual", True)  # type: ignore[arg-type]

    def test_existing_output_dir_raises_without_modifying_or_writing_failed_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "routed"
            existing = tr.resolve_run_dir(out_root, "dual", 42)
            existing.mkdir(parents=True, exist_ok=False)
            sentinel = existing / "sentinel.txt"
            sentinel.write_text("keep-me", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                tr.run_routed("dual", 42, Path(tmpdir) / "h", out_root, Path(tmpdir) / "d")

            for bad_ep in (0, -1, True):
                with self.subTest(bad_ft_epochs=bad_ep):
                    with self.assertRaises(ValueError):
                        tr.run_routed("dual", 42, Path(tmpdir) / "h", Path(tmpdir) / "ep_out", Path(tmpdir) / "d", ft_epochs=bad_ep)  # type: ignore[arg-type]

            self.assertEqual(sorted(p.name for p in existing.iterdir()), ["sentinel.txt"])
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep-me")
            self.assertFalse((existing / "failed.json").exists())


# --------------------------------------------------------------------------- 3: source verification
@unittest.skipIf(torch is None or np is None, "torch and numpy are required")
class TestSourceBothVerification(unittest.TestCase):
    def test_valid_source_uses_weights_only_and_never_opens_eval_or_post_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            src_dir, pre_sha, ref_net = _make_valid_both(h_dir, seed=42)
            # Plant forbidden files in both/S42; none may ever be opened during verification.
            forbidden_names = {"dev.npz", "godas.npz", "dev.pt", "post.pt"}
            for name in forbidden_names:
                (src_dir / name).write_bytes(b"FORBIDDEN")

            opened_in_src: List[str] = []
            src_dir_resolved = src_dir.resolve()
            orig_open = builtins.open
            orig_io_open = io.open
            load_kwargs: List[Dict[str, Any]] = []
            orig_torch_load = torch.load

            def spy_open(file: Any, *args: Any, **kwargs: Any) -> Any:
                try:
                    p = Path(file)
                    if p.parent.resolve() == src_dir_resolved:
                        opened_in_src.append(p.name)
                except Exception:
                    pass
                return orig_open(file, *args, **kwargs)

            def spy_torch_load(*args: Any, **kwargs: Any) -> Any:
                load_kwargs.append(dict(kwargs))
                return orig_torch_load(*args, **kwargs)

            builtins.open = spy_open  # type: ignore[assignment]
            io.open = spy_open  # type: ignore[assignment]
            torch.load = spy_torch_load  # type: ignore[assignment]
            try:
                state, n_params, info = tr.verify_source_both(h_dir, 42, StubOceanNet)
            finally:
                builtins.open = orig_open
                io.open = orig_io_open
                torch.load = orig_torch_load

            self.assertEqual(n_params, th.count_parameters(ref_net))
            self.assertEqual(info["variant"], "both")
            self.assertEqual(info["seed"], 42)
            self.assertEqual(info["pre_pt_sha256"], pre_sha)
            self.assertEqual(info["run_json_sha256"], th.file_sha256(src_dir / "run.json"))
            self.assertEqual(set(info.keys()), {"variant", "seed", "run_json_sha256", "pre_pt_sha256"})
            for k, v in ref_net.state_dict().items():
                self.assertTrue(torch.equal(state[k], v))
            self.assertEqual(len(load_kwargs), 1)
            self.assertIs(load_kwargs[0].get("weights_only"), True)
            self.assertEqual(load_kwargs[0].get("map_location"), "cpu")
            self.assertTrue(set(opened_in_src).isdisjoint(forbidden_names))

    def test_rejects_missing_files_and_failed_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            with self.assertRaises(FileNotFoundError):
                tr.verify_source_both(h_dir, 42, StubOceanNet)

            src_dir, _, _ = _make_valid_both(h_dir, seed=42)
            (src_dir / "failed.json").write_text('{"status": "failed"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "failed.json"):
                tr.verify_source_both(h_dir, 42, StubOceanNet)
            (src_dir / "failed.json").unlink()

            (src_dir / "pre.pt").unlink()
            with self.assertRaises(FileNotFoundError):
                tr.verify_source_both(h_dir, 42, StubOceanNet)

        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            src_dir, _, _ = _make_valid_both(h_dir, seed=43)
            (src_dir / "run.json").unlink()
            with self.assertRaises(FileNotFoundError):
                tr.verify_source_both(h_dir, 43, StubOceanNet)

    def test_rejects_invalid_metadata_and_proof_fields(self) -> None:
        mutations: List[Tuple[str, Callable[[Dict[str, Any]], None]]] = [
            ("schema", lambda m: m.__setitem__("schema_version", "horizon_v0")),
            ("status", lambda m: m.__setitem__("status", "running")),
            ("smoke", lambda m: m.__setitem__("smoke", True)),
            ("variant", lambda m: m.__setitem__("variant", "xro")),
            ("seed_wrong", lambda m: m.__setitem__("seed", 43)),
            ("seed_bool", lambda m: m.__setitem__("seed", True)),
            ("distill_mode", lambda m: m.__setitem__("distill_mode", "xro")),
            ("flags_false", lambda m: m["model_flags"].__setitem__("local", False)),
            ("flags_int", lambda m: m["model_flags"].__setitem__("local", 1)),
            ("pre_epochs", lambda m: m["hyperparams"].__setitem__("pre_epochs", 1)),
            ("pre_lr", lambda m: m["hyperparams"].__setitem__("pre_lr", 0.001)),
            ("pre_batch", lambda m: m["hyperparams"].__setitem__("pre_batch_size", 64)),
            ("weight_decay", lambda m: m["hyperparams"].__setitem__("weight_decay", 0.0)),
            ("grad_clip", lambda m: m["hyperparams"].__setitem__("grad_clip", 2.0)),
            ("deterministic", lambda m: m["hyperparams"].__setitem__("deterministic", False)),
            ("cmip_split", lambda m: m["hyperparams"]["splits"].__setitem__("cmip", [0, 140])),
            ("weights_pre", lambda m: m["weights"].__setitem__("pre", "other.pt")),
            ("bad_hex", lambda m: m["sha256"]["weights"].__setitem__("pre.pt", "z" * 64)),
            ("proof_saved", lambda m: m["save_before_eval_proof"].__setitem__("weights_saved_before_eval", False)),
            ("proof_unchanged", lambda m: m["save_before_eval_proof"].__setitem__("weights_unchanged_after_eval", False)),
            ("proof_post_sha", lambda m: m["save_before_eval_proof"]["post_eval_weight_sha256"].__setitem__("pre.pt", "0" * 64)),
            ("param_count", lambda m: m.__setitem__("parameters", int(m["parameters"]) + 1)),
            ("param_missing", lambda m: m.pop("parameters", None)),
            ("param_none", lambda m: m.__setitem__("parameters", None)),
            ("param_bool", lambda m: m.__setitem__("parameters", True)),
        ]
        for label, fn in mutations:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmpdir:
                    h_dir = Path(tmpdir) / "horizon"
                    _make_valid_both(h_dir, seed=42, meta_patch=fn)
                    with self.assertRaises(ValueError):
                        tr.verify_source_both(h_dir, 42, StubOceanNet)

    def test_rejects_forged_corrupted_nonfinite_and_mismatched_pre_pt(self) -> None:
        # 1) Tampered bytes after hashing -> SHA256 mismatch
        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            src_dir, _, _ = _make_valid_both(h_dir, seed=42)
            with open(src_dir / "pre.pt", "ab") as h:
                h.write(b"\x00")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                tr.verify_source_both(h_dir, 42, StubOceanNet)

        # 2) Corrupted bytes with matching SHA256 -> torch.load fails
        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            _make_valid_both(h_dir, seed=42, raw_bytes_override=b"not-a-torch-checkpoint")
            with self.assertRaises(Exception):
                tr.verify_source_both(h_dir, 42, StubOceanNet)

        # 3) Non-mapping object saved with matching SHA256 -> ValueError
        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            _make_valid_both(h_dir, seed=42, state_override=[torch.zeros(2)])
            with self.assertRaisesRegex(ValueError, "state_dict mapping"):
                tr.verify_source_both(h_dir, 42, StubOceanNet)

        # 4) Non-finite tensor inside state_dict -> ValueError
        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            net = StubOceanNet(True, True, True)
            bad_sd = {k: v.clone() for k, v in net.state_dict().items()}
            bad_sd["field_proj.weight"][0, 0] = float("nan")
            _make_valid_both(h_dir, seed=42, state_override=bad_sd)
            with self.assertRaisesRegex(ValueError, "Invalid or non-finite"):
                tr.verify_source_both(h_dir, 42, StubOceanNet)

        # 5) Unexpected state_dict key -> strict load_state_dict fails
        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            net = StubOceanNet(True, True, True)
            bad_sd = {k: v.clone() for k, v in net.state_dict().items()}
            bad_sd["extra_forged_key"] = torch.zeros(3)
            _make_valid_both(h_dir, seed=42, state_override=bad_sd)
            with self.assertRaises(RuntimeError):
                tr.verify_source_both(h_dir, 42, StubOceanNet)

        # 6) Mismatched tensor dtype (float64 instead of float32) -> rejected before silent cast
        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            net = StubOceanNet(True, True, True)
            bad_sd = {k: v.clone() for k, v in net.state_dict().items()}
            bad_sd["field_proj.weight"] = bad_sd["field_proj.weight"].to(torch.float64)
            _make_valid_both(h_dir, seed=42, state_override=bad_sd)
            with self.assertRaisesRegex(ValueError, "dtype mismatch"):
                tr.verify_source_both(h_dir, 42, StubOceanNet)


# --------------------------------------------------------------------------- 4: temporal & input bounds
@unittest.skipIf(torch is None or np is None, "torch and numpy are required")
class TestTemporalAndInputBounds(unittest.TestCase):
    def test_rejects_invalid_splits_overlap_and_multimember_sources(self) -> None:
        soda_1 = _make_synthetic_source(1, 100, seed=11)
        soda_2 = _make_synthetic_source(2, 100, seed=12)
        godas_1 = _make_synthetic_source(1, 36, seed=13)
        godas_2 = _make_synthetic_source(2, 36, seed=14)

        bad_cases: List[Tuple[str, Dict[str, Any], Dict[str, Tuple[int, int]]]] = [
            ("dev_first_nonzero", {"SODA": soda_1, "GODAS": godas_1}, {"soda_dev_train": (1, 74)}),
            ("post_first_nonzero", {"SODA": soda_1, "GODAS": godas_1}, {"soda_post_train": (2, 100)}),
            ("val_overlaps_dev", {"SODA": soda_1, "GODAS": godas_1}, {"soda_dev_train": (0, 74), "soda_dev_val": (75, 100)}),
            ("val_overlaps_dev_3m_label", {"SODA": soda_1, "GODAS": godas_1}, {"soda_dev_train": (0, 74), "soda_dev_val": (76, 100)}),
            ("val_overlaps_dev_synth_plus2", {"SODA": soda_1, "GODAS": godas_1}, {"soda_dev_train": (0, 20), "soda_dev_val": (22, 30), "soda_post_train": (0, 25)}),
            ("soda_oob", {"SODA": soda_1, "GODAS": godas_1}, {"soda_post_train": (0, 101)}),
            ("godas_oob", {"SODA": soda_1, "GODAS": godas_1}, {"soda_dev_train": (0, 20), "soda_dev_val": (23, 30), "soda_post_train": (0, 25), "godas_eval": (2, 37)}),
            ("multi_member_soda", {"SODA": soda_2, "GODAS": godas_1}, {}),
            ("multi_member_godas", {"SODA": soda_1, "GODAS": godas_2}, {"soda_dev_train": (0, 20), "soda_dev_val": (23, 30), "soda_post_train": (0, 25)}),
            ("unknown_split_key", {"SODA": soda_1, "GODAS": godas_1}, {"cmip": (0, 10)}),
        ]
        for label, srcs, sp in bad_cases:
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmpdir:
                    h_dir = Path(tmpdir) / "horizon"
                    _make_valid_both(h_dir, seed=42)
                    with self.assertRaises(ValueError):
                        with redirect_stdout(io.StringIO()):
                            tr.run_routed(
                                "dual", 42, h_dir, Path(tmpdir) / "out", Path(tmpdir),
                                load_source_fn=lambda _d, s, _srcs=srcs: _srcs[s],
                                issue_index_fn=_issue_index, model_cls=StubOceanNet,
                                routed_mod=StubRoutedForecast(), splits=sp, ft_epochs=1,
                            )

    def test_exact_912_and_1224_cutoffs_dev_isolation_and_no_godas_fitting(self) -> None:
        soda = _make_synthetic_source(1, 100, seed=21)
        godas = _make_synthetic_source(1, 36, seed=22)

        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            _make_valid_both(h_dir, seed=42)

            rf1 = StubRoutedForecast()
            out1 = Path(tmpdir) / "r1"
            with redirect_stdout(io.StringIO()):
                rec1 = tr.run_routed(
                    "dual", 42, h_dir, out1, Path(tmpdir),
                    load_source_fn=lambda _d, s: {"SODA": soda, "GODAS": godas}[s],
                    issue_index_fn=_issue_index, model_cls=StubOceanNet,
                    routed_mod=rf1, ft_epochs=1,
                )

            # Verify crossfit_states received exact 912 (dev) and 1224 (post) segments & origins [2..T-2]
            self.assertEqual(len(rf1.crossfit_calls), 2)
            self.assertEqual(rf1.crossfit_calls[0]["series"].shape, (912, 10))
            self.assertEqual(rf1.crossfit_calls[0]["folds"], 10)
            np.testing.assert_array_equal(rf1.crossfit_calls[0]["series"], soda[2][0, :912])
            np.testing.assert_array_equal(rf1.crossfit_calls[0]["origins"], np.arange(2, 911, dtype=np.int64))

            self.assertEqual(rf1.crossfit_calls[1]["series"].shape, (1224, 10))
            self.assertEqual(rf1.crossfit_calls[1]["folds"], 10)
            np.testing.assert_array_equal(rf1.crossfit_calls[1]["series"], soda[2][0, :1224])
            np.testing.assert_array_equal(rf1.crossfit_calls[1]["origins"], np.arange(2, 1223, dtype=np.int64))

            # Verify frozen_states: call 0 fits on SODA[:912], call 1 fits on SODA[:1224] and evaluates GODAS initial states
            self.assertEqual(len(rf1.frozen_calls), 2)
            np.testing.assert_array_equal(rf1.frozen_calls[0]["series"], soda[2][0, :912])
            _, dev_val_o, _, _, _ = _issue_index(1, 100, 77, 100)
            np.testing.assert_array_equal(rf1.frozen_calls[0]["origins"], dev_val_o)
            np.testing.assert_array_equal(rf1.frozen_calls[0]["initial"], soda[2][0, dev_val_o])

            np.testing.assert_array_equal(rf1.frozen_calls[1]["series"], soda[2][0, :1224])
            _, godas_o, _, _, _ = _issue_index(1, 36, 2, 36)
            np.testing.assert_array_equal(rf1.frozen_calls[1]["origins"], godas_o)
            np.testing.assert_array_equal(rf1.frozen_calls[1]["initial"], godas[2][0, godas_o])

            # Mutating SODA months >= 912 and validation labels >= row 74 must have ZERO effect on dev training/dev.pt/frozen fit
            soda_mut = (soda[0].copy(), soda[1].copy(), soda[2].copy())
            soda_mut[0][0, 912:] += 50.0
            soda_mut[1][0, 74:] += 100.0
            soda_mut[2][0, 912:] += 100.0
            rf2 = StubRoutedForecast()
            out2 = Path(tmpdir) / "r2"
            with redirect_stdout(io.StringIO()):
                rec2 = tr.run_routed(
                    "dual", 42, h_dir, out2, Path(tmpdir),
                    load_source_fn=lambda _d, s: {"SODA": soda_mut, "GODAS": godas}[s],
                    issue_index_fn=_issue_index, model_cls=StubOceanNet,
                    routed_mod=rf2, ft_epochs=1,
                )
            self.assertEqual(rec1["epoch_losses"]["dev"], rec2["epoch_losses"]["dev"])
            np.testing.assert_array_equal(rf1.frozen_calls[0]["series"], rf2.frozen_calls[0]["series"])
            d1 = torch.load(tr.resolve_run_dir(out1, "dual", 42) / "dev.pt", map_location="cpu", weights_only=True)
            d2 = torch.load(tr.resolve_run_dir(out2, "dual", 42) / "dev.pt", map_location="cpu", weights_only=True)
            for part in ("ocean", "gate"):
                for k in d1[part]:
                    self.assertTrue(torch.equal(d1[part][k], d2[part][k]), f"dev.{part}.{k} leaked months >= 912")

    def test_dev_val_gap_plus2_rejected_and_plus3_accepted(self) -> None:
        soda = _make_synthetic_source(1, 40, seed=25)
        godas = _make_synthetic_source(1, 12, seed=26)

        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            _make_valid_both(h_dir, seed=42)

            # vf == ds + 2 (12*22 = 264 <= 12*20 + 25 = 265) overlaps 3-month rolling target -> must raise
            sp_bad = {"soda_dev_train": (0, 20), "soda_dev_val": (22, 30), "soda_post_train": (0, 25), "godas_eval": (2, 10)}
            with self.assertRaises(ValueError):
                with redirect_stdout(io.StringIO()):
                    tr.run_routed(
                        "dual", 42, h_dir, Path(tmpdir) / "out_bad", Path(tmpdir),
                        load_source_fn=lambda _d, s: {"SODA": soda, "GODAS": godas}[s],
                        issue_index_fn=_issue_index, model_cls=StubOceanNet,
                        routed_mod=StubRoutedForecast(), splits=sp_bad, ft_epochs=1,
                    )

            # vf == ds + 3 (12*23 = 276 > 12*20 + 25 = 265) is strictly non-overlapping -> must succeed
            sp_ok = {"soda_dev_train": (0, 20), "soda_dev_val": (23, 30), "soda_post_train": (0, 25), "godas_eval": (2, 10)}
            out_ok = Path(tmpdir) / "out_ok"
            with redirect_stdout(io.StringIO()):
                rec = tr.run_routed(
                    "dual", 42, h_dir, out_ok, Path(tmpdir),
                    load_source_fn=lambda _d, s: {"SODA": soda, "GODAS": godas}[s],
                    issue_index_fn=_issue_index, model_cls=StubOceanNet,
                    routed_mod=StubRoutedForecast(), splits=sp_ok, ft_epochs=1,
                )
            self.assertEqual(rec["status"], "completed")
            run_dir = tr.resolve_run_dir(out_ok, "dual", 42)
            with np.load(run_dir / "dev.npz") as dev_z, np.load(run_dir / "godas.npz") as g_z:
                self.assertEqual(dev_z["pred"].shape, (22, 12, 7))
                self.assertEqual(g_z["pred"].shape, (22, 12, 8))


# --------------------------------------------------------------------------- 5: routing, seeding, plain parity
@unittest.skipIf(torch is None or np is None, "torch and numpy are required")
class TestRoutingParityAndProjection(unittest.TestCase):
    def test_plain_mode_bitwise_parity_with_train_horizon_both(self) -> None:
        soda = _make_synthetic_source(1, 40, seed=31)
        godas = _make_synthetic_source(1, 12, seed=32)
        sp = {"soda_dev_train": (0, 20), "soda_dev_val": (23, 30), "soda_post_train": (0, 30), "godas_eval": (2, 10)}

        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            src_dir, _, _ = _make_valid_both(h_dir, seed=42)
            pre_sd = torch.load(src_dir / "pre.pt", map_location="cpu", weights_only=True)

            # Reference train_horizon fine-tuning (both, lam=0.0, seed+1, 2 epochs)
            th._configure_runtime(42)
            ref_dev = StubOceanNet(True, True, True)
            ref_dev.load_state_dict({k: v.detach().cpu().clone() for k, v in pre_sd.items()}, strict=True)
            idx_dev = _issue_index(1, 40, 0, 20)
            with redirect_stdout(io.StringIO()):
                ref_hist = th._train_stage(
                    ref_dev, soda[0], soda[1], soda[2], idx_dev, None, False,
                    [0.0, 0.0], th.FT_LR, th.FT_BATCH, th.WEIGHT_DECAY, th.GRAD_CLIP, 42 + 1, "dev",
                )

            rf = StubRoutedForecast()
            out_root = Path(tmpdir) / "routed"
            with redirect_stdout(io.StringIO()):
                rec = tr.run_routed(
                    "plain", 42, h_dir, out_root, Path(tmpdir),
                    load_source_fn=lambda _d, s: {"SODA": soda, "GODAS": godas}[s],
                    issue_index_fn=_issue_index, model_cls=StubOceanNet,
                    routed_mod=rf, splits=sp, ft_epochs=2,
                )

            run_dir = tr.resolve_run_dir(out_root, "plain", 42)
            dev_ckpt = torch.load(run_dir / "dev.pt", map_location="cpu", weights_only=True)
            post_ckpt = torch.load(run_dir / "post.pt", map_location="cpu", weights_only=True)
            self.assertIsNone(dev_ckpt["gate"])
            self.assertIsNone(post_ckpt["gate"])
            for k, ref_v in ref_dev.state_dict().items():
                self.assertTrue(torch.equal(dev_ckpt["ocean"][k], ref_v), f"plain diverged from train_horizon on {k}")
            self.assertEqual([e["loss"] for e in rec["epoch_losses"]["dev"]], [e["loss"] for e in ref_hist])
            self.assertEqual(len(rf.crossfit_calls), 0)
            self.assertEqual(len(rf.frozen_calls), 2)
            self.assertEqual(rec["parameters"]["gate"], 0)
            self.assertIsNone(rec["hyperparams"]["gate_lr"])

            for fname, exp_y in (("dev.npz", 7), ("godas.npz", 8)):
                with np.load(run_dir / fname) as z:
                    self.assertEqual(set(z.files), {"truth", "pred", "ocean", "full", "cut", "weights"})
                    self.assertEqual(z["pred"].shape, (22, 12, exp_y))
                    self.assertEqual(z["weights"].shape, (22, 12, exp_y, 4))
                    np.testing.assert_array_equal(z["pred"], z["ocean"])
                    np.testing.assert_array_equal(z["weights"][..., 0], np.ones((22, 12, exp_y), dtype=np.float32))
                    np.testing.assert_array_equal(z["weights"][..., 1:], np.zeros((22, 12, exp_y, 3), dtype=np.float32))

    def test_gate_seeding_branch_independence_and_dual_lr_groups(self) -> None:
        soda = _make_synthetic_source(1, 40, seed=41)
        godas = _make_synthetic_source(1, 12, seed=42)
        sp = {"soda_dev_train": (0, 20), "soda_dev_val": (23, 30), "soda_post_train": (0, 20), "godas_eval": (2, 10)}

        captured_init_gates: List[Dict[str, Any]] = []

        class RecordingGate(StubGate):
            def __init__(self, variant: str) -> None:
                super().__init__(variant)
                captured_init_gates.append({k: v.detach().cpu().clone() for k, v in self.state_dict().items()})

        adamw_groups: List[Any] = []
        orig_adamw = torch.optim.AdamW

        def spy_adamw(params: Any, *args: Any, **kwargs: Any) -> Any:
            adamw_groups.append(params)
            return orig_adamw(params, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            _make_valid_both(h_dir, seed=43)
            out_root = Path(tmpdir) / "routed"

            torch.optim.AdamW = spy_adamw  # type: ignore[assignment]
            try:
                with redirect_stdout(io.StringIO()):
                    rec = tr.run_routed(
                        "dual", 43, h_dir, out_root, Path(tmpdir),
                        load_source_fn=lambda _d, s: {"SODA": soda, "GODAS": godas}[s],
                        issue_index_fn=_issue_index, model_cls=StubOceanNet,
                        routed_mod=StubRoutedForecast(gate_cls=RecordingGate),
                        splits=sp, ft_epochs=2,
                    )
            finally:
                torch.optim.AdamW = orig_adamw

            # Verify Gate initialized with exact seed + 10 for both dev and post
            torch.manual_seed(43 + 10)
            expected_gate_sd = StubGate("dual").state_dict()
            self.assertEqual(len(captured_init_gates), 2)
            for init_sd in captured_init_gates:
                for k in expected_gate_sd:
                    self.assertTrue(torch.equal(init_sd[k], expected_gate_sd[k]))

            # Verify optimizer param groups: ocean lr=0.0005, gate lr=0.005, weight_decay=1e-4
            self.assertEqual(len(adamw_groups), 2)
            for groups in adamw_groups:
                self.assertEqual(len(groups), 2)
                self.assertAlmostEqual(groups[0]["lr"], 0.0005, places=12)
                self.assertAlmostEqual(groups[0]["weight_decay"], 0.0001, places=12)
                self.assertAlmostEqual(groups[1]["lr"], 0.005, places=12)
                self.assertAlmostEqual(groups[1]["weight_decay"], 0.0001, places=12)

            # Equal splits -> dev.pt and post.pt are bitwise identical (both ocean and gate)
            run_dir = tr.resolve_run_dir(out_root, "dual", 43)
            dev_ckpt = torch.load(run_dir / "dev.pt", map_location="cpu", weights_only=True)
            post_ckpt = torch.load(run_dir / "post.pt", map_location="cpu", weights_only=True)
            self.assertEqual(rec["epoch_losses"]["dev"], rec["epoch_losses"]["post"])
            for part in ("ocean", "gate"):
                for k in dev_ckpt[part]:
                    self.assertTrue(torch.equal(dev_ckpt[part][k], post_ckpt[part][k]))
            # Both ocean and gate updated away from initial state
            self.assertFalse(all(torch.equal(dev_ckpt["gate"][k], expected_gate_sd[k]) for k in expected_gate_sd))

    def test_analytical_grid_projection_axes_and_simplex_rejection(self) -> None:
        fields, labels, states = _make_synthetic_source(1, 12, seed=51)
        series = states[0, :48].copy()
        first, stop = 2, 10
        n_years = stop - first

        class AnalyticalOcean(nn.Module):
            def forward(self, x: Any, origin: Any, s: Any) -> Any:
                ori = origin.detach().cpu().numpy()
                j = np.arange(22, dtype=np.int64)[None, :]
                t_abs = ori[:, None] + j + 1
                r = (t_abs - 24) // 12
                m = t_abs % 12
                val = 100.0 * (j + 2) + 1.0 * m + 0.01 * r
                return torch.from_numpy(val.astype(np.float32))

        class AnalyticalGate(nn.Module):
            def forward(self, ocean: Any, physical: Any, origin: Any, s: Any) -> Tuple[Any, Any]:
                ori = origin.detach().cpu().numpy()
                j = np.arange(22, dtype=np.int64)[None, :]
                m = (ori[:, None] + j + 1) % 12
                w0 = (0.40 + 0.001 * j).astype(np.float32)
                w1 = (0.30 + 0.001 * m).astype(np.float32)
                w2 = (0.20 - 0.001 * j).astype(np.float32)
                w3 = (1.0 - w0 - w1 - w2).astype(np.float32)
                w_np = np.stack([np.broadcast_to(w0, m.shape), w1, np.broadcast_to(w2, m.shape), w3], axis=-1)
                wt = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32))
                ex = torch.stack([ocean, physical[:, :, 0], physical[:, :, 1], torch.zeros_like(ocean)], dim=-1)
                return (wt * ex).sum(dim=-1), wt

        def analytical_frozen(_ser: Any, _ini: Any, ori: Any) -> Any:
            j = np.arange(22, dtype=np.int64)[None, :]
            t_abs = ori[:, None] + j + 1
            r = (t_abs - 24) // 12
            m = t_abs % 12
            full = (200.0 * (j + 2) + 2.0 * m + 0.02 * r).astype(np.float32)
            cut = (300.0 * (j + 2) + 3.0 * m + 0.03 * r).astype(np.float32)
            return np.ascontiguousarray(np.stack([full, cut], axis=-1), dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_npz = Path(tmpdir) / "proj.npz"
            tr._run_routed_eval(
                AnalyticalOcean(), AnalyticalGate(), fields, labels, states, series,
                analytical_frozen, _issue_index, first, stop, out_npz, "proj",
            )
            with np.load(out_npz) as z:
                self.assertEqual(set(z.files), {"truth", "pred", "ocean", "full", "cut", "weights"})
                self.assertEqual(z["weights"].shape, (22, 12, n_years, 4))
                self.assertTrue(np.allclose(z["weights"].sum(axis=-1), 1.0, atol=1e-6))
                for j in range(22):
                    for m in range(12):
                        for y in range(n_years):
                            r = first + y
                            exp_oc = np.float32(100.0 * (j + 2) + 1.0 * m + 0.01 * r)
                            exp_fu = np.float32(200.0 * (j + 2) + 2.0 * m + 0.02 * r)
                            exp_cu = np.float32(300.0 * (j + 2) + 3.0 * m + 0.03 * r)
                            self.assertEqual(z["truth"][j, m, y], labels[0, r, m])
                            self.assertEqual(z["ocean"][j, m, y], exp_oc)
                            self.assertEqual(z["full"][j, m, y], exp_fu)
                            self.assertEqual(z["cut"][j, m, y], exp_cu)
                            w = z["weights"][j, m, y]
                            self.assertAlmostEqual(float(w[0]), 0.40 + 0.001 * j, places=5)
                            self.assertAlmostEqual(float(w[1]), 0.30 + 0.001 * m, places=5)
                            self.assertAlmostEqual(float(w[2]), 0.20 - 0.001 * j, places=5)
                            exp_pr = w[0] * exp_oc + w[1] * exp_fu + w[2] * exp_cu
                            self.assertTrue(np.isclose(z["pred"][j, m, y], exp_pr, rtol=1e-5, atol=1e-4))

        # Reject non-simplex and NaN gate outputs
        for bad_mode in ("non_sum", "negative", "nan_pred"):
            with self.subTest(bad_mode=bad_mode):
                BadWeightsGate.mode = bad_mode
                with tempfile.TemporaryDirectory() as tmpdir:
                    h_dir = Path(tmpdir) / "horizon"
                    _make_valid_both(h_dir, seed=42)
                    soda = _make_synthetic_source(1, 30, seed=52)
                    godas = _make_synthetic_source(1, 10, seed=53)
                    sp = {"soda_dev_train": (0, 15), "soda_dev_val": (18, 25), "soda_post_train": (0, 20), "godas_eval": (2, 8)}
                    with self.assertRaises(ValueError):
                        tr.run_routed(
                            "dual", 42, h_dir, Path(tmpdir) / "out", Path(tmpdir),
                            load_source_fn=lambda _d, s: {"SODA": soda, "GODAS": godas}[s],
                            issue_index_fn=_issue_index, model_cls=StubOceanNet,
                            routed_mod=StubRoutedForecast(gate_cls=BadWeightsGate),
                            splits=sp, ft_epochs=1,
                        )

    def test_cross_variant_batch_order_and_first_batch_dropout_parity(self) -> None:
        soda = _make_synthetic_source(1, 40, seed=54)
        godas = _make_synthetic_source(1, 12, seed=55)
        sp = {"soda_dev_train": (0, 20), "soda_dev_val": (23, 30), "soda_post_train": (0, 25), "godas_eval": (2, 10)}

        def run_traced(variant: str, h_dir: Path, out_root: Path) -> List[Any]:
            instances: List[Any] = []

            class TracingOceanNet(StubOceanNet):
                def __init__(self, local: bool, state: bool, season: bool = True) -> None:
                    super().__init__(local, state, season)
                    self.train_batches: List[Tuple[Any, Any]] = []
                    instances.append(self)

                def forward(self, x: Any, origin: Any, states: Any) -> Any:
                    out = super().forward(x, origin, states)
                    if self.training:
                        self.train_batches.append((origin.detach().cpu().numpy().copy(), out.detach().cpu().clone()))
                    return out

            with redirect_stdout(io.StringIO()):
                tr.run_routed(
                    variant, 42, h_dir, out_root, h_dir.parent,
                    load_source_fn=lambda _d, s: {"SODA": soda, "GODAS": godas}[s],
                    issue_index_fn=_issue_index, model_cls=TracingOceanNet,
                    routed_mod=StubRoutedForecast(), splits=sp, ft_epochs=2,
                )
            return instances

        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            _make_valid_both(h_dir, seed=42)
            plain_inst = run_traced("plain", h_dir, Path(tmpdir) / "out_plain")
            dual_inst = run_traced("dual", h_dir, Path(tmpdir) / "out_dual")

            # instances: [0]=probe in verify_source_both, [1]=dev_ocean, [2]=post_ocean
            self.assertEqual(len(plain_inst), 3)
            self.assertEqual(len(dual_inst), 3)
            for branch_idx in (1, 2):
                p_batches = plain_inst[branch_idx].train_batches
                d_batches = dual_inst[branch_idx].train_batches
                self.assertEqual(len(p_batches), len(d_batches))
                self.assertGreater(len(p_batches), 1)
                for (p_ori, _), (d_ori, _) in zip(p_batches, d_batches):
                    np.testing.assert_array_equal(p_ori, d_ori)
                # First-batch ocean output with active Dropout(0.25) must be bitwise identical
                self.assertGreater(int((p_batches[0][1] == 0.0).sum().item()), 0)
                self.assertTrue(torch.equal(p_batches[0][1], d_batches[0][1]))


# --------------------------------------------------------------------------- 6 & 7: barrier, reload, failure
@unittest.skipIf(torch is None or np is None, "torch and numpy are required")
class TestBarrierReloadAndFailure(unittest.TestCase):
    def test_save_before_eval_barrier_godas_order_reload_and_determinism(self) -> None:
        soda = _make_synthetic_source(1, 100, seed=61)
        godas = _make_synthetic_source(1, 36, seed=62)
        events: List[str] = []
        pre_eval_hashes_seen: Dict[str, str] = {}

        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            _make_valid_both(h_dir, seed=44)
            out1 = Path(tmpdir) / "r1"
            run_dir = tr.resolve_run_dir(out1, "calendar", 44)

            def on_crossfit(ser: Any, _ori: Any, _folds: int) -> None:
                events.append(f"crossfit:{ser.shape[0]}")

            def on_frozen(ser: Any, _ini: Any, _ori: Any) -> None:
                if ser.shape[0] == 912:
                    for fn in ("dev.pt", "post.pt"):
                        p = run_dir / fn
                        self.assertTrue(p.is_file() and p.stat().st_size > 0, f"{fn} missing before dev eval")
                        pre_eval_hashes_seen[fn] = th.file_sha256(p)
                    events.append("barrier_ok_before_dev_eval")
                    events.append("frozen:dev")
                else:
                    events.append("frozen:godas")

            def loader(_d: Path, source: str):
                events.append(f"load:{source}")
                if source == "GODAS":
                    self.assertTrue((run_dir / "dev.npz").is_file() and (run_dir / "dev.npz").stat().st_size > 0)
                    for fn, expected in pre_eval_hashes_seen.items():
                        self.assertEqual(th.file_sha256(run_dir / fn), expected)
                    events.append("barrier_ok_before_godas")
                return {"SODA": soda, "GODAS": godas}[source]

            rf1 = StubRoutedForecast(on_crossfit=on_crossfit, on_frozen=on_frozen)
            with redirect_stdout(io.StringIO()):
                rec1 = tr.run_routed(
                    "calendar", 44, h_dir, out1, Path(tmpdir),
                    load_source_fn=loader, issue_index_fn=_issue_index,
                    model_cls=StubOceanNet, routed_mod=rf1, ft_epochs=1,
                )

            self.assertEqual(
                events,
                [
                    "load:SODA",
                    "crossfit:912",
                    "crossfit:1224",
                    "barrier_ok_before_dev_eval",
                    "frozen:dev",
                    "load:GODAS",
                    "barrier_ok_before_godas",
                    "frozen:godas",
                ],
            )

            # Verify run.json proof and shapes
            run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(run_json, rec1)
            self.assertEqual(run_json["schema_version"], "routed_v1")
            self.assertEqual(run_json["status"], "completed")
            self.assertEqual(
                run_json["sha256"]["source"],
                {"run.json": run_json["source_both"]["run_json_sha256"], "pre.pt": run_json["source_both"]["pre_pt_sha256"]},
            )
            proof = run_json["save_before_eval_proof"]
            self.assertTrue(proof["weights_saved_before_eval"])
            self.assertTrue(proof["godas_opened"])
            self.assertTrue(proof["weights_unchanged_after_eval"])
            self.assertGreaterEqual(proof["dev_eval_started_at_monotonic"], proof["weights_saved_at_monotonic"])
            self.assertGreaterEqual(proof["godas_opened_at_monotonic"], proof["dev_eval_started_at_monotonic"])
            self.assertEqual(proof["pre_eval_weight_sha256"], pre_eval_hashes_seen)
            self.assertEqual(proof["post_eval_weight_sha256"], pre_eval_hashes_seen)

            with np.load(run_dir / "dev.npz") as dev_z, np.load(run_dir / "godas.npz") as g_z:
                self.assertEqual(dev_z["pred"].shape, (22, 12, 23))
                self.assertEqual(dev_z["weights"].shape, (22, 12, 23, 4))
                self.assertEqual(g_z["pred"].shape, (22, 12, 34))
                self.assertEqual(g_z["weights"].shape, (22, 12, 34, 4))
                self.assertTrue(np.all(dev_z["weights"] >= 0.0) and np.allclose(dev_z["weights"].sum(axis=-1), 1.0, atol=1e-5))
                self.assertTrue(np.all(g_z["weights"] >= 0.0) and np.allclose(g_z["weights"].sum(axis=-1), 1.0, atol=1e-5))

                # Reload dev.pt & post.pt via weights_only=True and reproduce dev.npz & godas.npz bitwise
                for fname, ckpt_name, src_arr, series_arr, lo, hi, ref_z in (
                    ("re_dev.npz", "dev.pt", soda, soda[2][0, :912], 77, 100, dev_z),
                    ("re_godas.npz", "post.pt", godas, soda[2][0, :1224], 2, 36, g_z),
                ):
                    ckpt = torch.load(run_dir / ckpt_name, map_location="cpu", weights_only=True)
                    oc = StubOceanNet(True, True, True)
                    oc.load_state_dict(ckpt["ocean"], strict=True)
                    gt = StubGate("calendar")
                    gt.load_state_dict(ckpt["gate"], strict=True)
                    re_path = Path(tmpdir) / fname
                    tr._run_routed_eval(
                        oc, gt, src_arr[0], src_arr[1], src_arr[2], series_arr,
                        StubRoutedForecast().frozen_states, _issue_index, lo, hi, re_path, "re",
                    )
                    with np.load(re_path) as re_z:
                        for k in ("truth", "pred", "ocean", "full", "cut", "weights"):
                            np.testing.assert_array_equal(re_z[k], ref_z[k])

            # Bitwise determinism across second independent run
            out2 = Path(tmpdir) / "r2"
            with redirect_stdout(io.StringIO()):
                rec2 = tr.run_routed(
                    "calendar", 44, h_dir, out2, Path(tmpdir),
                    load_source_fn=lambda _d, s: {"SODA": soda, "GODAS": godas}[s],
                    issue_index_fn=_issue_index, model_cls=StubOceanNet,
                    routed_mod=StubRoutedForecast(), ft_epochs=1,
                )
            d2 = tr.resolve_run_dir(out2, "calendar", 44)
            self.assertEqual(rec1["epoch_losses"], rec2["epoch_losses"])
            for fn in ("dev.pt", "post.pt"):
                c1 = torch.load(run_dir / fn, map_location="cpu", weights_only=True)
                c2 = torch.load(d2 / fn, map_location="cpu", weights_only=True)
                for part in ("ocean", "gate"):
                    for k in c1[part]:
                        self.assertTrue(torch.equal(c1[part][k], c2[part][k]))
            for fn in ("dev.npz", "godas.npz"):
                with np.load(run_dir / fn) as z1, np.load(d2 / fn) as z2:
                    for k in z1.files:
                        np.testing.assert_array_equal(z1[k], z2[k])

    def test_mid_run_failure_writes_failed_json_and_preserves_saved_files(self) -> None:
        soda = _make_synthetic_source(1, 40, seed=71)
        sp = {"soda_dev_train": (0, 20), "soda_dev_val": (23, 30), "soda_post_train": (0, 30), "godas_eval": (2, 10)}

        def failing_loader(_d: Path, source: str):
            if source == "GODAS":
                raise RuntimeError("simulated godas failure")
            return soda

        with tempfile.TemporaryDirectory() as tmpdir:
            h_dir = Path(tmpdir) / "horizon"
            _make_valid_both(h_dir, seed=42)
            out_root = Path(tmpdir) / "routed"
            with self.assertRaisesRegex(RuntimeError, "simulated godas failure"):
                with redirect_stdout(io.StringIO()):
                    tr.run_routed(
                        "static", 42, h_dir, out_root, Path(tmpdir),
                        load_source_fn=failing_loader, issue_index_fn=_issue_index,
                        model_cls=StubOceanNet, routed_mod=StubRoutedForecast(),
                        splits=sp, ft_epochs=1,
                    )

            run_dir = tr.resolve_run_dir(out_root, "static", 42)
            self.assertTrue((run_dir / "failed.json").is_file())
            self.assertFalse((run_dir / "run.json").exists())
            # Already-saved checkpoints and dev.npz must NOT be deleted on mid-run failure
            self.assertTrue((run_dir / "dev.pt").is_file() and (run_dir / "dev.pt").stat().st_size > 0)
            self.assertTrue((run_dir / "post.pt").is_file() and (run_dir / "post.pt").stat().st_size > 0)
            self.assertTrue((run_dir / "dev.npz").is_file() and (run_dir / "dev.npz").stat().st_size > 0)
            failed = json.loads((run_dir / "failed.json").read_text(encoding="utf-8"))
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(failed["variant"], "static")
            self.assertEqual(failed["seed"], 42)
            self.assertIn("RuntimeError: simulated godas failure", failed["error"])


if __name__ == "__main__":
    unittest.main()
