"""Unit tests for the multimodal fusion adapter and atmospheric encoders."""
from __future__ import annotations

import unittest
from typing import Dict, Set, Tuple

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None

if torch is not None:
    from models.multimodal import (
        DCTFieldEncoder,
        FusionAdapter,
        LocalCNNEncoder,
        SOIEncoder,
        VARIANTS,
        build_dct2_basis,
        train_scale,
    )

    EXPECTED_VARIANTS: Tuple[str, ...] = (
        "ocean",
        "joint",
        "no_slp",
        "no_olr",
        "no_soi",
        "slp_only",
        "olr_only",
        "soi_only",
        "shift",
        "joint5",
        "shared5",
        "separate5",
        "swapped5",
        "uniform",
    )

    EXPECTED_PARAM_COUNTS: Dict[str, int] = {
        "ocean": 292,
        "joint": 520,
        "no_slp": 420,
        "no_olr": 400,
        "no_soi": 512,
        "slp_only": 392,
        "olr_only": 412,
        "soi_only": 300,
        "shift": 520,
        "joint5": 520,
        "shared5": 420,
        "separate5": 540,
        "swapped5": 520,
        "uniform": 520,
    }

    ACTIVE_INPUTS: Dict[str, Set[str]] = {
        "ocean": set(),
        "joint": {"slp", "olr", "soi"},
        "no_slp": {"olr", "soi"},
        "no_olr": {"slp", "soi"},
        "no_soi": {"slp", "olr"},
        "slp_only": {"slp"},
        "olr_only": {"olr"},
        "soi_only": {"soi"},
        "shift": {"slp", "olr", "soi"},
        "joint5": {"slp", "olr5", "soi"},
        "shared5": {"slp", "olr5", "soi"},
        "separate5": {"slp", "olr5", "soi"},
        "swapped5": {"slp", "olr5", "soi"},
        "uniform": {"slp", "olr", "soi"},
    }

    ALL_ATMOS_KEYS: Tuple[str, ...] = ("slp", "olr", "olr5", "soi")

    EXPECTED_TOKEN_NAMES: Dict[str, Tuple[str, ...]] = {
        "ocean": ("null",),
        "joint": ("slp", "olr", "soi", "null"),
        "no_slp": ("olr", "soi", "null"),
        "no_olr": ("slp", "soi", "null"),
        "no_soi": ("slp", "olr", "null"),
        "slp_only": ("slp", "null"),
        "olr_only": ("olr", "null"),
        "soi_only": ("soi", "null"),
        "shift": ("slp", "olr", "soi", "null"),
        "joint5": ("slp", "olr", "soi", "null"),
        "shared5": ("slp", "olr", "soi", "null"),
        "separate5": ("slp", "olr", "soi", "null"),
        "swapped5": ("slp", "olr", "soi", "null"),
        "uniform": ("slp", "olr", "soi", "null"),
    }

    def _make_inputs(
        batch_size: int = 4,
        seed: int = 123,
        dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        gen = torch.Generator()
        gen.manual_seed(seed)
        return {
            "z": torch.randn(batch_size, 3, 32, generator=gen, dtype=dtype),
            "slp": torch.randn(batch_size, 3, 9, 39, generator=gen, dtype=dtype),
            "olr": torch.randn(batch_size, 3, 17, 77, generator=gen, dtype=dtype),
            "olr5": torch.randn(batch_size, 3, 9, 39, generator=gen, dtype=dtype),
            "soi": torch.randn(batch_size, 3, 1, generator=gen, dtype=dtype),
            "scale": torch.rand(32, generator=gen, dtype=dtype) + 0.5,
        }

    def _count_params(module: nn.Module) -> int:
        return sum(param.numel() for param in module.parameters())

    def _perturb_out_proj(model: FusionAdapter, seed: int = 999) -> None:
        gen = torch.Generator()
        gen.manual_seed(seed)
        with torch.no_grad():
            weight = torch.randn(
                model.out_proj.weight.shape,
                generator=gen,
                dtype=model.out_proj.weight.dtype,
            )
            bias = torch.randn(
                model.out_proj.bias.shape,
                generator=gen,
                dtype=model.out_proj.bias.dtype,
            )
            model.out_proj.weight.copy_(0.5 * weight)
            model.out_proj.bias.copy_(0.1 * bias)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TestMultimodalModel(unittest.TestCase):
    """Comprehensive contract tests for ``models.multimodal``."""

    def _assert_state_dicts_equal(
        self,
        sd_a: Dict[str, torch.Tensor],
        sd_b: Dict[str, torch.Tensor],
        context: str = "",
    ) -> None:
        self.assertEqual(set(sd_a.keys()), set(sd_b.keys()), msg=context)
        for key in sd_a:
            self.assertTrue(
                torch.equal(sd_a[key], sd_b[key]),
                msg=f"{context} mismatch at key {key!r}",
            )

    def test_variants_and_validation(self) -> None:
        self.assertEqual(VARIANTS, EXPECTED_VARIANTS)
        self.assertEqual(len(VARIANTS), 14)
        self.assertNotIn("raw", VARIANTS)

        for bad_variant in ("raw", "unknown", "", None, 123):
            with self.assertRaises(ValueError):
                FusionAdapter(bad_variant, init_seed=0)  # type: ignore[arg-type]

        for bad_seed in (True, False, 1.5, "7", None):
            with self.assertRaises(ValueError):
                FusionAdapter("joint", init_seed=bad_seed)  # type: ignore[arg-type]

        # Negative and large integer seeds must be supported deterministically.
        m_neg_a = FusionAdapter("joint", init_seed=-42)
        m_neg_b = FusionAdapter("joint", init_seed=-42)
        self._assert_state_dicts_equal(m_neg_a.state_dict(), m_neg_b.state_dict(), "neg seed")

        m_big_a = FusionAdapter("joint", init_seed=10**25)
        m_big_b = FusionAdapter("joint", init_seed=10**25)
        self._assert_state_dicts_equal(m_big_a.state_dict(), m_big_b.state_dict(), "big seed")

        model = FusionAdapter("joint", init_seed=7)
        inputs = _make_inputs(batch_size=2, seed=11)

        # Invalid z inputs.
        with self.assertRaises(ValueError):
            model(None, inputs["slp"], inputs["olr"], None, inputs["soi"], inputs["scale"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            model(
                torch.zeros(2, 3, 32, dtype=torch.int64),
                inputs["slp"],
                inputs["olr"],
                None,
                inputs["soi"],
                inputs["scale"],
            )
        with self.assertRaises(ValueError):
            model(
                torch.zeros(0, 3, 32),
                torch.zeros(0, 3, 9, 39),
                torch.zeros(0, 3, 17, 77),
                None,
                torch.zeros(0, 3, 1),
                inputs["scale"],
            )
        with self.assertRaises(ValueError):
            model(
                torch.zeros(2, 4, 32),
                inputs["slp"],
                inputs["olr"],
                None,
                inputs["soi"],
                inputs["scale"],
            )

        # Invalid scale inputs.
        for bad_scale in (
            None,
            torch.ones(32, dtype=torch.long),
            torch.ones(16),
            torch.ones(1, 32),
        ):
            with self.assertRaises(ValueError):
                model(
                    inputs["z"],
                    inputs["slp"],
                    inputs["olr"],
                    None,
                    inputs["soi"],
                    bad_scale,  # type: ignore[arg-type]
                )

        # Invalid active atmospheric inputs.
        with self.assertRaises(ValueError):
            model(inputs["z"], None, inputs["olr"], None, inputs["soi"], inputs["scale"])
        with self.assertRaises(ValueError):
            model(
                inputs["z"],
                torch.zeros(3, 3, 9, 39),
                inputs["olr"],
                None,
                inputs["soi"],
                inputs["scale"],
            )
        with self.assertRaises(ValueError):
            model(
                inputs["z"],
                inputs["slp"],
                torch.zeros(2, 3, 9, 39),
                None,
                inputs["soi"],
                inputs["scale"],
            )
        with self.assertRaises(ValueError):
            model(
                inputs["z"],
                inputs["slp"],
                inputs["olr"],
                None,
                torch.zeros(2, 3, 1, dtype=torch.int32),
                inputs["scale"],
            )

        # Active olr5 validation for *5 variant.
        model5 = FusionAdapter("joint5", init_seed=7)
        with self.assertRaises(ValueError):
            model5(inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"], inputs["scale"])
        with self.assertRaises(ValueError):
            model5(
                inputs["z"],
                inputs["slp"],
                None,
                torch.zeros(2, 3, 17, 77),
                inputs["soi"],
                inputs["scale"],
            )

    def test_param_counts_structure_and_encoder_sharing(self) -> None:
        self.assertEqual(_count_params(DCTFieldEncoder()), 100)
        self.assertEqual(_count_params(LocalCNNEncoder()), 120)
        self.assertEqual(_count_params(SOIEncoder()), 8)

        models = {variant: FusionAdapter(variant, init_seed=17) for variant in VARIANTS}
        for variant, model in models.items():
            self.assertEqual(
                _count_params(model),
                EXPECTED_PARAM_COUNTS[variant],
                msg=f"Unexpected parameter count for {variant}",
            )
            for submodule in model.modules():
                self.assertNotIsInstance(submodule, nn.modules.batchnorm._BatchNorm)
                self.assertNotIsInstance(submodule, nn.modules.dropout._DropoutNd)

            # Check no unused branches are instantiated.
            active = ACTIVE_INPUTS[variant]
            if "slp" not in active:
                self.assertFalse(hasattr(model, "slp_encoder"))
                with self.assertRaises(ValueError):
                    model.get_branch_encoder("slp")
            if "olr" not in active and "olr5" not in active:
                self.assertFalse(hasattr(model, "olr_encoder"))
                with self.assertRaises(ValueError):
                    model.get_branch_encoder("olr")
            if "soi" not in active:
                self.assertFalse(hasattr(model, "soi_encoder"))
                with self.assertRaises(ValueError):
                    model.get_branch_encoder("soi")

        # Parameter fairness between swapped5 and joint5.
        self.assertEqual(_count_params(models["swapped5"]), _count_params(models["joint5"]))

        # Shared encoder identity in shared5 and no duplicated state_dict keys.
        shared = models["shared5"]
        self.assertIs(shared.get_branch_encoder("slp"), shared.get_branch_encoder("olr"))
        self.assertFalse(hasattr(shared, "slp_encoder"))
        self.assertFalse(hasattr(shared, "olr_encoder"))
        shared_keys = set(shared.state_dict().keys())
        self.assertTrue(any(k.startswith("shared_field_encoder.") for k in shared_keys))
        self.assertFalse(any(k.startswith("slp_encoder.") for k in shared_keys))
        self.assertFalse(any(k.startswith("olr_encoder.") for k in shared_keys))

        # Distinct encoders and parameter objects in separate5, with identical init weights.
        separate = models["separate5"]
        slp_enc = separate.get_branch_encoder("slp")
        olr_enc = separate.get_branch_encoder("olr")
        self.assertIsNot(slp_enc, olr_enc)
        self.assertIsInstance(slp_enc, LocalCNNEncoder)
        self.assertIsInstance(olr_enc, LocalCNNEncoder)
        slp_named = dict(slp_enc.named_parameters())
        olr_named = dict(olr_enc.named_parameters())
        self.assertEqual(set(slp_named.keys()), set(olr_named.keys()))
        for name in slp_named:
            self.assertIsNot(
                slp_named[name],
                olr_named[name],
                msg=f"separate5 shares parameter object {name!r}",
            )
        self._assert_state_dicts_equal(
            slp_enc.state_dict(),
            olr_enc.state_dict(),
            "separate5 init equality",
        )

    def test_exact_zero_recovery_at_init(self) -> None:
        inputs = _make_inputs(batch_size=3, seed=21)
        z = torch.where(inputs["z"] == 0, torch.ones_like(inputs["z"]), inputs["z"])

        for variant in VARIANTS:
            model = FusionAdapter(variant, init_seed=5)
            out = model(
                z,
                inputs["slp"],
                inputs["olr"],
                inputs["olr5"],
                inputs["soi"],
                inputs["scale"],
            )
            self.assertTrue(torch.equal(out, z), msg=f"Zero recovery failed for {variant}")
            self.assertTrue(
                torch.equal(out.view(torch.int32), z.view(torch.int32)),
                msg=f"Bitwise zero recovery failed for {variant}",
            )

    def test_step_one_nonzero_finite_gradients_all_variants(self) -> None:
        inputs = _make_inputs(batch_size=4, seed=31)
        target_gen = torch.Generator()
        target_gen.manual_seed(32)
        target = inputs["z"] + 0.5 * torch.randn(inputs["z"].shape, generator=target_gen)

        for variant in VARIANTS:
            model = FusionAdapter(variant, init_seed=9)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

            # Step 0 opens out_proj from exact zero.
            optimizer.zero_grad()
            out0 = model(
                inputs["z"],
                inputs["slp"],
                inputs["olr"],
                inputs["olr5"],
                inputs["soi"],
                inputs["scale"],
            )
            loss0 = F.mse_loss(out0, target)
            loss0.backward()
            optimizer.step()

            # Step 1 must deliver finite non-zero gradients to every active parameter.
            optimizer.zero_grad()
            out1 = model(
                inputs["z"],
                inputs["slp"],
                inputs["olr"],
                inputs["olr5"],
                inputs["soi"],
                inputs["scale"],
            )
            loss1 = F.mse_loss(out1, target)
            loss1.backward()

            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, msg=f"{variant}:{name} has None grad")
                self.assertTrue(
                    torch.isfinite(param.grad).all(),
                    msg=f"{variant}:{name} has non-finite grad",
                )
                self.assertGreater(
                    param.grad.abs().sum().item(),
                    0.0,
                    msg=f"{variant}:{name} has zero grad on step 1",
                )

    def test_disabled_branches_have_zero_effect_on_output_and_grad(self) -> None:
        for variant in VARIANTS:
            model = FusionAdapter(variant, init_seed=13)
            _perturb_out_proj(model, seed=101)
            active = ACTIVE_INPUTS[variant]
            inactive = [k for k in ALL_ATMOS_KEYS if k not in active]
            self.assertTrue(len(inactive) >= 1)

            clean = _make_inputs(batch_size=3, seed=41)
            clean_vars: Dict[str, torch.Tensor] = {
                "z": clean["z"].clone().requires_grad_(True),
            }
            for key in ALL_ATMOS_KEYS:
                clean_vars[key] = clean[key].clone().requires_grad_(True)

            out_clean = model(
                clean_vars["z"],
                clean_vars["slp"],
                clean_vars["olr"],
                clean_vars["olr5"],
                clean_vars["soi"],
                clean["scale"],
            )
            out_clean.sum().backward()
            grads_clean = {
                name: param.grad.detach().clone()
                for name, param in model.named_parameters()
            }

            def _make_perturbed(mode: str) -> Dict[str, object]:
                result: Dict[str, object] = {
                    "z": clean["z"].clone().requires_grad_(True),
                }
                for key in ALL_ATMOS_KEYS:
                    if key in active:
                        result[key] = clean[key].clone().requires_grad_(True)
                    elif mode == "none":
                        result[key] = None
                    elif mode == "nan":
                        result[key] = torch.full_like(clean[key], float("nan"))
                    else:
                        result[key] = torch.full_like(clean[key], 1e6)
                return result

            for mode in ("none", "nan", "noise"):
                model.zero_grad()
                pert = _make_perturbed(mode)
                out_pert = model(
                    pert["z"],  # type: ignore[arg-type]
                    pert["slp"],  # type: ignore[arg-type]
                    pert["olr"],  # type: ignore[arg-type]
                    pert["olr5"],  # type: ignore[arg-type]
                    pert["soi"],  # type: ignore[arg-type]
                    clean["scale"],
                )
                self.assertTrue(
                    torch.equal(out_clean, out_pert),
                    msg=f"{variant} output changed under disabled={mode}",
                )
                out_pert.sum().backward()
                self.assertTrue(
                    torch.equal(clean_vars["z"].grad, pert["z"].grad),  # type: ignore[arg-type]
                    msg=f"{variant} z.grad changed under disabled={mode}",
                )
                for key in active:
                    self.assertTrue(
                        torch.equal(clean_vars[key].grad, pert[key].grad),  # type: ignore[arg-type]
                        msg=f"{variant} {key}.grad changed under disabled={mode}",
                    )
                for name, param in model.named_parameters():
                    self.assertTrue(
                        torch.equal(grads_clean[name], param.grad),
                        msg=f"{variant} {name}.grad changed under disabled={mode}",
                    )

    def test_train_scale(self) -> None:
        # Exact RMS and mixed clamping.
        gen = torch.Generator()
        gen.manual_seed(51)
        z_train = torch.randn(6, 3, 32, generator=gen, requires_grad=True)
        with torch.no_grad():
            z_train[:, :, :8] = 0.0
            z_train[:, :, 8:16] = 1e-5
            z_train[:, :, 16:] *= 2.0

        scale = train_scale(z_train)
        self.assertEqual(tuple(scale.shape), (32,))
        self.assertEqual(scale.dtype, z_train.dtype)
        self.assertFalse(scale.requires_grad)
        self.assertIsNone(scale.grad_fn)

        expected_rms = torch.sqrt(torch.mean(z_train.detach() ** 2, dim=(0, 1)))
        expected = torch.clamp(expected_rms, min=1e-3)
        self.assertTrue(torch.allclose(scale, expected, atol=1e-7, rtol=1e-6))
        self.assertTrue(torch.equal(scale[:16], torch.full((16,), 1e-3)))
        self.assertTrue(torch.all(scale[16:] > 1e-3))

        # Float64 preservation.
        z64 = z_train.detach().to(dtype=torch.float64)
        scale64 = train_scale(z64)
        self.assertEqual(scale64.dtype, torch.float64)

        # Validation errors.
        for bad in (
            [[[0.0] * 32]],
            torch.zeros(2, 3, 32, dtype=torch.int64),
            torch.zeros(3, 32),
            torch.zeros(0, 3, 32),
            torch.zeros(2, 0, 32),
            torch.zeros(2, 3, 16),
        ):
            with self.assertRaises(ValueError):
                train_scale(bad)  # type: ignore[arg-type]

    def test_no_cross_sample_or_month_mixing_and_eval_invariance(self) -> None:
        inputs = _make_inputs(batch_size=3, seed=61)
        perm = torch.tensor([2, 0, 1])

        for variant in VARIANTS:
            model = FusionAdapter(variant, init_seed=23)
            _perturb_out_proj(model, seed=202)
            model.train()
            out_train = model(
                inputs["z"],
                inputs["slp"],
                inputs["olr"],
                inputs["olr5"],
                inputs["soi"],
                inputs["scale"],
            )
            model.eval()
            out_eval = model(
                inputs["z"],
                inputs["slp"],
                inputs["olr"],
                inputs["olr5"],
                inputs["soi"],
                inputs["scale"],
            )
            self.assertTrue(
                torch.equal(out_train, out_eval),
                msg=f"{variant} train/eval mismatch",
            )

            # Modify sample 1 only; sample 0 and sample 2 must remain unchanged.
            mod_sample = {k: v.clone() for k, v in inputs.items()}
            mod_sample["z"][1] += 3.0
            mod_sample["slp"][1] -= 2.0
            mod_sample["olr"][1] += 1.5
            mod_sample["olr5"][1] -= 1.2
            mod_sample["soi"][1] += 4.0
            out_mod_sample = model(
                mod_sample["z"],
                mod_sample["slp"],
                mod_sample["olr"],
                mod_sample["olr5"],
                mod_sample["soi"],
                mod_sample["scale"],
            )
            self.assertTrue(torch.equal(out_eval[0], out_mod_sample[0]), msg=variant)
            self.assertTrue(torch.equal(out_eval[2], out_mod_sample[2]), msg=variant)

            # Modify month 1 only; months 0 and 2 must remain unchanged.
            mod_month = {k: v.clone() for k, v in inputs.items()}
            mod_month["z"][:, 1] -= 2.5
            mod_month["slp"][:, 1] += 1.7
            mod_month["olr"][:, 1] -= 0.9
            mod_month["olr5"][:, 1] += 2.1
            mod_month["soi"][:, 1] -= 3.3
            out_mod_month = model(
                mod_month["z"],
                mod_month["slp"],
                mod_month["olr"],
                mod_month["olr5"],
                mod_month["soi"],
                mod_month["scale"],
            )
            self.assertTrue(torch.equal(out_eval[:, 0], out_mod_month[:, 0]), msg=variant)
            self.assertTrue(torch.equal(out_eval[:, 2], out_mod_month[:, 2]), msg=variant)

            # Month permutation equivariance.
            out_perm = model(
                inputs["z"][:, perm],
                inputs["slp"][:, perm],
                inputs["olr"][:, perm],
                inputs["olr5"][:, perm],
                inputs["soi"][:, perm],
                inputs["scale"],
            )
            self.assertTrue(
                torch.allclose(out_perm, out_eval[:, perm], atol=1e-6, rtol=1e-6),
                msg=f"{variant} month permutation equivariance failed",
            )

    def test_dct2_basis_and_encoder_properties(self) -> None:
        basis_h = build_dct2_basis(9, 3)
        basis_w = build_dct2_basis(39, 8)
        self.assertEqual(tuple(basis_h.shape), (3, 9))
        self.assertEqual(tuple(basis_w.shape), (8, 39))
        self.assertEqual(basis_h.dtype, torch.float32)
        self.assertTrue(
            torch.allclose(basis_h @ basis_h.T, torch.eye(3), atol=1e-6, rtol=1e-6)
        )
        self.assertTrue(
            torch.allclose(basis_w @ basis_w.T, torch.eye(8), atol=1e-6, rtol=1e-6)
        )

        # Validation errors.
        for bad_len, bad_modes in ((0, 1), (4, 0), (4, 5), (True, 1), (4, False)):
            with self.assertRaises(ValueError):
                build_dct2_basis(bad_len, bad_modes)  # type: ignore[arg-type]

        enc = DCTFieldEncoder()
        param_ids = {id(p) for p in enc.parameters()}
        buffer_names = {name for name, _ in enc.named_buffers()}
        self.assertEqual(buffer_names, {"dct_h", "dct_w"})
        for _, buf in enc.named_buffers():
            self.assertNotIn(id(buf), param_ids)
            self.assertFalse(buf.requires_grad)

        # Constant-field amplitude preservation.
        const_val = -3.25
        const_field = torch.full((2, 3, 9, 39), const_val, dtype=torch.float32)
        coeffs_const = enc.extract_coefficients(const_field)
        self.assertEqual(tuple(coeffs_const.shape), (2, 3, 3, 8))
        self.assertTrue(
            torch.allclose(
                coeffs_const[..., 0, 0],
                torch.full((2, 3), const_val),
                atol=1e-5,
                rtol=1e-5,
            )
        )
        non_dc = coeffs_const.clone()
        non_dc[..., 0, 0] = 0.0
        self.assertTrue(torch.allclose(non_dc, torch.zeros_like(non_dc), atol=1e-5))

        # Sign preservation.
        gen = torch.Generator()
        gen.manual_seed(71)
        x = torch.randn(2, 3, 9, 39, generator=gen)
        self.assertTrue(
            torch.allclose(
                enc.extract_coefficients(-x),
                -enc.extract_coefficients(x),
                atol=1e-6,
                rtol=1e-6,
            )
        )

        # Float64 compatibility.
        enc64 = enc.to(dtype=torch.float64)
        x64 = x.to(dtype=torch.float64)
        out64 = enc64(x64)
        self.assertEqual(out64.dtype, torch.float64)
        self.assertEqual(tuple(out64.shape), (2, 3, 4))

    def test_input_grads_attention_ocean_shared_tags_float64_and_shift(self) -> None:
        inputs = _make_inputs(batch_size=3, seed=81)

        # Input gradients, inspect_attention contract, and no caching.
        for variant in VARIANTS:
            model = FusionAdapter(variant, init_seed=29)
            _perturb_out_proj(model, seed=303)
            active = ACTIVE_INPUTS[variant]

            before_dict = set(model.__dict__.keys())
            before_bufs = {name for name, _ in model.named_buffers()}
            before_mods = {name for name, _ in model.named_modules()}

            req = {
                "z": inputs["z"].clone().requires_grad_(True),
                "slp": inputs["slp"].clone().requires_grad_(True),
                "olr": inputs["olr"].clone().requires_grad_(True),
                "olr5": inputs["olr5"].clone().requires_grad_(True),
                "soi": inputs["soi"].clone().requires_grad_(True),
            }
            out = model(
                req["z"],
                req["slp"],
                req["olr"],
                req["olr5"],
                req["soi"],
                inputs["scale"],
            )
            (out ** 2).mean().backward()

            self.assertIsNotNone(req["z"].grad)
            self.assertTrue(torch.isfinite(req["z"].grad).all())
            self.assertGreater(req["z"].grad.abs().sum().item(), 0.0)
            for key in active:
                grad = req[key].grad
                self.assertIsNotNone(grad, msg=f"{variant}:{key} grad is None")
                self.assertTrue(torch.isfinite(grad).all(), msg=f"{variant}:{key} non-finite")
                self.assertGreater(grad.abs().sum().item(), 0.0, msg=f"{variant}:{key} zero")

            info = model.inspect_attention(
                inputs["z"],
                inputs["slp"],
                inputs["olr"],
                inputs["olr5"],
                inputs["soi"],
                inputs["scale"],
            )
            self.assertEqual(info["token_names"], EXPECTED_TOKEN_NAMES[variant])
            self.assertEqual(info["token_names"][-1], "null")
            weights = info["weights"]
            self.assertFalse(weights.requires_grad)
            self.assertIsNone(weights.grad_fn)
            self.assertEqual(tuple(weights.shape), (3, 3, len(info["token_names"])))
            self.assertTrue(torch.all(weights >= 0.0))
            self.assertTrue(
                torch.allclose(weights.sum(dim=-1), torch.ones(3, 3), atol=1e-6, rtol=1e-6)
            )

            self.assertEqual(set(model.__dict__.keys()), before_dict)
            self.assertEqual({name for name, _ in model.named_buffers()}, before_bufs)
            self.assertEqual({name for name, _ in model.named_modules()}, before_mods)

        # ocean exact h == q match.
        ocean = FusionAdapter("ocean", init_seed=29)
        _perturb_out_proj(ocean, seed=304)
        out_ocean = ocean(inputs["z"], None, None, None, None, inputs["scale"])
        q_ocean = torch.tanh(ocean.query_proj(F.layer_norm(inputs["z"], (32,))))
        expected_ocean = inputs["z"] + 0.25 * inputs["scale"] * torch.tanh(ocean.out_proj(q_ocean))
        self.assertTrue(torch.allclose(out_ocean, expected_ocean, atol=1e-6, rtol=1e-6))

        # shared5 distinct source tags even when slp == olr5.
        shared = FusionAdapter("shared5", init_seed=29)
        _perturb_out_proj(shared, seed=305)
        same_field = inputs["slp"].clone()
        enc = shared.get_branch_encoder("slp")
        tok_slp = torch.tanh(enc(same_field)) + shared.tag_slp
        tok_olr = torch.tanh(enc(same_field)) + shared.tag_olr
        expected_tag_diff = shared.tag_slp - shared.tag_olr
        self.assertTrue(
            torch.allclose(
                tok_slp - tok_olr,
                expected_tag_diff.expand_as(tok_slp),
                atol=1e-6,
                rtol=1e-6,
            )
        )
        shared_info = shared.inspect_attention(
            inputs["z"], same_field, None, same_field, inputs["soi"]
        )
        self.assertFalse(
            torch.allclose(shared_info["weights"][..., 0], shared_info["weights"][..., 1])
        )

        # float64 forward and backward compatibility.
        inputs64 = _make_inputs(batch_size=2, seed=82, dtype=torch.float64)
        model64 = FusionAdapter("joint", init_seed=29).to(dtype=torch.float64)
        _perturb_out_proj(model64, seed=306)
        z64 = inputs64["z"].clone().requires_grad_(True)
        out64 = model64(
            z64,
            inputs64["slp"],
            inputs64["olr"],
            None,
            inputs64["soi"],
            inputs64["scale"],
        )
        self.assertEqual(out64.dtype, torch.float64)
        (out64 ** 2).sum().backward()
        self.assertEqual(z64.grad.dtype, torch.float64)
        self.assertTrue(torch.isfinite(z64.grad).all())

        # shift does NOT roll inputs internally: exact match with joint.
        joint = FusionAdapter("joint", init_seed=29)
        shift = FusionAdapter("shift", init_seed=29)
        _perturb_out_proj(joint, seed=307)
        _perturb_out_proj(shift, seed=307)
        out_joint = joint(
            inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"], inputs["scale"]
        )
        out_shift = shift(
            inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"], inputs["scale"]
        )
        self.assertTrue(torch.equal(out_joint, out_shift))

    def test_uniform_attention_weights_and_manual_forward(self) -> None:
        inputs = _make_inputs(batch_size=3, seed=91)
        uniform = FusionAdapter("uniform", init_seed=37)
        _perturb_out_proj(uniform, seed=404)

        info = uniform.inspect_attention(
            inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"]
        )
        expected_w = torch.full((3, 3, 4), 0.25)
        self.assertEqual(info["token_names"], ("slp", "olr", "soi", "null"))
        self.assertTrue(torch.equal(info["weights"], expected_w))

        out = uniform(
            inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"], inputs["scale"]
        )
        q = torch.tanh(uniform.query_proj(F.layer_norm(inputs["z"], (32,))))
        t_slp = torch.tanh(uniform.slp_encoder(inputs["slp"])) + uniform.tag_slp
        t_olr = torch.tanh(uniform.olr_encoder(inputs["olr"])) + uniform.tag_olr
        t_soi = torch.tanh(uniform.soi_encoder(inputs["soi"])) + uniform.tag_soi
        h = q + 0.25 * (t_slp + t_olr + t_soi)
        expected_out = inputs["z"] + 0.25 * inputs["scale"] * torch.tanh(uniform.out_proj(h))
        self.assertTrue(torch.allclose(out, expected_out, atol=1e-6, rtol=1e-6))

    def test_seed_isolation_rng_safety_and_shared_weights(self) -> None:
        seed = 2025
        torch.manual_seed(777)
        rng_before = torch.get_rng_state()
        forward_models = {variant: FusionAdapter(variant, init_seed=seed) for variant in VARIANTS}
        rng_after = torch.get_rng_state()
        self.assertTrue(torch.equal(rng_before, rng_after))

        # Construction-order independence.
        reverse_models = {
            variant: FusionAdapter(variant, init_seed=seed) for variant in reversed(VARIANTS)
        }
        for variant in VARIANTS:
            self._assert_state_dicts_equal(
                forward_models[variant].state_dict(),
                reverse_models[variant].state_dict(),
                context=f"order independence {variant}",
            )

        # Shared query_proj and out_proj across all 14 variants.
        ref_query = forward_models["ocean"].query_proj.state_dict()
        ref_out = forward_models["ocean"].out_proj.state_dict()
        for variant, model in forward_models.items():
            self._assert_state_dicts_equal(
                model.query_proj.state_dict(), ref_query, f"query_proj {variant}"
            )
            self._assert_state_dicts_equal(
                model.out_proj.state_dict(), ref_out, f"out_proj {variant}"
            )
            self.assertTrue(torch.equal(model.out_proj.weight, torch.zeros_like(model.out_proj.weight)))
            self.assertTrue(torch.equal(model.out_proj.bias, torch.zeros_like(model.out_proj.bias)))

        # Shared dct_project weights across all DCT field encoders (including swapped5).
        ref_dct = forward_models["joint"].slp_encoder.state_dict()
        for variant in ("joint", "no_olr", "no_soi", "slp_only", "shift", "joint5", "uniform"):
            self._assert_state_dicts_equal(
                forward_models[variant].slp_encoder.state_dict(),
                ref_dct,
                f"dct_project {variant}.slp",
            )
        self._assert_state_dicts_equal(
            forward_models["swapped5"].olr_encoder.state_dict(),
            ref_dct,
            "dct_project swapped5.olr",
        )

        # Shared local_cnn weights across all LocalCNNEncoder instances (incl. shared5/separate5/swapped5).
        ref_cnn = forward_models["joint"].olr_encoder.state_dict()
        for variant in ("joint", "no_slp", "no_soi", "olr_only", "shift", "joint5", "separate5", "uniform"):
            self._assert_state_dicts_equal(
                forward_models[variant].olr_encoder.state_dict(),
                ref_cnn,
                f"local_cnn {variant}.olr",
            )
        for variant in ("separate5", "swapped5"):
            self._assert_state_dicts_equal(
                forward_models[variant].slp_encoder.state_dict(),
                ref_cnn,
                f"local_cnn {variant}.slp",
            )
        self._assert_state_dicts_equal(
            forward_models["shared5"].shared_field_encoder.state_dict(),
            ref_cnn,
            "local_cnn shared5.shared_field_encoder",
        )

        # Shared soi_linear weights.
        soi_variants = (
            "joint",
            "no_slp",
            "no_olr",
            "soi_only",
            "shift",
            "joint5",
            "shared5",
            "separate5",
            "swapped5",
            "uniform",
        )
        ref_soi = forward_models["joint"].soi_encoder.state_dict()
        for variant in soi_variants:
            self._assert_state_dicts_equal(
                forward_models[variant].soi_encoder.state_dict(),
                ref_soi,
                f"soi_linear {variant}",
            )

        # Identical full state_dict for joint, shift, and uniform.
        self._assert_state_dicts_equal(
            forward_models["joint"].state_dict(),
            forward_models["shift"].state_dict(),
            "joint vs shift",
        )
        self._assert_state_dicts_equal(
            forward_models["joint"].state_dict(),
            forward_models["uniform"].state_dict(),
            "joint vs uniform",
        )

        # Different seeds diverge on query_proj and active encoders.
        other = FusionAdapter("joint", init_seed=seed + 1)
        self.assertFalse(torch.equal(forward_models["joint"].query_proj.weight, other.query_proj.weight))
        self.assertFalse(
            torch.equal(
                forward_models["joint"].slp_encoder.proj.weight,
                other.slp_encoder.proj.weight,
            )
        )
        self.assertFalse(
            torch.equal(
                forward_models["joint"].olr_encoder.conv.weight,
                other.olr_encoder.conv.weight,
            )
        )
        self.assertFalse(
            torch.equal(
                forward_models["joint"].soi_encoder.proj.weight,
                other.soi_encoder.proj.weight,
            )
        )

    def test_encoder_type_init_fairness_and_separate5_independence(self) -> None:
        seed = 2026
        models = {variant: FusionAdapter(variant, init_seed=seed) for variant in VARIANTS}

        # (a) Swapped fairness: joint5 vs swapped5 share exact type-based initializations.
        joint5 = models["joint5"]
        swapped5 = models["swapped5"]
        self.assertIsInstance(joint5.olr_encoder, LocalCNNEncoder)
        self.assertIsInstance(swapped5.slp_encoder, LocalCNNEncoder)
        self.assertIsInstance(joint5.slp_encoder, DCTFieldEncoder)
        self.assertIsInstance(swapped5.olr_encoder, DCTFieldEncoder)
        self._assert_state_dicts_equal(
            joint5.olr_encoder.state_dict(),
            swapped5.slp_encoder.state_dict(),
            "joint5.olr vs swapped5.slp (local_cnn)",
        )
        self._assert_state_dicts_equal(
            joint5.slp_encoder.state_dict(),
            swapped5.olr_encoder.state_dict(),
            "joint5.slp vs swapped5.olr (dct_project)",
        )

        # Global LocalCNNEncoder and DCTFieldEncoder init equality across all variants.
        ref_cnn_sd = joint5.olr_encoder.state_dict()
        for variant in (
            "joint",
            "no_slp",
            "no_soi",
            "olr_only",
            "shift",
            "joint5",
            "shared5",
            "separate5",
            "swapped5",
            "uniform",
        ):
            model = models[variant]
            for branch in ("slp", "olr"):
                try:
                    enc = model.get_branch_encoder(branch)
                except ValueError:
                    continue
                if isinstance(enc, LocalCNNEncoder):
                    self._assert_state_dicts_equal(
                        enc.state_dict(),
                        ref_cnn_sd,
                        f"{variant}.{branch} local_cnn fairness",
                    )

        ref_dct_sd = joint5.slp_encoder.state_dict()
        for variant in (
            "joint",
            "no_olr",
            "no_soi",
            "slp_only",
            "shift",
            "joint5",
            "swapped5",
            "uniform",
        ):
            model = models[variant]
            for branch in ("slp", "olr"):
                try:
                    enc = model.get_branch_encoder(branch)
                except ValueError:
                    continue
                if isinstance(enc, DCTFieldEncoder):
                    self._assert_state_dicts_equal(
                        enc.state_dict(),
                        ref_dct_sd,
                        f"{variant}.{branch} dct_project fairness",
                    )

        # (b) shared5 vs separate5 startup equality and object distinctness.
        shared5 = models["shared5"]
        separate5 = models["separate5"]
        expected_cnn_keys = {"conv.weight", "conv.bias", "proj.weight", "proj.bias"}
        self.assertEqual(set(shared5.shared_field_encoder.state_dict().keys()), expected_cnn_keys)
        self._assert_state_dicts_equal(
            shared5.shared_field_encoder.state_dict(),
            separate5.slp_encoder.state_dict(),
            "shared5 vs separate5.slp startup",
        )
        self._assert_state_dicts_equal(
            shared5.shared_field_encoder.state_dict(),
            separate5.olr_encoder.state_dict(),
            "shared5 vs separate5.olr startup",
        )
        self.assertIs(shared5.get_branch_encoder("slp"), shared5.get_branch_encoder("olr"))
        self.assertIsNot(separate5.get_branch_encoder("slp"), separate5.get_branch_encoder("olr"))
        for name, slp_param in separate5.slp_encoder.named_parameters():
            olr_param = dict(separate5.olr_encoder.named_parameters())[name]
            self.assertIsNot(slp_param, olr_param, msg=f"separate5 shares {name!r}")

        # (c) Independent in-place modification in separate5 vs shared mutation in shared5.
        olr_snapshot = {
            k: v.detach().clone() for k, v in separate5.olr_encoder.state_dict().items()
        }
        with torch.no_grad():
            for param in separate5.slp_encoder.parameters():
                param.add_(0.25)
        self._assert_state_dicts_equal(
            separate5.olr_encoder.state_dict(),
            olr_snapshot,
            "separate5.olr unchanged after mutating slp",
        )

        slp_snapshot = {
            k: v.detach().clone() for k, v in separate5.slp_encoder.state_dict().items()
        }
        with torch.no_grad():
            for param in separate5.olr_encoder.parameters():
                param.sub_(0.75)
        self._assert_state_dicts_equal(
            separate5.slp_encoder.state_dict(),
            slp_snapshot,
            "separate5.slp unchanged after mutating olr",
        )

        shared_slp = shared5.get_branch_encoder("slp")
        shared_olr = shared5.get_branch_encoder("olr")
        with torch.no_grad():
            shared_slp.conv.weight.add_(0.5)
        self.assertIs(shared_slp.conv.weight, shared_olr.conv.weight)
        self.assertTrue(torch.equal(shared_slp.conv.weight, shared_olr.conv.weight))

        # Fresh separate5 diverges after SGD optimization steps with distinct slp and olr5 inputs.
        sep_train = FusionAdapter("separate5", init_seed=seed)
        self._assert_state_dicts_equal(
            sep_train.slp_encoder.state_dict(),
            sep_train.olr_encoder.state_dict(),
            "separate5 equal before training",
        )
        inputs = _make_inputs(batch_size=4, seed=123)
        target_gen = torch.Generator()
        target_gen.manual_seed(124)
        target = inputs["z"] + 0.5 * torch.randn(inputs["z"].shape, generator=target_gen)
        optimizer = torch.optim.SGD(sep_train.parameters(), lr=0.1)

        # Step 0 opens out_proj from exact zero; step 1 updates slp_encoder and olr_encoder independently.
        for _ in range(2):
            optimizer.zero_grad()
            out = sep_train(
                inputs["z"],
                inputs["slp"],
                None,
                inputs["olr5"],
                inputs["soi"],
                inputs["scale"],
            )
            F.mse_loss(out, target).backward()
            optimizer.step()

        slp_after = sep_train.slp_encoder.state_dict()
        olr_after = sep_train.olr_encoder.state_dict()
        for key in expected_cnn_keys:
            self.assertFalse(
                torch.equal(slp_after[key], olr_after[key]),
                msg=f"separate5 parameter {key!r} failed to diverge after SGD steps",
            )

    def test_extra_tokens_contract_validation_and_invariance(self) -> None:
        inputs = _make_inputs(batch_size=3, seed=105)
        z = inputs["z"]
        slp = inputs["slp"]
        olr = inputs["olr"]
        olr5 = inputs["olr5"]
        soi = inputs["soi"]
        scale = inputs["scale"]

        # extra_tokens=None, omitted, and () on joint are bit-for-bit identical.
        joint = FusionAdapter("joint", init_seed=41)
        _perturb_out_proj(joint, seed=505)

        out_omitted = joint(z, slp, olr, None, soi, scale)
        out_none = joint(z, slp, olr, None, soi, scale, extra_tokens=None)
        out_empty = joint(z, slp, olr, None, soi, scale, extra_tokens=())
        self.assertTrue(torch.equal(out_omitted, out_none))
        self.assertTrue(torch.equal(out_omitted, out_empty))
        self.assertTrue(torch.equal(out_omitted.view(torch.int32), out_none.view(torch.int32)))
        self.assertTrue(torch.equal(out_omitted.view(torch.int32), out_empty.view(torch.int32)))

        info_omitted = joint.inspect_attention(z, slp, olr, None, soi, scale)
        info_none = joint.inspect_attention(z, slp, olr, None, soi, scale, extra_tokens=None)
        info_empty = joint.inspect_attention(z, slp, olr, None, soi, scale, extra_tokens=())
        self.assertEqual(info_omitted["token_names"], ("slp", "olr", "soi", "null"))
        self.assertEqual(info_none["token_names"], ("slp", "olr", "soi", "null"))
        self.assertEqual(info_empty["token_names"], ("slp", "olr", "soi", "null"))
        self.assertTrue(torch.equal(info_omitted["weights"], info_none["weights"]))
        self.assertTrue(torch.equal(info_omitted["weights"], info_empty["weights"]))

        # Non-None extra_tokens (including ()) rejected on every variant != "joint".
        tok_valid = torch.zeros(3, 3, 4, dtype=z.dtype)
        for variant in VARIANTS:
            if variant == "joint":
                continue
            model = FusionAdapter(variant, init_seed=41)
            for bad_extra in ((), (tok_valid,)):
                with self.assertRaises(ValueError, msg=f"{variant} forward accepted extra_tokens"):
                    model(z, slp, olr, olr5, soi, scale, extra_tokens=bad_extra)
                with self.assertRaises(ValueError, msg=f"{variant} inspect accepted extra_tokens"):
                    model.inspect_attention(z, slp, olr, olr5, soi, scale, extra_tokens=bad_extra)

        # Validation errors on "joint".
        invalid_extras = (
            [tok_valid],
            tok_valid,
            (torch.zeros(2, 3, 4, dtype=z.dtype),),
            (torch.zeros(3, 2, 4, dtype=z.dtype),),
            (torch.zeros(3, 3, 3, dtype=z.dtype),),
            (torch.zeros(3, 4, dtype=z.dtype),),
            (torch.zeros(3, 3, 4, dtype=torch.int64),),
            (torch.zeros(3, 3, 4, dtype=torch.float64),),
            (torch.full((3, 3, 4), float("nan"), dtype=z.dtype),),
            (torch.full((3, 3, 4), float("inf"), dtype=z.dtype),),
        )
        for bad_extra in invalid_extras:
            with self.assertRaises(ValueError):
                joint(z, slp, olr, None, soi, scale, extra_tokens=bad_extra)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                joint.inspect_attention(
                    z, slp, olr, None, soi, scale, extra_tokens=bad_extra  # type: ignore[arg-type]
                )

        # Valid 1-token and 2-token tuples: manual attention match, inspect contract, autograd.
        gen = torch.Generator()
        gen.manual_seed(606)
        tok0 = torch.randn(3, 3, 4, generator=gen, dtype=z.dtype)
        tok1 = torch.randn(3, 3, 4, generator=gen, dtype=z.dtype)

        q = torch.tanh(joint.query_proj(F.layer_norm(z, (32,))))
        t_slp = torch.tanh(joint.slp_encoder(slp)) + joint.tag_slp
        t_olr = torch.tanh(joint.olr_encoder(olr)) + joint.tag_olr
        t_soi = torch.tanh(joint.soi_encoder(soi)) + joint.tag_soi
        null_tok = torch.zeros_like(q)

        before_dict = set(joint.__dict__.keys())
        before_bufs = {name for name, _ in joint.named_buffers()}
        before_mods = {name for name, _ in joint.named_modules()}

        for extras, expected_names in (
            ((tok0,), ("slp", "olr", "soi", "extra_0", "null")),
            ((tok0, tok1), ("slp", "olr", "soi", "extra_0", "extra_1", "null")),
        ):
            req_extras = tuple(t.detach().clone().requires_grad_(True) for t in extras)
            joint.zero_grad()
            out = joint(z, slp, olr, None, soi, scale, extra_tokens=req_extras)

            tokens = torch.stack([t_slp, t_olr, t_soi] + list(extras) + [null_tok], dim=2)
            logits = torch.einsum("ntd,ntkd->ntk", q, tokens) / (4.0 ** 0.5)
            attn = F.softmax(logits, dim=-1)
            h = q + torch.einsum("ntk,ntkd->ntd", attn, tokens)
            expected_out = z + 0.25 * scale * torch.tanh(joint.out_proj(h))
            self.assertTrue(torch.allclose(out, expected_out, atol=1e-6, rtol=1e-6))

            info = joint.inspect_attention(z, slp, olr, None, soi, scale, extra_tokens=req_extras)
            self.assertEqual(info["token_names"], expected_names)
            self.assertEqual(info["token_names"][-1], "null")
            weights = info["weights"]
            self.assertFalse(weights.requires_grad)
            self.assertIsNone(weights.grad_fn)
            self.assertEqual(tuple(weights.shape), (3, 3, len(expected_names)))
            self.assertTrue(torch.allclose(weights, attn, atol=1e-6, rtol=1e-6))
            self.assertTrue(
                torch.allclose(weights.sum(dim=-1), torch.ones(3, 3), atol=1e-6, rtol=1e-6)
            )
            self.assertEqual(joint.token_names, ("slp", "olr", "soi", "null"))
            self.assertEqual(set(joint.__dict__.keys()), before_dict)
            self.assertEqual({name for name, _ in joint.named_buffers()}, before_bufs)
            self.assertEqual({name for name, _ in joint.named_modules()}, before_mods)

            (out ** 2).mean().backward()
            for idx, tok_req in enumerate(req_extras):
                self.assertIsNotNone(tok_req.grad, msg=f"extra_{idx} grad is None")
                self.assertTrue(
                    torch.isfinite(tok_req.grad).all(),
                    msg=f"extra_{idx} grad is non-finite",
                )
                self.assertGreater(
                    tok_req.grad.abs().sum().item(),
                    0.0,
                    msg=f"extra_{idx} grad is zero",
                )


if __name__ == "__main__":
    unittest.main()
