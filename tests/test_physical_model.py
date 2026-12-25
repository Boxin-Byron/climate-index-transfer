"""Unit tests for the physical process encoders and adapter."""
from __future__ import annotations

import unittest
from typing import Dict, Optional, Tuple

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None

if torch is not None:
    from models.multimodal import FusionAdapter
    from models.physical import (
        PHYSICAL_VARIANTS,
        SALT_SHAPE,
        SALT_TAG,
        WIND_LON_BANDS,
        WIND_MAX_DAYS,
        WIND_MIN_DAYS,
        WIND_SHAPE,
        WIND_TAG,
        PhysicalAdapter,
        SaltEncoder,
        WindEncoder,
    )

    EXPECTED_PHYSICAL_VARIANTS: Tuple[str, ...] = (
        "wind_month",
        "wind_daily",
        "wind_shuffled",
        "wind_shift",
        "salt_surface",
        "salt_depth",
        "salt_shift",
        "both",
        "both_mean",
        "both_surface",
        "both_shift",
    )

    WIND_VARIANTS: Tuple[str, ...] = (
        "wind_month",
        "wind_daily",
        "wind_shuffled",
        "wind_shift",
        "both",
        "both_mean",
        "both_surface",
        "both_shift",
    )

    SALT_VARIANTS: Tuple[str, ...] = (
        "salt_surface",
        "salt_depth",
        "salt_shift",
        "both",
        "both_mean",
        "both_surface",
        "both_shift",
    )

    EXPECTED_PARAM_COUNTS: Dict[str, int] = {
        "wind_month": 656,
        "wind_daily": 656,
        "wind_shuffled": 656,
        "wind_shift": 656,
        "salt_surface": 610,
        "salt_depth": 610,
        "salt_shift": 610,
        "both": 746,
        "both_mean": 746,
        "both_surface": 746,
        "both_shift": 746,
    }

    EXPECTED_TOKEN_NAMES: Dict[str, Tuple[str, ...]] = {
        "wind_month": ("slp", "olr", "soi", "wind", "null"),
        "wind_daily": ("slp", "olr", "soi", "wind", "null"),
        "wind_shuffled": ("slp", "olr", "soi", "wind", "null"),
        "wind_shift": ("slp", "olr", "soi", "wind", "null"),
        "salt_surface": ("slp", "olr", "soi", "salt", "null"),
        "salt_depth": ("slp", "olr", "soi", "salt", "null"),
        "salt_shift": ("slp", "olr", "soi", "salt", "null"),
        "both": ("slp", "olr", "soi", "wind", "salt", "null"),
        "both_mean": ("slp", "olr", "soi", "wind", "salt", "null"),
        "both_surface": ("slp", "olr", "soi", "wind", "salt", "null"),
        "both_shift": ("slp", "olr", "soi", "wind", "salt", "null"),
    }

    def _count_params(module: nn.Module) -> int:
        return sum(param.numel() for param in module.parameters())

    def _make_physical_inputs(
        batch_size: int = 3,
        seed: int = 123,
        dtype: torch.dtype = torch.float32,
        days: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        gen = torch.Generator()
        gen.manual_seed(seed)
        if days is None:
            pattern = torch.tensor([28, 29, 30, 31], dtype=torch.long)
            idx = torch.arange(batch_size * 3) % pattern.numel()
            days_tensor = pattern[idx].reshape(batch_size, 3)
        else:
            days_tensor = days.clone()

        return {
            "z": torch.randn(batch_size, 3, 32, generator=gen, dtype=dtype),
            "slp": torch.randn(batch_size, 3, 9, 39, generator=gen, dtype=dtype),
            "olr": torch.randn(batch_size, 3, 17, 77, generator=gen, dtype=dtype),
            "olr5": torch.randn(batch_size, 3, 9, 39, generator=gen, dtype=dtype),
            "soi": torch.randn(batch_size, 3, 1, generator=gen, dtype=dtype),
            "scale": torch.rand(32, generator=gen, dtype=dtype) + 0.5,
            "wind": torch.randn(
                batch_size, 3, WIND_MAX_DAYS, WIND_LON_BANDS, generator=gen, dtype=dtype
            ),
            "days": days_tensor,
            "salt": torch.randn(
                batch_size, 3, SALT_SHAPE[0], SALT_SHAPE[1], SALT_SHAPE[2],
                generator=gen,
                dtype=dtype,
            ),
        }

    def _perturb_out_proj(model: PhysicalAdapter, seed: int = 999) -> None:
        gen = torch.Generator()
        gen.manual_seed(seed)
        with torch.no_grad():
            weight = torch.randn(
                model.base.out_proj.weight.shape,
                generator=gen,
                dtype=model.base.out_proj.weight.dtype,
            )
            bias = torch.randn(
                model.base.out_proj.bias.shape,
                generator=gen,
                dtype=model.base.out_proj.bias.dtype,
            )
            model.base.out_proj.weight.copy_(0.5 * weight)
            model.base.out_proj.bias.copy_(0.1 * bias)

    def _make_positive_wind_encoder() -> WindEncoder:
        enc = WindEncoder()
        with torch.no_grad():
            enc.conv.weight.fill_(0.05)
            enc.conv.bias.zero_()
            enc.proj.weight.fill_(0.1)
            enc.proj.bias.zero_()
        return enc


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TestPhysicalModel(unittest.TestCase):
    """Comprehensive synthetic unit tests for ``models.physical``."""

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
        self.assertEqual(PHYSICAL_VARIANTS, EXPECTED_PHYSICAL_VARIANTS)
        self.assertEqual(len(PHYSICAL_VARIANTS), 11)
        self.assertEqual(WIND_MAX_DAYS, 31)
        self.assertEqual(WIND_MIN_DAYS, 28)
        self.assertEqual(WIND_LON_BANDS, 8)
        self.assertEqual(WIND_SHAPE, (31, 8))
        self.assertEqual(WIND_TAG, (0.0, 0.0, 0.0, 0.1))
        self.assertEqual(SALT_SHAPE, (2, 11, 31))
        self.assertEqual(SALT_TAG, (-0.05, -0.05, -0.05, -0.05))

        for bad_variant in ("joint", "raw", "unknown", "", None, 123):
            with self.assertRaises(ValueError):
                PhysicalAdapter(bad_variant, init_seed=0)  # type: ignore[arg-type]

        for bad_seed in (True, False, 1.5, "7", None):
            with self.assertRaises(ValueError):
                PhysicalAdapter("both", init_seed=bad_seed)  # type: ignore[arg-type]

        # Negative and large seeds are deterministic.
        m_neg_a = PhysicalAdapter("both", init_seed=-13)
        m_neg_b = PhysicalAdapter("both", init_seed=-13)
        self._assert_state_dicts_equal(m_neg_a.state_dict(), m_neg_b.state_dict(), "neg seed")

        m_big_a = PhysicalAdapter("both", init_seed=10**22)
        m_big_b = PhysicalAdapter("both", init_seed=10**22)
        self._assert_state_dicts_equal(m_big_a.state_dict(), m_big_b.state_dict(), "big seed")

        inputs = _make_physical_inputs(batch_size=3, seed=11)
        model = PhysicalAdapter("both", init_seed=7)

        # Invalid z.
        for bad_z in (
            None,
            torch.zeros(3, 3, 32, dtype=torch.int64),
            torch.zeros(0, 3, 32),
            torch.zeros(3, 2, 32),
            torch.zeros(3, 3, 16),
        ):
            with self.assertRaises(ValueError):
                model(
                    bad_z,  # type: ignore[arg-type]
                    inputs["slp"],
                    inputs["olr"],
                    None,
                    inputs["soi"],
                    inputs["scale"],
                    inputs["wind"],
                    inputs["days"],
                    inputs["salt"],
                )

        # Invalid wind.
        for bad_wind in (
            None,
            torch.zeros(2, 3, 31, 8),
            torch.zeros(3, 2, 31, 8),
            torch.zeros(3, 3, 30, 8),
            torch.zeros(3, 3, 31, 7),
            torch.zeros(3, 3, 31, 8, dtype=torch.int64),
            torch.zeros(3, 3, 31, 8, dtype=torch.float64),
        ):
            with self.assertRaises(ValueError):
                model(
                    inputs["z"],
                    inputs["slp"],
                    inputs["olr"],
                    None,
                    inputs["soi"],
                    inputs["scale"],
                    bad_wind,  # type: ignore[arg-type]
                    inputs["days"],
                    inputs["salt"],
                )

        # Invalid days.
        bad_days_list = (
            None,
            torch.full((3, 3), 28, dtype=torch.int32),
            torch.full((3, 3), 28, dtype=torch.float32),
            torch.ones((3, 3), dtype=torch.bool),
            torch.full((3,), 28, dtype=torch.long),
            torch.full((3, 2), 28, dtype=torch.long),
            torch.full((2, 3), 28, dtype=torch.long),
            torch.tensor([[27, 28, 29], [28, 29, 30], [29, 30, 31]], dtype=torch.long),
            torch.tensor([[28, 29, 32], [28, 29, 30], [29, 30, 31]], dtype=torch.long),
        )
        for bad_days in bad_days_list:
            with self.assertRaises(ValueError):
                model(
                    inputs["z"],
                    inputs["slp"],
                    inputs["olr"],
                    None,
                    inputs["soi"],
                    inputs["scale"],
                    inputs["wind"],
                    bad_days,  # type: ignore[arg-type]
                    inputs["salt"],
                )

        # Invalid salt.
        for bad_salt in (
            None,
            torch.zeros(2, 3, 2, 11, 31),
            torch.zeros(3, 2, 2, 11, 31),
            torch.zeros(3, 3, 1, 11, 31),
            torch.zeros(3, 3, 2, 10, 31),
            torch.zeros(3, 3, 2, 11, 30),
            torch.zeros(3, 3, 2, 11, 31, dtype=torch.int64),
            torch.zeros(3, 3, 2, 11, 31, dtype=torch.float64),
        ):
            with self.assertRaises(ValueError):
                model(
                    inputs["z"],
                    inputs["slp"],
                    inputs["olr"],
                    None,
                    inputs["soi"],
                    inputs["scale"],
                    inputs["wind"],
                    inputs["days"],
                    bad_salt,  # type: ignore[arg-type]
                )

        # NaN in valid wind day raises ValueError via FusionAdapter finiteness check.
        nan_wind = inputs["wind"].clone()
        nan_wind[0, 0, 0, 0] = float("nan")
        for variant in ("wind_daily", "wind_month"):
            m = PhysicalAdapter(variant, init_seed=7)
            with self.assertRaises(ValueError):
                m(
                    inputs["z"],
                    inputs["slp"],
                    inputs["olr"],
                    None,
                    inputs["soi"],
                    inputs["scale"],
                    nan_wind,
                    inputs["days"],
                    None,
                )

        # NaN in active salt channel raises ValueError via FusionAdapter finiteness check.
        nan_salt_ch0 = inputs["salt"].clone()
        nan_salt_ch0[0, 0, 0, 0, 0] = float("nan")
        nan_salt_ch1 = inputs["salt"].clone()
        nan_salt_ch1[0, 0, 1, 0, 0] = float("nan")

        with self.assertRaises(ValueError):
            PhysicalAdapter("salt_surface", init_seed=7)(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], None, None, nan_salt_ch0,
            )
        with self.assertRaises(ValueError):
            PhysicalAdapter("salt_depth", init_seed=7)(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], None, None, nan_salt_ch1,
            )
        with self.assertRaises(ValueError):
            model(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], inputs["wind"], inputs["days"], nan_salt_ch1,
            )

        # Standalone encoder validation.
        wind_enc = WindEncoder()
        with self.assertRaises(ValueError):
            wind_enc(torch.zeros(0, 3, 31, 8), torch.zeros(0, 3, dtype=torch.long))
        with self.assertRaises(ValueError):
            wind_enc(torch.zeros(2, 3, 30, 8), torch.full((2, 3), 28, dtype=torch.long))
        with self.assertRaises(ValueError):
            wind_enc(
                torch.zeros(2, 3, 31, 8),
                torch.full((2, 3), 27, dtype=torch.long),
            )
        salt_enc = SaltEncoder()
        with self.assertRaises(ValueError):
            salt_enc(torch.zeros(0, 3, 2, 11, 31))
        with self.assertRaises(ValueError):
            salt_enc(torch.zeros(2, 3, 1, 11, 31))
        with self.assertRaises(ValueError):
            salt_enc(torch.zeros(2, 3, 2, 11, 31, dtype=torch.int64))

    def test_zero_init_recovery_and_base_non_pollution(self) -> None:
        inputs = _make_physical_inputs(batch_size=3, seed=21)
        z = torch.where(inputs["z"] == 0, torch.ones_like(inputs["z"]), inputs["z"])

        base_ref = FusionAdapter("joint", init_seed=19)
        base_ref_sd = {k: v.detach().clone() for k, v in base_ref.state_dict().items()}
        base_out_before = base_ref(
            z, inputs["slp"], inputs["olr"], None, inputs["soi"], inputs["scale"]
        )

        torch.manual_seed(555)
        rng_before = torch.get_rng_state()

        for variant in PHYSICAL_VARIANTS:
            model = PhysicalAdapter(variant, init_seed=19)
            self._assert_state_dicts_equal(
                model.base.state_dict(), base_ref_sd, f"{variant}.base vs joint"
            )
            out = model(
                z,
                inputs["slp"],
                inputs["olr"],
                inputs["olr5"],
                inputs["soi"],
                inputs["scale"],
                inputs["wind"],
                inputs["days"],
                inputs["salt"],
            )
            self.assertTrue(torch.equal(out, z), msg=f"Zero recovery failed for {variant}")
            self.assertTrue(
                torch.equal(out.view(torch.int32), z.view(torch.int32)),
                msg=f"Bitwise zero recovery failed for {variant}",
            )

        rng_after = torch.get_rng_state()
        self.assertTrue(torch.equal(rng_before, rng_after))

        # Running PhysicalAdapter and extra_tokens does not pollute standalone FusionAdapter.
        both_pert = PhysicalAdapter("both", init_seed=19)
        _perturb_out_proj(both_pert, seed=707)
        _ = both_pert(
            z,
            inputs["slp"],
            inputs["olr"],
            None,
            inputs["soi"],
            inputs["scale"],
            inputs["wind"],
            inputs["days"],
            inputs["salt"],
        )
        _ = base_ref(
            z,
            inputs["slp"],
            inputs["olr"],
            None,
            inputs["soi"],
            inputs["scale"],
            extra_tokens=(torch.zeros(3, 3, 4),),
        )
        self._assert_state_dicts_equal(
            base_ref.state_dict(), base_ref_sd, "standalone joint unchanged"
        )
        base_out_after = base_ref(
            z, inputs["slp"], inputs["olr"], None, inputs["soi"], inputs["scale"]
        )
        self.assertTrue(
            torch.equal(base_out_before.view(torch.int32), base_out_after.view(torch.int32))
        )

    def test_param_counts_inactive_immunity_rng_and_init_coupling(self) -> None:
        self.assertEqual(_count_params(WindEncoder()), 136)
        self.assertEqual(_count_params(SaltEncoder()), 90)

        seed = 2027
        torch.manual_seed(888)
        rng_before = torch.get_rng_state()
        models = {v: PhysicalAdapter(v, init_seed=seed) for v in PHYSICAL_VARIANTS}
        rng_after = torch.get_rng_state()
        self.assertTrue(torch.equal(rng_before, rng_after))

        # Construction-order independence.
        rev_models = {v: PhysicalAdapter(v, init_seed=seed) for v in reversed(PHYSICAL_VARIANTS)}
        for variant in PHYSICAL_VARIANTS:
            self._assert_state_dicts_equal(
                models[variant].state_dict(),
                rev_models[variant].state_dict(),
                f"order independence {variant}",
            )

        # Parameter counts, no BatchNorm/Dropout, unused branch non-instantiation.
        for variant, model in models.items():
            self.assertEqual(
                _count_params(model),
                EXPECTED_PARAM_COUNTS[variant],
                msg=f"Unexpected parameter count for {variant}",
            )
            for submodule in model.modules():
                self.assertNotIsInstance(submodule, nn.modules.batchnorm._BatchNorm)
                self.assertNotIsInstance(submodule, nn.modules.dropout._DropoutNd)
            if variant not in WIND_VARIANTS:
                self.assertFalse(hasattr(model, "wind_encoder"))
                self.assertFalse(hasattr(model, "tag_wind"))
            if variant not in SALT_VARIANTS:
                self.assertFalse(hasattr(model, "salt_encoder"))
                self.assertFalse(hasattr(model, "tag_salt"))

        # Exact initial weight coupling.
        ref_base = models["wind_daily"].base.state_dict()
        for variant, model in models.items():
            self._assert_state_dicts_equal(
                model.base.state_dict(), ref_base, f"base coupling {variant}"
            )
        ref_wind = models["wind_daily"].wind_encoder.state_dict()
        for variant in WIND_VARIANTS:
            self._assert_state_dicts_equal(
                models[variant].wind_encoder.state_dict(),
                ref_wind,
                f"wind_encoder coupling {variant}",
            )
        ref_salt = models["salt_depth"].salt_encoder.state_dict()
        for variant in SALT_VARIANTS:
            self._assert_state_dicts_equal(
                models[variant].salt_encoder.state_dict(),
                ref_salt,
                f"salt_encoder coupling {variant}",
            )

        # Different seeds diverge.
        other = PhysicalAdapter("both", init_seed=seed + 1)
        self.assertFalse(
            torch.equal(models["both"].base.query_proj.weight, other.base.query_proj.weight)
        )
        self.assertFalse(
            torch.equal(models["both"].wind_encoder.conv.weight, other.wind_encoder.conv.weight)
        )
        self.assertFalse(
            torch.equal(models["both"].salt_encoder.conv.weight, other.salt_encoder.conv.weight)
        )

        # Inactive branch input immunity (with perturbed out_proj).
        inputs = _make_physical_inputs(batch_size=3, seed=31)
        for variant in ("wind_daily", "wind_month"):
            model = PhysicalAdapter(variant, init_seed=seed)
            _perturb_out_proj(model, seed=101)
            z_c = inputs["z"].clone().requires_grad_(True)
            w_c = inputs["wind"].clone().requires_grad_(True)
            s_c = inputs["salt"].clone()
            out_c = model(
                z_c, inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], w_c, inputs["days"], s_c,
            )
            info_c = model.inspect_attention(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], inputs["wind"], inputs["days"], s_c,
            )
            out_c.sum().backward()
            pgrads_c = {n: p.grad.detach().clone() for n, p in model.named_parameters()}

            for bad_salt in (
                None,
                torch.full_like(inputs["salt"], float("nan")),
                torch.full_like(inputs["salt"], 1e6),
            ):
                model.zero_grad()
                z_p = inputs["z"].clone().requires_grad_(True)
                w_p = inputs["wind"].clone().requires_grad_(True)
                out_p = model(
                    z_p, inputs["slp"], inputs["olr"], None, inputs["soi"],
                    inputs["scale"], w_p, inputs["days"], bad_salt,
                )
                info_p = model.inspect_attention(
                    inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                    inputs["scale"], inputs["wind"], inputs["days"], bad_salt,
                )
                self.assertTrue(torch.equal(out_c, out_p))
                self.assertTrue(torch.equal(info_c["weights"], info_p["weights"]))
                out_p.sum().backward()
                self.assertTrue(torch.equal(z_c.grad, z_p.grad))
                self.assertTrue(torch.equal(w_c.grad, w_p.grad))
                for n, p in model.named_parameters():
                    self.assertTrue(torch.equal(pgrads_c[n], p.grad))

        for variant in ("salt_surface", "salt_depth"):
            model = PhysicalAdapter(variant, init_seed=seed)
            _perturb_out_proj(model, seed=102)
            z_c = inputs["z"].clone().requires_grad_(True)
            s_c = inputs["salt"].clone().requires_grad_(True)
            out_c = model(
                z_c, inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], inputs["wind"], inputs["days"], s_c,
            )
            info_c = model.inspect_attention(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], inputs["wind"], inputs["days"], inputs["salt"],
            )
            out_c.sum().backward()
            pgrads_c = {n: p.grad.detach().clone() for n, p in model.named_parameters()}

            for bad_wind, bad_days in (
                (None, None),
                (torch.full_like(inputs["wind"], float("nan")), None),
                (torch.full_like(inputs["wind"], 1e6), torch.full((3, 3), 99, dtype=torch.long)),
            ):
                model.zero_grad()
                z_p = inputs["z"].clone().requires_grad_(True)
                s_p = inputs["salt"].clone().requires_grad_(True)
                out_p = model(
                    z_p, inputs["slp"], inputs["olr"], None, inputs["soi"],
                    inputs["scale"], bad_wind, bad_days, s_p,
                )
                info_p = model.inspect_attention(
                    inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                    inputs["scale"], bad_wind, bad_days, inputs["salt"],
                )
                self.assertTrue(torch.equal(out_c, out_p))
                self.assertTrue(torch.equal(info_c["weights"], info_p["weights"]))
                out_p.sum().backward()
                self.assertTrue(torch.equal(z_c.grad, z_p.grad))
                self.assertTrue(torch.equal(s_c.grad, s_p.grad))
                for n, p in model.named_parameters():
                    self.assertTrue(torch.equal(pgrads_c[n], p.grad))

        # shift/shuffled variants are bit-for-bit equal to base variants on identical inputs.
        for base_v, alias_vs in (
            ("wind_daily", ("wind_shuffled", "wind_shift")),
            ("salt_depth", ("salt_shift",)),
            ("both", ("both_shift",)),
        ):
            m_base = PhysicalAdapter(base_v, init_seed=seed)
            _perturb_out_proj(m_base, seed=202)
            out_base = m_base(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], inputs["wind"], inputs["days"], inputs["salt"],
            )
            for alias_v in alias_vs:
                m_alias = PhysicalAdapter(alias_v, init_seed=seed)
                _perturb_out_proj(m_alias, seed=202)
                out_alias = m_alias(
                    inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                    inputs["scale"], inputs["wind"], inputs["days"], inputs["salt"],
                )
                self.assertTrue(torch.equal(out_base, out_alias), msg=f"{base_v} vs {alias_v}")

    def test_wind_masking_leap_days_and_independence(self) -> None:
        days = torch.tensor([[28, 29, 30], [31, 28, 29]], dtype=torch.long)
        inputs = _make_physical_inputs(batch_size=2, seed=41, days=days)
        day_idx = torch.arange(WIND_MAX_DAYS).view(1, 1, WIND_MAX_DAYS)
        pad_mask = day_idx >= days.unsqueeze(-1)
        wind_clean_base = torch.where(
            pad_mask.unsqueeze(-1), torch.zeros_like(inputs["wind"]), inputs["wind"]
        )

        # Standalone WindEncoder: padded days filled with extreme/NaN values leave output & grads unchanged.
        wind_enc = WindEncoder()
        for use_mean in (False, True):
            wind_enc.zero_grad()
            w_ref = wind_clean_base.clone().requires_grad_(True)
            out_ref = wind_enc(w_ref, days, use_monthly_mean=use_mean)
            out_ref.sum().backward()
            pgrads_ref = {n: p.grad.detach().clone() for n, p in wind_enc.named_parameters()}
            wgrad_ref = w_ref.grad.detach().clone()
            self.assertTrue(torch.equal(wgrad_ref[pad_mask], torch.zeros_like(wgrad_ref[pad_mask])))

            for fill_val in (1e6, -1e6, float("nan")):
                wind_enc.zero_grad()
                w_pert = torch.where(
                    pad_mask.unsqueeze(-1),
                    torch.full_like(wind_clean_base, fill_val),
                    wind_clean_base,
                ).requires_grad_(True)
                out_pert = wind_enc(w_pert, days, use_monthly_mean=use_mean)
                self.assertTrue(torch.equal(out_ref, out_pert))
                out_pert.sum().backward()
                self.assertTrue(torch.isfinite(w_pert.grad).all())
                self.assertTrue(
                    torch.equal(w_pert.grad[pad_mask], torch.zeros_like(w_pert.grad[pad_mask]))
                )
                self.assertTrue(
                    torch.equal(
                        w_pert.grad[~pad_mask], wgrad_ref[~pad_mask]
                    )
                )
                for n, p in wind_enc.named_parameters():
                    self.assertTrue(torch.equal(pgrads_ref[n], p.grad))

        # Full PhysicalAdapter: padded-day immunity across daily and monthly-mean modes.
        for variant in ("wind_daily", "wind_month", "both", "both_mean"):
            model = PhysicalAdapter(variant, init_seed=43)
            _perturb_out_proj(model, seed=303)
            model.zero_grad()
            w_ref = wind_clean_base.clone().requires_grad_(True)
            out_ref = model(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], w_ref, days, inputs["salt"],
            )
            info_ref = model.inspect_attention(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], wind_clean_base, days, inputs["salt"],
            )
            out_ref.sum().backward()
            pgrads_ref = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
            wgrad_ref = w_ref.grad.detach().clone()

            for fill_val in (1e6, -1e6, float("nan")):
                model.zero_grad()
                w_pert_raw = torch.where(
                    pad_mask.unsqueeze(-1),
                    torch.full_like(wind_clean_base, fill_val),
                    wind_clean_base,
                )
                w_pert = w_pert_raw.clone().requires_grad_(True)
                out_pert = model(
                    inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                    inputs["scale"], w_pert, days, inputs["salt"],
                )
                info_pert = model.inspect_attention(
                    inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                    inputs["scale"], w_pert_raw, days, inputs["salt"],
                )
                self.assertTrue(torch.equal(out_ref, out_pert), msg=f"{variant} fill={fill_val}")
                self.assertTrue(
                    torch.equal(info_ref["weights"], info_pert["weights"]),
                    msg=f"{variant} attn fill={fill_val}",
                )
                out_pert.sum().backward()
                self.assertTrue(torch.isfinite(w_pert.grad).all())
                self.assertTrue(
                    torch.equal(w_pert.grad[pad_mask], torch.zeros_like(w_pert.grad[pad_mask]))
                )
                self.assertTrue(torch.equal(w_pert.grad[~pad_mask], wgrad_ref[~pad_mask]))
                for n, p in model.named_parameters():
                    self.assertTrue(torch.equal(pgrads_ref[n], p.grad))

        # Exact day boundary check across {28, 29, 30, 31} with deterministic positive weights.
        pos_enc = _make_positive_wind_encoder()
        zeros_w = torch.zeros(1, 3, WIND_MAX_DAYS, WIND_LON_BANDS)
        for d in (28, 29, 30, 31):
            d_tensor = torch.tensor([[d, 30, 31]], dtype=torch.long)
            base_out = pos_enc(zeros_w, d_tensor, use_monthly_mean=False)

            w_last_valid = zeros_w.clone()
            w_last_valid[0, 0, d - 1, :] = 2.0
            out_last_valid = pos_enc(w_last_valid, d_tensor, use_monthly_mean=False)
            self.assertFalse(
                torch.equal(out_last_valid[0, 0], base_out[0, 0]),
                msg=f"day d-1 failed to affect output for d={d}",
            )
            self.assertTrue(torch.all(out_last_valid[0, 0] > base_out[0, 0]))

            if d < 31:
                w_first_pad = zeros_w.clone()
                w_first_pad[0, 0, d, :] = 2.0
                out_first_pad = pos_enc(w_first_pad, d_tensor, use_monthly_mean=False)
                self.assertTrue(
                    torch.equal(out_first_pad[0, 0], base_out[0, 0]),
                    msg=f"padded day d leaked into output for d={d}",
                )

        # Explicit leap Feb (29) vs non-leap Feb (28) with burst on day index 28.
        w_leap = zeros_w.clone()
        w_leap[0, 0, 28, :] = 3.0
        out_nonleap_zero = pos_enc(zeros_w, torch.tensor([[28, 30, 31]], dtype=torch.long))
        out_nonleap = pos_enc(w_leap, torch.tensor([[28, 30, 31]], dtype=torch.long))
        out_leap = pos_enc(w_leap, torch.tensor([[29, 30, 31]], dtype=torch.long))
        self.assertTrue(torch.equal(out_nonleap[0, 0], out_nonleap_zero[0, 0]))
        self.assertTrue(torch.all(out_leap[0, 0] > out_nonleap[0, 0]))

        # Negative GELU max pooling check (invalid windows masked with -inf, not 0.0).
        neg_enc = WindEncoder()
        with torch.no_grad():
            neg_enc.conv.weight.zero_()
            neg_enc.conv.bias.fill_(-1.0)
            neg_enc.proj.weight.fill_(0.1)
            neg_enc.proj.bias.zero_()
        out_neg_28 = neg_enc(zeros_w, torch.tensor([[28, 28, 28]], dtype=torch.long))
        out_neg_31 = neg_enc(zeros_w, torch.tensor([[31, 31, 31]], dtype=torch.long))
        self.assertTrue(torch.all(out_neg_28 < 0.0))
        self.assertTrue(torch.allclose(out_neg_28, out_neg_31, atol=1e-6, rtol=1e-6))

        # Sample independence, month independence, and train/eval equality.
        inputs3 = _make_physical_inputs(batch_size=3, seed=47)
        both = PhysicalAdapter("both", init_seed=49)
        _perturb_out_proj(both, seed=404)
        both.train()
        out_train = both(
            inputs3["z"], inputs3["slp"], inputs3["olr"], None, inputs3["soi"],
            inputs3["scale"], inputs3["wind"], inputs3["days"], inputs3["salt"],
        )
        both.eval()
        out_eval = both(
            inputs3["z"], inputs3["slp"], inputs3["olr"], None, inputs3["soi"],
            inputs3["scale"], inputs3["wind"], inputs3["days"], inputs3["salt"],
        )
        self.assertTrue(torch.equal(out_train, out_eval))

        mod_sample = {k: v.clone() for k, v in inputs3.items()}
        mod_sample["wind"][1] += 2.0
        mod_sample["days"][1] = torch.tensor([28, 28, 28], dtype=torch.long)
        mod_sample["salt"][1] -= 1.5
        out_mod_sample = both(
            mod_sample["z"], mod_sample["slp"], mod_sample["olr"], None, mod_sample["soi"],
            mod_sample["scale"], mod_sample["wind"], mod_sample["days"], mod_sample["salt"],
        )
        self.assertTrue(torch.equal(out_eval[0], out_mod_sample[0]))
        self.assertTrue(torch.equal(out_eval[2], out_mod_sample[2]))

        mod_month = {k: v.clone() for k, v in inputs3.items()}
        mod_month["wind"][:, 1] -= 2.5
        mod_month["days"][:, 1] = 28
        mod_month["salt"][:, 1] += 3.0
        out_mod_month = both(
            mod_month["z"], mod_month["slp"], mod_month["olr"], None, mod_month["soi"],
            mod_month["scale"], mod_month["wind"], mod_month["days"], mod_month["salt"],
        )
        self.assertTrue(torch.equal(out_eval[:, 0], out_mod_month[:, 0]))
        self.assertTrue(torch.equal(out_eval[:, 2], out_mod_month[:, 2]))

    def test_wind_monthly_mean_vs_daily_burst(self) -> None:
        days = torch.tensor([[28, 29, 30], [31, 28, 30]], dtype=torch.long)
        inputs = _make_physical_inputs(batch_size=2, seed=53, days=days)

        # Exact zero valid-day mean: flat 0 vs (+1 for 3 days, -1 for 3 days, else 0).
        wind_flat = torch.zeros(2, 3, WIND_MAX_DAYS, WIND_LON_BANDS)
        wind_burst = torch.zeros_like(wind_flat)
        wind_burst[:, :, 0:3, :] = 1.0
        wind_burst[:, :, 3:6, :] = -1.0

        # Deterministic positive WindEncoder check.
        pos_enc = _make_positive_wind_encoder()
        self.assertTrue(
            torch.allclose(
                pos_enc(wind_burst, days, use_monthly_mean=True),
                pos_enc(wind_flat, days, use_monthly_mean=True),
                atol=1e-6,
                rtol=1e-6,
            )
        )
        self.assertTrue(
            torch.all(
                pos_enc(wind_burst, days, use_monthly_mean=False)
                > pos_enc(wind_flat, days, use_monthly_mean=False)
            )
        )

        # Seeded PhysicalAdapter checks with perturbed out_proj.
        for variant in ("wind_month", "both_mean"):
            model = PhysicalAdapter(variant, init_seed=57)
            _perturb_out_proj(model, seed=505)
            out_flat = model(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], wind_flat, days, inputs["salt"],
            )
            out_burst = model(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], wind_burst, days, inputs["salt"],
            )
            self.assertTrue(
                torch.allclose(out_burst, out_flat, atol=1e-6, rtol=1e-6),
                msg=f"{variant} should match on equal valid-day mean",
            )

        for variant in ("wind_daily", "both"):
            model = PhysicalAdapter(variant, init_seed=57)
            _perturb_out_proj(model, seed=505)
            out_flat = model(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], wind_flat, days, inputs["salt"],
            )
            out_burst = model(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], wind_burst, days, inputs["salt"],
            )
            self.assertFalse(
                torch.equal(out_burst, out_flat),
                msg=f"{variant} should distinguish 3-day burst from flat zero-mean wind",
            )
            self.assertGreater((out_burst - out_flat).abs().max().item(), 0.0)

        # Constant daily wind field: wind_month and wind_daily match across {28, 29, 30, 31}.
        band_vals = torch.tensor(
            [0.5, -0.25, 1.0, -1.5, 0.75, 0.25, -0.5, 1.25], dtype=torch.float32
        )
        wind_const = band_vals.view(1, 1, 1, WIND_LON_BANDS).expand(
            2, 3, WIND_MAX_DAYS, WIND_LON_BANDS
        ).clone()
        day_idx = torch.arange(WIND_MAX_DAYS).view(1, 1, WIND_MAX_DAYS)
        pad_mask = day_idx >= days.unsqueeze(-1)
        wind_const[pad_mask] = 999.0

        m_month = PhysicalAdapter("wind_month", init_seed=57)
        m_daily = PhysicalAdapter("wind_daily", init_seed=57)
        _perturb_out_proj(m_month, seed=506)
        _perturb_out_proj(m_daily, seed=506)
        out_month = m_month(
            inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
            inputs["scale"], wind_const, days, None,
        )
        out_daily = m_daily(
            inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
            inputs["scale"], wind_const, days, None,
        )
        self.assertTrue(torch.allclose(out_month, out_daily, atol=1e-6, rtol=1e-6))

    def test_salt_surface_vs_depth_channel_sensitivity(self) -> None:
        inputs = _make_physical_inputs(batch_size=3, seed=61)
        salt_base = inputs["salt"].clone()
        salt_base[:, :, 1] = 0.0

        for variant in ("salt_surface", "both_surface"):
            model = PhysicalAdapter(variant, init_seed=63)
            _perturb_out_proj(model, seed=606)
            model.zero_grad()
            z_ref = inputs["z"].clone().requires_grad_(True)
            s_ref = salt_base.clone().requires_grad_(True)
            out_ref = model(
                z_ref, inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], inputs["wind"], inputs["days"], s_ref,
            )
            info_ref = model.inspect_attention(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], inputs["wind"], inputs["days"], salt_base,
            )
            out_ref.sum().backward()
            pgrads_ref = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
            self.assertTrue(torch.isfinite(s_ref.grad).all())
            self.assertTrue(
                torch.equal(s_ref.grad[:, :, 1:2], torch.zeros_like(s_ref.grad[:, :, 1:2]))
            )
            self.assertGreater(s_ref.grad[:, :, 0:1].abs().sum().item(), 0.0)

            for fill_val in (1e6, -1e6, float("nan")):
                model.zero_grad()
                s_pert_raw = salt_base.clone()
                s_pert_raw[:, :, 1] = fill_val
                z_pert = inputs["z"].clone().requires_grad_(True)
                s_pert = s_pert_raw.clone().requires_grad_(True)
                out_pert = model(
                    z_pert, inputs["slp"], inputs["olr"], None, inputs["soi"],
                    inputs["scale"], inputs["wind"], inputs["days"], s_pert,
                )
                info_pert = model.inspect_attention(
                    inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                    inputs["scale"], inputs["wind"], inputs["days"], s_pert_raw,
                )
                self.assertTrue(torch.equal(out_ref, out_pert), msg=f"{variant} fill={fill_val}")
                self.assertTrue(
                    torch.equal(info_ref["weights"], info_pert["weights"]),
                    msg=f"{variant} attn fill={fill_val}",
                )
                out_pert.sum().backward()
                self.assertTrue(torch.isfinite(s_pert.grad).all())
                self.assertTrue(
                    torch.equal(s_pert.grad[:, :, 1:2], torch.zeros_like(s_pert.grad[:, :, 1:2]))
                )
                self.assertTrue(torch.equal(s_pert.grad[:, :, 0:1], s_ref.grad[:, :, 0:1]))
                self.assertTrue(torch.equal(z_pert.grad, z_ref.grad))
                for n, p in model.named_parameters():
                    self.assertTrue(torch.equal(pgrads_ref[n], p.grad))

            # Surface channel 0 still drives the output.
            s_ch0 = salt_base.clone()
            s_ch0[:, :, 0] += 2.0
            out_ch0 = model(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], inputs["wind"], inputs["days"], s_ch0,
            )
            self.assertFalse(torch.equal(out_ref, out_ch0))

        for variant in ("salt_depth", "both"):
            model = PhysicalAdapter(variant, init_seed=63)
            _perturb_out_proj(model, seed=607)
            s_req = salt_base.clone().requires_grad_(True)
            out_base = model(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], inputs["wind"], inputs["days"], s_req,
            )
            out_base.sum().backward()
            self.assertTrue(torch.isfinite(s_req.grad[:, :, 1:2]).all())
            self.assertGreater(s_req.grad[:, :, 1:2].abs().sum().item(), 0.0)

            s_mod = salt_base.clone()
            s_mod[:, :, 1] += 2.0
            out_mod = model(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], inputs["wind"], inputs["days"], s_mod,
            )
            self.assertFalse(torch.equal(out_base, out_mod))

    def test_step_one_nonzero_finite_gradients_all_variants(self) -> None:
        days = torch.tensor([[28, 29, 30], [31, 28, 29]], dtype=torch.long)
        inputs = _make_physical_inputs(batch_size=2, seed=71, days=days)
        target_gen = torch.Generator()
        target_gen.manual_seed(72)
        target = inputs["z"] + 0.5 * torch.randn(inputs["z"].shape, generator=target_gen)
        day_idx = torch.arange(WIND_MAX_DAYS).view(1, 1, WIND_MAX_DAYS)
        valid_mask = day_idx < days.unsqueeze(-1)

        for variant in PHYSICAL_VARIANTS:
            model = PhysicalAdapter(variant, init_seed=29)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

            # Step 0 opens zero-initialized base.out_proj.
            optimizer.zero_grad()
            out0 = model(
                inputs["z"], inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], inputs["wind"], days, inputs["salt"],
            )
            F.mse_loss(out0, target).backward()
            optimizer.step()

            # Step 1 must deliver finite non-zero gradients to all parameters and active inputs.
            optimizer.zero_grad()
            z_req = inputs["z"].clone().requires_grad_(True)
            w_req = inputs["wind"].clone().requires_grad_(True)
            s_req = inputs["salt"].clone().requires_grad_(True)
            out1 = model(
                z_req, inputs["slp"], inputs["olr"], None, inputs["soi"],
                inputs["scale"], w_req, days, s_req,
            )
            F.mse_loss(out1, target).backward()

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

            self.assertIsNotNone(z_req.grad)
            self.assertTrue(torch.isfinite(z_req.grad).all())
            self.assertGreater(z_req.grad.abs().sum().item(), 0.0)

            if variant in WIND_VARIANTS:
                self.assertIsNotNone(w_req.grad)
                self.assertTrue(torch.isfinite(w_req.grad).all())
                self.assertGreater(w_req.grad[valid_mask].abs().sum().item(), 0.0)
                self.assertTrue(
                    torch.equal(
                        w_req.grad[~valid_mask],
                        torch.zeros_like(w_req.grad[~valid_mask]),
                    )
                )

            if variant in SALT_VARIANTS:
                self.assertIsNotNone(s_req.grad)
                self.assertTrue(torch.isfinite(s_req.grad).all())
                self.assertGreater(s_req.grad[:, :, 0:1].abs().sum().item(), 0.0)
                if variant in ("salt_surface", "both_surface"):
                    self.assertTrue(
                        torch.equal(
                            s_req.grad[:, :, 1:2],
                            torch.zeros_like(s_req.grad[:, :, 1:2]),
                        )
                    )
                else:
                    self.assertGreater(s_req.grad[:, :, 1:2].abs().sum().item(), 0.0)

    def test_inspect_attention_and_float64_support(self) -> None:
        inputs = _make_physical_inputs(batch_size=3, seed=81)

        for variant in PHYSICAL_VARIANTS:
            model = PhysicalAdapter(variant, init_seed=31)
            _perturb_out_proj(model, seed=808)

            before_dict = set(model.__dict__.keys())
            before_bufs = {name for name, _ in model.named_buffers()}
            before_mods = {name for name, _ in model.named_modules()}
            before_base_dict = set(model.base.__dict__.keys())
            before_base_bufs = {name for name, _ in model.base.named_buffers()}
            before_base_mods = {name for name, _ in model.base.named_modules()}

            info = model.inspect_attention(
                inputs["z"], inputs["slp"], inputs["olr"], inputs["olr5"], inputs["soi"],
                inputs["scale"], inputs["wind"], inputs["days"], inputs["salt"],
            )
            expected_names = EXPECTED_TOKEN_NAMES[variant]
            self.assertEqual(info["token_names"], expected_names)
            self.assertEqual(info["token_names"][-1], "null")
            if variant.startswith("both"):
                self.assertLess(
                    expected_names.index("wind"), expected_names.index("salt")
                )

            weights = info["weights"]
            self.assertFalse(weights.requires_grad)
            self.assertIsNone(weights.grad_fn)
            self.assertEqual(tuple(weights.shape), (3, 3, len(expected_names)))
            self.assertTrue(torch.all(weights >= 0.0))
            self.assertTrue(
                torch.allclose(weights.sum(dim=-1), torch.ones(3, 3), atol=1e-6, rtol=1e-6)
            )
            self.assertEqual(model.base.token_names, ("slp", "olr", "soi", "null"))
            self.assertEqual(set(model.__dict__.keys()), before_dict)
            self.assertEqual({name for name, _ in model.named_buffers()}, before_bufs)
            self.assertEqual({name for name, _ in model.named_modules()}, before_mods)
            self.assertEqual(set(model.base.__dict__.keys()), before_base_dict)
            self.assertEqual({name for name, _ in model.base.named_buffers()}, before_base_bufs)
            self.assertEqual({name for name, _ in model.base.named_modules()}, before_base_mods)

        # float64 forward and backward with days kept as torch.long.
        days = torch.tensor([[28, 29, 30], [31, 28, 29]], dtype=torch.long)
        inputs64 = _make_physical_inputs(batch_size=2, seed=82, dtype=torch.float64, days=days)
        model64 = PhysicalAdapter("both", init_seed=31).to(dtype=torch.float64)
        _perturb_out_proj(model64, seed=809)

        z64 = inputs64["z"].clone().requires_grad_(True)
        w64 = inputs64["wind"].clone().requires_grad_(True)
        s64 = inputs64["salt"].clone().requires_grad_(True)
        out64 = model64(
            z64, inputs64["slp"], inputs64["olr"], None, inputs64["soi"],
            inputs64["scale"], w64, days, s64,
        )
        self.assertEqual(out64.dtype, torch.float64)
        self.assertTrue(torch.isfinite(out64).all())
        (out64 ** 2).sum().backward()

        day_idx = torch.arange(WIND_MAX_DAYS).view(1, 1, WIND_MAX_DAYS)
        pad_mask = day_idx >= days.unsqueeze(-1)
        for grad in (z64.grad, w64.grad, s64.grad):
            self.assertIsNotNone(grad)
            self.assertEqual(grad.dtype, torch.float64)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0.0)
        self.assertTrue(torch.equal(w64.grad[pad_mask], torch.zeros_like(w64.grad[pad_mask])))

        info64 = model64.inspect_attention(
            inputs64["z"], inputs64["slp"], inputs64["olr"], None, inputs64["soi"],
            inputs64["scale"], inputs64["wind"], days, inputs64["salt"],
        )
        self.assertEqual(info64["weights"].dtype, torch.float64)
        self.assertTrue(
            torch.allclose(
                info64["weights"].sum(dim=-1),
                torch.ones(2, 3, dtype=torch.float64),
                atol=1e-12,
                rtol=1e-12,
            )
        )


if __name__ == "__main__":
    unittest.main()
