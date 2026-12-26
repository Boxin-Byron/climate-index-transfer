"""Unit tests for ocean.models (synthetic inputs only, CPU PyTorch)."""

from __future__ import annotations

import math
import unittest

try:
    import torch
    import torch.nn as nn

    from ocean import models as ocean_models

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised when torch is absent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    ocean_models = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def _make_distinct_wet_mask(batch_size: int) -> torch.Tensor:
    """Create a synthetic mask with dry bands, dry columns, coastal 2x2 patches, SST-only, and T300-only cells."""
    wet = torch.ones((batch_size, 2, 24, 72), dtype=torch.bool)
    # Completely dry latitude band (both channels dry)
    wet[:, :, 0:4, :] = False
    # Completely dry longitude band (both channels dry)
    wet[:, :, :, 10:14] = False
    # Odd-boundary partially-wet coastal 2x2 patches (1 wet + 3 dry cells)
    wet[:, :, 4:6, 0:2] = False
    wet[:, :, 4, 0] = True
    wet[:, :, 20:22, 60:62] = False
    wet[:, :, 21, 61] = True
    # SST-only region (channel 0 wet, channel 1 dry)
    wet[:, 1, 6:10, 20:30] = False
    # T300-only region (channel 0 dry, channel 1 wet)
    wet[:, 0, 14:18, 40:50] = False
    return wet


def _make_synthetic_batch(
    batch_size: int = 2,
    months: int = 3,
    seed: int = 101,
    wet: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((batch_size, months, 2, 24, 72), generator=gen, dtype=torch.float32)
    month = torch.arange(batch_size, dtype=torch.int64) * 3 % 12
    if wet is None:
        wet = _make_distinct_wet_mask(batch_size)
    return x, month, wet


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed")
class TestOceanModels(unittest.TestCase):
    def test_shapes_and_api_validation(self) -> None:
        for name in ocean_models.VALID_MODELS:
            for months in (1, 3, 6, 12, 24):
                torch.manual_seed(7)
                model = ocean_models.build(name, months=months)
                model.eval()
                for batch_size in (1, 2):
                    x, month, wet = _make_synthetic_batch(batch_size=batch_size, months=months, seed=11)
                    with torch.no_grad():
                        out = model(x, month, wet)
                    self.assertEqual(tuple(out.shape), (batch_size, 22))
                    self.assertEqual(out.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(out).all().item())

        # Case-sensitive model names
        for bad_name in ("hu", "HU", "a", "b", "c", "s", "X", "", None):
            with self.assertRaises(ValueError):
                ocean_models.build(bad_name)  # type: ignore[arg-type]

        # Invalid months
        for bad_months in (0, -3, True, False, 3.0, "3"):
            with self.assertRaises(ValueError):
                ocean_models.build("A", months=bad_months)  # type: ignore[arg-type]

        # Input shape / dtype validation
        model_a = ocean_models.build("A", months=3)
        x, month, wet = _make_synthetic_batch(batch_size=2, months=3)
        with self.assertRaises(ValueError):
            model_a(x[:, :2], month, wet)  # wrong T
        with self.assertRaises(ValueError):
            model_a(x[:, :, :1], month, wet)  # wrong channel count
        with self.assertRaises(ValueError):
            model_a(x[:, :, :, :20, :], month, wet)  # wrong lat
        with self.assertRaises(ValueError):
            model_a(x[0], month, wet)  # wrong ndim
        with self.assertRaises(ValueError):
            model_a(x.to(torch.int32), month, wet)  # non-float x
        with self.assertRaises(ValueError):
            model_a(x, month[:1], wet)  # mismatched batch month
        with self.assertRaises(ValueError):
            model_a(x, month.to(torch.float32), wet)  # float month
        with self.assertRaises(ValueError):
            model_a(x, torch.tensor([True, False]), wet)  # bool month
        with self.assertRaises(ValueError):
            model_a(x, month, wet[:, :1])  # wrong wet channels
        with self.assertRaises(ValueError):
            model_a(x, month, wet[:1])  # mismatched wet batch
        with self.assertRaises(ValueError):
            model_a(x[:0], month[:0], wet[:0])  # empty batch (b=0)
        with self.assertRaises(ValueError):
            model_a(x, month, torch.zeros((2, 2, 24, 72), dtype=torch.complex64))  # complex wet

        # Non-contiguous x, int32 month, and uint8 / float32 (0/1) wet accepted identically across all models
        x_nc = x.permute(0, 1, 2, 4, 3).contiguous().permute(0, 1, 2, 4, 3)
        self.assertFalse(x_nc.is_contiguous())
        month_i32 = month.to(torch.int32)
        wet_u8 = wet.to(torch.uint8)
        wet_f32 = wet.to(torch.float32)

        for name in ocean_models.VALID_MODELS:
            torch.manual_seed(19)
            model = ocean_models.build(name, months=3)
            model.eval()
            with torch.no_grad():
                ref = model(x, month, wet)
                out_nc = model(x_nc, month, wet)
                out_i32 = model(x, month_i32, wet)
                out_u8 = model(x, month, wet_u8)
                out_f32 = model(x, month, wet_f32)
            self.assertTrue(torch.equal(ref, out_nc), f"{name} non-contiguous x mismatch")
            self.assertTrue(torch.equal(ref, out_i32), f"{name} int32 month mismatch")
            self.assertTrue(torch.equal(ref, out_u8), f"{name} uint8 wet mismatch")
            self.assertTrue(torch.equal(ref, out_f32), f"{name} float32 wet mismatch")

    def test_geoconv2d_boundary_conditions(self) -> None:
        conv = ocean_models.GeoConv2d(1, 1, kernel_size=3, bias=False)
        with torch.no_grad():
            conv.conv.weight.fill_(1.0)

        # Spike at lon=0 wraps circularly to lon=71
        x_lon = torch.zeros((1, 1, 24, 72), dtype=torch.float32)
        x_lon[0, 0, 12, 0] = 1.0
        y_lon = conv(x_lon)
        self.assertAlmostEqual(float(y_lon[0, 0, 12, 71]), 1.0, places=6)
        self.assertAlmostEqual(float(y_lon[0, 0, 12, 1]), 1.0, places=6)

        # Spike at lat=0 does NOT wrap to lat=23 (zero latitude padding)
        x_lat = torch.zeros((1, 1, 24, 72), dtype=torch.float32)
        x_lat[0, 0, 0, 36] = 1.0
        y_lat = conv(x_lat)
        self.assertAlmostEqual(float(y_lat[0, 0, 23, 36]), 0.0, places=6)
        self.assertAlmostEqual(float(y_lat[0, 0, 1, 36]), 1.0, places=6)

    def test_determinism_eval_and_train(self) -> None:
        x, month, wet = _make_synthetic_batch(batch_size=2, months=3, seed=23)
        for name in ocean_models.VALID_MODELS:
            torch.manual_seed(42)
            m1 = ocean_models.build(name, months=3)
            torch.manual_seed(42)
            m2 = ocean_models.build(name, months=3)

            for k in m1.state_dict():
                self.assertTrue(torch.equal(m1.state_dict()[k], m2.state_dict()[k]), f"{name}:{k}")

            m1.eval()
            m2.eval()
            with torch.no_grad():
                out1 = m1(x, month, wet)
                out2 = m2(x, month, wet)
            self.assertTrue(torch.equal(out1, out2), f"{name} eval mismatch")

            m1.train()
            m2.train()
            torch.manual_seed(999)
            t1 = m1(x, month, wet)
            t1.pow(2).mean().backward()

            torch.manual_seed(999)
            t2 = m2(x, month, wet)
            t2.pow(2).mean().backward()

            self.assertTrue(torch.equal(t1, t2), f"{name} train output mismatch")
            for (n1, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
                self.assertIsNotNone(p1.grad, f"{name}:{n1}")
                self.assertIsNotNone(p2.grad, f"{name}:{n1}")
                self.assertTrue(torch.equal(p1.grad, p2.grad), f"{name}:{n1} grad mismatch")

    def test_all_dry_and_partial_dry_finite_gradients(self) -> None:
        for name in ocean_models.VALID_MODELS:
            torch.manual_seed(55)
            model = ocean_models.build(name, months=3)
            model.train()

            # Case 1: completely all-dry batch
            wet_zero = torch.zeros((2, 2, 24, 72), dtype=torch.bool)
            x0, month, _ = _make_synthetic_batch(batch_size=2, months=3, seed=56, wet=wet_zero)
            x0.requires_grad_(True)
            out0 = model(x0, month, wet_zero)
            self.assertTrue(torch.isfinite(out0).all().item(), f"{name} all-dry non-finite output")
            out0.pow(2).mean().backward()
            self.assertIsNotNone(x0.grad)
            self.assertTrue(torch.isfinite(x0.grad).all().item(), f"{name} all-dry non-finite x.grad")
            self.assertTrue(torch.equal(x0.grad, torch.zeros_like(x0.grad)), f"{name} all-dry nonzero x.grad")
            for pname, p in model.named_parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all().item(), f"{name} all-dry bad grad {pname}")

            # Case 2: mixed batch (sample 0 all-dry, sample 1 partial-dry with dry lat/lon/channel bands)
            model.zero_grad(set_to_none=True)
            wet_mix = _make_distinct_wet_mask(2)
            wet_mix[0] = False
            xm, month, _ = _make_synthetic_batch(batch_size=2, months=3, seed=57, wet=wet_mix)
            xm.requires_grad_(True)
            outm = model(xm, month, wet_mix)
            self.assertTrue(torch.isfinite(outm).all().item(), f"{name} mixed-dry non-finite output")
            outm.pow(2).mean().backward()
            self.assertIsNotNone(xm.grad)
            self.assertTrue(torch.isfinite(xm.grad).all().item(), f"{name} mixed-dry non-finite x.grad")
            dry_expanded = (~wet_mix)[:, None, :, :, :].expand_as(xm)
            self.assertTrue(
                torch.equal(xm.grad[dry_expanded], torch.zeros_like(xm.grad[dry_expanded])),
                f"{name} non-zero gradient on dry cells",
            )
            for pname, p in model.named_parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all().item(), f"{name} mixed-dry bad grad {pname}")

    def test_land_perturbation_invariance_and_separate_channel_masks(self) -> None:
        wet = _make_distinct_wet_mask(2)
        x_base, month, _ = _make_synthetic_batch(batch_size=2, months=3, seed=71, wet=wet)

        both_dry = (~wet[:, 0]) & (~wet[:, 1])
        sst_only = wet[:, 0] & (~wet[:, 1])
        t300_only = (~wet[:, 0]) & wet[:, 1]
        both_wet = wet[:, 0] & wet[:, 1]

        m_both_dry = both_dry[:, None, :, :].expand(-1, 3, -1, -1)
        m_sst_only = sst_only[:, None, :, :].expand(-1, 3, -1, -1)
        m_t300_only = t300_only[:, None, :, :].expand(-1, 3, -1, -1)
        m_both_wet = both_wet[:, None, :, :].expand(-1, 3, -1, -1)

        # Perturb all dry channel-positions: both_dry, dry T300 at sst_only, dry SST at t300_only
        x_dry_pert = x_base.clone()
        x_dry_pert[:, :, 0] = torch.where(m_both_dry, x_dry_pert[:, :, 0] + 1234.5, x_dry_pert[:, :, 0])
        x_dry_pert[:, :, 1] = torch.where(m_both_dry, x_dry_pert[:, :, 1] - 2345.6, x_dry_pert[:, :, 1])
        x_dry_pert[:, :, 1] = torch.where(m_sst_only, x_dry_pert[:, :, 1] + 3456.7, x_dry_pert[:, :, 1])
        x_dry_pert[:, :, 0] = torch.where(m_t300_only, x_dry_pert[:, :, 0] - 4567.8, x_dry_pert[:, :, 0])
        self.assertFalse(torch.equal(x_base, x_dry_pert))

        # Perturb wet cells to verify non-degeneracy
        x_wet_pert = x_base.clone()
        x_wet_pert[:, :, 0] = torch.where(m_both_wet, x_wet_pert[:, :, 0] + 0.5, x_wet_pert[:, :, 0])

        for name in ocean_models.VALID_MODELS:
            torch.manual_seed(73)
            model = ocean_models.build(name, months=3)
            model.eval()
            with torch.no_grad():
                y_base = model(x_base, month, wet)
                y_dry = model(x_dry_pert, month, wet)
                y_wet = model(x_wet_pert, month, wet)

            self.assertTrue(torch.equal(y_base, y_dry), f"{name} leaked dry perturbation")
            self.assertGreater(float((y_base - y_wet).abs().max()), 1e-5, f"{name} insensitive to wet input")

            # Check gradient strictly zero on every dry channel cell (including single-channel dry)
            x_req = x_base.clone().detach().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            model(x_req, month, wet).sum().backward()
            self.assertIsNotNone(x_req.grad)
            dry_mask = (~wet)[:, None, :, :, :].expand_as(x_req)
            self.assertTrue(
                torch.equal(x_req.grad[dry_mask], torch.zeros_like(x_req.grad[dry_mask])),
                f"{name} non-zero x.grad on dry channel mask",
            )

    def test_dry_cell_nan_safety(self) -> None:
        wet = _make_distinct_wet_mask(2)
        x_base, month, _ = _make_synthetic_batch(batch_size=2, months=3, seed=79, wet=wet)
        dry_mask = (~wet)[:, None, :, :, :].expand_as(x_base)
        x_nan = torch.where(dry_mask, torch.full_like(x_base, float("nan")), x_base)

        for name in ocean_models.VALID_MODELS:
            torch.manual_seed(81)
            model = ocean_models.build(name, months=3)
            model.eval()
            with torch.no_grad():
                y_clean = model(x_base, month, wet)
                y_nan = model(x_nan, month, wet)
            self.assertTrue(torch.isfinite(y_nan).all().item(), f"{name} non-finite output with dry NaN")
            self.assertTrue(torch.equal(y_clean, y_nan), f"{name} dry NaN altered forward output")

            x_req = x_nan.clone().detach().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            out = model(x_req, month, wet)
            out.pow(2).mean().backward()
            self.assertIsNotNone(x_req.grad)
            self.assertTrue(torch.isfinite(x_req.grad).all().item(), f"{name} non-finite x.grad with dry NaN")
            self.assertTrue(
                torch.equal(x_req.grad[dry_mask], torch.zeros_like(x_req.grad[dry_mask])),
                f"{name} non-zero x.grad on NaN dry cells",
            )
            for pname, p in model.named_parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all().item(), f"{name} bad grad {pname} with dry NaN")

    def test_hu_preserves_negative_coastal_tanh_through_pool1(self) -> None:
        torch.manual_seed(83)
        hu = ocean_models.build("Hu", months=3)
        hu.eval()
        with torch.no_grad():
            hu.conv1.conv.weight.fill_(0.05)
            hu.conv1.conv.bias.fill_(-1.0)
            hu.origin_month_embed.weight.zero_()

        # Coastal 2x2 patch at (0:2, 0:2): 1 wet cell at (0,0) + 3 dry cells; all-dry 2x2 patch at (0:2, 2:4)
        wet = torch.zeros((1, 2, 24, 72), dtype=torch.bool)
        wet[0, :, 0, 0] = True
        x = torch.zeros((1, 3, 2, 24, 72), dtype=torch.float32)
        x[0, :, :, 0, 0] = 1.0
        x.requires_grad_(True)
        month = torch.tensor([0], dtype=torch.int64)

        captured_p1: list[torch.Tensor] = []

        def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            captured_p1.append(inputs[0])

        handle = hu.conv2.register_forward_pre_hook(_hook)
        try:
            hu(x, month, wet)
        finally:
            handle.remove()

        self.assertEqual(len(captured_p1), 1)
        p1 = captured_p1[0]
        # 6 input channels * 1.0 * 0.05 + (-1.0) = -0.70 -> tanh(-0.70) < 0
        expected_val = math.tanh(-0.70)
        self.assertTrue(
            torch.allclose(p1[0, :, 0, 0], torch.full((48,), expected_val), atol=1e-5),
            "Hu pool1 failed to preserve negative coastal Tanh activation",
        )
        self.assertTrue(
            torch.equal(p1[0, :, 0, 1], torch.zeros(48)),
            "Hu pool1 did not zero all-dry 2x2 patch",
        )

        # Verify gradient flows back to the negative coastal wet cell and stays 0 on dry cells
        p1.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(float(x.grad[0, :, :, 0, 0].abs().sum()), 0.0)
        dry_mask = (~wet)[:, None, :, :, :].expand_as(x)
        self.assertTrue(torch.equal(x.grad[dry_mask], torch.zeros_like(x.grad[dry_mask])))

    def test_model_a_spectral_weights_and_gradients(self) -> None:
        torch.manual_seed(88)
        model_a = ocean_models.build("A", months=3)
        model_a.train()
        layers = model_a.branch2.layers
        self.assertEqual(len(layers), 2)

        x, month, wet = _make_synthetic_batch(batch_size=2, months=3, seed=89)
        out = model_a(x, month, wet)
        out.pow(2).mean().backward()

        for idx, layer in enumerate(layers):
            self.assertEqual(tuple(layer.w_pos.shape), (8, 8, 6, 8, 2))
            self.assertEqual(tuple(layer.w_neg.shape), (8, 8, 6, 8, 2))
            for attr in ("w_pos", "w_neg"):
                param = getattr(layer, attr)
                self.assertIsNotNone(param.grad, f"layer {idx} {attr} missing grad")
                self.assertTrue(torch.isfinite(param.grad).all().item(), f"layer {idx} {attr} non-finite grad")
                self.assertGreater(float(param.grad[..., 0].norm()), 0.0, f"layer {idx} {attr} real grad zero")
                self.assertGreater(float(param.grad[..., 1].norm()), 0.0, f"layer {idx} {attr} imag grad zero")

    def test_region_weights_normalization_and_static_property(self) -> None:
        for non_region in ("A", "C", "Hu"):
            m = ocean_models.build(non_region, months=3)
            self.assertFalse(hasattr(m, "region_weights"), f"{non_region} should not expose region_weights")

        wet = _make_distinct_wet_mask(2)
        wet_any = wet[:, 0] | wet[:, 1]
        x1, month, _ = _make_synthetic_batch(batch_size=2, months=3, seed=101, wet=wet)
        x2, _, _ = _make_synthetic_batch(batch_size=2, months=3, seed=202, wet=wet)

        torch.manual_seed(42)
        model_b = ocean_models.build("B", months=3)
        torch.manual_seed(42)
        model_s = ocean_models.build("S", months=3)
        model_b.eval()
        model_s.eval()

        for name, model in (("B", model_b), ("S", model_s)):
            self.assertTrue(hasattr(model, "region_weights"))
            with torch.no_grad():
                g1, w1 = model.region_weights(x1, month, wet)
            self.assertEqual(tuple(g1.shape), (2, 3, 8, 24, 72))
            self.assertEqual(tuple(w1.shape), (2, 3, 8, 24, 72))
            self.assertEqual(g1.dtype, torch.float32)
            self.assertEqual(w1.dtype, torch.float32)
            self.assertTrue(torch.isfinite(g1).all().item())
            self.assertTrue(torch.isfinite(w1).all().item())
            self.assertGreaterEqual(float(g1.min()), 0.0)
            self.assertGreaterEqual(float(w1.min()), 0.0)

            # Dry cells strictly zero
            dry_any = (~wet_any)[:, None, None, :, :].expand_as(g1)
            self.assertTrue(torch.equal(g1[dry_any], torch.zeros_like(g1[dry_any])), f"{name} gather dry nonzero")
            self.assertTrue(torch.equal(w1[dry_any], torch.zeros_like(w1[dry_any])), f"{name} write dry nonzero")

            # Gather sums to 1 over valid spatial cells
            g_sum = g1.sum(dim=(-2, -1))
            self.assertTrue(torch.allclose(g_sum, torch.ones_like(g_sum), atol=1e-5), f"{name} gather sum != 1")

            # Write sums to 1 over 8 groups at wet cells, 0 at dry cells
            w_sum = w1.sum(dim=2)
            expected_w_sum = wet_any[:, None, :, :].expand_as(w_sum).to(torch.float32)
            self.assertTrue(torch.allclose(w_sum, expected_w_sum, atol=1e-5), f"{name} write sum mismatch")

            # All-dry produces strictly 0 weights and finite values
            wet_zero = torch.zeros_like(wet)
            with torch.no_grad():
                g0, w0 = model.region_weights(x1, month, wet_zero)
            self.assertTrue(torch.equal(g0, torch.zeros_like(g0)), f"{name} all-dry gather != 0")
            self.assertTrue(torch.equal(w0, torch.zeros_like(w0)), f"{name} all-dry write != 0")

        # Dynamic B changes weights with x (but is invariant to dry perturbations);
        # Static S keeps weights strictly identical while forecast output changes
        dry_mask = (~wet)[:, None, :, :, :].expand_as(x1)
        x1_dry_pert = torch.where(dry_mask, x1 + 999.0, x1)
        with torch.no_grad():
            gb1, wb1 = model_b.region_weights(x1, month, wet)
            gb_dry, wb_dry = model_b.region_weights(x1_dry_pert, month, wet)
            gb2, wb2 = model_b.region_weights(x2, month, wet)
            gs1, ws1 = model_s.region_weights(x1, month, wet)
            gs2, ws2 = model_s.region_weights(x2, month, wet)
            ys1 = model_s(x1, month, wet)
            ys2 = model_s(x2, month, wet)

        self.assertTrue(torch.equal(gb1, gb_dry), "B gather leaked dry perturbation")
        self.assertTrue(torch.equal(wb1, wb_dry), "B write leaked dry perturbation")
        self.assertGreater(float((gb1 - gb2).abs().max()), 1e-5, "B gather did not adapt to x")
        self.assertGreater(float((wb1 - wb2).abs().max()), 1e-5, "B write did not adapt to x")
        self.assertTrue(torch.equal(gs1, gs2), "S gather must be strictly invariant to x")
        self.assertTrue(torch.equal(ws1, ws2), "S write must be strictly invariant to x")
        self.assertGreater(float((ys1 - ys2).abs().max()), 1e-5, "S forecast must still depend on x")

        # Verify cos(lat) area weighting in gather when logits are uniform
        wet_all = torch.ones((1, 2, 24, 72), dtype=torch.bool)
        x_one, m_one, _ = _make_synthetic_batch(batch_size=1, months=3, seed=250, wet=wet_all)
        expected_eq_over_60n = math.cos(math.radians(0.0)) / math.cos(math.radians(60.0))  # 2.0
        expected_eq_over_55s = math.cos(math.radians(0.0)) / math.cos(math.radians(-55.0))
        for name in ("B", "S"):
            torch.manual_seed(251)
            m = ocean_models.build(name, months=3)
            m.eval()
            with torch.no_grad():
                m.branch2.logit_conv2.weight.zero_()
                m.branch2.logit_conv2.bias.zero_()
                g_unif, _ = m.region_weights(x_one, m_one, wet_all)
            ratio_60n = g_unif[:, :, :, 11, 0] / g_unif[:, :, :, 23, 0]
            ratio_55s = g_unif[:, :, :, 11, 0] / g_unif[:, :, :, 0, 0]
            self.assertTrue(
                torch.allclose(ratio_60n, torch.full_like(ratio_60n, expected_eq_over_60n), atol=1e-5),
                f"{name} cos(0)/cos(60) area ratio mismatch",
            )
            self.assertTrue(
                torch.allclose(ratio_55s, torch.full_like(ratio_55s, expected_eq_over_55s), atol=1e-5),
                f"{name} cos(0)/cos(-55) area ratio mismatch",
            )

    def test_token_count_identical_common_init_param_balance_and_hu_structure(self) -> None:
        # 1. Verify exact 432 * T spacetime tokens enter cross-attention for T in (3, 6, 12, 24)
        for months in (3, 6, 12, 24):
            x, month, wet = _make_synthetic_batch(batch_size=1, months=months, seed=300 + months)
            for name in ("A", "B", "C", "S"):
                torch.manual_seed(10)
                model = ocean_models.build(name, months=months)
                model.eval()
                seen: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

                def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                    seen.append((tuple(inputs[1].shape), tuple(inputs[2].shape)))

                handle = model.cross_attn.register_forward_pre_hook(_hook)
                try:
                    with torch.no_grad():
                        model(x, month, wet)
                finally:
                    handle.remove()

                self.assertEqual(len(seen), 1)
                mem_shape, mask_shape = seen[0]
                self.assertEqual(mem_shape, (1, 432 * months, 80), f"{name} T={months}")
                self.assertEqual(mask_shape, (1, 432 * months), f"{name} T={months}")

        # 2. Verify bit-for-bit identical common initial parameters across A, B, C, S
        built = {}
        for name in ("A", "B", "C", "S"):
            torch.manual_seed(1234)
            built[name] = ocean_models.build(name, months=3)

        common_a = {k: v for k, v in built["A"].named_parameters() if not k.startswith("branch2.")}
        self.assertGreater(len(common_a), 20)
        for name in ("B", "C", "S"):
            common_other = {k: v for k, v in built[name].named_parameters() if not k.startswith("branch2.")}
            self.assertEqual(set(common_a.keys()), set(common_other.keys()))
            for key in common_a:
                self.assertTrue(
                    torch.equal(common_a[key], common_other[key]),
                    f"Common init mismatch for {name}:{key}",
                )

        # 3. Verify tight parameter count balance across A, B, C, S and Hu
        counts = {name: sum(p.numel() for p in built[name].parameters()) for name in ("A", "B", "C", "S")}
        max_c = max(counts.values())
        min_c = min(counts.values())
        self.assertLessEqual((max_c - min_c) / max_c, 0.02, f"A/B/C/S param imbalance: {counts}")

        # 4. Verify Hu architectural contract: 7 Conv2d, 3 MaxPool2d, 0 BatchNorm, Tanh, Dropout
        hu = ocean_models.build("Hu", months=3)
        hu_params = sum(p.numel() for p in hu.parameters())
        self.assertGreaterEqual(hu_params, 250_000)
        self.assertLessEqual(hu_params, 330_000)

        modules = list(hu.modules())
        num_convs = sum(isinstance(m, nn.Conv2d) for m in modules)
        num_pools = sum(isinstance(m, nn.MaxPool2d) for m in modules)
        num_bn = sum(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in modules)
        num_tanh = sum(isinstance(m, nn.Tanh) for m in modules)
        num_drop = sum(isinstance(m, nn.Dropout) for m in modules)

        self.assertEqual(num_convs, 7)
        self.assertEqual(num_pools, 3)
        self.assertEqual(num_bn, 0)
        self.assertGreaterEqual(num_tanh, 1)
        self.assertGreaterEqual(num_drop, 1)

    def test_temporal_phase_and_frame_order(self) -> None:
        x, _, wet = _make_synthetic_batch(batch_size=2, months=3, seed=401)
        m_jan = torch.tensor([0, 0], dtype=torch.int64)
        m_jul = torch.tensor([6, 6], dtype=torch.int64)
        m_wrap_pos = m_jan + 12
        m_wrap_neg = m_jan - 12
        x_rev = x.flip(1).contiguous()

        for name in ocean_models.VALID_MODELS:
            torch.manual_seed(402)
            model = ocean_models.build(name, months=3)
            model.eval()
            with torch.no_grad():
                y_jan = model(x, m_jan, wet)
                y_jul = model(x, m_jul, wet)
                y_pos = model(x, m_wrap_pos, wet)
                y_neg = model(x, m_wrap_neg, wet)
                y_rev = model(x_rev, m_jan, wet)

            self.assertGreater(float((y_jan - y_jul).abs().max()), 1e-5, f"{name} insensitive to month")
            self.assertTrue(torch.equal(y_jan, y_pos), f"{name} month + 12 wrap mismatch")
            self.assertTrue(torch.equal(y_jan, y_neg), f"{name} month - 12 wrap mismatch")
            self.assertGreater(float((y_jan - y_rev).abs().max()), 1e-5, f"{name} insensitive to frame order")

    def test_synthetic_backprop_and_optimizer_step(self) -> None:
        x, month, wet = _make_synthetic_batch(batch_size=2, months=3, seed=501)
        gen = torch.Generator().manual_seed(502)
        target = torch.randn((2, 22), generator=gen, dtype=torch.float32)
        valid = torch.ones((2, 22), dtype=torch.bool)
        valid[0, 18:] = False
        valid[1, :3] = False

        for name in ocean_models.VALID_MODELS:
            torch.manual_seed(503)
            model = ocean_models.build(name, months=3)
            model.train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

            before = [p.detach().clone() for p in model.parameters()]

            pred1 = model(x, month, wet)
            diff = (pred1 - target)[valid]
            loss = diff.pow(2).mean()
            self.assertTrue(torch.isfinite(loss).item(), f"{name} non-finite loss")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            total_grad_norm = 0.0
            for pname, p in model.named_parameters():
                self.assertIsNotNone(p.grad, f"{name} missing grad on {pname}")
                self.assertTrue(torch.isfinite(p.grad).all().item(), f"{name} non-finite grad on {pname}")
                total_grad_norm += float(p.grad.norm())
            self.assertGreater(total_grad_norm, 0.0, f"{name} zero total gradient norm")

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            changed = any(not torch.equal(b, p.detach()) for b, p in zip(before, model.parameters()))
            self.assertTrue(changed, f"{name} parameters did not update after AdamW step")

            pred2 = model(x, month, wet)
            self.assertTrue(torch.isfinite(pred2).all().item(), f"{name} non-finite output after step")


if __name__ == "__main__":
    unittest.main()
