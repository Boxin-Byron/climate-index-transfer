"""Unit tests for the factorial seasonal forecaster (synthetic tensors only)."""
from pathlib import Path
import sys
from typing import Optional
import unittest

import torch
from torch import nn
import torch.nn.functional as F

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from models.factorial import (
    FNOBlock,
    SPATIAL_ENCODERS,
    SeasonalForecaster,
    SpectralConv2d,
    TEMPORAL_MODULES,
    VALID_MONTHS,
    count_parameters,
)


MAX_REAL_PARAMS = 100_000


def _grad_is_finite_and_nonzero(grad: Optional[torch.Tensor]) -> bool:
    if grad is None:
        return False
    if grad.is_complex():
        finite = bool(torch.isfinite(grad.real).all() and torch.isfinite(grad.imag).all())
    else:
        finite = bool(torch.isfinite(grad).all())
    return finite and float(grad.abs().max().item()) > 0.0


class TestSeasonalForecaster(unittest.TestCase):
    def test_forward_shapes_and_finiteness(self) -> None:
        torch.manual_seed(0)
        for spatial in SPATIAL_ENCODERS:
            for temporal in TEMPORAL_MODULES:
                for months in VALID_MONTHS:
                    model = SeasonalForecaster(spatial=spatial, temporal=temporal, months=months)
                    model.eval()
                    for batch_size in (1, 2):
                        with self.subTest(
                            spatial=spatial,
                            temporal=temporal,
                            months=months,
                            batch_size=batch_size,
                        ):
                            x = torch.randn(batch_size, months, 2, 24, 72)
                            with torch.no_grad():
                                out = model(x)
                            self.assertEqual(out.ndim, 1)
                            self.assertEqual(tuple(out.shape), (batch_size,))
                            self.assertEqual(out.dtype, torch.float32)
                            self.assertTrue(torch.isfinite(out).all())

    def test_shared_monthly_encoder_independence(self) -> None:
        torch.manual_seed(1)
        for spatial in SPATIAL_ENCODERS:
            with self.subTest(spatial=spatial):
                model = SeasonalForecaster(spatial=spatial, temporal="lstm", months=3)
                model.eval()
                x = torch.randn(2, 3, 2, 24, 72)
                with torch.no_grad():
                    batched = model.encoder(x.reshape(6, 2, 24, 72)).reshape(2, 3, 32)
                    per_month = torch.stack(
                        [model.encoder(x[:, t]) for t in range(3)],
                        dim=1,
                    )
                    self.assertTrue(torch.allclose(batched, per_month, atol=1e-5))

                    x_mod = x.clone()
                    x_mod[:, 0] = x_mod[:, 0] + 5.0
                    mod_features = model.encoder(x_mod.reshape(6, 2, 24, 72)).reshape(2, 3, 32)
                    self.assertTrue(torch.allclose(batched[:, 1:], mod_features[:, 1:], atol=1e-6))
                    self.assertFalse(torch.allclose(batched[:, 0], mod_features[:, 0], atol=1e-5))

    def test_gradient_flow_all_combinations(self) -> None:
        target = torch.tensor([1.5, 0.5], dtype=torch.float32)
        for spatial in SPATIAL_ENCODERS:
            for temporal in TEMPORAL_MODULES:
                for months in VALID_MONTHS:
                    with self.subTest(spatial=spatial, temporal=temporal, months=months):
                        torch.manual_seed(10 + months)
                        model = SeasonalForecaster(
                            spatial=spatial,
                            temporal=temporal,
                            months=months,
                        )
                        model.train()
                        x = torch.randn(2, months, 2, 24, 72)
                        pred = model(x)
                        loss = F.mse_loss(pred, target)
                        loss.backward()

                        for name, param in model.named_parameters():
                            self.assertTrue(
                                _grad_is_finite_and_nonzero(param.grad),
                                f"Missing/nonfinite/zero gradient for {name} "
                                f"in ({spatial}, {temporal}, months={months})",
                            )

                        self.assertTrue(_grad_is_finite_and_nonzero(model.head.weight.grad))
                        self.assertTrue(_grad_is_finite_and_nonzero(model.head.bias.grad))

                        if spatial == "unet":
                            for part_name in (
                                "enc1",
                                "down1",
                                "down2",
                                "bottleneck",
                                "up1",
                                "fuse1",
                                "up2",
                                "fuse2",
                            ):
                                part = getattr(model.encoder, part_name)
                                for sub_name, param in part.named_parameters():
                                    self.assertTrue(
                                        _grad_is_finite_and_nonzero(param.grad),
                                        f"U-Net {part_name}.{sub_name} lacked valid gradient",
                                    )

                        if spatial == "fno":
                            for idx, block in enumerate(model.encoder.blocks):
                                self.assertIsInstance(block, FNOBlock)
                                for w_name in ("weight_pos", "weight_neg"):
                                    grad = getattr(block.spectral, w_name).grad
                                    self.assertIsNotNone(grad)
                                    self.assertTrue(grad.is_complex())
                                    self.assertTrue(torch.isfinite(grad.real).all())
                                    self.assertTrue(torch.isfinite(grad.imag).all())
                                    self.assertGreater(
                                        float(grad.real.abs().max().item()),
                                        0.0,
                                        f"FNO block {idx} {w_name} real grad is zero",
                                    )
                                    self.assertGreater(
                                        float(grad.imag.abs().max().item()),
                                        0.0,
                                        f"FNO block {idx} {w_name} imag grad is zero",
                                    )
                                for b_name, param in block.bypass.named_parameters():
                                    self.assertTrue(
                                        _grad_is_finite_and_nonzero(param.grad),
                                        f"FNO block {idx} bypass.{b_name} lacked valid gradient",
                                    )

                        if temporal == "transformer":
                            pos_grad = model.temporal_module.pos_embedding.grad
                            self.assertIsNotNone(pos_grad)
                            self.assertEqual(tuple(pos_grad.shape), (1, months, 32))
                            for step in range(months):
                                self.assertGreater(
                                    float(pos_grad[0, step].abs().max().item()),
                                    0.0,
                                    f"Transformer pos_embedding step {step} had zero grad",
                                )

    def test_temporal_order_sensitivity(self) -> None:
        for spatial in SPATIAL_ENCODERS:
            for temporal in TEMPORAL_MODULES:
                for months in VALID_MONTHS:
                    with self.subTest(spatial=spatial, temporal=temporal, months=months):
                        torch.manual_seed(100 + months)
                        model = SeasonalForecaster(
                            spatial=spatial,
                            temporal=temporal,
                            months=months,
                        )
                        model.eval()
                        trend = torch.linspace(-1.0, 1.0, steps=months).view(1, months, 1, 1, 1)
                        x = torch.randn(2, months, 2, 24, 72) + trend
                        x_flipped = x.flip(dims=[1])
                        with torch.no_grad():
                            y_orig = model(x)
                            y_flip = model(x_flipped)
                        diff = float((y_orig - y_flip).abs().max().item())
                        self.assertGreater(diff, 1e-5)

        for months in VALID_MONTHS:
            model = SeasonalForecaster("cnn", "transformer", months=months)
            pe = model.temporal_module.pos_embedding.detach()[0]
            self.assertEqual(tuple(pe.shape), (months, 32))
            self.assertGreater(float(pe.abs().max().item()), 0.0)
            for i in range(months):
                for j in range(i + 1, months):
                    self.assertGreater(float((pe[i] - pe[j]).abs().max().item()), 1e-4)

    def test_spatial_position_preservation(self) -> None:
        for spatial in SPATIAL_ENCODERS:
            for temporal in TEMPORAL_MODULES:
                with self.subTest(spatial=spatial, temporal=temporal):
                    torch.manual_seed(200)
                    model = SeasonalForecaster(spatial=spatial, temporal=temporal, months=3)
                    model.eval()

                    # Test A: stride-4 circular longitude roll (global average pooling would be invariant).
                    x = torch.zeros(2, 3, 2, 24, 72)
                    x[:, :, :, 8:16, 20:32] = torch.randn(2, 3, 2, 8, 12) * 2.0
                    x_roll_lon = torch.roll(x, shifts=4, dims=-1)
                    with torch.no_grad():
                        emb_orig = model.encoder(x.reshape(6, 2, 24, 72))
                        emb_roll = model.encoder(x_roll_lon.reshape(6, 2, 24, 72))
                        y_orig = model(x)
                        y_roll = model(x_roll_lon)
                    self.assertGreater(float((emb_orig - emb_roll).abs().max().item()), 1e-4)
                    self.assertGreater(float((y_orig - y_roll).abs().max().item()), 1e-5)

                    # Test B: relocating an identical localized anomaly across lat/lon.
                    patch = torch.randn(2, 3, 2, 4, 4) * 2.0
                    x_loc_a = torch.zeros(2, 3, 2, 24, 72)
                    x_loc_b = torch.zeros(2, 3, 2, 24, 72)
                    x_loc_a[:, :, :, 4:8, 12:16] = patch
                    x_loc_b[:, :, :, 16:20, 52:56] = patch
                    with torch.no_grad():
                        emb_a = model.encoder(x_loc_a.reshape(6, 2, 24, 72))
                        emb_b = model.encoder(x_loc_b.reshape(6, 2, 24, 72))
                        y_a = model(x_loc_a)
                        y_b = model(x_loc_b)
                    self.assertGreater(float((emb_a - emb_b).abs().max().item()), 1e-4)
                    self.assertGreater(float((y_a - y_b).abs().max().item()), 1e-5)

    def test_fno_specific_properties(self) -> None:
        torch.manual_seed(300)
        model = SeasonalForecaster("fno", "lstm", months=3)
        model.eval()

        complex_params = [p for p in model.encoder.parameters() if p.is_complex()]
        self.assertGreater(len(complex_params), 0)

        for block in model.encoder.blocks:
            self.assertIsInstance(block, FNOBlock)
            spec = block.spectral
            self.assertIsInstance(spec, SpectralConv2d)
            self.assertTrue(spec.weight_pos.is_complex())
            self.assertTrue(spec.weight_neg.is_complex())
            self.assertEqual(spec.weight_pos.dtype, torch.cfloat)
            self.assertEqual(spec.weight_neg.dtype, torch.cfloat)
            self.assertIsNot(spec.weight_pos, spec.weight_neg)
            self.assertLessEqual(2 * spec.modes_lat, 24 + 2 * spec.lat_pad)
            self.assertLessEqual(spec.modes_lon, 72 // 2 + 1)

            self.assertIsInstance(block.bypass, nn.Conv2d)
            self.assertEqual(block.bypass.kernel_size, (1, 1))

        # Check both spectral and local linear branches actively contribute.
        sample = torch.randn(2, 10, 24, 72)
        block = model.encoder.blocks[0]
        with torch.no_grad():
            spec_only = block.spectral(sample)
            bypass_only = block.bypass(sample)
        self.assertGreater(float(spec_only.abs().max().item()), 1e-4)
        self.assertGreater(float(bypass_only.abs().max().item()), 1e-4)

        # Check longitude circular periodicity vs latitude non-periodicity in SpectralConv2d.
        spec_layer = SpectralConv2d(2, 4, modes_lat=6, modes_lon=8, lat_pad=4)
        grid = torch.randn(2, 2, 24, 72)
        with torch.no_grad():
            out_base = spec_layer(grid)
            out_lon_shift = spec_layer(torch.roll(grid, shifts=5, dims=-1))
            out_lat_shift = spec_layer(torch.roll(grid, shifts=5, dims=-2))
        self.assertTrue(
            torch.allclose(out_lon_shift, torch.roll(out_base, shifts=5, dims=-1), atol=1e-4),
            "SpectralConv2d should be circularly shift-equivariant in longitude",
        )
        lat_diff = float((out_lat_shift - torch.roll(out_base, shifts=5, dims=-2)).abs().max().item())
        self.assertGreater(
            lat_diff,
            1e-3,
            "SpectralConv2d should break circular wrap-around along non-periodic latitude",
        )

        # Overlapping latitude modes must raise ValueError.
        bad_spec = SpectralConv2d(2, 2, modes_lat=17, modes_lon=8, lat_pad=4)
        with self.assertRaises(ValueError):
            bad_spec(grid)

    def test_unet_architecture_and_skip_contribution(self) -> None:
        torch.manual_seed(400)
        model = SeasonalForecaster("unet", "lstm", months=3)
        model.eval()
        enc = model.encoder

        self.assertEqual(enc.down1.conv.stride, (2, 2))
        self.assertEqual(enc.down2.conv.stride, (2, 2))
        self.assertIsInstance(enc.up1, nn.ConvTranspose2d)
        self.assertIsInstance(enc.up2, nn.ConvTranspose2d)
        self.assertEqual(enc.fuse1.conv.in_channels, 32)
        self.assertEqual(enc.fuse2.conv.in_channels, 24)

        x = torch.randn(2, 2, 24, 72)
        with torch.no_grad():
            base = enc(x)

            # Verify skip1 slice (last 12 input channels of fuse2) affects output.
            orig_fuse2_w = enc.fuse2.conv.weight.detach().clone()
            enc.fuse2.conv.weight[:, 12:].zero_()
            no_skip1 = enc(x)
            enc.fuse2.conv.weight.copy_(orig_fuse2_w)
            self.assertGreater(float((base - no_skip1).abs().max().item()), 1e-4)

            # Verify upsampling branch (first 12 input channels of fuse2) affects output.
            enc.fuse2.conv.weight[:, :12].zero_()
            no_up = enc(x)
            enc.fuse2.conv.weight.copy_(orig_fuse2_w)
            self.assertGreater(float((base - no_up).abs().max().item()), 1e-4)

    def test_parameter_budget_and_shared_head(self) -> None:
        for spatial in SPATIAL_ENCODERS:
            for months in VALID_MONTHS:
                heads = {}
                for temporal in TEMPORAL_MODULES:
                    with self.subTest(spatial=spatial, temporal=temporal, months=months):
                        model = SeasonalForecaster(
                            spatial=spatial,
                            temporal=temporal,
                            months=months,
                        )
                        raw_params = sum(p.numel() for p in model.parameters())
                        real_params = sum(
                            p.numel() * (2 if p.is_complex() else 1)
                            for p in model.parameters()
                        )
                        self.assertEqual(raw_params, count_parameters(model, real_equivalent=False))
                        self.assertEqual(real_params, count_parameters(model, real_equivalent=True))
                        self.assertLessEqual(raw_params, MAX_REAL_PARAMS)
                        self.assertLessEqual(real_params, MAX_REAL_PARAMS)
                        if spatial == "fno":
                            self.assertGreater(real_params, raw_params)
                        else:
                            self.assertEqual(real_params, raw_params)

                        self.assertIsInstance(model.head, nn.Linear)
                        self.assertEqual(model.head.in_features, 32)
                        self.assertEqual(model.head.out_features, 1)
                        heads[temporal] = model.head

                self.assertEqual(heads["lstm"].weight.shape, heads["transformer"].weight.shape)
                self.assertEqual(heads["lstm"].bias.shape, heads["transformer"].bias.shape)

    def test_invalid_constructor_arguments(self) -> None:
        for bad_spatial in ("mlp", "resnet", "", None, 123):
            with self.subTest(bad_spatial=bad_spatial):
                with self.assertRaises(ValueError):
                    SeasonalForecaster(spatial=bad_spatial, temporal="lstm", months=3)

        for bad_temporal in ("mlp", "gru", "", None, 0):
            with self.subTest(bad_temporal=bad_temporal):
                with self.assertRaises(ValueError):
                    SeasonalForecaster(spatial="cnn", temporal=bad_temporal, months=3)

        for bad_months in (True, False, 0, -3, 1, 2, 4, 9, 24, 3.0, "3", None):
            with self.subTest(bad_months=bad_months):
                with self.assertRaises(ValueError):
                    SeasonalForecaster(spatial="cnn", temporal="lstm", months=bad_months)

    def test_invalid_forward_inputs(self) -> None:
        model = SeasonalForecaster("cnn", "lstm", months=3)
        model.eval()

        invalid_inputs = [
            None,
            [[[0.0]]],
            torch.randn(3, 2, 24, 72),
            torch.randn(1, 1, 3, 2, 24, 72),
            torch.randn(0, 3, 2, 24, 72),
            torch.randn(2, 6, 2, 24, 72),
            torch.randn(2, 12, 2, 24, 72),
            torch.randn(2, 3, 1, 24, 72),
            torch.randn(2, 3, 3, 24, 72),
            torch.randn(2, 3, 2, 20, 72),
            torch.randn(2, 3, 2, 24, 70),
            torch.zeros(2, 3, 2, 24, 72, dtype=torch.int64),
        ]
        for bad_x in invalid_inputs:
            with self.subTest(bad_x=type(bad_x).__name__ if not isinstance(bad_x, torch.Tensor) else (tuple(bad_x.shape), bad_x.dtype)):
                with self.assertRaises(ValueError):
                    model(bad_x)

        model_6 = SeasonalForecaster("fno", "transformer", months=6)
        with self.assertRaises(ValueError):
            model_6(torch.randn(2, 3, 2, 24, 72))


if __name__ == "__main__":
    unittest.main()
