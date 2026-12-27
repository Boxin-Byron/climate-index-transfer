"""Synthetic contracts for the matched D0–D3 memory model family."""

from __future__ import annotations

import math
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ocean_memory import models


def inputs(batch: int = 2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(304)
    x = torch.randn(batch, 3, 2, 24, 72, generator=gen)
    wet = torch.rand(batch, 2, 24, 72, generator=gen) > 0.25
    wet[:, :, 0:3] = False
    wet[:, 0, :, 8:12] = False
    wet[:, 1, :, 42:45] = False
    month = torch.arange(batch, dtype=torch.long) % 12
    return x, month, wet


def field_index(lat: int, lon: int) -> tuple[int, int]:
    return (lat + 55) // 5, lon // 5


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class TestMemoryModels(unittest.TestCase):
    def test_shapes_and_invalid_contract_inputs(self) -> None:
        x, month, wet = inputs()
        for name in models.VALID_MODELS:
            with self.subTest(name=name):
                model = models.build(name).eval()
                with torch.no_grad():
                    prediction = model(x, month, wet)
                self.assertEqual(prediction.shape, (2, 22))
                self.assertEqual(prediction.dtype, torch.float32)
                self.assertTrue(torch.isfinite(prediction).all())
                self.assertTrue(all(p.requires_grad for p in model.parameters()))
        with self.assertRaises(ValueError):
            models.build("B")
        with self.assertRaises(ValueError):
            models.build("D0", months=1)

        model = models.build("D0")
        invalid = (
            (x[:, :2], month, wet),
            (x[..., :71], month, wet),
            (x.double(), month, wet),
            (x[:0], month[:0], wet[:0]),
            (x, month[:, None], wet),
            (x, month.float(), wet),
            (x, month.int(), wet),
            (x, torch.tensor([-1, 11]), wet),
            (x, torch.tensor([0, 12]), wet),
            (x, month, wet[:, :1]),
            (x, month, wet.float()),
        )
        for args in invalid:
            with self.assertRaises(ValueError):
                model(*args)
        nonfinite = x.clone()
        nonfinite[wet[:, None].expand_as(x)] = float("nan")
        with self.assertRaises(ValueError):
            model(nonfinite, month, wet)
        with self.assertRaises(ValueError):
            models.set_transfer(model, "unknown")

    def test_variable_masks_and_all_dry(self) -> None:
        x, month, wet = inputs(3)
        wet[0] = False
        wet[1, 0] = False
        model = models.build("D3").eval()
        modified = torch.where(wet[:, None], x, float("nan"))
        with torch.no_grad():
            plain = model.forecast_components(x, month, wet)
            altered = model.forecast_components(modified, month, wet)
        for key in models.COMPONENTS:
            self.assertTrue(torch.equal(plain[key], altered[key]), key)
            self.assertTrue(torch.isfinite(plain[key]).all(), key)
        for key in ("linear_state", "spatial", "interaction"):
            self.assertTrue(torch.equal(plain[key][0], torch.zeros(22)), key)
        for name, feature in model.physical_features(modified, wet).items():
            self.assertEqual(float(feature[0]), 0.0, name)
        self.assertTrue(torch.equal(plain["interaction"][1], torch.zeros(22)))
        # Backpropagation cannot use a dry temperature even when it is nonzero.
        x.requires_grad_()
        model(x, month, wet).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(torch.count_nonzero(x.grad[~wet[:, None].expand_as(x)]).item(), 0)

    def test_uniform_fields_and_three_frame_history(self) -> None:
        model = models.build("D3")
        x = torch.empty(1, 3, 2, 24, 72)
        x[:, :, 0] = torch.tensor([1.0, 4.0, 3.0])[None, :, None, None]
        x[:, :, 1] = torch.tensor([2.0, 5.0, 8.0])[None, :, None, None]
        _, _, wet = inputs(1)
        features = model.physical_features(x, wet)
        expected = dict(S0=3.0, H=8.0, S0_trend=1.0, H_trend=3.0, S0_curvature=-4.0, H_curvature=0.0)
        for key, value in expected.items():
            self.assertAlmostEqual(float(features[key]), value, places=5)
        for key in models.SPATIAL_FEATURES + ("west_minus_east", "west_minus_east_trend", "west_minus_east_curvature"):
            self.assertAlmostEqual(float(features[key]), 0.0, places=5, msg=key)
        self.assertAlmostEqual(float(features["H_by_S0"]), 8.0 * math.tanh(3.0), places=5)
        self.assertAlmostEqual(float(features["H_trend_by_S0"]), 3.0 * math.tanh(3.0), places=5)

    def test_physical_area_and_inclusive_boundaries(self) -> None:
        x = torch.zeros(1, 3, 2, 24, 72)
        wet = torch.zeros(1, 2, 24, 72, dtype=torch.bool)

        def point(channel: int, lat: int, lon: int, value: float) -> None:
            i, j = field_index(lat, lon)
            x[0, :, channel, i, j] = value
            wet[0, channel, i, j] = True

        point(0, 0, 190, 0.0)
        point(0, 5, 240, 10.0)
        point(0, 0, 245, 1000.0)  # outside S0
        point(0, 10, 200, 0.0)
        point(0, 20, 200, 10.0)
        point(1, 0, 195, 2.0)
        point(1, 0, 200, -2.0)  # 160 W belongs to the eastern half
        point(1, 0, 285, 1000.0)  # outside H
        model = models.build("D3")
        features = model.physical_features(x, wet)
        s0_weight = math.cos(math.radians(5))
        s0 = 10.0 * s0_weight / (1.0 + s0_weight)
        north_weight = math.cos(math.radians(20))
        north = 10.0 * north_weight / (math.cos(math.radians(10)) + north_weight)
        self.assertAlmostEqual(float(features["S0"]), s0, places=5)
        self.assertAlmostEqual(float(features["sst_north_minus_S0"]), north - s0, places=5)
        self.assertAlmostEqual(float(features["H"]), 0.0, places=6)
        self.assertAlmostEqual(float(features["west_minus_east"]), 4.0, places=6)
        wet[:, 1, field_index(0, 200)[0], field_index(0, 200)[1]] = False
        features = model.physical_features(x, wet)
        self.assertAlmostEqual(float(features["H"]), 2.0, places=6)
        self.assertEqual(float(features["west_minus_east"]), 0.0)

    def test_spatial_contrasts_separate_equatorial_and_off_equatorial_fields(self) -> None:
        x = torch.zeros(1, 3, 2, 24, 72)
        wet = torch.ones(1, 2, 24, 72, dtype=torch.bool)

        def box(channel: int, south: int, north: int, west: int, east: int, value: float) -> None:
            i, j = field_index(south, west)
            i_end, j_end = field_index(north, east)
            x[:, :, channel, i:i_end + 1, j:j_end + 1] = value

        box(0, -5, 5, 120, 175, 1.0)
        box(0, -5, 5, 180, 225, 2.0)
        box(0, -5, 5, 230, 280, 4.0)
        box(1, -5, 5, 180, 225, 6.0)
        box(0, 10, 20, 120, 280, 7.0)
        box(0, -20, -10, 120, 280, -1.0)
        box(1, 10, 20, 120, 280, 5.0)
        box(1, -20, -10, 120, 280, 3.0)
        features = models.build("D1").physical_features(x, wet)
        s0 = 28 / 11
        h = 60 / 33
        expected = {
            "S0": s0, "H": h,
            "sst_west_minus_central": -1, "sst_east_minus_central": 2,
            "t300_central_minus_H": 6 - h,
            "sst_north_minus_S0": 7 - s0, "sst_south_minus_S0": -1 - s0,
            "t300_north_minus_H": 5 - h, "t300_south_minus_H": 3 - h,
        }
        for key, value in expected.items():
            self.assertAlmostEqual(float(features[key]), value, places=5, msg=key)

    def test_exact_shared_initialization_and_additive_switches(self) -> None:
        variants = {}
        final_rng = None
        for name in models.VALID_MODELS:
            torch.manual_seed(72)
            variants[name] = models.build(name).eval()
            rng = torch.random.get_rng_state()
            if final_rng is None:
                final_rng = rng
            self.assertTrue(torch.equal(final_rng, rng))

        common = variants["D0"].state_dict()
        for name, model in variants.items():
            for key, tensor in common.items():
                self.assertTrue(torch.equal(tensor, model.state_dict()[key]), f"{name}.{key}")
        for key, tensor in variants["D1"].spatial_head.state_dict().items():
            self.assertTrue(torch.equal(tensor, variants["D3"].spatial_head.state_dict()[key]))
        for key, tensor in variants["D2"].interaction_head.state_dict().items():
            self.assertTrue(torch.equal(tensor, variants["D3"].interaction_head.state_dict()[key]))

        x, month, wet = inputs()
        with torch.no_grad():
            parts = {n: model.forecast_components(x, month, wet) for n, model in variants.items()}
            for name, model in variants.items():
                self.assertEqual(tuple(parts[name]), models.COMPONENTS)
                p = parts[name]
                self.assertTrue(torch.equal(parts["D0"]["network"], p["network"]))
                self.assertTrue(torch.equal(parts["D0"]["linear_state"], p["linear_state"]))
                self.assertTrue(torch.equal(model(x, month, wet), sum(p.values())))
            for name in ("D0", "D2"):
                self.assertEqual(torch.count_nonzero(parts[name]["spatial"]).item(), 0)
                self.assertIsNone(variants[name].spatial_head)
            for name in ("D0", "D1"):
                self.assertEqual(torch.count_nonzero(parts[name]["interaction"]).item(), 0)
                self.assertIsNone(variants[name].interaction_head)
            self.assertTrue(torch.equal(parts["D1"]["spatial"], parts["D3"]["spatial"]))
            self.assertTrue(torch.equal(parts["D2"]["interaction"], parts["D3"]["interaction"]))
            self.assertGreater(torch.count_nonzero(parts["D3"]["spatial"]).item(), 0)
            self.assertGreater(torch.count_nonzero(parts["D3"]["interaction"]).item(), 0)
            for head in (variants["D3"].spatial_head, variants["D3"].interaction_head):
                head.weight.zero_()
                head.bias.zero_()
            self.assertTrue(torch.equal(variants["D0"](x, month, wet), variants["D3"](x, month, wet)))

        params = {n: sum(p.numel() for p in m.parameters()) for n, m in variants.items()}
        self.assertGreater(params["D1"], params["D0"])
        self.assertGreater(params["D2"], params["D0"])
        self.assertEqual(params["D3"], params["D1"] + params["D2"] - params["D0"])

    def test_state_modulation_is_continuous_and_direction_is_learned(self) -> None:
        model = models.build("D2").eval()
        with torch.no_grad():
            model.interaction_head.weight.zero_()
            model.interaction_head.bias.zero_()
            model.interaction_head.bias[models.INTERACTION_FEATURES.index("H_by_S0")] = 1.0
        x = torch.zeros(5, 3, 2, 24, 72)
        x[:, :, 0] = torch.tensor([-2.0, -0.001, 0.0, 0.001, 2.0])[:, None, None, None]
        x[:, :, 1] = 3.0
        month = torch.zeros(5, dtype=torch.long)
        wet = torch.ones(5, 2, 24, 72, dtype=torch.bool)
        with torch.no_grad():
            interaction = model.forecast_components(x, month, wet)["interaction"]
            expected = 3.0 * torch.tanh(torch.tensor([-2.0, -0.001, 0.0, 0.001, 2.0]))
            torch.testing.assert_close(interaction, expected[:, None].expand(-1, 22))
            self.assertTrue((interaction.abs() < 3).all())
            model.interaction_head.bias.mul_(-1)
            flipped = model.forecast_components(x, month, wet)["interaction"]
            self.assertTrue(torch.equal(flipped, -interaction))

    def test_calendar_center_and_cumulative_phase(self) -> None:
        calendar = models.build("D0").calendar
        origins = torch.arange(12)
        expected_targets = (origins[:, None] + torch.arange(2, 24)[None]) % 12
        self.assertTrue(torch.equal(calendar.target_months(origins), expected_targets))
        origin, target, accumulated = calendar.calendar_terms(origins)
        self.assertTrue(torch.equal(origin[11, 0], calendar.phase[11]))
        self.assertTrue(torch.equal(target[11, 0], calendar.phase[1]))
        self.assertTrue(torch.equal(target[11, -1], calendar.phase[10]))
        for i, lead in enumerate(range(2, 24)):
            manual = calendar.phase[(11 + torch.arange(1, lead + 1)) % 12].sum(dim=0) / 12
            torch.testing.assert_close(accumulated[11, i], manual, atol=1e-7, rtol=1e-5)
        condition = calendar(origins)
        self.assertEqual(condition.shape[:2], (12, 22))
        self.assertFalse(torch.allclose(condition[11, 0], condition[11, 12]))  # same target month
        self.assertFalse(torch.allclose(condition[11, 0], condition[0, 0]))   # same lead
        self.assertEqual(torch.unique(condition.reshape(264, -1), dim=0).shape[0], 264)

    def test_calendar_changes_context_gain_even_for_uniform_memory(self) -> None:
        readout = models.ForecastReadout().eval()
        with torch.no_grad():
            for parameter in readout.parameters():
                parameter.zero_()
            readout.key_value.weight[models.WIDTH, 0] = 1.0
            readout.context_out.weight[0, 0] = 1.0
            readout.context_gain.weight[0, 0] = 1.0
            readout.output.weight[0, 0] = 1.0
            condition = torch.zeros(1, 2, models.CONDITION_DIM)
            condition[0, :, 0] = torch.tensor([-1.0, 1.0])
            tokens = torch.zeros(1, 3, models.WIDTH)
            tokens[..., 0] = 2.0
            area = torch.tensor([[1.0, 2.0, 5.0]])
            forecast = readout(condition, tokens, area)
            expected = 2.0 * (1.0 + torch.tanh(condition[:, :, 0]))
            torch.testing.assert_close(forecast, expected)
            self.assertGreater(float(forecast[0, 1]), float(forecast[0, 0]))

    def test_encoder_geometry_and_region_masks(self) -> None:
        model = models.build("D0").eval()
        encoder = model.encoder
        conv = encoder.conv1.conv
        with torch.no_grad():
            conv.weight.zero_()
            conv.bias.zero_()
            conv.weight[0, 0, 1, 0] = 1.0  # left neighbor, wraps longitude
            conv.weight[1, 0, 0, 1] = 1.0  # previous latitude, does not wrap
            raw = torch.zeros(1, 6, 24, 72)
            raw[0, 0, 10, 71] = 2.0
            raw[0, 0, 23, 20] = 3.0
            convolved = encoder.conv1(raw)
            self.assertEqual(float(convolved[0, 0, 10, 0]), 2.0)
            self.assertEqual(float(convolved[0, 1, 0, 20]), 0.0)

            x = torch.zeros(2, 3, 2, 24, 72)
            wet = torch.zeros(2, 2, 24, 72, dtype=torch.bool)
            wet[0, :, 0, 0] = True  # one cell, two variables: area counted once
            wet[0, 0, -1, -1] = True
            tokens, area = encoder(x, torch.tensor([0, 11]), wet)
        self.assertEqual(tokens.shape, (2, 108, models.WIDTH))
        self.assertEqual(area.shape, (2, 108))
        self.assertAlmostEqual(float(area[0, 0]), math.cos(math.radians(55)), places=6)
        self.assertAlmostEqual(float(area[0, -1]), math.cos(math.radians(60)), places=6)
        self.assertEqual(torch.count_nonzero(area).item(), 2)
        self.assertEqual(torch.count_nonzero(tokens[area == 0]).item(), 0)
        self.assertTrue(torch.isfinite(tokens).all())
        self.assertFalse(torch.equal(encoder.region_coords[0, 0], encoder.region_coords[0, 1]))

    def test_batch32_gradients_and_transfer_freeze(self) -> None:
        torch.manual_seed(202)
        model = models.build("D3").train()
        x, month, wet = inputs(32)
        target = torch.randn(32, 22)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        self.assertEqual(model(x, month, wet).shape, target.shape)
        (model(x, month, wet) - target).square().mean().backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(torch.count_nonzero(p.grad).item(), 0, name)
        optimizer.step()

        frozen = {key: value.detach().clone() for key, value in model.encoder.state_dict().items()}
        before = model.linear_head.weight.detach().clone()
        rng = torch.random.get_rng_state()
        flags = {name: module.training for name, module in model.named_modules()}
        total = sum(p.numel() for p in model.parameters())
        models.set_transfer(model, "head")
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(flags, {name: module.training for name, module in model.named_modules()})
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertGreater(trainable, 0)
        self.assertLess(trainable, total)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.encoder.parameters()))

        optimizer.zero_grad(set_to_none=True)
        out1 = model(x, month, wet)
        out2 = model(x, month, wet)
        self.assertFalse(torch.equal(out1, out2))  # dropout remains active in head transfer
        (out1 - target).square().mean().backward()
        optimizer.step()
        for name, value in model.encoder.state_dict().items():
            self.assertTrue(torch.equal(value, frozen[name]), name)
        self.assertFalse(torch.equal(before, model.linear_head.weight))
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))

        model.eval()
        with torch.no_grad():
            head_eval = model(x[:2], month[:2], wet[:2])
            models.set_transfer(model, "full")
            full_eval = model(x[:2], month[:2], wet[:2])
        self.assertTrue(torch.equal(head_eval, full_eval))
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertTrue(all(not module.training for module in model.modules()))


if __name__ == "__main__":
    unittest.main()
