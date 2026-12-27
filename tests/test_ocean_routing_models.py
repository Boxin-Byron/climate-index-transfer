"""Synthetic equivalence and physical routing contracts for the E models."""

from __future__ import annotations

import math
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from ocean import models as ocean_models
    from ocean_memory.controls import HEAD_MODULE_NAMES
    from ocean_routing import models


def _inputs(batch: int = 2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = torch.Generator().manual_seed(89)
    x = torch.randn(batch, 3, 2, 24, 72, generator=rng)
    wet = torch.rand(batch, 2, 24, 72, generator=rng) > 0.25
    wet[:, :, :3] = False
    wet[:, 0, :, 30:36] = False
    wet[:, 1, :, 45:50] = False
    month = (torch.arange(batch) + 10) % 12
    return x, month, wet


def _cell(lat: int, lon: int) -> tuple[int, int]:
    return (lat + 55) // 5, lon // 5


def _patch(lat: int, lon: int) -> int:
    row, col = _cell(lat, lon)
    return (row // 2) * 36 + col // 2


def _reference_maps(cells: list[tuple[int, int]]) -> torch.Tensor:
    """Independent area sums over explicitly supplied cells and patch indices."""
    h_cells = [(lat, lon) for lat, lon in cells if -5 <= lat <= 5 and 120 <= lon <= 280]
    west = [(lat, lon) for lat, lon in h_cells if lon < 200]
    east = [(lat, lon) for lat, lon in h_cells if lon >= 200]
    central = [(lat, lon) for lat, lon in h_cells if 180 <= lon <= 225]

    def area(region: list[tuple[int, int]]) -> torch.Tensor:
        result = torch.zeros(432, dtype=torch.float64)
        total = sum(math.cos(math.radians(lat)) for lat, lon in region)
        for lat, lon in region:
            result[_patch(lat, lon)] += math.cos(math.radians(lat)) / total
        return result

    h = area(h_cells)
    tilt = area(west) - area(east) if west and east else torch.zeros_like(h)
    center = area(central) - h if central and h_cells else torch.zeros_like(h)
    maps = torch.stack((h, tilt, center))
    for g in maps:
        max_abs = g.abs().max()
        if max_abs > 0:
            g.div_(max_abs)
    return maps.float()


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class TestOceanRoutingModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.threads)

    def test_construction_contract_and_matched_initialization(self) -> None:
        torch.manual_seed(20)
        base = ocean_models.build("C", months=3)
        base_rng = torch.random.get_rng_state().clone()
        base_state = base.state_dict()
        base_params = dict(base.named_parameters())
        self.assertIs(type(models.build("C")), ocean_models.OceanForecastNet)
        self.assertEqual(models.build("C", months=1).months, 1)

        for name, width in (("E0", 1), ("E1", 6), ("E2", 10)):
            with self.subTest(name=name):
                torch.manual_seed(20)
                model = models.build(name)
                self.assertTrue(torch.equal(torch.random.get_rng_state(), base_rng))
                self.assertEqual(model.model_name, name)
                self.assertEqual(model.months, 3)
                self.assertEqual(model.cross_attn.W.shape, (4, 3, 6, width))
                self.assertEqual(model.cross_attn.W.count_nonzero().item(), 0)
                actual_params = dict(model.named_parameters())
                self.assertEqual(set(actual_params) - set(base_params), {"cross_attn.W"})
                self.assertEqual(
                    sum(p.numel() for p in model.parameters()),
                    sum(p.numel() for p in base.parameters()) + 72 * width,
                )
                for key, value in base_state.items():
                    self.assertTrue(torch.equal(value, model.state_dict()[key]), key)
                for key, value in base_params.items():
                    self.assertNotEqual(value.data_ptr(), actual_params[key].data_ptr(), key)
                self.assertTrue(all(p.requires_grad for p in actual_params.values()))

        for invalid in (1, 2, 4, 3.0, True):
            with self.assertRaises(ValueError):
                models.build("E2", months=invalid)
        with self.assertRaises(ValueError):
            models.build("B")

    def test_initial_prediction_and_neutral_match_c(self) -> None:
        x, month, wet = _inputs()
        torch.manual_seed(57)
        base = models.build("C").eval()
        with torch.no_grad():
            expected = base(x, month, wet)
        for name in ("E0", "E1", "E2"):
            with self.subTest(name=name):
                torch.manual_seed(57)
                model = models.build(name).eval()
                with torch.no_grad():
                    initial = model(x, month, wet)
                    bias = model.logit_bias(x, month, wet)
                    self.assertEqual(bias.shape, (2, 4, 22, 1296))
                    self.assertEqual(bias.count_nonzero().item(), 0)
                    torch.testing.assert_close(initial, expected, rtol=0, atol=1e-5)
                    model.cross_attn.W.normal_(0.0, 1.0)
                    self.assertFalse(torch.equal(model.logit_bias(x, month, wet), bias))
                    routed = model(x, month, wet)
                    self.assertFalse(torch.allclose(routed, expected, rtol=0, atol=1e-5))
                    neutral = model(x, month, wet, neutral=True)
                    self.assertTrue(torch.equal(neutral, expected))

                # The neutral switch preserves both dropout and the RNG stream.
                model.train()
                base.train()
                with torch.no_grad():
                    torch.manual_seed(101)
                    base_out = base(x, month, wet)
                    base_rng = torch.random.get_rng_state().clone()
                    torch.manual_seed(101)
                    neutral_out = model(x, month, wet, neutral=True)
                    self.assertTrue(torch.equal(neutral_out, base_out))
                    self.assertTrue(torch.equal(torch.random.get_rng_state(), base_rng))

    def test_input_shapes_and_channel_masks_follow_c(self) -> None:
        x, month, wet = _inputs()
        model = models.build("E2").eval()
        with torch.no_grad():
            model.cross_attn.W.normal_()
            reference = model(x, month, wet)
            reference_bias = model.logit_bias(x, month, wet)
            on_land = ~wet[:, None].expand_as(x)
            dirty = x.masked_fill(on_land, float("nan"))
            torch.testing.assert_close(
                model(dirty.double(), month.int() - 12, wet.float()), reference, rtol=0, atol=0
            )
            torch.testing.assert_close(
                model.logit_bias(dirty.double(), month + 12, wet.float()), reference_bias, rtol=0, atol=0
            )
            self.assertEqual(reference.shape, (2, 22))
            self.assertEqual(reference.dtype, torch.float32)
            self.assertTrue(torch.isfinite(reference).all())
            self.assertTrue(torch.isfinite(reference_bias).all())
            self.assertLessEqual(reference_bias.abs().max().item(), 4.5 / math.sqrt(3) + 1e-6)

        invalid = (
            (x[:, :2], month, wet),
            (x[..., :71], month, wet),
            (x.int(), month, wet),
            (x[:0], month[:0], wet[:0]),
            (x, month[:, None], wet),
            (x, month.float(), wet),
            (x, month.bool(), wet),
            (x, month, wet[:, :1]),
            (x, month, wet.to(torch.complex64)),
        )
        for args in invalid:
            with self.assertRaises(ValueError):
                model(*args)
            with self.assertRaises(ValueError):
                model.logit_bias(*args)

    def test_patch_maps_area_normalization_and_time_order(self) -> None:
        cells = [(-5, 120), (0, 125), (5, 180), (0, 195), (5, 200), (-5, 225), (0, 280), (15, 200)]
        wet = torch.zeros(1, 2, 24, 72, dtype=torch.bool)
        for lat, lon in cells:
            row, col = _cell(lat, lon)
            wet[:, 1, row, col] = True
        row, col = _cell(-5, 270)
        wet[:, 0, row, col] = True  # SST-only; must not enter any routing map.
        model = models.build("E0")
        x = torch.zeros(1, 3, 2, 24, 72)
        with torch.no_grad():
            for head in range(3):
                model.cross_attn.W[head, head, 0, 0] = 0.7
            bias = model.logit_bias(x, torch.tensor([11]), wet)
        maps = _reference_maps(cells)
        coefficient = (1.5 / math.sqrt(3.0)) * math.tanh(0.7)
        expected = maps[:, None, :].repeat(1, 22, 3) * coefficient
        torch.testing.assert_close(bias[0, :3], expected, rtol=1e-6, atol=2e-7)
        self.assertEqual(bias[0, 3].count_nonzero().item(), 0)
        patches = bias[0, :3, 0].reshape(3, 3, 432)
        for frame in (1, 2):
            self.assertTrue(torch.equal(patches[:, 0], patches[:, frame]))
        self.assertEqual(patches[:, :, _patch(-5, 270)].count_nonzero().item(), 0)
        self.assertEqual(patches[:, :, _patch(15, 200)].count_nonzero().item(), 0)
        self.assertLess(patches[1:, 0].sum(dim=-1).abs().max().item(), 1e-6)

    def test_cross_year_calendar_and_bounded_single_coefficient(self) -> None:
        x = torch.zeros(2, 3, 2, 24, 72)
        wet = torch.zeros(2, 2, 24, 72, dtype=torch.bool)
        row, col = _cell(0, 200)
        wet[:, 1, row, col] = True  # G0 at one patch is exactly 1.
        months = torch.tensor([10, 11])
        model = models.build("E0")
        weights = (0.3, -0.2, 0.5, 0.4, -0.6, 0.7)
        with torch.no_grad():
            model.cross_attn.W[2, 0, :, 0] = torch.tensor(weights)
            bias = model.logit_bias(x, months, wet)
        for b, month in enumerate(months.tolist()):
            for lead in range(2, 24):
                phase = (month + lead) % 12 * 2 * math.pi / 12
                origin = month * 2 * math.pi / 12
                terms = (
                    1,
                    (lead - 12.5) / 10.5,
                    math.sin(phase),
                    math.cos(phase),
                    math.sin(origin),
                    math.cos(origin),
                )
                expected = (1.5 / math.sqrt(3.0)) * math.tanh(sum(a * w for a, w in zip(terms, weights)))
                self.assertAlmostEqual(bias[b, 2, lead - 2, _patch(0, 200)].item(), expected, places=6)
        self.assertEqual(bias[:, (0, 1, 3)].count_nonzero().item(), 0)

    def test_state_and_trend_terms_in_degrees_c(self) -> None:
        wet = torch.zeros(1, 2, 24, 72, dtype=torch.bool)
        x = torch.zeros(1, 3, 2, 24, 72)
        histories = (
            (0, 200, (0.2, 0.5, 0.8)),
            (1, 130, (0.2, 0.5, 0.9)),
            (1, 180, (0.4, 0.1, 0.5)),
            (1, 260, (-0.5, 0.2, -0.1)),
        )
        for channel, lon, history in histories:
            row, col = _cell(0, lon)
            wet[0, channel, row, col] = True
            x[0, :, channel, row, col] = torch.tensor(history)
        h0, h2 = (0.2 + 0.4 - 0.5) / 3, (0.9 + 0.5 - 0.1) / 3
        t0, t2 = (0.2 + 0.4) / 2 + 0.5, (0.9 + 0.5) / 2 + 0.1
        c0, c2 = 0.4 - h0, 0.5 - h2
        u, v = math.tanh(0.8), math.tanh(h2)
        expected = [
            1.0,
            u,
            v,
            math.tanh(0.8 - 0.2),
            math.tanh(h2 - h0),
            u * v,
            math.tanh(t2),
            math.tanh(c2),
            math.tanh(t2 - t0),
            math.tanh(c2 - c0),
        ]
        for name, width in (("E0", 1), ("E1", 6), ("E2", 10)):
            model = models.build(name)
            torch.testing.assert_close(
                model.cross_attn._state(x, wet)[0], torch.tensor(expected[:width]), rtol=1e-6, atol=1e-7
            )
        with torch.no_grad():
            for j in range(10):
                model.cross_attn.W.zero_()
                model.cross_attn.W[1, 0, 0, j] = -0.4
                logits = model.logit_bias(x, torch.tensor([1]), wet)
                expected_bias = (1.5 / math.sqrt(3.0)) * math.tanh(-0.4 * expected[j])
                self.assertAlmostEqual(logits[0, 1, 0, _patch(0, 130)].item(), expected_bias, places=6)

    def test_missing_regions_zero_maps_and_drivers(self) -> None:
        # H missing, east missing, central missing, and two-channel all-dry.
        x = torch.ones(4, 3, 2, 24, 72)
        wet = torch.zeros(4, 2, 24, 72, dtype=torch.bool)
        for b, channel, lat, lon in ((0, 0, 0, 200), (1, 1, 0, 180), (2, 1, 0, 130), (2, 1, 0, 260)):
            row, col = _cell(lat, lon)
            wet[b, channel, row, col] = True
        model = models.build("E2").eval()
        with torch.no_grad():
            for head in range(3):
                model.cross_attn.W[head, head, 0, 0] = 2.0
            state = model.cross_attn._state(x.masked_fill(~wet[:, None], 0.0), wet)
            bias = model.logit_bias(x.masked_fill(~wet[:, None], float("inf")), torch.full((4,), 11), wet)
            self.assertEqual(bias[[0, 3]].count_nonzero().item(), 0)
            self.assertEqual(bias[1, 1:].count_nonzero().item(), 0)
            self.assertEqual(bias[2, 2:].count_nonzero().item(), 0)
            self.assertTrue(torch.isfinite(bias).all())
            self.assertEqual(state[1, (6, 8)].count_nonzero().item(), 0)
            self.assertEqual(state[2, (7, 9)].count_nonzero().item(), 0)
            self.assertEqual(state[3, 1:].count_nonzero().item(), 0)
            output = model(x, torch.full((4,), 11), wet)
            neutral = model(x, torch.full((4,), 11), wet, neutral=True)
        torch.testing.assert_close(output[[0, 3]], neutral[[0, 3]], rtol=0, atol=1e-5)
        self.assertTrue(torch.isfinite(output).all())

    def test_sdpa_route_matches_single_head_manual_qk_softmax(self) -> None:
        torch.manual_seed(6)
        attn = models.build("E0").cross_attn.eval()
        q, memory = torch.randn(2, 22, 80), torch.randn(2, 7, 80)
        valid = torch.tensor([[True, False, True, False, True, True, False], [False] * 7])
        bias = torch.randn(2, 4, 22, 7)
        bias[0, :, :, 1] = 1000.0  # Mask must exclude this key nonetheless.
        with torch.no_grad():
            # Expose the first head only, making the hand calculation independent
            # of how the other heads join and of the learned output projection.
            attn.out_proj.weight.zero_()
            attn.out_proj.weight[:20, :20].copy_(torch.eye(20))
            attn.out_proj.bias.zero_()
            result = attn(q, memory, valid, logit_bias=bias)
            q0 = attn.q_proj(attn.q_norm(q))[0, 0, :20]
            kv = attn.kv_proj(attn.kv_norm(memory))[0]
            valid_ids = (0, 2, 4, 5)
            logits = [
                torch.dot(q0, kv[i, :20]).item() / math.sqrt(20.0) + bias[0, 0, 0, i].item()
                for i in valid_ids
            ]
            normalizer = sum(math.exp(s) for s in logits)
            manual = sum(math.exp(s) / normalizer * kv[i, 80:100] for s, i in zip(logits, valid_ids))
        torch.testing.assert_close(result[0, 0, :20], q[0, 0, :20] + manual, rtol=1e-6, atol=1e-6)
        self.assertTrue(torch.equal(result[0, :, 20:], q[0, :, 20:]))
        self.assertTrue(torch.equal(result[1], q[1]))

    def test_zero_initialized_bias_gradients_and_head_transfer(self) -> None:
        x, month, wet = _inputs(1)
        torch.manual_seed(33)
        model = models.build("E2").train()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        saved_rng = torch.random.get_rng_state().clone()
        before = {key: param.detach().clone() for key, param in model.named_parameters()}
        models.set_transfer(model, "head")
        self.assertTrue(torch.equal(saved_rng, torch.random.get_rng_state()))
        self.assertTrue(all(module.training for module in model.modules()))
        for key, param in model.named_parameters():
            self.assertEqual(param.requires_grad, key.split(".")[0] in HEAD_MODULE_NAMES, key)
        output = model(x, month, wet)
        weight = torch.linspace(-1.0, 1.0, 22)
        loss = (output * weight).sum()
        loss.backward()
        w_grad = model.cross_attn.W.grad
        self.assertIsNotNone(w_grad)
        self.assertTrue(torch.isfinite(w_grad).all())
        self.assertGreater(w_grad.abs().max().item(), 0.0)
        optimizer.step()
        self.assertFalse(torch.equal(model.cross_attn.W, before["cross_attn.W"]))
        for key, param in model.named_parameters():
            if not param.requires_grad:
                self.assertIsNone(param.grad)
                self.assertTrue(torch.equal(param, before[key]), key)
        optimizer.zero_grad(set_to_none=True)
        models.set_transfer(model, "full")
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        (model(x, month, wet) * weight).sum().backward()
        self.assertIsNotNone(model.branch1.conv1.conv.weight.grad)
        self.assertTrue(torch.isfinite(model.branch1.conv1.conv.weight.grad).all())
        with self.assertRaises(ValueError):
            models.set_transfer(model, "frozen")


if __name__ == "__main__":
    unittest.main()
