"""Synthetic contracts for the independent scalar ocean forecasts."""

from __future__ import annotations

import math
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from torch.nn import functional as F

    from ocean_cell import models


def inputs(batch: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(2027)
    x = torch.randn(batch, 3, 2, 24, 72, generator=generator)
    wet = torch.rand(batch, 2, 24, 72, generator=generator) > 0.25
    wet[:, 0, :, :8] = False
    wet[:, 1, :, 8:16] = False
    return x, wet


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestOceanCellModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.old_threads)

    def test_shape_input_validation_and_lossless_initial_patches(self) -> None:
        x, wet = inputs()
        for name in models.VALID_MODELS:
            with self.subTest(name=name):
                model = models.build(name).eval()
                self.assertEqual(model(x, wet).shape, (2,))
                self.assertEqual(model(x[:1], wet[:1]).shape, (1,))
                raw, valid = model._patch_input(x, wet)
                self.assertEqual(raw.shape, (6, 16, 12, 36))
                temperature = F.pixel_shuffle(raw[:, :8], 2).reshape_as(x)
                flags = F.pixel_shuffle(raw[:, 8:], 2).reshape_as(x)
                torch.testing.assert_close(temperature, torch.where(wet[:, None], x, 0.0), atol=0, rtol=0)
                torch.testing.assert_close(flags.bool(), wet[:, None].expand_as(x), atol=0, rtol=0)
                torch.testing.assert_close(valid, raw[:, 8:].bool().any(dim=1, keepdim=True))
                with self.assertRaises(ValueError):
                    model(x[:, :2], wet)
                with self.assertRaises(ValueError):
                    model(x.to(torch.int64), wet)
                with self.assertRaises(ValueError):
                    model(x, wet.float())
                with self.assertRaises(ValueError):
                    model(x, wet[:, :1])
                with self.assertRaises(ValueError):
                    model(x[:0], wet[:0])
                with self.assertRaises(ValueError):
                    model(x, None)
        with self.assertRaises(ValueError):
            models.build("D")

    def test_reproducible_common_weights_but_no_shared_state(self) -> None:
        instances = []
        for name in ("A", "B", "C", "A", "B", "C"):
            torch.manual_seed(147)
            instances.append(models.build(name))

        common = {
            key: value for key, value in instances[0].state_dict().items() if not key.startswith("branch.")
        }
        self.assertTrue(common)
        for model in instances:
            state = model.state_dict()
            self.assertEqual(set(common), {key for key in state if not key.startswith("branch.")})
            for key, value in common.items():
                torch.testing.assert_close(value, state[key], atol=0, rtol=0)
            self.assertTrue(
                all(not isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
            )

        all_pointers = []
        for model in instances:
            all_pointers.extend(p.untyped_storage().data_ptr() for p in model.parameters())
            all_pointers.extend(b.untyped_storage().data_ptr() for b in model.buffers())
        self.assertEqual(len(all_pointers), len(set(all_pointers)))

        # C's two local branches are separately initialized, even where shapes coincide.
        c = instances[2]
        self.assertIsNot(c.local.conv1, c.branch.conv1)
        readout_ids = {id(p) for p in models.readout_parameters(c)}
        expected = {
            id(p)
            for name, p in c.named_parameters()
            if name.startswith(("location_readout.", "prediction."))
        }
        self.assertEqual(readout_ids, expected)
        self.assertTrue(readout_ids)

        peer = instances[3]
        peer_initial = {key: value.detach().clone() for key, value in peer.state_dict().items()}
        with torch.no_grad():
            for p in instances[0].parameters():
                p.add_(1.0)
        for key, value in peer.state_dict().items():
            torch.testing.assert_close(peer_initial[key], value, atol=0, rtol=0)

    def test_land_nan_is_ignored_and_fully_dry_sample_is_finite(self) -> None:
        x, wet = inputs(3)
        wet[1] = False
        wet[2, 0] = False
        dirty = x.masked_fill(~wet[:, None], float("nan"))
        dirty.requires_grad_()
        for name in models.VALID_MODELS:
            with self.subTest(name=name):
                dirty.grad = None
                torch.manual_seed(202)
                model = models.build(name).eval()
                clean = model(x, wet)
                contaminated = model(dirty, wet)
                torch.testing.assert_close(contaminated, clean, atol=0, rtol=0)
                self.assertTrue(torch.isfinite(contaminated).all())
                contaminated.sum().backward()
                self.assertTrue(torch.isfinite(dirty.grad).all())
                self.assertEqual(dirty.grad.masked_select(~wet[:, None]).abs().sum().item(), 0.0)

    def test_training_full_gradients_and_temporal_order(self) -> None:
        x, wet = inputs()
        for name in models.VALID_MODELS:
            with self.subTest(name=name):
                torch.manual_seed(18)
                model = models.build(name)
                real_parameters = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
                self.assertGreaterEqual(real_parameters, 20000)
                self.assertLessEqual(real_parameters, 40000)
                model.eval()
                reference = model(x, wet)
                reversed_months = model(x.flip(1), wet)
                self.assertGreater((reference - reversed_months).abs().max().item(), 1e-5)
                self.assertGreater((reference - model(2 * x, wet)).abs().max().item(), 1e-5)

                # Actual independent optimizers, including the complex spectral weights.
                model.train()
                optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
                train_x = x.clone().requires_grad_()
                initial_branch = {name: p.detach().clone() for name, p in model.branch.named_parameters()}
                for _ in range(2):
                    optimizer.zero_grad(set_to_none=True)
                    train_x.grad = None
                    prediction = model(train_x, wet)
                    loss = (prediction - torch.tensor([0.5, -0.5])).square().mean()
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    self.assertTrue(torch.isfinite(train_x.grad).all())
                    for month in range(3):
                        self.assertGreater(train_x.grad[:, month].abs().sum().item(), 0.0)
                    for branch in (model.local, model.branch, model.temporal, model.spatial):
                        params = list(branch.parameters())
                        self.assertTrue(
                            all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
                        )
                        self.assertGreater(sum(p.grad.abs().sum().item() for p in params), 0.0)
                    if name == "A":
                        for p in (model.branch.w_pos, model.branch.w_neg):
                            self.assertTrue(p.is_complex())
                            self.assertGreater(p.grad.real.abs().sum().item(), 0.0)
                            self.assertGreater(p.grad.imag.abs().sum().item(), 0.0)
                    self.assertTrue(torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)))
                    optimizer.step()
                    self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
                self.assertTrue(
                    any(
                        not torch.equal(initial_branch[key], p)
                        for key, p in model.branch.named_parameters()
                    )
                )

    def test_A_spectral_branch_long_range_and_boundary_geometry(self) -> None:
        branch = models.build("A").branch.eval()
        self.assertIsInstance(branch, models.FFTBranch)
        self.assertLess(branch.modes_lat, 12)
        self.assertLess(branch.modes_lon, 19)
        raw = torch.zeros(1, 16, 12, 36)
        valid = torch.ones(1, 1, 12, 36, dtype=torch.bool)
        raw[..., 0, 0] = 1.0
        with torch.no_grad():
            branch.lift.weight.fill_(0.125)
            branch.lift.bias.zero_()
            branch.bypass.weight.zero_()
            branch.bypass.bias.zero_()
            branch.w_pos.fill_(0.2 + 0.1j)
            branch.w_neg.fill_(0.2 + 0.1j)
            response = branch(raw, valid)
            self.assertGreater(response[..., 5:9, 15:21].abs().max().item(), 1e-5)
            shifted = branch(raw.roll(7, dims=-1), valid)
            torch.testing.assert_close(shifted, response.roll(7, dims=-1), atol=1e-6, rtol=1e-5)
            lat_shifted = branch(raw.roll(1, dims=-2), valid)
            self.assertGreater((lat_shifted - response.roll(1, dims=-2)).abs().max().item(), 1e-5)
            branch.w_pos.zero_()
            branch.w_neg.zero_()
            local_only = branch(raw, valid)
            self.assertEqual(local_only[..., 5:9, 15:21].abs().max().item(), 0.0)

    def test_B_soft_regions_pool_attend_and_write(self) -> None:
        torch.manual_seed(120)
        branch = models.build("B").branch.eval()
        self.assertIsInstance(branch, models.RegionBranch)
        self.assertEqual(branch.attention.heads, 2)
        raw = torch.zeros(2, 16, 12, 36)
        valid = torch.ones(2, 1, 12, 36, dtype=torch.bool)
        valid[0, :, :, :3] = False
        valid[1] = False
        raw[:, 8:] = valid
        with torch.no_grad():
            gather, write = branch.weights(raw, valid)
            self.assertEqual(gather.shape, (2, 8, 432))
            torch.testing.assert_close(gather.sum(dim=-1), torch.tensor([[1.0] * 8, [0.0] * 8]))
            torch.testing.assert_close(write.sum(dim=1), valid.flatten(1).float())
            self.assertEqual(gather.masked_select(~valid.flatten(2)).abs().sum().item(), 0.0)
            self.assertGreater((write[0, :, 12] - write[0, :, 26]).abs().max().item(), 1e-5)
            perturbed = raw.clone()
            perturbed[0, 0, 3, 12] = 2.0
            _, changed_write = branch.weights(perturbed, valid)
            self.assertGreater((changed_write - write).abs().max().item(), 1e-5)
            response = branch(raw, valid)
            changed = branch(perturbed, valid)
            self.assertGreater((response - changed)[0, :, 9:, 21:].abs().max().item(), 1e-7)
            self.assertEqual(changed.masked_select(~valid).abs().sum().item(), 0.0)

            # Constant assignments isolate the true 5-degree wet-area correction.
            for p in branch.assignment.parameters():
                p.zero_()
            wet_subcells = torch.zeros(1, 16, 12, 36)
            wet_subcells[:, 8, 0, 0] = 1.0
            wet_subcells[:, 12, 0, 0] = 1.0  # Same native cell in both fields, counted once.
            wet_subcells[:, 8:12, 0, 1] = 1.0
            precisely_valid = wet_subcells[:, 8:].bool().any(dim=1, keepdim=True)
            exact_gather, _ = branch.weights(wet_subcells, precisely_valid)
            south = math.cos(math.radians(-55.0))
            north = math.cos(math.radians(-50.0))
            ratio = exact_gather[0, :, 0] / exact_gather[0, :, 1]
            torch.testing.assert_close(ratio, torch.full_like(ratio, south / (2 * north + 2 * south)))

    def test_C_local_branch_geometry_and_spatial_transformer(self) -> None:
        model = models.build("C").eval()
        self.assertIsInstance(model.branch, models.LocalBranch)
        impulse = torch.zeros(1, 16, 12, 36)
        impulse[..., 0, 0] = 1.0
        valid = torch.ones(1, 1, 12, 36, dtype=torch.bool)
        with torch.no_grad():
            for conv in (model.branch.conv1, model.branch.conv2):
                conv.conv.weight.fill_(0.05)
                conv.conv.bias.zero_()
            response = model.branch(impulse, valid)
            self.assertGreater(response[..., 0, 35].abs().sum().item(), 0.0)
            self.assertEqual(response[..., 10:, :].abs().sum().item(), 0.0)
            self.assertEqual(response[..., :, 6:30].abs().sum().item(), 0.0)

            self.assertEqual(model.spatial.heads, 4)
            torch.manual_seed(88)
            tokens = torch.randn(1, 108, 24)
            token_valid = torch.ones(1, 108, dtype=torch.bool)
            changed = tokens.clone()
            changed[0, 0, 0] += 10.0
            before = model.spatial(tokens, token_valid)
            after = model.spatial(changed, token_valid)
            self.assertGreater((before - after)[0, 60:].abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
