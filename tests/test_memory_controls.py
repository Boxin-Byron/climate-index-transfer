"""Synthetic unit tests for ocean_memory.controls (no real data, no disk writes)."""

from __future__ import annotations

import contextlib
import copy
import io
import pickle
import random
import unittest

try:
    import numpy as np
except ImportError:
    np = None

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

if torch is not None:
    from ocean import models as ocean_models
    from ocean_memory import controls
else:
    ocean_models = None
    controls = None


@contextlib.contextmanager
def _preserve_rng():
    """Save and restore Python, NumPy, and PyTorch CPU RNG states."""
    py_state = random.getstate()
    np_state = np.random.get_state() if np is not None else None
    torch_state = torch.random.get_rng_state() if torch is not None else None
    try:
        yield
    finally:
        random.setstate(py_state)
        if np is not None and np_state is not None:
            np.random.set_state(np_state)
        if torch is not None and torch_state is not None:
            torch.random.set_rng_state(torch_state)


def _assert_numpy_rng_equal(test_case: unittest.TestCase, left, right) -> None:
    test_case.assertEqual(left[0], right[0])
    test_case.assertTrue(np.array_equal(left[1], right[1]))
    test_case.assertEqual(left[2:], right[2:])


def _make_synthetic_inputs(
    batch: int,
    months: int,
    seed: int = 123,
    wet: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(
        batch,
        months,
        2,
        ocean_models.GRID_LAT,
        ocean_models.GRID_LON,
        generator=gen,
        dtype=torch.float32,
    )
    month = torch.randint(0, 12, (batch,), generator=gen, dtype=torch.long)
    if wet is None:
        wet = torch.rand(
            batch,
            2,
            ocean_models.GRID_LAT,
            ocean_models.GRID_LON,
            generator=gen,
        ) > 0.35
    return x, month, wet


def _make_asymmetric_wet(batch: int) -> torch.Tensor:
    wet = torch.zeros(
        batch,
        2,
        ocean_models.GRID_LAT,
        ocean_models.GRID_LON,
        dtype=torch.bool,
    )
    # Sample 0: channel 0 wet at high northern latitudes (small cos_lat),
    # channel 1 wet near equator (large cos_lat) -> tests wet_any union & weighting.
    wet[0, 0, 20:24, 5:25] = True
    wet[0, 1, 11:12, 30:36] = True
    if batch > 1:
        # Sample 1: southern high latitudes + sparse western-hemisphere patch.
        wet[1, 0, 0:3, 0:18] = True
        wet[1, 1, 15:18, 50:62] = True
    for idx in range(2, batch):
        wet[idx, idx % 2, 6:14, 10:40] = True
    return wet


def _set_conv3_identity(branch) -> None:
    with torch.no_grad():
        branch.conv3.conv.weight.zero_()
        branch.conv3.conv.bias.zero_()
        ch = branch.conv3.conv.out_channels
        for c in range(ch):
            branch.conv3.conv.weight[c, c, 1, 1] = 1.0


@unittest.skipIf(torch is None or np is None, "requires torch and numpy")
class TestMemoryControls(unittest.TestCase):
    def setUp(self) -> None:
        self._rng_cm = _preserve_rng()
        self._rng_cm.__enter__()

    def tearDown(self) -> None:
        self._rng_cm.__exit__(None, None, None)

    def test_build_valid_invalid_and_output_shape(self) -> None:
        self.assertEqual(controls.VALID_MODELS, ("B", "C", "B0", "BU", "C2"))
        for bad_name in ("A", "S", "Hu", "b", "b0", "bu", "c2", "D", "B1", "", None, 123):
            with self.assertRaises(ValueError):
                controls.build(bad_name)
        for bad_months in (0, -2, True, 2.5):
            with self.assertRaises(ValueError):
                controls.build("B0", months=bad_months)

        for months in (2, 3):
            x, month, wet = _make_synthetic_inputs(batch=2, months=months, seed=10 + months)
            for name in controls.VALID_MODELS:
                model = controls.build(name, months=months)
                self.assertEqual(model.model_name, name)
                model.eval()
                with torch.no_grad():
                    out = model(x, month, wet)
                self.assertEqual(out.shape, (2, ocean_models.NUM_LEADS))
                self.assertEqual(out.dtype, torch.float32)
                self.assertTrue(torch.isfinite(out).all())
                if name in ("B", "B0", "BU"):
                    self.assertIsInstance(model.branch2, ocean_models.Branch2Region)
                    gather, write = model.region_weights(x, month, wet)
                    self.assertEqual(
                        gather.shape,
                        (2, months, ocean_models.NUM_REGIONS, ocean_models.GRID_LAT, ocean_models.GRID_LON),
                    )
                    self.assertEqual(write.shape, gather.shape)

    def test_init_weight_state_dict_parity_and_no_base_mutation(self) -> None:
        x, month, wet = _make_synthetic_inputs(batch=2, months=2, seed=21)
        torch.manual_seed(77)
        ref_b = ocean_models.build("B", months=2)
        ref_b.eval()
        with torch.no_grad():
            ref_b_out = ref_b(x, month, wet)

        torch.manual_seed(77)
        ref_c = ocean_models.build("C", months=2)
        ref_c.eval()
        with torch.no_grad():
            ref_c_out = ref_c(x, month, wet)

        for base_name, ctrl_name in (("B", "B0"), ("B", "BU"), ("C", "C2")):
            torch.manual_seed(77)
            base = controls.build(base_name, months=2)
            base_rng = torch.random.get_rng_state()

            torch.manual_seed(77)
            ctrl = controls.build(ctrl_name, months=2)
            ctrl_rng = torch.random.get_rng_state()

            self.assertTrue(torch.equal(base_rng, ctrl_rng))
            self.assertEqual(
                [n for n, _ in base.named_parameters()],
                [n for n, _ in ctrl.named_parameters()],
            )
            self.assertEqual(
                [n for n, _ in base.named_buffers()],
                [n for n, _ in ctrl.named_buffers()],
            )

            base_sd = base.state_dict()
            ctrl_sd = ctrl.state_dict()
            self.assertEqual(list(base_sd.keys()), list(ctrl_sd.keys()))
            for key in base_sd:
                self.assertEqual(base_sd[key].shape, ctrl_sd[key].shape)
                self.assertEqual(base_sd[key].dtype, ctrl_sd[key].dtype)
                self.assertTrue(torch.equal(base_sd[key], ctrl_sd[key]), f"mismatch at {key}")

        # Verify ocean.models.build was not permanently altered.
        torch.manual_seed(77)
        after_b = ocean_models.build("B", months=2)
        self.assertIs(type(after_b.branch2), ocean_models.Branch2Region)
        after_b.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(ref_b_out, after_b(x, month, wet)))

        torch.manual_seed(77)
        after_c = ocean_models.build("C", months=2)
        self.assertIs(type(after_c.branch2), ocean_models.Branch2LocalCNN)
        after_c.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(ref_c_out, after_c(x, month, wet)))

    def test_degenerate_equivalence_eval_and_train_dropout_stream(self) -> None:
        wet = _make_asymmetric_wet(batch=2)
        x, month, wet = _make_synthetic_inputs(batch=2, months=2, seed=31, wet=wet)

        # 1. B0 vs B when proj_write is identically zero.
        for mode in ("eval", "train"):
            torch.manual_seed(101)
            m_b = controls.build("B", months=2)
            torch.manual_seed(101)
            m_b0 = controls.build("B0", months=2)
            with torch.no_grad():
                for m in (m_b, m_b0):
                    m.branch2.proj_write.weight.zero_()
                    m.branch2.proj_write.bias.zero_()
            m_b.train(mode == "train")
            m_b0.train(mode == "train")

            torch.manual_seed(202)
            out_b = m_b(x, month, wet)
            rng_b = torch.random.get_rng_state()

            torch.manual_seed(202)
            out_b0 = m_b0(x, month, wet)
            rng_b0 = torch.random.get_rng_state()

            self.assertTrue(torch.equal(rng_b, rng_b0))
            self.assertTrue(torch.equal(out_b, out_b0))

        # 2a. BU vs B when proj_write(written) is spatially uniform (weight=0, bias!=0).
        bias_vals = torch.linspace(-0.7, 0.9, 8)
        for mode in ("eval", "train"):
            torch.manual_seed(103)
            m_b = controls.build("B", months=2)
            torch.manual_seed(103)
            m_bu = controls.build("BU", months=2)
            with torch.no_grad():
                for m in (m_b, m_bu):
                    m.branch2.proj_write.weight.zero_()
                    m.branch2.proj_write.bias.copy_(bias_vals)
            m_b.train(mode == "train")
            m_bu.train(mode == "train")

            torch.manual_seed(204)
            out_b = m_b(x, month, wet)
            rng_b = torch.random.get_rng_state()

            torch.manual_seed(204)
            out_bu = m_bu(x, month, wet)
            rng_bu = torch.random.get_rng_state()

            self.assertTrue(torch.equal(rng_b, rng_bu))
            torch.testing.assert_close(out_bu, out_b, rtol=1e-5, atol=1e-6)

        # 2b. BU vs B on single-wet-cell mask with non-zero proj_write weights.
        wet_single = torch.zeros_like(wet)
        wet_single[0, 0, 5, 10] = True
        wet_single[1, 1, 19, 60] = True
        for mode in ("eval", "train"):
            torch.manual_seed(105)
            m_b = controls.build("B", months=2)
            torch.manual_seed(105)
            m_bu = controls.build("BU", months=2)
            m_b.train(mode == "train")
            m_bu.train(mode == "train")

            torch.manual_seed(206)
            out_b = m_b(x, month, wet_single)
            rng_b = torch.random.get_rng_state()

            torch.manual_seed(206)
            out_bu = m_bu(x, month, wet_single)
            rng_bu = torch.random.get_rng_state()

            self.assertTrue(torch.equal(rng_b, rng_bu))
            torch.testing.assert_close(out_bu, out_b, rtol=1e-5, atol=1e-6)

        # 3. C2 vs C when conv3 is 3x3 identity with zero bias and conv2 output
        # satisfies SiLU identity on wet cells (F.silu(25.0) == 25.0 in float32).
        for mode in ("eval", "train"):
            torch.manual_seed(107)
            m_c = controls.build("C", months=2)
            torch.manual_seed(107)
            m_c2 = controls.build("C2", months=2)
            with torch.no_grad():
                for m in (m_c, m_c2):
                    m.branch2.conv2.conv.weight.zero_()
                    m.branch2.conv2.conv.bias.fill_(25.0)
                    _set_conv3_identity(m.branch2)
            m_c.train(mode == "train")
            m_c2.train(mode == "train")

            torch.manual_seed(208)
            out_c = m_c(x, month, wet)
            rng_c = torch.random.get_rng_state()

            torch.manual_seed(208)
            out_c2 = m_c2(x, month, wet)
            rng_c2 = torch.random.get_rng_state()

            self.assertTrue(torch.equal(rng_c, rng_c2))
            torch.testing.assert_close(out_c2, out_c, rtol=1e-5, atol=1e-6)

    def test_bu_cos_lat_weighted_mean_exactness(self) -> None:
        torch.manual_seed(303)
        m_bu = controls.build("BU", months=2)
        m_bu.eval()

        # Construct 4 distinct (sample, frame) pairs with distinct N/S masks.
        gen = torch.Generator().manual_seed(304)
        x_flat = torch.randn(
            4, 2, ocean_models.GRID_LAT, ocean_models.GRID_LON, generator=gen
        )
        wet_bt = torch.zeros(
            4, 1, ocean_models.GRID_LAT, ocean_models.GRID_LON, dtype=torch.bool
        )
        # Pair 0: equatorial + far north (strong cos_lat contrast).
        wet_bt[0, 0, 11, 5:15] = True
        wet_bt[0, 0, 23, 20:50] = True
        # Pair 1: far south only (different mask from pair 0 -> tests per-frame independence).
        wet_bt[1, 0, 0:2, 10:35] = True
        # Pair 2: mid-latitudes + equator.
        wet_bt[2, 0, 5, 0:12] = True
        wet_bt[2, 0, 12, 40:44] = True
        # Pair 3: single wet strip near 30N.
        wet_bt[3, 0, 17, 25:33] = True
        wet_bt_f = wet_bt.to(dtype=x_flat.dtype)

        captured: dict[str, torch.Tensor] = {}

        def _hook(key: str):
            def fn(_module, _inputs, output) -> None:
                captured[key] = output.detach().clone()
            return fn

        # A random untrained write map may be almost constant. Add a known
        # meridional gradient on wet cells only, so an arithmetic mean fails
        # even when the learned part of the test input is nearly uniform.
        def _latitude_probe(_module, _inputs, output):
            y = torch.arange(output.shape[-2], device=output.device, dtype=output.dtype)
            return output + wet_bt_f * ((y - 11.0) / 12.0)[None, None, :, None]

        h_probe = m_bu.branch2.proj_write.register_forward_hook(_latitude_probe)
        h_local = m_bu.branch2.proj_local.register_forward_hook(_hook("local"))
        h_write = m_bu.branch2.proj_write.register_forward_hook(_hook("write"))
        try:
            with torch.no_grad():
                out = m_bu.branch2(x_flat, wet_bt, wet_bt_f)
        finally:
            h_probe.remove()
            h_local.remove()
            h_write.remove()

        lat_deg = torch.arange(-55.0, 65.0, 5.0, dtype=torch.float64)
        cos_lat = torch.cos(torch.deg2rad(lat_deg)).view(1, 1, ocean_models.GRID_LAT, 1)
        cos_grid = cos_lat.expand(4, 1, ocean_models.GRID_LAT, ocean_models.GRID_LON)

        write_f64 = captured["write"].to(dtype=torch.float64)
        wet_f64 = wet_bt.to(dtype=torch.float64)
        w = cos_grid * wet_f64
        expected_mean = (write_f64 * w).sum(dim=(-2, -1), keepdim=True) / w.sum(
            dim=(-2, -1), keepdim=True
        )
        expected_uniform = torch.where(
            wet_bt,
            expected_mean.expand_as(write_f64),
            torch.zeros_like(write_f64),
        ).to(dtype=out.dtype)

        actual_uniform = out - torch.where(
            wet_bt, captured["local"], torch.zeros_like(captured["local"])
        )
        torch.testing.assert_close(actual_uniform, expected_uniform, rtol=1e-5, atol=1e-6)
        self.assertTrue(torch.equal(actual_uniform[~wet_bt.expand_as(out)], torch.zeros_like(actual_uniform[~wet_bt.expand_as(out)])))
        self.assertTrue(torch.equal(out[~wet_bt.expand_as(out)], torch.zeros_like(out[~wet_bt.expand_as(out)])))
        # Ensure proj_write bias made dry cells non-zero prior to masking.
        self.assertGreater(captured["write"][~wet_bt.expand_as(out)].abs().max().item(), 0.0)

        # Confirm cos(lat) weighting differs measurably from unweighted mean on pair 0.
        unweighted_p0 = (write_f64[0:1] * wet_f64[0:1]).sum(dim=(-2, -1)) / wet_f64[0:1].sum(dim=(-2, -1))
        self.assertGreater(
            (expected_mean[0:1].squeeze(-1).squeeze(-1) - unweighted_p0).abs().max().item(),
            1e-4,
        )
        # Confirm per-sample/frame independence (pair 0 vs pair 1).
        self.assertGreater(
            (expected_mean[0] - expected_mean[1]).abs().max().item(),
            1e-4,
        )

        # End-to-end model(x, month, wet) check with distinct frames per sample.
        wet_e2e = _make_asymmetric_wet(batch=2)
        x_e2e, month_e2e, wet_e2e = _make_synthetic_inputs(batch=2, months=2, seed=305, wet=wet_e2e)
        e2e_cap: dict[str, torch.Tensor] = {}

        def _e2e_hook(key: str):
            def fn(_module, _inputs, output) -> None:
                e2e_cap[key] = output.detach().clone()
            return fn

        h_b2 = m_bu.branch2.register_forward_hook(_e2e_hook("b2"))
        h_l = m_bu.branch2.proj_local.register_forward_hook(_e2e_hook("local"))
        h_w = m_bu.branch2.proj_write.register_forward_hook(_e2e_hook("write"))
        try:
            with torch.no_grad():
                _ = m_bu(x_e2e, month_e2e, wet_e2e)
        finally:
            h_b2.remove()
            h_l.remove()
            h_w.remove()

        wet_e2e_bt = (wet_e2e[:, 0] | wet_e2e[:, 1])[:, None, None, :, :].expand(
            2, 2, 1, ocean_models.GRID_LAT, ocean_models.GRID_LON
        ).reshape(4, 1, ocean_models.GRID_LAT, ocean_models.GRID_LON)
        e2e_write_f64 = e2e_cap["write"].to(dtype=torch.float64)
        e2e_w = cos_grid * wet_e2e_bt.to(dtype=torch.float64)
        e2e_mean = (e2e_write_f64 * e2e_w).sum(dim=(-2, -1), keepdim=True) / e2e_w.sum(
            dim=(-2, -1), keepdim=True
        )
        e2e_expected = torch.where(
            wet_e2e_bt,
            e2e_mean.expand_as(e2e_write_f64),
            torch.zeros_like(e2e_write_f64),
        ).to(dtype=e2e_cap["b2"].dtype)
        e2e_actual = e2e_cap["b2"] - torch.where(
            wet_e2e_bt, e2e_cap["local"], torch.zeros_like(e2e_cap["local"])
        )
        torch.testing.assert_close(e2e_actual, e2e_expected, rtol=1e-5, atol=1e-6)
        self.assertGreater(e2e_cap["write"][~wet_e2e_bt.expand_as(e2e_actual)].abs().max().item(), 0.0)
        # Frames 0 and 1 of sample 0 must not be pooled together.
        self.assertGreater((e2e_mean[0] - e2e_mean[1]).abs().max().item(), 1e-4)
        # Sample 0 and sample 1 must remain independent.
        self.assertGreater((e2e_mean[0] - e2e_mean[2]).abs().max().item(), 1e-4)

    def test_bu_dtype_support_bfloat16_and_float64(self) -> None:
        gen = torch.Generator().manual_seed(350)
        wet_bt = torch.zeros(
            3, 1, ocean_models.GRID_LAT, ocean_models.GRID_LON, dtype=torch.bool
        )
        wet_bt[0, 0, 11, 5:20] = True
        wet_bt[0, 0, 23, 30:55] = True
        wet_bt[1, 0, 0:2, 10:40] = True
        # Frame 2 is completely dry to test safe division across dtypes.

        # float64 verification.
        torch.manual_seed(351)
        m_f64 = controls.build("BU", months=2).to(dtype=torch.float64)
        m_f64.eval()
        x_f64 = torch.randn(
            3, 2, ocean_models.GRID_LAT, ocean_models.GRID_LON, generator=gen, dtype=torch.float64
        )
        cap_f64: dict[str, torch.Tensor] = {}

        def _cap(store: dict[str, torch.Tensor], key: str):
            def fn(_module, _inputs, output) -> None:
                store[key] = output.detach().clone()
            return fn

        h1 = m_f64.branch2.proj_local.register_forward_hook(_cap(cap_f64, "local"))
        h2 = m_f64.branch2.proj_write.register_forward_hook(_cap(cap_f64, "write"))
        try:
            out_f64 = m_f64.branch2(x_f64, wet_bt, wet_bt.to(dtype=torch.float64))
        finally:
            h1.remove()
            h2.remove()
        self.assertEqual(out_f64.dtype, torch.float64)
        self.assertTrue(torch.isfinite(out_f64).all())
        (out_f64 ** 2).sum().backward()
        for pname, param in m_f64.branch2.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), f"f64 grad {pname}")

        w_f64 = m_f64.branch2.cos_lat * wet_bt.to(dtype=torch.float64)
        denom_f64 = w_f64.sum(dim=(-2, -1), keepdim=True)
        has_f64 = denom_f64 > 0
        safe_denom_f64 = torch.where(has_f64, denom_f64, torch.ones_like(denom_f64))
        mean_f64 = torch.where(
            has_f64,
            (torch.where(wet_bt, cap_f64["write"], torch.zeros_like(cap_f64["write"])) * w_f64).sum(
                dim=(-2, -1), keepdim=True
            ) / safe_denom_f64,
            torch.zeros((3, 8, 1, 1), dtype=torch.float64),
        )
        expected_f64 = torch.where(wet_bt, mean_f64.expand_as(out_f64), torch.zeros_like(out_f64))
        actual_f64 = out_f64 - torch.where(wet_bt, cap_f64["local"], torch.zeros_like(out_f64))
        torch.testing.assert_close(actual_f64, expected_f64, rtol=1e-12, atol=1e-12)
        self.assertTrue(torch.equal(out_f64[2], torch.zeros_like(out_f64[2])))

        # Compare against exact float64 cos(deg2rad(lat)) (branch2 stores float32-promoted buffer).
        lat_deg = torch.arange(-55.0, 65.0, 5.0, dtype=torch.float64)
        cos_exact = torch.cos(torch.deg2rad(lat_deg)).view(1, 1, ocean_models.GRID_LAT, 1)
        w_exact = cos_exact * wet_bt.to(dtype=torch.float64)
        denom_exact = w_exact.sum(dim=(-2, -1), keepdim=True)
        safe_denom_exact = torch.where(has_f64, denom_exact, torch.ones_like(denom_exact))
        mean_exact = torch.where(
            has_f64,
            (torch.where(wet_bt, cap_f64["write"], torch.zeros_like(cap_f64["write"])) * w_exact).sum(
                dim=(-2, -1), keepdim=True
            ) / safe_denom_exact,
            torch.zeros((3, 8, 1, 1), dtype=torch.float64),
        )
        expected_exact = torch.where(wet_bt, mean_exact.expand_as(out_f64), torch.zeros_like(out_f64))
        torch.testing.assert_close(actual_f64, expected_exact, rtol=1e-6, atol=1e-7)

        # bfloat16 verification (accumulated in float32 inside BU).
        torch.manual_seed(352)
        m_bf16 = controls.build("BU", months=2).to(dtype=torch.bfloat16)
        m_bf16.eval()
        x_bf16 = x_f64.to(dtype=torch.bfloat16)
        cap_bf16: dict[str, torch.Tensor] = {}
        hb1 = m_bf16.branch2.proj_local.register_forward_hook(_cap(cap_bf16, "local"))
        hb2 = m_bf16.branch2.proj_write.register_forward_hook(_cap(cap_bf16, "write"))
        try:
            out_bf16 = m_bf16.branch2(x_bf16, wet_bt, wet_bt.to(dtype=torch.bfloat16))
        finally:
            hb1.remove()
            hb2.remove()
        self.assertEqual(out_bf16.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(out_bf16).all())
        (out_bf16.float() ** 2).sum().backward()
        for pname, param in m_bf16.branch2.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), f"bf16 grad {pname}")

        w_bf32 = m_bf16.branch2.cos_lat.to(dtype=torch.float32) * wet_bt.to(dtype=torch.float32)
        denom_bf32 = w_bf32.sum(dim=(-2, -1), keepdim=True)
        has_bf = denom_bf32 > 0
        safe_denom_bf32 = torch.where(has_bf, denom_bf32, torch.ones_like(denom_bf32))
        write_bf32 = torch.where(
            wet_bt,
            cap_bf16["write"].to(dtype=torch.float32),
            torch.zeros((), dtype=torch.float32),
        )
        mean_bf32 = torch.where(
            has_bf,
            (write_bf32 * w_bf32).sum(dim=(-2, -1), keepdim=True) / safe_denom_bf32,
            torch.zeros((3, 8, 1, 1), dtype=torch.float32),
        )
        expected_bf16 = torch.where(
            wet_bt,
            mean_bf32.to(dtype=torch.bfloat16).expand_as(out_bf16),
            torch.zeros_like(out_bf16),
        )
        actual_bf16 = out_bf16 - torch.where(wet_bt, cap_bf16["local"], torch.zeros_like(out_bf16))
        torch.testing.assert_close(actual_bf16, expected_bf16, rtol=2e-2, atol=2e-2)
        self.assertTrue(torch.equal(out_bf16[2], torch.zeros_like(out_bf16[2])))
        self.assertTrue(torch.equal(out_bf16[~wet_bt.expand_as(out_bf16)], torch.zeros_like(out_bf16[~wet_bt.expand_as(out_bf16)])))

    def test_all_dry_and_asymmetric_masks_finite_forward_backward(self) -> None:
        wet_mixed = _make_asymmetric_wet(batch=3)
        wet_mixed[2].zero_()  # Sample 2 is completely dry.
        wet_all_dry = torch.zeros_like(wet_mixed)
        x, month, _ = _make_synthetic_inputs(batch=3, months=2, seed=41, wet=wet_mixed)

        for wet_case in (wet_mixed, wet_all_dry):
            for name in controls.VALID_MODELS:
                torch.manual_seed(404)
                model = controls.build(name, months=2)
                model.train()
                out = model(x, month, wet_case)
                self.assertTrue(torch.isfinite(out).all(), f"non-finite output for {name}")
                loss = (out ** 2).mean()
                self.assertTrue(torch.isfinite(loss), f"non-finite loss for {name}")
                loss.backward()
                for pname, param in model.named_parameters():
                    if param.grad is not None:
                        self.assertTrue(
                            torch.isfinite(param.grad).all(),
                            f"non-finite grad for {name}.{pname}",
                        )

        # Partial-frame all-dry test directly on branch2 (frames 1 and 3 completely dry).
        gen_b2 = torch.Generator().manual_seed(4050)
        x_flat = torch.randn(4, 2, ocean_models.GRID_LAT, ocean_models.GRID_LON, generator=gen_b2)
        wet_bt = torch.zeros(4, 1, ocean_models.GRID_LAT, ocean_models.GRID_LON, dtype=torch.bool)
        wet_bt[0, 0, 10:14, 10:20] = True
        wet_bt[2, 0, 0:3, 50:65] = True
        wet_bt_f = wet_bt.to(dtype=x_flat.dtype)

        for name in ("B0", "BU", "C2"):
            torch.manual_seed(405)
            model = controls.build(name, months=2)
            out_b2 = model.branch2(x_flat, wet_bt, wet_bt_f)
            self.assertTrue(torch.isfinite(out_b2).all(), f"non-finite branch2 output for {name}")
            loss_b2 = (out_b2 ** 2).sum()
            loss_b2.backward()
            for pname, param in model.branch2.named_parameters():
                if param.grad is not None:
                    self.assertTrue(
                        torch.isfinite(param.grad).all(),
                        f"non-finite branch2 grad for {name}.{pname}",
                    )

        inactive_prefixes = (
            "branch2.proj_write.",
            "branch2.token_attn.",
            "branch2.logit_conv1.",
            "branch2.logit_conv2.",
        )

        # Verify B0 avoids 0 * NaN/Inf contamination at proj_write output,
        # proj_write input, and token_attn output, and keeps write-path grad=None.
        def _run_b0_fault_check(install_hook, seed: int) -> None:
            torch.manual_seed(seed)
            m_b0 = controls.build("B0", months=2)
            handle = install_hook(m_b0)
            try:
                out_b0 = m_b0(x, month, wet_mixed)
                self.assertTrue(torch.isfinite(out_b0).all())
                (out_b0 ** 2).mean().backward()
                for pname, param in m_b0.named_parameters():
                    if pname.startswith(inactive_prefixes):
                        self.assertIsNone(param.grad, f"expected grad=None for {pname}")
                    elif param.grad is not None:
                        self.assertTrue(torch.isfinite(param.grad).all(), pname)
            finally:
                handle.remove()

        _run_b0_fault_check(
            lambda m: m.branch2.proj_write.register_forward_hook(
                lambda _m, _i, out: out + float("nan")
            ),
            seed=406,
        )
        _run_b0_fault_check(
            lambda m: m.branch2.proj_write.register_forward_pre_hook(
                lambda _m, args: (args[0] + float("nan"),)
            ),
            seed=408,
        )
        _run_b0_fault_check(
            lambda m: m.branch2.token_attn.register_forward_hook(
                lambda _m, _i, out: out + float("inf")
            ),
            seed=409,
        )

        # Verify BU avoids 0 * NaN contamination from NaN values on dry cells.
        torch.manual_seed(407)
        m_bu = controls.build("BU", months=2)
        wet_bt_mixed = (wet_mixed[:, 0] | wet_mixed[:, 1])[:, None, None, :, :].expand(
            3, 2, 1, ocean_models.GRID_LAT, ocean_models.GRID_LON
        ).reshape(6, 1, ocean_models.GRID_LAT, ocean_models.GRID_LON)
        h_dry_nan = m_bu.branch2.proj_write.register_forward_hook(
            lambda _m, _i, out: torch.where(wet_bt_mixed, out, torch.full_like(out, float("nan")))
        )
        try:
            out_bu = m_bu(x, month, wet_mixed)
            self.assertTrue(torch.isfinite(out_bu).all())
            (out_bu ** 2).mean().backward()
            for pname, param in m_bu.named_parameters():
                if param.grad is not None:
                    self.assertTrue(torch.isfinite(param.grad).all(), pname)
        finally:
            h_dry_nan.remove()

    def test_gradient_flow_and_bypass(self) -> None:
        wet = _make_asymmetric_wet(batch=2)
        x, month, wet = _make_synthetic_inputs(batch=2, months=2, seed=51, wet=wet)
        target = torch.randn(2, ocean_models.NUM_LEADS)

        # B0: proj_local learns; detached write path has grad=None and stays
        # bit-for-bit unchanged even under AdamW with decoupled weight decay.
        torch.manual_seed(501)
        m_b0 = controls.build("B0", months=2)
        m_b0.eval()
        before_b0 = {n: p.detach().clone() for n, p in m_b0.named_parameters()}
        opt_b0 = torch.optim.AdamW(m_b0.parameters(), lr=1e-2, weight_decay=0.01)
        loss_b0 = ((m_b0(x, month, wet) - target) ** 2).mean()
        loss_b0.backward()
        self.assertGreater(m_b0.branch2.proj_local.weight.grad.abs().max().item(), 0.0)
        self.assertGreater(m_b0.branch2.local_conv1.conv.weight.grad.abs().max().item(), 0.0)
        self.assertGreater(m_b0.branch2.local_conv2.conv.weight.grad.abs().max().item(), 0.0)
        inactive_prefixes = (
            "branch2.proj_write.",
            "branch2.token_attn.",
            "branch2.logit_conv1.",
            "branch2.logit_conv2.",
        )
        for pname, param in m_b0.named_parameters():
            if pname.startswith(inactive_prefixes):
                self.assertIsNone(param.grad, f"expected grad=None for {pname}")
        opt_b0.step()
        for pname, param in m_b0.named_parameters():
            if pname.startswith(inactive_prefixes):
                self.assertTrue(torch.equal(before_b0[pname], param), f"unexpected update for {pname}")
                self.assertNotIn(param, opt_b0.state, f"unexpected optimizer state for {pname}")
        self.assertFalse(torch.equal(before_b0["branch2.proj_local.weight"], m_b0.branch2.proj_local.weight))

        # BU: proj_local, proj_write, token_attn, logit_conv1/2 all get finite non-zero grads.
        torch.manual_seed(502)
        m_bu = controls.build("BU", months=2)
        m_bu.eval()
        loss_bu = ((m_bu(x, month, wet) - target) ** 2).mean()
        loss_bu.backward()
        for param in (
            m_bu.branch2.proj_local.weight,
            m_bu.branch2.proj_write.weight,
            m_bu.branch2.proj_write.bias,
            m_bu.branch2.token_attn.qkv.weight,
            m_bu.branch2.token_attn.out_proj.weight,
            m_bu.branch2.token_attn.ff1.weight,
            m_bu.branch2.token_attn.ff2.weight,
            m_bu.branch2.logit_conv1.weight,
            m_bu.branch2.logit_conv2.weight,
        ):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().max().item(), 0.0)

        # C2: conv3 receives grad=None and stays bit-for-bit unchanged under AdamW(wd=0.01).
        torch.manual_seed(503)
        m_c2 = controls.build("C2", months=2)
        m_c2.eval()
        before_c2 = {n: p.detach().clone() for n, p in m_c2.named_parameters()}
        opt_c2 = torch.optim.AdamW(m_c2.parameters(), lr=1e-2, weight_decay=0.01)
        loss_c2 = ((m_c2(x, month, wet) - target) ** 2).mean()
        loss_c2.backward()
        self.assertIsNone(m_c2.branch2.conv3.conv.weight.grad)
        self.assertIsNone(m_c2.branch2.conv3.conv.bias.grad)
        for param in (
            m_c2.branch2.conv1.conv.weight,
            m_c2.branch2.conv2.conv.weight,
            m_c2.branch2.conv4.weight,
        ):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().max().item(), 0.0)
        opt_c2.step()
        for pname, param in m_c2.named_parameters():
            if pname.startswith("branch2.conv3."):
                self.assertTrue(torch.equal(before_c2[pname], param), f"unexpected update for {pname}")
                self.assertNotIn(param, opt_c2.state, f"unexpected optimizer state for {pname}")
        c2_params_after = dict(m_c2.named_parameters())
        for pname in ("branch2.conv1.conv.weight", "branch2.conv2.conv.weight", "branch2.conv4.weight"):
            self.assertFalse(
                torch.equal(before_c2[pname], c2_params_after[pname]),
                f"expected update for {pname}",
            )

    def test_set_transfer_modes_dropout_validation_and_optimizer_steps(self) -> None:
        wet = _make_asymmetric_wet(batch=2)
        x, month, wet = _make_synthetic_inputs(batch=2, months=2, seed=61, wet=wet)
        target = torch.randn(2, ocean_models.NUM_LEADS)
        head_prefixes = tuple(f"{name}." for name in controls.HEAD_MODULE_NAMES)

        # Validation errors (without mutating existing requires_grad flags).
        m_err = controls.build("B0", months=2)
        m_err.head.weight.requires_grad_(False)
        err_flags_before = [p.requires_grad for p in m_err.parameters()]
        for bad_mode in ("backbone", "partial", "", None, 1):
            with self.assertRaises(ValueError):
                controls.set_transfer(m_err, bad_mode)
        self.assertEqual(err_flags_before, [p.requires_grad for p in m_err.parameters()])
        with self.assertRaises(TypeError):
            controls.set_transfer("not_a_module", "full")

        class _Incomplete(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lead_embed = nn.Embedding(4, 4)
                self.head = nn.Linear(4, 1)

        inc = _Incomplete()
        inc.head.weight.requires_grad_(False)
        inc_flags_before = [p.requires_grad for p in inc.parameters()]
        with self.assertRaises(ValueError):
            controls.set_transfer(inc, "head")
        self.assertEqual(inc_flags_before, [p.requires_grad for p in inc.parameters()])

        hu = ocean_models.build("Hu", months=2)
        hu.head.weight.requires_grad_(False)
        hu_flags_before = [p.requires_grad for p in hu.parameters()]
        with self.assertRaises(ValueError):
            controls.set_transfer(hu, "head")
        self.assertEqual(hu_flags_before, [p.requires_grad for p in hu.parameters()])

        for name in controls.VALID_MODELS:
            torch.manual_seed(600)
            model = controls.build(name, months=2)
            model.train()
            init_weights = {n: p.detach().clone() for n, p in model.named_parameters()}

            py_before = random.getstate()
            np_before = np.random.get_state()
            torch_before = torch.random.get_rng_state()

            controls.set_transfer(model, "head")

            self.assertEqual(py_before, random.getstate())
            _assert_numpy_rng_equal(self, np_before, np.random.get_state())
            self.assertTrue(torch.equal(torch_before, torch.random.get_rng_state()))

            for pname, param in model.named_parameters():
                expected = pname.startswith(head_prefixes)
                self.assertEqual(param.requires_grad, expected, f"{name}.{pname}")
                self.assertTrue(torch.equal(init_weights[pname], param))

            # Verify train() keeps original dropout enabled across backbone and head.
            model.train()
            dropouts = [m for m in model.modules() if isinstance(m, nn.Dropout)]
            self.assertGreater(len(dropouts), 0)
            for drop in dropouts:
                self.assertTrue(drop.training)
                self.assertEqual(drop.p, ocean_models.DROPOUT)

            # Verify backbone dropout is genuinely stochastic even while frozen.
            captured_backbone: list[torch.Tensor] = []
            hook = model.axial_blocks[0].register_forward_hook(
                lambda _m, _i, out: captured_backbone.append(out.detach().clone())
            )
            try:
                with torch.no_grad():
                    torch.manual_seed(701)
                    _ = model(x, month, wet)
                    torch.manual_seed(702)
                    _ = model(x, month, wet)
            finally:
                hook.remove()
            self.assertFalse(torch.equal(captured_backbone[0], captured_backbone[1]))

            # Verify eval() state is preserved when toggling set_transfer.
            model.eval()
            controls.set_transfer(model, "head")
            self.assertFalse(model.training)
            self.assertTrue(all(not m.training for m in dropouts))

            # Head-only optimizer step updates only the 5 head modules even when
            # all parameters are passed to AdamW with non-zero weight decay.
            model.train()
            opt_head = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01)
            loss = ((model(x, month, wet) - target) ** 2).mean()
            loss.backward()
            opt_head.step()

            for pname, param in model.named_parameters():
                if not pname.startswith(head_prefixes):
                    self.assertTrue(
                        torch.equal(init_weights[pname], param),
                        f"frozen parameter changed in head mode: {name}.{pname}",
                    )
                    self.assertNotIn(param, opt_head.state, f"unexpected state for {name}.{pname}")
            for mod_name in controls.HEAD_MODULE_NAMES:
                changed = any(
                    not torch.equal(init_weights[pname], param)
                    for pname, param in model.named_parameters()
                    if pname.startswith(f"{mod_name}.")
                )
                self.assertTrue(changed, f"head module did not update: {name}.{mod_name}")

            # Full mode re-enables all parameters and updates active backbone params
            # while keeping detached/bypassed params bit-for-bit unchanged under wd>0.
            controls.set_transfer(model, "full")
            self.assertTrue(all(p.requires_grad for p in model.parameters()))
            before_full = {n: p.detach().clone() for n, p in model.named_parameters()}
            opt_full = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01)
            opt_full.zero_grad()
            loss_full = ((model(x, month, wet) - target) ** 2).mean()
            loss_full.backward()
            opt_full.step()

            must_update = ["branch1.conv1.conv.weight", "fuse_conv.weight"]
            if name in ("B", "B0", "BU"):
                must_update.append("branch2.proj_local.weight")
                if name in ("B", "BU"):
                    must_update.extend(["branch2.proj_write.weight", "branch2.token_attn.qkv.weight"])
            else:
                must_update.extend(["branch2.conv1.conv.weight", "branch2.conv2.conv.weight", "branch2.conv4.weight"])
            params_after = dict(model.named_parameters())
            for pname in must_update:
                self.assertFalse(
                    torch.equal(before_full[pname], params_after[pname]),
                    f"active backbone param did not update in full mode: {name}.{pname}",
                )
            if name == "B0":
                for pname, param in params_after.items():
                    if pname.startswith(("branch2.proj_write.", "branch2.token_attn.", "branch2.logit_conv1.", "branch2.logit_conv2.")):
                        self.assertIsNone(param.grad, f"expected grad=None in full mode for B0.{pname}")
                        self.assertTrue(torch.equal(before_full[pname], param), f"B0 inactive param drifted: {pname}")
                        self.assertNotIn(param, opt_full.state)
            elif name == "C2":
                for pname, param in params_after.items():
                    if pname.startswith("branch2.conv3."):
                        self.assertIsNone(param.grad, f"expected grad=None in full mode for C2.{pname}")
                        self.assertTrue(torch.equal(before_full[pname], param), f"C2 bypassed param drifted: {pname}")
                        self.assertNotIn(param, opt_full.state)

    def test_state_dict_roundtrip_in_memory_and_cross_load(self) -> None:
        wet = _make_asymmetric_wet(batch=2)
        x, month, wet = _make_synthetic_inputs(batch=2, months=2, seed=71, wet=wet)
        target = torch.randn(2, ocean_models.NUM_LEADS)

        for base_name, ctrl_name in (("B", "B0"), ("B", "BU"), ("C", "C2")):
            torch.manual_seed(800)
            ctrl = controls.build(ctrl_name, months=2)
            controls.set_transfer(ctrl, "full")
            opt = torch.optim.AdamW(ctrl.parameters(), lr=5e-3, weight_decay=0.0)
            loss = ((ctrl(x, month, wet) - target) ** 2).mean()
            loss.backward()
            opt.step()

            ctrl.eval()
            with torch.no_grad():
                expected_out = ctrl(x, month, wet)
            saved_sd = {k: v.detach().clone() for k, v in ctrl.state_dict().items()}

            buf = io.BytesIO()
            torch.save(ctrl.state_dict(), buf)
            buf.seek(0)
            loaded_sd = torch.load(buf, weights_only=True)

            # Strict reload into same control class.
            reloaded = controls.build(ctrl_name, months=2)
            reloaded.load_state_dict(loaded_sd, strict=True)
            reloaded.eval()
            for key, val in reloaded.state_dict().items():
                self.assertTrue(torch.equal(saved_sd[key], val), f"{ctrl_name}.{key}")
            with torch.no_grad():
                self.assertTrue(torch.equal(expected_out, reloaded(x, month, wet)))

            # Strict cross-load control -> base and base -> control.
            base = controls.build(base_name, months=2)
            base.load_state_dict(loaded_sd, strict=True)
            for key, val in base.state_dict().items():
                self.assertTrue(torch.equal(saved_sd[key], val), f"{base_name}.{key}")

            buf_base = io.BytesIO()
            torch.save(base.state_dict(), buf_base)
            buf_base.seek(0)
            ctrl_from_base = controls.build(ctrl_name, months=2)
            ctrl_from_base.load_state_dict(torch.load(buf_base, weights_only=True), strict=True)
            for key, val in ctrl_from_base.state_dict().items():
                self.assertTrue(torch.equal(saved_sd[key], val), f"{ctrl_name}<-{base_name}.{key}")

    def test_deepcopy_and_pickle_roundtrip(self) -> None:
        wet = _make_asymmetric_wet(batch=2)
        x, month, wet = _make_synthetic_inputs(batch=2, months=2, seed=81, wet=wet)

        for name in ("B0", "BU", "C2"):
            torch.manual_seed(850)
            model = controls.build(name, months=2)
            model.eval()
            with torch.no_grad():
                expected = model(x, month, wet)
            ref_sd = model.state_dict()

            for clone in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
                self.assertEqual(clone.model_name, name)
                self.assertIs(type(clone.branch2), type(model.branch2))
                clone_sd = clone.state_dict()
                self.assertEqual(list(ref_sd.keys()), list(clone_sd.keys()))
                for key in ref_sd:
                    self.assertTrue(torch.equal(ref_sd[key], clone_sd[key]), f"{name}.{key}")
                clone.eval()
                with torch.no_grad():
                    self.assertTrue(torch.equal(expected, clone(x, month, wet)))
                if name in ("B0", "BU"):
                    gather, write = clone.region_weights(x, month, wet)
                    self.assertEqual(
                        gather.shape,
                        (2, 2, ocean_models.NUM_REGIONS, ocean_models.GRID_LAT, ocean_models.GRID_LON),
                    )
                    self.assertEqual(write.shape, gather.shape)

    def test_rng_guard_restores_external_state(self) -> None:
        random.seed(900)
        np.random.seed(901)
        torch.manual_seed(902)

        py_before = random.getstate()
        np_before = np.random.get_state()
        torch_before = torch.random.get_rng_state()

        with _preserve_rng():
            _ = random.random()
            _ = np.random.rand(4)
            _ = torch.randn(4)
            m = controls.build("BU", months=2)
            controls.set_transfer(m, "head")
            m.train()
            x, month, wet = _make_synthetic_inputs(batch=1, months=2, seed=903)
            out = m(x, month, wet)
            (out ** 2).mean().backward()

        self.assertEqual(py_before, random.getstate())
        _assert_numpy_rng_equal(self, np_before, np.random.get_state())
        self.assertTrue(torch.equal(torch_before, torch.random.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
