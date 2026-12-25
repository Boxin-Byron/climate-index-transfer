"""Unit tests for HorizonNet and its components (models/horizon.py)."""
import itertools
import os
import sys
import unittest

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:
    torch = None

if torch is not None:
    _REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

    from models.horizon import (
        DECODER_HIDDEN_DIM,
        DROPOUT_P,
        EQ_GRID_SHAPE,
        EQ_LAT_SLICE,
        EQ_LON_SLICE,
        FEATURE_DIM,
        HorizonNet,
        INPUT_MONTHS,
        LEADS,
        LEAD_EMBED_DIM,
        LocalPacificEncoder,
        NUM_LEADS,
        PHASE_DIM,
        STATE_DIM,
        SharedHorizonDecoder,
        StateEncoder,
        append_monthly_diff,
        calendar_phase_features,
        count_parameters,
    )


ALL_CONFIGS = tuple(itertools.product((False, True), (False, True), (False, True)))


@unittest.skipIf(torch is None, "PyTorch is required to run HorizonNet tests")
class TestHorizonNet(unittest.TestCase):
    """Comprehensive CPU synthetic-tensor tests for HorizonNet."""

    def _make_inputs(self, batch_size=2, seed=42, origin_values=None):
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn(batch_size, INPUT_MONTHS, 2, 24, 72, generator=gen, dtype=torch.float32)
        states = torch.randn(
            batch_size, INPUT_MONTHS, STATE_DIM, generator=gen, dtype=torch.float32
        )
        if origin_values is None:
            origin = torch.arange(batch_size, dtype=torch.long) * 3
        else:
            origin = torch.tensor(origin_values, dtype=torch.long)
        return x, origin, states

    def test_forward_shapes_dtype_finiteness_all_configs(self):
        for local, state, season in ALL_CONFIGS:
            torch.manual_seed(7)
            model = HorizonNet(local=local, state=state, season=season).eval()
            for batch_size in (1, 2):
                x, origin, states = self._make_inputs(batch_size=batch_size, seed=10 + batch_size)
                with torch.no_grad():
                    out = model(x, origin, states)
                self.assertEqual(tuple(out.shape), (batch_size, NUM_LEADS))
                self.assertEqual(out.dtype, torch.float32)
                self.assertTrue(torch.isfinite(out).all().item())

        # Verify default season=True signature
        default_model = HorizonNet(True, False)
        self.assertTrue(default_model.season)
        self.assertIsNotNone(default_model.input_phase)
        self.assertIsNotNone(default_model.decoder.fc1_phase)

    def test_dropout_placement_and_train_eval_behavior(self):
        for local, state, season in ALL_CONFIGS:
            model = HorizonNet(local=local, state=state, season=season)
            all_dropouts = [m for m in model.modules() if isinstance(m, nn.Dropout)]
            active_dropouts = [m for m in all_dropouts if m.p > 0.0]
            self.assertEqual(len(active_dropouts), 2)
            self.assertIs(active_dropouts[0], model.input_dropout)
            self.assertIs(active_dropouts[1], model.temporal_dropout)
            for drop in active_dropouts:
                self.assertEqual(drop.p, DROPOUT_P)
            for drop in all_dropouts:
                if drop not in active_dropouts:
                    self.assertEqual(drop.p, 0.0)
            self.assertEqual(model.temporal.encoder.layers[0].self_attn.dropout, 0.0)

        torch.manual_seed(11)
        model = HorizonNet(local=True, state=True, season=True)
        x, origin, states = self._make_inputs(batch_size=2, seed=12)

        # Deterministic in eval mode
        model.eval()
        with torch.no_grad():
            eval_out1 = model(x, origin, states)
            eval_out2 = model(x, origin, states)
        self.assertTrue(torch.equal(eval_out1, eval_out2))

        # Stochastic in train mode across draws, reproducible under same seed
        model.train()
        torch.manual_seed(100)
        train_out1 = model(x, origin, states)
        train_out2 = model(x, origin, states)
        self.assertFalse(torch.equal(train_out1, train_out2))

        torch.manual_seed(100)
        train_out1_repeat = model(x, origin, states)
        self.assertTrue(torch.equal(train_out1, train_out1_repeat))

    def test_disabled_state_branch_non_leakage_and_zero_equivalence(self):
        x, origin, states = self._make_inputs(batch_size=2, seed=21)

        torch.manual_seed(22)
        model_off = HorizonNet(local=True, state=False, season=True).eval()
        self.assertIsNone(model_off.state_branch)
        self.assertIsNone(model_off.decoder.fc1_state)

        with torch.no_grad():
            ref_out = model_off(x, origin, states)
            huge_states = torch.full_like(states, 1e30)
            nan_states = torch.full_like(states, float("nan"))
            inf_states = torch.full_like(states, float("inf"))
            out_huge = model_off(x, origin, huge_states)
            out_nan = model_off(x, origin, nan_states)
            out_inf = model_off(x, origin, inf_states)

        self.assertTrue(torch.isfinite(out_nan).all().item())
        self.assertTrue(torch.equal(ref_out, out_huge))
        self.assertTrue(torch.equal(ref_out, out_nan))
        self.assertTrue(torch.equal(ref_out, out_inf))

        # No autograd attachment when state=False
        states_grad = states.clone().detach().requires_grad_(True)
        out = model_off(x, origin, states_grad)
        out.pow(2).mean().backward()
        self.assertIsNone(states_grad.grad)

        # Zeroing state_branch output and decoder.fc1_state matches state=False under same seed
        torch.manual_seed(22)
        model_on = HorizonNet(local=True, state=True, season=True).eval()
        with torch.no_grad():
            model_on.state_branch.fc2.weight.zero_()
            model_on.state_branch.fc2.bias.zero_()
            model_on.decoder.fc1_state.weight.zero_()
            zeroed_out = model_on(x, origin, states)
        self.assertTrue(torch.equal(ref_out, zeroed_out))

    def test_direct_state_bypass_uses_origin_month_and_tendency(self):
        x, origin, states = self._make_inputs(batch_size=2, seed=25)
        torch.manual_seed(26)
        model = HorizonNet(local=False, state=True, season=False).eval()
        with torch.no_grad():
            # Disable temporal state_branch so only the direct decoder bypass carries state info
            model.state_branch.fc2.weight.zero_()
            model.state_branch.fc2.bias.zero_()

            base_out = model(x, origin, states)

            # Perturbing t=0 should NOT affect bypass [states[:, 2], states[:, 2] - states[:, 1]]
            s_t0 = states.clone()
            s_t0[:, 0, :] += 5.0
            self.assertTrue(torch.equal(base_out, model(x, origin, s_t0)))

            # Perturbing t=1 changes tendency (states[:, 2] - states[:, 1]) -> output changes
            s_t1 = states.clone()
            s_t1[:, 1, :] += 5.0
            self.assertFalse(torch.equal(base_out, model(x, origin, s_t1)))

            # Perturbing t=2 changes both state and tendency -> output changes
            s_t2 = states.clone()
            s_t2[:, 2, :] += 5.0
            self.assertFalse(torch.equal(base_out, model(x, origin, s_t2)))

    def test_disabled_season_branch_non_leakage_and_zero_equivalence(self):
        x, origin, states = self._make_inputs(batch_size=2, seed=31, origin_values=[0, 5])

        torch.manual_seed(32)
        model_off = HorizonNet(local=True, state=True, season=False).eval()
        self.assertIsNone(model_off.input_phase)
        self.assertIsNone(model_off.decoder.fc1_phase)

        with torch.no_grad():
            ref_out = model_off(x, origin, states)
            for alt_origin in ([3, 9], [11, 24], [-100, 999999]):
                alt = torch.tensor(alt_origin, dtype=torch.long)
                self.assertTrue(torch.equal(ref_out, model_off(x, alt, states)))

        # Zeroing input_phase and decoder.fc1_phase in season=True matches season=False
        torch.manual_seed(32)
        model_on = HorizonNet(local=True, state=True, season=True).eval()
        with torch.no_grad():
            model_on.input_phase.weight.zero_()
            model_on.decoder.fc1_phase.weight.zero_()
            zeroed_out = model_on(x, origin, states)
        self.assertTrue(torch.equal(ref_out, zeroed_out))

    def test_disabled_local_branch_non_leakage_and_zero_equivalence(self):
        x, origin, states = self._make_inputs(batch_size=2, seed=41)

        torch.manual_seed(42)
        model_off = HorizonNet(local=False, state=True, season=True).eval()
        self.assertIsNone(model_off.local_branch)

        torch.manual_seed(42)
        model_on = HorizonNet(local=True, state=True, season=True).eval()
        with torch.no_grad():
            ref_out = model_off(x, origin, states)
            model_on.local_branch.proj.weight.zero_()
            model_on.local_branch.proj.bias.zero_()
            zeroed_out = model_on(x, origin, states)
        self.assertTrue(torch.equal(ref_out, zeroed_out))

    def test_month_periodicity_semiannual_and_lead_variation(self):
        # Direct verification of calendar_phase_features
        months = torch.tensor([-2, -1, 0, 3, 6, 9, 12], dtype=torch.long)
        phase = calendar_phase_features(months)
        self.assertEqual(tuple(phase.shape), (7, PHASE_DIM))
        self.assertEqual(phase.dtype, torch.float32)

        # Exact modulo-12 bit-for-bit equality (including wrap-around and large offsets)
        self.assertTrue(torch.equal(phase, calendar_phase_features(months + 12)))
        self.assertTrue(torch.equal(phase, calendar_phase_features(months + 36)))
        self.assertTrue(torch.equal(phase, calendar_phase_features(months - 12)))

        # Check annual (period 12) and semiannual (period 6) harmonics
        expected_m0 = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float32)
        expected_m3 = torch.tensor([1.0, 0.0, 0.0, -1.0], dtype=torch.float32)
        expected_m6 = torch.tensor([0.0, -1.0, 0.0, 1.0], dtype=torch.float32)
        self.assertTrue(torch.allclose(phase[2], expected_m0, atol=1e-6))
        self.assertTrue(torch.allclose(phase[3], expected_m3, atol=1e-6))
        self.assertTrue(torch.allclose(phase[4], expected_m6, atol=1e-6))

        # End-to-end HorizonNet periodicity with origin=0 wrap-around
        x, _, states = self._make_inputs(batch_size=2, seed=51)
        torch.manual_seed(52)
        model = HorizonNet(local=True, state=True, season=True).eval()

        origin_base = torch.tensor([0, 1], dtype=torch.long)
        with torch.no_grad():
            y_base = model(x, origin_base, states)
            y_plus12 = model(x, origin_base + 12, states)
            y_plus36 = model(x, origin_base + 36, states)
            y_minus12 = model(x, origin_base - 12, states)
            y_plus3 = model(x, origin_base + 3, states)
            y_plus6 = model(x, origin_base + 6, states)

        self.assertTrue(torch.equal(y_base, y_plus12))
        self.assertTrue(torch.equal(y_base, y_plus36))
        self.assertTrue(torch.equal(y_base, y_minus12))
        self.assertFalse(torch.equal(y_base, y_plus3))
        self.assertFalse(torch.equal(y_base, y_plus6))

        # Leads 2..23 produce distinct predictions and exact normalized range [-1, 1]
        self.assertEqual(tuple(model.decoder.leads.tolist()), LEADS)
        self.assertAlmostEqual(model.decoder.norm_leads[0, 0].item(), -1.0, places=6)
        self.assertAlmostEqual(model.decoder.norm_leads[-1, 0].item(), 1.0, places=6)
        self.assertGreater(y_base[0].std().item(), 1e-4)
        self.assertGreater(len(set(round(v, 6) for v in y_base[0].tolist())), 1)

        # Verify semiannual component actively drives HorizonNet when annual weights are zeroed
        with torch.no_grad():
            model.input_phase.weight[:, :2].zero_()
            model.decoder.fc1_phase.weight[:, :2].zero_()
            y_semi_0 = model(x, torch.tensor([0, 2], dtype=torch.long), states)
            y_semi_6 = model(x, torch.tensor([6, 8], dtype=torch.long), states)
            y_semi_3 = model(x, torch.tensor([3, 5], dtype=torch.long), states)
        self.assertTrue(torch.allclose(y_semi_0, y_semi_6, atol=1e-5, rtol=0.0))
        self.assertGreater((y_semi_0 - y_semi_3).abs().max().item(), 1e-4)

    def test_gradient_flow_all_configs(self):
        target_gen = torch.Generator().manual_seed(61)
        target = torch.randn(2, NUM_LEADS, generator=target_gen, dtype=torch.float32)

        for cfg_idx, (local, state, season) in enumerate(ALL_CONFIGS):
            torch.manual_seed(70 + cfg_idx)
            model = HorizonNet(local=local, state=state, season=season).eval()
            x, origin, states_raw = self._make_inputs(
                batch_size=2, seed=80 + cfg_idx, origin_values=[0, 5]
            )
            states = states_raw.clone().detach().requires_grad_(True)

            pred = model(x, origin, states)
            loss = F.mse_loss(pred, target)
            loss.backward()

            checked_complex = 0
            checked_pos_emb = False
            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, f"Missing grad for {name} in {(local, state, season)}")
                if param.is_complex():
                    checked_complex += 1
                    self.assertTrue(torch.isfinite(param.grad.real).all().item(), name)
                    self.assertTrue(torch.isfinite(param.grad.imag).all().item(), name)
                    self.assertGreater(param.grad.real.abs().sum().item(), 0.0, name)
                    self.assertGreater(param.grad.imag.abs().sum().item(), 0.0, name)
                else:
                    self.assertTrue(torch.isfinite(param.grad).all().item(), name)
                    self.assertGreater(param.grad.abs().sum().item(), 0.0, name)
                if name.endswith("pos_embedding"):
                    checked_pos_emb = True

            self.assertEqual(checked_complex, 4)
            self.assertTrue(checked_pos_emb)

            if state:
                self.assertIsNotNone(states.grad)
                self.assertTrue(torch.isfinite(states.grad).all().item())
                for month_idx in range(INPUT_MONTHS):
                    self.assertGreater(states.grad[:, month_idx, :].abs().sum().item(), 0.0)
            else:
                self.assertIsNone(states.grad)

        # Also check finite gradients in train mode with active dropout
        torch.manual_seed(99)
        train_model = HorizonNet(local=True, state=True, season=True).train()
        x, origin, states = self._make_inputs(batch_size=2, seed=101, origin_values=[2, 7])
        loss = F.mse_loss(train_model(x, origin, states), target)
        loss.backward()
        for name, param in train_model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            if param.is_complex():
                self.assertTrue(torch.isfinite(param.grad.real).all().item(), name)
                self.assertTrue(torch.isfinite(param.grad.imag).all().item(), name)
            else:
                self.assertTrue(torch.isfinite(param.grad).all().item(), name)

    def test_invalid_constructor_and_input_validation(self):
        # Invalid constructor flags (must be strict bool)
        for bad in (0, 1, "True", None, 1.0):
            with self.assertRaises(ValueError):
                HorizonNet(local=bad, state=False, season=True)
            with self.assertRaises(ValueError):
                HorizonNet(local=False, state=bad, season=True)
            with self.assertRaises(ValueError):
                HorizonNet(local=False, state=False, season=bad)

        # Validate inputs strictly even when local=False, state=False, season=False
        model = HorizonNet(local=False, state=False, season=False).eval()
        x, origin, states = self._make_inputs(batch_size=2, seed=111)

        # Invalid x
        bad_xs = [
            None,
            x.tolist(),
            x.to(dtype=torch.float64),
            x.to(dtype=torch.int64),
            x[0],  # 4D
            x.unsqueeze(0),  # 6D
            torch.zeros(0, INPUT_MONTHS, 2, 24, 72, dtype=torch.float32),  # B=0
            torch.zeros(2, 6, 2, 24, 72, dtype=torch.float32),  # wrong T
            torch.zeros(2, INPUT_MONTHS, 1, 24, 72, dtype=torch.float32),  # wrong C
            torch.zeros(2, INPUT_MONTHS, 2, 20, 72, dtype=torch.float32),  # wrong lat
            torch.zeros(2, INPUT_MONTHS, 2, 24, 70, dtype=torch.float32),  # wrong lon
        ]
        for bad_x in bad_xs:
            with self.assertRaises(ValueError):
                model(bad_x, origin, states)

        # Invalid origin
        bad_origins = [
            None,
            [0, 3],
            origin.to(dtype=torch.int32),
            origin.to(dtype=torch.float32),
            torch.tensor([True, False], dtype=torch.bool),
            torch.tensor(0, dtype=torch.long),  # 0D
            origin.unsqueeze(1),  # 2D
            torch.zeros(3, dtype=torch.long),  # batch mismatch
        ]
        for bad_origin in bad_origins:
            with self.assertRaises(ValueError):
                model(x, bad_origin, states)

        # Invalid states
        bad_states = [
            None,
            states.tolist(),
            states.to(dtype=torch.float64),
            states.to(dtype=torch.int64),
            states[:, 0, :],  # 2D
            states.unsqueeze(-1),  # 4D
            torch.zeros(3, INPUT_MONTHS, STATE_DIM, dtype=torch.float32),  # batch mismatch
            torch.zeros(2, 2, STATE_DIM, dtype=torch.float32),  # wrong T
            torch.zeros(2, INPUT_MONTHS, STATE_DIM + 1, dtype=torch.float32),  # wrong D
        ]
        for bad_state in bad_states:
            with self.assertRaises(ValueError):
                model(x, origin, bad_state)

        # Device mismatch validation (using meta device when supported)
        try:
            meta_origin = torch.empty(2, dtype=torch.long, device="meta")
            meta_states = torch.empty(2, INPUT_MONTHS, STATE_DIM, dtype=torch.float32, device="meta")
        except RuntimeError:
            meta_origin = None
            meta_states = None
        if meta_origin is not None:
            with self.assertRaises(ValueError):
                model(x, meta_origin, states)
            with self.assertRaises(ValueError):
                model(x, origin, meta_states)

    def test_local_pacific_region_and_causal_monthly_diff(self):
        # Exact coordinate bounds on lat=-55:5:60 (24) and lon=0:5:355 (72)
        lat = torch.arange(-55, 65, 5, dtype=torch.long)
        lon = torch.arange(0, 360, 5, dtype=torch.long)
        self.assertEqual(len(lat), 24)
        self.assertEqual(len(lon), 72)

        eq_lat = lat[EQ_LAT_SLICE]
        eq_lon = lon[EQ_LON_SLICE]
        self.assertEqual(eq_lat.tolist(), [-10, -5, 0, 5, 10])
        self.assertEqual(len(eq_lon), 33)
        self.assertEqual(eq_lon[0].item(), 120)
        self.assertEqual(eq_lon[-1].item(), 280)
        self.assertEqual((len(eq_lat), len(eq_lon)), EQ_GRID_SHAPE)

        # Verify no spatial pooling layers in LocalPacificEncoder
        torch.manual_seed(121)
        local_enc = LocalPacificEncoder(out_dim=FEATURE_DIM).eval()
        pooling_types = (nn.AvgPool2d, nn.MaxPool2d, nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d)
        self.assertFalse(any(isinstance(m, pooling_types) for m in local_enc.modules()))

        x, _, states = self._make_inputs(batch_size=2, seed=122)
        with torch.no_grad():
            base_local = local_enc(x)
        self.assertEqual(tuple(base_local.shape), (2, INPUT_MONTHS, FEATURE_DIM))

        # Bit-for-bit invariance to perturbations strictly outside equatorial Pacific box
        x_outside = x.clone()
        x_outside[:, :, :, :9, :] += 10.0
        x_outside[:, :, :, 14:, :] -= 10.0
        x_outside[:, :, :, :, :24] += 7.0
        x_outside[:, :, :, :, 57:] -= 7.0
        with torch.no_grad():
            self.assertTrue(torch.equal(base_local, local_enc(x_outside)))

        # Strictly sensitive on all 4 boundaries, 4 corners, and interior
        sensitive_points = [
            (9, 40),   # south boundary (-10)
            (13, 40),  # north boundary (+10)
            (11, 24),  # west boundary (120E)
            (11, 56),  # east boundary (280E)
            (9, 24),   # SW corner
            (9, 56),   # SE corner
            (13, 24),  # NW corner
            (13, 56),  # NE corner
            (11, 40),  # interior (0, 200E)
        ]
        for lat_idx, lon_idx in sensitive_points:
            x_pert = x.clone()
            x_pert[:, :, :, lat_idx, lon_idx] += 2.5
            with torch.no_grad():
                pert_out = local_enc(x_pert)
            self.assertFalse(
                torch.equal(base_local, pert_out),
                f"LocalPacificEncoder insensitive at (lat={lat_idx}, lon={lon_idx})",
            )

        # Direct verification of append_monthly_diff exact values (3D and 5D)
        for seq in (states, x[:, :, :, EQ_LAT_SLICE, EQ_LON_SLICE]):
            c = seq.shape[2]
            out = append_monthly_diff(seq)
            self.assertEqual(out.shape[2], 2 * c)
            self.assertTrue(torch.equal(out[:, :, :c], seq))
            self.assertTrue(torch.equal(out[:, 0, c:], torch.zeros_like(seq[:, 0])))
            self.assertTrue(torch.equal(out[:, 1, c:], seq[:, 1] - seq[:, 0]))
            self.assertTrue(torch.equal(out[:, 2, c:], seq[:, 2] - seq[:, 1]))

        # Causal checks on LocalPacificEncoder
        with torch.no_grad():
            x_t2 = x.clone()
            x_t2[:, 2] += 3.0
            out_t2 = local_enc(x_t2)
            self.assertTrue(torch.equal(base_local[:, :2], out_t2[:, :2]))
            self.assertFalse(torch.equal(base_local[:, 2], out_t2[:, 2]))

            x_t1 = x.clone()
            x_t1[:, 1] += 3.0
            out_t1 = local_enc(x_t1)
            self.assertTrue(torch.equal(base_local[:, 0], out_t1[:, 0]))
            self.assertFalse(torch.equal(base_local[:, 1], out_t1[:, 1]))
            self.assertFalse(torch.equal(base_local[:, 2], out_t1[:, 2]))

            x_t0 = x.clone()
            x_t0[:, 0] += 3.0
            out_t0 = local_enc(x_t0)
            self.assertFalse(torch.equal(base_local[:, 0], out_t0[:, 0]))
            self.assertFalse(torch.equal(base_local[:, 1], out_t0[:, 1]))
            self.assertTrue(torch.equal(base_local[:, 2], out_t0[:, 2]))

        # Causal checks on StateEncoder
        torch.manual_seed(123)
        state_enc = StateEncoder(state_dim=STATE_DIM, out_dim=FEATURE_DIM).eval()
        with torch.no_grad():
            base_state = state_enc(states)

            s_t2 = states.clone()
            s_t2[:, 2] += 3.0
            out_s_t2 = state_enc(s_t2)
            self.assertTrue(torch.equal(base_state[:, :2], out_s_t2[:, :2]))
            self.assertFalse(torch.equal(base_state[:, 2], out_s_t2[:, 2]))

            s_t1 = states.clone()
            s_t1[:, 1] += 3.0
            out_s_t1 = state_enc(s_t1)
            self.assertTrue(torch.equal(base_state[:, 0], out_s_t1[:, 0]))
            self.assertFalse(torch.equal(base_state[:, 1], out_s_t1[:, 1]))
            self.assertFalse(torch.equal(base_state[:, 2], out_s_t1[:, 2]))

            s_t0 = states.clone()
            s_t0[:, 0] += 3.0
            out_s_t0 = state_enc(s_t0)
            self.assertFalse(torch.equal(base_state[:, 0], out_s_t0[:, 0]))
            self.assertFalse(torch.equal(base_state[:, 1], out_s_t0[:, 1]))
            self.assertTrue(torch.equal(base_state[:, 2], out_s_t0[:, 2]))

    def test_initialization_alignment_and_parameter_counts(self):
        models = {}
        for cfg in ALL_CONFIGS:
            torch.manual_seed(2025)
            models[cfg] = HorizonNet(local=cfg[0], state=cfg[1], season=cfg[2])

        ref_model = models[(True, True, True)]
        ref_params = dict(ref_model.named_parameters())

        expected_counts = {
            (False, False, False): 78739,
            (False, False, True): 79123,
            (False, True, False): 81747,
            (False, True, True): 82131,
            (True, False, False): 95126,
            (True, False, True): 95510,
            (True, True, False): 98134,
            (True, True, True): 98518,
        }

        for cfg, model in models.items():
            local, state, season = cfg
            params = dict(model.named_parameters())
            state_keys = set(model.state_dict().keys())

            # Every enabled parameter is bit-for-bit identical to the full model under same seed
            for name, param in params.items():
                self.assertIn(name, ref_params)
                self.assertTrue(
                    torch.equal(param, ref_params[name]),
                    f"Init mismatch for {name} in config {cfg}",
                )

            # Disabled modules contribute zero keys/parameters
            if not local:
                self.assertFalse(any(k.startswith("local_branch.") for k in state_keys))
            if not state:
                self.assertFalse(any(k.startswith("state_branch.") for k in state_keys))
                self.assertFalse(any(k.startswith("decoder.fc1_state.") for k in state_keys))
            if not season:
                self.assertFalse(any(k.startswith("input_phase.") for k in state_keys))
                self.assertFalse(any(k.startswith("decoder.fc1_phase.") for k in state_keys))

            # Enabled shared submodules have identical parameter counts across all configs
            self.assertEqual(count_parameters(model.fno), count_parameters(ref_model.fno))
            self.assertEqual(
                count_parameters(model.temporal), count_parameters(ref_model.temporal)
            )
            self.assertEqual(
                count_parameters(model.decoder.lead_embedding),
                NUM_LEADS * LEAD_EMBED_DIM,
            )
            self.assertEqual(
                count_parameters(model.decoder.fc1_base),
                DECODER_HIDDEN_DIM * (FEATURE_DIM + LEAD_EMBED_DIM + 1) + DECODER_HIDDEN_DIM,
            )
            self.assertEqual(
                count_parameters(model.decoder.fc2),
                DECODER_HIDDEN_DIM + 1,
            )

            # Exact total real-equivalent parameter count
            total_real = count_parameters(model, real_equivalent=True)
            self.assertEqual(total_real, expected_counts[cfg])

        full_total = count_parameters(ref_model, real_equivalent=True)
        self.assertGreater(full_total, 50000)
        self.assertLess(full_total, 150000)
        self.assertIsInstance(ref_model.decoder, SharedHorizonDecoder)


if __name__ == "__main__":
    unittest.main()
