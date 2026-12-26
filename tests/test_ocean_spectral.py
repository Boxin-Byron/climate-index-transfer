"""FFT-free complex128 reference and gradient checks for SpectralConv2dLayer."""

from __future__ import annotations

import math
import unittest
from typing import Optional

try:
    import torch
    import torch.nn.functional as F
    from ocean.models import SpectralConv2dLayer
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised when torch is absent
    torch = F = SpectralConv2dLayer = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


def explicit_spectral_conv2d_reference(
    layer: object, x: torch.Tensor, valid_mask: torch.Tensor, *,
    w_pos: Optional[torch.Tensor] = None, w_neg: Optional[torch.Tensor] = None,
    bypass_weight: Optional[torch.Tensor] = None, bypass_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Evaluate SpectralConv2dLayer in float64/complex128 without any FFT API.

    Keyword overrides replace parameters without mutating ``layer``, enabling
    float64 autograd onto independent leaf copies. Modes ``0..modes_lat-1`` and
    ``-modes_lat..-1`` are kept unconstrained (no Hermitian tie at ``k_lon=0``).
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for explicit_spectral_conv2d_reference")
    ch, m_lat, m_lon, lat_pad = (int(getattr(layer, k)) for k in ("channels", "modes_lat", "modes_lon", "lat_pad"))
    if x.ndim != 4 or not x.is_floating_point() or valid_mask.ndim != 4 or valid_mask.is_complex():
        raise ValueError("x must be a 4D float tensor and valid_mask must be a 4D non-complex tensor")
    n, c, h, w = x.shape
    h_pad = h + 2 * lat_pad
    if c != ch or h < 1 or w < 1 or lat_pad < 0 or m_lat < 1 or 2 * m_lat > h_pad or not (1 <= m_lon <= w // 2 + 1):
        raise ValueError(f"Incompatible shape/modes: x={tuple(x.shape)}, modes=({m_lat}, {m_lon}), lat_pad={lat_pad}")
    if valid_mask.shape[0] not in (1, n) or valid_mask.shape[1] not in (1, c) or valid_mask.shape[2:] != (h, w):
        raise ValueError(f"Incompatible valid_mask shape {tuple(valid_mask.shape)} for x {tuple(x.shape)}")

    dev, kw = x.device, {"device": x.device, "dtype": torch.float64}
    x_t, mask_t = x.to(**kw), valid_mask.to(**kw)
    wp = (layer.w_pos if w_pos is None else w_pos).to(**kw)  # type: ignore[attr-defined]
    wn = (layer.w_neg if w_neg is None else w_neg).to(**kw)  # type: ignore[attr-defined]
    bw = (layer.bypass.weight if bypass_weight is None else bypass_weight).to(**kw)  # type: ignore[attr-defined]
    bb_src = layer.bypass.bias if bypass_bias is None else bypass_bias  # type: ignore[attr-defined]
    bb = None if bb_src is None else bb_src.to(**kw)
    exp_w = (ch, ch, m_lat, m_lon, 2)
    if (tuple(wp.shape) != exp_w or tuple(wn.shape) != exp_w
            or tuple(bw.shape) != (ch, ch, 1, 1) or (bb is not None and tuple(bb.shape) != (ch,))):
        raise ValueError("Incompatible spectral or bypass parameter shapes")

    r, col = torch.arange(h_pad, dtype=torch.float64, device=dev), torch.arange(w, dtype=torch.float64, device=dev)
    ang_pos = (2.0 * math.pi / h_pad) * torch.outer(torch.arange(m_lat, dtype=torch.float64, device=dev), r)
    ang_neg = (2.0 * math.pi / h_pad) * torch.outer(torch.arange(-m_lat, 0, dtype=torch.float64, device=dev), r)
    ang_lon = (2.0 * math.pi / w) * torch.outer(torch.arange(m_lon, dtype=torch.float64, device=dev), col)

    lat_pos = torch.complex(torch.cos(ang_pos), -torch.sin(ang_pos)) * (1.0 / math.sqrt(h_pad))
    lat_neg = torch.complex(torch.cos(ang_neg), -torch.sin(ang_neg)) * (1.0 / math.sqrt(h_pad))
    lon_fwd = torch.complex(torch.cos(ang_lon), -torch.sin(ang_lon)) * (1.0 / math.sqrt(w))
    lon_w = torch.full((m_lon,), 2.0, dtype=torch.float64, device=dev)
    lon_w[0] = 1.0
    if w % 2 == 0 and m_lon - 1 == w // 2:
        lon_w[-1] = 1.0

    x_pad = F.pad(x_t, (0, 0, lat_pad, lat_pad), mode="constant", value=0.0)
    x_lon = torch.matmul(x_pad.to(torch.complex128), lon_fwd.transpose(0, 1))
    out_pos = torch.einsum("nihw,iohw->nohw", torch.matmul(lat_pos, x_lon), torch.view_as_complex(wp.contiguous()))
    out_neg = torch.einsum("nihw,iohw->nohw", torch.matmul(lat_neg, x_lon), torch.view_as_complex(wn.contiguous()))
    # Complex latitude inverse over + and - modes first, then real-weighted longitude sum.
    z = torch.matmul(lat_pos.transpose(0, 1).conj(), out_pos) + torch.matmul(lat_neg.transpose(0, 1).conj(), out_neg)
    spec = torch.matmul(z, lon_fwd.conj() * lon_w[:, None]).real
    if lat_pad > 0:
        spec = spec[:, :, lat_pad:-lat_pad, :]

    bypass = torch.einsum("nihw,oi->nohw", x_t, bw[:, :, 0, 0])
    if bb is not None:
        bypass = bypass + bb.view(1, -1, 1, 1)
    return (x_t + F.silu(spec + bypass)) * mask_t


def _make_asymmetric_mask(batch: int, height: int = 24, width: int = 72) -> torch.Tensor:
    mask = torch.ones((batch, 1, height, width), dtype=torch.float32)
    for r, c in ((slice(0, 2), slice(None)), (slice(height - 1, height), slice(5, 19)), (slice(7, 11), slice(0, 3)),
                 (slice(13, 18), slice(width - 2, width)), (slice(6, 10), slice(21, 29)), (slice(15, 20), slice(44, 53))):
        mask[:, :, r, c] = 0.0
    if batch > 1:
        mask[1, :, 3:6, 58:65] = 0.0
    return mask


@unittest.skipUnless(_TORCH_AVAILABLE, "PyTorch is not installed")
class TestOceanSpectral(unittest.TestCase):
    def _assert_close(
        self, actual: Optional[torch.Tensor], expected: Optional[torch.Tensor], label: str, rtol: float = 1e-4, atol: float = 1e-5
    ) -> None:
        self.assertTrue(actual is not None and expected is not None, f"{label}: missing tensor")
        a, e = actual.detach().to(dtype=torch.float64), expected.detach().to(dtype=torch.float64)
        self.assertTrue(torch.isfinite(a).all().item() and torch.isfinite(e).all().item(), f"{label}: non-finite")
        diff = (a - e).abs()
        max_abs, max_rel = float(diff.max()), float((diff / e.abs().clamp_min(1e-12)).max())
        self.assertTrue(torch.allclose(a, e, rtol=rtol, atol=atol), f"{label}: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}")

    def test_default_spectral_layer_forward_and_gradients(self) -> None:
        gen = torch.Generator().manual_seed(202604)
        with torch.random.fork_rng(devices=[]):
            layer = SpectralConv2dLayer()
        self.assertEqual((layer.channels, layer.modes_lat, layer.modes_lon, layer.lat_pad), (8, 6, 8, 4))
        self.assertIsNotNone(layer.bypass.bias)
        scale = 1.0 / (layer.channels * math.sqrt(2.0))
        with torch.no_grad():
            for p in (layer.w_pos, layer.w_neg, layer.bypass.weight, layer.bypass.bias):
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * scale)
        saved = {name: p.detach().clone() for name, p in layer.named_parameters()}

        x_base = torch.randn((2, 8, 24, 72), generator=gen, dtype=torch.float32)
        mask, proj = _make_asymmetric_mask(2), torch.randn((2, 8, 24, 72), generator=gen, dtype=torch.float32)
        x_f32 = x_base.clone().requires_grad_(True)
        out_f32 = layer(x_f32, mask)

        x_ref, wp_ref, wn_ref, bw_ref, bb_ref = (
            t.detach().to(dtype=torch.float64).requires_grad_(True)
            for t in (x_base, layer.w_pos, layer.w_neg, layer.bypass.weight, layer.bypass.bias)
        )
        out_ref = explicit_spectral_conv2d_reference(
            layer, x_ref, mask, w_pos=wp_ref, w_neg=wn_ref, bypass_weight=bw_ref, bypass_bias=bb_ref)

        dry = (mask == 0.0).expand_as(out_f32)
        self.assertTrue(torch.equal(out_f32[dry], torch.zeros_like(out_f32[dry]))
                        and torch.equal(out_ref[dry], torch.zeros_like(out_ref[dry])))
        self._assert_close(out_f32, out_ref, "forward")

        proj_f64 = proj.to(dtype=torch.float64)
        loss_f32, loss_ref = (out_f32 * proj).sum(), (out_ref * proj_f64).sum()
        l1_loss = float((out_ref.detach().abs() * proj_f64.abs()).sum().item())
        self._assert_close(loss_f32, loss_ref, "loss", rtol=1e-4, atol=max(1e-3, 1e-6 * l1_loss))
        loss_f32.backward()
        loss_ref.backward()

        for pg, rg in ((x_f32.grad, x_ref.grad), (layer.w_pos.grad, wp_ref.grad), (layer.w_neg.grad, wn_ref.grad),
                       (layer.bypass.weight.grad, bw_ref.grad), (layer.bypass.bias.grad, bb_ref.grad)):
            self.assertTrue(pg is not None and rg is not None)
        for label, a, e, atol in (
            ("grad x", x_f32.grad, x_ref.grad, 1e-5),
            ("grad w_pos.real", layer.w_pos.grad[..., 0], wp_ref.grad[..., 0], 1e-5),
            ("grad w_pos.imag", layer.w_pos.grad[..., 1], wp_ref.grad[..., 1], 1e-5),
            ("grad w_neg.real", layer.w_neg.grad[..., 0], wn_ref.grad[..., 0], 1e-5),
            ("grad w_neg.imag", layer.w_neg.grad[..., 1], wn_ref.grad[..., 1], 1e-5),
            ("grad bypass.weight", layer.bypass.weight.grad, bw_ref.grad, 1e-4),
            ("grad bypass.bias", layer.bypass.bias.grad, bb_ref.grad, 1e-4),
        ):
            self._assert_close(a, e, label, rtol=1e-4, atol=atol)
        # Non-conjugate k_lon=0 latitude modes must carry gradient; (0,0) imag grad vanishes.
        self.assertGreater(float(wp_ref.grad[:, :, 1:, 0, 1].norm().item()), 1e-2)
        self.assertGreater(float(wn_ref.grad[:, :, :, 0, 1].norm().item()), 1e-2)
        self.assertLess(float(wp_ref.grad[:, :, 0, 0, 1].abs().max().item()), 1e-12)
        self.assertLess(float(layer.w_pos.grad[:, :, 0, 0, 1].abs().max().item()), 1e-5)

        with torch.no_grad():
            direct = explicit_spectral_conv2d_reference(layer, x_base, mask)
        self._assert_close(direct, out_ref, "direct reference call", rtol=1e-12, atol=1e-12)
        for name, p in layer.named_parameters():
            self.assertEqual(p.dtype, torch.float32)
            self.assertTrue(torch.equal(p.detach(), saved[name]), f"mutated {name}")


if __name__ == "__main__":
    unittest.main()
