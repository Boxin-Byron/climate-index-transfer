"""Fixed Phase 1 grid-preserving CNN/FNO/temporal-attention forecasters.

The independent spectral coordinates are [DC, real(1:35), Nyquist,
imag(1:35)], with nonendpoint coordinates scaled by sqrt(2). Longitude
is the last dimension of all spatial feature tensors.
"""

from __future__ import annotations

import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F


KINDS = ("U", "T", "CNN", "local", "static", "cut")
HEIGHT, WIDTH = 24, 72


def _generator(seed, name):
    digest = hashlib.sha256(f"{seed}:{name}".encode("ascii")).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "little"))


@torch.no_grad()
def _normal(layer, seed, name):
    fan_in = layer.weight[0].numel()
    layer.weight.normal_(0.0, fan_in ** -0.5, generator=_generator(seed, name))
    if layer.bias is not None:
        layer.bias.zero_()


def _latitude_basis(dtype=torch.float32):
    row = torch.arange(HEIGHT, dtype=torch.float64)
    mode = row[:, None]
    dct = math.sqrt(2.0 / HEIGHT) * torch.cos(math.pi / HEIGHT * mode * (row + 0.5))
    dct[0] = HEIGHT ** -0.5
    return dct.to(dtype)


def _frequency(k):
    nu = torch.arange(HEIGHT, dtype=torch.float64)[:, None]
    lon = torch.sin(math.pi * k / WIDTH).square()[None, :]
    lat = torch.sin(math.pi * nu / (2 * HEIGHT)).square()
    return lon, lat


def _same_pad(x, kernel):
    """Asymmetric zero padding of the original even, stride-one Ham kernels."""
    h, w = kernel
    return F.pad(x, ((w - 1) // 2, w // 2, (h - 1) // 2, h // 2))


def _mixed_pad(x):
    return F.pad(F.pad(x, (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1), mode="reflect")


def equal_max_pool(x):
    """Maximum, with equal fixed linearization weights wherever maxima tie."""
    b, c, h, w = x.shape
    return x.reshape(b, c, h // 2, 2, w // 2, 2).amax(dim=(3, 5))


def k_reference(x):
    """Complete reference input and tangent for fixed SST, H0, and early H mean."""
    h1, h2, h3 = x[:, :, 1].unbind(1)
    p = (h1 + h2) / 2
    delta = (h3 - p) / 3
    k = (2 * h2 - h1 - h3) / 3
    h_ref = torch.stack((p - delta, p + delta, h3), dim=1)
    h_dir = torch.stack((-k, k, torch.zeros_like(k)), dim=1)
    return (
        torch.stack((x[:, :, 0], h_ref), dim=2),
        torch.stack((torch.zeros_like(x[:, :, 0]), h_dir), dim=2),
    )


class FusionModel(nn.Module):
    def __init__(self, kind, seed):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"Unknown Phase 1 model kind: {kind!r}")
        self.kind = kind

        self.conv2 = nn.Conv2d(30, 30, (2, 4))
        self.conv3 = nn.Conv2d(30, 30, (2, 4))
        self.position = nn.Linear(3240, 30)
        self.head = nn.Linear(30, 1)
        for name in ("conv2", "conv3", "position", "head"):
            _normal(getattr(self, name), seed, name)
        if kind == "CNN":
            self.first = nn.Conv2d(6, 30, (4, 8))
            _normal(self.first, seed, "first")
            return

        self._init_grid()
        generator = _generator(seed, "basis")
        random = torch.randn(2, 32, 32, generator=generator, dtype=torch.float64)
        q, r = torch.linalg.qr(random)
        self.basis = nn.Parameter((q * r.diagonal(dim1=-2, dim2=-1).sign()[:, None, :]).float())
        self.lift = nn.Linear(64, 14, bias=False)
        _normal(self.lift, seed, "lift")
        if kind == "local":
            self.local1 = nn.Conv2d(16, 96, 3, bias=False)
            self.local2 = nn.Conv2d(96, 16, 3, bias=False)
            _normal(self.local1, seed, "local1")
            _normal(self.local2, seed, "local2")
        else:
            k = torch.arange(37, dtype=torch.float64)
            lon, lat = _frequency(k)
            response = (1 + 64 * lon + 16 * lat).rsqrt()
            response[:, 1:-1] *= math.sqrt(2.0)
            real_coordinates = F.pad(response.float(), (0, 35))
            self.spectral = nn.Parameter(real_coordinates.expand(16, -1, -1).clone())
        if kind == "static":
            self.geo_scores = nn.Parameter(torch.zeros(8, 3, 2, 221))
        else:
            self.query = nn.Linear(84, 64, bias=False)
            self.key = nn.Linear(80, 64, bias=False)
            _normal(self.query, seed, "query")
            _normal(self.key, seed, "key")
            with torch.no_grad():
                self.query.weight.reshape(8, 8, 84)[:, :3].zero_()
                self.key.weight.reshape(8, 8, 80)[:, 3:].zero_()
        self.ff1 = nn.Linear(80, 80, bias=False)
        self.ff2 = nn.Linear(80, 80, bias=False)
        self.joint = nn.Linear(240, 30)
        _normal(self.ff1, seed, "ff1")
        _normal(self.joint, seed, "joint")
        with torch.no_grad():
            self.ff2.weight.zero_()

    def _init_grid(self):
        latitude = torch.arange(-55.0, 65.0, 5.0)
        longitude = torch.arange(0.0, 360.0, 5.0)
        lat, lon = torch.meshgrid(latitude, longitude, indexing="ij")
        geo = torch.stack((lat.deg2rad().sin(), lat.deg2rad().cos(),
                           lon.deg2rad().sin(), lon.deg2rad().cos()), dim=-1)
        west = (lat.abs() <= 5) & (lon >= 120) & (lon <= 160)
        receive = (lat.abs() <= 5) & (lon >= 190) & (lon <= 240)
        edge = west & ((lat.abs() == 5) | (lon == 120) | (lon == 160))
        b = torch.eye(3) / 2 + torch.ones(3, 3) / 6
        binv = torch.eye(3) * 2 - torch.ones(3, 3) / 3
        k = torch.cat((torch.arange(37), torch.arange(1, 36))).double()
        lon_weight, lat_weight = _frequency(k)
        dct = _latitude_basis()
        self.register_buffer("dct", dct, persistent=False)
        self.register_buffer("geo", geo, persistent=False)
        self.register_buffer("west", west, persistent=False)
        self.register_buffer("receive", receive, persistent=False)
        self.register_buffer("edge", edge, persistent=False)
        self.register_buffer("area", lat.deg2rad().cos(), persistent=False)
        self.register_buffer("log_b", b.log(), persistent=False)
        self.register_buffer("binv", binv, persistent=False)
        self.register_buffer("month", torch.eye(8)[:3], persistent=False)
        self.register_buffer("roughness", ((lon_weight + lat_weight) / 2).float(), persistent=False)
        if self.kind == "static":
            phase = torch.arange(1, 9)[:, None] * longitude.deg2rad()
            fourier = torch.cat((torch.ones(1, WIDTH), math.sqrt(2) * phase.sin(),
                                 math.sqrt(2) * phase.cos()), dim=0)
            geographical = torch.einsum("ih,jw->hwij", HEIGHT ** 0.5 * dct[:13], fourier)
            self.register_buffer("static_basis", geographical.reshape(HEIGHT, WIDTH, 221),
                                 persistent=False)

    @property
    def free_coordinates(self):
        """Independent real dimensions, counting the orthogonal manifold once."""
        n = sum(p.numel() for p in self.parameters())
        return n if self.kind == "CNN" else n - (2 * 32 * 32 - 2 * 496)

    def spectral_freq_weight(self):
        """Omega in the packed real spectral coordinates."""
        return self.roughness

    @staticmethod
    def _masked(x, wet):
        if x.ndim != 5 or not x.shape[0] or x.shape[1:] != (3, 2, HEIGHT, WIDTH):
            raise ValueError("Expected x shaped [B,3,2,24,72]")
        if wet.shape != (x.shape[0], 2, HEIGHT, WIDTH) or wet.dtype != torch.bool:
            raise ValueError("Expected Boolean wet shaped [B,2,24,72]")
        if not x.is_floating_point():
            raise ValueError("Expected source-scaled floating-point x")
        return torch.where(wet[:, None], x, 0.0)

    def _local_lift(self, x):
        n = x.shape[0]
        kernel = self.basis.reshape(64, 1, 4, 8)
        local = F.conv2d(_same_pad(x.reshape(n * 3, 2, HEIGHT, WIDTH), (4, 8)),
                         kernel, groups=2)
        local = local.reshape(n, 3, 64, HEIGHT, WIDTH)
        pre = self.lift(local.movedim(2, -1)).movedim(-1, 2)
        return local, pre

    def spectral_multiplier(self):
        packed = self.spectral
        real = torch.cat((packed[..., :1], packed[..., 1:36] / math.sqrt(2),
                          packed[..., 36:37]), dim=-1)
        imag = F.pad(packed[..., 37:] / math.sqrt(2), (1, 1))
        return torch.complex(real, imag)

    def _spectrum(self, u, same_site=False):
        if self.kind == "local":
            if same_site:
                raise ValueError("The local comparator has no linear spectral operator")
            z = u.reshape(-1, 16, HEIGHT, WIDTH)
            z = torch.tanh(self.local1(_mixed_pad(z)))
            return self.local2(_mixed_pad(z)).reshape_as(u)
        multiplier = self.spectral_multiplier()
        if same_site:
            real = multiplier.real
            diagonal_frequency = (real[..., 0] + real[..., -1] +
                                  2 * real[..., 1:-1].sum(dim=-1)) / WIDTH
            diagonal = diagonal_frequency @ self.dct.square()
            return u * diagonal[None, None, :, :, None]
        cosine = torch.matmul(self.dct, u)
        transformed = torch.fft.rfft(cosine, dim=-1, norm="ortho")
        convolved = torch.fft.irfft(transformed * multiplier, n=WIDTH, dim=-1, norm="ortho")
        return torch.matmul(self.dct.T, convolved)

    def _features(self, x, same_site=False):
        local, pre = self._local_lift(x)
        lifted = torch.cat((x, torch.tanh(pre)), dim=2)
        spectrum = self._spectrum(lifted, same_site=same_site)
        return local, spectrum

    @staticmethod
    def _tokens(local, spectrum):
        return torch.cat((local, spectrum), dim=2).permute(0, 3, 4, 1, 2)

    def _attention(self, tokens, return_parts=False):
        b = tokens.shape[0]
        if self.kind == "static":
            fixed = torch.einsum("hwp,aitp->hwait", self.static_basis, self.geo_scores)
            fixed = F.pad(fixed, (0, 1))
            weights = (self.log_b + fixed).softmax(dim=-1)
            weights = weights.unsqueeze(0).expand(b, -1, -1, -1, -1, -1)
            if return_parts:
                return weights, None, None
            return weights
        geo = self.geo[None, :, :, None, :].expand(b, -1, -1, 3, -1)
        q = self.query(torch.cat((tokens, geo), dim=-1)).reshape(b, HEIGHT, WIDTH, 3, 8, 8)
        k = self.key(tokens).reshape(b, HEIGHT, WIDTH, 3, 8, 8)
        q = q.transpose(-3, -2)
        k = k.transpose(-3, -2)
        weights = (self.log_b + (q @ (k + self.month).transpose(-1, -2)) /
                   math.sqrt(8)).softmax(dim=-1)
        if return_parts:
            content = (q @ k.transpose(-1, -2)) / math.sqrt(8)
            content = content - content.mean(dim=-1, keepdim=True)
            order = (q @ self.month.T) / math.sqrt(8)
            return weights, content, order
        return weights

    def attention_weights(self, x, wet, return_parts=False):
        """Frozen full weights [B,24,72,8,3,3], optionally centered content and order."""
        if self.kind == "CNN":
            raise ValueError("CNN has no attention weights")
        local, spectrum = self._features(self._masked(x, wet))
        return self._attention(self._tokens(local, spectrum), return_parts=return_parts)

    @staticmethod
    def _values(tokens):
        dims = tokens.shape[:-1]
        values = torch.cat((tokens[..., :32].reshape(*dims, 8, 4),
                            tokens[..., 32:64].reshape(*dims, 8, 4),
                            tokens[..., 64:].reshape(*dims, 8, 2)), dim=-1)
        return values.transpose(-3, -2)

    @staticmethod
    def _from_heads(values):
        values = values.transpose(-3, -2)
        dims = values.shape[:-2]
        return torch.cat((values[..., :4].reshape(*dims, 32),
                          values[..., 4:8].reshape(*dims, 32),
                          values[..., 8:].reshape(*dims, 16)), dim=-1)

    def _west_input(self, x, wet, mode, west_x=None):
        h = x[:, :, 1]
        mask = wet[:, 1] & self.west
        mean = h.mean(dim=1) * mask
        if mode == "west_swap":
            if west_x is None:
                raise ValueError("west_swap requires the aligned alternate-year input")
            retained = self._masked(west_x, wet)[:, :, 1].mean(dim=1) * mask
        elif mode in ("west_mean", "west_shape"):
            area = mask * self.area
            regional = (area * mean).sum(dim=(-1, -2), keepdim=True)
            denominator = area.sum(dim=(-1, -2), keepdim=True)
            regional = regional / torch.where(denominator > 0, denominator, 1)
            retained = mask * regional if mode == "west_mean" else mean - mask * regional
        elif mode == "west_edge":
            retained = self.edge * mean / 2
        else:
            retained = torch.zeros_like(mean)
        return torch.stack((x[:, :, 0], h + (retained - mean)[:, None]), dim=2)

    @staticmethod
    def _surface_terms(delta, values):
        b = (values[..., 2, :] - values[..., 0, :]) / 2
        c = (values[..., 0, :] - 2 * values[..., 1, :] + values[..., 2, :]) / 6
        return ((delta[..., 2] - delta[..., 0])[..., None] * b[..., None, :],
                -3 * delta[..., 1, None] * c[..., None, :])

    def _path_surface_terms(self, x, wet, values, weights, mode, west_x, surface_x):
        if mode == "surface_swap":
            if surface_x is None:
                raise ValueError("surface_swap requires the aligned alternate-year input")
            # Replace only the time-dependent local surface contrasts in the path increment.
            other_local, _ = self._local_lift(self._masked(surface_x, wet))
            other_surface = other_local[:, :, :32].permute(0, 3, 4, 1, 2)
            other_surface = other_surface.reshape(*other_surface.shape[:-1], 8, 4).transpose(-3, -2)
            local, mixed = self._features(self._west_input(x, wet, "cut"))
            altered = self._attention(self._tokens(local, mixed))
            delta = weights - altered
            diff = other_surface - values[..., :4]
            slope, curve = self._surface_terms(delta, diff)
        else:
            local, mixed = self._features(self._west_input(x, wet, mode, west_x=west_x))
            altered = self._attention(self._tokens(local, mixed))
            slope, curve = self._surface_terms(altered - weights, values[..., :4])
        receive = (wet[:, 0] & self.receive)[..., None, None, None]
        return torch.where(receive, slope, 0.0), torch.where(receive, curve, 0.0)

    def pathway_terms(self, x, wet, diagnostic="cut", west_x=None, surface_x=None):
        """Change from U in the two surface contrasts, at the pre-FF readout.

        Both outputs are [B,24,72,8,3,4], zero off the SST-wet receive region.
        """
        if self.kind != "U" or self.training or diagnostic not in (
            "cut", "west_swap", "surface_swap", "west_mean", "west_shape", "west_edge"
        ):
            raise ValueError("Pathway terms require frozen U and a West-path diagnostic")
        x = self._masked(x, wet)
        tokens = self._tokens(*self._features(x))
        return self._path_surface_terms(x, wet, self._values(tokens), self._attention(tokens),
                                        diagnostic, west_x, surface_x)

    def _path_mixing(self, x, wet, values, weights, mode, west_x, surface_x):
        full = weights @ values
        slope, curve = self._path_surface_terms(x, wet, values, weights, mode, west_x, surface_x)
        surface = full[..., :4] + slope + curve
        return torch.cat((surface, full[..., 4:]), dim=-1)

    def _first_preactivation(self, x, wet, diagnostic=None, west_x=None, surface_x=None,
                             static_attention=None):
        if self.kind == "CNN":
            # Original six-channel order: three SST maps and then three T300 maps.
            n = x.shape[0]
            z = x.transpose(1, 2).reshape(n, 6, HEIGHT, WIDTH)
            return self.first(_same_pad(z, (4, 8)))

        local, spectrum = self._features(x, same_site=diagnostic == "same_site")
        tokens = self._tokens(local, spectrum)
        values = self._values(tokens)
        if diagnostic == "mean_attention":
            if static_attention is None or static_attention.shape != (HEIGHT, WIDTH, 8, 3, 3):
                raise ValueError("Expected fitted mean attention [24,72,8,3,3]")
            weights = static_attention
        elif diagnostic == "same_site_scores":
            score_local, score_mix = self._features(x, same_site=True)
            weights = self._attention(self._tokens(score_local, score_mix))
        else:
            weights = self._attention(tokens)
        if diagnostic in ("cut", "west_swap", "surface_swap", "west_mean", "west_shape",
                          "west_edge"):
            values = self._path_mixing(x, wet, values, weights, diagnostic, west_x, surface_x)
        else:
            values = weights @ values
        merged = self._from_heads(values)
        merged = merged + self.ff2(F.silu(self.ff1(merged)))
        # Joint parameters store R, and the fixed inverse acts on the three time slots.
        unmixed = torch.einsum("ij,bhwjc->bhwic", self.binv, merged)
        return self.joint(unmixed.flatten(-2)).permute(0, 3, 1, 2)

    def _back_end(self, z):
        z = equal_max_pool(torch.tanh(z))
        z = equal_max_pool(torch.tanh(self.conv2(_same_pad(z, (2, 4)))))
        z = torch.tanh(self.conv3(_same_pad(z, (2, 4))))
        # Position weights store [hidden, channel, latitude, longitude].
        flattened = F.dropout(z.reshape(z.shape[0], -1), p=0.2, training=self.training)
        hidden = torch.tanh(self.position(flattened))
        return self.head(hidden).squeeze(-1)

    def _complete(self, x, wet, **kwargs):
        return self._back_end(self._first_preactivation(x, wet, **kwargs))

    def calibration_features(self, x, wet, stage):
        """Uncut nonlinear features used only to calibrate matched source initial states."""
        x = self._masked(x, wet)
        if stage == "joint":
            return self._first_preactivation(x, wet)
        if self.kind == "CNN":
            raise ValueError("CNN has no lift or spectrum calibration")
        local, pre = self._local_lift(x)
        if stage == "lift":
            return pre
        if stage == "spectrum":
            return local, self._spectrum(torch.cat((x, torch.tanh(pre)), dim=2))
        raise ValueError(f"Unknown source calibration stage: {stage!r}")

    def forward(self, x, wet, diagnostic=None, west_x=None, surface_x=None,
                static_attention=None):
        x = self._masked(x, wet)
        if diagnostic is not None:
            known = ("same_site", "same_site_scores", "mean_attention", "cut", "west_swap",
                     "surface_swap", "west_mean", "west_shape", "west_edge")
            if self.kind != "U" or diagnostic not in known:
                raise ValueError("Frozen pathway diagnostics apply to U and a named diagnostic")
            if self.training:
                raise ValueError("Frozen pathway diagnostics require evaluation mode")
        if self.kind == "T":
            if torch.is_inference_mode_enabled():
                raise RuntimeError("T needs forward-mode AD during evaluation; use torch.no_grad()")
            reference, tangent = k_reference(x)
            value, direction = torch.func.jvp(lambda field: self._complete(field, wet),
                                              (reference,), (tangent,))
            return value + direction
        if self.kind == "cut":
            diagnostic = "cut"
        return self._complete(x, wet, diagnostic=diagnostic, west_x=west_x,
                              surface_x=surface_x, static_attention=static_attention)


def build(kind: str, seed: int) -> nn.Module:
    """Build independent common-layer initializations without changing the caller's RNG."""
    with torch.random.fork_rng(devices=[]):
        return FusionModel(kind, seed)
