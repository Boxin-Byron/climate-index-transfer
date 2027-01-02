"""Fixed source calibration, member-balanced Adam and SODA transfer."""

import math
from typing import Callable, Optional

import torch


SOURCE_STEPS = 92
TRANSFER_STEPS = 3
SOURCE_COUNTS = {(18, 109), (21, 139)}
TRANSFER_COUNTS = {50, 70, 98}
BLOCKS = {
    'basis': ('basis',),
    'spectral': ('lift', 'spectral', 'local1', 'local2'),
    'attention': ('query', 'key', 'geo_scores'),
    'feedforward': ('ff1', 'ff2'),
    'joint': ('joint', 'first'),
    'conv': ('conv2', 'conv3'),
    'position': ('position',),
    'head': ('head',),
}


def _validate_inputs(x, wet):
    if x.ndim != 5 or tuple(x.shape[1:]) != (3, 2, 24, 72):
        raise ValueError('expected x[N,3,2,24,72]')
    if wet.shape != (len(x), 2, 24, 72) or wet.dtype != torch.bool:
        raise ValueError('expected Boolean wet[N,2,24,72]')
    if not x.is_floating_point() or x.device != wet.device:
        raise ValueError('x must be floating point and share the mask device')


def _channel_squares(features):
    channel_axis = features.ndim - 3
    axes = tuple(i for i in range(features.ndim) if i != channel_axis)
    count = features.numel() // features.shape[channel_axis]
    return features.square().sum(dim=axes, dtype=torch.float64), count


def _stage_rms(net, x, wet, stage, batch_size):
    sums = counts = None
    for start in range(0, len(x), batch_size):
        values = net.calibration_features(x[start:start + batch_size],
                                          wet[start:start + batch_size], stage)
        values = values if isinstance(values, tuple) else (values,)
        pairs = [_channel_squares(value) for value in values]
        if sums is None:
            sums, counts = [list(group) for group in zip(*pairs)]
        else:
            for i, (square, count) in enumerate(pairs):
                sums[i] += square
                counts[i] += count
    result = [(square / count).sqrt() for square, count in zip(sums, counts)]
    if any(not torch.isfinite(rms).all() for rms in result):
        raise FloatingPointError('nonfinite calibration RMS: ' + stage)
    return result


def _toward_half(rms):
    value = float(rms.square().mean().sqrt())
    factor = min(2.0, max(0.5, 0.5 / value)) if value > 0 else 1.0
    return {'rms': value, 'factor': factor, 'zero': value == 0}


@torch.no_grad()
def _calibrate(net, x, wet, batch_size):
    """Three consecutive passes, each over every supplied training window."""
    calibrated_weights = [net.first.weight] if net.kind == 'CNN' else [
        net.lift.weight, net.local2.weight if net.kind == 'local' else net.spectral,
        net.joint.weight,
    ]
    initial_weights = [parameter.detach().clone() for parameter in calibrated_weights]
    receipt = {'n_samples': len(x)}
    was_training = net.training
    net.eval()
    try:
        if net.kind != 'CNN':
            lift_rms, = _stage_rms(net, x, wet, 'lift', batch_size)
            receipt['lift'] = _toward_half(lift_rms)
            net.lift.weight.mul_(receipt['lift']['factor'])

            local_rms, spectral_rms = _stage_rms(net, x, wet, 'spectrum', batch_size)
            reference = local_rms.mean()
            nonzero = spectral_rms > 0
            factors = torch.ones_like(spectral_rms)
            factors[nonzero] = (reference / spectral_rms[nonzero]).clamp(0.5, 2.0)
            receipt['spectrum'] = {
                'local_rms': local_rms.tolist(), 'local_mean_rms': float(reference),
                'rms': spectral_rms.tolist(), 'factors': factors.tolist(),
                'zero_channels': torch.where(~nonzero)[0].tolist(),
            }
            if net.kind == 'local':
                net.local2.weight.mul_(factors.to(net.local2.weight)[:, None, None, None])
            else:
                net.spectral.mul_(factors.to(net.spectral)[:, None, None])

        joint_rms, = _stage_rms(net, x, wet, 'joint', batch_size)
        receipt['joint'] = _toward_half(joint_rms)
        first = net.first if net.kind == 'CNN' else net.joint
        first.weight.mul_(receipt['joint']['factor'])
    except Exception:
        for parameter, initial in zip(calibrated_weights, initial_weights):
            parameter.copy_(initial)
        raise
    finally:
        net.train(was_training)
    return receipt


def calibrate(net, x, wet, batch_size=16):
    """Calibrate a fresh initial state using all 18 x 109 scaled source windows.

    The caller retains this state for the paired U/T/cut and all-source retraining.
    No labels, validation or all-source windows are used here.
    """
    _validate_inputs(x, wet)
    if len(x) != 18 * 109:
        raise ValueError('initial calibration requires the 18 x 109 source windows')
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError('batch_size must be a positive integer')
    return _calibrate(net, x, wet, batch_size)


def batches(members, source: bool, seed: int):
    """Return architecture-independent, without-replacement CPU index batches."""
    if members.ndim != 1 or members.dtype != torch.int64:
        raise ValueError('members must be a one-dimensional int64 tensor')
    members = members.to('cpu')
    generator = torch.Generator().manual_seed(seed)
    groups, counts = torch.unique(members, sorted=True, return_counts=True)
    if not source:
        if len(members) not in TRANSFER_COUNTS:
            raise ValueError('transfer requires 50, 70 or 98 fitted years')
        return list(torch.tensor_split(torch.randperm(len(members), generator=generator),
                                       TRANSFER_STEPS))
    if len(groups) == 0 or len(set(counts.tolist())) != 1 or (
            len(groups), int(counts[0])) not in SOURCE_COUNTS:
        raise ValueError('source requires 18 x 109 or 21 x 139 member-years')
    parts = [[] for _ in range(SOURCE_STEPS)]
    offset = int(torch.randint(SOURCE_STEPS, (), generator=generator))
    for member in groups:
        indices = torch.where(members == member)[0]
        permuted = indices[torch.randperm(len(indices), generator=generator)]
        quotient, remainder = divmod(len(indices), SOURCE_STEPS)
        sizes = [quotient] * SOURCE_STEPS
        for j in range(remainder):
            sizes[(offset + j) % SOURCE_STEPS] += 1
        offset = (offset + remainder) % SOURCE_STEPS
        for part, piece in zip(parts, permuted.split(sizes)):
            part.append(piece)
    return [torch.cat(part) for part in parts]


def member_mse(prediction, target, members):
    errors = (prediction - target).square()
    return torch.stack([errors[members == group].mean() for group in torch.unique(members)]).mean()


def position_laplacians():
    """Latitude path and longitude cycle factors of the 6 x 18 graph Laplacian."""
    result = []
    for size, periodic in ((6, False), (18, True)):
        laplacian = torch.zeros(size, size, dtype=torch.float64)
        for i in range(size if periodic else size - 1):
            j = (i + 1) % size
            laplacian[i, i] += 1
            laplacian[j, j] += 1
            laplacian[i, j] -= 1
            laplacian[j, i] -= 1
        result.append(laplacian)
    return tuple(result)


def _block(name):
    prefix = name.split('.')[0]
    for block, prefixes in BLOCKS.items():
        if prefix in prefixes:
            return block
    raise ValueError('unknown Phase-1 parameter: ' + name)


def _norm(tensors):
    squares = [tensor.detach().square().sum(dtype=torch.float64) for tensor in tensors]
    return float(torch.stack(squares).sum().sqrt()) if squares else 0.0


class FusionAdam:
    """Adam on ordinary weights and the orthonormal left-tangent coordinates."""

    def __init__(self, net, source):
        self.net = net
        self.source = source
        self.named = [(name, parameter) for name, parameter in net.named_parameters()
                      if parameter.requires_grad]
        self.basis = getattr(net, 'basis', None)
        self.coords = None
        self.parameter_blocks = {block: [] for block in BLOCKS}
        for name, parameter in self.named:
            self.parameter_blocks[_block(name)].append(parameter)
        if self.basis is not None:
            if self.basis.shape != (2, 32, 32):
                raise ValueError('expected two 32 x 32 orthogonal bases')
            i, j = torch.triu_indices(32, 32, offset=1, device=self.basis.device)
            self.i, self.j = i, j
            self.coords = torch.nn.Parameter(self.basis.new_zeros((2, len(i))))
        self.ordinary = [(name, parameter) for name, parameter in self.named
                         if parameter is not self.basis]
        head = [p for name, p in self.ordinary if _block(name) == 'head']
        body = [p for name, p in self.ordinary if _block(name) != 'head']
        if self.coords is not None:
            body.append(self.coords)
        self.optimized = body + head
        self.adam = torch.optim.Adam([
            {'params': body, 'lr': 1e-3 if source else 7.5e-5},
            {'params': head, 'lr': 1e-3 if source else 3e-4},
        ], betas=(0.9, 0.999), eps=1e-8, weight_decay=0, foreach=False)
        if source:
            self.base_decay = 2 ** (-1 / (16 * SOURCE_STEPS))
            spectral = getattr(net, 'spectral', None)
            self.spectral_decay = None if spectral is None else torch.exp(
                (-math.log(2) / (4 * SOURCE_STEPS)) * net.spectral_freq_weight()).to(spectral)
            self.position_decay = tuple(torch.linalg.matrix_exp(
                (-math.log(2) / (8 * 4 * SOURCE_STEPS)) * laplacian).to(net.position.weight)
                for laplacian in position_laplacians())

    def zero_grad(self):
        self.net.zero_grad(set_to_none=True)
        self.adam.zero_grad(set_to_none=True)

    def state_dict(self):
        return self.adam.state_dict()

    def load_state_dict(self, state):
        self.adam.load_state_dict(state)

    def _gradient_norms(self):
        result = {}
        for block, params in self.parameter_blocks.items():
            if not params:
                continue
            params = [self.coords] if block == 'basis' else params
            result[block] = _norm([p.grad for p in params if p.grad is not None])
        return result

    @torch.no_grad()
    def step(self, diagnostics=False):
        if self.coords is not None and self.basis.grad is not None:
            left = self.basis.grad.double() @ self.basis.double().transpose(-2, -1)
            self.coords.grad = ((left[:, self.i, self.j] - left[:, self.j, self.i]) /
                                math.sqrt(2)).to(self.coords)
        before = self._gradient_norms() if diagnostics else None
        initial = {name: parameter.detach().clone() for name, parameter in self.named} if diagnostics else None
        gradient_norm = torch.nn.utils.clip_grad_norm_(self.optimized, 1.0, error_if_nonfinite=True)
        clipped = self._gradient_norms() if diagnostics else None
        self.adam.step()

        rotation_norm = 0.0
        if self.coords is not None:
            # The proxy represents this step, while Adam retains its tangent moments.
            omega = self.basis.new_zeros(self.basis.shape)
            upper = self.coords / math.sqrt(2)
            omega[:, self.i, self.j] = upper
            omega[:, self.j, self.i] = -upper
            rotated = torch.linalg.matrix_exp(omega.double()) @ self.basis.double()
            self.basis.copy_(rotated)
            if diagnostics:
                rotation_norm = float(self.coords.norm())
            self.coords.zero_()

        if self.source:
            for name, parameter in self.ordinary:
                if not name.endswith('.bias'):
                    parameter.mul_(self.base_decay)
            if self.spectral_decay is not None:
                self.net.spectral.mul_(self.spectral_decay)
            lat, lon = self.position_decay
            maps = self.net.position.weight.reshape(-1, 6, 18)
            maps.copy_(lat @ maps @ lon.T)
        if any(not torch.isfinite(p).all() for _, p in self.named):
            raise FloatingPointError('optimizer produced nonfinite parameters')
        if not diagnostics:
            return None
        updates = {block: [] for block in before}
        for name, parameter in self.named:
            updates[_block(name)].append(parameter - initial[name])
        return {
            'gradient_norm': float(gradient_norm),
            'clipped_gradient_norm': math.sqrt(sum(value ** 2 for value in clipped.values())),
            'basis_rotation_norm': rotation_norm,
            'blocks': {block: {'gradient_norm': before[block],
                               'clipped_gradient_norm': clipped[block],
                               'update_norm': _norm(updates[block])} for block in before},
        }


def make_optimizer(net, source: bool):
    return FusionAdam(net, source)


def train_epoch(net, opt, x, wet, y, members, source: bool, seed: int, *,
                max_batches: Optional[int] = None, diagnostics: bool = False,
                callback: Optional[Callable] = None):
    """Train one fixed epoch. Loss is the mean of its actual batch objectives.

    A callback observes source steps 23 and 46 if passed for the first epoch.
    """
    _validate_inputs(x, wet)
    if y.shape != (len(x),) or len(members) != len(x) or y.device != x.device:
        raise ValueError('expected labels and member IDs aligned with source windows')
    if not y.is_floating_point() or not torch.isfinite(y).all():
        raise ValueError('labels must be finite and floating point')
    if opt.net is not net or opt.source != source:
        raise ValueError('optimizer must belong to this network and training stage')
    indices = batches(members, source, seed)
    if max_batches is not None:
        if not isinstance(max_batches, int) or not 1 <= max_batches <= len(indices):
            raise ValueError('max_batches must be within the epoch')
        indices = indices[:max_batches]
    dropout_seeds = torch.Generator().manual_seed(seed ^ 0x5EED1)
    members = members.to(x.device)
    net.train(source)
    losses, details = [], []
    with torch.random.fork_rng(devices=[]):
        for step, index in enumerate(indices, 1):
            torch.manual_seed(int(torch.randint(2 ** 63 - 1, (), generator=dropout_seeds)))
            index = index.to(x.device)
            opt.zero_grad()
            prediction = net(x[index], wet[index])
            if prediction.shape != y[index].shape:
                raise ValueError('expected one scalar prediction per example')
            loss = member_mse(prediction, y[index], members[index]) if source else (
                prediction - y[index]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite loss')
            loss.backward()
            info = opt.step(diagnostics=diagnostics)
            losses.append(float(loss.detach()))
            if diagnostics:
                details.append({'step': step, 'loss': losses[-1], **info})
            if source and callback is not None and step in (23, 46):
                callback(step, net)
                net.train(source)
    return {'loss': sum(losses) / len(losses), 'steps': len(losses), 'diagnostics': details}
