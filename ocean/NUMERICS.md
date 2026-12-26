# Numerical checks for the spectral branch

A reproducible failure appeared in an integrated synthetic test before the new hindcast. The test uses four synthetic windows as a reference and reloads the same weights for two-window batches. Two runs on the Linux CPU environment failed at the first reference forecast for A. The same test passed 140 times in isolated runs on two nodes. Repeating the original failure with operation-level checks localized the first non-finite values to the forward real FFT of a **finite** tensor. The attention layers had not yet run.

## Minimal reproducer

The affected environment uses NumPy 1.21.5, PyTorch 2.6.0+cpu, Intel oneMKL 2024.2 in the PyTorch build and an AVX-512 CPU. This diagnostic is intentionally separate from a forecast process. It requires no climate data.

```python
import math
import numpy as np
import torch

torch.set_num_threads(1)
x = torch.full((12, 8, 32, 72), 0.123, dtype=torch.float32)
u = np.full((1, 3), 2.0789, dtype=np.float64)
for op in (lambda x: [math.exp(float(t)) for t in x.flat],
           lambda x: np.power(math.e, x), np.exp):
    _ = op(u)
    z = torch.fft.rfft2(x, dim=(-2, -1), norm="ortho")
    print(int((~z.isfinite()).sum()))
```

The problematic sequence was a short float64 NumPy exponential followed by the PyTorch FFT. The example above returned 0, 0 and 89,088 in a fresh process. The exact count depends on the process state. In the original synthetic model test, there were 12,288 invalid complex entries at longitude frequency indices 1, 17, 19 and 35. In a separate size sweep the count was zero for a three-element float32 exponential and for a 72-element float64 exponential. This is an empirical interaction of the two library builds. It does not identify the faulty library or imply that other builds are affected.

## Scope

The NumPy exponential was used only to translate entropy into effective group and grid-cell counts in the B/S diagnostic. The development jobs are independent processes. The data, training, model, prediction and replay code contain no calls to `numpy.exp`. Predictions are checked for non-finite values. No score, model weight, threshold or seed was adjusted to compensate for the failure.

The small entropy arrays can use scalar exponentiation without changing the statistic. The end-to-end regression must check the **first** FFT following that diagnostic. A retry or a tolerance increase would fail to establish numerical validity. Production checks also include reloading every fitted model and comparing its predictions against the saved archive.

## Explicit Fourier reference

The [spectral test](../tests/test_ocean_spectral.py) uses double-precision sine and cosine matrices. It evaluates the two latitude bands separately and accounts for the missing conjugate half of the longitude spectrum. The check covers gradients as well as the output.

The following optional precision check is read-only. Run it after the official historical prediction and replay, on a compute node from the repository root. With `PYTHONPATH=.:tests python -B - "$RUN"`, pass the following Python source on standard input. A forward hook checks the native output of each spectral layer, then returns the double-precision reference rounded to the model dtype. This also tests the effect on the complete forecast. The tolerance is fixed at 0.0001 in each layer's units and 0.0001 °C in the final forecast. No output from this calculation enters model selection or scoring.

```python
from pathlib import Path
import sys
import numpy as np
import torch
from ocean import data, models
from test_ocean_spectral import explicit_spectral_conv2d_reference

root = Path(sys.argv[1])
torch.set_num_threads(4)
with np.load(root / "eval" / "predictions.npz", allow_pickle=False) as z:
    saved = z["A"]
assert saved.shape == (5, 34, 12, 22)
archive = data.load_archive(Path("data"), "GODAS")
issues = data.make_issues(archive, 2, 36, months=3)
assert len(issues.origin) == 429
errors = []

def compare(layer, args, output):
    ref = explicit_spectral_conv2d_reference(layer, *args)
    diff = (ref - output.double()).abs().max().item()
    assert np.isfinite(diff) and diff <= 1e-4
    errors.append(diff)
    return ref.to(dtype=output.dtype).contiguous()

with torch.inference_mode():
    for i, seed in enumerate(range(42, 47)):
        net = models.build("A", months=3).eval()
        path = root / "refit" / "A" / str(seed) / "model.pt"
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        for layer in net.branch2.layers:
            layer.register_forward_hook(compare)
        outputs = []
        for j in range(0, 429, 32):
            idx = np.arange(j, min(429, j + 32))
            x, m, wet, _, _ = data.batch(archive, issues, idx)
            args = [torch.from_numpy(np.ascontiguousarray(a)) for a in (x, m, wet)]
            outputs.append(net(*args).numpy())
        alt = data.cube(issues, np.concatenate(outputs, axis=0))
        err = np.max(np.abs(alt.astype(np.float64) - saved[i].astype(np.float64)))
        print(seed, "forecast max abs error", err)
        assert np.isfinite(err) and err <= 1e-4
assert len(errors) == 140
print("max layer error", max(errors))
```
