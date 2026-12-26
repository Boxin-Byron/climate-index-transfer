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
