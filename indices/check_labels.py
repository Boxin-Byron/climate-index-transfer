"""Read-only comparison of coarse SST proxies and archived Niño3.4 targets."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from build_labels import DATASETS, build
from climate_indices import NAMES


def compare(proxy, original):
    good = np.isfinite(proxy) & np.isfinite(original)
    p, o = proxy[good].astype(float), original[good].astype(float)
    return len(p), np.corrcoef(p, o)[0, 1], np.sqrt(np.mean((p - o) ** 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="Also verify the server output against recomputation")
    args = parser.parse_args()
    for src, (_, count, rows, start) in DATASETS.items():
        labels, _ = build(args.data, src)
        if args.labels:
            for name in NAMES:
                stored = np.load(args.labels / name / f"{src}.npy", allow_pickle=False)
                np.testing.assert_allclose(stored, labels[name], rtol=1e-6, atol=1e-6, equal_nan=True)
                if stored.shape != (rows * count, 12):
                    raise ValueError(f"Unexpected {src} {name} shape")
        name = f"{src}.label.12mon.{start + 2}_{start + rows + 1}.nc"
        with netcdf_file(str(args.data / name), "r", mmap=True) as nc:
            original = nc.variables["pr"][:, :, 0, 0].astype(float, copy=True)
        proxy = labels["NINO34"]
        if original.shape != proxy.shape or not np.isfinite(original).all() or np.any(abs(original) > 100):
            raise ValueError(f"Invalid {src} reference")
        if src == "GODAS":
            original, proxy = original[2:], proxy[2:]
        n, r, rmse = compare(proxy, original)
        seasonal = np.array([compare(proxy[:, i], original[:, i]) for i in range(12)])
        print(f"{src} pooled n={n}, r={r:.6f}, RMSE={rmse:.6f}. "
              f"Season mean r={seasonal[:, 1].mean():.6f}, RMSE={seasonal[:, 2].mean():.6f}")


if __name__ == "__main__":
    main()
