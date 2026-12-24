"""Recompute archived DJF scores. Model replay and the original Ham comparison are optional."""
import argparse
import json
from pathlib import Path

import numpy as np

from _archive import DATA, DL_ENSO, ROOT, YEARS, ham_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results", help="Directory containing winter.json")
    parser.add_argument("--weights", type=Path, help="Explicitly replay a trusted winter_C30H30.pt model")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--with-ham", action="store_true", help="Also read Ham's DJF forecasts from DL_ENSO")
    parser.add_argument("--dl-enso", type=Path, default=DL_ENSO)
    args = parser.parse_args()

    saved = json.loads((args.results / "winter.json").read_text(encoding="utf-8"))
    y = np.asarray(saved["truth"], dtype=float)
    assert saved["year"] == YEARS and y.shape == (34,) and np.isfinite(y).all()
    series = {"GODAS": y, "before (saved)": saved["CMIP5"], "after (saved)": saved["SODA"]}
    if args.weights:
        if not args.weights.is_file():
            parser.error(f"Missing weights at {args.weights}. Omit --weights to score stored predictions.")
        import torch
        from ham_gpu import network, samples

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = network(device=device).eval()
        model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
        x, labels = samples("GODAS", data_dir=args.data_dir, device=device)
        np.testing.assert_array_equal(y, labels[2:].cpu().numpy())
        with torch.inference_mode():
            current = model(x).flatten()[2:].cpu().numpy()
        series["after (reloaded)"] = current
        print("PyTorch", torch.__version__, device, "cuDNN TF32", torch.backends.cudnn.allow_tf32)
        print("Max absolute reload difference (deg C):", np.max(abs(current - saved["SODA"])))
    if args.with_ham:
        series["Ham ensemble"] = ham_predictions(dl_enso=args.dl_enso)[-1]
    print("DJF, lead 7, n=34           r      RMSE      bias       std")
    for name, values in series.items():
        a = np.asarray(values, dtype=float)
        assert a.shape == (34,) and np.isfinite(a).all()
        print(f"{name:21s} {np.corrcoef(a, y)[0, 1]:.6f}  {np.mean((a-y)**2)**.5:.6f}"
              f"  {(a-y).mean():+.6f}  {a.std():.6f}")
    print("Winters with lower absolute error:", sum(abs(saved["SODA"] - y) < abs(saved["CMIP5"] - y)))


if __name__ == "__main__":
    main()
