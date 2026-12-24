"""Run a forward-pass shape and index test with random weights and an all-ocean mask."""
import argparse
import json
import sys
from pathlib import Path

from _archive import ROOT, new_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "third_party" / "DeepENSO",
                        help="Trusted directory containing DeepENSO, NeuralOTA and XRO_Coupler packages")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--out", type=Path, help="New directory for the diagnostic JSON")
    args = parser.parse_args()
    if not (args.source / "DeepENSO" / "DeepENSO.py").is_file():
        parser.error(f"Missing DeepENSO sources in {args.source}. See replication/README.md.")
    import torch

    sys.path.insert(0, str(args.source.resolve()))
    from DeepENSO.DeepENSO import DeepENSO

    torch.manual_seed(42)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = DeepENSO(land_mask=torch.ones(32, 72).numpy(), total_lead=30).eval().to(device)
    with torch.inference_mode():
        x = torch.randn(1, 21, 32, 72, device=device)
        maps, indices = model(x)
        assert maps.shape == (1, 30, 21, 32, 72) and indices.shape == (1, 30, 10)
        assert torch.isfinite(maps).all() and torch.isfinite(indices).all()
        torch.testing.assert_close(indices[..., 0], maps[:, :, 0, 10:21, 33:44].mean((-1, -2)))
        torch.testing.assert_close(model.ro_coupler(torch.ones_like(x)),
                                   x.new_tensor([[1, 1, 1, 1, 1, 0, 0, 1, 1, 0]]))
    result = dict(device=device, parameters=sum(p.numel() for p in model.parameters()),
                  input=list(x.shape), maps=list(maps.shape), indices=list(indices.shape),
                  test="random input and weights, all-ocean mask, no skill assessment")
    print(result)
    if args.out:
        (new_directory(args.out) / f"DeepENSO_check_{device}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
