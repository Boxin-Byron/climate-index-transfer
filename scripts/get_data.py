"""Opt-in cluster-only download of the published inputs and cross-check series."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import shutil

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "atl3.txt": "https://www.cpc.ncep.noaa.gov/products/international/ocean_monitoring/IODMI/mnth.ersstv6.clim19912020.tav_current.txt",
    "dmi.had.long.data": "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data",
    "tna.data": "https://psl.noaa.gov/data/correlation/tna.data",
    "nina34.anom.data": "https://psl.noaa.gov/data/correlation/nina34.anom.data",
}


def fetch(url, name):
    subprocess.run(["bash", "scripts/direct.sh", url, name], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", action="store_true", help="Also fetch four diagnostic series")
    args = parser.parse_args()
    if ROOT != Path.home() / "enso-research" or not shutil.which("sbatch"):
        raise SystemExit("Only run this in the Slurm server project ~/enso-research.")
    data = ROOT / "data"
    external = data / "external"
    external.mkdir(parents=True, exist_ok=True)
    spec = json.loads((ROOT / "docs/zenodo-4646653.json").read_text())
    for f in spec["files"]:
        name = f["key"]
        assert Path(name).name == name and name.endswith(".nc")
        dest = data / name
        if dest.exists():
            continue
        candidate = external / name
        if not candidate.exists():
            fetch(f"https://zenodo.org/api/records/4646653/files/{name}/content", name)
        if candidate.stat().st_size != f["size"]:
            raise ValueError(f"Bad size: {name}")
        md5 = hashlib.md5()
        with candidate.open("rb") as src:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                md5.update(chunk)
        if "md5:" + md5.hexdigest() != f["checksum"]:
            raise ValueError(f"Bad checksum: {name}")
        candidate.rename(dest)
    if args.external:
        for name, url in SOURCES.items():
            if not (external/name).exists():
                fetch(url, name)
        snapshot = external / "checksums.sha256"
        if not snapshot.exists():
            shutil.copyfile(ROOT/"docs/external.sha256", snapshot)
        subprocess.run(["sha256sum", "-c", snapshot.name], cwd=external, check=True)


if __name__ == "__main__":
    main()
