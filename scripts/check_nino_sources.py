"""Audit the frozen Niño3.4 predictor inventory. Run in a Slurm allocation; no network."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import os

import netCDF4 as nc
import numpy as np

# A field in this table is never an additional prediction target.
URLS = {
    "hadslp2r.asc.gz": "https://www.metoffice.gov.uk/hadobs/hadslp2/data/hadslp2r.asc.gz",
    "soi.long.data": "https://psl.noaa.gov/data/timeseries/month/data/soi.long.data",
    "noaa-olr.mon.mean.nc": "https://downloads.psl.noaa.gov/Datasets/interp_OLR/olr.mon.mean.nc",
    "olr.data": "https://psl.noaa.gov/data/correlation/olr.data",
}


def stamp(y, m):
    if not 1 <= m <= 12:
        raise ValueError((y, m))
    return y*12 + m - 1


def label(i):
    return f"{i//12:04d}-{1+i%12:02d}"


def series(path):
    with path.open(encoding="latin1") as src:
        first, last = map(int, next(src).split())
        parsed = []
        for yr in range(first, last+1):
            fields = next(src).split()
            if len(fields)!=13 or int(fields[0])!=yr:
                raise ValueError(f"{path.name}: malformed record for {yr}")
            for month, v in enumerate(fields[1:], 1):
                x = float(v)
                parsed.append((stamp(yr,month), x))
        sentinel = float(next(src).strip())
        for when, x in parsed:
            yield when, np.isfinite(x) and x != sentinel and abs(x)<15


def slp(path):
    with gzip.open(path, "rt", encoding="ascii") as src:
        for line in src:
            y, m = map(int, line.split())
            rows = [np.fromstring(next(src), dtype=np.int32, sep=" ") for _ in range(37)]
            if any(len(a)!=72 for a in rows):
                raise ValueError("Expected 37 x 72 pressure grid")
            grid = np.stack(rows) / 100.0
            yield stamp(y,m), bool(np.all((grid>800)&(grid<1150)))


def olr(path):
    with nc.Dataset(path) as ds:
        time = ds["time"]
        data = ds["olr"]
        if data.shape != (len(time),73,144) or data.units!="W/m^2":
            raise ValueError("OLR metadata changed")
        for i, dt in enumerate(nc.num2date(time[:],time.units)):
            x = np.ma.filled(data[i], np.nan)
            yield stamp(dt.year,dt.month), bool(np.all((x>=0)&(x<=500)))


def audit(root, name):
    path = root / name
    if path.with_name(name+".source").read_text().strip() != URLS[name]:
        raise ValueError(f"Source mismatch for {name}")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != path.with_name(name+".sha256").read_text().split()[0]:
        raise ValueError(f"Checksum mismatch for {name}")
    with Path("results/nino34/source_audit.csv").open(encoding="utf-8") as f:
        frozen = {row["source"]:row["sha256"] for row in csv.DictReader(f)}
    if frozen[name] != sha:
        raise ValueError(f"New source version for {name}. Verify revisions before reuse.")
    reader = slp if name.endswith(".gz") else olr if name.endswith(".nc") else series
    records = list(reader(path))
    dates = [k for k,_ in records]
    if dates != list(range(dates[0],dates[-1]+1)):
        raise ValueError(f"Non-contiguous calendar in {name}")
    valid = {k for k,ok in records if ok}
    needed = set(range(stamp(1983,1),stamp(2018,1)))
    # A target starting in January has February as centre. Its latest
    # atmospheric input is June of the previous year (7-month lead + 1 latency).
    affected = []
    for y in range(1984,2018):
        for m in range(1,13):
            end = stamp(y,m)+1-7-1
            if not set(range(end-2,end+1)).issubset(valid):
                affected.append(stamp(y,m))
    return [name, label(dates[0]),label(dates[-1]),len(needed-valid),len(affected),
            label(affected[0]) if affected else "", label(affected[-1]) if affected else "",sha]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path, required=True)
    args = ap.parse_args()
    if not os.getenv("SLURM_JOB_ID"):
        raise SystemExit("Run in a cluster allocation")
    rows = [audit(Path("data/external"),name) for name in URLS]
    with args.out.open("x",encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(["source","calendar_start","calendar_end","missing_months_1983_2017",
                         "affected_3mo_windows","first_affected_start","last_affected_start","sha256"])
        writer.writerows(rows)
    print("SOURCE_AUDIT_OK")


if __name__=="__main__":
    main()
