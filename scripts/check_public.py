"""Inspect Git index blobs, never private untracked files. No network or external packages."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DENIED = {".nc", ".nc4", ".h5", ".grib", ".grib2", ".pt", ".pth", ".npy", ".npz", ".pem",
          ".key", ".ckpt", ".docx", ".pptx", ".xlsx", ".zip", ".tar", ".pdf", ".pkl", ".db",
          ".parquet", ".safetensors", ".bin", ".gz", ".log", ".sqlite"}
SENSITIVE = re.compile(
    rb"(?i)(?:[A-Z]:[\\/]Users[\\/]|/home/[a-z0-9._-]+/|-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----"
    rb"|gh[pousr]_[a-z0-9]{30,}|github_pat_[a-z0-9_]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{28,}"
    rb"|(?:^|\s)ssh-(?:rsa|ed25519) AAAA|(?<![.\d])2[0-9]0{3}[0-9]{5}(?!\d))"
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    bad = []
    files = git("ls-files", "-s", "-z").split(b"\0")[:-1]
    if not files:
        raise SystemExit("Empty Git index")
    objects = [item.split(b" ", 2)[1] for item in files if not item.startswith(b"160000 ")]
    raw_blobs = subprocess.check_output(["git", "cat-file", "--batch"], cwd=ROOT,
                                        input=b"\n".join(objects)+b"\n")
    pos = 0
    for item in files:
        attrs, raw = item.split(b"\t", 1)
        mode, oid, stage = attrs.decode().split()
        name = raw.decode("utf-8")
        path = Path(name)
        if mode=="160000" and name=="third_party/DL_ENSO":
            continue
        if (stage!="0" or mode not in {"100644","100755"} or
                path.suffix.lower() in DENIED or path.name.startswith(".env") or
                path.parts[0] in {"data","targets","runs","logs","baseline",".venv"} or
                path.name in {"auth.json","id_rsa","id_ed25519","paired_forecasts.csv",
                              "yearly_predictions.csv","run_meta.json"}):
            raise SystemExit("Review before publishing: " + name)
        end = raw_blobs.index(b"\n", pos)
        actual, kind, length = raw_blobs[pos:end].split()
        if kind != b"blob" or actual.decode() != oid:
            raise SystemExit("Unexpected Git entry: "+name)
        pos = end + 1 + int(length) + 1
        blob = raw_blobs[end+1:pos-1]
        if len(blob)>2*1024*1024 or SENSITIVE.search(blob):
            bad.append(name)
    if bad:
        raise SystemExit("Review before publishing: " + ", ".join(bad))
    print(f"Publication checks passed for {len(files)} index entries")


if __name__=="__main__":
    main()
