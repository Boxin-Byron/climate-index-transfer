"""Check byte lengths and published checksums, also record a local SHA-256 inventory."""
import json
import hashlib
from pathlib import Path

data = Path("data")
spec = json.loads(Path("docs/zenodo-4646653.json").read_text())
assert spec["doi"] == "10.5281/zenodo.4646653" and len(spec["files"]) == 8
lines = []
for item in sorted(spec["files"], key=lambda item: item["key"]):
    name = item["key"]
    assert Path(name).name == name and name.endswith(".nc")
    src = data / name
    assert src.stat().st_size == item["size"], name
    md5, sha = hashlib.md5(), hashlib.sha256()
    with src.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            md5.update(block)
            sha.update(block)
    assert "md5:" + md5.hexdigest() == item["checksum"], name
    lines.append(f"{sha.hexdigest()}  {src}")
    print("PASS", name)
inventory = data / "verified.sha256"
text = "\n".join(lines) + "\n"
if inventory.exists():
    assert inventory.read_text() == text
else:
    inventory.write_text(text)
