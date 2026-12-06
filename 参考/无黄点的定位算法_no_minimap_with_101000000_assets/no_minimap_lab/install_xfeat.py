"""Fetch a pinned official XFeat implementation into this experiment only."""
import hashlib
import json
from pathlib import Path
import urllib.request

COMMIT = "e92685f57f8318b18725c5c8c0bd28c7fe188d9a"
BASE = f"https://raw.githubusercontent.com/verlab/accelerated_features/{COMMIT}"
DEST = Path(__file__).resolve().parent / "third_party" / "xfeat"
FILES = ("modules/model.py", "modules/interpolator.py", "modules/xfeat.py", "weights/xfeat.pt", "LICENSE")


def main():
    hashes = {}
    for relative in FILES:
        request = urllib.request.Request(f"{BASE}/{relative}", headers={"User-Agent": "no-minimap-lab"})
        data = urllib.request.urlopen(request, timeout=60).read()
        hashes[relative] = hashlib.sha256(data).hexdigest()
        if relative == "modules/xfeat.py":
            data = data.replace(b"from modules.model import", b"from .model import")
            data = data.replace(b"from modules.interpolator import", b"from .interpolator import")
            data = data.replace(b"from modules.lighterglue import", b"from .lighterglue import")
        path = DEST / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(f"Saved {relative}: {len(data)} bytes", flush=True)
    (DEST / "provenance.json").write_text(json.dumps(dict(repository="https://github.com/verlab/accelerated_features",
        commit=COMMIT, original_sha256=hashes, local_changes="xfeat.py: package-relative imports only"), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
