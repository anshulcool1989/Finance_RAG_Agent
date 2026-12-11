"""Download the five filings from their official URLs into data/pdfs/ (only those missing).

The PDFs are committed to the repo, so this is only needed if you removed them or want
to refresh. Some exchanges block non-browser clients; download by hand if a URL fails."""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"


def main() -> int:
    out = ROOT / "data" / "pdfs"
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for doc in json.loads((ROOT / "data" / "documents.json").read_text()):
        target = out / doc["file"]
        if target.exists():
            print(f"have {target.name}")
            continue
        print(f"downloading {doc['source_url']}")
        try:
            req = urllib.request.Request(doc["source_url"], headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF"):
                raise ValueError("response is not a PDF")
            target.write_bytes(data)
            print(f"  saved {target.name} ({len(data) / 1e6:.1f} MB)")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAILED: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
