"""Rebuild data/nist_resistivity.csv from the NIST data file (checks SHA-256).

    python scripts/fetch_nist_gauge.py            # download, convert, write the CSV
    python scripts/fetch_nist_gauge.py --check    # download, convert, compare with the committed CSV
    python scripts/fetch_nist_gauge.py --from-file MPC61.DAT   # convert a file you already have

The conversion only changes the layout: header text dropped, wafer / probe / date /
operator codes written as integers, decimals kept exactly as published. The same
300 rows are printed on the handbook page mpc6111.htm.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "nist_resistivity.csv"
URL = "https://www.itl.nist.gov/div898/handbook/datasets/MPC61.DAT"
SHA256 = "2ab7c750254435982b166a7005c767d1c509ae7e220221302e3b82f5c0d40bb9"
HEADER = "run,wafer,probe,month,day,operator,temp_c,mean_ohm_cm,sd_ohm_cm"
ROW = re.compile(r"^\s*[12]\s+1[34]\d\.\s")


def convert(raw: bytes) -> bytes:
    """MPC61.DAT text -> CSV bytes with LF line endings."""
    lines = [HEADER]
    for line in raw.decode("latin-1").splitlines():
        if ROW.match(line):
            t = line.split()
            lines.append(",".join([v.rstrip(".") for v in t[:6]] + t[6:9]))
    if len(lines) != 301:
        raise SystemExit(f"expected 300 data rows, found {len(lines) - 1}")
    return ("\n".join(lines) + "\n").encode("ascii")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--from-file", type=Path)
    a = ap.parse_args()
    if a.from_file:
        raw = a.from_file.read_bytes()
    else:
        # the server answers 403 to the default "Python-urllib" agent; name the script instead
        req = urllib.request.Request(URL, headers={"User-Agent": "fetch_nist_gauge.py"})
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
    got = hashlib.sha256(raw).hexdigest()
    if got != SHA256:
        print(f"SHA-256 mismatch for {URL}\n  expected {SHA256}\n  got      {got}", file=sys.stderr)
        return 1
    out = convert(raw)
    if a.check:
        same = OUT.is_file() and OUT.read_bytes() == out
        print("CSV matches the NIST file" if same else "CSV differs from the NIST file")
        return 0 if same else 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(out)
    print(f"wrote {OUT.name}, SHA-256 {hashlib.sha256(out).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
