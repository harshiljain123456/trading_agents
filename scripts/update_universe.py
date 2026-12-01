"""Refresh data/universes/nifty500.csv from NSE's published constituents file.

Run by the daily GitHub workflow (a failure keeps the existing file). Locally:
    python scripts/update_universe.py
The file is only replaced if the download looks complete (correct header, >= 450 rows).
"""

from __future__ import annotations

import csv
import io
import sys
import urllib.request
from pathlib import Path

URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
OUT = Path(__file__).resolve().parent.parent / "data" / "universes" / "nifty500.csv"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"


def main() -> int:
    req = urllib.request.Request(URL, headers={"User-Agent": UA, "Accept": "text/csv,*/*"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 - fixed NSE host
            text = r.read().decode("utf-8-sig")
    except Exception as exc:  # noqa: BLE001
        print(f"NSE download failed ({exc}); keeping {OUT.name}")
        return 0
    rows = list(csv.DictReader(io.StringIO(text)))
    need = {"Company Name", "Industry", "Symbol", "Series", "ISIN Code"}
    if not rows or not need <= set(rows[0]) or len(rows) < 450:
        print(f"NSE file looks incomplete ({len(rows)} rows); keeping {OUT.name}")
        return 0
    old = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
    new = text.replace("\r\n", "\n")
    if new.strip() != old.strip():
        OUT.write_text(new, encoding="utf-8")
        print(f"updated {OUT.name}: {len(rows)} rows")
    else:
        print(f"{OUT.name} unchanged ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
