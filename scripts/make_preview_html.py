"""Pack a built site folder (index.html + company/*.json) into ONE html file you can double-click.

    python scripts/make_preview_html.py preview_build/site site_preview_full.html
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(site: str, out: str) -> int:
    site_dir = Path(site)
    tpl = Path(__file__).resolve().parent.parent / "execution" / "dashboard_template.html"
    if (site_dir / "data.json").exists() and tpl.exists():
        # re-render with the CURRENT page design, so design changes show without a 20-minute rebuild
        data = json.loads((site_dir / "data.json").read_text(encoding="utf-8"))
        payload = json.dumps(data, default=str, separators=(",", ":")).replace("</", "<\\/")
        html = tpl.read_text(encoding="utf-8").replace("/*__DATA__*/null", payload)
    else:
        html = (site_dir / "index.html").read_text(encoding="utf-8")
    companies = {}
    for f in sorted((site_dir / "company").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        companies[d["symbol"]] = d
    blob = json.dumps(companies, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("<script>\nconst D =", f"<script>window.COMPANIES={blob};</script>\n<script>\nconst D =", 1)
    html = html.replace("<h1>Nifty research desk</h1>",
                        '<h1>Nifty research desk <span style="font-size:12px;font-weight:600;color:var(--warning)">PREVIEW</span></h1>', 1)
    Path(out).write_text(html, encoding="utf-8")
    print(f"wrote {out}: {len(companies)} companies, {Path(out).stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main(*(sys.argv[1:3] if len(sys.argv) >= 3 else ("preview_build/site", "site_preview_full.html"))))
