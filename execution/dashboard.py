"""Build the self-contained web dashboard (site/index.html) from a daily signal run.

The page needs no server: the main data is embedded as JSON; each company's detail page data
is a small file in ``site/company/`` loaded on demand by the search. The paper book keeps
running in the background (``paper/``) but is not published on the site.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from execution.agent_panel import AGENT_LABELS

TEMPLATE = Path(__file__).with_name("dashboard_template.html")


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def safe_name(sym: str) -> str:
    """File name used for ``site/company/<name>.json`` (the page computes the same)."""
    return "".join(ch if ch.isalnum() else "_" for ch in sym.upper())


def dashboard_data(rep, paper_dir: Path, universe: str, index_symbol: str = "NIFTY50", desk=None) -> dict:
    """Published page data. Paper-book fields are deliberately left out (it runs in the background)."""
    panel = rep.panel or []
    card = rep.scorecard
    return {
        "universe": universe,
        "updated": pd.Timestamp.now(tz="Asia/Kolkata").strftime("%d-%b-%Y %H:%M IST"),
        "as_of": f"{rep.as_of:%a %d-%b-%Y}",
        "next_session": f"{rep.next_session:%a %d-%b}",
        "filter": "INVESTED" if rep.filter_now > 0 else "IN CASH",
        "filter_changed": rep.filter_now != rep.filter_prev,
        "action": rep.action,
        "nifty": {"close": rep.nifty_close, "ema_fast": rep.ema_fast, "ema_slow": rep.ema_slow, "adx": rep.adx,
                  "regime": rep.regime_summary},
        # paper-book notes stay in the console log; the site only shows data notes
        "warnings": [w for w in rep.warnings if "paper" not in w.lower() and "order size" not in w.lower()]
                    + (list(desk.warnings) if desk else []),
        "nifty_hist": rep.nifty_hist,
        "agent_labels": AGENT_LABELS,
        "panel_nifty": [r for r in panel if r["symbol"] == index_symbol],
        "scorecard": None if card is None else {
            "horizon": card.horizon, "matured_days": card.matured_days, "baseline": card.baseline_up_share,
            "scores": [asdict(s) for s in card.scores]},
        "desk": None if desk is None else {
            "universe": desk.universe, "as_of": desk.as_of, "scanned": desk.scanned, "skipped": len(desk.skipped),
            "shortlist": desk.shortlist, "index": desk.index, "scans": desk.scans, "rules": desk.rules},
    }


def build_dashboard(rep, paper_dir: Path, out_dir: Path, universe: str, desk=None) -> Path:
    """Write ``out_dir/index.html``, ``out_dir/data.json`` and ``out_dir/company/*.json``."""
    data = dashboard_data(rep, paper_dir, universe, desk=desk)
    out_dir.mkdir(parents=True, exist_ok=True)
    if desk is not None:
        comp = out_dir / "company"
        comp.mkdir(exist_ok=True)
        for old in comp.glob("*.json"):
            old.unlink()
        for sym, det in desk.details.items():
            (comp / f"{safe_name(sym)}.json").write_text(
                json.dumps(det, default=str, separators=(",", ":")), encoding="utf-8")
    payload = json.dumps(data, default=str, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", payload)
    path = out_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    (out_dir / "data.json").write_text(json.dumps(data, default=str, indent=1), encoding="utf-8")
    return path
