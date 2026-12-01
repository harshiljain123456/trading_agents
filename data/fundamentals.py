"""Company profiles for the search page: NSE name/industry + Yahoo profile, ratios and results.

Sources (all free, no account):

* NSE index constituents file (``data/universes/nifty500.csv``): company name, NSE industry, ISIN.
* Yahoo Finance ``quoteSummary`` (needs a session cookie + "crumb", fetched automatically):
  sector, industry, business description, employees, website, key people, valuation and
  profitability ratios, next results date.
* Yahoo Finance ``fundamentals-timeseries``: yearly and quarterly revenue and net profit.

Yahoo's endpoints are unofficial and can change or rate-limit. Every failure is caught and the
page simply shows less; nothing here can stop the daily run. Profiles change slowly, so each
one is cached for ``ttl_days`` and only ``budget`` profiles are refreshed per run (the
shortlist first), which keeps the run fast and polite.

Segment-wise revenue splits are not in any free feed; the business description usually names
the segments, and the NSE industry plus Yahoo sector/industry classify the company.
"""

from __future__ import annotations

import csv
import http.cookiejar
import json
import logging
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
MODULES = "assetProfile,price,summaryDetail,defaultKeyStatistics,financialData,calendarEvents"
SERIES = ("annualTotalRevenue", "annualNetIncome", "quarterlyTotalRevenue", "quarterlyNetIncome")


def load_nse_meta(path: Path) -> dict[str, dict]:
    """Symbol -> {name, industry, isin, series} from an NSE constituents CSV (missing file -> {})."""
    if not path.exists():
        return {}
    out = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            sym = (r.get("Symbol") or "").strip().upper()
            if sym:
                out[sym] = {"name": (r.get("Company Name") or "").strip(), "industry": (r.get("Industry") or "").strip(),
                            "isin": (r.get("ISIN Code") or "").strip(), "series": (r.get("Series") or "").strip()}
    return out


def _raw(d: dict | None, key: str):
    v = (d or {}).get(key)
    if isinstance(v, dict):
        return v.get("raw")
    return v


def parse_quote_summary(payload: dict) -> dict:
    """Pick the fields the page shows from a quoteSummary response (unknown/missing -> None)."""
    res = ((payload or {}).get("quoteSummary") or {}).get("result") or []
    if not res:
        return {}
    r = res[0]
    ap, pr, sd = r.get("assetProfile") or {}, r.get("price") or {}, r.get("summaryDetail") or {}
    ks, fd, ce = r.get("defaultKeyStatistics") or {}, r.get("financialData") or {}, r.get("calendarEvents") or {}
    dates = ((ce.get("earnings") or {}).get("earningsDate") or [])
    nxt = None
    for d in dates:
        if isinstance(d, dict) and d.get("raw"):
            nxt = datetime.fromtimestamp(int(d["raw"]), tz=timezone.utc).date().isoformat()
            break
    people = [{"name": o.get("name"), "title": o.get("title")} for o in (ap.get("companyOfficers") or [])[:4]
              if isinstance(o, dict) and o.get("name")]
    return {
        "long_name": pr.get("longName") or pr.get("shortName"),
        "sector": ap.get("sector"), "industry": ap.get("industry"),
        "summary": ap.get("longBusinessSummary"), "employees": ap.get("fullTimeEmployees"),
        "website": ap.get("website"), "city": ap.get("city"), "people": people,
        "stats": {
            "market_cap": _raw(pr, "marketCap") or _raw(sd, "marketCap"),
            "pe": _raw(sd, "trailingPE"), "forward_pe": _raw(sd, "forwardPE"),
            "pb": _raw(ks, "priceToBook"), "dividend_yield": _raw(sd, "dividendYield"),
            "beta": _raw(sd, "beta"), "high_52w": _raw(sd, "fiftyTwoWeekHigh"), "low_52w": _raw(sd, "fiftyTwoWeekLow"),
            "roe": _raw(fd, "returnOnEquity"), "roa": _raw(fd, "returnOnAssets"),
            "profit_margin": _raw(fd, "profitMargins"), "operating_margin": _raw(fd, "operatingMargins"),
            "revenue_growth": _raw(fd, "revenueGrowth"), "earnings_growth": _raw(fd, "earningsGrowth"),
            "debt_to_equity": _raw(fd, "debtToEquity"), "current_ratio": _raw(fd, "currentRatio"),
            "promoter_insider_pct": _raw(ks, "heldPercentInsiders"), "institution_pct": _raw(ks, "heldPercentInstitutions"),
        },
        "next_results": nxt,
    }


def parse_timeseries(payload: dict) -> dict:
    """{'annual': [{period, revenue, net_income}], 'quarterly': [...]} newest last."""
    out: dict[str, dict[str, dict]] = {"annual": {}, "quarterly": {}}
    for item in ((payload or {}).get("timeseries") or {}).get("result") or []:
        types = (item.get("meta") or {}).get("type") or []
        if not types:
            continue
        t = types[0]
        freq = "annual" if t.startswith("annual") else "quarterly" if t.startswith("quarterly") else None
        if not freq:
            continue
        key = "revenue" if t.endswith("TotalRevenue") else "net_income" if t.endswith("NetIncome") else None
        for pt in item.get(t) or []:
            if not pt or not key:
                continue
            d = pt.get("asOfDate")
            v = _raw(pt, "reportedValue")
            if d and v is not None:
                out[freq].setdefault(d, {"period": d})[key] = v
    return {k: [v[d] for d in sorted(v)] for k, v in out.items()}


class YahooProfiles:
    """Fetch profiles with a cookie/crumb session (created lazily, at most once per run)."""

    def __init__(self, timeout: float = 20.0, pause: float = 0.4):
        self.timeout, self.pause = timeout, pause
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))
        self.crumb: str | None = None
        self.crumb_failed = False

    def _get(self, url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json,text/plain,*/*"})
        with self.opener.open(req, timeout=self.timeout) as resp:  # noqa: S310 - fixed https hosts
            return resp.read()

    def _ensure_crumb(self) -> str | None:
        if self.crumb or self.crumb_failed:
            return self.crumb
        try:
            try:
                self._get("https://fc.yahoo.com")  # sets the session cookie (the page itself may 404)
            except Exception:  # noqa: BLE001 - a 404 still sets the cookie
                pass
            c = self._get("https://query2.finance.yahoo.com/v1/test/getcrumb").decode("utf-8", "replace").strip()
            if c and len(c) < 40 and "<" not in c:
                self.crumb = c
            else:
                self.crumb_failed = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Yahoo crumb unavailable (%s); profiles will show results data only", exc)
            self.crumb_failed = True
        return self.crumb

    def fetch(self, ticker: str) -> dict:
        """Profile for a Yahoo ticker (e.g. RELIANCE.NS); partial results on partial failure."""
        out: dict = {"fetched": datetime.now(timezone.utc).date().isoformat(), "ticker": ticker}
        crumb = self._ensure_crumb()
        if crumb:
            q = urllib.parse.urlencode({"modules": MODULES, "crumb": crumb})
            try:
                out.update(parse_quote_summary(json.loads(self._get(
                    f"https://query2.finance.yahoo.com/v10/finance/quoteSummary/{urllib.parse.quote(ticker)}?{q}"))))
            except Exception as exc:  # noqa: BLE001
                out["profile_error"] = f"{type(exc).__name__}"
            time.sleep(self.pause)
        now = int(time.time())
        q = urllib.parse.urlencode({"type": ",".join(SERIES), "period1": now - 6 * 366 * 86400, "period2": now})
        try:
            out["results"] = parse_timeseries(json.loads(self._get(
                f"https://query2.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/{urllib.parse.quote(ticker)}?{q}")))
        except Exception as exc:  # noqa: BLE001
            out["results_error"] = f"{type(exc).__name__}"
        time.sleep(self.pause)
        return out


def refresh_profiles(symbols: list[str], cache_dir: Path, ticker_of, priority: list[str] | None = None,
                     ttl_days: int = 7, budget: int = 120, fetcher: YahooProfiles | None = None,
                     today: str | None = None) -> dict[str, dict]:
    """Return cached profiles for ``symbols``, refreshing at most ``budget`` stale ones.

    Order of refresh: ``priority`` symbols first (the shortlist), then the oldest cache entries.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    today_d = datetime.fromisoformat(today).date() if today else datetime.now(timezone.utc).date()
    have: dict[str, dict] = {}
    for s in symbols:
        p = cache_dir / f"{_safe(s)}.json"
        if p.exists():
            try:
                have[s] = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass

    def age(s: str) -> int:
        f = (have.get(s) or {}).get("fetched")
        try:
            return (today_d - datetime.fromisoformat(f).date()).days if f else 10_000
        except ValueError:
            return 10_000

    stale = [s for s in symbols if age(s) >= ttl_days]
    pri = [s for s in (priority or []) if s in stale]
    order = pri + sorted([s for s in stale if s not in pri], key=age, reverse=True)
    if order and budget > 0:
        fetcher = fetcher or YahooProfiles()
        for s in order[:budget]:
            try:
                prof = fetcher.fetch(ticker_of(s))
            except Exception as exc:  # noqa: BLE001 - never stop the run
                logger.warning("profile %s failed: %s", s, exc)
                continue
            if "results" in prof or "summary" in prof or "stats" in prof:
                have[s] = prof
                (cache_dir / f"{_safe(s)}.json").write_text(json.dumps(prof, default=str), encoding="utf-8")
    return have


def _safe(sym: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in sym)
