"""Research desk: scan a wide universe in the background and keep only what is worth a look.

For every stock (Nifty 500 by default) at the latest completed close:

1. the full agent panel + BOSS decision (same code as the Nifty 50 panel);
2. a shortlist: BOSS **BUY**, plus **near-BUY** - the vote leans up and is held back only by
   the strength/score bars, and has covered at least ``near_threshold`` of the distance to them;
3. for each shortlisted stock, ideas adapted from the day-trader-skill pack to daily NSE bars:

   * **trade plan written before entry** - stop = close - ``atr_mult`` x ATR(14),
     target = close + ``target_r`` x risk (R = close - stop);
   * **PASS / BLOCK risk check** - fixed rules (stop width, liquidity, results date,
     risk-agent veto, data freshness; market filter off is a warning);
   * **setup replay** ("time machine") - every past day in the last ``replay_years`` when the
     Trend agent's BUY condition held, the same stop/target rule is replayed on the following
     ``replay_horizon`` sessions; reports how often the target or the stop came first.
     Only setups whose whole outcome window lies before today are used (no look-ahead);
   * position size is computed in the browser from the viewer's own capital and max loss.

4. Chartink-style scans (``scans/*.txt``) run on the same bars.

All rule numbers are fixed in :class:`DeskRules` before looking at any result and are not tuned.
Nothing here places orders or changes the paper book.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from core.config import FrameworkConfig
from core.feature_bus import compute_features
from data.feed import MarketData
from execution.agent_panel import panel_for
from execution.chartink import Scan, daily_frame, evaluate

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeskRules:
    """Fixed in advance (not fitted). Change only with a reason written down first."""

    near_threshold: float = 0.70       # near-BUY: >= 70% of the way to both BOSS bars
    atr_window: int = 14
    atr_mult: float = 2.0              # stop distance in ATRs
    target_r: float = 2.0              # target = 2R
    max_stop_pct: float = 0.08         # BLOCK if the stop is more than 8% away
    min_turnover_cr: float = 5.0       # BLOCK if median daily traded value (20d) < Rs 5 crore
    results_block_days: int = 7        # BLOCK if quarterly results are due within 7 days
    replay_years: int = 5
    replay_horizon: int = 20           # sessions to hold before a time exit in the replay
    history_closes: int = 250          # closes stored for the company page chart


def upto(md: MarketData, as_of: pd.Timestamp) -> MarketData:
    """Bars up to and including ``as_of``'s date (drops later bars; never adds any)."""
    keep = md.bars.index.normalize() <= as_of.normalize()
    return md if keep.all() else dataclasses.replace(md, bars=md.bars.loc[keep])


def closeness(m: dict) -> float:
    """How far the BOSS vote has come towards a BUY, 0..1 (1 = both bars cleared)."""
    s, floor, st, mc = m.get("S") or 0.0, m.get("score_floor") or 1.0, m.get("strength") or 0.0, m.get("min_confidence") or 1.0
    if s <= 0:
        return 0.0
    return float(min(1.0, s / floor, st / mc))


def classify(boss: dict, rules: DeskRules) -> tuple[str | None, float]:
    """('BUY' | 'NEAR' | None, closeness) from a boss panel row."""
    m = boss.get("math") or {}
    c = closeness(m)
    if boss.get("signal") == "BUY":
        return "BUY", 1.0
    forced = set(filter(None, (m.get("forced") or "").split(";")))
    if m.get("S", 0) > 0 and m.get("raw") != "SELL" and forced and forced <= {"min_confidence", "directional_score_floor"} \
            and c >= rules.near_threshold:
        return "NEAR", c
    return None, c


def _atr(df: pd.DataFrame, n: int) -> pd.Series:
    prev = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def trade_plan(df: pd.DataFrame, rules: DeskRules) -> dict | None:
    """Stop / target / R from the last close (entry reference; real fill is the next open)."""
    a = _atr(df, rules.atr_window)
    if not len(a) or np.isnan(a.iloc[-1]):
        return None
    entry, atr = float(df["close"].iloc[-1]), float(a.iloc[-1])
    stop = entry - rules.atr_mult * atr
    risk = entry - stop
    if risk <= 0 or stop <= 0:
        return None
    return {"entry": round(entry, 2), "stop": round(stop, 2), "target": round(entry + rules.target_r * risk, 2),
            "risk": round(risk, 2), "stop_pct": round(risk / entry, 4), "rr": rules.target_r, "atr": round(atr, 2)}


def turnover_cr(df: pd.DataFrame, n: int = 20) -> float | None:
    v = (df["close"] * df["volume"]).tail(n)
    return None if v.empty or v.isna().all() else float(v.median() / 1e7)


def risk_check(plan: dict | None, df: pd.DataFrame, as_of: pd.Timestamp, boss_math: dict, next_results: str | None,
               market_on: bool, rules: DeskRules) -> dict:
    """PASS / BLOCK with every check listed (ok / block / warn) and a plain reason."""
    checks = []

    def add(name: str, level: str, detail: str) -> None:
        checks.append({"name": name, "level": level, "detail": detail})

    fresh = df.index[-1].normalize() == as_of.normalize()
    add("Fresh data", "ok" if fresh else "block",
        f"last bar {df.index[-1].date()}" + ("" if fresh else f" is older than {as_of.date()}"))
    if plan is None:
        add("Stop distance", "block", "not enough history to place a stop")
    else:
        ok = plan["stop_pct"] <= rules.max_stop_pct
        add("Stop distance", "ok" if ok else "block",
            f"stop {plan['stop_pct']:.1%} below the close (limit {rules.max_stop_pct:.0%})")
    t = turnover_cr(df)
    if t is None or t == 0:
        add("Liquidity", "warn", "no volume data")
    else:
        add("Liquidity", "ok" if t >= rules.min_turnover_cr else "block",
            f"median daily traded value Rs {t:,.1f} cr (needs Rs {rules.min_turnover_cr:g} cr)")
    if next_results:
        try:
            days = (pd.Timestamp(next_results).date() - as_of.date()).days
        except (ValueError, TypeError):
            days = None
        if days is None:
            add("Results date", "warn", "results date unreadable")
        elif 0 <= days <= rules.results_block_days:
            add("Results date", "block", f"results due {next_results} (in {days} days): gap risk")
        else:
            add("Results date", "ok", f"next results {next_results}")
    else:
        add("Results date", "warn", "next results date unknown - check before buying")
    veto = bool(boss_math.get("risk_veto"))
    rs = boss_math.get("risk_score")
    add("Risk agent", "block" if veto else "ok",
        f"risk score {rs:.2f}" + (" above the veto level" if veto else "") if rs is not None else "risk score n/a")
    add("Market trend", "ok" if market_on else "warn",
        "Nifty is in a healthy uptrend" if market_on else "Nifty is in a downtrend: be selective")
    status = "BLOCK" if any(c["level"] == "block" for c in checks) else "PASS"
    return {"status": status, "checks": checks,
            "reason": "; ".join(c["detail"] for c in checks if c["level"] == "block") or
                      ("passes; warnings: " + "; ".join(c["name"] for c in checks if c["level"] == "warn")
                       if any(c["level"] == "warn" for c in checks) else "all checks pass")}


def setup_replay(df: pd.DataFrame, ff_cols: dict[str, np.ndarray], cfg: FrameworkConfig, rules: DeskRules) -> dict:
    """Replay the stop/target rule on past days when the Trend agent's BUY condition held.

    Condition (same thresholds as the Trend agent): EMA20 > EMA100, ADX >= adx_trend and
    realised volatility below the 'volatile' level. Entry = next open; stop/target from the
    ATR on the setup day; exit at stop, target or after ``replay_horizon`` sessions. If a day
    touches both stop and target, the stop is counted (conservative). Setups do not overlap.
    """
    p = cfg.agents.regime_detector
    ef, es, ad, rv = (ff_cols[k] for k in ("ema_fast", "ema_slow", "adx", "realized_vol"))
    with np.errstate(invalid="ignore"):
        cond = (ef > es) & (ad >= p.adx_trend) & (rv < p.volatile_rv)
    o, h, lo, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr = _atr(df, rules.atr_window).to_numpy()
    n, H = len(df), rules.replay_horizon
    start = max(0, n - int(rules.replay_years * 250))
    res = {"target": 0, "stop": 0, "time": 0, "r": []}
    i = start
    while i < n - H - 1:  # outcome window must be complete before the last bar
        if not cond[i] or np.isnan(atr[i]):
            i += 1
            continue
        entry = o[i + 1]
        stop, risk = entry - rules.atr_mult * atr[i], rules.atr_mult * atr[i]
        target = entry + rules.target_r * risk
        out, r, j = "time", None, i + 1
        for j in range(i + 1, i + 1 + H):
            if lo[j] <= stop:
                out, r = "stop", -1.0
                break
            if h[j] >= target:
                out, r = "target", rules.target_r
                break
        if r is None:
            r = (c[j] - entry) / risk
        res[out] += 1
        res["r"].append(r)
        i = j + 1
    k = len(res["r"])
    return {"setups": k, "target": res["target"], "stop": res["stop"], "time": res["time"],
            "target_pct": res["target"] / k if k else None, "stop_pct": res["stop"] / k if k else None,
            "avg_r": float(np.mean(res["r"])) if k else None, "years": rules.replay_years, "horizon": H,
            "now": bool(cond[-1]) if n else False}


@dataclass
class DeskResult:
    as_of: str
    universe: str
    scanned: int
    skipped: dict[str, str]
    index: list[dict]                 # every scanned stock (compact, for search)
    shortlist: list[dict]             # BUY + NEAR with plan/check/replay
    details: dict[str, dict]          # per-symbol detail for the company page
    scans: list[dict]
    rules: dict
    warnings: list[str] = field(default_factory=list)


def run_desk(cfg: FrameworkConfig, symbols: list[str], loader: Callable[[str], MarketData], as_of: pd.Timestamp,
             market_on: bool, universe: str, meta: dict[str, dict] | None = None, scans: list[Scan] | None = None,
             profiles: Callable[[list[str], list[str]], dict[str, dict]] | None = None,
             rules: DeskRules = DeskRules(), workers: int = 6,
             progress: Callable[[int, int, str], None] | None = None) -> DeskResult:
    """Scan ``symbols`` at ``as_of``. ``profiles(all_symbols, priority)`` returns company profiles."""
    meta, scans = meta or {}, scans or []
    skipped: dict[str, str] = {}

    def fetch(sym: str):
        try:
            return sym, loader(sym)
        except Exception as exc:  # one bad symbol never stops the scan
            return sym, exc

    loaded: dict[str, MarketData] = {}
    if symbols:  # first one alone so the shared Nifty / VIX series are downloaded once
        got = [fetch(symbols[0])]
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for k, r in enumerate(ex.map(fetch, symbols[1:]), start=2):
                got.append(r)
                if progress and k % 50 == 0:
                    progress(k, len(symbols), r[0])
        for sym, md in got:
            if isinstance(md, Exception):
                skipped[sym] = f"{type(md).__name__}: {md}"[:160]
            else:
                loaded[sym] = md
    # Judge every stock at one close: the Nifty's, or the most common newer stock close when
    # Yahoo is late with the index bar (later bars are dropped, never invented).
    nifty_day = pd.Timestamp(as_of).normalize()
    lasts = pd.Series([md.bars.index[-1].normalize() for md in loaded.values()])
    if len(lasts):
        common = lasts.mode().max()
        if common > as_of.normalize():
            as_of = common
    as_of = pd.Timestamp(as_of)

    def one(sym: str):
        try:
            md = upto(loaded[sym], as_of)
            if md.bars.index[-1].normalize() != as_of.normalize():
                raise ValueError(f"no bar for {as_of.date()} (last {md.bars.index[-1].date()})")
            rows = panel_for(cfg, md)
            ff = compute_features(md, cfg)
            cols = {k: ff.column(k) for k in ("ema_fast", "ema_slow", "adx", "realized_vol")}
            df = md.bars[["open", "high", "low", "close", "volume"]].astype(float)
            return sym, (rows, cols, df)
        except Exception as exc:  # noqa: BLE001
            return sym, exc

    results: dict[str, tuple] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for sym, r in ex.map(one, list(loaded)):
            if isinstance(r, Exception):
                skipped[sym] = f"{type(r).__name__}: {r}"[:160]
            else:
                results[sym] = r

    index, short, details = [], [], {}
    for sym in symbols:
        if sym not in results:
            continue
        rows, cols, df = results[sym]
        views = {r["agent"]: {"s": r["signal"] if r["available"] else "n/a", "c": r["confidence"],
                              "why": r.get("why") or r["summary"], "in": r.get("inputs", {})} for r in rows}
        boss = next((r for r in rows if r["agent"] == "boss"), None)
        bm = (boss or {}).get("math") or {}
        if boss:
            views["boss"]["math"] = bm
        tag, near = classify(boss, rules) if boss else (None, 0.0)
        close = float(df["close"].iloc[-1])
        chg = float(close / df["close"].iloc[-2] - 1) if len(df) > 1 else None
        m = meta.get(sym, {})
        index.append({"s": sym, "n": m.get("name") or sym, "i": m.get("industry") or "", "c": round(close, 2),
                      "d": None if chg is None else round(chg, 4), "b": views.get("boss", {}).get("s", "n/a"),
                      "t": tag, "k": round(near, 3)})
        det = {"symbol": sym, "name": m.get("name") or sym, "industry_nse": m.get("industry"), "isin": m.get("isin"),
               "close": round(close, 2), "change": chg, "views": views, "tag": tag, "near": round(near, 3),
               "prices": [[str(d.date()), round(float(v), 2)] for d, v in df["close"].tail(rules.history_closes).items()],
               "high_52w": round(float(df["high"].tail(250).max()), 2), "low_52w": round(float(df["low"].tail(250).min()), 2),
               "turnover_cr": turnover_cr(df), "scans": []}
        if tag:
            det["plan"] = trade_plan(df, rules)
            det["replay"] = setup_replay(df, cols, cfg, rules)
        details[sym] = det

    # Chartink-style scans
    scan_out = []
    for sc in scans:
        item = {"id": sc.sid, "name": sc.name, "clause": sc.clause, "source": sc.source, "note": sc.note,
                "error": sc.error, "matches": []}
        if sc.fn is not None:
            errs = 0
            for sym in symbols:
                if sym not in results:
                    continue
                try:
                    if evaluate(sc.fn, daily_frame(results[sym][2])):
                        item["matches"].append(sym)
                        details[sym]["scans"].append(sc.name)
                except Exception as exc:  # noqa: BLE001
                    errs += 1
                    if not item["error"]:
                        item["error"] = f"failed on some stocks ({type(exc).__name__}: {exc})"[:200]
        scan_out.append(item)

    # profiles (shortlist first), then the risk check that needs the results date
    tagged = [d["symbol"] for d in details.values() if d["tag"]]
    profs = {}
    if profiles:
        try:
            profs = profiles(list(details), tagged) or {}
        except Exception as exc:  # noqa: BLE001
            logger.warning("company profiles unavailable: %s", exc)
    for sym, det in details.items():
        if sym in profs:
            det["profile"] = profs[sym]
        if det["tag"]:
            det["check"] = risk_check(det.get("plan"), results[sym][2], as_of, det["views"].get("boss", {}).get("math", {}),
                                      (profs.get(sym) or {}).get("next_results"), market_on, rules)
            p = det.get("plan") or {}
            rp = det.get("replay") or {}
            short.append({"s": sym, "n": det["name"], "i": det.get("industry_nse") or "", "t": det["tag"], "k": det["near"],
                          "c": det["close"], "d": det["change"], "conf": det["views"]["boss"]["c"],
                          "S": det["views"]["boss"].get("math", {}).get("S"),
                          "why": det["views"]["boss"]["why"], "plan": p or None,
                          "chk": det["check"]["status"], "chk_why": det["check"]["reason"],
                          "rp": {k: rp.get(k) for k in ("setups", "target_pct", "stop_pct", "avg_r")} if rp else None,
                          "agree": sum(1 for a, v in det["views"].items() if a != "boss" and v["s"] == "BUY"),
                          "against": sum(1 for a, v in det["views"].items() if a != "boss" and v["s"] == "SELL"),
                          "scans": det["scans"]})
    short.sort(key=lambda r: (r["t"] != "BUY", r["chk"] != "PASS", -r["k"], -(r["conf"] or 0)))
    warnings = []
    if as_of.normalize() != nifty_day:
        warnings.append(f"Yahoo has no Nifty 50 bar after {nifty_day.date()} yet; the stock scan uses the "
                        f"{as_of.date()} close, the Nifty trend and Nifty agent views use {nifty_day.date()}")
    if skipped:
        warnings.append(f"{len(skipped)} of {len(symbols)} stocks could not be scanned today (download or too little history)")
    return DeskResult(str(as_of.date()), universe, len(results), skipped, index, short, details, scan_out,
                      dataclasses.asdict(rules), warnings)
