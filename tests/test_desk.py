"""Research desk: Chartink scan engine, shortlist rules, trade plan, risk check, replay, profiles."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from helpers import ROOT

import numpy as np
import pandas as pd

from core.config import load_config
from data.feed import SyntheticFeed
from data.fundamentals import load_nse_meta, parse_quote_summary, parse_timeseries, refresh_profiles
from execution.chartink import Bars, ScanError, compile_scan, evaluate, load_scans
from execution.desk import DeskRules, classify, closeness, risk_check, run_desk, setup_replay, trade_plan, upto
from execution.universe import load_universe

NSE = os.path.join(ROOT, "config_nse.yaml")
IST = "Asia/Kolkata"


def frame(close, vol=None):
    close = np.asarray(close, float)
    idx = pd.date_range("2024-01-01", periods=len(close), freq="B")
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                         "volume": vol if vol is not None else np.full(len(close), 1e6)}, index=idx)


class TestChartink(unittest.TestCase):
    def test_simple_comparisons_and_offsets(self):
        df = frame(np.arange(1, 61))
        self.assertTrue(evaluate(compile_scan("latest close > 1 day ago close"), df))
        self.assertFalse(evaluate(compile_scan("latest close < 2 days ago close"), df))
        B = Bars(df)
        self.assertEqual(compile_scan("2 days ago close")(B, 0).iloc[-1], 58)
        self.assertAlmostEqual(compile_scan('latest "close - 1 day ago close"')(B, 0).iloc[-1], 1.0)

    def test_inner_offset_is_relative_to_outer(self):
        df = frame(np.linspace(10, 50, 80))
        B = Bars(df)
        ema = df["close"].ewm(span=20, adjust=False, min_periods=20).mean()
        v = compile_scan("1 day ago ema( 1 day ago close , 20 )")(B, 0)
        self.assertAlmostEqual(v.iloc[-1], ema.iloc[-2])
        m = compile_scan("1 day ago max( 20 , latest high )")(B, 0)
        self.assertAlmostEqual(m.iloc[-1], df["high"].iloc[-21:-1].max())

    def test_crossed_above_and_volume_shocker(self):
        c = np.r_[np.full(40, 100.0), 90, 106]
        v = np.r_[np.full(41, 1e5), 2e6]
        df = frame(c, v)
        self.assertTrue(evaluate(compile_scan("( {cash} ( latest volume > latest sma( latest volume , 10 ) * 5 and "
                                              "latest close > 1 day ago close * 1.05 ) )"), df))
        self.assertTrue(evaluate(compile_scan("latest close crossed above latest sma( latest close , 5 )"), df))
        self.assertFalse(evaluate(compile_scan("latest close crossed below latest sma( latest close , 5 )"), df))

    def test_no_look_ahead_when_truncated(self):
        c = np.r_[np.full(40, 100.0), 120.0]
        df = frame(c)
        fn = compile_scan("latest close > 1 day ago close * 1.1")
        self.assertTrue(evaluate(fn, df))
        self.assertFalse(evaluate(fn, df.iloc[:-1]))  # yesterday's view cannot see today's jump

    def test_unsupported_text_is_a_clear_error(self):
        for bad in ("latest 5 minute close > 2", "weekly close > 1", "market cap > 500", "latest close >", "latest foo( 3 ) > 1"):
            with self.assertRaises(ScanError):
                compile_scan(bad)

    def test_bundled_scans_compile(self):
        scans = load_scans(Path(ROOT) / "scans")
        self.assertGreaterEqual(len(scans), 5)
        self.assertTrue(all(s.error is None for s in scans), [s.error for s in scans])


class TestDeskRules(unittest.TestCase):
    def math(self, S, strength, forced="min_confidence", raw="HOLD"):
        return {"S": S, "strength": strength, "score_floor": 0.15, "min_confidence": 0.35, "forced": forced, "raw": raw}

    def test_classify_buy_near_and_not(self):
        r = DeskRules()
        self.assertEqual(classify({"signal": "BUY", "math": self.math(0.3, 0.5, None, "BUY")}, r)[0], "BUY")
        self.assertEqual(classify({"signal": "HOLD", "math": self.math(0.20, 0.30)}, r)[0], "NEAR")
        self.assertIsNone(classify({"signal": "HOLD", "math": self.math(0.20, 0.10)}, r)[0])         # too far
        self.assertIsNone(classify({"signal": "HOLD", "math": self.math(-0.2, 0.34)}, r)[0])         # leans down
        self.assertIsNone(classify({"signal": "HOLD", "math": self.math(0.2, 0.34, "risk_veto")}, r)[0])  # vetoed
        self.assertAlmostEqual(closeness(self.math(0.15, 0.35)), 1.0)

    def test_plan_and_risk_check(self):
        r = DeskRules()
        df = frame(np.linspace(100, 120, 60), np.full(60, 1e6))
        p = trade_plan(df, r)
        self.assertAlmostEqual(p["target"] - p["entry"], r.target_r * (p["entry"] - p["stop"]), places=1)
        as_of = df.index[-1]
        ok = risk_check(p, df, as_of, {"risk_score": 0.2, "risk_veto": False}, None, True, r)
        self.assertEqual(ok["status"], "PASS")  # turnover ~Rs 12 cr, results unknown is only a warning
        soon = (as_of + pd.Timedelta(days=3)).date().isoformat()
        self.assertEqual(risk_check(p, df, as_of, {"risk_score": 0.2}, soon, True, r)["status"], "BLOCK")
        thin = frame(np.linspace(100, 120, 60), np.full(60, 1e3))
        self.assertEqual(risk_check(trade_plan(thin, r), thin, as_of, {}, None, True, r)["status"], "BLOCK")
        self.assertEqual(risk_check(p, df, as_of, {"risk_veto": True, "risk_score": 0.9}, None, True, r)["status"], "BLOCK")

    def test_replay_uses_only_completed_windows(self):
        cfg = load_config(NSE)
        r = DeskRules(replay_years=1, replay_horizon=5)
        n = 120
        df = frame(np.linspace(100, 200, n))
        cond = np.ones(n)
        cols = {"ema_fast": cond * 2, "ema_slow": cond, "adx": cond * 40, "realized_vol": cond * 0.1}
        a = setup_replay(df, cols, cfg, r)
        # today's bar is never part of a replayed outcome (every window ends before it)
        df2 = df.copy()
        df2.iloc[-1:, :4] = 1.0
        b = setup_replay(df2, cols, cfg, r)
        self.assertEqual((a["setups"], a["target"], a["stop"]), (b["setups"], b["target"], b["stop"]))
        self.assertGreater(a["setups"], 0)


class TestRunDesk(unittest.TestCase):
    def test_end_to_end_on_synthetic(self):
        cfg = load_config(NSE)
        feed = SyntheticFeed(cfg)
        start, end = pd.Timestamp("2018-01-01", tz=IST), pd.Timestamp("2020-06-30", tz=IST)
        loader = lambda s: feed.get_bars(s, start.to_pydatetime(), end.to_pydatetime())  # noqa: E731
        as_of = loader("AAA").bars.index[-1]
        scans = load_scans(Path(ROOT) / "scans")
        d = run_desk(cfg, ["AAA", "BBB", "CCC"], loader, as_of, True, "test", scans=scans,
                     profiles=lambda a, p: {"AAA": {"next_results": None, "summary": "x"}}, workers=2)
        self.assertEqual(d.scanned, 3)
        self.assertEqual(len(d.index), 3)
        self.assertIn("profile", d.details["AAA"])
        for row in d.shortlist:
            self.assertIn(row["t"], ("BUY", "NEAR"))
            self.assertIn(row["chk"], ("PASS", "BLOCK"))
        self.assertEqual(len(d.scans), len(scans))
        json.dumps(d.details, default=str)  # must be serialisable for site/company/*.json

    def test_upto_drops_later_bars_only(self):
        cfg = load_config(NSE)
        feed = SyntheticFeed(cfg)
        md = feed.get_bars("AAA", pd.Timestamp("2019-01-01", tz=IST).to_pydatetime(), pd.Timestamp("2019-06-30", tz=IST).to_pydatetime())
        cut = md.bars.index[-5]
        self.assertEqual(upto(md, cut).bars.index[-1], cut)
        self.assertIs(upto(md, md.bars.index[-1]), md)


class TestProfiles(unittest.TestCase):
    def test_parsers(self):
        qs = {"quoteSummary": {"result": [{
            "assetProfile": {"sector": "Energy", "industry": "Oil & Gas Refining & Marketing", "longBusinessSummary": "Refining, retail, digital.",
                             "fullTimeEmployees": 1000, "companyOfficers": [{"name": "A B", "title": "CMD"}]},
            "price": {"longName": "Reliance Industries Limited", "marketCap": {"raw": 1.9e13}},
            "summaryDetail": {"trailingPE": {"raw": 24.5}, "dividendYield": {"raw": 0.004}},
            "financialData": {"returnOnEquity": {"raw": 0.09}},
            "calendarEvents": {"earnings": {"earningsDate": [{"raw": 1793000000, "fmt": "2026-10-27"}]}}}], "error": None}}
        p = parse_quote_summary(qs)
        self.assertEqual(p["sector"], "Energy")
        self.assertEqual(p["stats"]["pe"], 24.5)
        self.assertEqual(p["stats"]["market_cap"], 1.9e13)
        self.assertEqual(p["people"][0]["title"], "CMD")
        self.assertRegex(p["next_results"], r"^\d{4}-\d{2}-\d{2}$")
        ts = {"timeseries": {"result": [
            {"meta": {"type": ["annualTotalRevenue"]}, "annualTotalRevenue": [
                {"asOfDate": "2025-03-31", "reportedValue": {"raw": 10.0}}, {"asOfDate": "2024-03-31", "reportedValue": {"raw": 8.0}}]},
            {"meta": {"type": ["annualNetIncome"]}, "annualNetIncome": [{"asOfDate": "2025-03-31", "reportedValue": {"raw": 2.0}}]}]}}
        t = parse_timeseries(ts)
        self.assertEqual([x["period"] for x in t["annual"]], ["2024-03-31", "2025-03-31"])
        self.assertEqual(t["annual"][-1], {"period": "2025-03-31", "revenue": 10.0, "net_income": 2.0})
        self.assertEqual(parse_quote_summary({}), {})

    def test_refresh_respects_budget_ttl_and_priority(self):
        calls = []

        class Fake:
            def fetch(self, ticker):
                calls.append(ticker)
                return {"fetched": "2026-10-20", "ticker": ticker, "results": {}}

        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)
            (cache / "OLD.json").write_text(json.dumps({"fetched": "2026-10-19", "results": {}}))
            out = refresh_profiles(["AAA", "BBB", "OLD"], cache, lambda s: s + ".NS", priority=["BBB"], budget=1,
                                   fetcher=Fake(), today="2026-10-20")
            self.assertEqual(calls, ["BBB.NS"])           # priority first, budget 1
            self.assertIn("OLD", out)                    # fresh cache reused, not refetched
            self.assertTrue((cache / "BBB.json").exists())

    def test_nse_meta_and_universe_csv(self):
        meta = load_nse_meta(Path(ROOT) / "data" / "universes" / "nifty500.csv")
        self.assertEqual(meta["RELIANCE"]["industry"], "Oil Gas & Consumable Fuels")
        syms = load_universe("nifty500")
        self.assertGreater(len(syms), 450)
        self.assertNotIn("EMBASSY", syms)    # REIT (series RR) excluded
        self.assertNotIn("DUMMYHEG", syms)   # placeholder row excluded
        self.assertTrue(set(load_universe("nifty50")) <= set(syms))


if __name__ == "__main__":
    unittest.main()
