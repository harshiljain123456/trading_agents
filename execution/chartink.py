"""Run Chartink-style scan clauses on our own daily data.

Chartink (chartink.com) shows each screener's "scan clause" - a small text formula such as::

    ( {cash} ( latest close > latest ema( latest close , 20 )
               and latest volume > latest sma( latest volume , 20 ) * 2 ) )

You copy that text into a file in ``scans/`` and this module evaluates it every day on the
same Yahoo end-of-day bars the agents use. Nothing is fetched from Chartink itself.

Supported (daily candles only):

* values ``open high low close volume``, numbers, ``+ - * /``, brackets, and quoted
  expressions (``latest "close - 1 day ago close"``);
* time offsets ``latest``, ``N day(s) ago``, ``N candle(s) ago``, ``daily``;
* functions ``sma ema wma rsi atr max min abs adx supertrend`` plus
  ``macd line|signal|histogram( slow, fast, signal )``, ``upper|lower bollinger band( n, k )``,
  ``adx di positive|negative( n )``;
* comparisons ``> >= < <= = !=`` and ``crossed above`` / ``crossed below``;
* ``and``, ``or``, ``not``; segment tags like ``{cash}`` or ``{33489}`` are ignored (the
  universe is our own list).

Anything else (intraday candles, weekly/monthly candles, fundamentals such as market cap)
raises :class:`ScanError` with a plain message, so a scan never silently means something else.

Offsets inside a function are measured from the function's own bar, so
``1 day ago ema( 1 day ago close , 20 )`` is yesterday's 20-day EMA (not two days ago).
Only bars up to the evaluation date are used: no look-ahead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from indicators.trend import adx as _adx
from indicators.trend import ema as _ema
from indicators.volatility import atr as _atr


class ScanError(ValueError):
    """The scan text uses something this engine does not support (message is user-facing)."""


FIELDS = ("open", "high", "low", "close", "volume")
_TOKEN = re.compile(r"\s*(?:(\{[^}]*\})|(\"[^\"]*\")|(\d+(?:\.\d+)?)|(>=|<=|!=|[-+*/(),><=])|([a-z_]+))")


def tokenize(text: str) -> list[str]:
    s = text.lower().replace("“", '"').replace("”", '"')
    out, pos = [], 0
    while pos < len(s):
        if s[pos:].strip() == "":
            break
        m = _TOKEN.match(s, pos)
        if not m or m.end() == pos:
            raise ScanError(f"cannot read the scan near: '{s[pos:pos + 25].strip()}'")
        pos = m.end()
        seg, quoted, num, sym, word = m.groups()
        if seg:
            continue  # {cash}, {33489}: segment filters are ignored
        out.append(quoted or num or sym or word)
    return out


@dataclass
class Bars:
    """Daily OHLCV indexed by date (the evaluation bar is the last row)."""

    df: pd.DataFrame
    cache: dict = field(default_factory=dict)

    def col(self, name: str) -> pd.Series:
        return self.df[name].astype(float)


class _Parser:
    """Recursive-descent parser producing small closures ``f(bars) -> pd.Series``."""

    def __init__(self, tokens: list[str]):
        self.t, self.i = tokens, 0

    # -- helpers --------------------------------------------------------------------------------
    def peek(self, k: int = 0) -> str | None:
        j = self.i + k
        return self.t[j] if j < len(self.t) else None

    def take(self, want: str | None = None) -> str:
        tok = self.peek()
        if tok is None:
            raise ScanError("the scan ends too early (missing a value or a bracket?)")
        if want is not None and tok != want:
            raise ScanError(f"expected '{want}' but found '{tok}'")
        self.i += 1
        return tok

    def done(self) -> bool:
        return self.i >= len(self.t)

    # -- grammar --------------------------------------------------------------------------------
    def parse(self):
        node = self.or_expr()
        if not self.done():
            raise ScanError(f"unexpected '{self.peek()}' in the scan")
        return node

    def or_expr(self):
        node = self.and_expr()
        while self.peek() == "or":
            self.take()
            left, right = node, self.and_expr()
            node = (lambda a, b: lambda B, o: _bool(a(B, o)) | _bool(b(B, o)))(left, right)
        return node

    def and_expr(self):
        node = self.not_expr()
        while self.peek() == "and":
            self.take()
            left, right = node, self.not_expr()
            node = (lambda a, b: lambda B, o: _bool(a(B, o)) & _bool(b(B, o)))(left, right)
        return node

    def not_expr(self):
        if self.peek() == "not":
            self.take()
            inner = self.not_expr()
            return lambda B, o: ~_bool(inner(B, o))
        return self.comparison()

    def comparison(self):
        left = self.arith()
        tok = self.peek()
        if tok in (">", "<", ">=", "<=", "=", "!="):
            self.take()
            right = self.arith()
            ops = {">": np.greater, "<": np.less, ">=": np.greater_equal, "<=": np.less_equal,
                   "=": np.isclose, "!=": lambda a, b: ~np.isclose(a, b)}
            op = ops[tok]
            return lambda B, o: _cmp(op, left(B, o), right(B, o))
        if tok == "crossed":
            self.take()
            side = self.take()
            if side not in ("above", "below"):
                raise ScanError("use 'crossed above' or 'crossed below'")
            right = self.arith()

            def crossed(B, o, a=left, b=right, up=side == "above"):
                x, y = _series(a(B, o), B), _series(b(B, o), B)
                now = x > y if up else x < y
                before = x.shift(1) <= y.shift(1) if up else x.shift(1) >= y.shift(1)
                return now & before
            return crossed
        return left

    def arith(self):
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            left, right = node, self.term()
            node = (lambda a, b, s: lambda B, o: a(B, o) + b(B, o) if s == "+" else a(B, o) - b(B, o))(left, right, op)
        return node

    def term(self):
        node = self.factor()
        while self.peek() in ("*", "/"):
            op = self.take()
            left, right = node, self.factor()
            if op == "*":
                node = (lambda a, b: lambda B, o: a(B, o) * b(B, o))(left, right)
            else:
                node = (lambda a, b: lambda B, o: _div(a(B, o), b(B, o)))(left, right)
        return node

    def factor(self):
        tok = self.peek()
        if tok is None:
            raise ScanError("the scan ends too early")
        if tok == "-":
            self.take()
            inner = self.factor()
            return lambda B, o: -inner(B, o)
        if tok == "(":
            self.take()
            node = self.or_expr()
            self.take(")")
            return node
        if re.fullmatch(r"\d+(?:\.\d+)?", tok) and not self._is_offset():
            self.take()
            v = float(tok)
            return lambda B, o: v
        return self.timed()

    def _is_offset(self) -> bool:
        nxt = self.peek(1)
        return nxt in ("day", "days", "candle", "candles", "week", "weeks", "month", "months")

    def timed(self):
        """[offset] [timeframe] (field | function | "quoted expression")."""
        off = 0
        tok = self.peek()
        if tok == "latest":
            self.take()
        elif re.fullmatch(r"\d+", tok or "") and self._is_offset():
            n = int(self.take())
            unit = self.take()
            if unit.startswith(("week", "month")):
                raise ScanError("weekly/monthly offsets are not supported yet - use days (e.g. 5 days ago)")
            if self.peek() != "ago":
                raise ScanError(f"expected 'ago' after '{n} {unit}'")
            self.take()
            off = n
        tok = self.peek()
        if tok in ("weekly", "monthly", "quarterly", "yearly"):
            raise ScanError(f"{tok} candles are not supported yet - only daily candles")
        if tok == "daily":
            self.take()
        if tok in ("minute", "hour") or (re.fullmatch(r"\d+", tok or "") and self.peek(1) in ("minute", "min", "hour")):
            raise ScanError("intraday candles (minute/hour) are not available - we only have end-of-day data")
        tok = self.peek()
        if tok is None:
            raise ScanError("the scan ends too early")
        if tok.startswith('"'):
            self.take()
            inner = _Parser(tokenize(tok.strip('"'))).arith_all()
            return _shifted(inner, off)
        if tok in FIELDS:
            self.take()
            return _shifted(lambda B, o, f=tok: B.col(f), off)
        return _shifted(self.function(), off)

    def arith_all(self):
        node = self.arith()
        if not self.done():
            raise ScanError(f"unexpected '{self.peek()}' inside quotes")
        return node

    def args(self, n_min: int, n_max: int):
        self.take("(")
        out = []
        if self.peek() != ")":
            out.append(self.arith())
            while self.peek() == ",":
                self.take()
                out.append(self.arith())
        self.take(")")
        if not n_min <= len(out) <= n_max:
            raise ScanError(f"wrong number of values in brackets ({len(out)})")
        return out

    def number_args(self, n_min: int, n_max: int) -> list[float]:
        nodes = self.args(n_min, n_max)
        vals = []
        for nd in nodes:
            v = nd(None, 0)
            if not isinstance(v, float):
                raise ScanError("this function needs plain numbers in brackets")
            vals.append(v)
        return vals

    def function(self):
        name = self.take()
        if name in ("market", "pe", "eps", "sales", "net", "roe", "roce", "dividend", "book", "debt", "promoter"):
            raise ScanError("fundamental filters (market cap, PE, sales...) are not supported - only price/volume")
        if name in ("sma", "ema", "wma"):
            src, n = self.args(2, 2)
            n = _int(n)
            fn = {"sma": lambda s: s.rolling(n, min_periods=n).mean(), "ema": lambda s: _ema(s, n),
                  "wma": lambda s: s.rolling(n, min_periods=n).apply(lambda w: np.dot(w, np.arange(1, n + 1)) / (n * (n + 1) / 2), raw=True)}[name]
            return lambda B, o: fn(_series(src(B, o), B))
        if name in ("max", "min"):
            n, src = self.args(2, 2)
            n = _int(n)
            return lambda B, o: (_series(src(B, o), B).rolling(n, min_periods=n).max() if name == "max"
                                 else _series(src(B, o), B).rolling(n, min_periods=n).min())
        if name == "abs":
            (src,) = self.args(1, 1)
            return lambda B, o: abs(src(B, o))
        if name == "rsi":
            (n,) = self.number_args(1, 1)
            return lambda B, o: _rsi(B.col("close"), int(n))
        if name == "atr":
            (n,) = self.number_args(1, 1)
            return lambda B, o: _atr(B.col("high"), B.col("low"), B.col("close"), int(n))
        if name == "supertrend":
            n, k = self.number_args(2, 2)
            return lambda B, o: _supertrend(B, int(n), k)
        if name == "adx":
            if self.peek() == "di":
                self.take()
                side = self.take()
                if side not in ("positive", "negative"):
                    raise ScanError("use 'adx di positive( 14 )' or 'adx di negative( 14 )'")
                (n,) = self.number_args(1, 1)
                key = "plus_di" if side == "positive" else "minus_di"
                return lambda B, o: _adx(B.col("high"), B.col("low"), B.col("close"), int(n))[key]
            (n,) = self.number_args(1, 1)
            return lambda B, o: _adx(B.col("high"), B.col("low"), B.col("close"), int(n))["adx"]
        if name == "macd":
            part = self.take()
            if part not in ("line", "signal", "histogram"):
                raise ScanError("use 'macd line', 'macd signal' or 'macd histogram'")
            slow, fast, sig = self.number_args(3, 3)
            return lambda B, o: _macd(B.col("close"), int(slow), int(fast), int(sig))[part]
        if name in ("upper", "lower", "middle"):
            if self.take() != "bollinger" or self.take() != "band":
                raise ScanError(f"use '{name} bollinger band( 20 , 2 )'")
            n, k = self.number_args(2, 2)
            return lambda B, o: _boll(B.col("close"), int(n), k)[name]
        raise ScanError(f"'{name}' is not supported yet")


# ---------- evaluation helpers ----------------------------------------------------------------
def _int(node) -> int:
    v = node(None, 0)
    if not isinstance(v, float) or v < 1 or v != int(v):
        raise ScanError("a period must be a whole number like 20")
    return int(v)


def _series(v, B: Bars) -> pd.Series:
    return v if isinstance(v, pd.Series) else pd.Series(float(v), index=B.df.index)


def _bool(v) -> pd.Series:
    return v.fillna(False).astype(bool) if isinstance(v, pd.Series) else v


def _cmp(op, a, b):
    if not isinstance(a, pd.Series) and not isinstance(b, pd.Series):
        return bool(op(a, b))
    idx = (a if isinstance(a, pd.Series) else b).index
    av = a.to_numpy(float) if isinstance(a, pd.Series) else np.full(len(idx), float(a))
    bv = b.to_numpy(float) if isinstance(b, pd.Series) else np.full(len(idx), float(b))
    with np.errstate(invalid="ignore"):
        res = op(av, bv) & ~np.isnan(av) & ~np.isnan(bv)
    return pd.Series(res, index=idx)


def _div(a, b):
    if isinstance(b, pd.Series):
        return a / b.where(b != 0)
    return a / b if b else np.nan


def _shifted(node, off: int):
    """Evaluate ``node`` ``off`` bars back, measured from the enclosing bar ``o``.

    At the top level ``o`` is 0. Inside ``1 day ago ema( 1 day ago close , 20 )`` the inner
    ``1 day ago`` is relative to the outer one, so it adds no extra shift.
    """
    def f(B, o, node=node, off=off):
        eff = max(0, off - o)
        v = node(B, o + eff)
        return v.shift(eff) if isinstance(v, pd.Series) and eff else v
    return f


def _rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.where(dn > 0)
    return (100 - 100 / (1 + rs)).where(dn > 0, 100.0).where(up.notna())


def _macd(close: pd.Series, slow: int, fast: int, sig: int) -> dict:
    line = _ema(close, fast) - _ema(close, slow)
    signal = line.ewm(span=sig, adjust=False, min_periods=sig).mean()
    return {"line": line, "signal": signal, "histogram": line - signal}


def _boll(close: pd.Series, n: int, k: float) -> dict:
    mid = close.rolling(n, min_periods=n).mean()
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    return {"upper": mid + k * sd, "lower": mid - k * sd, "middle": mid}


def _supertrend(B: Bars, n: int, k: float) -> pd.Series:
    key = ("supertrend", n, k)
    if key in B.cache:
        return B.cache[key]
    h, lo, c = B.col("high"), B.col("low"), B.col("close")
    a = _atr(h, lo, c, n).to_numpy()
    hl2 = ((h + lo) / 2).to_numpy()
    cl = c.to_numpy()
    up, dn = hl2 - k * a, hl2 + k * a
    st = np.full(len(cl), np.nan)
    fu, fd, trend = np.nan, np.nan, 1
    for i in range(len(cl)):
        if np.isnan(a[i]):
            continue
        fu = up[i] if np.isnan(fu) or cl[i - 1] < fu else max(up[i], fu)
        fd = dn[i] if np.isnan(fd) or cl[i - 1] > fd else min(dn[i], fd)
        if trend == 1 and cl[i] < fu:
            trend = -1
        elif trend == -1 and cl[i] > fd:
            trend = 1
        st[i] = fu if trend == 1 else fd
    out = pd.Series(st, index=c.index)
    B.cache[key] = out
    return out


# ---------- public API ------------------------------------------------------------------------
@dataclass
class Scan:
    sid: str
    name: str
    clause: str
    source: str = ""
    note: str = ""
    error: str | None = None
    fn: object = None


def compile_scan(clause: str):
    """Compile scan text; raises :class:`ScanError` for unsupported or malformed text."""
    toks = tokenize(clause)
    if not toks:
        raise ScanError("the scan is empty")
    return _Parser(toks).parse()


def evaluate(fn, df: pd.DataFrame) -> bool:
    """True if the compiled scan matches on the LAST bar of ``df`` (date-indexed OHLCV)."""
    B = Bars(df[list(FIELDS)])
    res = fn(B, 0)
    if isinstance(res, pd.Series):
        return bool(res.iloc[-1]) if len(res) else False
    return bool(res)


def load_scans(folder: Path) -> list[Scan]:
    """Read ``*.txt`` scans. Lines starting with ``#`` are header fields (``# name: ...``)."""
    scans = []
    for p in sorted(Path(folder).glob("*.txt")):
        meta, body = {}, []
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.lstrip().startswith("#"):
                k, _, v = line.lstrip("# ").partition(":")
                if v:
                    meta[k.strip().lower()] = v.strip()
            elif line.strip():
                body.append(line.strip())
        sc = Scan(p.stem, meta.get("name", p.stem.replace("_", " ")), " ".join(body), meta.get("source", ""),
                  meta.get("note", ""))
        try:
            sc.fn = compile_scan(sc.clause)
        except ScanError as exc:
            sc.error = str(exc)
        scans.append(sc)
    return scans


def daily_frame(bars: pd.DataFrame) -> pd.DataFrame:
    """Our bars (timestamped 09:15 IST) -> plain date index with the five fields."""
    df = bars[list(FIELDS)].copy()
    df.index = pd.DatetimeIndex([t.date() for t in df.index])
    return df
