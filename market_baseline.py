"""
Statistical baselines for questions about market series, computed in code.

For a question on a traded price, an index level, a yield, a credit spread,
the gap between two assets' returns or the maximum of the VIX over a window,
the market itself sets most of the answer: the current value and how much the
series usually moves in that many trading days. LLM forecasters guess that
width badly (a bot's stock forecasts were 1.51 times more extreme than the
community's, smingers-bot docs/analysis_market_close_questions.md), so this
module downloads the series and computes the distribution its own history
gives at today's volatility, and the bot shows it to the forecasters as one
research block.

Method: filtered historical simulation. Every historical move over the same
number of trading days is divided by the volatility at its start (an EWMA of
daily moves, lambda 0.94) and multiplied by today's volatility, so the
baseline keeps the series' own fat tails and today's volatility regime. Prices
and the VIX move in logs; yields and spreads move in points. The VIX maximum is
read from history directly: the highest intraday value over the window divided
by the close at the start, taken from days whose starting level was close to
today's.

Data: Yahoo Finance daily bars (chart API, no key) and FRED (fredgraph CSV,
with a reader fallback for networks where FRED times out). Nothing here calls
an LLM.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

import numpy as np

logger = logging.getLogger(__name__)

PERCENTILES = (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99)
EWMA_LAMBDA = 0.94
# Historical windows keep each series' own drift unless MARKET_DEMEAN=1. On
# the 96 resolved Market Pulse questions, removing the drift scored 0.9 points
# worse per question (90% interval -2.0 to +0.2), so it stays off.
DEMEAN = os.getenv("MARKET_DEMEAN", "0").strip() == "1"

# Stretch of the level-at-end distribution around its median, by symbol: none
# now. From 2026-12-03 to 2026-12-30 the 10-year yield had 0.9, because its
# 10th to 90th percentile range held 88% of 172 windows (target 80%). That
# measure had given the model FRED's history since 1962, while production
# reads the last ten years from Yahoo. On what production reads, the range
# holds 80.3% [90% CI 77.3; 83.2] and 0.9 scores
# -1.00 per question [-1.96; -0.10] against 1.0, in all ten possible sequences
# of windows (resultados_2026-12-30/reddit/verificacao_1.md, 3).
LEVEL_WIDTH: dict[str, float] = {}

# A relative-return window holding a quarterly results release of either
# stock is widened around its median. On the real release dates (SEC 8-K
# with Item 2.02, 135 releases since 2016), the 10th to 90th percentile range
# held 68% of such windows against 83% of the others for Nvidia minus Apple
# and Nvidia minus Microsoft; 1.25, chosen on 2020-2023, scored +3.95 per
# window with a release on 2024-2026 [90% CI -0.87; +8.77], n=48, positive
# on all 10 shifts of the window grid; the VIX high did not gain from it
# (resultados_2026-12-09/mp/RELATORIO.md, test A).
EARNINGS_WIDTH = 1.25
# Reaction day of each release (the next session: all three report after the
# close). Days still to come are added by hand or through
# MARKET_EARNINGS_DAYS="NVDA:2027-02-25,AAPL:2027-01-29"; a quarter with no
# known day falls back to the same day 52 weeks after last year's release
# (+0.6 to +1.1 per window in the replay, against +3.95 with the real day).
EARNINGS_DAYS: dict[str, tuple[date, ...]] = {
    "NVDA": (date(2025, 2, 27), date(2025, 5, 29), date(2025, 8, 28), date(2025, 11, 20),
             date(2026, 2, 26), date(2026, 5, 21), date(2026, 8, 27), date(2026, 11, 18)),
    "AAPL": (date(2025, 1, 31), date(2025, 5, 2), date(2025, 8, 1), date(2025, 10, 31),
             date(2026, 1, 30), date(2026, 5, 1), date(2026, 7, 31), date(2026, 11, 3)),
    "MSFT": (date(2025, 1, 30), date(2025, 5, 1), date(2025, 7, 31), date(2025, 10, 30),
             date(2026, 1, 29), date(2026, 4, 30), date(2026, 7, 30), date(2026, 10, 29)),
}


def earnings_days(symbol: str) -> tuple[date, ...]:
    """Known reaction days of a stock's results, with those given in MARKET_EARNINGS_DAYS."""
    days = set(EARNINGS_DAYS.get(symbol, ()))
    for item in (os.getenv("MARKET_EARNINGS_DAYS") or "").split(","):
        name, _, day = item.strip().partition(":")
        if name.strip().upper() == symbol and day.strip():
            try:
                days.add(date.fromisoformat(day.strip()))
            except ValueError:
                pass
    return tuple(sorted(days))


def earnings_in_window(symbol: str, start: date, end: date) -> date | None:
    """
    The reaction day of a results release of `symbol` inside [start, end]:
    a known one, or, when no known day falls within 45 days of the window,
    last year's day 52 weeks on (the estimate).
    """
    known = earnings_days(symbol)
    for d in known:
        if start <= d <= end:
            return d
    if any(start - timedelta(days=45) <= d <= end + timedelta(days=45) for d in known):
        return None  # this quarter's day is known and falls outside the window
    for d in known:
        guess = d + timedelta(weeks=52)
        if start <= guess <= end:
            return guess
    return None
# Yahoo answers 429 to a full browser string from a script and accepts this
# short one (checked 2026-10-12).
_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "*/*"}
_DASHES = "-" + chr(0x2013) + chr(0x2014)

# Names in question titles -> (source, symbol, how the series moves).
# "log" for prices and the VIX, "diff" for yields and spreads.
SERIES = {
    "nvidia": ("yahoo", "NVDA", "log"),
    "microsoft": ("yahoo", "MSFT", "log"),
    "apple": ("yahoo", "AAPL", "log"),
    "crude oil futures": ("yahoo", "CL=F", "log"),
    "gold futures": ("yahoo", "GC=F", "log"),
    "nasdaq-100 futures": ("yahoo", "NQ=F", "log"),
    "s&p 500 futures": ("yahoo", "ES=F", "log"),
    "vix": ("yahoo", "^VIX", "log"),
    "ust 10y yield": ("yahoo", "^TNX", "diff"),
    "high yield option-adjusted spread": ("fred", "BAMLH0A0HYM2", "diff"),
}


@dataclass
class Bar:
    day: date
    high: float
    close: float


@dataclass
class Spec:
    kind: str  # "relative_return", "max_intraday", "level_end"
    series: list[tuple[str, str, str]]
    start: date  # first day of the window (inclusive)
    end: date  # last day of the window
    label: str = ""
    names: list[str] = field(default_factory=list)


@dataclass
class Baseline:
    spec: Spec
    as_of: date
    current: dict[str, float]
    percentiles: dict[int, float]
    horizon_days: int
    gap_days: int
    samples: int
    vol_note: str
    unit: str

    def render(self) -> str:
        cur = ", ".join(f"{k} {v:,.4g}" for k, v in self.current.items())
        pts = ", ".join(f"P{p} {v:,.4g}" for p, v in self.percentiles.items())
        what = {
            "relative_return": "the difference of the two simple returns over the window, in percentage points",
            "max_intraday": "the highest intraday value over the window",
            "level_end": "the value at the end of the window",
        }[self.spec.kind]
        gap = f", starting {self.gap_days} trading days after the latest close" if self.gap_days else ""
        return (
            "Statistical baseline computed by code from market data (no news):\n"
            f"- Series: {', '.join(self.spec.names)}. Latest close ({self.as_of.isoformat()}): {cur}.\n"
            f"- Quantity: {what}; window {self.spec.start.isoformat()} to {self.spec.end.isoformat()},"
            f" {self.horizon_days} trading days{gap}.\n"
            f"- {self.vol_note}\n"
            f"- Distribution from {self.samples} historical windows rescaled to today's volatility,"
            f" in {self.unit}: {pts}.\n"
            "This is what the market's own variability implies. Move the center only for a scheduled event or"
            " news the price does not already reflect, and keep the width unless such an event makes the window"
            " unusually calm or volatile."
        )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

_CACHE: dict[tuple, list[Bar]] = {}


def _get(url: str, timeout: float = 30) -> bytes:
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _yahoo_chart(symbol: str, years: int) -> dict:
    """The chart JSON, from a disk cache when MARKET_CACHE_DIR is set (backtests)."""
    cache_dir = os.getenv("MARKET_CACHE_DIR", "").strip()
    path = os.path.join(cache_dir, f"yahoo_{re.sub(r'[^A-Za-z0-9]', '_', symbol)}_{years}y.json") if cache_dir else ""
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    sym = urllib.parse.quote(symbol, safe="")
    last_error: Exception | None = None
    # Yahoo answers 429 to bursts; the second host and a pause usually pass.
    for attempt, host in enumerate(("query1", "query2", "query1", "query2")):
        try:
            raw = _get(f"https://{host}.finance.yahoo.com/v8/finance/chart/{sym}?range={years}y&interval=1d")
            data = json.loads(raw)
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(5 * attempt)
    else:
        raise RuntimeError(f"Yahoo chart failed for {symbol}: {last_error}")
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
    return data


def yahoo_bars(symbol: str, years: int = 10) -> list[Bar]:
    key = ("yahoo", symbol, years)
    if key in _CACHE:
        return _CACHE[key]
    data = _yahoo_chart(symbol, years)["chart"]["result"][0]
    quote = data["indicators"]["quote"][0]
    to_day = _trading_day_reader(data["meta"])
    bars = []
    for ts, high, close in zip(data["timestamp"], quote["high"], quote["close"]):
        if close is None or high is None:
            continue
        bars.append(Bar(to_day(ts), float(high), float(close)))
    _CACHE[key] = bars
    return bars


def _trading_day_reader(meta: dict):
    """
    The trading day of a Yahoo daily bar from its timestamp.

    Stocks and indices are stamped at the session open (09:30 New York), but
    futures and currencies at midnight of the exchange's zone (CL=F at 00:00
    New York, BRL=X at 00:00 London). `gmtoffset` is the zone's offset on the
    download day only: shifting every bar by it put the summer bars of a
    chart downloaded in winter at 23:00 of the day before, one trading day
    early (audit of 2026-12-03, DEIXAMOS_PASSAR.md C7). Each bar is therefore
    converted with the offset in force at its own time, from the zone's name.
    """
    zone = None
    name = meta.get("exchangeTimezoneName")
    if name:
        try:
            from zoneinfo import ZoneInfo

            zone = ZoneInfo(name)
        except Exception:  # noqa: BLE001 - unknown zone or no tz database: fall back to the offset
            zone = None
    if zone is not None:
        return lambda ts: datetime.fromtimestamp(ts, tz=zone).date()
    # Without the zone, the download-day offset can be an hour off the bar's.
    # No daily session is stamped between 22:00 and midnight local, so a bar
    # landing there is a midnight stamp an hour early: two hours forward
    # puts it on its day and leaves an open-time stamp on its own.
    offset = meta.get("gmtoffset", 0) or 0
    return lambda ts: datetime.fromtimestamp(ts + offset + 7200, tz=timezone.utc).date()


def fred_series(series_id: str) -> list[Bar]:
    key = ("fred", series_id)
    if key in _CACHE:
        return _CACHE[key]
    cache_dir = os.getenv("MARKET_CACHE_DIR", "").strip()
    path = os.path.join(cache_dir, f"fred_{series_id}.json") if cache_dir else ""
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            bars = [Bar(date.fromisoformat(d), v, v) for d, v in json.load(fh)]
        _CACHE[key] = bars
        return bars
    rows: list[tuple[date, float]] = []
    try:
        text = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}", timeout=25).decode("utf-8")
        for rec in csv.reader(io.StringIO(text)):
            if len(rec) == 2 and re.match(r"\d{4}-\d\d-\d\d", rec[0]) and rec[1] not in ("", "."):
                rows.append((date.fromisoformat(rec[0]), float(rec[1])))
    except Exception as exc:  # noqa: BLE001 - fall back to the text table through a reader
        logger.info(f"FRED CSV failed for {series_id} ({type(exc).__name__}); trying the reader")
        text = _get(f"https://r.jina.ai/https://fred.stlouisfed.org/data/{series_id}.txt", timeout=60).decode("utf-8")
        for d, v in re.findall(r"\|\s*(\d{4}-\d\d-\d\d)\s*\|\s*([-\d.]+)\s*\|", text):
            rows.append((date.fromisoformat(d), float(v)))
    bars = [Bar(d, v, v) for d, v in sorted(rows)]
    if path and bars:
        os.makedirs(cache_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump([[b.day.isoformat(), b.close] for b in bars], fh)
    _CACHE[key] = bars
    return bars


def bars_for(source: str, symbol: str) -> list[Bar]:
    bars = yahoo_bars(symbol) if source == "yahoo" else fred_series(symbol)
    # Prices move in logs, so a non-positive close (WTI on 2020-04-20) is
    # dropped; yields and spreads keep every value.
    if any(how == "log" and sym == symbol for _, sym, how in SERIES.values()):
        return [b for b in bars if b.close > 0 and b.high > 0]
    return bars


# ---------------------------------------------------------------------------
# Question parsing
# ---------------------------------------------------------------------------

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_WINDOW = re.compile(r"\s*([A-Za-z]{3})[a-z]*\.? (\d{1,2})\s*[" + _DASHES + r"]\s*([A-Za-z]{3})[a-z]*\.? (\d{1,2})")


def _parse_window(label: str, year: int) -> tuple[date, date] | None:
    """'Jul 27 - Aug 7' -> (2026-07-27, 2026-08-07)."""
    m = _WINDOW.match(label)
    if not m:
        return None
    m1, d1, m2, d2 = _MONTHS.get(m.group(1).lower()), int(m.group(2)), _MONTHS.get(m.group(3).lower()), int(m.group(4))
    if not m1 or not m2:
        return None
    return date(year, m1, d1), date(year + (1 if m2 < m1 else 0), m2, d2)


def _find_series(text: str) -> list[tuple[str, tuple[str, str, str]]]:
    low = text.lower()
    found = [(name, SERIES[name], low.index(name)) for name in SERIES if name in low]
    return [(n, s) for n, s, _ in sorted(found, key=lambda x: x[2])]


def spec_for(title: str, label: str, year: int) -> Spec | None:
    """Recognizes the market-series question shapes used by Market Pulse."""
    window = _parse_window(label or "", year)
    found = _find_series(title)
    if not window or not found:
        return None
    start, end = window
    low = title.lower()
    if "exceed" in low and len(found) >= 2:
        return Spec("relative_return", [found[0][1], found[1][1]], start, end, label, [found[0][0], found[1][0]])
    if "maximum intraday" in low and found[0][1][1] == "^VIX":
        return Spec("max_intraday", [found[0][1]], start, end, label, [found[0][0]])
    if "ending value" in low:
        return Spec("level_end", [found[0][1]], start, end, label, [found[0][0]])
    return None


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """The n-th `weekday` (Monday = 0) of a month; n = -1 is the last one."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _easter(year: int) -> date:
    """Western Easter Sunday (the anonymous Gregorian computus)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 19 * l) // 433
    month = (h + l - 7 * m + 90) // 25
    return date(year, month, (h + l - 7 * m + 33 * month + 19) % 32)


def _observed(day: date) -> date:
    """NYSE rule for a fixed-date holiday on a weekend: Saturday moves to Friday, Sunday to Monday."""
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


_HOLIDAYS: dict[int, tuple[date, ...]] = {}


def nyse_holidays(year: int) -> tuple[date, ...]:
    """
    Full-day NYSE closures of a year, from the exchange's standing rules, so
    no calendar package is needed. Without them a holiday window counted
    one or two trading days too many: the analysis of 2026-12-03 found the
    windows over Thanksgiving, Christmas and New Year 5% to 12% wider than
    they should be. One-off closures (a national day of mourning) are not
    rules and are left out; early closes are full trading days.
    """
    if year in _HOLIDAYS:
        return _HOLIDAYS[year]
    days = [
        _nth_weekday(year, 1, 0, 3),  # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),  # Washington's Birthday
        _easter(year) - timedelta(days=2),  # Good Friday
        _nth_weekday(year, 5, 0, -1),  # Memorial Day
        _observed(date(year, 7, 4)),  # Independence Day
        _nth_weekday(year, 9, 0, 1),  # Labor Day
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed(date(year, 12, 25)),  # Christmas
    ]
    # New Year's Day on a Saturday is not moved back to Dec 31: the NYSE
    # keeps the last session of the year open.
    new_year = date(year, 1, 1)
    if new_year.weekday() != 5:
        days.append(_observed(new_year))
    if year >= 2022:  # Juneteenth, a market holiday since 2022
        days.append(_observed(date(year, 6, 19)))
    _HOLIDAYS[year] = tuple(sorted(days))
    return _HOLIDAYS[year]


def _trading_days(a: date, b: date) -> int:
    """NYSE trading days after a, up to and including b (weekdays less the exchange's holidays)."""
    if b <= a:
        return 0
    holidays = [d for y in range(a.year, b.year + 1) for d in nyse_holidays(y)]
    return int(np.busday_count(a + timedelta(days=1), b + timedelta(days=1), holidays=holidays))


def _new_york_dst(day: date) -> bool:
    """US daylight saving time at 17:00 on `day`: from the second Sunday of March to the first Sunday of November."""
    return _nth_weekday(day.year, 3, 6, 2) <= day < _nth_weekday(day.year, 11, 6, 1)


def close_moment(day: date) -> datetime:
    """
    17:00 New York on `day`, in UTC: by then every series a Market Pulse
    question reads has closed that day (stocks and the VIX by 16:15, the
    CME futures at 17:00), so a forecast made later had the day's close.
    """
    hour = 21 if _new_york_dst(day) else 22
    return datetime(day.year, day.month, day.day, hour, tzinfo=timezone.utc)


def _ewma_vol(moves: np.ndarray) -> np.ndarray:
    """Volatility known at the end of each day, from moves up to that day."""
    out = np.empty(len(moves))
    var = float(np.var(moves[:20]))
    for i, x in enumerate(moves):
        var = EWMA_LAMBDA * var + (1 - EWMA_LAMBDA) * x * x
        out[i] = math.sqrt(var)
    return out


def _upto(bars: list[Bar], as_of: date) -> list[Bar]:
    return [b for b in bars if b.day <= as_of]


def _quantiles(samples: np.ndarray) -> dict[int, float]:
    return {p: float(np.percentile(samples, p)) for p in PERCENTILES}


def _vol_note(cur: float, hist: np.ndarray, how: str, unit: str) -> str:
    med = float(np.median(hist))
    if how == "log":
        return (f"Daily volatility now {100 * cur:.2f}% (EWMA), against a median of {100 * med:.2f}% over the"
                f" history used ({100 * cur * math.sqrt(252):.0f}% vs {100 * med * math.sqrt(252):.0f}% a year).")
    return f"Daily volatility now {cur:.3f} {unit} (EWMA), against a median of {med:.3f} {unit} over the history used."


def compute(spec: Spec, as_of: date) -> Baseline | None:
    """Baseline as of the close of `as_of`; data after that day is never read."""
    # The window's own trading days: from the close before it starts to its
    # last close.
    window = _trading_days(spec.start - timedelta(days=1), spec.end)
    if spec.kind == "relative_return":
        # Only moves inside the window count, so the gap does not matter.
        (sa, ya, _), (sb, yb, _) = spec.series
        a, b = _upto(bars_for(sa, ya), as_of), _upto(bars_for(sb, yb), as_of)
        ca = {x.day: x.close for x in a}
        cb = {x.day: x.close for x in b}
        common = sorted(set(ca) & set(cb))
        if len(common) < 300 or window < 1:
            return None
        pa = np.array([ca[d] for d in common])
        pb = np.array([cb[d] for d in common])
        vol = _ewma_vol(np.diff(np.log(pa)) - np.diff(np.log(pb)))
        z = np.array([
            ((pa[i + window] / pa[i] - 1) - (pb[i + window] / pb[i] - 1)) / (vol[i - 1] * math.sqrt(window))
            for i in range(60, len(common) - window)
        ])
        if DEMEAN:
            # No drift: one asset's past outperformance is not a forecast.
            z = z - z.mean()
        samples = 100 * z * vol[-1] * math.sqrt(window)
        cur = {spec.names[0]: float(pa[-1]), spec.names[1]: float(pb[-1])}
        note = _vol_note(vol[-1], vol[60:], "log", "") + " Volatility of the daily return difference."
        releases = [(name, d) for name, d in ((n, earnings_in_window(s, spec.start, spec.end)) for s, n in ((ya, spec.names[0]), (yb, spec.names[1]))) if d]
        if releases:
            median = float(np.median(samples))
            samples = median + EARNINGS_WIDTH * (samples - median)
            said = ", ".join(f"{name} on {d.isoformat()}" for name, d in releases)
            note += f" Widened {EARNINGS_WIDTH}x: results release inside the window ({said})."
        gap = _trading_days(common[-1], spec.start - timedelta(days=1))
        return Baseline(spec, common[-1], cur, _quantiles(samples), window, gap, len(z), note, "percentage points")

    source, symbol, how = spec.series[0]
    bars = _upto(bars_for(source, symbol), as_of)
    if len(bars) < 300 or window < 1:
        return None
    closes = np.array([b.close for b in bars])
    highs = np.array([b.high for b in bars])
    last = bars[-1]
    # Trading days between the latest close and the window, counted from the
    # last session actually traded (a holiday leaves no bar).
    gap = _trading_days(last.day, spec.start - timedelta(days=1))
    unit = "points" if symbol == "^VIX" else ("percent" if how == "diff" else "price units")
    moves = np.diff(np.log(closes)) if how == "log" else np.diff(closes)
    vol = _ewma_vol(moves)

    if spec.kind == "max_intraday":
        # Days whose close was near today's level, so the VIX's mean reversion
        # and its level-dependent swings come from history itself.
        ratios: list[float] = []
        for lo, hi in ((0.8, 1.25), (0.67, 1.5), (0.5, 2.0)):
            ratios = [
                float(highs[i + gap + 1: i + gap + 1 + window].max() / closes[i])
                for i in range(len(closes) - gap - window - 1)
                if lo * last.close <= closes[i] <= hi * last.close
            ]
            if len(ratios) >= 300:
                break
        if len(ratios) < 100:
            return None
        samples = last.close * np.array(ratios)
        note = _vol_note(vol[-1], vol[60:], "log", unit) + f" Windows drawn from days that closed near {last.close:.2f}."
        return Baseline(spec, last.day, {spec.names[0]: last.close}, _quantiles(samples), window, gap, len(ratios), note, unit)

    # Level at the end of the window: the whole path from today counts.
    horizon = gap + window
    z = []
    for i in range(60, len(closes) - horizon):
        change = math.log(closes[i + horizon] / closes[i]) if how == "log" else closes[i + horizon] - closes[i]
        z.append(change / (vol[i - 1] * math.sqrt(horizon)))
    z = np.array(z)
    if DEMEAN:
        # No drift: a decade of rising prices or yields is not a forecast.
        z = z - z.mean()
    step = z * vol[-1] * math.sqrt(horizon)
    samples = last.close * np.exp(step) if how == "log" else last.close + step
    k = LEVEL_WIDTH.get(symbol, 1.0)
    if k != 1.0:
        median = float(np.median(samples))
        samples = median + k * (samples - median)
    return Baseline(spec, last.day, {spec.names[0]: last.close}, _quantiles(samples), window, gap, len(z),
                    _vol_note(vol[-1], vol[60:], how, unit), unit)


def outcome(spec: Spec) -> float | None:
    """What the series did over the window, for backtests on resolved questions."""
    if spec.kind == "relative_return":
        out = []
        for source, symbol, _ in spec.series:
            bars = bars_for(source, symbol)
            before = [b for b in bars if b.day < spec.start]
            inside = [b for b in bars if spec.start <= b.day <= spec.end]
            if not before or not inside:
                return None
            out.append(inside[-1].close / before[-1].close - 1)
        return 100 * (out[0] - out[1])
    source, symbol, _ = spec.series[0]
    inside = [b for b in bars_for(source, symbol) if spec.start <= b.day <= spec.end]
    if not inside:
        return None
    if spec.kind == "max_intraday":
        return max(b.high for b in inside)
    return inside[-1].close


def baseline_for_question(question) -> Baseline | None:
    """The baseline for a bot question, or None when it is not a market series.

    Market Pulse subquestions carry their window in the title, for example
    "... in these biweekly periods of Q4 2026? (Oct 12 - Oct 23)". Data is
    cached in the process, so the research step and the forecast step share
    one download.
    """
    spec = spec_for_question(question)
    if spec is None:
        return None
    return compute(spec, datetime.now(timezone.utc).date())


def spec_for_question(question) -> Spec | None:
    """The market series and window of a bot question, or None; reads only its title (no download)."""
    text = getattr(question, "question_text", "") or ""
    match = _WINDOW.search(text)
    if not match:
        return None
    close = getattr(question, "close_time", None) or datetime.now(timezone.utc)
    return spec_for(text, match.group(0).strip(), close.year)


def latest_close(question, now: datetime | None = None) -> datetime | None:
    """
    When the latest market close the baseline of a question can read
    happened (close_moment of its day), or None when the question is not a
    market series. A bar counts only once its day's close has passed: the
    Yahoo chart carries the session in progress as its last bar. For a gap
    between two series, the latest day both have, as in compute. Downloads
    the series (cached in the process); a download failure raises.

    FRED posts a day's value a day or more after that close, so a forecast
    made in between is taken to have seen it: on the high-yield spread the
    forecast standing at the spot can then be one close behind.
    """
    spec = spec_for_question(question)
    if spec is None:
        return None
    now = now or datetime.now(timezone.utc)
    days: set[date] | None = None
    for source, symbol, _ in spec.series:
        done = {b.day for b in bars_for(source, symbol) if close_moment(b.day) <= now}
        days = done if days is None else days & done
    return close_moment(max(days)) if days else None


def block_for_question(question) -> str:
    """The research block for a bot question, or "" when it is not a market series."""
    baseline = baseline_for_question(question)
    return baseline.render() if baseline else ""
