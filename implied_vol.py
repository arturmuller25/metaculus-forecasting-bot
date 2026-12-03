"""
Implied volatility from the public Yahoo option chain, recorded for the
shadow variant `implied_vol_width` (variants.py). There is no free history of
option prices, so the value is taken when the bot forecasts and written to
the question's records (role "data", model "implied_vol/yahoo"); it never
changes what is published.

For a question on the close of one stock, ETF or index (variants.stock_symbol),
the chain's first expiry on or after the question's target day is read. At
each of the two strikes around the spot price the call and the put are each
priced at the middle of their book and inverted by Black-Scholes (no rates, no
dividends); a side without a book falls back to the volatility Yahoo prints.
The two strikes' averages are interpolated linearly at the spot price. The
result is an annual volatility for the time to that expiry.

Indices trade options under another Yahoo symbol (the S&P 500 as ^SPX, the
Nasdaq-100 as ^NDX); an index or a market with no options listed on Yahoo
(B3 and Istanbul tickers, the other indices) gets no value.

Network: fc.yahoo.com for the session cookie, the crumb, then one or two
option-chain pages; no key and no login; one call per CALL_GAP_S at most and
a descriptive User-Agent. for_question() never raises and gives up after
BUDGET_S seconds.
"""

from __future__ import annotations

import logging
import math
import time
from datetime import date, datetime, timedelta, timezone
from statistics import NormalDist

logger = logging.getLogger(__name__)

MODEL = "implied_vol/yahoo"
BUDGET_S = 20.0
CALL_GAP_S = 1.05
USER_AGENT = "Mozilla/5.0 (compatible; metaculus-forecast-bot implied-vol reader; 1 request per second)"
OPTIONS_URL = "https://query2.finance.yahoo.com/v7/finance/options/"
# Yahoo symbol of an index -> the symbol its options are listed under.
OPTION_SYMBOL = {"^GSPC": "^SPX", "^NDX": "^NDX"}
CLOSE_UTC_H = 21  # US options expire at the 16:00 New York close, 20:00 or 21:00 UTC
STALE_DAYS = 4  # a last trade older than this (a long weekend) gives no price
_N = NormalDist()


def option_symbol(symbol: str) -> str | None:
    if symbol.startswith("^"):
        return OPTION_SYMBOL.get(symbol)
    if "." in symbol:  # .SA (B3), .IS (Istanbul): no Yahoo options
        return None
    return symbol


def bs_price(spot: float, strike: float, t: float, vol: float, call: bool) -> float:
    if t <= 0 or vol <= 0:
        return max(0.0, (spot - strike) if call else (strike - spot))
    d1 = (math.log(spot / strike) + 0.5 * vol * vol * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    if call:
        return spot * _N.cdf(d1) - strike * _N.cdf(d2)
    return strike * _N.cdf(-d2) - spot * _N.cdf(-d1)


def implied(price: float, spot: float, strike: float, t: float, call: bool) -> float | None:
    """The Black-Scholes volatility that gives this price, by bisection; None when the price is outside the model's range."""
    intrinsic = max(0.0, (spot - strike) if call else (strike - spot))
    upper = spot if call else strike
    if t <= 0 or not intrinsic < price < upper:
        return None
    lo, hi = 1e-4, 5.0
    if bs_price(spot, strike, t, hi, call) < price:
        return None
    for _ in range(100):
        mid = (lo + hi) / 2
        if bs_price(spot, strike, t, mid, call) < price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _side_vol(row: dict | None, spot: float, t: float, call: bool, expires: datetime | None = None) -> float | None:
    """
    One option's volatility: from the middle of its book; with no book (Yahoo
    shows bid and ask 0 outside US trading hours) from its last trade, timed
    from that trade to expiry, when it is at most STALE_DAYS old; else the
    volatility Yahoo prints, when plausible.
    """
    if not row:
        return None
    strike = float(row["strike"])
    bid, ask = row.get("bid") or 0.0, row.get("ask") or 0.0
    if bid > 0 and ask >= bid:
        v = implied((bid + ask) / 2, spot, strike, t, call)
        if v is not None:
            return v
    last, when = row.get("lastPrice") or 0.0, row.get("lastTradeDate")
    if last > 0 and when and expires is not None:
        traded = datetime.fromtimestamp(float(when), timezone.utc)
        t_last = (expires - traded).total_seconds() / (365 * 86400)
        if t_last > 0 and (expires - traded).days <= 400 and t_last >= t - STALE_DAYS / 365:
            v = implied(float(last), spot, strike, t_last, call)
            if v is not None:
                return v
    v = row.get("impliedVolatility")
    return float(v) if v and 0.01 < float(v) < 5 else None


def atm_vol(chain: dict, spot: float, t: float, expires: datetime | None = None) -> tuple[float, list[float]] | None:
    """(volatility at the spot price, the two strikes used) from one expiry's calls and puts."""
    calls = {float(c["strike"]): c for c in chain.get("calls") or []}
    puts = {float(p["strike"]): p for p in chain.get("puts") or []}
    strikes = sorted(set(calls) | set(puts))
    below = [k for k in strikes if k <= spot]
    above = [k for k in strikes if k >= spot]
    if not below or not above:
        return None
    pts = []
    for k in sorted({below[-1], above[0]}):
        vols = [v for v in (_side_vol(calls.get(k), spot, t, True, expires), _side_vol(puts.get(k), spot, t, False, expires)) if v]
        if vols:
            pts.append((k, sum(vols) / len(vols)))
    if not pts:
        return None
    if len(pts) == 1:
        return pts[0][1], [pts[0][0]]
    (k0, v0), (k1, v1) = pts
    w = (spot - k0) / (k1 - k0)
    return v0 + w * (v1 - v0), [k0, k1]


class _Yahoo:
    def __init__(self, deadline: float, get=None):
        self.deadline = deadline
        self.last = 0.0
        self.crumb = None
        self._get = get
        if get is None:
            import requests

            self.session = requests.Session()
            self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})

    def get(self, url: str, params: dict | None = None):
        left = self.deadline - time.monotonic()
        if left < 1:
            raise TimeoutError("implied volatility budget spent")
        wait = CALL_GAP_S - (time.monotonic() - self.last)
        if wait > 0:
            time.sleep(wait)
        self.last = time.monotonic()
        if self._get is not None:
            return self._get(url, params or {})
        return self.session.get(url, params=params or {}, timeout=min(10.0, left))

    def chain(self, symbol: str, expiry: int | None = None) -> dict:
        if self._get is None and self.crumb is None:
            self.get("https://fc.yahoo.com")  # sets the session cookie; answers 404
            r = self.get("https://query2.finance.yahoo.com/v1/test/getcrumb")
            r.raise_for_status()
            self.crumb = r.text.strip()
        params = {"crumb": self.crumb} if self.crumb else {}
        if expiry is not None:
            params["date"] = expiry
        r = self.get(OPTIONS_URL + symbol, params)
        data = r.json() if hasattr(r, "json") else r
        return data["optionChain"]["result"][0]


def read(symbol: str, target: date, now: datetime | None = None, get=None, budget_s: float = BUDGET_S) -> dict | None:
    """The record for the question: symbol, spot, expiry, years to it, volatility, strikes; None without options."""
    opt = option_symbol(symbol)
    if opt is None:
        return None
    now = now or datetime.now(timezone.utc)
    yahoo = _Yahoo(time.monotonic() + budget_s, get)
    first = yahoo.chain(opt)
    expiries = sorted(int(e) for e in first.get("expirationDates") or [])
    after = [e for e in expiries if datetime.fromtimestamp(e, timezone.utc).date() >= target]
    if not after:
        return None
    expiry = after[0]
    page = first if (first.get("options") or [{}])[0].get("expirationDate") == expiry else yahoo.chain(opt, expiry)
    chain = (page.get("options") or [None])[0]
    quote = page.get("quote") or first.get("quote") or {}
    spot = quote.get("regularMarketPrice")
    if not chain or not spot:
        return None
    exp_day = datetime.fromtimestamp(expiry, timezone.utc).date()
    expires = datetime(exp_day.year, exp_day.month, exp_day.day, CLOSE_UTC_H, tzinfo=timezone.utc)
    t = (expires - now).total_seconds() / (365 * 86400)
    if t <= 0:
        return None
    got = atm_vol(chain, float(spot), t, expires)
    if got is None:
        return None
    vol, strikes = got
    return {"symbol": symbol, "option_symbol": opt, "spot": float(spot), "expiry": exp_day.isoformat(),
            "years": round(t, 6), "iv": round(vol, 6), "strikes": strikes, "target": target.isoformat(),
            "taken_at": now.isoformat(timespec="seconds"), "market_state": quote.get("marketState"),
            "source": "yahoo option chain"}


def target_of(title: str, scheduled_resolve: str | None) -> date | None:
    import variants

    months = {m: i for i, m in enumerate(variants._MONTH[1:-1].split("|"), start=1)}
    days = [date(int(y), months[m], int(d)) for d, m, y in variants._DATE_DMY.findall(title)]
    days += [date(int(y), months[m], int(d)) for m, d, y in variants._DATE_MDY.findall(title)]
    if days:
        return max(days)
    if isinstance(scheduled_resolve, datetime):
        return scheduled_resolve.date()
    if scheduled_resolve:
        return datetime.fromisoformat(str(scheduled_resolve).replace("Z", "+00:00")).date()
    return None


def for_question(title: str, scheduled_resolve, now: datetime | None = None, get=None,
                 budget_s: float = BUDGET_S) -> dict | None:
    """The record for a question variants.stock_symbol recognizes; None otherwise or on any failure."""
    try:
        import variants

        symbol = variants.stock_symbol(title)
        if symbol is None:
            return None
        target = target_of(title, scheduled_resolve)
        if target is None:
            return None
        return read(symbol, target, now=now, get=get, budget_s=budget_s)
    except Exception as exc:  # noqa: BLE001 - a shadow's data; the forecast never waits on it
        logger.info(f"Implied volatility not read for {title[:80]!r}: {type(exc).__name__}: {exc}")
        return None
