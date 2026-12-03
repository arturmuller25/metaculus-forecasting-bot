"""
A binary question's equivalent prediction-market contract, read by code and
recalibrated by domain and horizon, as an anchor for the shadow variant
`market_anchor` (variants.py). The rule is fixed in
data/resultados_2026-12-03/mercado_e_opcoes/REGRA.md (written before any score).

Three steps, each cached on disk so the shadow board recomputes the variant
with no network (default folder logs/market_anchor, MARKET_ANCHOR_DIR moves it):

  search   For each binary question of the prepared rounds, search Polymarket
           (gamma public-search) and Kalshi (the site's series search) with
           words of the title, keep the contracts whose deadline falls within
           DATE_SLACK_DAYS of the question's, and rank them by shared words.
           Writes candidates.json and candidates.md (for the reviewer).
  pairs    pairs.json: per question, the contract a reviewer judged
           equivalent (same event, same date or deadline, same criterion), its
           orientation (+1 when the contract's Yes is the question's Yes, -1
           when it is the question's No) and the reason; or none. Written by a
           person or an agent session reading candidates.md and the contracts'
           rules, never by this code.
  history  For every equivalent pair, the contract's hourly price from
           HISTORY_BEFORE_S before our forecast to one hour after it
           (Polymarket clob prices-history, Kalshi candlesticks), stored in
           history/<venue>_<id>_<post>.json.

anchored() reads only those files: the last price at or before our forecast
(no older than MAX_AGE_S), recalibrated by p* = sigmoid(a + b logit p) with
the slope b of the contract's domain and time to its close (arXiv 2602.19520,
Table 4) and the median intercept a of the domain (Table 10), oriented to the
question, averaged in log-odds across venues, and mixed in log-odds with our
pool at weight WEIGHT.

Network: public endpoints only, no key, no login, one call per CALL_GAP_S at
most, a descriptive User-Agent, every response cached in http/ by its URL. The
question text goes to the venues' search as a few words of its title; nothing
else of ours leaves the machine.

Usage (from the bot folder, with the prepared rounds of forecast_replay.py):
    python market_anchor.py search --round 33125:logs/replay_r1 ... [--dir logs/market_anchor]
    python market_anchor.py history [--dir logs/market_anchor]
    python market_anchor.py coverage --round ... [--out FILE.md]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone

DIR = os.getenv("MARKET_ANCHOR_DIR", os.path.join("logs", "market_anchor"))
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
KALSHI_SEARCH = "https://api.elections.kalshi.com/v1/search/series"
USER_AGENT = "metaculus-forecast-bot-market-anchor/1.0 (research shadow; public endpoints; 1 request per second)"
CALL_GAP_S = 1.05
DATE_SLACK_DAYS = 3  # candidates: contract deadline within this many days of the question's
MAX_CANDIDATES = 10  # kept per question for the reviewer
PER_EVENT = 3  # of which from one event
HISTORY_BEFORE_S = 6 * 86400  # Polymarket refuses longer windows at hourly fidelity
MAX_AGE_S = 24 * 3600  # a price older than this at our forecast is no price
MIN_VOLUME = 1000.0  # USD on Polymarket, contracts on Kalshi, over the contract's life
WEIGHT = 0.5  # the market's weight in the log-odds mix, fixed before any score
CLIP = (0.01, 0.99)  # members' clip in production (bot._logodds_mean)

# arXiv 2602.19520 v2 (Kalshi primary; Polymarket only Sports, Crypto and
# Politics), Table 4: slope b by domain and time to resolution
# tau = close - trade time. Bins: [0,1h) [1h,3h) [3h,6h) [6h,12h) [12h,24h)
# [24h,48h) [2d,1w) [1w,1mo) [1mo,inf).
BIN_EDGES_H = (1, 3, 6, 12, 24, 48, 24 * 7, 24 * 30)
SLOPES = {
    "politics": (1.34, 0.93, 1.32, 1.55, 1.48, 1.52, 1.83, 1.83, 1.73),
    "sports": (1.10, 0.96, 0.90, 1.01, 1.05, 1.08, 1.04, 1.24, 1.74),
    "crypto": (0.99, 1.01, 1.07, 1.01, 1.01, 1.21, 1.12, 1.09, 1.36),
    "finance": (0.96, 1.07, 1.03, 0.97, 0.98, 0.82, 1.07, 1.42, 1.20),
    "weather": (0.69, 0.84, 0.73, 0.87, 0.91, 0.97, 1.20, 1.20, 1.37),
    "entertainment": (0.81, 1.02, 1.00, 0.92, 0.89, 0.84, 1.07, 1.11, 0.96),
}
# Table 10: median of the cell intercepts a by domain (the cells themselves
# are not printed in the paper).
INTERCEPTS = {"politics": -0.057, "sports": -0.033, "crypto": 0.005, "finance": -0.051,
              "weather": -0.083, "entertainment": -0.187}

# Domain of a question by its title, first match wins; "other" gets no
# recalibration (the paper has no slope for it).
_DOMAINS = (
    ("sports", r"\b(beat|defeat|game|match|World Series|World Cup|Super Bowl|MVP|semi-?finals?|quarter-?finals?|"
               r"final of|penalty shootout|playoffs?|NFL|NBA|MLB|NHL|NCAA|UFC|IIHF|FIFA|UEFA|Nations League|"
               r"Premier League|La Liga|Serie A|Bundesliga|Champions League|Grand Prix|Formula 1|F1|tennis|"
               r"Wimbledon|Open championship|golf|Masters|rugby|cricket|boxing|fight|passing yards|touchdowns?|"
               r"goals?|Gulf Cup|Olympics?|medal|weigh-off|Thursday Night Football|Monday Night Football)\b"),
    ("crypto", r"\b(bitcoin|BTC|ethereum|ETH|solana|SOL|XRP|dogecoin|zcash|ZEC|crypto\w*|stablecoin|token|"
               r"CoinGecko|CoinMarketCap|Binance|Coinbase)\b"),
    ("weather", r"\b(hurricanes?|tropical storms?|named storms?|cyclones?|typhoons?|temperatures?|warmest|coldest|"
                r"heat ?wave|rain\w*|snow\w*|drought|El Ni(n|ñ)o|La Ni(n|ñ)a|tornado\w*|weather|"
                r"accumulated cyclone energy|tide gauge|Copernicus|NOAA)\b"),
    ("finance", r"\b(stock|shares?|close (above|below|weaker|stronger)|closing high|S&P|Nasdaq|Dow Jones|index|"
                r"crude|Brent|WTI|oil price|gold|silver|copper|Treasury|yield|Fed\b|FOMC|interest rates?|"
                r"rate (cut|hike)|CPI|inflation|jobs report|payrolls|unemployment|GDP|earnings|revenue|guidance|IPO|"
                r"S-1|merger|acquisition|market cap\w*|exchange rate|per US dollar|won|yen|euro|gasoline|gas price|"
                r"recession|bond|ECB|central bank)\b"),
    ("entertainment", r"\b(movie|film|box office|album|song|Billboard|Spotify|Oscars?|Emmys?|Grammys?|Golden Globes?|"
                      r"Netflix|TV show|season \d+|streaming|celebrity|Time Person of the Year)\b"),
    ("politics", r"\b(elect\w*|vote\w*|voting|ballots?|polls?|polling|Senate|Senator|Congress|House of|parliament\w*|"
                 r"Duma|Rada|Bundestag|Diet|president\w*|prime minister|minister\w*|governor\w*|mayor\w*|cabinet|"
                 r"Secretary|White House|Trump|Biden|Harris|Vance|Putin|Zelensky\w*|Xi|Netanyahu|Modi|Lula|Milei|"
                 r"government|court|judge|justices?|lawsuit|indict\w*|charged|trial|sanctions?|treaty|ceasefire|"
                 r"truce|war|military|troops|strikes?|attack\w*|missiles?|NATO|UN|Security Council|tariffs?|bill|"
                 r"law|legislat\w*|referendum|impeach\w*|approval rating|resign\w*|European Council|EU|summit|"
                 r"negotiations?|talks|deport\w*|immigration|executive order|shutdown|party|coalition|coup|protests?)\b"),
)
_DOMAIN_RE = [(name, re.compile(rx, re.I)) for name, rx in _DOMAINS]

_STOP = set("""will the a an of in on at by to for be is are was as or and before after between during with from
than any have has been its it this that which who what when where there their his her new more less least most
total first second third report reports reported show shows official officially publicly public announce announced
announcement still remain least within into over under above below such per both either all other another one two
three four five six seven eight nine ten end start date day days week weeks month months year years as-of
latest via according does do did can could should would may might whether""".split())
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec")
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_MONTH_RX = r"(January|February|March|April|May|June|July|August|September|October|November|December)"
_DMY = re.compile(r"\b(\d{1,2}) " + _MONTH_RX + r",? (20\d\d)\b")
_MDY = re.compile(r"\b" + _MONTH_RX + r" (\d{1,2}),? (20\d\d)\b")


# ---------------------------------------------------------------------------
# Recalibration and the anchor (no network)
# ---------------------------------------------------------------------------


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def clip(p: float) -> float:
    return min(CLIP[1], max(CLIP[0], p))


def domain_of(title: str) -> str:
    for name, rx in _DOMAIN_RE:
        if rx.search(title):
            return name
    return "other"


def bin_of(tau_s: float) -> int:
    hours = max(0.0, tau_s) / 3600
    return sum(hours >= e for e in BIN_EDGES_H)


def recalibrate(p: float, domain: str, tau_s: float) -> float:
    """The contract's Yes price recalibrated for its domain and time to close; 'other' keeps the price."""
    p = clip(p)
    if domain not in SLOPES:
        return p
    return clip(sigmoid(INTERCEPTS[domain] + SLOPES[domain][bin_of(tau_s)] * logit(p)))


def price_at(history: list[dict], ts: float, max_age_s: float = MAX_AGE_S) -> tuple[float, float] | None:
    """(price, its time) of the last point at or before ts, None without one younger than max_age_s."""
    before = [h for h in history if h["t"] <= ts and h.get("p") is not None]
    if not before:
        return None
    last = max(before, key=lambda h: h["t"])
    if ts - last["t"] > max_age_s:
        return None
    return float(last["p"]), float(last["t"])


def _load_json(path: str, default):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


_FILES: dict[str, object] = {}


def _cached(path: str, default):
    if path not in _FILES:
        _FILES[path] = _load_json(path, default)
    return _FILES[path]


def history_path(folder: str, pair: dict, post_id: int) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(pair["contract_id"]))[:80]
    return os.path.join(folder, "history", f"{pair['venue']}_{safe}_{post_id}.json")


class NoSearch(Exception):
    """The question was never searched: the cache does not say whether a contract exists."""


def anchor_parts(post_id: int, published_at: float, title: str, folder: str | None = None) -> list[dict]:
    """
    Each equivalent contract's price at our forecast, recalibrated and
    oriented to the question. Empty when the question has no equivalent
    contract with a usable price. Raises NoSearch when the cache never
    searched it.
    """
    folder = folder or DIR
    searched = _cached(os.path.join(folder, "candidates.json"), {})
    pairs = _cached(os.path.join(folder, "pairs.json"), {})
    key = str(post_id)
    if key not in searched and key not in pairs:
        raise NoSearch(f"post {post_id} not in {folder}/candidates.json")
    out = []
    for pair in (pairs.get(key) or {}).get("pairs", []):
        if not pair.get("equivalent"):
            continue
        if (pair.get("volume") or 0) < MIN_VOLUME:
            continue
        hist = _cached(history_path(folder, pair, post_id), None)
        if not hist:
            continue
        got = price_at(hist["points"], published_at)
        if got is None:
            continue
        p, t = got
        close = datetime.fromisoformat(pair["close"].replace("Z", "+00:00")).timestamp()
        dom = pair.get("domain") or domain_of(title)
        star = recalibrate(p, dom, close - published_at)
        q = star if pair.get("orientation", 1) == 1 else 1 - star
        out.append({"venue": pair["venue"], "contract_id": pair["contract_id"], "price": p, "price_time": t,
                    "domain": dom, "tau_h": (close - published_at) / 3600, "recalibrated": star, "oriented": q})
    return out


def anchored(post_id: int, published_at: float, title: str, pool_p: float, folder: str | None = None) -> float | None:
    """Our pool mixed with the market anchor in log-odds at WEIGHT; None when no equivalent contract has a price."""
    parts = anchor_parts(post_id, published_at, title, folder)
    if not parts:
        return None
    m = sum(logit(clip(x["oriented"])) for x in parts) / len(parts)
    return clip(sigmoid((1 - WEIGHT) * logit(clip(pool_p)) + WEIGHT * m))


# ---------------------------------------------------------------------------
# Network (search and history only)
# ---------------------------------------------------------------------------

_last_call = [0.0]
_session = None


def _http(folder: str, url: str, params: dict, refresh: bool = False):
    """GET as JSON through the disk cache; None on 400/404/410 or a network failure."""
    global _session
    key = url + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
    path = os.path.join(folder, "http", hashlib.sha1(key.encode()).hexdigest() + ".json")
    if not refresh and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)["body"]
    import requests

    if _session is None:
        _session = requests.Session()
        _session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    wait = CALL_GAP_S - (time.monotonic() - _last_call[0])
    if wait > 0:
        time.sleep(wait)
    body = None
    for attempt in range(3):
        try:
            r = _session.get(url, params=params, timeout=30)
            _last_call[0] = time.monotonic()
            if r.status_code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            if r.status_code in (400, 404, 410):
                body = None
                break
            r.raise_for_status()
            body = r.json()
            break
        except Exception as exc:  # noqa: BLE001 - one failed call leaves that candidate out
            _last_call[0] = time.monotonic()
            print(f"  ! {url} {params}: {type(exc).__name__}: {exc}", file=sys.stderr)
            time.sleep(3)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"url": url, "params": params, "fetched": datetime.now(timezone.utc).isoformat(), "body": body}, fh)
    return body


def _ts(v) -> float | None:
    if not v:
        return None
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00").replace(" ", "T").split("+")[0]
                                      ).replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-zÀ-ɏ][A-Za-z0-9À-ɏ&'.\-]*[A-Za-z0-9]|[A-Za-z]", text)


def _content(text: str) -> list[str]:
    out = []
    for w in _words(text):
        lw = w.lower().strip("'.")
        if lw in _STOP or lw in _MONTHS or lw in _WEEKDAYS or len(lw) < 2:
            continue
        if lw not in out:
            out.append(lw)
    return out


def queries(title: str) -> list[str]:
    """Up to two search strings: the title's capitalized names, then its content words."""
    t = re.sub(r"\b(19|20)\d\d\b", " ", title)
    caps = []
    for w in _words(t):
        lw = w.lower()
        if (w[0].isupper() or w.isupper()) and lw not in _STOP and lw not in _MONTHS and lw not in _WEEKDAYS:
            if w not in caps:
                caps.append(w)
    content = _content(t)
    qs = []
    if caps:
        qs.append(" ".join(caps[:4]))
    q2 = " ".join(content[:5])
    if q2 and q2.lower() != (qs[0].lower() if qs else ""):
        qs.append(q2)
    if len(caps) > 2:  # the two leading names alone ("Seahawks Broncos"), which the venues' search ranks best
        qs.append(" ".join(caps[:2]))
    return qs


def target_date(title: str, scheduled_resolve: str | None) -> date | None:
    months = {m: i for i, m in enumerate(_MONTH_RX[1:-1].split("|"), start=1)}
    days = [date(int(y), months[m], int(d)) for d, m, y in _DMY.findall(title)]
    days += [date(int(y), months[m], int(d)) for m, d, y in _MDY.findall(title)]
    if days:
        return max(days)
    if re.search(r"\b(before|in|during) (20\d\d)\b|\bbefore January 1, (20\d\d)", title):
        y = int(re.findall(r"20\d\d", title)[-1])
        return date(y, 12, 31) if "before 20" not in title else date(y - 1, 12, 31)
    if scheduled_resolve:
        return datetime.fromisoformat(scheduled_resolve.replace("Z", "+00:00")).date()
    return None


def _similarity(qwords: list[str], text: str) -> float:
    cw = set(_content(text))
    if not qwords:
        return 0.0
    return sum(w in cw for w in qwords) / len(qwords)


def _numbers(text: str) -> set[str]:
    t = re.sub(r"\b(19|20)\d\d\b", " ", text)
    t = _DMY.sub(" ", _MDY.sub(" ", t))
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", t)}


def search_polymarket(folder: str, q: str) -> list[dict]:
    out = []
    for d in [_http(folder, GAMMA + "/public-search", {"q": q, "limit_per_type": 10, "keep_closed_markets": 1})]:
        for ev in (d or {}).get("events") or []:
            for m in ev.get("markets") or []:
                try:
                    tokens = json.loads(m.get("clobTokenIds") or "[]")
                    outcomes = json.loads(m.get("outcomes") or "[]")
                except (TypeError, ValueError):
                    continue
                if len(tokens) != 2:
                    continue
                out.append({
                    "venue": "polymarket", "contract_id": m.get("slug") or m.get("id"), "token": tokens[0],
                    "outcomes": outcomes, "event": ev.get("title", ""), "title": m.get("question", ""),
                    "label": m.get("groupItemTitle") or "", "rule": (m.get("description") or "")[:1200],
                    "close": m.get("endDate") or ev.get("endDate"), "open": m.get("startDate") or m.get("createdAt"),
                    "volume": float(m.get("volumeNum") or m.get("volume") or 0),
                    "url": f"https://polymarket.com/event/{ev.get('slug')}",
                    "result": m.get("outcomePrices"),
                })
    return out


def search_kalshi(folder: str, q: str) -> list[dict]:
    d = _http(folder, KALSHI_SEARCH, {"query": q, "page_size": 20, "order_by": "querymatch"})
    out = []
    for s in (d or {}).get("current_page") or []:
        for m in s.get("markets") or []:
            out.append({
                "venue": "kalshi", "contract_id": m.get("ticker"), "series": s.get("series_ticker"),
                "event_ticker": s.get("event_ticker"), "event": s.get("event_title", ""),
                "title": f"{s.get('event_title', '')}: {m.get('yes_subtitle') or m.get('title') or ''}",
                "label": m.get("yes_subtitle") or "", "rule": "", "close": m.get("close_ts"),
                "expiration": m.get("expected_expiration_ts"), "open": m.get("open_ts"),
                "volume": float(m.get("volume") or 0), "category": s.get("category"),
                "url": f"https://kalshi.com/markets/{(s.get('series_ticker') or '').lower()}",
                "result": m.get("result"), "event_markets": s.get("total_market_count"),
            })
    return out


def kalshi_series_hits(folder: str, q: str) -> list[tuple[str, str, object]]:
    """(series ticker, its title and the current event's, category) of a Kalshi search, from the cached response."""
    d = _http(folder, KALSHI_SEARCH, {"query": q, "page_size": 20, "order_by": "querymatch"})
    return [(s.get("series_ticker"), f"{s.get('series_title', '')} {s.get('event_title', '')}", s.get("category"))
            for s in (d or {}).get("current_page") or [] if s.get("series_ticker")]


def kalshi_series_markets(folder: str, series: str, title: str, category, target: date) -> list[dict]:
    """The series' markets closing near the target day, live or settled (search shows only a series' current event)."""
    start = datetime(target.year, target.month, target.day, tzinfo=timezone.utc) - timedelta(days=DATE_SLACK_DAYS)
    d = _http(folder, KALSHI + "/markets", {"series_ticker": series, "limit": 200,
                                            "min_close_ts": int(start.timestamp()),
                                            "max_close_ts": int((start + timedelta(days=2 * DATE_SLACK_DAYS + 2)).timestamp())})
    out = []
    for m in (d or {}).get("markets") or []:
        out.append({
            "venue": "kalshi", "contract_id": m.get("ticker"), "series": series, "event_ticker": m.get("event_ticker"),
            "event": title.strip(), "title": f"{m.get('title') or ''}: {m.get('yes_sub_title') or ''}",
            "label": m.get("yes_sub_title") or "",
            "rule": ((m.get("rules_primary") or "") + " " + (m.get("rules_secondary") or "")).strip()[:1200],
            "close": m.get("close_time"), "expiration": m.get("expected_expiration_time"), "open": m.get("open_time"),
            "volume": _volume(m), "category": category,
            "url": f"https://kalshi.com/markets/{series.lower()}", "result": m.get("result"),
        })
    return out


def _volume(m: dict) -> float:
    for k in ("volume", "volume_fp"):
        try:
            if m.get(k) not in (None, ""):
                return float(m[k])
        except (TypeError, ValueError):
            continue
    return 0.0


def kalshi_event_markets(folder: str, event_ticker: str, series: str, event_title: str, category) -> list[dict]:
    d = _http(folder, KALSHI + "/markets", {"event_ticker": event_ticker, "limit": 200})
    out = []
    for m in (d or {}).get("markets") or []:
        out.append({
            "venue": "kalshi", "contract_id": m.get("ticker"), "series": series, "event_ticker": event_ticker,
            "event": event_title, "title": f"{event_title}: {m.get('yes_sub_title') or m.get('title') or ''}",
            "label": m.get("yes_sub_title") or "",
            "rule": ((m.get("rules_primary") or "") + " " + (m.get("rules_secondary") or "")).strip()[:1200],
            "close": m.get("close_time"), "expiration": m.get("expected_expiration_time"), "open": m.get("open_time"),
            "volume": _volume(m), "category": category,
            "url": f"https://kalshi.com/markets/{(series or '').lower()}", "result": m.get("result"),
        })
    return out


def question_rows(rounds: list[str]) -> list[dict]:
    """Binary questions the bot forecast in the prepared rounds (resolved or not)."""
    rows = []
    for spec in rounds:
        project, folder = spec.split(":", 1)
        for path in sorted(glob.glob(os.path.join(folder, "cache", "post_*.json"))):
            with open(path, encoding="utf-8") as fh:
                post = json.load(fh)
            q = post.get("question")
            if not q or q.get("type") != "binary":
                continue
            latest = ((q.get("my_forecasts") or {}).get("latest") or {})
            if not latest.get("start_time"):
                continue
            rows.append({"project": project, "round": os.path.basename(folder.rstrip("/\\")), "post_id": post["id"],
                         "title": post.get("title", ""), "published_at": float(latest["start_time"]),
                         "published": latest.get("forecast_values"), "resolution": q.get("resolution"),
                         "scheduled_resolve": q.get("scheduled_resolve_time"),
                         "criteria": (q.get("resolution_criteria") or "")[:1500],
                         "fine_print": (q.get("fine_print") or "")[:800]})
    return rows


def find_candidates(folder: str, row: dict) -> dict:
    target = target_date(row["title"], row["scheduled_resolve"])
    qwords = _content(re.sub(r"\b(19|20)\d\d\b", " ", row["title"]))
    qnums = _numbers(row["title"])
    found: dict[tuple, dict] = {}
    qs = queries(row["title"])
    for q in qs:
        for c in search_polymarket(folder, q) + search_kalshi(folder, q):
            found.setdefault((c["venue"], c["contract_id"]), c)

    def near(c: dict) -> bool:
        t = _ts(c.get("close"))
        if t is None or target is None:
            return False
        d = datetime.fromtimestamp(t, timezone.utc).date()
        # Contracts closing at midnight Eastern carry the next UTC day.
        return abs((d - target).days) <= DATE_SLACK_DAYS or abs((d - timedelta(days=1) - target).days) <= DATE_SLACK_DAYS

    # Kalshi search shows a few markets per event: read the whole event when
    # it is among the most similar, so every deadline and threshold is seen.
    ranked_events = sorted({(c["event_ticker"], c["series"], c["event"], c.get("category"))
                            for c in found.values() if c["venue"] == "kalshi"},
                           key=lambda e: -_similarity(qwords, e[2]))[:3]
    for ev, series, title, cat in ranked_events:
        if _similarity(qwords, title) < 0.25:
            continue
        for c in kalshi_event_markets(folder, ev, series, title, cat):
            found[(c["venue"], c["contract_id"])] = c
    # Series whose name matches: their markets closing near the target day.
    series = {}
    for q in qs:
        for tick, title, cat in kalshi_series_hits(folder, q):
            series.setdefault(tick, (title, cat))
    ranked_series = sorted(series.items(), key=lambda kv: -_similarity(qwords, kv[1][0]))[:4]
    if target is not None:
        for tick, (title, cat) in ranked_series:
            if _similarity(qwords, title) < 0.2:
                continue
            for c in kalshi_series_markets(folder, tick, title, cat, target):
                found[(c["venue"], c["contract_id"])] = c
    kept = []
    for c in found.values():
        if not near(c):
            continue
        text = f"{c['event']} {c['title']} {c['label']}"
        sim = _similarity(qwords, text)
        nums = _numbers(text)
        c = dict(c, similarity=round(sim, 3), numbers_match=bool(qnums) and qnums <= nums,
                 opened_before=(_ts(c.get("open")) or 0) < row["published_at"])
        kept.append(c)
    kept.sort(key=lambda c: (c["similarity"] + 0.2 * c["numbers_match"]), reverse=True)
    # At most PER_EVENT contracts of one event, so one event's many outcomes
    # (word markets, brackets) do not push the others out.
    per_event: dict[str, int] = {}
    chosen = []
    for c in kept:
        ev = c.get("event_ticker") or c["event"]
        if per_event.get(ev, 0) >= PER_EVENT:
            continue
        per_event[ev] = per_event.get(ev, 0) + 1
        chosen.append(c)
    return {"post_id": row["post_id"], "title": row["title"], "round": row["round"], "target": target.isoformat() if target else None,
            "published_at": row["published_at"], "queries": qs, "candidates": chosen[:MAX_CANDIDATES]}


def fill_rules(folder: str, entry: dict) -> None:
    """Kalshi's rule text for the candidates kept (search results do not carry it)."""
    for c in entry["candidates"]:
        if c["venue"] == "kalshi" and not c.get("rule"):
            d = _http(folder, f"{KALSHI}/markets/{c['contract_id']}", {})
            m = (d or {}).get("market") or {}
            c["rule"] = ((m.get("rules_primary") or "") + " " + (m.get("rules_secondary") or "")).strip()[:1200]
            if m:
                c["volume"] = _volume(m)


def cmd_search(args) -> None:
    rows = question_rows(args.round)
    path = os.path.join(args.dir, "candidates.json")
    done = _load_json(path, {})
    for i, row in enumerate(rows, 1):
        key = str(row["post_id"])
        if key in done and not args.refresh:
            continue
        entry = find_candidates(args.dir, row)
        fill_rules(args.dir, entry)
        done[key] = entry
        print(f"[{i}/{len(rows)}] {row['post_id']} {len(entry['candidates'])} candidates: {row['title'][:80]}")
        os.makedirs(args.dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(done, fh, ensure_ascii=False, indent=1)
    write_review(args.dir, rows, done)


def write_review(folder: str, rows: list[dict], done: dict) -> None:
    """candidates.md: per question, its criteria and the candidates with their rules, for the reviewer (no outcome shown)."""
    lines = ["# Candidate contracts (outcomes hidden)", ""]
    for row in rows:
        e = done.get(str(row["post_id"]))
        if not e:
            continue
        pub = datetime.fromtimestamp(row["published_at"], timezone.utc).strftime("%Y-%m-%d %H:%M")
        lines += [f"## {row['post_id']} ({row['round']}) {row['title']}", "",
                  f"Published {pub} UTC; target {e['target']}; queries {e['queries']}", "",
                  f"Criteria: {row['criteria'][:700]}", ""]
        if row["fine_print"]:
            lines += [f"Fine print: {row['fine_print'][:400]}", ""]
        if not e["candidates"]:
            lines += ["No candidate within the date window.", ""]
        for k, c in enumerate(e["candidates"], 1):
            lines.append(f"{k}. [{c['venue']}] {c['contract_id']} | {c['event']} | {c['title']} | label {c['label']!r} | "
                         f"close {c['close']} | open {c.get('open')} (before ours: {c['opened_before']}) | vol {c['volume']:.0f} | "
                         f"sim {c['similarity']} nums {c['numbers_match']} | {c['url']}")
            if c.get("outcomes"):
                lines.append(f"   outcomes {c['outcomes']} (token = first)")
            lines.append(f"   rule: {re.sub(r'\s+', ' ', c.get('rule') or '')[:600]}")
        lines.append("")
    with open(os.path.join(folder, "candidates.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def fetch_history(folder: str, pair: dict, post_id: int, published_at: float) -> dict:
    start, end = int(published_at - HISTORY_BEFORE_S), int(published_at + 3600)
    points = []
    if pair["venue"] == "polymarket":
        d = _http(folder, CLOB + "/prices-history", {"market": pair["token"], "startTs": start, "endTs": end, "fidelity": 60})
        points = [{"t": float(h["t"]), "p": float(h["p"])} for h in (d or {}).get("history") or []]
    else:
        d = _http(folder, f"{KALSHI}/series/{pair['series']}/markets/{pair['contract_id']}/candlesticks",
                  {"start_ts": start, "end_ts": end, "period_interval": 60})
        for k in (d or {}).get("candlesticks") or []:
            p = _kalshi_price(k)
            if p is not None:
                points.append({"t": float(k["end_period_ts"]), "p": p})
    return {"venue": pair["venue"], "contract_id": pair["contract_id"], "post_id": post_id,
            "window": [start, end], "points": points}


def _cents(v) -> float | None:
    if v is None or v == "":
        return None
    x = float(v)
    return x / 100 if x > 1 else x


def _kalshi_price(k: dict) -> float | None:
    """The candle's last trade price; without a trade, the book's midpoint when the book is at most 10 cents wide."""
    price = k.get("price") or {}
    close = price.get("close_dollars") if price.get("close_dollars") not in (None, "") else price.get("close")
    if close not in (None, ""):
        return _cents(close)
    bid = (k.get("yes_bid") or {})
    ask = (k.get("yes_ask") or {})
    b = _cents(bid.get("close_dollars") if bid.get("close_dollars") not in (None, "") else bid.get("close"))
    a = _cents(ask.get("close_dollars") if ask.get("close_dollars") not in (None, "") else ask.get("close"))
    if b is None or a is None or a - b > 0.10 or a <= 0:
        return None
    return (a + b) / 2


def cmd_history(args) -> None:
    pairs = _load_json(os.path.join(args.dir, "pairs.json"), {})
    cands = _load_json(os.path.join(args.dir, "candidates.json"), {})
    for key, entry in pairs.items():
        published_at = (cands.get(key) or {}).get("published_at") or entry.get("published_at")
        for pair in entry.get("pairs", []):
            if not pair.get("equivalent"):
                continue
            path = history_path(args.dir, pair, int(key))
            if os.path.exists(path) and not args.refresh:
                continue
            hist = fetch_history(args.dir, pair, int(key), published_at)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(hist, fh)
            print(f"{key} {pair['venue']} {pair['contract_id']}: {len(hist['points'])} points")


def _log_score(p_yes: float, outcome: str) -> float:
    return 100 * math.log(p_yes if outcome == "yes" else 1 - p_yes)


def cmd_coverage(args) -> None:
    """
    Coverage and the in-sample reading on the prepared rounds, with the
    published forecast as our pool (rounds 1 and 2 have no member records).
    Scores: 100 ln p of the outcome; differences against the published one.
    """
    import live_score as ls

    rows = question_rows(args.round)
    cands = _load_json(os.path.join(args.dir, "candidates.json"), {})
    pairs = _load_json(os.path.join(args.dir, "pairs.json"), {})
    lines, table, diffs = [], [], {"market_anchor": [], "market alone, recalibrated": [], "market alone, raw": []}
    count = {"binaries": 0, "searched": 0, "candidates": 0, "equivalent": 0, "priced": 0, "resolved_priced": 0}
    by_round: dict[str, list[int]] = {}
    for row in rows:
        key = str(row["post_id"])
        count["binaries"] += 1
        r = by_round.setdefault(row["round"], [0, 0, 0, 0])
        r[0] += 1
        if key not in cands:
            continue
        count["searched"] += 1
        count["candidates"] += bool(cands[key]["candidates"])
        eq = [p for p in (pairs.get(key) or {}).get("pairs", []) if p.get("equivalent")]
        if not eq:
            continue
        count["equivalent"] += 1
        r[1] += 1
        pool = float(row["published"][1]) if row["published"] else None
        parts = anchor_parts(row["post_id"], row["published_at"], row["title"], args.dir)
        got = anchored(row["post_id"], row["published_at"], row["title"], pool, args.dir) if pool else None
        for p in eq:
            part = next((x for x in parts if x["contract_id"] == p["contract_id"]), None)
            table.append((row, p, part))
        if got is None:
            continue
        count["priced"] += 1
        r[2] += 1
        if row["resolution"] not in ("yes", "no"):
            continue
        count["resolved_priced"] += 1
        r[3] += 1
        base = _log_score(clip(pool), row["resolution"])
        raw = sum(logit(clip(x["price"] if pairs_orientation(eq, x) == 1 else 1 - x["price"])) for x in parts) / len(parts)
        star = sum(logit(clip(x["oriented"])) for x in parts) / len(parts)
        diffs["market_anchor"].append(_log_score(got, row["resolution"]) - base)
        diffs["market alone, recalibrated"].append(_log_score(clip(sigmoid(star)), row["resolution"]) - base)
        diffs["market alone, raw"].append(_log_score(clip(sigmoid(raw)), row["resolution"]) - base)
    lines.append("| Round | Binaries | With an equivalent contract | With a price at our forecast | Of those, resolved |")
    lines.append("|---|---|---|---|---|")
    for rd, (n, e, pr, res) in by_round.items():
        lines.append(f"| {rd} | {n} | {e} | {pr} | {res} |")
    lines.append(f"| all | {count['binaries']} | {count['equivalent']} | {count['priced']} | {count['resolved_priced']} |")
    lines += ["", f"Searched {count['searched']} of {count['binaries']}; with any candidate in the date window: "
              f"{count['candidates']}.", ""]
    lines += ["| Against the published forecast (in-sample) | n | Mean [90% CI] | Better / worse |", "|---|---|---|---|"]
    for name, d in diffs.items():
        if d:
            mean, lo, hi = ls.ci90(d)
            ci = f"{mean:+.2f} [{lo:+.2f}; {hi:+.2f}]" if len(d) > 1 else f"{mean:+.2f}"
            lines.append(f"| {name} | {len(d)} | {ci} | {sum(x > 1e-9 for x in d)} / {sum(x < -1e-9 for x in d)} |")
    lines += ["", "| Post | Round | Question | Venue | Contract | Or. | Domain | Price at ours | Hours to close | p* | Ours | Outcome | URL |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row, p, part in table:
        ours = f"{row['published'][1]:.3f}" if row["published"] else "n/a"
        if part:
            price = f"{part['price']:.3f}"
            tau, star = f"{part['tau_h']:.0f}", f"{part['oriented']:.3f}"
        else:
            price, tau, star = "no price", "", ""
        title = row["title"].replace("|", "/")[:110]
        lines.append(f"| {row['post_id']} | {row['round']} | {title} | {p['venue']} | {p['contract_id']} | "
                     f"{p.get('orientation', 1):+d} | {p.get('domain') or domain_of(row['title'])} | {price} | {tau} | {star} | "
                     f"{ours} | {row['resolution']} | {p.get('url', '')} |")
    text = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(text)


def pairs_orientation(eq: list[dict], part: dict) -> int:
    return next((p.get("orientation", 1) for p in eq if p["contract_id"] == part["contract_id"]), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("search", "history", "coverage"):
        p = sub.add_parser(name)
        p.add_argument("--dir", default=DIR)
        p.add_argument("--refresh", action="store_true")
        if name in ("search", "coverage"):
            p.add_argument("--round", action="append", default=[], help="project:prepared replay folder")
        if name == "coverage":
            p.add_argument("--out", default="")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"search": cmd_search, "history": cmd_history, "coverage": cmd_coverage}[args.cmd](args)


if __name__ == "__main__":
    main()
