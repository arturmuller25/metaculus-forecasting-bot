"""
Data a web page carries in its code but not in its visible text: the series
behind a chart, the JSON a Next.js page ships with it, structured data,
long tables, and the links to data files and chart embeds.

Many tracker pages draw the deciding number in a chart whose values sit in
a <script>; a text reader (ours, r.jina.ai, or the small model behind the
Claude Code WebFetch) never sees them. Other forecasting bots read them
(data/acervo_outras/codigo_aberto/INSPIRACAO.md, idea 1): one found a
series readable on the page 25 days before the question opened. This
module is our own reading of that idea, standard library only, so the
sandboxed fetch_raw server (cc_code_tool.py, started with python -I) can
load it too.

    tables, links = extract(html, page_url)
    text = summary(html, page_url, words)   # "" when the page carries nothing

What counts as data: a list of at least MIN_ROWS rows, each with a number,
found in
  - <script id="__NEXT_DATA__">, application/json and application/ld+json
    scripts, and the Next.js streaming payload (self.__next_f.push);
  - JSON arrays and objects inside other scripts (Highcharts and similar
    configurations; Date.UTC(...) is read as a date), and JSON.parse('...');
  - data-* attributes holding JSON (data-chart, data-highcharts, ...);
  - <table> elements.
Links: hrefs and srcs to .csv, .tsv, .json, .xlsx and .xls files and to API
paths, plus chart embeds. A Datawrapper chart is linked by the version-free
CSV route static.dwcdn.net/data/<id>.csv: the versioned dataset.csv can
serve a months-old copy with HTTP 200 (nostreambot, docs/research.md).
Rows dated after today are counted and labeled: they are often the
source's own projection, not a reading.

Everything is bounded (bytes scanned, parse attempts, seconds), and any
failure gives fewer tables, never an exception.
"""

from __future__ import annotations

import ast
import html as html_lib
import json
import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

MIN_ROWS = 10
MAX_TABLES = 4  # shown by summary()
SHOW_ROWS = 15  # latest rows shown per table
MAX_COLS = 8
MAX_LINKS = 12
MAX_SCRIPT_CHARS = 3_000_000  # of one script
MAX_PAGE_CHARS = 30_000_000
MAX_ATTEMPTS = 4_000  # JSON parse attempts per script
TIME_BUDGET_S = 3.0  # for one page
MAX_CHARS = 4_000  # of summary()

_SCRIPT_RE = re.compile(r"<script\b([^>]*)>(.*?)</script\s*>", re.IGNORECASE | re.DOTALL)
_ATTR_JSON_RE = re.compile(
    r"""\sdata-(?:chart|highcharts|series|config|json|props|data|state|options)[\w-]*\s*=\s*(["'])(.{20,}?)\1""",
    re.IGNORECASE | re.DOTALL,
)
_NEXT_F_RE = re.compile(r"""self\.__next_f\.push\(\[\s*\d+\s*,\s*("(?:[^"\\]|\\.)*")\s*\]\)""", re.DOTALL)
_JSON_PARSE_RE = re.compile(r"""JSON\.parse\(\s*(['"])((?:(?!\1)[^\\]|\\.){20,})\1\s*\)""", re.DOTALL)
_DATE_UTC_RE = re.compile(r"Date\.UTC\(\s*(\d{4})\s*,\s*(\d{1,2})(?:\s*,\s*(\d{1,2}))?[^)]*\)")
_NAME_RE = re.compile(r"""["']?(?:name|title|label)["']?\s*:\s*(["'])([^"'\n]{1,80})\1""")
_LINK_RE = re.compile(r"""\s(?:href|src|data-src|data-url)\s*=\s*(["'])([^"'<>\s]{4,2000})\1""", re.IGNORECASE)
_DATA_EXT_RE = re.compile(r"\.(?:csv|tsv|json|xlsx|xls)(?:$|[?#])", re.IGNORECASE)
_API_RE = re.compile(r"/api/|/v\d/|/data/|/download|/export|format=(?:csv|json)", re.IGNORECASE)
_DW_RE = re.compile(r"(?:datawrapper|static)\.dwcdn\.net\\?/(?:data\\?/)?([A-Za-z0-9]{5})(?![A-Za-z0-9])")
_EMBEDS = (
    ("Flourish", re.compile(r"flourish\.studio|flo\.uri\.sh", re.IGNORECASE)),
    ("Infogram", re.compile(r"infogram\.com", re.IGNORECASE)),
    ("Tableau", re.compile(r"public\.tableau\.com", re.IGNORECASE)),
    ("Power BI", re.compile(r"app\.powerbi\.com", re.IGNORECASE)),
    ("Our World in Data", re.compile(r"ourworldindata\.org/grapher", re.IGNORECASE)),
)
_NUM_STR_RE = re.compile(r"^\s*[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?\s*%?\s*$")
_ISO_RE = re.compile(r"^\d{4}-\d{2}(?:-\d{2})?(?:[T ][\d:.]+Z?(?:[+-]\d{2}:?\d{2})?)?$")
_DATE_KEY_RE = re.compile(r"date|time|day|week|month|year|period|^x$|^t$|timestamp", re.IGNORECASE)
_LABEL_KEYS = ("categories", "labels", "dates", "x", "xs", "time", "times", "periods", "index")


@dataclass
class Table:
    """Rows of one data block, as strings, with the first column a date when `dated`."""

    source: str
    header: list[str]
    rows: list[list[str]]
    dated: bool = False
    future: int = 0  # rows dated after today
    names: list[str] = field(default_factory=list)


def _is_num(x) -> bool:
    if isinstance(x, bool):
        return False
    if isinstance(x, (int, float)):
        return math.isfinite(x)
    return isinstance(x, str) and bool(re.search(r"\d", x)) and bool(_NUM_STR_RE.match(x))


def _epoch_date(x) -> str | None:
    """An epoch time in milliseconds (or seconds) as an ISO date, else None."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    for scale in (1000.0, 1.0):
        v = x / scale
        if 3.2e8 <= v <= 4.1e9:  # 1980 to 2099
            if scale == 1.0 and not float(x).is_integer():
                return None
            return datetime.fromtimestamp(v, tz=timezone.utc).strftime("%Y-%m-%d")
    return None


def _cell(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.10g}"
    if isinstance(x, (dict, list)):
        return json.dumps(x, ensure_ascii=False)[:60]
    return str(x).strip()[:80]


_DATE_FORMATS = ("%Y/%m/%d", "%m/%d/%Y", "%d.%m.%Y", "%b %d, %Y", "%d %b %Y", "%B %d, %Y", "%d %B %Y",
                 "%b %Y", "%B %Y", "%Y-%m")
_ID_KEY_RE = re.compile(r"(?:^|_)id$|[a-z]Id$|^id|uuid|hash|hint|sort|order|^position$|^index$|^idx$|^level$",
                        re.IGNORECASE)


def _date_of(x) -> str | None:
    if isinstance(x, str):
        s = x.strip()
        if _ISO_RE.match(s):
            return s[:10]
        if 6 <= len(s) <= 20 and re.search(r"\d{4}", s):
            for fmt in _DATE_FORMATS:
                try:
                    return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
                except ValueError:
                    continue
        return None
    return _epoch_date(x)


def _value_columns(header: list[str], rows: list[list[str]], start: int) -> list[int]:
    """
    Columns from `start` on that hold data: mostly numbers, not an id or a
    sort key by name, at least 3 distinct values, and not a counter going up
    or down by 1 (a rank, position or row number).
    """
    out = []
    for j in range(start, len(header)):
        if _ID_KEY_RE.search(header[j]):
            continue
        col = [r[j] for r in rows if j < len(r)]
        nums = []
        for c in col:
            if _is_num(c):
                nums.append(float(c.replace(",", "").replace("%", "")) if isinstance(c, str) else float(c))
        if len(nums) < 0.8 * len(rows) or len(set(nums)) < 3:
            continue
        steps = {round(b - a, 9) for a, b in zip(nums, nums[1:])}
        if steps in ({1.0}, {-1.0}):  # a position, rank or row number
            continue
        out.append(j)
    return out


def _finish(source: str, header: list[str], rows: list[list], names: list[str] | None = None) -> Table | None:
    """A Table from raw rows when there are enough rows with a number; the first column read as a date if it is one."""
    rows = [r for r in rows if any(_is_num(c) for c in r[1:] or r)]
    if len(rows) < MIN_ROWS:
        return None
    dates = [_date_of(r[0]) for r in rows]
    dated = sum(d is not None for d in dates) >= 0.9 * len(rows)
    out = []
    for r, d in zip(rows, dates):
        cells = [_cell(c) for c in r[:MAX_COLS]]
        if dated and d is not None:
            cells[0] = d
        out.append(cells)
    future = 0
    if dated:
        out = [r for r in out if _ISO_RE.match(r[0])]
        out.sort(key=lambda r: r[0])
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        future = sum(r[0] > today for r in out)
    if len(out) < MIN_ROWS:
        return None
    header = [str(h)[:40] for h in header[:MAX_COLS]]
    header += [f"col{j + 1}" for j in range(len(header), max(len(r) for r in out))]
    if not _value_columns(header, out, 1 if dated or len(header) > 1 else 0):
        return None
    return Table(source, header, out, dated, future, names or [])


def _from_list(items: list, source: str, names: list[str]) -> Table | None:
    """A table when a list holds rows: [x, y, ...] pairs or records with a number."""
    if len(items) < MIN_ROWS:
        return None
    sample = items[:: max(1, len(items) // 200)]
    if all(isinstance(r, (list, tuple)) and 2 <= len(r) <= MAX_COLS for r in sample):
        if not any(_is_num(c) for r in sample for c in r[1:]):
            return None
        width = max(len(r) for r in items if isinstance(r, (list, tuple)))
        rows = [list(r) for r in items if isinstance(r, (list, tuple))]
        return _finish(source, [f"col{i + 1}" for i in range(width)], rows, names)
    dicts = [r for r in sample if isinstance(r, dict)]
    if len(dicts) < 0.9 * len(sample) or not dicts:
        return None
    counts: dict[str, int] = {}
    for d in dicts:
        for k, v in d.items():
            if v is None or isinstance(v, (str, int, float, bool)):
                counts[k] = counts.get(k, 0) + 1
    keys = [k for k, n in counts.items() if n >= 0.9 * len(dicts)]
    numeric = [k for k in keys if sum(_is_num(d.get(k)) for d in dicts) >= 0.8 * len(dicts)]
    if not numeric:
        return None
    first = next((k for k in keys if _DATE_KEY_RE.search(k) and k not in numeric), None)
    first = first or next((k for k in keys if sum(_date_of(d.get(k)) is not None for d in dicts) >= 0.9 * len(dicts)), None)
    first = first or next((k for k in keys if k not in numeric), None)
    order = ([first] if first else []) + [k for k in numeric if k != first]
    order += [k for k in keys if k not in order]
    order = order[:MAX_COLS]
    rows = [[d.get(k) for k in order] for d in items if isinstance(d, dict)]
    return _finish(source, order, rows, names)


def _from_parallel(obj: dict, source: str, names: list[str]) -> Table | None:
    """A table from same-length lists side by side: {"dates": [...], "values": [...]}."""
    lists = {k: v for k, v in obj.items() if isinstance(v, list) and len(v) >= MIN_ROWS
             and all(not isinstance(x, (dict, list)) for x in v[:50])}
    by_len: dict[int, list[str]] = {}
    for k, v in lists.items():
        by_len.setdefault(len(v), []).append(k)
    for n, keys in sorted(by_len.items(), key=lambda kv: -kv[0]):
        if len(keys) < 2:
            continue
        numeric = [k for k in keys if sum(_is_num(x) for x in lists[k]) >= 0.8 * n]
        labels = [k for k in keys if k not in numeric] or [k for k in numeric if k.lower() in _LABEL_KEYS]
        if not numeric or not labels:
            continue
        cols = [labels[0]] + [k for k in numeric if k != labels[0]]
        cols = cols[:MAX_COLS]
        return _finish(source, cols, [list(row) for row in zip(*(lists[k] for k in cols))], names)
    return None


class _Walker:
    """Finds tables anywhere in a parsed JSON value, bounded by a deadline."""

    def __init__(self, deadline: float) -> None:
        self.deadline = deadline
        self.tables: list[Table] = []
        self.links: list[str] = []

    def walk(self, obj, source: str, names: list[str] | None = None, depth: int = 0) -> None:
        if depth > 40 or time.monotonic() > self.deadline:
            return
        names = names or []
        if isinstance(obj, list):
            table = _from_list(obj, source, names)
            if table:
                self.tables.append(table)
                return
            for x in obj[:5000]:
                self.walk(x, source, names, depth + 1)
        elif isinstance(obj, dict):
            name = next((obj[k] for k in ("name", "title", "label", "seriesName") if isinstance(obj.get(k), str)), None)
            here = names + [name[:80]] if name else names
            for k in ("contentUrl", "url", "downloadUrl"):  # schema.org DataDownload
                if isinstance(obj.get(k), str) and _DATA_EXT_RE.search(obj[k]):
                    self.links.append(obj[k])
            table = _from_parallel(obj, source, here)
            if table:
                self.tables.append(table)
            for k, v in obj.items():
                if isinstance(v, (list, dict)):
                    self.walk(v, source, here if k != "children" else names, depth + 1)


def _date_utc(m: re.Match) -> str:
    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3) or 1)
    try:
        return str(int(datetime(year, month + 1, day, tzinfo=timezone.utc).timestamp() * 1000))
    except ValueError:
        return m.group(0)


def _scan_values(text: str, deadline: float, attempts: int = MAX_ATTEMPTS):
    """(position, value) of each JSON array or object found by trying to parse at every [ and {."""
    decoder = json.JSONDecoder()
    pos, tried = 0, 0
    starts = re.compile(r"[\[{]")
    while tried < attempts and time.monotonic() < deadline:
        m = starts.search(text, pos)
        if not m:
            return
        tried += 1
        try:
            value, end = decoder.raw_decode(text, m.start())
        except ValueError:
            pos = m.start() + 1
            continue
        if isinstance(value, (list, dict)) and end - m.start() > 40:
            yield m.start(), value
            pos = end
        else:
            pos = m.start() + 1


def _series_name(script: str, at: int) -> list[str]:
    """The last name/title/label written shortly before position `at` in a script."""
    found = _NAME_RE.findall(script[max(0, at - 400):at])
    return [found[-1][1]] if found else []


def _scan_script(script: str, source: str, walker: _Walker) -> None:
    script = _DATE_UTC_RE.sub(_date_utc, script[:MAX_SCRIPT_CHARS])
    for m in _JSON_PARSE_RE.finditer(script):
        try:
            walker.walk(json.loads(ast.literal_eval(m.group(1) + m.group(2) + m.group(1))), f"{source}, JSON.parse")
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            pass
    labels: list[list] = []
    numbers: list[tuple[int, list]] = []
    for at, value in _scan_values(script, walker.deadline):
        if isinstance(value, list) and len(value) >= MIN_ROWS and all(isinstance(x, str) for x in value[:50]):
            labels.append(value)  # Highcharts-style categories
            continue
        if isinstance(value, list) and len(value) >= MIN_ROWS and all(_is_num(x) for x in value[:50]):
            numbers.append((at, value))
            continue
        walker.walk(value, source, _series_name(script, at))
    # Plain number arrays: paired with category labels of the same length.
    for at, values in numbers:
        cats = next((c for c in reversed(labels) if len(c) == len(values)), None)
        if cats is not None:
            table = _finish(source, ["label", "value"], [[c, v] for c, v in zip(cats, values)], _series_name(script, at))
            if table:
                walker.tables.append(table)


class _Tables(HTMLParser):
    """Rows of each <table>, as cell texts."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self.captions: list[str] = []
        self._stack: list[list[list[str]]] = []
        self._cell: list[str] | None = None
        self._caption: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._stack.append([])
            self.captions.append("")
        elif tag == "tr" and self._stack:
            self._stack[-1].append([])
        elif tag in ("td", "th") and self._stack and self._stack[-1]:
            self._cell = []
        elif tag == "caption" and self._stack:
            self._caption = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None and self._stack and self._stack[-1]:
            self._stack[-1][-1].append(re.sub(r"\s+", " ", "".join(self._cell)).strip())
            self._cell = None
        elif tag == "caption" and self._caption is not None:
            self.captions[-1] = re.sub(r"\s+", " ", "".join(self._caption)).strip()[:80]
            self._caption = None
        elif tag == "table" and self._stack:
            self.tables.append(self._stack.pop())

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)
        if self._caption is not None:
            self._caption.append(data)


def _html_tables(page: str) -> list[Table]:
    parser = _Tables()
    try:
        parser.feed(page)
    except Exception:  # noqa: BLE001 - malformed HTML gives fewer tables
        pass
    out = []
    for i, rows in enumerate(parser.tables):
        rows = [r for r in rows if r]
        if len(rows) <= MIN_ROWS:
            continue
        header = rows[0] if not any(_is_num(c) for c in rows[0]) else [f"col{j + 1}" for j in range(len(rows[0]))]
        body = rows[1:] if header is rows[0] else rows
        caption = parser.captions[i] if i < len(parser.captions) else ""
        table = _finish(f"<table> {i + 1}" + (f" ({caption})" if caption else ""), header, body)
        if table:
            out.append(table)
    return out


def _links(page: str, page_url: str) -> list[str]:
    found: list[str] = []
    for m in _DW_RE.finditer(page):
        found.append(f"https://static.dwcdn.net/data/{m.group(1)}.csv")
    for m in _LINK_RE.finditer(page):
        raw = html_lib.unescape(m.group(2)).replace("\\/", "/")
        if raw.startswith(("javascript:", "mailto:", "data:", "#")):
            continue
        if not (_DATA_EXT_RE.search(raw) or _API_RE.search(raw)):
            continue
        try:
            url = urljoin(page_url, raw) if page_url else raw
            parts = urlsplit(url)
        except ValueError:
            continue
        if parts.scheme in ("http", "https") and "metaculus.com" not in parts.netloc.lower():
            if not re.search(r"\.(?:js|css|png|jpe?g|gif|svg|ico|woff2?)(?:$|\?)", parts.path, re.IGNORECASE):
                found.append(url)
    seen: list[str] = []
    for url in found:
        if url not in seen:
            seen.append(url)
    return seen[:MAX_LINKS]


def embeds(page: str) -> list[str]:
    """Chart tools embedded in the page whose numbers this module cannot read (Flourish, Tableau, ...)."""
    return [name for name, pattern in _EMBEDS if pattern.search(page)]


def _dedupe(tables: list[Table]) -> list[Table]:
    seen, out = set(), []
    for t in tables:
        key = (len(t.rows), tuple(t.rows[0]), tuple(t.rows[-1]))
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def extract(page: str, page_url: str = "") -> tuple[list[Table], list[str]]:
    """Tables found in the page's code and links to its data files; never raises."""
    if not isinstance(page, str) or "<" not in page[:5000]:
        return [], []
    page = page[:MAX_PAGE_CHARS]
    walker = _Walker(time.monotonic() + TIME_BUDGET_S)
    try:
        next_f = []
        for m in _SCRIPT_RE.finditer(page):
            if time.monotonic() > walker.deadline:
                break
            attrs, body = m.group(1).lower(), m.group(2)
            if not body.strip():
                continue
            if "__next_data__" in attrs:
                try:
                    walker.walk(json.loads(body), "__NEXT_DATA__ (Next.js page data)")
                except (ValueError, RecursionError):
                    pass
            elif "ld+json" in attrs:
                try:
                    walker.walk(json.loads(body), "JSON-LD structured data")
                except (ValueError, RecursionError):
                    pass
            elif "application/json" in attrs:
                try:
                    walker.walk(json.loads(body), "JSON script")
                except (ValueError, RecursionError):
                    _scan_script(body, "JSON script", walker)
            elif "self.__next_f" in body:
                next_f += [json.loads(s) for s in _NEXT_F_RE.findall(body) if len(s) < MAX_SCRIPT_CHARS]
            elif "src=" not in attrs or len(body) > 200:
                _scan_script(body, "page script", walker)
        if next_f:
            _scan_script("".join(next_f), "Next.js streamed data", walker)
        for m in _ATTR_JSON_RE.finditer(page):
            if time.monotonic() > walker.deadline:
                break
            try:
                walker.walk(json.loads(html_lib.unescape(m.group(2))), "data attribute")
            except (ValueError, RecursionError):
                pass
        tables = walker.tables + _html_tables(page)
        links = _links(page, page_url)
        for link in walker.links:
            if link not in links and len(links) < MAX_LINKS:
                links.append(link)
    except Exception:  # noqa: BLE001 - a page we cannot read gives nothing
        return _dedupe(walker.tables), []
    return _dedupe(tables), links


def _hits(t: Table, words: list[str]) -> int:
    text = " ".join([*t.names, *t.header, *(c for r in t.rows[-SHOW_ROWS:] for c in r)]).lower()
    return sum(1 for w in words if w and len(w) > 3 and w.lower() in text)


def _recent(t: Table, days: int = 120) -> bool:
    """A dated table whose latest reading (rows after today aside) is within `days` of today."""
    if not t.dated:
        return False
    today = datetime.now(timezone.utc)
    past = [r[0] for r in t.rows if r[0] <= today.strftime("%Y-%m-%d")]
    if not past:
        return False
    try:
        return (today - datetime.strptime(past[-1][:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)).days <= days
    except ValueError:
        return False


def _score(t: Table, words: list[str]) -> float:
    return (3 * _hits(t, words) + 2 * t.dated + 3 * _recent(t) + math.log(len(t.rows))
            - (2 if t.source.startswith("<table>") else 0) - (2 if t.future > len(t.rows) / 2 else 0))


def _worth_showing(t: Table, words: list[str] | None) -> bool:
    """With the question's words: a recent dated series, or a table naming one of them. Without: any table."""
    if words is None:
        return True
    return _recent(t) or _hits(t, words) > 0


def render_table(t: Table, show: int = SHOW_ROWS) -> str:
    label = t.source + (f", series {' / '.join(t.names[-2:])}" if t.names else "")
    span = f", {t.rows[0][0]} to {t.rows[-1][0]}" if t.dated else ""
    lines = [f"- {label}: {len(t.rows)} rows{span}. Columns: {', '.join(t.header)}."]
    if t.future:
        lines.append(f"  {t.future} row(s) dated after today: likely the source's own projection, not readings.")
    lines.append(f"  {'Latest' if t.dated else 'Last'} {min(show, len(t.rows))} rows:")
    lines += ["  " + ", ".join(r) for r in t.rows[-show:]]
    return "\n".join(lines)


def summary(page: str, page_url: str = "", words: list[str] | None = None, limit: int = MAX_CHARS) -> str:
    """
    Text block on the data found in the page's code, for a forecaster to
    read: the best tables (latest rows) and the data links. "" when nothing.
    """
    tables, links = extract(page, page_url)
    return render(tables, links, embeds(page) if isinstance(page, str) else [], words, limit)


def render(tables: list[Table], links: list[str], found_embeds: list[str], words: list[str] | None = None,
           limit: int = MAX_CHARS) -> str:
    """
    summary()'s text from extract()'s and embeds()' results. Given the
    question's words, only recent dated series and tables that name one of
    them are shown (a page's code also holds menus, schedules and trending
    lists); with words=None every table qualifies, best first.
    """
    shown = [t for t in tables if _worth_showing(t, words)]
    if not shown and not links and not found_embeds:
        return ""
    ranked = sorted(shown, key=lambda t: -_score(t, words or []))
    parts = []
    if ranked:
        parts.append(f"Data found in the page's code (not in its visible text), {len(ranked)} table(s):")
        for t in ranked[:MAX_TABLES]:
            parts.append(render_table(t))
    if links:
        parts.append("Data files and APIs linked from the page: " + " ; ".join(links))
    if found_embeds:
        parts.append("Charts embedded with " + ", ".join(found_embeds) +
                     " (their numbers are not in this page's code).")
    text = "\n".join(parts)
    return text if len(text) <= limit else text[: limit - 20] + "\n[... cut]"
