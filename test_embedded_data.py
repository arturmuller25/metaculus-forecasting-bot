"""
embedded_data: the data a page carries in its code. Offline, on small pages
written here in the shapes seen on tracker sites.
"""

import json
import sys
import time

import embedded_data as ed

DAYS = [f"2026-{m:02d}-{d:02d}" for m in (9, 10) for d in range(1, 29)]  # 56 dates


def page(body: str) -> str:
    return f"<html><head><title>T</title></head><body><p>Chart below.</p>{body}</body></html>"


def test_next_data_records():
    data = {"props": {"pageProps": {"chart": {"name": "Weekly cases",
            "points": [{"date": d, "cases": i * 10, "note": "x"} for i, d in enumerate(DAYS)]}}}}
    tables, _ = ed.extract(page(f'<script id="__NEXT_DATA__" type="application/json">{json.dumps(data)}</script>'))
    assert len(tables) == 1
    t = tables[0]
    assert t.dated and t.header[:2] == ["date", "cases"] and t.rows[-1][:2] == ["2026-10-28", "550"]
    assert "Weekly cases" in t.names and t.source.startswith("__NEXT_DATA__")


def test_highcharts_with_date_utc_and_series_name():
    pts = ",".join(f"[Date.UTC(2026, 8, {d}), {d * 1.5}]" for d in range(1, 21))
    js = f"Highcharts.chart('c', {{title: {{text: 'x'}}, series: [{{name: 'Approval', data: [{pts}]}}]}});"
    tables, _ = ed.extract(page(f"<script>{js}</script>"))
    assert len(tables) == 1
    t = tables[0]
    # Date.UTC months count from 0: month 8 is September.
    assert t.dated and t.rows[0][0] == "2026-09-01" and t.rows[-1] == ["2026-09-20", "30"]
    assert t.names == ["Approval"]


def test_categories_paired_with_plain_numbers():
    cats = json.dumps([f"W{i}" for i in range(12)])
    vals = json.dumps([100 + i * i for i in range(12)])
    js = f"var opts = {{xAxis: {{categories: {cats}}}, series: [{{name: 'Arrivals', data: {vals}}}]}};"
    tables, _ = ed.extract(page(f"<script>{js}</script>"))
    assert len(tables) == 1 and tables[0].rows[-1] == ["W11", "221"] and tables[0].names == ["Arrivals"]


def test_epoch_ms_pairs_and_future_rows():
    now = int(time.time() * 1000)
    pts = [[now + (i - 15) * 86_400_000, i * i] for i in range(20)]  # 4 dated after today
    tables, _ = ed.extract(page(f"<script>window.__DATA__ = {json.dumps({'series': pts})};</script>"))
    assert len(tables) == 1 and tables[0].dated and tables[0].future == 4
    text = ed.render_table(tables[0])
    assert "4 row(s) dated after today" in text


def test_parallel_lists():
    obj = {"dates": DAYS[:15], "values": [str(i * i) for i in range(15)], "other": [i * 3 for i in range(15)]}
    tables, _ = ed.extract(page(f"<div data-chart='{json.dumps(obj)}'></div>"))
    assert len(tables) == 1 and tables[0].header == ["dates", "values", "other"] and tables[0].source == "data attribute"


def test_next_f_stream():
    payload = '5:' + json.dumps({"series": [{"period": d, "value": i * i} for i, d in enumerate(DAYS[:12])]})
    push = json.dumps(payload)
    tables, _ = ed.extract(page(f"<script>self.__next_f.push([1,{push}])</script>"))
    assert len(tables) == 1 and tables[0].source == "Next.js streamed data" and tables[0].rows[-1] == ["2026-09-12", "121"]


def test_json_parse_string():
    rows = json.dumps([{"day": d, "n": i * i} for i, d in enumerate(DAYS[:30:3])])
    js = "const d = JSON.parse('" + rows.replace("'", "\\'") + "');"
    tables, _ = ed.extract(page(f"<script>{js}</script>"))
    assert tables and tables[0].source == "page script, JSON.parse"


def test_html_table_and_short_tables():
    rows = "".join(f"<tr><td>{d}</td><td>{i},000</td></tr>" for i, d in enumerate(DAYS[:12]))
    short = "".join(f"<tr><td>a{i}</td><td>{i}</td></tr>" for i in range(5))
    html = page(f"<table><caption>Daily</caption><tr><th>Day</th><th>Count</th></tr>{rows}</table>"
                f"<table>{short}</table>")
    tables, _ = ed.extract(html)
    assert len(tables) == 1 and tables[0].header == ["Day", "Count"] and tables[0].rows[-1] == ["2026-09-12", "11,000"]
    assert tables[0].source == "<table> 1 (Daily)"


def test_links_and_datawrapper():
    html = page(
        '<a href="/files/data.csv">CSV</a> <a href="https://x.org/api/v1/series?id=3">API</a>'
        '<iframe src="https://datawrapper.dwcdn.net/AbC12/7/"></iframe>'
        '<a href="/about">About</a><script src="/app.js"></script>'
        '<a href="https://www.metaculus.com/api/posts/1.json">no</a>'
    )
    _, links = ed.extract(html, "https://site.org/page")
    assert links[0] == "https://static.dwcdn.net/data/AbC12.csv"
    assert "https://site.org/files/data.csv" in links and "https://x.org/api/v1/series?id=3" in links
    assert not any("metaculus" in x or "app.js" in x or "about" in x for x in links)


def test_summary_and_nothing():
    assert ed.summary(page("<p>Just text.</p>")) == ""
    assert ed.summary("not html at all") == ""
    data = {"rows": [{"date": d, "v": i * 2} for i, d in enumerate(DAYS)]}
    text = ed.summary(page(f'<script type="application/json">{json.dumps(data)}</script>'
                           '<iframe src="https://public.flourish.studio/visualisation/1/"></iframe>'),
                      words=["cases"])
    assert text.startswith("Data found in the page's code") and "56 rows, 2026-09-01 to 2026-10-28" in text
    assert "Latest 15 rows" in text and "2026-10-28, 110" in text and "Flourish" in text


def test_bad_input_never_raises():
    for bad in [None, "", "<script>{{{{[[[[</script>", "<script id=__NEXT_DATA__>{bad json</script>",
                "<" + "[" * 5000, page("<script>" + "[1," * 3000 + "</script>")]:
        ed.extract(bad)
        ed.summary(bad)


def test_noise_is_not_data():
    # Next.js streaming references, a JSON-LD list of positions, rows keyed by ids only.
    rsc = [["$", f"$L{i:x}", i] for i in range(16)]
    ld = {"@type": "ItemList", "itemListElement": [{"@type": "ListItem", "position": i + 1} for i in range(12)]}
    ids = [{"id": 1000 + i * 7, "symbol": f"S{i}", "priceHint": 2} for i in range(20)]
    html = page(f"<script>var a = {json.dumps(rsc)};</script>"
                f'<script type="application/ld+json">{json.dumps(ld)}</script>'
                f'<script type="application/json">{json.dumps({"quotes": ids})}</script>')
    assert ed.extract(html)[0] == []


def test_other_date_formats():
    rows = [[f"{m}/{d}/2026", 30 + (d * m) % 7] for m in (10, 11) for d in range(1, 9)]
    months = [{"label": f"{mon} 2026", "flow": v} for mon, v in zip(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov"], [5, -2, 7, 1, 9, 3, -4, 6, 2, 8, 4])]
    tables, _ = ed.extract(page(f"<script>var x = {json.dumps({'a': rows, 'b': months})};</script>"))
    by = {t.header[0]: t for t in tables}
    assert by["col1"].dated and by["col1"].rows[-1][0] == "2026-11-08"
    assert by["label"].dated and by["label"].rows[-1] == ["2026-11-01", "4"]


def test_words_choose_what_is_shown():
    old = {"old": [{"date": f"2019-01-{d:02d}", "v": d * d} for d in range(1, 15)]}
    named = {"ports": [{"port": f"Port {c}", "calls": 3 * i * i} for i, c in enumerate("ABCDEFGHIJKL")]}
    html = page(f'<script type="application/json">{json.dumps({**old, **named})}</script>')
    assert ed.summary(html, words=["nothing"]) == ""  # an old series and a table naming no word of the question
    assert "calls" in ed.summary(html, words=["port"])
    assert "2019-01-14" in ed.summary(html)  # words=None (fetch_raw): every table


def test_time_budget():
    # A big script with many parse starts stays within the budget.
    js = "var a = " + "{x: [1, 2, 3], y: 'z'}, " * 40000
    start = time.monotonic()
    ed.extract(page(f"<script>{js}</script>"))
    assert time.monotonic() - start < ed.TIME_BUDGET_S + 2


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, f in tests:
        f()
        print(f"ok {name}")
    print(f"{len(tests)} tests passed")
