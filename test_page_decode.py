"""
page_decode, and the two repairs of resolution_fetch that came with it (the
FRED series file, the plain request after a dropped connection). Offline.
"""

import sys
import threading
import time

import requests
from urllib3.exceptions import ReadTimeoutError

import page_decode as pd
import resolution_fetch as rf

JAPANESE = "\u6d88\u8cbb\u8005\u7269\u4fa1\u6307\u6570 \u6771\u4eac\u90fd\u533a\u90e8 103.4"


def html(charset_tag: str, text: str = JAPANESE) -> str:
    return f"<!DOCTYPE html><html><head>{charset_tag}<title>T</title></head><body><p>{text}</p></body></html>"


def test_shift_jis_declared_only_in_the_page():
    body = html('<meta charset="Shift_JIS">').encode("cp932")
    assert JAPANESE in pd.decode("text/html", body)


def test_old_style_meta_and_euc_jp():
    tag = '<meta http-equiv="Content-Type" content="text/html; charset=EUC-JP">'
    assert JAPANESE in pd.decode("text/html", html(tag).encode("euc_jp"))


def test_utf8_declared_in_the_page_or_nowhere():
    assert JAPANESE in pd.decode("text/html", html('<meta charset="utf-8">').encode("utf-8"))
    assert JAPANESE in pd.decode("text/html", html("").encode("utf-8"))
    assert JAPANESE in pd.decode("", html("").encode("utf-8"))


def test_header_wins_over_the_page():
    body = html('<meta charset="Shift_JIS">').encode("utf-8")
    assert JAPANESE in pd.decode("text/html; charset=UTF-8", body)


def test_byte_order_mark_is_dropped():
    text = pd.decode("text/csv", b"\xef\xbb\xbfdate,value\n2026-12-29,5.07\n")
    assert text.startswith("date,value")


def test_unknown_or_wrong_names_fall_back():
    body = html('<meta charset="no-such-charset">').encode("utf-8")
    assert JAPANESE in pd.decode("text/html; charset=also-unknown", body)
    assert JAPANESE in pd.decode("text/html", html('<meta charset="utf-16">').encode("utf-8"))


def test_names_that_do_not_decode_text_fall_back():
    for name in ("undefined", "hex", "base64", "idna", "punycode"):
        body = html(f'<meta charset="{name}">', "S\u00e3o Paulo").encode("cp1252")
        assert "S\u00e3o Paulo" in pd.decode("text/html", body), name
        assert "S\u00e3o Paulo" in pd.decode(f"text/html; charset={name}", body), name


def test_utf8_under_a_wrong_declaration():
    assert JAPANESE in pd.decode("text/html", html('<!-- <meta charset="windows-1252"> -->').encode("utf-8"))


def test_seven_bit_japanese_uses_the_declaration():
    assert JAPANESE in pd.decode("text/html", html('<meta charset="iso-2022-jp">').encode("iso2022_jp"))


def test_hostile_page_does_not_hold_the_process():
    for body in (b"<meta charset=" + b" " * 4000 + b"\xe9a", b"<meta " * 58 + b"charset=" + b" " * 3700 + b"\xe9a",
                 b"<?xml encoding=" + b" " * 4000 + b"\xe9a"):
        start = time.monotonic()
        assert pd.encoding_of("text/html", body) == "cp1252"
        assert time.monotonic() - start < 1


def test_western_page_without_any_declaration():
    body = "<html><body>S\u00e3o Paulo 12,5 \u20ac</body></html>".encode("cp1252")
    assert "S\u00e3o Paulo 12,5 \u20ac" in pd.decode("text/html", body)


def test_cut_download_is_still_utf8():
    body = ("a" * 100 + "\u6771").encode("utf-8")[:-1]
    assert pd.encoding_of("text/plain", body) == "utf-8"


class Reply:
    def __init__(self, body: bytes, ctype: str = "text/html", status: int = 200) -> None:
        self.body, self.status_code, self.headers = body, status, {"Content-Type": ctype}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_content(self, _size):
        yield self.body


def with_get(fake, run):
    real = requests.get
    requests.get = fake
    try:
        return run()
    finally:
        requests.get = real


FRED_CSV = b"observation_date,DGS10\n" + b"".join(
    f"2026-12-{d:02d},{5 + d / 100:.2f}\n".encode() for d in range(1, 30))


def test_fred_series_page_reads_the_official_file():
    seen = []

    def fake(url, headers=None, **kw):
        seen.append((url, headers["User-Agent"]))
        if "fredgraph.csv" in url:
            return Reply(FRED_CSV, "application/csv")
        return Reply(html("", "Market Yield on U.S. Treasury Securities at 10-Year " * 20).encode())

    how, text = with_get(fake, lambda: rf.fetch_one("https://fred.stlouisfed.org/series/DGS10", ["yield"]))
    assert how == "FRED series file", how
    assert "2026-12-29,5.29" in text and "Market Yield" in text
    assert seen[0][0].endswith("fredgraph.csv?id=DGS10")
    assert all("Mozilla" not in agent for _, agent in seen)


def test_fred_file_address_is_read_as_given():
    asked = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10&transformation=pc1&vintage_date=2026-12-01"
    seen = []

    def fake(url, headers=None, **kw):
        seen.append(url)
        return Reply(FRED_CSV.replace(b"DGS10", b"DGS10_PC1"), "application/csv")

    how, text = with_get(fake, lambda: rf.fetch_one(asked, []))
    assert how == "FRED series file" and seen[0] == asked, (how, seen)
    assert "DGS10_PC1" in text


def test_other_fred_pages_ask_as_a_plain_program():
    agents = []

    def fake(url, headers=None, **kw):
        agents.append(headers["User-Agent"])
        return Reply(html("", "A release page with a long text. " * 20).encode())

    with_get(fake, lambda: rf._download("https://fred.stlouisfed.org/releases/calendar"))
    with_get(fake, lambda: rf._download("https://notstlouisfed.org/x"))
    assert "Mozilla" not in agents[0] and "Mozilla" in agents[1], agents


def test_fred_series_ids():
    ids = {
        "https://fred.stlouisfed.org/series/BAMLH0A0HYM2": "BAMLH0A0HYM2",
        "https://fred.stlouisfed.org/series/DGS10#0": "DGS10",
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF": "DFF",
        "https://fred.stlouisfed.org/data/WCICL": "WCICL",
        "https://fred.stlouisfed.org/data/WCICL.txt": "WCICL",
        "https://fred.stlouisfed.org/graph/fredgraph.csv?mode=fred&id=T10Y2Y&cosd=2026-01-01": "T10Y2Y",
        "https://fred.stlouisfed.org/categories/115": None,
        "https://fred.stlouisfed.org/graph/?g=1abcD": None,
    }
    for url, want in ids.items():
        assert rf.fred_series(url) == want, url


def test_fred_down_falls_back_to_the_usual_readers():
    def fake(url, headers=None, **kw):
        if "fredgraph.csv" in url:
            return Reply(b"", status=503)
        return Reply(html("", "The page itself still answers with a long text. " * 20).encode())

    how, text = with_get(fake, lambda: rf.fetch_one("https://fred.stlouisfed.org/series/DGS10", []))
    assert how == "direct download" and "still answers" in text


def test_dropped_connection_is_tried_once_as_a_plain_program():
    agents = []

    def fake(url, headers=None, **kw):
        agents.append(headers["User-Agent"])
        if "Mozilla" in headers["User-Agent"]:
            raise requests.ConnectionError("dropped")
        return Reply(html("", "A page that answers a program that says what it is. " * 20).encode())

    how, text = with_get(fake, lambda: rf.fetch_one("https://example.org/data", []))
    assert how == "direct download" and "says what it is" in text
    assert len(agents) == 2 and "Mozilla" not in agents[1]


def test_silent_host_is_not_tried_twice():
    calls = []

    def fake(url, headers=None, **kw):
        calls.append(url)
        raise requests.ConnectTimeout("no answer")

    try:
        with_get(fake, lambda: rf._download("https://example.org/data"))
    except requests.ConnectTimeout:
        pass
    assert len(calls) == 1


def test_silence_in_the_middle_of_a_page_is_not_tried_twice():
    calls = []

    class Stalled(Reply):
        def iter_content(self, _size):
            yield b"<html>"
            raise requests.ConnectionError(ReadTimeoutError(None, None, "Read timed out."))

    def fake(url, headers=None, **kw):
        calls.append(url)
        return Stalled(b"")

    try:
        with_get(fake, lambda: rf._download("https://example.org/data"))
        raise AssertionError("no error")
    except requests.ConnectionError:
        pass
    assert len(calls) == 1


def test_two_downloads_together_load_the_module_once():
    import cc_code_tool as cc

    kept = sys.modules.pop("page_decode"), dict(cc._LOCAL)
    try:
        for _ in range(30):
            cc._LOCAL.clear()
            sys.modules.pop("page_decode", None)
            gate, out = threading.Barrier(4), []

            def work():
                gate.wait()
                try:
                    out.append(cc._decode("text/html", b"<p>ok</p>"))
                except Exception as exc:  # noqa: BLE001 - the test counts them
                    out.append(repr(exc))

            threads = [threading.Thread(target=work) for _ in range(4)]
            [t.start() for t in threads]
            [t.join() for t in threads]
            assert out == ["<p>ok</p>"] * 4, out
    finally:
        sys.modules["page_decode"] = kept[0]
        cc._LOCAL.clear()
        cc._LOCAL.update(kept[1])


def test_refusal_is_not_retried():
    calls = []

    def fake(url, headers=None, **kw):
        calls.append(url)
        return Reply(b"no", status=403)

    status, *_ = with_get(fake, lambda: rf._download("https://example.org/private"))
    assert status == 403 and len(calls) == 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, f in tests:
        f()
        print(f"ok {name}")
    print(f"{len(tests)} tests passed")
