"""
Text of a downloaded page or file, in the encoding it really uses.

Many statistics offices (Japan's Statistics Bureau, its agriculture ministry)
send "Content-Type: text/html" with no charset and declare it only inside the
page. The requests library then assumes ISO-8859-1, and the page reaches the
forecasters as unreadable characters. Order used here: byte order mark, the
charset of the HTTP header, UTF-8 when the bytes hold valid UTF-8 beyond plain
ASCII (text in another encoding almost never does), the charset declared in
the first bytes of the page, and Windows-1252 as the last resort.
"""

from __future__ import annotations

import codecs
import re

HEAD = 4096  # bytes searched for a declaration inside the page

_HEADER = re.compile(r"charset\s*=\s*[\"']?([A-Za-z0-9._:-]+)", re.IGNORECASE)
# Every repetition is bounded: on a page written to be slow, open ones backtrack
# for many seconds and hold the whole process.
_INSIDE = re.compile(
    rb"<meta[^>]{0,300}?charset\s{0,9}=[\s\"']{0,9}([A-Za-z0-9._:-]{1,40})"
    rb"|<\?xml[^>]{0,200}?encoding\s{0,9}=[\s\"']{0,9}([A-Za-z0-9._:-]{1,40})",
    re.IGNORECASE,
)
_BOMS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)
# Names pages use for a wider set than Python's codec of the same name covers.
_WIDER = {
    "shift_jis": "cp932", "shift-jis": "cp932", "sjis": "cp932", "x-sjis": "cp932", "windows-31j": "cp932",
    "gb2312": "gb18030", "gbk": "gb18030", "x-gbk": "gb18030",
    "euc-kr": "cp949", "ks_c_5601-1987": "cp949",
    "iso-8859-1": "cp1252", "latin1": "cp1252", "latin-1": "cp1252", "us-ascii": "cp1252", "ascii": "cp1252",
    "utf8": "utf-8",
}


def _codec(name: str) -> str | None:
    """The Python codec for a charset name, or None when it does not exist or does not decode text (hex, undefined)."""
    name = name.strip().lower()
    name = _WIDER.get(name, name)
    try:
        b"\xe9a".decode(name, errors="replace")
        return codecs.lookup(name).name
    except (LookupError, UnicodeError, ValueError):
        return None


def _is_utf8(body: bytes) -> bool:
    """Valid UTF-8, allowing a last character cut by a truncated download."""
    try:
        codecs.getincrementaldecoder("utf-8")().decode(body)
        return True
    except UnicodeDecodeError:
        return False


def encoding_of(content_type: str, body: bytes) -> str:
    for mark, name in _BOMS:
        if body.startswith(mark):
            return name
    declared = _HEADER.search(content_type or "")
    if declared and (codec := _codec(declared.group(1))):
        return codec
    if not body.isascii() and _is_utf8(body):
        return "utf-8"
    inside = _INSIDE.search(body[:HEAD])
    if inside:
        codec = _codec((inside.group(1) or inside.group(2)).decode("ascii"))
        # A page that can be read byte by byte as ASCII is not UTF-16, whatever it says.
        if codec and codec.startswith("utf-16"):
            codec = "utf-8"
        if codec:
            return codec
    return "utf-8" if body.isascii() else "cp1252"


def decode(content_type: str, body: bytes) -> str:
    return body.decode(encoding_of(content_type, body), errors="replace")
