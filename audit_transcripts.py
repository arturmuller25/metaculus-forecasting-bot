"""
Free audit of the agent's transcripts: where it read a number and did not use it.

Reads the per-call transcripts kept by CC_EVENTS_DIR (Claude Code stream-json,
one .jsonl per call) and AGENT_EVENTS_DIR (API agent, one .json per call) and,
with no model call, lists for each call:

1. numbers in tool results (3 or more significant digits, or percentages) that
   do not appear in the answer, the lines they came from, and the share of
   such numbers left out;
2. "a x b = c" or "a / b = c" written in the answer whose arithmetic is more
   than 2% off;
3. base rates written as "N of D" or "N out of D" with D below 5.

The aim is a diagnosis (where the agent loses the number), not a score.

    uv run python audit_transcripts.py logs/cc_events logs/agent_events [--out audit.md] [--lines 8]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Iterable

NUM_RE = re.compile(r"(?<![\w.])[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|(?<![\w.])[-+]?\d+(?:\.\d+)?%?")
ARITH_RE = re.compile(
    r"(?P<a>\d[\d,]*(?:\.\d+)?)\s*(?P<op>[x×*/÷])\s*(?P<b>\d[\d,]*(?:\.\d+)?)\s*(?:=|≈|~=|is about|is)\s*(?P<c>\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE)
URL_RE = re.compile(r"\b(?:https?://|www\.)\S+|\bHTTP \d{3}\b", re.IGNORECASE)
RATE_RE = re.compile(r"\b(?P<n>\d+)\s+(?:of|out of)\s+(?:the\s+)?(?:last\s+)?(?P<d>\d+)\b", re.IGNORECASE)


def _plain(token: str) -> str:
    return token.replace(",", "").lstrip("+")


def _significant(token: str) -> bool:
    """3 or more significant digits, or a percentage; years and bare small counts are noise."""
    t = _plain(token)
    if t.endswith("%"):
        return True
    digits = t.lstrip("-").replace(".", "").lstrip("0")
    if len(digits) < 3:
        return False
    if re.fullmatch(r"(19|20)\d\d", t):  # a year
        return False
    return True


def _forms(token: str) -> set[str]:
    """The ways the same number may be written in the answer."""
    t = _plain(token).rstrip("%").lstrip("-")
    out = {t}
    try:
        v = float(t)
    except ValueError:
        return out
    for nd in (0, 1, 2, 3):
        s = f"{v:.{nd}f}"
        out.add(s)
        out.add(f"{v:,.{nd}f}")
    if "." in t:
        out.add(t.rstrip("0").rstrip("."))
    # A rounding down to one significant digit ("2.2" as "2") matches too much.
    return {f for f in out if f and (f == t or len(f.replace(",", "").replace(".", "").lstrip("0")) >= 2)}


def _answer_numbers(answer: str) -> set[str]:
    nums = set()
    for m in NUM_RE.finditer(answer):
        t = _plain(m.group()).rstrip("%").lstrip("-")
        nums.add(t)
        if "." in t:
            nums.add(t.rstrip("0").rstrip("."))
    return nums


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_text_of(c) for c in content)
    if isinstance(content, dict):
        parts = []
        for k in ("text", "data", "stdout", "stderr", "content", "source", "title"):
            if k in content:
                parts.append(_text_of(content[k]))
        return "\n".join(p for p in parts if p)
    return ""


def read_cc(path: str) -> tuple[str, str, list[str]]:
    """(question, answer, tool result texts) of a Claude Code stream-json transcript."""
    question, answer, results = "", "", []
    texts: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = e.get("type")
            if kind == "user":
                for c in (e.get("message") or {}).get("content") or []:
                    if isinstance(c, dict) and c.get("type") == "tool_result" and not c.get("is_error"):
                        results.append(_text_of(c.get("content")))
            elif kind == "assistant":
                for c in (e.get("message") or {}).get("content") or []:
                    if isinstance(c, dict) and c.get("type") == "text":
                        texts.append(c.get("text") or "")
            elif kind == "result":
                answer = e.get("result") or ""
    return question, answer or (texts[-1] if texts else ""), results


def read_api(path: str) -> tuple[str, str, list[str]]:
    """(question, answer, tool result texts) of an AGENT_EVENTS_DIR transcript."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        data = json.load(fh)
    blocks = data.get("blocks") or []
    results, last_tool, texts = [], -1, []
    for i, b in enumerate(blocks):
        t = b.get("type", "")
        if t.endswith("_tool_result"):
            last_tool = i
            results.append(_text_of(b.get("content")))
        elif t in ("server_tool_use", "tool_use"):
            last_tool = i
    for b in blocks[last_tool + 1:]:
        if b.get("type") == "text":
            texts.append(b.get("text") or "")
    answer = "\n".join(texts) or "\n".join(b.get("text") or "" for b in blocks if b.get("type") == "text")
    return data.get("question") or "", answer, results


def unused_numbers(results: Iterable[str], answer: str) -> tuple[int, int, list[str]]:
    """(significant numbers read, how many not in the answer, lines with the missing ones)."""
    in_answer = _answer_numbers(answer)
    seen: set[str] = set()
    missing_lines: list[str] = []
    total = missing = 0
    for text in results:
        for line in text.splitlines():
            line_missing = []
            for m in NUM_RE.finditer(URL_RE.sub(" ", line)):
                tok = m.group()
                if not _significant(tok):
                    continue
                key = _plain(tok)
                if key in seen:
                    continue
                seen.add(key)
                total += 1
                if not (_forms(tok) & in_answer):
                    missing += 1
                    line_missing.append(tok)
            if line_missing:
                missing_lines.append(f"{', '.join(line_missing)} :: {line.strip()[:220]}")
    return total, missing, missing_lines


def bad_arithmetic(answer: str) -> list[str]:
    out = []
    for m in ARITH_RE.finditer(answer):
        try:
            a, b, c = (float(m.group(k).replace(",", "")) for k in ("a", "b", "c"))
        except ValueError:
            continue
        op = m.group("op")
        if op in "/÷":
            if b == 0:
                continue
            want = a / b
        else:
            want = a * b
        if want == 0:
            continue
        if abs(c - want) / abs(want) > 0.02 and abs(c * 100 - want) / abs(want) > 0.02 and abs(c - want * 100) / abs(want * 100) > 0.02:
            out.append(f"{m.group()} (computes to {want:.4g})")
    return out


def thin_rates(answer: str) -> list[str]:
    out = []
    for m in RATE_RE.finditer(answer):
        n, d = int(m.group("n")), int(m.group("d"))
        if 0 < d < 5 and n <= d:
            start = max(0, m.start() - 60)
            out.append(answer[start:m.end() + 40].replace("\n", " ").strip())
    return out


def audit(paths: list[str], lines: int) -> tuple[str, dict]:
    rows, details = [], []
    totals = {"calls": 0, "read": 0, "missing": 0, "arith": 0, "thin": 0, "no_answer": 0}
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += [os.path.join(p, f) for f in sorted(os.listdir(p)) if f.endswith((".json", ".jsonl"))]
        elif os.path.isfile(p):
            files.append(p)
    for f in files:
        try:
            question, answer, results = (read_api if f.endswith(".json") else read_cc)(f)
        except (OSError, json.JSONDecodeError) as exc:
            details.append(f"### {os.path.basename(f)}\n\nUnreadable: {exc}\n")
            continue
        totals["calls"] += 1
        if not answer.strip():
            totals["no_answer"] += 1
        read, missing, miss_lines = unused_numbers(results, answer)
        arith, thin = bad_arithmetic(answer), thin_rates(answer)
        totals["read"] += read
        totals["missing"] += missing
        totals["arith"] += len(arith)
        totals["thin"] += len(thin)
        share = f"{missing / read:.0%}" if read else "-"
        name = os.path.basename(f)
        rows.append(f"| {name} | {len(results)} | {read} | {missing} ({share}) | {len(arith)} | {len(thin)} |")
        block = [f"### {name}", ""]
        if question:
            block += [f"Question: {question[:200]}", ""]
        if miss_lines:
            block.append(f"Numbers read and not in the answer (first {lines}):")
            block += [f"- {ln}" for ln in miss_lines[:lines]]
        if arith:
            block.append("Arithmetic off by more than 2%:")
            block += [f"- {a}" for a in arith]
        if thin:
            block.append("Base rates with a denominator below 5:")
            block += [f"- {t}" for t in thin]
        if len(block) > 2:
            details.append("\n".join(block) + "\n")
    share = f"{totals['missing'] / totals['read']:.0%}" if totals["read"] else "-"
    head = [
        "# Agent transcript audit",
        "",
        f"Calls {totals['calls']} (no answer: {totals['no_answer']}); significant numbers read {totals['read']}, "
        f"not in the answer {totals['missing']} ({share}); arithmetic off {totals['arith']}; thin base rates {totals['thin']}.",
        "",
        "| Transcript | Tool results | Numbers read | Not in answer | Arithmetic off | Thin rates |",
        "|---|---|---|---|---|---|",
    ]
    return "\n".join(head + rows) + "\n\n" + "\n".join(details), totals


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").strip().split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="transcript folders or files")
    ap.add_argument("--out", help="write the report here (default: print)")
    ap.add_argument("--lines", type=int, default=8, help="missing-number lines shown per call")
    args = ap.parse_args()
    report, totals = audit(args.paths, args.lines)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(report)
        print(f"{totals['calls']} call(s) audited, report in {args.out}")
    else:
        sys.stdout.buffer.write(report.encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
