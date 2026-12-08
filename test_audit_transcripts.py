"""
Offline checks of audit_transcripts.py on two made-up transcripts, one per
format (Claude Code stream-json and AGENT_EVENTS_DIR). No model call.

    uv run python test_audit_transcripts.py
"""
import json
import os
import shutil
import sys
import tempfile

import audit_transcripts as at

WORK = tempfile.mkdtemp(prefix="audit_tr_")
failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f": {detail}"))
    failures += 0 if ok else 1


PAGE = ("Turkey poults hatched in October 2026 totaled 22.4 million, down 2 percent.\n"
        "Eggs in incubators: 26,695 thousand, up 2.2% from 26,122.\n"
        "See https://example.org/report_795858.pdf for details, HTTP 404 elsewhere.")
ANSWER = ("Eggs in incubators were 26,695 thousand. 3 x 120 = 360 and 10 / 4 = 3.1. "
          "It happened in 2 of 3 past years. Median 21,500.")

cc = os.path.join(WORK, "cc.jsonl")
with open(cc, "w", encoding="utf-8") as fh:
    for e in (
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "t1", "name": "WebFetch"}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": PAGE}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t2", "is_error": True,
                                                  "content": "error 99999"}]}},
        {"type": "result", "result": ANSWER},
    ):
        fh.write(json.dumps(e) + "\n")

api = os.path.join(WORK, "api.json")
with open(api, "w", encoding="utf-8") as fh:
    json.dump({"question": "How many poults?", "blocks": [
        {"type": "server_tool_use", "id": "f1", "name": "web_fetch", "input": {"url": "https://example.org"}},
        {"type": "web_fetch_tool_result", "tool_use_id": "f1", "content": {
            "type": "web_fetch_result", "content": {"type": "document", "source": {"type": "text", "data": PAGE}}}},
        {"type": "text", "text": ANSWER},
    ]}, fh)

for name, reader, path in (("cc", at.read_cc, cc), ("api", at.read_api, api)):
    q, answer, results = reader(path)
    check(f"{name} 1. answer read", answer == ANSWER, answer)
    check(f"{name} 2. one tool result, errors left out", len(results) == 1 and "22.4 million" in results[0], results)
    read, missing, lines = at.unused_numbers(results, answer)
    joined = " ".join(lines)
    check(f"{name} 3. 22.4 and 26,122 and 2.2% flagged", all(t in joined for t in ("22.4", "26,122", "2.2%")), lines)
    check(f"{name} 4. 26,695 used, not flagged", "26,695 " not in joined.split("::")[0] and not any(
        ln.startswith("26,695") for ln in lines), lines)
    check(f"{name} 5. URL digits, HTTP codes and years left out",
          not any(t in joined.split("::")[0] for t in ("795858", "404", "2026")), lines)
    check(f"{name} 6. counts", (read, missing) == (4, 3), (read, missing))

arith = at.bad_arithmetic(ANSWER)
check("7. 10 / 4 = 3.1 flagged, 3 x 120 = 360 not", len(arith) == 1 and arith[0].startswith("10 / 4"), arith)
thin = at.thin_rates(ANSWER)
check("8. 2 of 3 flagged", len(thin) == 1 and "2 of 3" in thin[0], thin)
check("9. 1 of 12 not flagged", at.thin_rates("1 of 12 months") == [])

o = at.number_origins([PAGE], ANSWER)
check("11. origins: 26,695 from tools; 120, 360, 21,500 with no origin",
      (o["stated"], o["from_tools"], o["not_from_tools"], o["unlabelled"]) == (4, 1, 3, 3), o)
LABELLED = ("Eggs rose to 26,695 thousand.\n"
            "According to the USDA report, placements were 21,284 thousand.\n"
            "I estimate a further 1,250 thousand in December.\n"
            "Hatch is near 30,500 now.\n"
            "Percentile 10: 18,000\nPercentile 50: 21,500\nProbability: 35%")
o = at.number_origins([PAGE], LABELLED)
check("12. source word, estimate word, no label; answer block left out",
      (o["stated"], o["from_tools"], o["labelled_source"], o["labelled_estimate"], o["unlabelled"]) == (4, 1, 1, 1, 1)
      and o["unlabelled_lines"] and o["unlabelled_lines"][0].startswith("30,500"), o)

NOISY = ('  File "/usr/lib/python3.11/asyncio/runners.py", line 190, in run\n'
         "meta-og:image:width: 1200\n"
         "See [814] and [12](https://x.org/a) and devex.com/news/the-race-100144) and id KX-26JUL-27JAN01.\n"
         "Odds: Bruno 40.1%, a fall of -3.2% and 2,345 votes.")
read, missing, lines_ = at.unused_numbers([NOISY], "Nothing here.")
joined = " ".join(lines_)
check("13. noise left out (traceback, meta, citations, cut URL, slug ids)",
      not any(t in joined.split("::")[0] for t in ("190", "1200", "814", "100144", "27")), lines_)
check("14. real numbers kept, a negative one too", all(t in joined for t in ("40.1%", "-3.2%", "2,345")), lines_)

check("15. a term of a sum is not checked alone", at.bad_arithmetic("That gives 0.75 × 0.70 + 0.25 × 0.35 ≈ 61%.") == [])
check("16. a wrong product still flagged", len(at.bad_arithmetic("So 0.25 × 0.35 ≈ 0.61 here.")) == 1)
o = at.number_origins([], "See gov.cn/page/202609/1371459.\nI put an extension at about 70%.\nWithout it, 35%.")
check("17. cut URL of any domain left out; 'I put' marks an estimate",
      (o["stated"], o["labelled_estimate"], o["unlabelled"]) == (2, 1, 1), o)

report, totals = at.audit([WORK], 8)
check("10. both formats audited from a folder", totals["calls"] == 2 and "api.json" in report and "cc.jsonl" in report,
      totals)

shutil.rmtree(WORK, ignore_errors=True)
print(f"{failures} failure(s)")
sys.exit(1 if failures else 0)
