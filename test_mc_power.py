"""
mc_power_1.5 and mc_power_0.8 shadows (variants.powered / mc_powered): sharpen
or flatten multiple choice, keep the order, sum to one, and are registered for
the multiple choice group only, judged from 2026-12-12 and 2026-12-28. Also
mc_flat_names_0.8 (names only) and release_narrow_0.7 (which questions it takes).

Run: uv run python test_mc_power.py
"""
import asyncio
import math
import os
import types

os.environ.setdefault("METACULUS_TOKEN", "offline")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import variants as vs  # noqa: E402


def check(cond, what):
    if not cond:
        raise SystemExit(f"FAIL: {what}")
    print(f"ok: {what}")


p = [0.5, 0.3, 0.15, 0.05]
q = vs.powered(p, 1.5)
check(math.isclose(sum(q), 1.0, abs_tol=1e-12), "sums to one")
check(q[0] > p[0] and q[-1] < p[-1], "favorite up, long shot down")
check(sorted(range(4), key=lambda i: -q[i]) == [0, 1, 2, 3], "order kept")
flat = vs.powered(p, 0.8)
check(math.isclose(sum(flat), 1.0, abs_tol=1e-12) and flat[0] < p[0] and flat[-1] > p[-1], "0.8: favorite down, long shot up")
check(vs.powered(p, 1.0) == [x / sum(p) for x in p], "k = 1 changes nothing")
check(vs.powered([0.25] * 4, 1.5) == [0.25] * 4, "uniform stays uniform")
check(vs.powered([0.0, 0.0], 1.5) == [0.0, 0.0], "all zero returned as is")

v = vs.BY_NAME["mc_power_1.5"]
check(v.groups == ("multiple_choice",) and v.cost == "free" and v.clean_since == "2026-12-12", "registered")
check(v.mechanism_in("multiple_choice") == vs.MC_POOL, "mechanism is the multiple choice pool")
w = vs.BY_NAME["mc_power_0.8"]
check((w.groups, w.cost, w.clean_since, w.mechanism) == (v.groups, "free", "2026-12-28", v.mechanism), "0.8 registered beside it")


async def fake_today(case):
    return [0.6, 0.4]


names, ranges = ["Oscar", "Ana", "Other"], ["Less than 10", "10 to 20", "More than 20"]
check([vs.in_ranges(o) for o in (names, ranges, ["Claude", "Grok 4.8", "GPT-6.3", "None"])] == [False, True, False],
      "names and ranges told apart")
check([vs.is_release(t) for t in ("What will be the December 2026 year-on-year change in the Tokyo 23-ward CPI?",
                                  "UK GDP growth in October", "What will the TGA balance be?", "How many Falcon launches?")]
      == [True, True, False, False], "official releases told apart")
orig = vs.today
vs.today = fake_today
try:
    out = asyncio.run(v.build(types.SimpleNamespace(group="multiple_choice")))
    flat = [asyncio.run(vs.BY_NAME["mc_flat_names_0.8"].build(types.SimpleNamespace(
        group="multiple_choice", row={"post_json": {"question": {"options": o}}}))) for o in (names[:2], ranges[:2])]
finally:
    vs.today = orig
check(flat == [vs.powered([0.6, 0.4], 0.8), [0.6, 0.4]], "flat on names only")
expected = [0.6 ** 1.5 / (0.6 ** 1.5 + 0.4 ** 1.5), 0.4 ** 1.5 / (0.6 ** 1.5 + 0.4 ** 1.5)]
check(all(math.isclose(a, b) for a, b in zip(out, expected)), "build powers today's forecast")
print("all passed")
