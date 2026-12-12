"""
mc_power_1.5 shadow (variants.powered / mc_powered): sharpens multiple choice
toward the favorite, keeps the order, sums to one, and is registered for the
multiple choice group only, judged from 2026-12-12.

Run: uv run python test_mc_power.py
"""
import asyncio
import math
import os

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
check(vs.powered(p, 1.0) == [x / sum(p) for x in p], "k = 1 changes nothing")
check(vs.powered([0.25] * 4, 1.5) == [0.25] * 4, "uniform stays uniform")
check(vs.powered([0.0, 0.0], 1.5) == [0.0, 0.0], "all zero returned as is")

v = vs.BY_NAME["mc_power_1.5"]
check(v.groups == ("multiple_choice",) and v.cost == "free" and v.clean_since == "2026-12-12", "registered")
check(v.mechanism_in("multiple_choice") == vs.MC_POOL, "mechanism is the multiple choice pool")


async def fake_today(case):
    return [0.6, 0.4]


orig = vs.today
vs.today = fake_today
try:
    out = asyncio.run(v.build(None))
finally:
    vs.today = orig
expected = [0.6 ** 1.5 / (0.6 ** 1.5 + 0.4 ** 1.5), 0.4 ** 1.5 / (0.6 ** 1.5 + 0.4 ** 1.5)]
check(all(math.isclose(a, b) for a, b in zip(out, expected)), "build powers today's forecast")
print("all passed")
