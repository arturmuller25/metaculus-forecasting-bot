"""
Offline tests of variants.py and shadow_board.py on synthetic records and
questions written to a temporary folder. No model calls, no API calls:
outgoing socket connections (direct, or through the asyncio loops) and name
lookups outside loopback are refused, and the run fails if one was tried.
test_network_guard checks the guard itself with the primitives under it
stubbed, so nothing leaves even if the guard missed one.

    uv run python test_shadow_board.py
"""

from __future__ import annotations

import asyncio
import asyncio.proactor_events
import asyncio.selector_events
import json
import logging
import math
import os
import socket
import statistics
import sys
import tempfile
from datetime import datetime, timezone

# Refuse the network before anything is imported. Loopback stays open: the
# Windows event loop wakes itself through a local socket pair.
ATTEMPTS: list[str] = []
_connect, _create_connection, _getaddrinfo = socket.socket.connect, socket.create_connection, socket.getaddrinfo


def _local(address) -> bool:
    host = address[0] if isinstance(address, tuple) else address
    if isinstance(host, bytes):
        host = host.decode(errors="replace")
    host = str(host)
    return host in ("localhost", "::1") or host.startswith("127.")


def _refuse(address) -> None:
    if not _local(address):
        ATTEMPTS.append(repr(address))
        raise OSError("network refused by test_shadow_board.py")


def _guarded_connect(self, address):
    _refuse(address)
    return _connect(self, address)


def _guarded_create_connection(address, *args, **kwargs):
    _refuse(address)
    return _create_connection(address, *args, **kwargs)


def _guarded_getaddrinfo(host, *args, **kwargs):
    # A name lookup comes before any connection to a name, the asyncio
    # loops' included; None and "" are a server's wildcard, not a lookup.
    if host not in (None, "", b""):
        _refuse((host,))
    return _getaddrinfo(host, *args, **kwargs)


def _guard_loop(cls) -> None:
    """The asyncio loops connect through sock_connect; on Windows the proactor's never calls socket.connect (ConnectEx)."""
    original = cls.sock_connect

    async def sock_connect(self, sock, address):
        _refuse(address)
        return await original(self, sock, address)

    cls.sock_connect = sock_connect


socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
socket.create_connection = _guarded_create_connection  # type: ignore[assignment]
socket.getaddrinfo = _guarded_getaddrinfo  # type: ignore[assignment]
for _loop_class in (asyncio.selector_events.BaseSelectorEventLoop, asyncio.proactor_events.BaseProactorEventLoop):
    _guard_loop(_loop_class)
os.environ.setdefault("METACULUS_TOKEN", "offline")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import numpy as np  # noqa: E402

import shadow_board as sb  # noqa: E402  (sets the offline environment too)
import live_score as ls  # noqa: E402
import variants as vs  # noqa: E402
import bot  # noqa: E402
import forecast_replay as fr  # noqa: E402
from analyze_results import outcome_of  # noqa: E402
from calibration import logit  # noqa: E402

SON = "openrouter/anthropic/claude-sonnet-5.5"
AGENT = "agent/claude-sonnet-5-5@xhigh"
SOL = "openrouter/openai/gpt-6.2-sol"
NUM = "numeric+discrete"
LEVELS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
OK = {"window": {"questions": 30}, "ok": True}  # a passed assembly proof, for board() on planted scores


def percentiles(center: float, spread: float) -> list[list[float]]:
    nd = statistics.NormalDist()
    return [[p, round(center + spread * nd.inv_cdf(p), 3)] for p in LEVELS]


def post(pid: int, kind: str, outcome, open_day: str, published_at: float, published=None,
         title: str | None = None, unit: str = "", closed: bool = False) -> dict:
    """A minimal resolved post the library parses (DataOrganizer.get_question_from_post_json)."""
    title = title or f"Question {pid}"
    q = {"id": pid * 10, "post_id": pid, "type": kind, "status": "resolved", "title": title,
         "description": "", "resolution_criteria": "", "fine_print": "", "resolution": outcome,
         "open_time": f"{open_day}T00:00:00Z", "scheduled_close_time": f"{open_day}T23:00:00Z",
         "scheduled_resolve_time": f"{open_day}T23:30:00Z", "unit": unit,
         "my_forecasts": {"history": [], "latest": {"start_time": published_at, "forecast_values": published}}}
    if kind in ("numeric", "discrete"):
        lo, hi, n = (0.0, 100.0, 200) if kind == "numeric" else (-0.5, 20.5, 21)
        upper, lower = not closed, kind == "numeric" and not closed
        q["scaling"] = {"range_min": lo, "range_max": hi, "nominal_min": lo, "nominal_max": hi, "zero_point": None,
                        "open_upper_bound": upper, "open_lower_bound": lower, "inbound_outcome_count": n}
        q["open_upper_bound"], q["open_lower_bound"] = upper, lower
    else:
        q["scaling"] = {"range_min": None, "range_max": None, "zero_point": None, "open_upper_bound": False,
                        "open_lower_bound": False, "inbound_outcome_count": None}
    if kind == "multiple_choice":
        q["options"], q["group_variable"] = ["A", "B", "C"], ""
    return {"id": pid, "title": title, "question": q}


def case_of(p: dict, members: dict, texts: dict | None = None) -> vs.Case:
    q_json = p["question"]
    row = {"post_id": p["id"], "type": q_json["type"], "title": p["title"], "outcome": outcome_of(q_json),
           "published_at": q_json["my_forecasts"]["latest"]["start_time"],
           "published": q_json["my_forecasts"]["latest"]["forecast_values"], "post_json": p}
    question = fr.question_object(row)
    return vs.Case("t", row, question, ls.counts_in_steps(row["type"], question), dict(members), {}, dict(texts or {}))


def run(coro):
    return asyncio.run(coro)


def unavailable(coro) -> str:
    """The reason a variant gives for not building, or a failure if it built."""
    try:
        run(coro)
    except vs.Unavailable as why:
        return str(why)
    raise AssertionError("built without the record it needs")


T0 = datetime(2026, 11, 22, 12, tzinfo=timezone.utc).timestamp()


# ---------------------------------------------------------------------------
# The guard of this file
# ---------------------------------------------------------------------------


def test_network_guard():
    import _socket

    leaked: list[tuple] = []
    real_gai = _socket.getaddrinfo

    def stub_gai(host, *args, **kwargs):
        if host in (None, "", b"") or _local((host,)):
            return real_gai(host, *args, **kwargs)
        leaked.append(("getaddrinfo", host))
        raise OSError("stub: the lookup would have left the machine")

    _socket.getaddrinfo = stub_gai
    iocp = None
    if sys.platform == "win32":
        import asyncio.windows_events as iocp

        real_iocp = iocp.IocpProactor.connect

        def stub_iocp(self, conn, address):
            if _local(address):
                return real_iocp(self, conn, address)
            leaked.append(("ConnectEx", address))
            raise OSError("stub: the connection would have left the machine")

        iocp.IocpProactor.connect = stub_iocp
    before = len(ATTEMPTS)
    try:
        for attempt in (lambda: run(asyncio.open_connection("203.0.113.1", 80)),  # TEST-NET-3, never routed
                        lambda: socket.getaddrinfo("example.invalid", 80)):
            try:
                attempt()
                raise AssertionError("the guard let a connection through")
            except OSError as exc:
                assert "refused by test_shadow_board.py" in str(exc), exc
    finally:
        _socket.getaddrinfo = real_gai
        if iocp is not None:
            iocp.IocpProactor.connect = real_iocp
    assert not leaked, leaked
    assert ATTEMPTS[before:] == [repr(("203.0.113.1", 80)), repr(("example.invalid",))], ATTEMPTS[before:]
    del ATTEMPTS[before:]  # planted here; any other attempt fails the run
    # Loopback still works: the event loop's own socket pair, and a lookup of localhost.
    assert run(asyncio.sleep(0, "ok")) == "ok" and socket.getaddrinfo("localhost", 80)


# ---------------------------------------------------------------------------
# The production math is reused, and the refactor kept it
# ---------------------------------------------------------------------------


async def head_published_cdf(members: list[list[tuple[float, float]]], question, integer: bool = False) -> np.ndarray:
    """forecast_replay.published_cdf as it was at 74654f0, before the board's arguments (body copied verbatim)."""
    from forecasting_tools import NumericReport, Percentile
    from numeric_cdf import SmoothDistribution

    dists = [
        SmoothDistribution.build(
            [Percentile(percentile=p, value=v) for p, v in pts], question, method="pchip", widen=1.15, integer=integer
        )
        for pts in members
    ]
    combined = await NumericReport.aggregate_predictions(dists, question) if len(dists) > 1 else dists[0]
    top = await NumericReport.aggregate_predictions([combined], question)
    return np.array([p.percentile for p in top.get_cdf()])


def test_pooled_is_production():
    c = case_of(post(1, "binary", "yes", "2026-11-22", T0), {SON: 0.6, AGENT: 0.8})
    score, values = run(ls.pooled([0.6, 0.8], c.row, c.question, False))
    p = bot._logodds_mean([0.6, 0.8])
    assert values == [1 - p, p] and score == 100 * math.log(p)
    c = case_of(post(2, "binary", "no", "2026-11-22", T0), {SON: 0.6, AGENT: 0.8})
    assert run(ls.pooled([0.6, 0.8], c.row, c.question, False))[0] == 100 * math.log(1 - p)
    c = case_of(post(3, "multiple_choice", "B", "2026-11-22", T0), {})
    mc = [{"A": 0.2, "B": 0.5, "C": 0.3}, {"A": 0.1, "B": 0.7, "C": 0.2}]
    score, values = run(ls.pooled(mc, c.row, c.question, False))
    assert abs(values[1] - 0.6) < 1e-9 and score == 100 * math.log(values[1])


def test_published_cdf_defaults_unchanged():
    two = [[tuple(x) for x in percentiles(50, 15)], [tuple(x) for x in percentiles(42, 6)]]
    three = two + [[tuple(x) for x in percentiles(47, 9)]]
    numeric = case_of(post(4, "numeric", "42.0", "2026-11-22", T0), {})
    closed = case_of(post(14, "numeric", "42.0", "2026-11-22", T0, closed=True), {})
    count = case_of(post(15, "numeric", "42.0", "2026-11-22", T0, title="How many cases will be reported?", unit="cases"), {})
    discrete = case_of(post(16, "discrete", "7", "2026-11-22", T0), {})
    small = [[tuple(x) for x in percentiles(9, 4)], [tuple(x) for x in percentiles(7, 1.5)]]
    assert count.integer
    # The defaults are the code of 74654f0, to the last bit, on one, two and three members.
    for c, members in ((numeric, two), (numeric, two[:1]), (numeric, three), (closed, two), (count, two),
                       (discrete, small)):
        head = run(head_published_cdf(members, c.question, integer=c.integer))
        assert np.array_equal(head, run(fr.published_cdf(members, c.question, integer=c.integer)))
    base = run(fr.published_cdf(two, numeric.question))
    # Equal weights take the library's own rule: the same CDF to the last bit.
    assert np.array_equal(base, run(fr.published_cdf(two, numeric.question, weights=[1, 1])))
    assert not np.array_equal(base, run(fr.published_cdf(two, numeric.question, weights=[1, 2])))
    one = run(fr.published_cdf(two, numeric.question, one_pass=True))
    assert len(one) == len(base) and 0 < float(np.max(np.abs(one - base))) < 0.05
    # A single member already gets one pass only.
    assert np.array_equal(run(fr.published_cdf(two[:1], numeric.question)),
                          run(fr.published_cdf(two[:1], numeric.question, one_pass=True)))


# ---------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------


def test_binary_variants():
    c = case_of(post(5, "binary", "yes", "2026-11-22", T0), {SON: 0.6, AGENT: 0.8})
    p = bot._logodds_mean([0.6, 0.8])
    assert run(vs.today(c)) == [1 - p, p]
    assert run(vs.agent_alone(c)) == [1 - 0.8, 0.8]
    assert run(vs.sonnet_alone(c)) == [1 - 0.6, 0.6]
    for k in (1.1, 1.2):
        q = run(vs.extremized(k)(c))[1]
        assert abs(logit(q) - k * logit(p)) < 1e-9 and q > p
    w = run(vs.agent_weight_2(c))[1]
    assert abs(logit(w) - (logit(0.6) + 2 * logit(0.8)) / 3) < 1e-9


def test_multiple_choice_weight():
    c = case_of(post(6, "multiple_choice", "B", "2026-11-22", T0),
                {SON: {"A": 0.4, "B": 0.4, "C": 0.2}, AGENT: {"A": 0.1, "B": 0.7, "C": 0.2}})
    values = run(vs.agent_weight_2(c))
    assert abs(values[1] - (0.4 + 2 * 0.7) / 3) < 1e-6 and abs(sum(values) - 1) < 1e-9


def test_numeric_variants():
    members = {SON: percentiles(50, 15), AGENT: percentiles(42, 6)}
    c = case_of(post(7, "numeric", "42.0", "2026-11-22", T0), members)
    pts = [[tuple(x) for x in f] for f in members.values()]
    today = run(vs.today(c))
    assert today == [float(x) for x in run(fr.published_cdf(pts, c.question))]
    assert run(vs.one_pass(c)) == [float(x) for x in run(fr.published_cdf(pts, c.question, one_pass=True))]
    assert run(vs.agent_alone(c)) == [float(x) for x in run(fr.published_cdf(pts[1:], c.question))]
    narrow, wide = run(vs.widened(1.0)(c)), run(vs.widened(1.05)(c))
    assert narrow != today and wide != today
    # Narrower around the same members: more mass at the median bucket.
    s = {name: ls.log_score(v, c.row, c.question) for name, v in (("1.00", narrow), ("1.05", wide), ("1.15", today))}
    assert s["1.00"] > s["1.05"] > s["1.15"]
    assert run(vs.agent_weight_2(c)) == [float(x) for x in run(fr.published_cdf(pts, c.question, weights=[1, 2]))]


def test_b2_guards():
    members = {SON: percentiles(50, 15), AGENT: percentiles(42, 6)}
    b2 = vs.BY_NAME["agent_alone_numeric"].build
    # An open bound and no count: the agent alone.
    c = case_of(post(20, "numeric", "42.0", "2026-11-22", T0), members)
    assert not vs.b2_guarded(c) and run(b2(c)) == run(vs.agent_alone(c)) != run(vs.today(c))
    # Both bounds closed: today's pool (-5.02 in 6 for the agent alone).
    c = case_of(post(21, "numeric", "42.0", "2026-11-22", T0, closed=True), members)
    assert not c.question.open_lower_bound and not c.question.open_upper_bound
    assert vs.b2_guarded(c) and run(b2(c)) == run(vs.today(c)) != run(vs.agent_alone(c))
    # A count in integer steps: today's pool (-2.75 in 3).
    c = case_of(post(22, "numeric", "42.0", "2026-11-22", T0, title="How many cases will be reported?", unit="cases"),
                members)
    assert c.integer and vs.b2_guarded(c) and run(b2(c)) == run(vs.today(c)) != run(vs.agent_alone(c))
    # One bound closed is not the guard (a discrete question open above).
    c = case_of(post(23, "discrete", "7", "2026-11-22", T0), {SON: percentiles(9, 4), AGENT: percentiles(7, 1.5)})
    assert not c.question.open_lower_bound and c.question.open_upper_bound
    assert not vs.b2_guarded(c) and run(b2(c)) == run(vs.agent_alone(c))
    # Without the agent B2 is not read, guarded or not.
    for closed in (False, True):
        c = case_of(post(24, "numeric", "42.0", "2026-11-22", T0, closed=closed), {SON: members[SON], SOL: members[SON]})
        assert unavailable(b2(c)) == "the agent is not a member"


def test_challengers_stand_on_what_is_published_now():
    """2026-12-30: a step added to the forecast, or a change of who answers, is read over the titular, not over November's pool."""
    pts = [tuple(x) for x in percentiles(42, 6)]
    chains = {NUM: ("one_pass", "widen_1.05"), "binary": ("extremize_1.1",)}

    def cdf(c, widen):
        return [float(x) for x in run(fr.published_cdf([pts], c.question, integer=c.integer, widen=widen))]

    def made(name, c):
        return run(vs.build(vs.BY_NAME[name], c))

    plain = case_of(post(60, "numeric", "42.0", "2026-12-11", T0, title="How many seats will the party win?"),
                    {AGENT: percentiles(42, 6)})
    gold = case_of(post(61, "numeric", "42.0", "2026-12-11", T0, title="What will be the closing price of gold futures?"),
                   {AGENT: percentiles(42, 6)})
    untouched = ("narrow_market_0.69", "volatility_width", "lognormal_mix_1.85", "implied_vol_width")
    before = {name: made(name, plain) for name in untouched}
    assert all(v == cdf(plain, 1.15) for v in before.values())  # no titular given: the pool of November
    with vs.publishing(chains):
        published = made("widen_1.05", plain)
        assert published == cdf(plain, 1.05) != cdf(plain, 1.15)
        for name in untouched + ("agent_alone", "agent_alone_numeric"):
            assert made(name, plain) == published, name
        assert made("narrow_market_0.69", gold) == cdf(gold, 0.69)
        assert made("core_0.9_w0.5", plain) == vs.narrowed_core(published, 0.9, 0.5, True, True)
        assert made("open_tail_2pct", plain) == vs.open_tail_floor(published, 0.02, True, True)
        # The proof still rebuilds what was published before the promotions, and the widths are their own.
        assert made("today", plain) == cdf(plain, 1.15) and made("widen_1.00", plain) == cdf(plain, 1.0)
        two = case_of(post(62, "binary", "yes", "2026-12-11", T0, title="Will the bridge open?"), {SON: 0.6, AGENT: 0.8})
        pool = bot._logodds_mean([0.6, 0.8])
        for name, want in (("extremize_1.1", 1.1 * logit(pool)), ("clip_0.05", 1.1 * logit(pool)),
                           ("politics_platt", 1.1 * logit(pool)), ("agent_alone", 1.1 * logit(0.8)),
                           ("sonnet_alone", 1.1 * logit(0.6)), ("extremize_1.2", 1.2 * logit(pool)),
                           ("agent_weight_2", 1.1 * (logit(0.6) + 2 * logit(0.8)) / 3), ("today", logit(pool))):
            assert abs(logit(made(name, two)[1]) - want) < 1e-9, name
    assert not vs.CURRENT and {name: made(name, plain) for name in untouched} == before
    # A promoted step stands on the titulars before it, once, and its challengers stand on it.
    with vs.publishing({NUM: ("widen_1.05", "core_0.9_w0.5")}):
        core = vs.narrowed_core(cdf(plain, 1.05), 0.9, 0.5, True, True)
        assert made("core_0.9_w0.5", plain) == core == made("narrow_market_0.69", plain)
    # A titular about who answers says nothing about the other members' own forecast.
    with vs.publishing({"binary": ("agent_weight_2",)}):
        assert abs(made("sonnet_alone", two)[1] - 0.6) < 1e-12


def test_a_replaced_titular_is_no_challenger():
    titular = sb.parse_titular(["one_pass@2026-11-30", "widen_1.05:numeric+discrete@2026-12-09"])
    assert sb.vs_chain(titular, NUM) == ("one_pass", "widen_1.05") and sb.vs_chain(titular, "binary") == ()
    assert sb.vs_chain({NUM: ("one_pass", 0.0)}, NUM) == ("one_pass",)
    names = {v.name for v, g, _, _ in sb.challenges(vs.VARIANTS, titular) if g == NUM}
    assert "one_pass" not in names and "widen_1.05" not in names and "widen_1.00" in names


def test_a_variant_that_never_acts_says_so():
    chosen = tuple(vs.Variant(n, m, "free", 0.5, ("binary",), "2026-11-15", None, n) for n, m in (("a", "x"), ("b", "y")))
    rows = {r["variant"]: r for r in sb.board(fake_items({"a": [0.0] * 30, "b": [1.0, 0.8] * 15}, T0), (vs.TODAY,) + chosen, {}, OK)}
    assert rows["a"]["verdict"] == "no question changed" and rows["b"]["verdict"] == "promote"


def test_unavailable():
    c = case_of(post(8, "binary", "yes", "2026-11-22", T0), {SON: 0.6, SOL: 0.7})
    for build in (vs.agent_alone, vs.agent_weight_2, vs.binary_conditional):
        assert unavailable(build(c)) == "the agent is not a member", build.__name__
    c = case_of(post(9, "binary", "yes", "2026-11-22", T0), {AGENT: 0.7})
    assert unavailable(vs.sonnet_alone(c)) == "no Claude Sonnet member"


def test_binary_conditional():
    members = {SON: 0.6, AGENT: 0.8}
    c = case_of(post(10, "binary", "yes", "2026-11-22", T0), members)
    assert unavailable(vs.binary_conditional(c)) == "no answer text in the agent's record"
    opened = "Resolution source: Example statistics office, https://example.org (opened: yes)\nValue 3 on 2026-11-20"
    c = case_of(post(11, "binary", "yes", "2026-11-22", T0), members, {AGENT: opened})
    assert run(vs.binary_conditional(c)) == run(vs.agent_alone(c))
    c = case_of(post(12, "binary", "yes", "2026-11-22", T0), {SON: 0.4, AGENT: 0.8}, {AGENT: opened})
    assert run(vs.binary_conditional(c)) == run(vs.today(c))  # opposite sides of 50%
    closed = "Resolution source: Example (opened: no, the page needs a login)\n(opened: yes) further down"
    c = case_of(post(13, "binary", "yes", "2026-11-22", T0), members, {AGENT: closed})
    assert run(vs.binary_conditional(c)) == run(vs.today(c))  # only the first line counts


def test_shadows_of_1203_audit_and_gjp():
    c = case_of(post(40, "binary", "yes", "2026-12-04", T0), {AGENT: 0.97})
    q = run(vs.BY_NAME["shrink_0.85"].build(c))[1]
    assert abs(logit(q) - 0.85 * logit(0.97)) < 1e-9 and 0.5 < q < 0.97
    assert abs(run(vs.BY_NAME["clip_0.05"].build(c))[1] - 0.95) < 1e-12
    c = case_of(post(41, "binary", "no", "2026-12-04", T0), {AGENT: 0.3})
    assert run(vs.BY_NAME["clip_0.05"].build(c)) == run(vs.today(c))  # inside the band: unchanged
    core = vs.BY_NAME["core_0.9_w0.5"]
    for n, closed in ((42, False), (43, True)):
        c = case_of(post(n, "numeric", "42.0", "2026-12-04", T0, closed=closed), {AGENT: percentiles(42, 6)})
        today, narrow = run(vs.today(c)), run(core.build(c))
        assert len(narrow) == len(today) and all(b >= a for a, b in zip(narrow, narrow[1:]))
        # Narrower around a median at the outcome: a better score, and the mix
        # bounds the loss anywhere by 50 ln(0.5).
        assert ls.log_score(narrow, c.row, c.question) > ls.log_score(today, c.row, c.question)
        p_today, p_narrow = vs._pmf(np.asarray(today)), vs._pmf(np.asarray(narrow))
        assert all(b >= 0.5 * a - 1e-12 for a, b in zip(p_today, p_narrow))
        if closed:
            assert narrow[0] == 0.0 and abs(narrow[-1] - 1.0) < 1e-12
    assert core.groups == vs.NUMERIC and core.mechanism == vs.WIDTH
    assert vs.BY_NAME["shrink_0.85"].mechanism == vs.BY_NAME["clip_0.05"].mechanism == vs.BOLDNESS


def test_shadows_of_1203_open_source():
    s = vs.BY_NAME["stretch_1.5_cap10"]
    c = case_of(post(44, "binary", "yes", "2026-12-04", T0), {AGENT: 0.7})
    q = run(s.build(c))[1]
    assert abs(logit(q) - 1.5 * logit(0.7)) < 1e-9
    c = case_of(post(45, "binary", "yes", "2026-12-04", T0), {AGENT: 0.88})
    assert abs(run(s.build(c))[1] - 0.90) < 1e-12  # stretched, but not past 90%
    c = case_of(post(46, "binary", "no", "2026-12-04", T0), {AGENT: 0.04})
    assert abs(run(s.build(c))[1] - run(vs.today(c))[1]) < 1e-12  # already beyond: unchanged
    tail = vs.BY_NAME["open_tail_2pct"]
    for n, closed in ((47, False), (48, True)):
        c = case_of(post(n, "numeric", "42.0", "2026-12-04", T0, closed=closed), {AGENT: percentiles(42, 6)})
        today, floored = run(vs.today(c)), run(tail.build(c))
        if closed:
            assert np.allclose(floored, today)
        else:
            assert floored[0] >= 0.02 - 1e-12 and 1 - floored[-1] >= 0.02 - 1e-12
            assert all(b > a for a, b in zip(floored, floored[1:]))
    assert tail.mechanism == vs.WIDTH and s.mechanism == vs.BOLDNESS


def test_mechanisms_follow_the_ledger():
    """livro_caixa.md, 4.4: who answers is binary boldness on binaries and numeric width on numeric questions."""
    by = vs.BY_NAME
    for name in ("extremize_1.1", "extremize_1.2", "binary_conditional", "agent_weight_2", "agent_alone", "sonnet_alone"):
        assert by[name].mechanism_in("binary") == vs.BOLDNESS, name
    for name in ("widen_1.00", "widen_1.05", "agent_alone_numeric", "agent_weight_2", "agent_alone", "sonnet_alone"):
        assert by[name].mechanism_in(NUM) == vs.WIDTH, name
    assert by["one_pass"].mechanism_in(NUM) == vs.STANDARDIZATION
    for name in ("agent_weight_2", "agent_alone", "sonnet_alone"):
        assert by[name].mechanism_in("multiple_choice") == vs.MC_POOL, name
    # Every variant names a mechanism on every group it changes.
    assert all(v.mechanism_in(g) for v in vs.VARIANTS for g in v.groups)


# ---------------------------------------------------------------------------
# Statistics and the rule
# ---------------------------------------------------------------------------


def test_posterior():
    assert all(math.isnan(x) for x in sb.posterior([1.0], ["d"], 0.5))
    p, post_mean, s = sb.posterior([1.0, -1.0] * 10, ["a", "b", "c", "d", "e"] * 4, 0.5)
    assert p == 0.5 and post_mean == 0.0
    assert sb.posterior([0.3, 0.3, 0.3], ["a", "b", "c"], 0.5)[0] == 1.0  # no spread at all
    # Fewer than five opening days: 1.5 times the per-question error.
    d, days = [2.0, 0.0, 1.0, 3.0, -1.0, 1.0], ["a", "a", "b", "b", "c", "c"]
    s_expected = 1.5 * statistics.stdev(d) / math.sqrt(len(d))
    p, post_mean, s = sb.posterior(d, days, 1.0)
    b = 1.0 / (1.0 + s_expected ** 2)
    assert abs(s - s_expected) < 1e-12
    assert abs(post_mean - b * np.mean(d)) < 1e-12
    assert abs(p - 0.5 * (1 + math.erf(b * np.mean(d) / (math.sqrt(b) * s_expected) / math.sqrt(2)))) < 1e-12
    # Five or more: the variance between opening-day blocks.
    d = [1.0, 2.0, 0.0, -1.0, 3.0, 1.0, 2.0]
    days = ["a", "a", "b", "c", "d", "e", "e"]
    m = np.mean(d)
    sums = {}
    for v, day in zip(d, days):
        sums[day] = sums.get(day, 0.0) + v - m
    s_blocks = math.sqrt(5 / 4 * sum(x * x for x in sums.values())) / len(d)
    assert abs(sb.block_error(d, days) - s_blocks) < 1e-12
    # A wider prior shrinks less.
    assert sb.posterior(d, days, 1.0)[0] > sb.posterior(d, days, 0.5)[0] > 0.5


def test_win_share():
    assert sb.win_share([-1.0, 0.0]) is None
    assert sb.win_share([3.0, 1.0, -5.0]) == 0.75


def test_loss_share():
    assert sb.loss_share([-1.0, 0.0]) is None
    assert sb.loss_share([3.0, 1.0, -2.0, -0.5]) == 0.5
    assert sb.loss_share([3.0, 1.0]) == 0.0


def test_verdict_rule():
    ok = {"n": 25, "days": 4, "p": 0.65, "win_share": 0.2}
    assert sb.verdict(ok, "free") == "promote"
    assert sb.verdict(ok, "paid") == "keep"
    assert sb.verdict({**ok, "p": 0.85}, "paid") == "promote"
    # Since 2026-12-09: 12 questions read a free variant, 20 a paid one.
    assert sb.verdict({**ok, "n": 12}, "free") == "promote"
    assert sb.verdict({**ok, "n": 11}, "free") == "too few data"
    assert sb.verdict({**ok, "p": 0.85, "n": 19}, "paid") == "too few data"
    assert sb.verdict({**ok, "days": 2}, "free") == "too few data"
    assert sb.verdict({**ok, "win_share": 0.6}, "free") == "keep (largest win above half the gain)"
    # And the worst case: one loss above half the summed gains holds it back.
    assert sb.verdict({**ok, "loss_share": 0.6}, "free") == "keep (largest loss above half the gain)"
    assert sb.verdict({**ok, "loss_share": 0.5}, "free") == "promote"
    assert sb.verdict({**ok, "p": 0.3}, "free") == "demote"
    assert sb.verdict({**ok, "p": 0.45}, "free") == "keep"


def fake_items(gains: dict[str, list[float]], start: float, group: str = "binary") -> list[dict]:
    """Matched questions of one group over five opening days with planted score differences against today."""
    n = len(next(iter(gains.values())))
    items = []
    for k in range(n):
        scores = {"today": -50.0}
        for name, d in gains.items():
            scores[name] = -50.0 + d[k]
        items.append({"group": group, "published_at": start + k * 3600, "open_day": f"2026-11-{22 + k % 5}",
                      "proof": {"match": True}, "scores": scores})
    return items


def by_key(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(r["variant"], r["group"]): r for r in rows}


def test_one_challenger_per_mechanism_and_clean_questions():
    rng = np.random.default_rng(1)
    gains = {"a": list(1.0 + rng.normal(0, 0.5, 30)), "b": list(0.6 + rng.normal(0, 0.5, 30)),
             "c": list(-1.0 + rng.normal(0, 0.5, 30))}
    chosen = tuple(vs.Variant(name, mech, "free", 0.5, ("binary",), "2026-11-15", None, name)
                   for name, mech in (("a", "boldness"), ("b", "boldness"), ("c", "other")))
    items = fake_items(gains, T0)
    rows = {r["variant"]: r for r in sb.board(items, (vs.TODAY,) + chosen, {}, OK)}
    assert rows["a"]["verdict"] == "promote"
    assert rows["b"]["verdict"] == "keep (a ahead in boldness)"
    assert rows["c"]["verdict"] == "demote"
    # Questions published before clean_since never enter the verdict.
    late = tuple(vs.Variant(v.name, v.mechanism, v.cost, v.tau, v.groups, "2026-11-23", None, v.what) for v in chosen)
    rows = {r["variant"]: r for r in sb.board(items, (vs.TODAY,) + late, {}, OK)}
    assert rows["a"]["n"] == sum(i["published_at"] >= sb.start_of("2026-11-23") for i in items) < 30
    assert rows["a"]["from"] == "2026-11-23"
    # A failed proof leaves no verdict.
    rows = sb.board(items, (vs.TODAY,) + chosen, {}, {"window": {"questions": 30}, "ok": False})
    assert {r["verdict"] for r in rows} == {"no verdict (assembly proof failed)"}


def test_mechanism_winner_is_the_largest_expected_gain():
    rng = np.random.default_rng(3)
    # x: a larger gain, measured loosely; y: a small gain, measured tightly.
    gains = {"x": list(1.0 + rng.normal(0, 4, 30)), "y": list(0.2 + rng.normal(0, 0.05, 30))}
    chosen = tuple(vs.Variant(name, "same", "free", 0.5, ("binary",), "2026-11-15", None, name) for name in gains)
    rows = {r["variant"]: r for r in sb.board(fake_items(gains, T0), (vs.TODAY,) + chosen, {}, OK)}
    assert rows["x"]["p"] >= 0.6 and rows["x"]["p"] < rows["y"]["p"]  # the case this test is about
    assert rows["x"]["posterior_mean"] > rows["y"]["posterior_mean"]
    assert rows["x"]["verdict"] == "promote" and rows["y"]["verdict"] == "keep (x ahead in same)"


def test_one_promotion_per_mechanism_of_a_group():
    rng = np.random.default_rng(5)
    # Four levers of binary boldness, each one past the bar on its own.
    names = ("agent_weight_2", "binary_conditional", "extremize_1.2", "agent_alone")
    gains = {n: list(1.0 + rng.normal(0, 0.3, 30)) for n in names}
    rows = by_key(sb.board(fake_items(gains, T0), (vs.TODAY,) + tuple(vs.BY_NAME[n] for n in names), {}, OK))
    binary = [rows[(n, "binary")] for n in names]
    assert all(r["mechanism"] == vs.BOLDNESS and r["p"] >= 0.6 and r["n"] == 30 for r in binary)
    promoted = [r["variant"] for r in binary if r["verdict"] == "promote"]
    assert len(promoted) == 1
    assert all(r["verdict"] == f"keep ({promoted[0]} ahead in {vs.BOLDNESS})" for r in binary if r["variant"] not in promoted)
    # On numeric questions the agent alone, with or without B2's guards, is one mechanism, and a
    # group publishes one variant: one_pass, of another mechanism, stays behind the larger gain.
    gains = {"agent_alone": list(1.2 + rng.normal(0, 0.3, 30)), "agent_alone_numeric": list(1.0 + rng.normal(0, 0.3, 30)),
             "one_pass": list(0.25 + rng.normal(0, 0.05, 30))}
    chosen = (vs.TODAY,) + tuple(vs.BY_NAME[n] for n in gains)
    rows = by_key(sb.board(fake_items(gains, T0, NUM), chosen, {}, OK))
    assert rows[("agent_alone", NUM)]["verdict"] == "promote"
    assert rows[("agent_alone_numeric", NUM)]["verdict"] == f"keep (agent_alone ahead in {vs.WIDTH})"
    assert rows[("one_pass", NUM)]["p"] >= 0.6
    assert rows[("one_pass", NUM)]["verdict"] == f"keep (agent_alone ahead on {NUM}, which publishes one variant)"
    # Other groups have no question here: no verdict leaks into them.
    assert rows[("agent_alone", "binary")]["verdict"] == "too few data" and rows[("agent_alone", "binary")]["n"] == 0


def test_verdict_per_question_group():
    rng = np.random.default_rng(11)
    binary = fake_items({"agent_weight_2": list(3.0 + rng.normal(0, 0.5, 24))}, T0, "binary")
    mc = fake_items({"agent_weight_2": list(-2.0 + rng.normal(0, 0.5, 24))}, T0 + 30 * 3600, "multiple_choice")
    chosen = (vs.TODAY, vs.BY_NAME["agent_weight_2"])
    rows = by_key(sb.board(binary + mc, chosen, {}, OK))
    assert rows[("agent_weight_2", "binary")]["verdict"] == "promote"
    assert rows[("agent_weight_2", "multiple_choice")]["verdict"] == "demote"
    assert rows[("agent_weight_2", NUM)]["verdict"] == "too few data"
    # The reviewed case, +3 on 24 binary questions and -2 on 16 of multiple choice: pooled, about +1
    # per question, which promoted it everywhere. By group, 16 free questions (MIN_N_FREE is 12) now
    # carry a demote there; at 11 they are too few for a verdict, and still no promotion.
    assert np.mean([i["scores"]["agent_weight_2"] - i["scores"]["today"] for i in binary + mc[:16]]) > 0.8
    rows = by_key(sb.board(binary + mc[:16], chosen, {}, OK))
    assert rows[("agent_weight_2", "binary")]["verdict"] == "promote"
    assert rows[("agent_weight_2", "multiple_choice")]["verdict"] == "demote"
    rows = by_key(sb.board(binary + mc[:11], chosen, {}, OK))
    assert rows[("agent_weight_2", "multiple_choice")]["verdict"] == "too few data"
    # Promoted on binaries only, production publishes it there and today's pool elsewhere.
    titular = sb.parse_titular("agent_weight_2:binary@2026-11-22")
    assert sb.published_by(titular, binary[0]) == "agent_weight_2" and sb.published_by(titular, mc[0]) == "today"
    rows = by_key(sb.board(binary + mc, chosen, titular, OK))
    assert rows[("agent_weight_2", "binary")]["against"] == "today"  # the titular's own row
    assert rows[("agent_weight_2", "multiple_choice")]["against"] == "today"  # a challenger there
    assert rows[("agent_weight_2", "multiple_choice")]["verdict"] == "demote"


def test_parse_titular():
    d20, d21 = sb.start_of("2026-11-20"), sb.start_of("2026-11-21")
    assert sb.parse_titular("today") == {} and sb.parse_titular([]) == {}
    assert sb.parse_titular("one_pass@2026-11-20") == {NUM: ("one_pass", d20)}
    assert sb.parse_titular("agent_weight_2@2026-11-20") == {g: ("agent_weight_2", d20) for g in vs.GROUPS_ALL}
    assert sb.parse_titular(["agent_weight_2:binary,multiple_choice@2026-11-20", "one_pass@2026-11-21"]) == {
        "binary": ("agent_weight_2", d20), "multiple_choice": ("agent_weight_2", d20), NUM: ("one_pass", d21)}
    # A later titular on the same group follows the earlier one (the chain); each question is
    # rebuilt with the one in effect when it was published, and challengers face the latest.
    chained = sb.parse_titular(["widen_1.05:numeric+discrete@2026-12-09T18:30", "one_pass@2026-11-30"])
    late = sb.start_of("2026-12-09T18:30")
    assert chained == {NUM: ("widen_1.05", late)}
    assert chained.chain[NUM] == [("one_pass", sb.start_of("2026-11-30")), ("widen_1.05", late)]
    item = {"group": NUM}
    for at, name in ((sb.start_of("2026-11-29"), "today"), (sb.start_of("2026-12-01"), "one_pass"),
                     (sb.start_of("2026-12-09T18:00"), "one_pass"), (late, "widen_1.05")):
        assert sb.published_by(chained, {**item, "published_at": at}) == name, (at, name)
    assert "widen_1.05 on numeric+discrete since 2026-12-09 (after one_pass from 2026-11-30)" in sb.titular_label(chained)
    for bad in ("one_pass", "nope@2026-11-20", "one_pass:binary@2026-11-20", "today@2026-11-20",
                ["one_pass@2026-11-20", "widen_1.05@2026-11-20"], ["agent_alone@2026-11-20", "extremize_1.2@2026-11-20"]):
        try:
            sb.parse_titular(bad)
            raise AssertionError(f"accepted {bad!r}")
        except SystemExit:
            pass


def test_challengers_read_from_the_later_clean_since():
    # Since 2026-12-09: a promotion does not reset the challengers. A
    # challenger reads from its clean_since or the titular's, whichever is
    # later; the titular's own row still reads from its promotion.
    items = []
    for k in range(40):
        day = f"2026-11-{16 + k % 10}"
        items.append({"group": NUM, "published_at": sb.start_of(day) + 3600, "open_day": day, "proof": {"match": True},
                      "scores": {"today": -50.0, "one_pass": -49.0 - 0.01 * k, "widen_1.05": -49.5 + 0.01 * k,
                                 "core_0.9_w0.5": -49.0}})
    chosen = (vs.TODAY, vs.BY_NAME["one_pass"], vs.BY_NAME["widen_1.05"])
    since = sum(i["published_at"] >= sb.start_of("2026-11-24") for i in items)
    titular = sb.parse_titular("one_pass@2026-11-24")
    rows = by_key(sb.board(items, chosen, titular, OK))
    assert 0 < since < 40
    assert rows[("one_pass", NUM)]["against"] == "today" and rows[("one_pass", NUM)]["n"] == since
    challenger = rows[("widen_1.05", NUM)]
    # one_pass and widen_1.05 are both clean since SELECTION_END: every question.
    assert challenger["against"] == "one_pass" and challenger["n"] == 40 and challenger["from"] == vs.SELECTION_END
    assert sb.window_start(chosen, titular) == sb.start_of(vs.SELECTION_END)
    # A titular clean only from a later day holds its challengers to that day.
    late = sb.parse_titular("core_0.9_w0.5@2026-11-30")
    rows = by_key(sb.board(items, (vs.TODAY, vs.BY_NAME["core_0.9_w0.5"], vs.BY_NAME["widen_1.05"]), late, OK))
    assert rows[("widen_1.05", NUM)]["from"] == vs.BY_NAME["core_0.9_w0.5"].clean_since
    # Without a promotion the challenger reads from its clean_since.
    rows = by_key(sb.board(items, chosen, {}, OK))
    assert rows[("widen_1.05", NUM)]["n"] == 40 and rows[("widen_1.05", NUM)]["from"] == vs.SELECTION_END
    assert sb.window_start(chosen, {}) == sb.start_of(vs.SELECTION_END)


def outcome_items(spec: list[tuple[str, str, float]], base: str = "today") -> list[dict]:
    """Matched numeric questions from (published day, day the outcome was entered, gain of the challenger)."""
    return [{"group": NUM, "published_at": sb.start_of(published) + 3600, "open_day": published, "settled_day": settled,
             "proof": {"match": True}, "scores": {"today": -50.0, base: -50.0, "narrow_market_0.69": -50.0 + gain}}
            for published, settled, gain in spec]


def test_outcomes_entered_after_the_choice_count():
    # narrow_market_0.69 was chosen on 2026-12-03 from outcomes read by then.
    v = vs.BY_NAME["narrow_market_0.69"]
    assert v.clean_since == v.read_until == "2026-12-03"
    items = outcome_items([
        ("2026-11-20", "2026-11-28", 9.0),  # its outcome chose the variant
        ("2026-11-20", "2026-12-03", 9.0),  # entered on the day of the choice: it may have been read
        ("2026-11-20", "2026-12-11", -70.0),  # open at the choice: news
        ("2026-12-05", "2026-12-09", 2.0),  # published after the choice
        ("2026-12-05", "", 2.0),  # no date of the outcome: the publication day decides
        ("2026-11-20", "", 9.0),
    ])
    row = by_key(sb.board(items, (vs.TODAY, v), {}, OK))[("narrow_market_0.69", NUM)]
    assert (row["n"], row["by_outcome"], row["better"], row["worse"]) == (3, 1, 2, 1), row
    assert abs(row["mean"] - (-66.0 / 3)) < 1e-9 and row["from"] == "2026-12-03"
    window = sb.verdict_window((vs.TODAY, v), {})
    assert [window(i) for i in items] == [False, False, True, True, True, False]


def test_first_variants_count_outcomes_after_the_list_was_fixed():
    # Their measures read outcomes until the list was fixed, two weeks after SELECTION_END.
    first = [v for v in vs.VARIANTS if v.clean_since <= "2026-11-21"]
    assert len(first) == 11 and vs.TODAY in first
    assert all(v.read_until == vs.LIST_FIXED for v in first if v is not vs.TODAY)
    assert all(v.read_until == v.clean_since for v in vs.VARIANTS if v not in first)
    item = {"published_at": sb.start_of("2026-11-10")}
    counts = sb.counts_for(vs.BY_NAME["widen_1.05"], "today", None)
    assert not counts({**item, "settled_day": "2026-11-20"}) and not counts({**item, "settled_day": vs.LIST_FIXED})
    assert counts({**item, "settled_day": "2026-12-01"})


def test_an_outcome_must_be_news_to_the_titular_too():
    # core_0.9_w0.5 was chosen on 2026-12-04, a day after narrow_market_0.69.
    titular = sb.parse_titular("core_0.9_w0.5@2026-12-10")
    items = outcome_items([("2026-11-20", "2026-12-04", 9.0), ("2026-11-20", "2026-12-08", 1.0),
                           ("2026-12-03", "2026-12-04", 9.0), ("2026-12-11", "2026-12-20", 1.0)], "core_0.9_w0.5")
    chosen = (vs.TODAY, vs.BY_NAME["narrow_market_0.69"], vs.BY_NAME["core_0.9_w0.5"])
    rows = by_key(sb.board(items, chosen, titular, OK))
    row = rows[("narrow_market_0.69", NUM)]
    assert row["against"] == "core_0.9_w0.5" and (row["n"], row["by_outcome"], row["mean"]) == (2, 1, 1.0), row
    # The titular's own row: published since the promotion, or resolved after that day.
    own = rows[("core_0.9_w0.5", NUM)]
    assert own["against"] == "today" and (own["n"], own["by_outcome"]) == (1, 0)
    late = outcome_items([("2026-12-05", "2026-12-10", 0.0), ("2026-12-05", "2026-12-11", 0.0)], "core_0.9_w0.5")
    own = by_key(sb.board(late, chosen, titular, OK))[("core_0.9_w0.5", NUM)]
    assert (own["n"], own["by_outcome"]) == (1, 1)


def test_strict_json():
    result = {"markdown": "x", "rows": [{"p": math.nan, "mean": np.float64("nan"), "n": np.int64(3), "ok": np.bool_(True),
                                         "hi": math.inf, "pair": (1.0, np.float64(2.5))}]}
    text = sb.dump_json(result)
    assert "NaN" not in text and "Infinity" not in text and "markdown" not in text

    def refuse(constant):
        raise ValueError(constant)

    assert json.loads(text, parse_constant=refuse) == {
        "rows": [{"p": None, "mean": None, "n": 3, "ok": True, "hi": None, "pair": [1.0, 2.5]}]}


# ---------------------------------------------------------------------------
# The board end to end, from files on disk
# ---------------------------------------------------------------------------

# 24 binary, 4 multiple choice, 6 numeric and 2 discrete questions published
# from 2026-11-22 on, 2 before the verdict window and 1 without an outcome.
DEFAULT_PLAN = ([("binary", 22 + k % 4) for k in range(24)] + [("multiple_choice", 23)] * 4 + [("numeric", 24)] * 6
                + [("discrete", 25)] * 2 + [("binary", 10), ("numeric", 10), ("unresolved", 26)])


def write_world(root: str, texts: bool = False, spoil: int = 0, plan=DEFAULT_PLAN, numeric_outcome: str = "42.0",
                published_by: tuple[str, str] | None = None) -> list[str]:
    """
    A round folder and a records folder with the questions of `plan`
    ((kind, day of November) each). The agent is the better member.
    Published values are production's pool of the members, or, from the
    day of `published_by` (variant, YYYY-MM-DD) on and on that variant's
    groups, the variant's forecast; except on the first `spoil` questions.
    Returns the round specs.
    """
    rng = np.random.default_rng(7)
    cache = os.path.join(root, "round", "cache")
    os.makedirs(cache)
    records = os.path.join(root, "artifacts", "123")
    os.makedirs(records)
    lines, pid = [], 100
    for k, (kind, day) in enumerate(plan):
        pid += 1
        open_day = f"2026-11-{day:02d}"
        published_at = datetime.fromisoformat(open_day).replace(hour=6, tzinfo=timezone.utc).timestamp()
        if kind in ("binary", "unresolved"):
            yes = bool(rng.random() < 0.5)
            outcome = None if kind == "unresolved" else ("yes" if yes else "no")
            kind = "binary"
            a = 0.85 if yes else 0.15
            s = float(np.clip(a + rng.normal(0, 0.15) - (0.2 if yes else -0.2), 0.05, 0.95))
            members = {SON: round(s, 2), AGENT: a}
        elif kind == "multiple_choice":
            outcome = "B"
            members = {SON: {"A": 0.35, "B": 0.4, "C": 0.25}, AGENT: {"A": 0.1, "B": 0.8, "C": 0.1}}
        elif kind == "numeric":
            outcome = numeric_outcome
            members = {SON: percentiles(50 + rng.normal(0, 5), 15), AGENT: percentiles(42 + rng.normal(0, 2), 6)}
        else:
            outcome = "7"
            members = {SON: percentiles(9, 4), AGENT: percentiles(7, 1.5)}
        p = post(pid, kind, outcome, open_day, published_at)
        if outcome is not None:
            c = case_of(p, members)
            v = vs.BY_NAME[published_by[0]] if published_by else None
            if v is not None and published_at >= sb.start_of(published_by[1]) and c.group in v.groups:
                values = run(v.build(c))
            else:
                values = run(vs.today(c))
            if k < spoil:
                values = [min(1.0, v + 0.02) if i % 2 else max(0.0, v - 0.02) for i, v in enumerate(values)]
            p["question"]["my_forecasts"]["latest"]["forecast_values"] = values
        with open(os.path.join(cache, f"post_{pid}.json"), "w", encoding="utf-8") as fh:
            json.dump(p, fh)
        t = datetime.fromtimestamp(published_at - 120, timezone.utc).isoformat(timespec="seconds")
        for model, f in members.items():
            row = {"time": t, "post_id": pid, "question_id": pid * 10, "url": "", "type": kind, "model": model,
                   "role": "member", "forecast": f}
            if texts and model == AGENT and kind == "binary":
                row["text"] = "Resolution source: Example (opened: yes)\nThe value was read on the day."
            lines.append(json.dumps(row))
        lines.append(json.dumps({"time": t, "post_id": pid, "question_id": pid * 10, "url": "", "type": kind,
                                 "model": SOL, "role": "shadow", "forecast": members[SON]}))
    with open(os.path.join(records, "forecasts.jsonl"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return [f"t:{os.path.join(root, 'round')}", f"gone:{os.path.join(root, 'no_such_round')}"]


def test_board_end_to_end():
    with tempfile.TemporaryDirectory() as root:
        rounds = write_world(root)
        result = run(sb.run(rounds, os.path.join(root, "artifacts"), "today"))
        proof, rows, md = result["proof"], by_key(result["rows"]), result["markdown"]
        assert proof["ok"] and proof["window"]["questions"] == 36 and proof["window"]["passed"] == 36
        assert proof["all"]["questions"] == 38  # the two before the window are read, and the unresolved one is not
        assert "no cache at" in md and "verdict window, questions published from 2026-11-15 on or resolved after the choice: 36 of 36" in md
        assert rows[("one_pass", NUM)]["n"] == 8 and rows[("extremize_1.2", "binary")]["n"] == 24
        # One row per group a variant changes.
        assert [rows[("agent_alone", g)]["n"] for g in vs.GROUPS_ALL] == [24, 4, 8]
        assert rows[("one_pass", NUM)]["days"] == 2 and rows[("one_pass", NUM)]["verdict"] == "too few data"
        promoted = [r for r in result["rows"] if r["verdict"] == "promote"]
        assert len({r["group"] for r in promoted}) == len(promoted)  # one per group, so one per mechanism too
        assert rows[("agent_alone", "binary")]["mean"] > 0 and rows[("sonnet_alone", "binary")]["verdict"] == "demote"
        # The world's numeric questions have an open bound and are no counts: B2 is the agent alone there.
        assert rows[("agent_alone_numeric", NUM)]["mean"] == rows[("agent_alone", NUM)]["mean"]
        assert rows[("binary_conditional", "binary")]["n"] == 0
        # Counted on every matched binary question, the one before the window included.
        assert ("binary_conditional", "no answer text in the agent's record", 25) in result["missing"]
        assert "| Variant | Group | Mechanism | Cost | From | n | Opening days |" in md
        # In the window, today's score equals the published forecast's exactly.
        assert all(i["proof"]["score_gap"] == 0.0 for i in result["items"] if i["published_at"] >= sb.start_of("2026-11-15"))
        # board.json is strict JSON, though rows without data carry nan.
        assert any(isinstance(r["p"], float) and math.isnan(r["p"]) for r in result["rows"])
        text = sb.dump_json(result)

        def refuse(constant):
            raise ValueError(constant)

        loaded = json.loads(text, parse_constant=refuse)
        assert "NaN" not in text and len(loaded["rows"]) == len(result["rows"]) and loaded["titular"] == {}


def test_board_reads_the_outcome_date_of_the_post():
    with tempfile.TemporaryDirectory() as root:
        rounds = write_world(root)
        # The two questions published before the window (137 binary, 138 numeric): one outcome came
        # after the list was fixed, the other before.
        for pid, settled in ((137, "2026-12-02T10:00:00.5Z"), (138, "2026-11-20T10:00:00Z")):
            path = os.path.join(root, "round", "cache", f"post_{pid}.json")
            with open(path, encoding="utf-8") as fh:
                p = json.load(fh)
            p["question"].update(resolution_set_time=settled, actual_resolve_time="2026-11-19T00:00:00Z")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(p, fh)
        result = run(sb.run(rounds, os.path.join(root, "artifacts"), "today"))
        rows = by_key(result["rows"])
        assert (rows[("extremize_1.2", "binary")]["n"], rows[("extremize_1.2", "binary")]["by_outcome"]) == (25, 1)
        assert (rows[("one_pass", NUM)]["n"], rows[("one_pass", NUM)]["by_outcome"]) == (8, 0)
        assert result["proof"]["window"]["questions"] == 37 and result["proof"]["all"]["questions"] == 38
        assert "| 25 (1 by outcome) |" in result["markdown"]


def test_board_with_answer_texts():
    with tempfile.TemporaryDirectory() as root:
        rounds = write_world(root, texts=True)
        result = run(sb.run(rounds, os.path.join(root, "artifacts"), "today"))
        row = by_key(result["rows"])[("binary_conditional", "binary")]
        # The agent opened the source everywhere; where Sonnet is on its side it stands alone.
        assert row["n"] == 24 and row["mean"] > 0
        assert not any(n == "binary_conditional" for n, _, _ in result["missing"])


def test_board_refuses_on_failed_proof():
    with tempfile.TemporaryDirectory() as root:
        rounds = write_world(root, spoil=3)
        result = run(sb.run(rounds, os.path.join(root, "artifacts"), "today"))
        assert not result["proof"]["ok"] and result["proof"]["window"]["passed"] == 33
        assert {r["verdict"] for r in result["rows"]} == {"no verdict (assembly proof failed)"}
        assert "FAILED: no verdict is given." in result["markdown"]


def test_board_skips_an_unreadable_post():
    with tempfile.TemporaryDirectory() as root:
        rounds = write_world(root)
        path = os.path.join(root, "round", "cache", "post_131.json")  # a numeric question in the window
        with open(path, encoding="utf-8") as fh:
            broken = json.load(fh)
        del broken["question"]["scaling"]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(broken, fh)
        result = run(sb.run(rounds, os.path.join(root, "artifacts"), "today"))
        skipped = [s for s in result["skipped"] if s["skip"] == "unreadable"]
        assert [s["post_id"] for s in skipped] == [131] and "scaling" in skipped[0]["why"]
        assert result["proof"]["ok"] and result["proof"]["window"]["questions"] == 35
        assert "1 cached posts the library could not read, left out: 131" in result["markdown"]


def test_wrong_titular_fails_the_proof():
    with tempfile.TemporaryDirectory() as root:
        rounds = write_world(root)
        # Told production published one_pass since 2026-11-20, though the numeric questions were
        # published by today's pool: the proof fails there, and the titular's row is still built.
        result = run(sb.run(rounds, os.path.join(root, "artifacts"), "one_pass@2026-11-20"))
        first = result["rows"][0]
        assert first["variant"] == "one_pass" and first["group"] == NUM and first["against"] == "today"
        assert all(r["against"] == ("one_pass" if r["group"] == NUM else "today") for r in result["rows"][1:])
        assert not result["proof"]["ok"]
        assert {r["verdict"] for r in result["rows"]} == {"no verdict (assembly proof failed)"}


# 24 numeric questions on four opening days after the promotion of 2026-11-20,
# 2 published by today's pool before it, and 4 binary ones.
PROMOTED_PLAN = ([("numeric", 18)] * 2 + [("numeric", 22 + k % 4) for k in range(24)]
                 + [("binary", 22 + k) for k in range(4)])


def test_promoted_titular_keep_and_demote():
    # The single standardization pass is narrower: it wins when the outcome sits where the
    # members put it and loses far in the tail.
    for outcome, expected in (("42.0", "keep"), ("80.0", "demote (back to today)")):
        with tempfile.TemporaryDirectory() as root:
            rounds = write_world(root, plan=PROMOTED_PLAN, numeric_outcome=outcome, published_by=("one_pass", "2026-11-20"))
            result = run(sb.run(rounds, os.path.join(root, "artifacts"), "one_pass@2026-11-20"))
            proof = result["proof"]
            assert proof["ok"] and proof["window"]["questions"] == 30 and proof["window"]["passed"] == 30, proof
            # Before the promotion production published today's pool, and the proof read it so.
            assert sorted({i["proof"]["variant"] for i in result["items"] if i["group"] == NUM}) == ["one_pass", "today"]
            first = result["rows"][0]
            assert (first["variant"], first["group"], first["against"]) == ("one_pass", NUM, "today")
            assert first["n"] == 24 and first["days"] == 4 and first["from"] == "2026-11-20"
            assert first["verdict"] == expected, (outcome, first)
            if expected == "keep":
                assert first["p"] >= sb.PROMOTE["free"]  # a titular past the bar is kept, not promoted again
            else:
                assert first["p"] <= sb.DEMOTE
            # The challengers of its group read against it from the later clean_since
            # (since 2026-12-09), not from the promotion: every matched numeric question here.
            widen = by_key(result["rows"])[("widen_1.05", NUM)]
            numeric = sum(1 for i in result["items"] if i["group"] == NUM and i["proof"]["match"]
                          and i["published_at"] >= sb.start_of(vs.SELECTION_END))
            assert numeric > 24
            assert widen["against"] == "one_pass" and widen["n"] == numeric and widen["from"] == vs.SELECTION_END
            assert "one_pass (titular, against today)" in result["markdown"]
            assert "one_pass on numeric+discrete since 2026-11-20; today elsewhere" in result["markdown"]


# ---------------------------------------------------------------------------
# market_anchor and implied_vol_width (REGRA.md of 2026-12-03)
# ---------------------------------------------------------------------------


def test_market_recalibration():
    import market_anchor as ma

    # The paper's example: 70 cents on politics a week before the close, b = 1.83, about 83% with a = 0.
    star = ma.recalibrate(0.7, "politics", 7 * 86400)
    assert abs(star - ma.sigmoid(-0.057 + 1.83 * ma.logit(0.7))) < 1e-12 and 0.81 < star < 0.83
    assert ma.recalibrate(0.7, "other", 7 * 86400) == 0.7
    assert ma.recalibrate(0.999, "other", 0) == 0.99 and ma.recalibrate(0.0, "other", 0) == 0.01
    assert ma.recalibrate(0.999, "politics", 30 * 86400) == 0.99  # clipped on both sides
    assert [ma.bin_of(h * 3600) for h in (0, 0.99, 1, 23.9, 24, 47.9, 48, 167.9, 168, 719, 720, 9999)] == \
        [0, 0, 1, 4, 5, 5, 6, 6, 7, 7, 8, 8]
    weather_short = ma.recalibrate(0.8, "weather", 1800)  # b 0.69: extreme short weather prices pulled in
    assert 0.5 < weather_short < 0.8
    assert ma.domain_of("Will the Seahawks beat the Broncos?") == "sports"
    assert ma.domain_of("Will Brent crude close above $104 per barrel on October 29, 2026?") == "finance"
    assert ma.domain_of("Will Donald Trump and Vladimir Putin meet in person before December 1, 2026?") == "politics"
    assert ma.domain_of("Will an Atlantic hurricane exist at any point between October 1 and October 3, 2026?") == "weather"
    assert ma.domain_of("Will SSI release an AI model to the public in 2026?") == "other"


def write_anchor_cache(root: str, post_id: int, points: list[tuple[float, float]], *, equivalent=True,
                       orientation=1, volume=5000.0, searched=True) -> None:
    import market_anchor as ma

    os.makedirs(os.path.join(root, "history"), exist_ok=True)
    pair = {"venue": "kalshi", "contract_id": f"KXTEST-{post_id}", "series": "KXTEST", "equivalent": equivalent,
            "orientation": orientation, "volume": volume, "close": "2026-11-29T12:00:00Z", "domain": "politics"}
    cands = {str(post_id): {"post_id": post_id, "candidates": []}} if searched else {}
    with open(os.path.join(root, "candidates.json"), "w", encoding="utf-8") as fh:
        json.dump(cands, fh)
    with open(os.path.join(root, "pairs.json"), "w", encoding="utf-8") as fh:
        json.dump({str(post_id): {"pairs": [pair]}} if searched else {}, fh)
    with open(ma.history_path(root, pair, post_id), "w", encoding="utf-8") as fh:
        json.dump({"points": [{"t": t, "p": p} for t, p in points]}, fh)
    ma._FILES.clear()


def test_market_anchor_variant():
    import market_anchor as ma

    c = case_of(post(40, "binary", "yes", "2026-11-22", T0, title="Will the Senate pass the bill by November 29, 2026?"),
                {SON: 0.6, AGENT: 0.8})
    p = bot._logodds_mean([0.6, 0.8])
    saved = ma.DIR
    try:
        with tempfile.TemporaryDirectory() as root:
            ma.DIR = root
            tau = ma._ts("2026-11-29T12:00:00Z") - T0
            write_anchor_cache(root, 40, [(T0 - 7200, 0.30), (T0 + 600, 0.95)])  # the later price is never read
            star = ma.sigmoid(-0.057 + ma.SLOPES["politics"][ma.bin_of(tau)] * ma.logit(0.30))
            q = run(vs.market_anchor(c))[1]
            assert abs(ma.logit(q) - (0.5 * ma.logit(p) + 0.5 * ma.logit(star))) < 1e-9 and q < p
            write_anchor_cache(root, 40, [(T0 - 7200, 0.30)], orientation=-1)  # the contract's Yes is our No
            q = run(vs.market_anchor(c))[1]
            assert abs(ma.logit(q) - (0.5 * ma.logit(p) + 0.5 * ma.logit(1 - star))) < 1e-9 and q > p
            # No usable price, a low volume or no equivalent contract: today's pool.
            for kwargs, points in (({}, [(T0 - 25 * 3600, 0.3)]), ({}, [(T0 + 60, 0.3)]), ({"volume": 999.0}, [(T0 - 60, 0.3)]),
                                   ({"equivalent": False}, [(T0 - 60, 0.3)])):
                write_anchor_cache(root, 40, points, **kwargs)
                assert run(vs.market_anchor(c)) == run(vs.today(c)), kwargs
            write_anchor_cache(root, 40, [(T0 - 60, 0.3)], searched=False)
            assert unavailable(vs.market_anchor(c)).startswith("no market search recorded")
    finally:
        ma.DIR = saved
        ma._FILES.clear()


def bs_chain(spot: float, strikes: list[float], years: float, vol: float, expiry: int, spread: float = 0.02) -> dict:
    import implied_vol as iv

    def rows(call: bool) -> list[dict]:
        out = []
        for k in strikes:
            mid = iv.bs_price(spot, k, years, vol, call)
            out.append({"strike": k, "bid": round(mid - spread / 2, 4), "ask": round(mid + spread / 2, 4),
                        "impliedVolatility": 9.9})
        return out

    return {"expirationDate": expiry, "calls": rows(True), "puts": rows(False)}


def test_implied_vol_reads_the_chain():
    import implied_vol as iv

    now = datetime(2026, 11, 22, 15, tzinfo=timezone.utc)
    e1 = int(datetime(2026, 11, 27, tzinfo=timezone.utc).timestamp())
    e2 = int(datetime(2026, 12, 4, tzinfo=timezone.utc).timestamp())
    years = (datetime(2026, 12, 4, iv.CLOSE_UTC_H, tzinfo=timezone.utc) - now).total_seconds() / (365 * 86400)
    strikes = [90.0, 95.0, 100.0, 105.0, 110.0]
    pages = {None: {"expirationDates": [e1, e2], "quote": {"regularMarketPrice": 101.5},
                    "options": [bs_chain(101.5, strikes, 0.01, 0.5, e1)]},
             e2: {"expirationDates": [e1, e2], "quote": {"regularMarketPrice": 101.5},
                  "options": [bs_chain(101.5, strikes, years, 0.30, e2)]}}
    asked = []

    def fake_get(url, params):
        asked.append((url, dict(params)))
        return {"optionChain": {"result": [pages[params.get("date")]]}}

    title = "What will be the closing price of Apple (AAPL) on 30 November 2026?"
    rec = iv.for_question(title, None, now=now, get=fake_get)
    # The first expiry on or after the target day (30/11) is 4/12, read on its own page.
    assert rec["expiry"] == "2026-12-04" and rec["symbol"] == "AAPL" and rec["strikes"] == [100.0, 105.0], rec
    assert abs(rec["iv"] - 0.30) < 0.003 and rec["spot"] == 101.5 and abs(rec["years"] - years) < 1e-5
    assert [p.get("date") for _, p in asked] == [None, e2] and all(u.endswith("/AAPL") for u, _ in asked)
    # The S&P 500 is read through ^SPX; Ibovespa and B3 tickers have no Yahoo options; no symbol, no call.
    assert iv.option_symbol("^GSPC") == "^SPX" and iv.option_symbol("^BVSP") is None and iv.option_symbol("PETR4.SA") is None
    asked.clear()
    assert iv.for_question("Will it rain in Paris on 30 November 2026?", None, now=now, get=fake_get) is None and not asked
    # A failure is silent.
    assert iv.for_question(title, None, now=now, get=lambda u, p: 1 / 0) is None
    # A price outside the model's range has no volatility.
    assert iv.implied(0.001, 100, 50, 0.1, True) is None and iv.implied(101, 100, 50, 0.1, True) is None


def test_implied_vol_recorded_by_the_bot():
    import types

    import implied_vol as iv

    q = types.SimpleNamespace(id_of_post=77, id_of_question=770, page_url="https://example.org/q/77",
                              question_text="What will be the closing price of Apple (AAPL) on 30 November 2026?",
                              scheduled_resolution_time=None)
    record = {"symbol": "AAPL", "iv": 0.31, "spot": 101.5, "expiry": "2026-12-04"}
    saved = (bot.FORECAST_LOG, iv.for_question, os.environ.get("IMPLIED_VOL"))
    try:
        with tempfile.TemporaryDirectory() as root:
            bot.FORECAST_LOG = os.path.join(root, "forecasts.jsonl")
            iv.for_question = lambda title, when: dict(record)
            me = types.SimpleNamespace()
            run(bot.ForecasterBot._record_implied_vol(me, q))
            run(bot.ForecasterBot._record_implied_vol(me, q))  # once per question
            os.environ["IMPLIED_VOL"] = "0"
            run(bot.ForecasterBot._record_implied_vol(types.SimpleNamespace(), q))
            os.environ.pop("IMPLIED_VOL")

            def boom(title, when):
                raise RuntimeError("down")

            iv.for_question = boom
            run(bot.ForecasterBot._record_implied_vol(types.SimpleNamespace(), q))
            with open(bot.FORECAST_LOG, encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh]
            assert len(rows) == 1, rows
            r = rows[0]
            assert (r["post_id"], r["role"], r["model"], r["forecast"], r["iv"], r["expiry"]) == \
                (77, "data", iv.MODEL, 0.31, 0.31, "2026-12-04"), r
    finally:
        bot.FORECAST_LOG, iv.for_question = saved[0], saved[1]
        if saved[2] is None:
            os.environ.pop("IMPLIED_VOL", None)
        else:
            os.environ["IMPLIED_VOL"] = saved[2]


def test_implied_vol_width():
    import implied_vol as iv

    members = {SON: percentiles(50, 15), AGENT: percentiles(42, 6)}
    title = "What will be the closing price of Apple (AAPL) on 30 November 2026?"
    c = case_of(post(41, "numeric", "47.0", "2026-11-22", T0, title=title), members)
    assert unavailable(vs.implied_vol_width(c)) == "no implied volatility recorded"
    c.data = {iv.MODEL: {"iv": 0.30}}
    narrow = run(vs.implied_vol_width(c))
    c.data = {iv.MODEL: {"iv": 0.90}}
    wide = run(vs.implied_vol_width(c))
    today = run(vs.today(c))
    assert narrow != today and wide != narrow
    s = {k: ls.log_score(v, c.row, c.question) for k, v in (("narrow", narrow), ("wide", wide))}
    assert s["narrow"] > s["wide"]  # the outcome sits at our median: the narrower width scores higher
    other = case_of(post(42, "numeric", "47.0", "2026-11-22", T0, title="How many seats will the party win?"), members)
    assert run(vs.implied_vol_width(other)) == run(vs.today(other))


def test_data_records_window():
    rows = [{"role": "data", "model": "implied_vol/yahoo", "t": T0 - 600, "iv": 0.2},
            {"role": "data", "model": "implied_vol/yahoo", "t": T0 - 60, "iv": 0.3},
            {"role": "data", "model": "implied_vol/yahoo", "t": T0 + 3600, "iv": 0.9},  # after the publication
            {"role": "member", "model": SON, "t": T0 - 30, "forecast": 0.5}]
    got = sb.data_records(rows, T0)
    assert list(got) == ["implied_vol/yahoo"] and got["implied_vol/yahoo"]["iv"] == 0.3


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.disable(logging.WARNING)  # the library warns on every renormalized option list
    tests = [(name, f) for name, f in sorted(globals().items()) if name.startswith("test_") and callable(f)]
    for name, f in tests:
        f()
        print(f"ok {name}")
    assert not ATTEMPTS, f"network attempts: {ATTEMPTS}"
    print(f"{len(tests)} tests passed, no network attempt")
