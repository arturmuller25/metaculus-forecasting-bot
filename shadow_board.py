"""
Shadow board: every variant of variants.py scored on every resolved question
against the titular, from the records production already wrote, with a
verdict by a rule fixed before the results. No model calls, no API calls and
no network: the records come from logs/artifacts (analyze_results.py
--fetch-artifacts downloads them) and the questions and outcomes from the
caches that `forecast_replay.py prepare` writes, as in live_score.py. A round
whose cache is missing, or a question without an outcome in it, is skipped.

Usage:
    uv run python shadow_board.py --round 33132:logs/replay_r3 --round 33135:logs/replay_r4 \
        --round 33121:logs/replay_fall [--records logs/artifacts] [--out logs/shadow_board] \
        [--titular today | --titular NAME@YYYY-MM-DD | --titular NAME:GROUP[,GROUP]@YYYY-MM-DD ...]

The titular is what production publishes, per question group: `today`
everywhere by default; `NAME@DATE` says production publishes the variant
NAME on every group it changes since DATE, and `NAME:GROUP,...@DATE` only on
those groups (binary, multiple_choice, numeric+discrete). --titular repeats,
one variant per group and date: a later one replaces the earlier on that
group, and the challengers are built on the latest (variants.py, "The base").

Writes <out>/board.md (the tables, also printed) and <out>/board.json (every
question's scores and the rows of the tables, strict JSON: no NaN).

Assembly proof. The variant production published on each question (its
group's titular from the promotion on, today's pool before) is rebuilt
from the member records and compared with the forecast Metaculus holds for the bot. A
question passes when the two match within live_score's tolerance and their
scores differ by at most ZERO_POINTS (in the current pooling the difference
is 0.0). The board prints the count on every question read and on the
verdict window (the questions at least one row counts, the only ones a
verdict reads); with fewer than PROOF_SHARE of the window
passing it gives no verdict: the rebuilt pool would not be measuring what
production does. Every comparison uses only the questions that pass. On a
question where AGENT_ALONE published the agent alone (bot.py), the agent's
record is the only member one, so today rebuilds that, and the members left
out (recorded as "benched") feed the variants that choose who answers
(variants.py).

The rule (livro_caixa.md, 5.5, data/resultados_2026-11-29; fixed on
2026-11-29, before this board read any question):

  For each challenger C against the titular T, by question type (one
  verdict for each group C changes), only on questions that did not choose
  C: published from C's clean_since on, or with an outcome entered on
  Metaculus after the last day read to choose C (variants.read_until); and
  the same for T (the luck that chose T would count against C). The outcome
  half was added on 2026-12-30. Counting by publication alone kept the
  questions that resolve fast and dropped the ones already open at the
  choice, whose outcomes nobody had read either: narrow_market_0.69 showed 5
  changed questions of 37, all small, and a loss of 71 points on one
  published before the choice and resolved after it was left out. Changed on 2026-12-09: the
  start was T's promotion day, which reset every challenger at each
  promotion; both are rebuilt from the same records on every question, so
  the questions before the promotion compare them too.
  - too few data: fewer than MIN_N questions (MIN_N_FREE for a free variant,
    since 2026-12-09) or fewer than MIN_DAYS opening days.
  - promote: P(gain > 0) at least PROMOTE[cost] (0.6 free, 0.8 paid), the
    largest single win at most MAX_WIN_SHARE of the summed positive gains,
    and (since 2026-12-09) the largest single loss at most MAX_LOSS_SHARE of
    them;
    of several in one mechanism of one group, only the one with the largest
    posterior mean gain (livro_caixa.md, 4.4: levers of one mechanism do not
    add up). A group publishes one variant, so of promotions of different
    mechanisms in one group only the largest stays too: their sum is a
    forecast no variant computes, and the board never scored it.
  - demote: P(gain > 0) at most DEMOTE. For a challenger, it falls behind
    the titular; for a titular promoted on a date (--titular NAME@DATE),
    compared on the questions of its group since then with `today`, which
    stays computed, production goes back to `today` there.
  - keep: anything in between (no change on a tie).

The verdict is a proposal for whoever runs production; this script changes
nothing there.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import sys
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone

# This board never calls an API: analyze_results (imported by the replay
# modules) reads the Metaculus token at import, and litellm would download
# its price table at import.
os.environ.setdefault("METACULUS_TOKEN", "offline")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import numpy as np  # noqa: E402

import live_score as ls  # noqa: E402
import variants as vs  # noqa: E402

MIN_N, MIN_DAYS = 20, 3
# Free variants re-pool the same recorded answers, so their difference with
# the titular carries no draw noise, and the skeptical prior already shrinks a
# small sample hard: 12 questions on 3 opening days are enough to read them
# (2026-12-09: at 20, with numeric questions resolving weeks after they open,
# no free numeric variant could be read before January).
MIN_N_FREE = 12
PROMOTE = {"free": 0.6, "paid": 0.8}
DEMOTE = 0.3
MAX_WIN_SHARE = 0.5
# The worst case: a promotion also needs the largest single loss to be at
# most this share of the summed gains, so one bad question cannot erase the
# gain (2026-12-09).
MAX_LOSS_SHARE = 0.5
MIN_BLOCKS, FEW_BLOCKS_FACTOR = 5, 1.5
PROOF_SHARE = 0.95
ZERO_POINTS = 0.01  # a score difference this small is rounding in the published values
TOLERANCE = {"binary": 0.0051}  # live_score's: largest gap between values; 0.011 for the other types
KINDS = ("binary", "multiple_choice", "numeric", "discrete")
OUT = os.path.join("logs", "shadow_board")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def block_error(d: list[float], days: list[str]) -> float:
    """
    Standard error of the mean of d. Questions that opened on the same day
    share the news and resolve together, so they are not independent; with
    MIN_BLOCKS or more opening days the error comes from the variance between
    those blocks (the cluster-robust error of a mean, blocks of unequal size
    allowed); with fewer, 1.5 times the per-question error (livro_caixa.md, 5.5).
    """
    a = np.asarray(d, dtype=float)
    n, m = len(a), float(a.mean())
    groups: dict[str, float] = {}
    for v, day in zip(a, days):
        groups[day] = groups.get(day, 0.0) + (float(v) - m)
    g = len(groups)
    if g >= MIN_BLOCKS:
        return math.sqrt(g / (g - 1) * sum(s * s for s in groups.values())) / n
    return FEW_BLOCKS_FACTOR * float(a.std(ddof=1)) / math.sqrt(n)


def posterior(d: list[float], days: list[str], tau: float) -> tuple[float, float, float]:
    """
    (P(gain > 0), posterior mean of the gain, the error s used), nan without
    two questions.

    The skeptical prior: the true gain theta of a variant over the titular,
    in points per question, is N(0, tau^2) before any data. A variant is as
    likely to lose as to win, and gains much beyond tau are unlikely: across
    the 39 levers this project measured, the spread of true effects came out
    at 0 to 0.46 points per question beyond the measurement error, and large
    first measurements kept about 20% when repeated (livro_caixa.md, 3.3 and
    3.4). Each variant carries its tau (variants.py): 0.5 for a parameter, a
    weight or a fixed post-processing step, 1 for a change of who answers.

    The measured mean m is taken as N(theta, s^2), s from block_error. No
    draw noise is added: every variant here re-pools the same recorded
    answers, so the sampling of the answers cancels in the difference
    (livro_caixa.md, 1). A normal prior and a normal likelihood give the
    posterior N(B m, B s^2), B = tau^2 / (tau^2 + s^2): the measured gain
    shrunk toward zero, more so when s is large next to tau. P = Phi(B m / (sqrt(B) s)).
    """
    if len(d) < 2:
        return math.nan, math.nan, math.nan
    m = float(np.mean(d))
    s = block_error(d, days)
    if s == 0:
        return (0.5 if m == 0 else 1.0 if m > 0 else 0.0), m, 0.0
    b = tau * tau / (tau * tau + s * s)
    return phi(b * m / (math.sqrt(b) * s)), b * m, s


def win_share(d: list[float]) -> float | None:
    """The largest single gain as a share of the summed positive gains; None without a gain."""
    wins = [v for v in d if v > 1e-9]
    return max(wins) / sum(wins) if wins else None


def loss_share(d: list[float]) -> float | None:
    """The largest single loss as a share of the summed positive gains; None without a gain."""
    wins = sum(v for v in d if v > 1e-9)
    losses = [-v for v in d if v < -1e-9]
    if not wins:
        return None
    return max(losses) / wins if losses else 0.0


def verdict(row: dict, cost: str) -> str:
    if row["n"] < (MIN_N_FREE if cost == "free" else MIN_N) or row["days"] < MIN_DAYS:
        return "too few data"
    if row["p"] >= PROMOTE[cost]:
        if row["win_share"] is None or row["win_share"] > MAX_WIN_SHARE:
            return "keep (largest win above half the gain)"
        if row.get("loss_share") is not None and row["loss_share"] > MAX_LOSS_SHARE:
            return "keep (largest loss above half the gain)"
        return "promote"
    if row["p"] <= DEMOTE:
        return "demote"
    return "keep"


# ---------------------------------------------------------------------------
# Questions and scores
# ---------------------------------------------------------------------------


def day_of(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).date().isoformat()


def start_of(day: str) -> float:
    return datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()


def data_records(rows: list[dict], published_at: float) -> dict[str, dict]:
    """
    The latest "data" record per model (implied_vol.py writes one) of the
    run behind the published forecast, in the window the member records
    come from: written before the forecast was published, so a variant that
    reads it uses nothing published later.
    """
    out: dict[str, dict] = {}
    for r in rows:
        if r.get("role") == "data" and published_at - ls.BEFORE_S <= r["t"] <= published_at + ls.AFTER_S:
            if r["model"] not in out or r["t"] > out[r["model"]]["t"]:
                out[r["model"]] = r
    return out


def build_cases(rounds: list[str], records: dict) -> tuple[list[vs.Case], list[dict], list[str]]:
    """(cases, skipped questions, notes) from `project:folder` round specs; a folder without a cache is a note."""
    import forecast_replay as fr

    cases, skipped, notes, seen = [], [], [], set()
    for spec in rounds:
        project, folder = spec.split(":", 1)
        if not os.path.isdir(os.path.join(folder, "cache")):
            notes.append(f"round {project}: no cache at {folder}, skipped")
            continue
        rows = ls.load_round(folder)
        notes.append(f"round {project}: {len(rows)} resolved questions the bot forecast in {folder}")
        for row in rows:
            if row["type"] not in KINDS or row["post_id"] in seen:
                continue
            seen.add(row["post_id"])
            members, shadows, note = ls.pick_records(records.get(row["post_id"], {}), row["published_at"])
            # With AGENT_ALONE the members left out of the published forecast.
            benched = ls.pick_benched(records.get(row["post_id"], {}), note, row["published_at"])
            if not members:
                skipped.append({"project": project, "post_id": row["post_id"], "type": row["type"],
                                "skip": "no records", "why": note})
                continue
            try:
                question = fr.question_object(row)
                integer = ls.counts_in_steps(row["type"], question)
            except Exception as exc:  # noqa: BLE001 - one unreadable cached post must not sink the board
                skipped.append({"project": project, "post_id": row["post_id"], "type": row["type"],
                                "skip": "unreadable", "why": f"{type(exc).__name__}: {exc}"})
                continue
            cases.append(vs.Case(
                project=project, row=row, question=question, integer=integer,
                members={m: r["forecast"] for m, r in members.items()},
                shadows={m: r["forecast"] for m, r in shadows.items()},
                benched={m: r["forecast"] for m, r in benched.items()},
                texts={m: r[vs.TEXT_KEY] for m, r in {**members, **benched}.items() if r.get(vs.TEXT_KEY)},
                data=data_records(records.get(row["post_id"], {}).get(note, []), row["published_at"]),
            ))
    return cases, skipped, notes


async def score_case(case: vs.Case, chosen: tuple[vs.Variant, ...]) -> dict:
    """Every variant's score on one question, the reason a variant is missing, and the published forecast's score."""
    q_json = case.row["post_json"]["question"]
    opened = q_json.get("open_time")
    settled = q_json.get("resolution_set_time") or q_json.get("actual_resolve_time")
    item = {
        "project": case.project, "post_id": case.row["post_id"], "type": case.kind, "group": case.group,
        "title": case.row.get("title", ""), "outcome": case.row["outcome"],
        "published_at": case.row["published_at"], "published_day": day_of(case.row["published_at"]),
        "open_day": opened[:10] if opened else day_of(case.row["published_at"]),
        "settled_day": settled[:10] if settled else "",
        "members": sorted(case.members), "benched": sorted(case.benched), "scores": {}, "values": {}, "unavailable": {}, "errors": {},
    }
    for v in chosen:
        if case.group not in v.groups:
            continue
        try:
            values = await vs.build(v, case)
            item["scores"][v.name] = ls.log_score(values, case.row, case.question)
            item["values"][v.name] = values
        except vs.Unavailable as why:
            item["unavailable"][v.name] = str(why)
        except Exception as exc:  # noqa: BLE001 - one unreadable record must not sink the board
            item["errors"][v.name] = f"{type(exc).__name__}: {exc}"
    item["published_values"] = [float(x) for x in (case.row.get("published") or [])]
    try:
        item["published_score"] = ls.log_score(item["published_values"], case.row, case.question)
    except Exception as exc:  # noqa: BLE001 - no published forecast, or one of another shape
        item["published_score"] = None
        item["errors"]["published"] = f"{type(exc).__name__}: {exc}"
    return item


class Titular(dict):
    """
    question group -> (the variant production publishes there now, since
    when); a group not in it publishes today's pool. `chain` keeps, per
    group, every titular it had in order, (variant, since), so a question is
    rebuilt with the one in effect when it was published: on 2026-12-09
    widen_1.05 followed one_pass on numeric questions, and without the chain
    the questions between the two promotions would fail the assembly proof.
    A plain dict works too, as a chain of one.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.chain: dict[str, list[tuple[str, float]]] = {}


def vs_chain(titular: Titular, group: str) -> tuple[str, ...]:
    """The names of the group's titulars, in the order they were promoted."""
    chain = getattr(titular, "chain", {}).get(group)
    return tuple(name for name, _ in chain) if chain else ((titular[group][0],) if group in titular else ())


def titular_of(titular: Titular, group: str) -> tuple[str, float | None]:
    return titular.get(group, (vs.TODAY.name, None))


def published_by(titular: Titular, item: dict) -> str:
    """The variant production published on this question: the titular in effect at its publication, today's pool before any."""
    chain = getattr(titular, "chain", {}).get(item["group"])
    if not chain:
        name, since = titular_of(titular, item["group"])
        chain = [(name, since)] if since is not None else []
    name = vs.TODAY.name
    for variant, since in chain:
        if item["published_at"] >= since:
            name = variant
    return name


def prove(items: list[dict], titular: Titular, window_start: float, in_window: Callable[[dict], bool]) -> dict:
    """
    Marks each question's `match` (the variant production published then,
    rebuilt from the member records, against the forecast Metaculus holds)
    and counts the matches on every question and on the verdict window, the
    questions in_window says some row counts, which are the only ones a
    verdict reads. The board refuses verdicts when the window fails:
    questions from before it can fail for a reason of their own (binary
    questions of early October were pooled by the plain mean, before the
    log-odds mean), and they carry no verdict.
    """
    for i in items:
        name = published_by(titular, i)
        values, pub = i["values"].get(name), i.get("published_values") or []
        gap = score_gap = None
        if values is not None and len(values) == len(pub) and i.get("published_score") is not None:
            gap = max(abs(a - b) for a, b in zip(values, pub))
            score_gap = abs(i["scores"][name] - i["published_score"])
        i["proof"] = {"variant": name, "gap": gap, "score_gap": score_gap,
                      "match": gap is not None and gap <= TOLERANCE.get(i["type"], 0.011) and score_gap <= ZERO_POINTS}

    def count(chosen: list[dict]) -> dict:
        passed = sum(i["proof"]["match"] for i in chosen)
        return {"questions": len(chosen), "passed": passed, "share": passed / len(chosen) if chosen else math.nan,
                "failed": [(i["post_id"], i["type"], i["proof"]["gap"], i["proof"]["score_gap"])
                           for i in chosen if not i["proof"]["match"]]}

    window = count([i for i in items if in_window(i)])
    return {"all": count(items), "window": window, "window_start": day_of(window_start),
            "ok": window["questions"] > 0 and window["share"] >= PROOF_SHARE}


# ---------------------------------------------------------------------------
# The board
# ---------------------------------------------------------------------------


def clean(item: dict, published_from: float, read_until: str) -> bool:
    """
    Whether a question is news to a choice: published from `published_from`
    on, or with its outcome entered on Metaculus after the day `read_until`,
    the last one whose outcomes the choice read.
    """
    return item["published_at"] >= published_from or item.get("settled_day", "") > read_until


def counts_for(v: vs.Variant, base: str, since: float | None) -> Callable[[dict], bool]:
    """The questions a challenger's row counts: clean for it and, against a promoted titular, for that titular too."""
    parts = [v] + ([vs.BY_NAME[base]] if since is not None else [])
    return lambda item: all(clean(item, start_of(x.clean_since), x.read_until) for x in parts)


def counts_for_titular(since: float) -> Callable[[dict], bool]:
    """The questions a titular's own row counts: published since its promotion, or resolved after that day."""
    return lambda item: clean(item, since, day_of(since))


def compare(items: list[dict], name: str, base: str, group: str,
            counts: Callable[[dict], bool] | None) -> tuple[list[float], list[str]]:
    """Paired differences name - base, with the opening day of each question, on the matched questions of `group` that `counts` takes (None: all)."""
    d, days = [], []
    for i in items:
        if not i["proof"]["match"] or i["group"] != group:
            continue
        if counts is not None and not counts(i):
            continue
        if name in i["scores"] and base in i["scores"]:
            d.append(i["scores"][name] - i["scores"][base])
            days.append(i["open_day"])
    return d, days


def challenges(chosen: tuple[vs.Variant, ...], titular: Titular) -> list[tuple[vs.Variant, str, str, float]]:
    """
    (challenger, group, the titular there, first publication day read) for
    every group each variant changes, its own titular group aside. A
    challenger reads from its own clean_since or the titular's, whichever is
    later: only the questions that chose the titular carry its luck, and
    those end at its clean_since. Questions published earlier whose outcome
    came after both choices count too (counts_for). A titular that a later one replaced is no
    challenger: the titular's own row already compares the two. Both forecasts are rebuilt from the same
    member records on every question, so the ones published before the
    promotion compare them as well. Until 2026-12-09 the start was the
    promotion day itself, which put every challenger's clock back to zero at
    each promotion (no numeric challenger had a resolved question to read).
    """
    out = []
    for v in chosen:
        if v.name == vs.TODAY.name:
            continue  # today against a promoted titular is the titular's own row
        for g in v.groups:
            base, since = titular_of(titular, g)
            if v.name == base or v.name in vs_chain(titular, g):
                continue
            start = start_of(v.clean_since)
            if since is not None:
                start = max(start, start_of(vs.BY_NAME[base].clean_since))
            out.append((v, g, base, start))
    return out


def by_outcome(items: list[dict], name: str, base: str, group: str, start: float, counts: Callable[[dict], bool]) -> int:
    """How many of a row's questions were published before its From day and count by the date of their outcome."""
    return len(compare(items, name, base, group, lambda i: i["published_at"] < start and counts(i))[0])


def stats_row(v: vs.Variant, group: str, base: str, start: float, d: list[float], days: list[str], late: int = 0) -> dict:
    mean, lo, hi = ls.ci90(d)
    p, post, s = posterior(d, days, v.tau) if d else (math.nan, math.nan, math.nan)
    return {"variant": v.name, "group": group, "against": base, "mechanism": v.mechanism_in(group), "cost": v.cost,
            "tau": v.tau, "clean_since": v.clean_since, "read_until": v.read_until, "from": day_of(start),
            "n": len(d), "by_outcome": late, "days": len(set(days)),
            "mean": mean, "lo": lo, "hi": hi, "p": p, "posterior_mean": post, "s": s,
            "win_share": win_share(d), "loss_share": loss_share(d),
            "better": sum(x > 1e-9 for x in d), "worse": sum(x < -1e-9 for x in d)}


def contest(rows: list[dict], key, why) -> None:
    """
    Of the rows promoted under one key, only the one with the largest gain
    expected after the shrinkage (posterior mean) stays promoted: they all
    cleared the bar on P. why(key) says where the winner is ahead.
    """
    for k in {key(r) for r in rows}:
        up = sorted((r for r in rows if key(r) == k and r["verdict"] == "promote"),
                    key=lambda r: (r["posterior_mean"], r["p"]), reverse=True)
        for r in up[1:]:
            r["verdict"] = f"keep ({up[0]['variant']} ahead {why(k)})"


def board(items: list[dict], chosen: tuple[vs.Variant, ...], titular: Titular, proof: dict) -> list[dict]:
    """
    One row per challenger and question group against that group's titular,
    and first each promoted titular's own row against today.
    """
    rows = []
    for v, g, base, start in challenges(chosen, titular):
        counts = counts_for(v, base, titular_of(titular, g)[1])
        d, days = compare(items, v.name, base, g, counts)
        row = stats_row(v, g, base, start, d, days, by_outcome(items, v.name, base, g, start, counts))
        row["verdict"] = verdict(row, v.cost)
        if row["n"] and not row["better"] and not row["worse"]:
            row["verdict"] = "no question changed"
        rows.append(row)
    # One per mechanism of a group (livro_caixa.md, 4.4), then one per group,
    # which publishes a single variant.
    contest(rows, lambda r: (r["mechanism"], r["group"]), lambda k: f"in {k[0]}")
    contest(rows, lambda r: r["group"], lambda g: f"on {g}, which publishes one variant")
    own = []
    for g, (name, since) in sorted(titular.items()):
        v = vs.BY_NAME[name]
        counts = counts_for_titular(since)
        d, days = compare(items, name, vs.TODAY.name, g, counts)
        row = stats_row(v, g, vs.TODAY.name, since, d, days, by_outcome(items, name, vs.TODAY.name, g, since, counts))
        row["verdict"] = verdict(row, v.cost)
        if row["verdict"] == "demote":
            row["verdict"] = f"demote (back to {vs.TODAY.name})"
        elif row["verdict"] != "too few data":
            row["verdict"] = "keep"  # a titular is not promoted again
        own.append(row)
    rows = own + rows
    if proof["window"]["questions"] and not proof["ok"]:
        for r in rows:
            r["verdict"] = "no verdict (assembly proof failed)"
    return rows


def window_start(chosen: tuple[vs.Variant, ...], titular: Titular) -> float:
    """The first day any verdict reads: the earliest start of a challenger's row, or of a titular's own."""
    days = [start for _, _, _, start in challenges(chosen, titular)] + [since for _, since in titular.values()]
    return min(days) if days else start_of(vs.SELECTION_END)


def verdict_window(chosen: tuple[vs.Variant, ...], titular: Titular) -> Callable[[dict], bool]:
    """Whether at least one row of the board counts a question."""
    rows = [(g, counts_for(v, base, titular_of(titular, g)[1])) for v, g, base, _ in challenges(chosen, titular)]
    rows += [(g, counts_for_titular(since)) for g, (_, since) in titular.items()]
    return lambda item: any(g == item["group"] and counts(item) for g, counts in rows)


def reference(items: list[dict], chosen: tuple[vs.Variant, ...], titular: Titular) -> list[dict]:
    """Every matched question, the ones that chose each variant included: for context, never for a verdict."""
    out = []
    by_variant: dict[str, list[tuple[str, str]]] = {}
    for v, g, base, _ in challenges(chosen, titular):
        by_variant.setdefault(v.name, []).append((g, base))
    for name, parts in by_variant.items():
        per_group = [(g, compare(items, name, base, g, None)) for g, base in parts]
        if len(per_group) > 1:
            per_group.insert(0, ("all its groups", ([x for _, (d, _) in per_group for x in d],
                                                    [x for _, (_, days) in per_group for x in days])))
        for label, (d, days) in per_group:
            mean, lo, hi = ls.ci90(d)
            out.append({"variant": name, "groups": label, "n": len(d), "days": len(set(days)), "mean": mean,
                        "lo": lo, "hi": hi, "better": sum(x > 1e-9 for x in d), "worse": sum(x < -1e-9 for x in d)})
    return out


def missing(items: list[dict], chosen: tuple[vs.Variant, ...]) -> list[tuple[str, str, int]]:
    """(variant, reason, questions) for the variants not computed on matched questions of their groups."""
    counts: Counter = Counter()
    for i in items:
        if not i["proof"]["match"]:
            continue
        for name, why in list(i["unavailable"].items()) + [(n, f"error: {e}") for n, e in i["errors"].items() if n != "published"]:
            counts[(name, why)] += 1
    order = {v.name: k for k, v in enumerate(chosen)}
    return sorted(((n, w, c) for (n, w), c in counts.items()), key=lambda t: (order.get(t[0], 99), -t[2]))


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def fmt_mean(r: dict) -> str:
    if not r["n"]:
        return "no question"
    if r["n"] < 2:
        return f"{r['mean']:+.2f} (n=1)"
    return f"{r['mean']:+.2f} [{r['lo']:+.2f}; {r['hi']:+.2f}]"


def fmt_p(r: dict) -> str:
    return "n/a" if math.isnan(r["p"]) else f"{r['p']:.2f} (tau {r['tau']:g})"


def fmt_share(r: dict) -> str:
    return "n/a" if r["win_share"] is None else f"{r['win_share']:.0%}"


def titular_label(titular: Titular) -> str:
    if not titular:
        return vs.TODAY.name
    parts = []
    for g, (name, since) in sorted(titular.items()):
        before = [f"{n} from {day_of(s)}" for n, s in getattr(titular, "chain", {}).get(g, [])[:-1]]
        parts.append(f"{name} on {g} since {day_of(since)}" + (f" (after {', '.join(before)})" if before else ""))
    return "; ".join(parts) + f"; {vs.TODAY.name} elsewhere"


def render(notes: list[str], skipped: list[dict], proof: dict, rows: list[dict], ref: list[dict],
           gaps: list[tuple[str, str, int]], titular: Titular, run_at: str) -> str:
    lines = [f"# Shadow board, {run_at}", ""]
    lines += [f"- {n}" for n in notes]
    no_records = [s for s in skipped if s.get("skip") != "unreadable"]
    unreadable = [s for s in skipped if s.get("skip") == "unreadable"]
    lines.append(f"- {len(no_records)} resolved questions without member records near the published forecast, left out")
    if unreadable:
        shown = ", ".join(f"{s['post_id']} ({s['why']})" for s in unreadable[:6])
        lines.append(f"- {len(unreadable)} cached posts the library could not read, left out: {shown}"
                     f"{' ...' if len(unreadable) > 6 else ''}")
    lines.append("")

    def share(c: dict) -> str:
        return f"{c['passed']} of {c['questions']} questions" + (f" ({c['share']:.1%})" if c["questions"] else "")

    w = proof["window"]
    if not w["questions"]:
        state = "no question in it yet, so nothing to prove and no verdict can pass the minimum."
    else:
        state = "passed: verdicts below." if proof["ok"] else "FAILED: no verdict is given."
    lines.append(f"Assembly proof, the titular rebuilt from the member records against the published forecast "
                 f"(equal within live_score's tolerance and with the score {ZERO_POINTS} points apart at most; "
                 f"required on {PROOF_SHARE:.0%} of the verdict window):")
    lines.append(f"- verdict window, questions published from {proof['window_start']} on or resolved after the choice: "
                 f"{share(w)}; {state}")
    lines.append(f"- every question read: {share(proof['all'])}")
    failed = w["failed"] or proof["all"]["failed"]
    if failed:
        shown = ", ".join(f"{p} {k} gap {'n/a' if g is None else f'{g:.4f}'} score {'n/a' if s is None else f'{s:.3f}'}"
                          for p, k, g, s in failed[:12])
        where = "in the window" if w["failed"] else "before the window"
        lines.append(f"- not matching {where}: {shown}{' ...' if len(failed) > 12 else ''}")
    lines += ["", f"## Challengers against the titular ({titular_label(titular)}), questions that did not choose them", "",
              "| Variant | Group | Mechanism | Cost | From | n | Opening days | Changed | Mean vs titular [90% CI] "
              "| P(gain > 0) | Largest win share | Verdict |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        own = r["variant"] == titular_of(titular, r["group"])[0]
        name = f"{r['variant']} (titular, against {r['against']})" if own else r["variant"]
        n = f"{r['n']} ({r['by_outcome']} by outcome)" if r["by_outcome"] else r["n"]
        lines.append(f"| {name} | {r['group']} | {r['mechanism']} | {r['cost']} | {r['from']} | {n} | {r['days']} | "
                     f"{r['better'] + r['worse']} | {fmt_mean(r)} | {fmt_p(r)} | {fmt_share(r)} | {r['verdict']} |")
    lines += ["", "Each row reads the questions of its group published from its From day on (the variant's clean_since, "
              "or the titular's when later) and the ones published before whose outcome came after the choice, counted "
              "apart as \"by outcome\". Rule: at least "
              f"{MIN_N_FREE} (free) or {MIN_N} (paid) questions on {MIN_DAYS} opening days; promote at P of "
              f"{PROMOTE['free']} (free) or {PROMOTE['paid']} (paid) with the largest win and the largest loss each at "
              f"most {MAX_WIN_SHARE:.0%} of the summed gains, one per mechanism "
              "of a group and one per group (the largest posterior mean); "
              f"demote at P of {DEMOTE} or less. CI: paired bootstrap by question, seed 0.", ""]
    lines += ["## Every matched question, the ones that chose the variants included (context only, no verdict)", "",
              "| Variant | Groups | n | Opening days | Mean vs titular [90% CI] | Better / worse |", "|---|---|---|---|---|---|"]
    for r in ref:
        lines.append(f"| {r['variant']} | {r['groups']} | {r['n']} | {r['days']} | {fmt_mean(r)} | {r['better']} / {r['worse']} |")
    lines += ["", "## Not computed, on matched questions of the variant's groups", ""]
    if gaps:
        lines += ["| Variant | Reason | Questions |", "|---|---|---|"]
        lines += [f"| {n} | {w} | {c} |" for n, w, c in gaps]
    else:
        lines.append("Every variant was computed on every matched question of its groups.")
    return "\n".join(lines) + "\n"


def parse_titular(specs: str | list[str]) -> Titular:
    """
    The titular from --titular values: 'today', 'NAME@DATE' (NAME on every
    group it changes) or 'NAME:GROUP[,GROUP]@DATE' (on those). DATE is a day
    (YYYY-MM-DD) or a UTC moment (YYYY-MM-DDTHH:MM). A group takes one
    variant at a time; a later date puts a new titular after the earlier one
    (the chain), and the latest is the one challengers face.
    """
    titular = Titular()
    for spec in [specs] if isinstance(specs, str) else specs:
        head, _, day = spec.partition("@")
        name, _, listed = head.partition(":")
        if name not in vs.BY_NAME:
            raise SystemExit(f"--titular: unknown variant {name!r}; known: {', '.join(vs.BY_NAME)}")
        if name == vs.TODAY.name:
            if day or listed:
                raise SystemExit("--titular: today is the default on every group and takes no date or group")
            continue
        if not day:
            raise SystemExit("--titular: a promoted variant needs the date production started publishing it, NAME@YYYY-MM-DD")
        v = vs.BY_NAME[name]
        groups = [g.strip() for g in listed.split(",") if g.strip()] if listed else list(v.groups)
        for g in groups:
            if g not in v.groups:
                raise SystemExit(f"--titular: {name} does not change {g!r}; its groups: {', '.join(v.groups)}")
            since = start_of(day)
            chain = titular.chain.setdefault(g, [])
            if any(s == since for _, s in chain):
                raise SystemExit(f"--titular: {g} has two titulars from the same moment; a group publishes one variant at a time")
            chain.append((name, since))
            chain.sort(key=lambda t: t[1])
            titular[g] = chain[-1]
    return titular


async def run(rounds: list[str], records_root: str, titular_spec: str | list[str]) -> dict:
    titular = parse_titular(titular_spec)
    records = ls.load_records(records_root)
    cases, skipped, notes = build_cases(rounds, records)
    notes.insert(0, f"records: {len(records)} posts in {records_root}")
    with vs.publishing({g: vs_chain(titular, g) for g in titular}):
        items = [await score_case(case, vs.VARIANTS) for case in cases]
    proof = prove(items, titular, window_start(vs.VARIANTS, titular), verdict_window(vs.VARIANTS, titular))
    rows = board(items, vs.VARIANTS, titular, proof)
    ref = reference(items, vs.VARIANTS, titular)
    gaps = missing(items, vs.VARIANTS)
    run_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    md = render(notes, skipped, proof, rows, ref, gaps, titular, run_at)
    for i in items:
        i.pop("values", None)
    return {"markdown": md, "titular": {g: {"variant": n, "since": day_of(s)} for g, (n, s) in titular.items()},
            "proof": proof, "rows": rows, "reference": ref, "missing": gaps, "skipped": skipped, "items": items}


def plain(obj):
    """
    obj with nan and the infinities as None and numpy scalars as Python
    ones: board.json is read by other steps (livro_caixa.md, 5.4), and NaN
    is not JSON (jq and JSON.parse refuse it).
    """
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj


def dump_json(result: dict) -> str:
    """board.json: everything but the markdown, strict JSON (a nan left anywhere raises instead of writing NaN)."""
    return json.dumps(plain({k: v for k, v in result.items() if k != "markdown"}), ensure_ascii=False, indent=1,
                      allow_nan=False, default=str)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--round", action="append", default=[], help="project:prepared replay folder (holding cache/post_*.json)")
    parser.add_argument("--records", default=os.path.join("logs", "artifacts"), help="folder of the runs' forecasts.jsonl")
    parser.add_argument("--out", default=OUT, help="where board.md and board.json go")
    parser.add_argument("--titular", action="append", default=[],
                        help="what production publishes: today (the default), NAME@YYYY-MM-DD for a variant promoted on "
                             "that date on every group it changes, NAME:GROUP[,GROUP]@YYYY-MM-DD on those groups; "
                             "repeat it for variants of different groups")
    args = parser.parse_args()
    if not args.round:
        parser.error("give --round (one or more)")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.disable(logging.WARNING)
    result = asyncio.run(run(args.round, args.records, args.titular or [vs.TODAY.name]))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "board.md"), "w", encoding="utf-8") as fh:
        fh.write(result["markdown"])
    with open(os.path.join(args.out, "board.json"), "w", encoding="utf-8") as fh:
        fh.write(dump_json(result))
    print(result["markdown"])


if __name__ == "__main__":
    main()
