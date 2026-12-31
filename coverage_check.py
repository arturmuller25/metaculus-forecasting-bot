"""
Lists tournament questions that closed recently without a forecast from the
bot, so a gap in the schedule (a GitHub Actions run that never started, a
crash, an exhausted key) shows up instead of passing silently. Uses only the
Metaculus API. In GitHub Actions each miss becomes a warning annotation.

With --open it looks at the questions open now instead, while they still take
forecasts: the ones of the tournaments `main.py --mode tournament` forecasts
(the seasonal tournament and MiniBench) that opened more than MINUTES ago and
have no forecast of ours yet. watch.py runs that check every 30 minutes.

Usage: uv run python coverage_check.py [--hours 24]
       uv run python coverage_check.py --open 40
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import dotenv
import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
dotenv.load_dotenv(".env")

API = "https://www.metaculus.com/api"
TOURNAMENTS = ["minibench", 33121]  # MiniBench and the Fall 2026 FutureEval tournament
SESSION = requests.Session()
SESSION.headers["Authorization"] = f"Token {os.environ['METACULUS_TOKEN']}"

# The open check runs while a forecast run may be publishing on the same
# token: it waits 2 seconds after each call instead of 1, and stops a listing
# at a cap of pages. The API keeps sending a `next` link, and on 2026-11-29 a
# paging loop with no cap made over 3,800 calls on this token.
OPEN_PAUSE_S = 2.0
OPEN_MAX_PAGES = 5


def get(path: str, pause: float = 1.0, **params) -> dict:
    for attempt in range(4):
        r = SESSION.get(f"{API}{path}", params=params, timeout=60)
        if r.status_code == 429:
            time.sleep(15 * (attempt + 1))
            continue
        r.raise_for_status()
        time.sleep(pause)  # the live bot shares the rate limit
        return r.json()
    r.raise_for_status()
    return {}


def posts(max_pages: int | None = None, pause: float = 1.0, **filters) -> list[dict]:
    """
    All pages of a post listing (the API keeps returning a `next` link, so stop
    on a short page), or only the first `max_pages` of them.
    """
    found, limit, offset, pages = [], 100, 0, 0
    while True:
        page = get("/posts/", pause=pause, limit=limit, offset=offset, **filters)["results"]
        found += page
        pages += 1
        if len(page) < limit:
            return found
        if max_pages is not None and pages >= max_pages:
            warn(f"the listing {filters} stopped at the cap of {max_pages} pages ({len(found)} posts)")
            return found
        offset += limit


def closed_at(post: dict) -> datetime | None:
    question = post.get("question") or {}
    stamp = question.get("actual_close_time") or question.get("scheduled_close_time")
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")) if stamp else None


def warn(message: str) -> None:
    print(f"::warning::{message}" if os.getenv("GITHUB_ACTIONS") == "true" else f"WARNING {message}")


def api_time(value) -> datetime | None:
    """An API time (ISO string or epoch seconds) as an aware datetime; None when absent."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, timezone.utc)
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def main_mode_tournaments() -> list:
    """
    The tournaments `main.py --mode tournament` forecasts, read from the
    library as main.py reads them, so a new season moves the open check along
    with the bot. TOURNAMENTS when the library cannot be imported, and none
    with FUTUREEVAL_OFF=1 (main.futureeval_off).
    """
    if (os.getenv("FUTUREEVAL_OFF") or "").strip() == "1":
        return []
    # AI_COMPETITION_IDS (main._ids_from_env) adds a new season by variable.
    seasonal = [int(p.strip()) if p.strip().isdigit() else p.strip()
                for p in (os.getenv("AI_COMPETITION_IDS") or "").split(",") if p.strip()]
    try:
        from forecasting_tools import MetaculusClient

        return (seasonal or [MetaculusClient.CURRENT_AI_COMPETITION_ID]) + [MetaculusClient.CURRENT_MINIBENCH_ID]
    except Exception as exc:  # noqa: BLE001 - the check must still run
        warn(f"could not read the tournaments from forecasting_tools ({type(exc).__name__}: {exc}); using {TOURNAMENTS}")
        return list(TOURNAMENTS)


def questions_of(post: dict) -> list[dict]:
    """The question of a post, or every subquestion of a group; none for a notebook or a conditional."""
    group = post.get("group_of_questions")
    if isinstance(group, dict):
        return [q for q in group.get("questions") or [] if isinstance(q, dict)]
    question = post.get("question")
    return [question] if isinstance(question, dict) else []


def forecast_of_ours(question: dict) -> bool | None:
    """
    Whether the question's my_forecasts block holds a forecast: the field the
    library reads to skip a question already forecast, sent only in a listing
    with with_cp. None when the block is missing.
    """
    block = question.get("my_forecasts")
    if not isinstance(block, dict):
        return None
    return bool(block.get("history") or block.get("latest"))


def open_without_forecast(tournaments: list, minutes: float, now: datetime | None = None) -> tuple[list[dict], int]:
    """
    The questions of `tournaments` that take forecasts now, opened more than
    `minutes` ago and have no forecast of ours, soonest close first; and how
    many questions were open that long. A question whose my_forecasts block is
    missing counts as forecast when its post is in the listing of the posts
    this account forecast (one more listing, made only then). Every call waits
    OPEN_PAUSE_S and every listing stops at OPEN_MAX_PAGES pages.
    """
    now = now or datetime.now(timezone.utc)
    since = now - timedelta(minutes=minutes)
    gaps, checked, me = [], 0, None
    for tournament in tournaments:
        mine = None
        listing = posts(max_pages=OPEN_MAX_PAGES, pause=OPEN_PAUSE_S, tournaments=tournament, statuses="open", with_cp="true")
        for post in listing:
            for question in questions_of(post):
                opened = api_time(question.get("open_time"))
                closes = api_time(question.get("scheduled_close_time"))
                closed_early = api_time(question.get("actual_close_time"))
                # A subquestion's own status can differ from its post's; the
                # library forecasts only the ones whose status is open.
                if question.get("status", "open") != "open" or opened is None or closes is None:
                    continue
                if opened > since or closes <= now or (closed_early is not None and closed_early <= now):
                    continue
                checked += 1
                forecast = forecast_of_ours(question)
                if forecast is None:
                    if mine is None:
                        me = me if me is not None else get("/users/me/", pause=OPEN_PAUSE_S)["id"]
                        mine = {
                            p["id"]
                            for p in posts(
                                max_pages=OPEN_MAX_PAGES, pause=OPEN_PAUSE_S, tournaments=tournament, statuses="open", forecaster_id=me
                            )
                        }
                    forecast = post["id"] in mine
                if forecast:
                    continue
                gaps.append({
                    "post": post["id"],
                    "question": question.get("id"),
                    "title": post.get("title") or question.get("title") or "",
                    "label": (question.get("label") or "").strip(),  # a group's subquestion; empty otherwise
                    "opened": opened,
                    "closes": closes,
                })
    gaps.sort(key=lambda gap: gap["closes"])
    return gaps, checked


def describe_gap(gap: dict, now: datetime) -> str:
    title = gap["title"][:80] + (f" ({gap['label']})" if gap["label"] else "")
    return (
        f"open since {gap['opened']:%Y-%m-%d %H:%M} UTC ({(now - gap['opened']).total_seconds() / 60:.0f} min), "
        f"closes {gap['closes']:%Y-%m-%d %H:%M} UTC ({(gap['closes'] - now).total_seconds() / 60:.0f} min left), "
        f"no forecast yet: https://www.metaculus.com/questions/{gap['post']}/ {title}"
    )


def report_open(gaps: list[dict], checked: int, minutes: float, now: datetime) -> list[str]:
    """Prints the open check (a warning annotation per gap in GitHub Actions) and returns the gap lines."""
    in_actions = os.getenv("GITHUB_ACTIONS") == "true"
    lines = [describe_gap(gap, now) for gap in gaps]
    for line in lines:
        print(f"::warning title=Open question, no forecast yet::{line}" if in_actions else f"OPEN {line}")
    print(f"Open for over {minutes:g} min: {checked - len(gaps)} of {checked} questions forecast.")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Lists recently closed questions the bot did not forecast.")
    parser.add_argument("--hours", type=float, default=24, help="look-back window in hours (default 24)")
    parser.add_argument(
        "--open",
        type=float,
        metavar="MINUTES",
        help="instead, list the questions open now in the tournaments of --mode tournament that opened "
        "more than MINUTES ago without a forecast",
    )
    args = parser.parse_args()

    if args.open is not None:
        now = datetime.now(timezone.utc)
        gaps, checked = open_without_forecast(main_mode_tournaments(), args.open, now)
        report_open(gaps, checked, args.open, now)
        return

    since = datetime.now(timezone.utc) - timedelta(hours=args.hours)
    me = get("/users/me/")["id"]
    in_actions = os.getenv("GITHUB_ACTIONS") == "true"
    checked = missed = 0
    for tournament in main_mode_tournaments():
        statuses = ["closed", "resolved"]
        mine = {p["id"] for p in posts(tournaments=tournament, statuses=statuses, forecaster_id=me)}
        for post in posts(tournaments=tournament, statuses=statuses):
            when = closed_at(post)
            if when is None or when < since:
                continue
            checked += 1
            if post["id"] in mine:
                continue
            missed += 1
            line = (
                f"closed {when:%Y-%m-%d %H:%M} UTC without a forecast: "
                f"https://www.metaculus.com/questions/{post['id']}/ {post.get('title', '')[:80]}"
            )
            print(f"::warning title=Missed question::{line}" if in_actions else f"MISSED {line}")
    print(f"Coverage, last {args.hours:g} h: {checked - missed} of {checked} closed questions forecast.")


if __name__ == "__main__":
    main()
