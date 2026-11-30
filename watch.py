"""
Watches the forecast window. Questions of the seasonal tournament and
MiniBench take forecasts for a few hours only, and the coverage check at the
end of each forecast run finds a miss after the question has closed: on
2026-10-09 a hung run let question 45954 close without a forecast (about 12.8
points lost), and the alert came two hours after the close.

.github/workflows/watch.yml runs this every 30 minutes. It lists the questions
open now that opened more than --minutes ago (default 40) and have no forecast
of ours (coverage_check.open_without_forecast). When there is one:

- it opens an alert issue through alerts.py, as the forecast runs do (one per
  problem, not repeated while open), with ALERTS=1 only;
- when no forecast.yml run is in progress or queued, it starts one with the
  inputs of the production runs (mode=tournament, publish=true, loop=true):
  the bot skips the questions it already forecast, and the run queues its own
  successor, so the chain of runs goes on;
- when a run has been in progress for over 330 minutes (the job's limit is
  355), it only alerts: that run is probably hung, and cancelling it is left
  to a person.

While forecast.yml is disabled by hand (the bot stopped on purpose) it does
nothing. It makes no LLM call, and a few Metaculus API calls per check.

Usage: uv run python watch.py [--minutes 40] [--dry-run]
In GitHub Actions it needs METACULUS_TOKEN, GH_TOKEN, GH_REPO and the
permissions `actions: write` and `issues: write`.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import alerts
import coverage_check

WORKFLOW = "forecast.yml"
# The inputs the owner uses for production runs, the ones forecast.yml's
# "Queue the next run" step passes on.
INPUTS = ("mode=tournament", "publish=true", "loop=true")
# forecast.yml: the loop starts no iteration after 280 minutes, the bot step
# stops at 340 and the job at 355. Past 330 the run is almost surely hung.
STUCK_MINUTES = 330
# Enough for every run that can still be in progress: a run waits in the
# concurrency group for at most one run (up to 6 hours) and then runs for up
# to 6, and cron and the chain create about two runs an hour.
RUNS_PER_PAGE = 100


def gh_json(path: str):
    """A GitHub REST call through gh, as JSON; None when it fails."""
    result = alerts.gh("api", path)
    if result.returncode != 0:
        print(f"gh api {path} failed: {result.stderr.strip()[:300]}")
        return None
    try:
        return json.loads(result.stdout or "null")
    except json.JSONDecodeError:
        print(f"gh api {path} did not return JSON")
        return None


def workflow_state() -> str | None:
    """forecast.yml's state ("active", "disabled_manually", ...); None when it cannot be read."""
    found = gh_json(f"repos/{{owner}}/{{repo}}/actions/workflows/{WORKFLOW}")
    return found.get("state") if isinstance(found, dict) else None


def active_runs(now: datetime) -> list[dict] | None:
    """
    The forecast.yml runs not completed, newest first, as dicts with status,
    url and minutes (how long the run's job has been running; None while
    queued or when unknown). None when the runs cannot be read.

    The age comes from the job's start, not the run's: a run that waits in
    the concurrency group keeps its creation time as run_started_at (run
    43049703239 was created at 15:34 UTC on 2026-11-11 and its job started at
    19:57), so with the run's time every chained run would look hung.
    """
    found = gh_json(f"repos/{{owner}}/{{repo}}/actions/workflows/{WORKFLOW}/runs?per_page={RUNS_PER_PAGE}")
    if not isinstance(found, dict) or not isinstance(found.get("workflow_runs"), list):
        return None
    runs = []
    for run in found["workflow_runs"]:
        status = run.get("status")
        if status == "completed":
            continue
        minutes = None
        if status == "in_progress":
            jobs = gh_json(f"repos/{{owner}}/{{repo}}/actions/runs/{run.get('id')}/jobs")
            jobs = jobs.get("jobs") if isinstance(jobs, dict) else None
            starts = [coverage_check.api_time(job.get("started_at")) for job in jobs or [] if isinstance(job, dict)]
            starts = [start for start in starts if start is not None]
            if starts:
                minutes = (now - min(starts)).total_seconds() / 60
        runs.append({"id": run.get("id"), "status": status, "url": run.get("html_url") or "", "minutes": minutes})
    return runs


def decide(runs: list[dict] | None, stuck_minutes: float = STUCK_MINUTES) -> tuple[str, dict | None]:
    """
    What to do about open questions without a forecast, given active_runs():

    - "unknown": the runs could not be read, so nothing is started;
    - "stuck": a run has been in progress for over stuck_minutes: alert only,
      never cancel, and start nothing (a new run would wait behind it);
    - "running": a run is in progress, and its next iteration should take them;
    - "queued": a run waits in the concurrency group for the current one;
    - "dispatch": nothing is in progress or queued, so a run is started.

    Also returns the run the action is about (None for unknown and dispatch).
    A run whose job start is unknown counts as running, not as stuck.
    """
    if runs is None:
        return "unknown", None
    running = [run for run in runs if run.get("status") == "in_progress"]
    if running:
        oldest = max(running, key=lambda run: run.get("minutes") or 0)
        return ("stuck" if (oldest.get("minutes") or 0) > stuck_minutes else "running"), oldest
    if runs:
        return "queued", runs[0]
    return "dispatch", None


def dispatch() -> str | None:
    """Starts forecast.yml with the production inputs, on this run's branch; None when it worked, else the error."""
    command = ["workflow", "run", WORKFLOW]
    ref = os.getenv("GITHUB_REF_NAME")
    if ref:
        command += ["--ref", ref]
    for value in INPUTS:
        command += ["-f", value]
    result = alerts.gh(*command)
    if result.returncode == 0:
        return None
    return result.stderr.strip()[:300] or f"gh exited with {result.returncode}"


def watch(minutes: float, dry_run: bool = False, now: datetime | None = None) -> None:
    now = now or datetime.now(timezone.utc)
    try:
        gaps, checked = coverage_check.open_without_forecast(coverage_check.main_mode_tournaments(), minutes, now)
    except Exception as exc:  # noqa: BLE001 - a failed listing is not a gap: report it and start nothing
        coverage_check.warn(f"could not list the open questions: {type(exc).__name__}: {exc}")
        return
    lines = coverage_check.report_open(gaps, checked, minutes, now)
    if not lines:
        return

    state = workflow_state()
    if state == "disabled_manually":
        print(f"{WORKFLOW} is disabled by hand, so the bot is stopped on purpose: nothing to do.")
        return
    detail = ""
    if state not in (None, "active"):
        action, run, detail = "inactive", None, state
    else:
        action, run = decide(active_runs(now))
    where = f" ({run['url']})" if run and run.get("url") else ""
    print(f"Forecast runs: {action}{where}")
    if action == "dispatch":
        if dry_run:
            print(f"Dry run: would start {WORKFLOW} with {' '.join(INPUTS)}")
        else:
            error = dispatch()
            action, detail = ("dispatched", "") if error is None else ("dispatch_failed", error)
            print(f"Started {WORKFLOW}." if error is None else f"Could not start {WORKFLOW}: {error}")

    found = alerts.watch_alerts(lines, minutes, action, run, detail, STUCK_MINUTES)
    # Issues in a public repository are public: only with ALERTS=1, as in forecast.yml.
    quiet = dry_run or (os.getenv("ALERTS") or "").strip() != "1"
    if quiet and not dry_run:
        print("ALERTS is not 1, so no issue is opened:")
    alerts.open_issues(found, dry_run=quiet)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--minutes", type=float, default=40, help="a question open longer than this without a forecast is a gap (default 40)")
    parser.add_argument("--dry-run", action="store_true", help="print what would be done: no issue, no new run")
    args = parser.parse_args()
    watch(args.minutes, args.dry_run)


if __name__ == "__main__":
    main()
