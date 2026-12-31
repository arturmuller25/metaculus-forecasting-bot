"""
Turns problems that a run hides into a GitHub issue assigned to the repository
owner, so they arrive by email. The loop in forecast.yml swallows failed
iterations on purpose and the run ends green: on 2026-11-03 the Anthropic
credit ran out, every Market Pulse and Animal Futures question failed for 11
days, and nothing was notified.

Reads the bot's console output (the workflow tees it to logs/run_output.txt)
and the coverage check's output, and opens one issue per problem found:

- the Anthropic credit is exhausted;
- the OpenRouter key is out of credit, or below ALERT_KEY_BELOW dollars (default 40);
- a tournament mode failed on every question it tried in this run;
- the agentic forecaster failed as a member at least 5 times in this run;
- the agent's API failed at least 3 times in this run and Claude Code answered in its place;
- the Claude Code forecasters reached the Claude subscription's usage limit;
- the Claude Code CLI rejected its credential (a revoked or invalid token);
- questions closed without a forecast (coverage_check.py).

watch.py, run every 30 minutes by watch.yml, opens its issues through the same
functions (watch_alerts, open_issues):

- questions open for a while without a forecast, while they still take one;
- a forecast run in progress for over 330 minutes while such questions wait.

An issue that is already open for the same problem is left alone, so a problem
that lasts for days sends one email, and closing the issue re-arms the alert.

Usage:
    uv run python alerts.py logs/run_output.txt [logs/coverage.txt] [--dry-run]
In GitHub Actions it needs GH_TOKEN and the `issues: write` permission.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

from anthropic_credit import CREDIT_PHRASE

PREFIX = "Bot alert: "
SECTION = re.compile(r"Mode\s+: (\w+)")
RESULT = re.compile(r"Questions forecast: (\d+)\. Failures: (\d+)\.")
FAILED = re.compile(r"Failed or unparsable model answers this run: (.+)")
# main._AgentChain logs this when the agent's API call fails for a reason other
# than credit and the question goes to Claude Code: the answer that follows
# keeps the failure out of the FAILED line above.
STAND_IN = re.compile(r"\| WARNING \| agent/\S+ failed \((.*)")
# Warnings only, so the phrase inside a logged research text does not count.
# bot.run_claude_code_shadows and cc_forecaster.py log the first form; a
# Claude Code forecaster failing as a member logs the exception's name.
CC_LIMIT = re.compile(r"\| WARNING \| (?:Claude Code usage limit|.*\bClaudeCodeLimit\b)")
# cc_forecaster.py logs this once per process when the CLI rejects its credential.
CC_CREDENTIAL = re.compile(r"\| WARNING \| Claude Code credential rejected")


def read(path: str) -> list[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().splitlines()
    except OSError:
        return []


def find_alerts(run: list[str], coverage: list[str], key_remaining: float | None, key_floor: float) -> list[tuple[str, str]]:
    """(title, body) per problem seen in this run."""
    alerts: list[tuple[str, str]] = []

    # The phrase is the API's own message (anthropic_credit.py), which main.py
    # also reads to move the agent's seat to Claude Code.
    credit = [line for line in run if CREDIT_PHRASE in line]
    if credit:
        alerts.append((
            "Anthropic credit exhausted",
            f"The Anthropic API refused calls in this run with \"{CREDIT_PHRASE}\" ({len(credit)} log line(s)).\n\n"
            "While it lasts: the agentic forecaster's seat goes to the same agent on Claude Code, on the Claude "
            "subscription (AGENT_FALLBACK), and the reserve model takes the seat when Claude Code cannot answer; "
            "Claude's web search and the Claude member fall back to the OpenRouter key; the Claude-only tournaments "
            "(Market Pulse) are forecast by the same Claude models on Claude Code (CLAUDE_ONLY_FALLBACK), with the "
            "free research sources only. Those Claude Code calls draw on the subscription's usage limits.\n\n"
            "Fix: add credit in the Anthropic Console, or wait for the monthly renewal. Close this issue afterwards.",
        ))

    out_of_credit = any("the OpenRouter key is out of credit" in line for line in run)
    if out_of_credit or (key_remaining is not None and key_remaining < key_floor):
        left = "unknown" if key_remaining is None else f"${key_remaining:.2f}"
        alerts.append((
            "OpenRouter key out of credit" if out_of_credit else f"OpenRouter key below ${key_floor:.0f}",
            f"Credit left on the tournament key: {left}.\n\n"
            "Fix: ask Metaculus for a top-up, or set OPENROUTER_FALLBACK_KEY. Close this issue afterwards.",
        ))

    # Every process the loop starts prints "Mode : <mode>" and ends with one result line.
    mode, by_mode = None, {}
    for line in run:
        m = SECTION.search(line)
        if m:
            mode = m.group(1)
            continue
        m = RESULT.search(line)
        if m and mode:
            by_mode.setdefault(mode, []).append((int(m.group(1)), int(m.group(2))))
            mode = None
    for name, results in by_mode.items():
        tried = [(ok, bad) for ok, bad in results if ok + bad > 0]
        # Without credit the Claude-only modes fail as a consequence: one alert is enough.
        if len(tried) >= 3 and all(ok == 0 for ok, _ in tried) and not credit:
            alerts.append((
                f"{name} failed on every question in a run",
                f"In this run the mode `{name}` was tried {len(tried)} times and forecast no question "
                f"({sum(bad for _, bad in tried)} failures in total). The run still ended as a success.\n\n"
                "Read the run's log for the first error. Close this issue once the mode forecasts again.",
            ))

    agent = 0
    for line in run:
        m = FAILED.search(line)
        if m:
            for name, count in re.findall(r"(agent/\S+ \(member\)): (\d+)", m.group(1)):
                agent += int(count)
    if agent >= 5 and not credit:
        alerts.append((
            "The agent member is failing",
            f"The agentic forecaster failed as a member {agent} times in this run for a reason other than credit "
            "(rate limit, time limit, API error). The reserve model took its seat on those questions.\n\n"
            "Read the run's log for the agent's error lines. Close this issue once it answers again.",
        ))

    # Three, because one numeric question alone makes two (the agent's two runs).
    replaced = [m.group(1) for m in map(STAND_IN.search, run) if m]
    if len(replaced) >= 3 and not credit:
        alerts.append((
            "The agent's API is failing",
            f"The Anthropic API failed the agentic forecaster {len(replaced)} times in this run for a reason other than "
            "credit, and those questions went to the same agent on Claude Code, on the Claude subscription "
            "(AGENT_FALLBACK).\n\n"
            f"Last error: {replaced[-1].split('; claudecode')[0][:300]}\n\n"
            "While it lasts, the questions draw on the subscription's usage limits. If the error does not pass by itself "
            "(a revoked key, a spending limit, a retired model), fix the key or the model. Close this issue once the "
            "API answers again.",
        ))

    limit = [line for line in run if CC_LIMIT.search(line)]
    if limit:
        alerts.append((
            "Claude Code usage limit reached",
            f"The Claude Code CLI reported that the Claude subscription's usage limit was reached ({len(limit)} log "
            "line(s) in this run).\n\n"
            "While it lasts: the Claude Code shadow forecasters stop, and nothing is recorded for them until the limit "
            "resets. The published forecasts do not change (if one of them is the agent member, the reserve model "
            "takes its seat). The run's log has the CLI's message, which names the limit (session, week or model) "
            "and when it resets. If that line says requests are billing to usage credits, calls beyond the plan "
            "were charged: check Settings > Usage on claude.ai.\n\n"
            "The later iterations of the same run make no Claude Code call until the reset (logs/cc_hold.json), but "
            "the next run tries again once: to keep every run off until the reset, set the repository variable "
            "CC_NOT_BEFORE to that time.\n\n"
            "Nothing else to fix unless it repeats: then lower CC_MAX_PARALLEL or drop a Claude Code entry from "
            "SHADOW_MODELS. Close this issue afterwards.",
        ))

    rejected = [line for line in run if CC_CREDENTIAL.search(line)]
    if rejected:
        alerts.append((
            "Claude Code credential rejected",
            f"The Claude Code CLI rejected its credential, the token of the Claude subscription ({len(rejected)} log "
            "line(s) in this run; the run's log has the CLI's message).\n\n"
            "While it lasts: no Claude Code call is made for the rest of the run (logs/cc_hold.json holds the later "
            "iterations), the Claude Code shadows record nothing, a Claude Code member is replaced by its fallback "
            "model, and an agent member on Claude Code by the reserve model. The published forecasts go on.\n\n"
            "Fix, one of the two:\n"
            "- On a machine logged in to the Claude subscription, run `claude setup-token` and save the new token as "
            "the repository secret CLAUDE_CODE_OAUTH_TOKEN (Settings > Secrets and variables > Actions).\n"
            "- Or stop using Claude Code on the runner: take the claudecode entries out of the repository variables "
            "SHADOW_MODELS and ENSEMBLE_MODELS (a member `claudecode/...|<fallback model>` becomes its fallback model "
            "alone; an AGENT_MEMBER_SPEC on claudecode-agent/ goes back to agent/), or delete the secret, which skips "
            "them all.\n\n"
            "Close this issue afterwards.",
        ))

    missed = [line.split("::")[-1].strip() for line in coverage if "without a forecast" in line]
    if missed:
        listing = "\n".join(f"- {line}" for line in missed[:20])
        alerts.append((
            "Questions closed without a forecast",
            f"The coverage check found {len(missed)} question(s) that closed in the last hours without a forecast:\n\n"
            f"{listing}\n\nClose this issue after checking the cause.",
        ))
    return alerts


def watch_alerts(
    open_lines: list[str],
    minutes: float,
    action: str,
    run: dict | None = None,
    detail: str = "",
    stuck_minutes: float = 330,
) -> list[tuple[str, str]]:
    """
    (title, body) per problem watch.py found: `open_lines` are the questions
    open for over `minutes` without a forecast (coverage_check.describe_gap),
    `action` what watch.decide chose or what came of it, `run` the forecast
    run it is about (url, minutes) and `detail` an error or a workflow state.
    """
    if not open_lines:
        return []
    url = (run or {}).get("url") or "see the Actions tab"
    age = (run or {}).get("minutes")
    age_text = "an unknown time" if age is None else f"{age:.0f} minutes"
    done = {
        "dispatched": "No forecast run was in progress or queued, so the watch started one (mode tournament, publish, "
        "loop). It skips the questions already forecast and queues its own successor; check that it reaches these "
        "questions before they close.",
        "dispatch": "No forecast run is in progress or queued: the watch would start one (dry run).",
        "dispatch_failed": f"No forecast run was in progress or queued, and the watch could not start one ({detail}). "
        "Start forecast.yml by hand (mode tournament, publish, loop) before these questions close.",
        "running": f"A forecast run is in progress ({url}; its job has run for {age_text}), so the watch started "
        "nothing: its next iteration should forecast them. If they stay without a forecast, read that run's log for "
        "these questions.",
        "queued": f"A forecast run is queued ({url}) and starts when the current one ends, so the watch started nothing.",
        "stuck": f"A forecast run has been in progress for {age_text} ({url}), past {stuck_minutes:g} minutes: it is probably "
        "hung (see the alert about it). The watch never cancels a run.",
        "unknown": "The watch could not read the forecast runs, so it started nothing. Look at the Actions tab.",
        "inactive": f"The forecast workflow is {detail}, so the watch started nothing. Enable it in the Actions tab "
        "(Forecast, then Enable workflow).",
    }.get(action, f"Watch action: {action}.")
    listing = "\n".join(f"- {line}" for line in open_lines[:20])
    found = [(
        "Questions open without a forecast",
        f"The watch found {len(open_lines)} question(s) open for over {minutes:g} minutes without a forecast of ours:\n\n"
        f"{listing}\n\n{done}\n\nClose this issue after checking the cause.",
    )]
    if action == "stuck":
        found.append((
            f"A forecast run is past {stuck_minutes:g} minutes",
            f"The forecast run {url} has been in progress for {age_text} while questions wait for a forecast. The job's "
            f"limit is 355 minutes and its loop starts no iteration after 280, so it is probably hung, like the run that "
            "let question 45954 close without a forecast on 2026-10-09.\n\n"
            "The watch does not cancel runs. To unblock the queue, cancel that run in the Actions tab: a queued run "
            "then takes over (if none is queued, start forecast.yml with mode tournament, publish and loop). Otherwise "
            "GitHub ends it at 355 minutes. Close this issue afterwards.",
        ))
    return found


def key_left(key: str | None) -> float | None:
    """Dollars left on an OpenRouter key, or None when it has no limit or cannot be read."""
    if not key:
        return None
    import urllib.request

    request = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            remaining = json.load(response).get("data", {}).get("limit_remaining")
    except Exception as exc:  # noqa: BLE001 - an alert must not fail on a network error
        print(f"Could not read the OpenRouter balance: {type(exc).__name__}")
        return None
    return None if remaining is None else float(remaining)


def gh(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")


def open_titles() -> set[str] | None:
    """Titles of the alert issues already open, or None when they cannot be listed."""
    result = gh("issue", "list", "--state", "open", "--limit", "100", "--json", "title")
    if result.returncode != 0:
        print(f"Could not list issues: {result.stderr.strip()[:300]}")
        return None
    return {issue["title"] for issue in json.loads(result.stdout or "[]")}


def open_issues(alerts: list[tuple[str, str]], dry_run: bool = False) -> None:
    """
    Opens one issue per (title, body), assigned to the repository owner and
    linked to this run, unless an open issue has the same title. Exits with 1
    when the open issues cannot be listed. With dry_run it only prints them.
    """
    run_url = ""
    if os.getenv("GITHUB_RUN_ID"):
        run_url = f"{os.getenv('GITHUB_SERVER_URL', 'https://github.com')}/{os.getenv('GITHUB_REPOSITORY')}/actions/runs/{os.getenv('GITHUB_RUN_ID')}"
    existing = set() if dry_run else open_titles()
    owner = os.getenv("GITHUB_REPOSITORY_OWNER", "")
    for title, body in alerts:
        full = PREFIX + title
        if run_url:
            body += f"\n\nRun: {run_url}"
        if dry_run:
            print(f"--- would open: {full}\n{body}\n")
            continue
        if existing is None:
            sys.exit(1)
        if full in existing:
            print(f"Already open: {full}")
            continue
        command = ["issue", "create", "--title", full, "--body", body]
        if owner:
            command += ["--assignee", owner]
        result = gh(*command)
        print(f"Opened: {full} {result.stdout.strip()}" if result.returncode == 0 else f"Could not open {full!r}: {result.stderr.strip()[:300]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_output", help="file with the bot's console output")
    parser.add_argument("coverage", nargs="?", default="", help="file with coverage_check.py's output")
    parser.add_argument("--dry-run", action="store_true", help="print the issues instead of opening them")
    args = parser.parse_args()

    key_remaining = key_left(os.getenv("OPENROUTER_API_KEY"))
    floor = float((os.getenv("ALERT_KEY_BELOW") or "").strip() or 40)

    alerts = find_alerts(read(args.run_output), read(args.coverage) if args.coverage else [], key_remaining, floor)
    if not alerts:
        print("No alerts.")
        return
    open_issues(alerts, args.dry_run)


if __name__ == "__main__":
    main()
