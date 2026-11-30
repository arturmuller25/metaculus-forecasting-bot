"""
Offline tests of the window watch: the open check in coverage_check.py, the
decision in watch.py to start a forecast run or not, and the issues it opens
through alerts.py. The Metaculus API and gh are doubles, the imports run from
an empty folder with a dummy token (no .env is read), and a connection to any
host other than this machine fails the run.

Usage: uv run python test_watch.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import types
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

LOCAL = ("127.0.0.1", "::1", "localhost")
_connect, _getaddrinfo = socket.socket.connect, socket.getaddrinfo


def _local_connect(self, address, *args, **kwargs):
    host = address[0] if isinstance(address, tuple) else address
    if host not in LOCAL:
        raise AssertionError(f"a test tried to connect to {address}")
    return _connect(self, address, *args, **kwargs)


def _local_getaddrinfo(host, *args, **kwargs):
    if host not in LOCAL and host is not None:
        raise AssertionError(f"a test tried to resolve {host}")
    return _getaddrinfo(host, *args, **kwargs)


socket.socket.connect = _local_connect
socket.getaddrinfo = _local_getaddrinfo

os.chdir(tempfile.mkdtemp())
os.environ["METACULUS_TOKEN"] = "dummy-token-for-tests"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"  # litellm would download a price list on import
for name in ("GITHUB_ACTIONS", "ALERTS", "GITHUB_RUN_ID", "GITHUB_REF_NAME", "GITHUB_REPOSITORY_OWNER", "GITHUB_REPOSITORY"):
    os.environ.pop(name, None)

import requests  # noqa: E402

import alerts  # noqa: E402
import coverage_check  # noqa: E402
import watch  # noqa: E402

NOW = datetime(2026, 11, 29, 15, 0, tzinfo=timezone.utc)
ME = 308418
LIBRARY_TOURNAMENTS = coverage_check.main_mode_tournaments  # run_watch stubs it


def iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def question(qid: int, opened_ago: float, closes_in: float, forecast: bool | None, status: str = "open", label: str = "") -> dict:
    """Question JSON as the API sends it; forecast None leaves out the my_forecasts block."""
    q = {
        "id": qid,
        "title": f"Question {qid}",
        "status": status,
        "label": label,
        "open_time": iso(NOW - timedelta(minutes=opened_ago)),
        "scheduled_close_time": iso(NOW + timedelta(minutes=closes_in)),
        "actual_close_time": None,
    }
    if forecast is not None:
        q["my_forecasts"] = {
            "history": [{"start_time": 1.0, "end_time": None}] if forecast else [],
            "latest": {"start_time": 1.0, "end_time": None} if forecast else None,
        }
    return q


def single(pid: int, **kwargs) -> dict:
    return {"id": pid, "title": f"Post {pid}", "status": "open", "question": question(pid + 10000, **kwargs)}


def group(pid: int, subquestions: list[dict]) -> dict:
    return {"id": pid, "title": f"Group {pid}", "status": "open", "group_of_questions": {"questions": subquestions}}


FALL = [
    single(1001, opened_ago=60, closes_in=120, forecast=False),  # gap
    single(1002, opened_ago=60, closes_in=120, forecast=True),
    single(1003, opened_ago=10, closes_in=170, forecast=False),  # opened too recently
    group(1004, [
        question(1104, 90, 90, True, label="A"),
        question(1105, 90, 90, False, label="B"),  # gap
        question(1106, 90, 90, False, status="closed", label="C"),  # its own status is not open
    ]),
    single(1005, opened_ago=60, closes_in=150, forecast=None),  # no block, in the forecaster listing
    single(1006, opened_ago=60, closes_in=150, forecast=None),  # gap: no block, not in it
    single(1007, opened_ago=200, closes_in=-5, forecast=False),  # already closed by its schedule
]
MINIBENCH = [single(2001, opened_ago=45, closes_in=30, forecast=False)]  # gap, the soonest close
MINE = {1002, 1004, 1005}


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def sleep(self, seconds: float) -> None:
        self.t += seconds


class Response:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self.payload, self.status_code = payload, status_code

    def json(self) -> dict:
        return self.payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


class FakeApi:
    """Stands in for coverage_check.SESSION. The listings always carry a `next` link, as the API does."""

    def __init__(self, clock: Clock, listings: dict, mine: set, endless: tuple = (), fail: bool = False) -> None:
        self.clock, self.listings, self.mine, self.endless, self.fail = clock, listings, mine, endless, fail
        self.calls: list[tuple[float, str, dict]] = []
        self.headers: dict = {}

    def get(self, url: str, params=None, timeout=None) -> Response:
        params = dict(params or {})
        path = url.replace(coverage_check.API, "")
        self.calls.append((self.clock.t, path, params))
        # Without a page cap the endless listing would page forever: fail instead of hanging.
        assert len(self.calls) <= 50, "a listing kept paging past any cap"
        if self.fail:
            raise requests.ConnectionError("no route to the API in this test")
        if path == "/users/me/":
            return Response({"id": ME})
        assert path == "/posts/", path
        offset, limit = params["offset"], params["limit"]
        next_link = f"{coverage_check.API}/posts/?limit={limit}&offset={offset + limit}"
        if params["tournaments"] in self.endless:
            results = [single(900000 + offset + i, opened_ago=5, closes_in=100, forecast=True) for i in range(limit)]
            return Response({"next": next_link, "previous": None, "results": results})
        source = self.listings.get(params["tournaments"], [])
        if "forecaster_id" in params:
            assert params["forecaster_id"] == ME
            source = [p for p in source if p["id"] in self.mine]
        else:
            # The open check needs my_forecasts, which only comes with with_cp.
            assert params.get("with_cp") == "true", params
        if "statuses" in params and params["statuses"] == "open":
            source = [p for p in source if p.get("status") == "open"]
        return Response({"next": next_link, "previous": None, "results": source[offset : offset + limit]})


def install_api(**kwargs) -> tuple[FakeApi, Clock]:
    clock = Clock()
    api = FakeApi(clock, **kwargs)
    coverage_check.SESSION = api
    coverage_check.time = types.SimpleNamespace(sleep=clock.sleep)
    return api, clock


def done(stdout: str = "", returncode: int = 0, stderr: str = "") -> types.SimpleNamespace:
    return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


class FakeGh:
    """Stands in for alerts.gh and records every command."""

    def __init__(self, state="active", runs=(), jobs=None, open_titles=(), runs_fail=False, dispatch_fail=False) -> None:
        self.state, self.runs, self.jobs = state, list(runs), jobs or {}
        self.open_titles, self.runs_fail, self.dispatch_fail = list(open_titles), runs_fail, dispatch_fail
        self.commands: list[list[str]] = []

    def __call__(self, *args: str) -> types.SimpleNamespace:
        self.commands.append(list(args))
        if args[0] == "api":
            path = args[1]
            assert path.startswith("repos/{owner}/{repo}/actions/"), path
            if path.endswith("/actions/workflows/forecast.yml"):
                return done(json.dumps({"id": 1, "path": ".github/workflows/forecast.yml", "state": self.state}))
            if "/actions/workflows/forecast.yml/runs" in path:
                assert "per_page=100" in path
                if self.runs_fail:
                    return done(returncode=1, stderr="HTTP 503")
                return done(json.dumps({"total_count": len(self.runs), "workflow_runs": self.runs}))
            if path.endswith("/jobs"):
                run_id = int(path.split("/")[-2])
                return done(json.dumps({"total_count": 1, "jobs": self.jobs.get(run_id, [])}))
        if args[:2] == ("workflow", "run"):
            return done(returncode=1, stderr="HTTP 422: dispatch refused") if self.dispatch_fail else done("")
        if args[:2] == ("issue", "list"):
            return done(json.dumps([{"title": title} for title in self.open_titles]))
        if args[:2] == ("issue", "create"):
            return done("https://github.com/owner/repo/issues/7")
        raise AssertionError(f"unexpected gh call: {args}")

    def named(self, *prefix: str) -> list[list[str]]:
        return [c for c in self.commands if tuple(c[: len(prefix)]) == prefix]

    def issues(self) -> list[tuple[str, str]]:
        created = []
        for command in self.named("issue", "create"):
            created.append((command[command.index("--title") + 1], command[command.index("--body") + 1]))
        return created


def run_record(run_id: int, status: str, created_ago_min: float) -> dict:
    created = iso(NOW - timedelta(minutes=created_ago_min))
    return {
        "id": run_id,
        "status": status,
        "conclusion": None,
        "html_url": f"https://github.com/owner/repo/actions/runs/{run_id}",
        "created_at": created,
        "run_started_at": created,  # the creation time, as GitHub sends it for a run that waited in the queue
    }


def job_started(minutes_ago: float) -> list[dict]:
    return [{"name": "forecast", "status": "in_progress", "started_at": iso(NOW - timedelta(minutes=minutes_ago))}]


def run_watch(gh: FakeGh, dry_run: bool = False, alerts_on: bool = True, **api) -> str:
    install_api(**({"listings": {33121: FALL, "minibench": MINIBENCH}, "mine": MINE} | api))
    alerts.gh = gh
    coverage_check.main_mode_tournaments = lambda: [33121, "minibench"]
    os.environ["GITHUB_REF_NAME"] = "main"
    os.environ["GITHUB_REPOSITORY_OWNER"] = "owner"
    if alerts_on:
        os.environ["ALERTS"] = "1"
    else:
        os.environ.pop("ALERTS", None)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        watch.watch(40, dry_run=dry_run, now=NOW)
    return out.getvalue()


DISPATCH = ["workflow", "run", "forecast.yml", "--ref", "main", "-f", "mode=tournament", "-f", "publish=true", "-f", "loop=true"]
OPEN_TITLE = alerts.PREFIX + "Questions open without a forecast"
STUCK_TITLE = alerts.PREFIX + "A forecast run is past 330 minutes"


# ---- the open check -------------------------------------------------------


def test_open_gaps() -> None:
    api, _ = install_api(listings={33121: FALL, "minibench": MINIBENCH}, mine=MINE)
    gaps, checked = coverage_check.open_without_forecast([33121, "minibench"], 40, NOW)
    assert [(g["post"], g["label"]) for g in gaps] == [(2001, ""), (1004, "B"), (1001, ""), (1006, "")], gaps
    assert checked == 7, checked  # 1001, 1002, 1004 A and B, 1005, 1006, 2001
    assert gaps[0]["closes"] == NOW + timedelta(minutes=30)
    # One open listing per tournament, plus /users/me/ and the forecaster
    # listing once, for the tournament where a my_forecasts block was missing.
    paths = [(path, params.get("tournaments"), "forecaster_id" in params) for _, path, params in api.calls]
    assert paths == [
        ("/posts/", 33121, False),
        ("/users/me/", None, False),
        ("/posts/", 33121, True),
        ("/posts/", "minibench", False),
    ], paths
    line = coverage_check.describe_gap(gaps[1], NOW)
    assert line == (
        "open since 2026-11-29 13:30 UTC (90 min), closes 2026-11-29 16:30 UTC (90 min left), "
        "no forecast yet: https://www.metaculus.com/questions/1004/ Group 1004 (B)"
    ), line


def test_one_call_every_two_seconds() -> None:
    api, _ = install_api(listings={33121: FALL, "minibench": MINIBENCH}, mine=MINE)
    coverage_check.open_without_forecast([33121, "minibench"], 40, NOW)
    times = [t for t, _, _ in api.calls]
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert gaps and min(gaps) >= 2.0, gaps


def test_page_cap_on_endless_listing() -> None:
    api, _ = install_api(listings={}, mine=set(), endless=("endless",))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        found = coverage_check.posts(max_pages=5, pause=2.0, tournaments="endless", statuses="open")
    assert len(found) == 500 and len(api.calls) == 5, (len(found), len(api.calls))
    assert "stopped at the cap of 5 pages" in out.getvalue(), out.getvalue()
    # The open check stops there too.
    api, _ = install_api(listings={}, mine=set(), endless=("endless",))
    with contextlib.redirect_stdout(io.StringIO()):
        gaps, checked = coverage_check.open_without_forecast(["endless"], 40, NOW)
    assert len(api.calls) == coverage_check.OPEN_MAX_PAGES == 5, len(api.calls)
    assert gaps == [] and checked == 0


def test_closed_mode_listing_unchanged() -> None:
    # Without max_pages a listing still ends on a short page, with 1 s after each call.
    many = [single(5000 + i, opened_ago=60, closes_in=60, forecast=True) for i in range(250)]
    api, clock = install_api(listings={33121: many}, mine=set())
    found = coverage_check.posts(tournaments=33121, statuses="open", with_cp="true")
    assert len(found) == 250 and len(api.calls) == 3
    assert clock.t == 3.0, clock.t


def test_main_mode_tournaments_follow_the_library() -> None:
    # The same ids main.py's tournament mode reads from the library.
    assert LIBRARY_TOURNAMENTS() == [33121, "minibench"], LIBRARY_TOURNAMENTS()


def test_open_lines_do_not_raise_the_closed_alert() -> None:
    install_api(listings={33121: FALL, "minibench": MINIBENCH}, mine=MINE)
    gaps, checked = coverage_check.open_without_forecast([33121, "minibench"], 40, NOW)
    os.environ["GITHUB_ACTIONS"] = "true"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        coverage_check.report_open(gaps, checked, 40, NOW)
    os.environ.pop("GITHUB_ACTIONS")
    printed = out.getvalue().splitlines()
    assert printed[0].startswith("::warning title=Open question, no forecast yet::"), printed[0]
    assert printed[-1] == "Open for over 40 min: 3 of 7 questions forecast.", printed[-1]
    assert alerts.find_alerts([], printed, None, 40) == []
    closed = ["::warning title=Missed question::closed 2026-11-29 12:00 UTC without a forecast: https://www.metaculus.com/questions/1/ T"]
    assert [title for title, _ in alerts.find_alerts([], closed, None, 40)] == ["Questions closed without a forecast"]


# ---- the decision -----------------------------------------------------------


def test_decide() -> None:
    assert watch.decide(None) == ("unknown", None)
    assert watch.decide([]) == ("dispatch", None)
    queued = {"status": "pending", "url": "q", "minutes": None}
    assert watch.decide([queued]) == ("queued", queued)
    fresh = {"status": "in_progress", "url": "r", "minutes": 100.0}
    assert watch.decide([queued, fresh]) == ("running", fresh)
    old = {"status": "in_progress", "url": "s", "minutes": 340.0}
    assert watch.decide([queued, old]) == ("stuck", old)
    assert watch.decide([{"status": "in_progress", "minutes": 330.0}])[0] == "running"  # past 330 only
    assert watch.decide([{"status": "in_progress", "minutes": None}])[0] == "running"
    assert watch.decide([{"status": "waiting", "minutes": None}])[0] == "queued"


def test_active_runs_use_the_job_start() -> None:
    gh = FakeGh(
        runs=[run_record(3, "pending", 20), run_record(2, "in_progress", 480), run_record(1, "completed", 900)],
        jobs={2: job_started(100)},
    )
    alerts.gh = gh
    runs = watch.active_runs(NOW)
    assert [(r["id"], r["status"]) for r in runs] == [(3, "pending"), (2, "in_progress")], runs
    assert runs[0]["minutes"] is None and abs(runs[1]["minutes"] - 100) < 1e-6, runs
    # Created 8 hours ago, but its job has run for 100 minutes: not hung.
    assert watch.decide(runs)[0] == "running"
    assert [c[1] for c in gh.named("api")] == [
        "repos/{owner}/{repo}/actions/workflows/forecast.yml/runs?per_page=100",
        "repos/{owner}/{repo}/actions/runs/2/jobs",
    ]


# ---- the whole watch --------------------------------------------------------


def test_gap_and_no_run_dispatches_and_alerts() -> None:
    gh = FakeGh(runs=[run_record(1, "completed", 400)])
    run_watch(gh)
    assert gh.named("workflow", "run") == [DISPATCH], gh.commands
    issues = gh.issues()
    assert [title for title, _ in issues] == [OPEN_TITLE], issues
    body = issues[0][1]
    for post in (2001, 1004, 1001, 1006):
        assert f"https://www.metaculus.com/questions/{post}/" in body
    assert "closes 2026-11-29 15:30 UTC" in body and "started one" in body, body
    create = gh.named("issue", "create")[0]
    assert create[create.index("--assignee") + 1] == "owner"
    assert not [c for c in gh.commands if "cancel" in c]


def test_open_issue_is_not_duplicated() -> None:
    gh = FakeGh(open_titles=[OPEN_TITLE])
    out = run_watch(gh)
    assert gh.named("workflow", "run") == [DISPATCH]
    assert gh.issues() == [] and f"Already open: {OPEN_TITLE}" in out, out


def test_stuck_run_only_alerts() -> None:
    gh = FakeGh(runs=[run_record(9, "pending", 10), run_record(8, "in_progress", 700)], jobs={8: job_started(340)})
    run_watch(gh)
    assert gh.named("workflow", "run") == [], gh.commands
    assert not [c for c in gh.commands if "cancel" in c or c[:2] == ["run", "cancel"]]
    titles = [title for title, _ in gh.issues()]
    assert titles == [OPEN_TITLE, STUCK_TITLE], titles
    stuck_body = gh.issues()[1][1]
    assert "https://github.com/owner/repo/actions/runs/8" in stuck_body and "340 minutes" in stuck_body, stuck_body


def test_running_or_queued_run_is_left_alone() -> None:
    for runs, jobs, word in (
        ([run_record(5, "in_progress", 60)], {5: job_started(60)}, "in progress"),
        ([run_record(6, "pending", 15)], {}, "queued"),
        ([run_record(7, "queued", 1)], {}, "queued"),
    ):
        gh = FakeGh(runs=runs, jobs=jobs)
        run_watch(gh)
        assert gh.named("workflow", "run") == [], (runs, gh.commands)
        issues = gh.issues()
        assert [title for title, _ in issues] == [OPEN_TITLE] and word in issues[0][1], issues


def test_no_gap_no_gh_call() -> None:
    forecast_all = [single(3001, opened_ago=60, closes_in=60, forecast=True)]
    gh = FakeGh()
    out = run_watch(gh, listings={33121: forecast_all, "minibench": []}, mine=set())
    assert gh.commands == [], gh.commands
    assert "Open for over 40 min: 1 of 1 questions forecast." in out, out


def test_disabled_by_hand_does_nothing() -> None:
    gh = FakeGh(state="disabled_manually")
    out = run_watch(gh)
    assert [c[:2] for c in gh.commands] == [["api", "repos/{owner}/{repo}/actions/workflows/forecast.yml"]], gh.commands
    assert "stopped on purpose" in out


def test_disabled_by_github_alerts_without_dispatch() -> None:
    gh = FakeGh(state="disabled_inactivity")
    run_watch(gh)
    assert gh.named("workflow", "run") == []
    issues = gh.issues()
    assert [title for title, _ in issues] == [OPEN_TITLE] and "disabled_inactivity" in issues[0][1], issues


def test_dry_run_changes_nothing() -> None:
    gh = FakeGh()
    out = run_watch(gh, dry_run=True)
    assert gh.named("workflow", "run") == [] and gh.named("issue") == [], gh.commands
    assert "would start forecast.yml" in out and f"--- would open: {OPEN_TITLE}" in out, out


def test_alerts_off_still_dispatches() -> None:
    gh = FakeGh()
    out = run_watch(gh, alerts_on=False)
    assert gh.named("workflow", "run") == [DISPATCH]
    assert gh.named("issue") == [] and "ALERTS is not 1" in out, out


def test_unreadable_runs_start_nothing() -> None:
    gh = FakeGh(runs_fail=True)
    run_watch(gh)
    assert gh.named("workflow", "run") == []
    assert "could not read the forecast runs" in gh.issues()[0][1]


def test_failed_dispatch_is_reported() -> None:
    gh = FakeGh(dispatch_fail=True)
    run_watch(gh)
    assert gh.named("workflow", "run") == [DISPATCH]
    body = gh.issues()[0][1]
    assert "could not start one (HTTP 422: dispatch refused)" in body, body


def test_failed_listing_is_not_a_gap() -> None:
    gh = FakeGh()
    out = run_watch(gh, fail=True)
    assert gh.commands == [] and "could not list the open questions" in out, out


class FrozenDatetime(datetime):
    """datetime whose now() is NOW, for the command lines, which read the clock themselves."""

    @classmethod
    def now(cls, tz=None):
        return NOW


def test_command_lines() -> None:
    # coverage_check.py --open and watch.py --dry-run, as a person or watch.yml runs them.
    install_api(listings={33121: FALL, "minibench": MINIBENCH}, mine=MINE)
    coverage_check.main_mode_tournaments = lambda: [33121, "minibench"]
    argv, out = sys.argv, io.StringIO()
    coverage_check.datetime = watch.datetime = FrozenDatetime
    try:
        sys.argv = ["coverage_check.py", "--open", "40"]
        with contextlib.redirect_stdout(out):
            coverage_check.main()
        printed = out.getvalue().splitlines()
        assert len([line for line in printed if line.startswith("OPEN open since")]) == 4, printed
        assert printed[-1] == "Open for over 40 min: 3 of 7 questions forecast.", printed[-1]
        gh = FakeGh()
        alerts.gh = gh
        install_api(listings={33121: FALL, "minibench": MINIBENCH}, mine=MINE)
        sys.argv = ["watch.py", "--minutes", "40", "--dry-run"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            watch.main()
        assert gh.named("workflow", "run") == [] and gh.named("issue") == [], gh.commands
        assert "would start forecast.yml" in out.getvalue(), out.getvalue()
    finally:
        sys.argv = argv
        coverage_check.datetime = watch.datetime = datetime


def test_issue_links_the_watch_run() -> None:
    os.environ["GITHUB_RUN_ID"] = "123"
    os.environ["GITHUB_REPOSITORY"] = "owner/repo"
    try:
        gh = FakeGh()
        run_watch(gh)
    finally:
        os.environ.pop("GITHUB_RUN_ID")
        os.environ.pop("GITHUB_REPOSITORY")
    assert gh.issues()[0][1].endswith("Run: https://github.com/owner/repo/actions/runs/123"), gh.issues()


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in list(globals().items()) if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\n{len(tests)} tests passed")
