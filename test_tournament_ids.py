"""
main._ids_from_env: the seasonal tournaments from AI_COMPETITION_IDS and
MARKET_PULSE_IDS (ids become ints, slugs stay strings), the library's
default when the variable is empty, and the workflow passing both. And
FUTUREEVAL_OFF: no seasonal tournament and no MiniBench for the bot, the watch
and the end-of-run check, with Market Pulse untouched.

    uv run python test_tournament_ids.py
"""
import asyncio
import os

os.environ.setdefault("METACULUS_TOKEN", "test")

import coverage_check  # noqa: E402
import main  # noqa: E402


def with_env(name, value, fn):
    old = os.environ.get(name)
    try:
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
        return fn()
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def listed_by_run(mode: str) -> list:
    """The tournaments main.run asks Metaculus about in one mode, with a stand-in bot and client: no network."""
    asked: list = []

    class Bot:
        skip_previously_forecasted_questions = True
        model_failures: dict = {}
        baseline_only: set = set()

        async def forecast_on_tournament(self, tid, return_exceptions):
            asked.append(tid)
            return []

        async def forecast_questions(self, questions, return_exceptions):
            return []

        async def run_deferred_shadows(self):
            pass

        async def run_claude_code_shadows(self):
            pass

        def log_report_summary(self, reports):
            pass

    class Client(main.MetaculusClient):
        def __init__(self):
            pass

        def get_all_open_questions_from_tournament(self, tid):
            asked.append(tid)
            return []

    kept = {name: getattr(main, name) for name in ("build_bot", "MetaculusClient", "openrouter_usage", "_add_open_by_time")}
    main.build_bot = lambda publish, samples: Bot()
    main.MetaculusClient = Client
    main.openrouter_usage = lambda: None
    main._add_open_by_time = lambda listed, client, tid: listed
    try:
        assert asyncio.run(main.run(mode, publish=False, samples=1, limit=None)) == []
    finally:
        for name, value in kept.items():
            setattr(main, name, value)
    return asked


def off_test() -> None:
    minibench = main.MetaculusClient.CURRENT_MINIBENCH_ID
    seasons = lambda fn: with_env("AI_COMPETITION_IDS", "33121,33232", fn)  # noqa: E731
    for value, expected in ((None, [33121, 33232, minibench]), ("0", [33121, 33232, minibench]), ("1", [])):
        assert with_env("FUTUREEVAL_OFF", value, lambda: seasons(lambda: listed_by_run("tournament"))) == expected, value
        # The watch and the end-of-run check list the same tournaments, Spring included.
        assert with_env("FUTUREEVAL_OFF", value, lambda: seasons(coverage_check.main_mode_tournaments)) == expected, value
    assert with_env("FUTUREEVAL_OFF", "1", lambda: listed_by_run("minibench")) == []
    pulse = with_env("MARKET_PULSE_IDS", "market-pulse-27q1", lambda: with_env("FUTUREEVAL_OFF", "1", lambda: listed_by_run("market_pulse")))
    assert pulse == ["market-pulse-27q1"], pulse
    # With nothing to watch, the open check makes no call and finds no gap.
    assert coverage_check.open_without_forecast([], 60) == ([], 0)
    forecast = open(os.path.join(".github", "workflows", "forecast.yml"), encoding="utf-8").read()
    watch = open(os.path.join(".github", "workflows", "watch.yml"), encoding="utf-8").read()
    assert forecast.count("FUTUREEVAL_OFF: ${{ vars.FUTUREEVAL_OFF }}") == 2  # the bot and the end-of-run check
    assert forecast.count("AI_COMPETITION_IDS: ${{ vars.AI_COMPETITION_IDS }}") == 2
    assert watch.count("FUTUREEVAL_OFF: ${{ vars.FUTUREEVAL_OFF }}") == 1


def main_test() -> None:
    f = main._ids_from_env
    assert with_env("AI_COMPETITION_IDS", None, lambda: f("AI_COMPETITION_IDS", [33121])) == [33121]
    assert with_env("AI_COMPETITION_IDS", "  ", lambda: f("AI_COMPETITION_IDS", [33121])) == [33121]
    assert with_env("AI_COMPETITION_IDS", "33121, 33300", lambda: f("AI_COMPETITION_IDS", [33121])) == [33121, 33300]
    assert with_env("MARKET_PULSE_IDS", "market-pulse-26q4,market-pulse-27q1",
                    lambda: f("MARKET_PULSE_IDS", ["market-pulse-26q4"])) == ["market-pulse-26q4", "market-pulse-27q1"]
    assert with_env("MARKET_PULSE_IDS", ",", lambda: f("MARKET_PULSE_IDS", ["x"])) == ["x"]
    wf = open(os.path.join(".github", "workflows", "forecast.yml"), encoding="utf-8").read()
    assert "AI_COMPETITION_IDS: ${{ vars.AI_COMPETITION_IDS }}" in wf
    assert "MARKET_PULSE_IDS: ${{ vars.MARKET_PULSE_IDS }}" in wf
    off_test()
    print("test_tournament_ids: all passed")


if __name__ == "__main__":
    main_test()
