"""
main._ids_from_env: the seasonal tournaments from AI_COMPETITION_IDS and
MARKET_PULSE_IDS (ids become ints, slugs stay strings), the library's
default when the variable is empty, and the workflow passing both.

    uv run python test_tournament_ids.py
"""
import os

import main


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
    print("test_tournament_ids: all passed")


if __name__ == "__main__":
    main_test()
