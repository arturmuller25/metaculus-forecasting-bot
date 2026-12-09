"""
series_cards: the card of a recurring series goes into the prompt of a
question whose title belongs to it, just before the final-answer line, and
nowhere else. Titles are the Fall 2026 questions the cards were written from.

    uv run python test_series_cards.py
"""

import os
import sys

import series_cards as sc

FALL = {
    "Will any North American country have a CDC travel advisory issued in October 2026?": "CDC Travel Health Notices",
    "Will the August-October 2026 El Niño index be 2.10°C or higher?": "Relative Oceanic Nino Index",
    "What will the September-November 2026 El Niño index be?": "Relative Oceanic Nino Index",
    "How many SpaceX Falcon 9 or Falcon Heavy launches will occur between November 16 and November 30, 2026?": "Falcon 9 and Falcon Heavy",
    "What will be the end-of-month elevation of Lake Mead for November 2026?": "Lake Mead",
    'How many Swiss regions will be classified as "Extremely Dry" on December 1, 2026?': "Swiss drought platform",
    "What will be the nationwide wastewater detection category of EV-D68 on December 1, 2026?": "WastewaterSCAN",
    "How many mass shootings will occur in the US in December 2026, according to the Mass Shooting Tracker?": "Mass Shooting Tracker",
    "What will be the highest intraday value of the VVIX for the two-week period through November 27, 2026?": "market price",
    "What will be the closing value of the S&P 500 index on December 18, 2026?": "market price",
}
OTHERS = ("Will Donald Trump and Vladimir Putin meet in person before December 1, 2026?",
          "Will COP31 in Antalya close more than 24 hours after its scheduled end?",
          "How many different drivers will win a Grand Prix in the 2026 F1 season?",
          "What will Salesforce report for GAAP diluted EPS for Q3 FY2027?", "", None)
PROMPT = "Question text.\n\nSome lines.\n\nThe last thing you write is your final answer."


def main():
    failures = 0

    def check(label, ok):
        nonlocal failures
        print(("ok   " if ok else "FAIL ") + label)
        failures += not ok

    os.environ.pop("SERIES_CARDS", None)
    for title, name in FALL.items():
        card = sc.card_for(title)
        check(f"{name}: {title[:60]}", card is not None and name in card.splitlines()[0])
    for title in OTHERS:
        check(f"no card: {title!r}"[:80], sc.card_for(title) is None)
    out = sc.with_card(PROMPT, next(iter(FALL)))
    check("the card sits just before the final-answer line",
          out.endswith("\n\nThe last thing you write is your final answer.") and "CDC Travel Health Notices" in out
          and out.index("Series card") > out.index("Some lines."))
    check("no card, prompt unchanged", sc.with_card(PROMPT, OTHERS[0]) == PROMPT)
    check("no final-answer line, prompt unchanged", sc.with_card("No ending.", next(iter(FALL))) == "No ending.")
    os.environ["SERIES_CARDS"] = "0"
    check("SERIES_CARDS=0 turns them off", sc.card_for(next(iter(FALL))) is None)
    os.environ.pop("SERIES_CARDS", None)
    check("no dashes in the cards", all(chr(0x2013) not in c and chr(0x2014) not in c for _, c in sc.CARDS))
    check("every card names its source", all("Source:" in c for _, c in sc.CARDS))
    print(f"\n{'All checks passed' if not failures else f'{failures} checks FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
