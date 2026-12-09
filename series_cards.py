"""
Cards for recurring question series: where the series resolves, how its
past instances went and the trap we fell into. On the Fall 2026 tournament
we lost the same way twice on several of these (the CDC notices counted on
a live list, the Swiss drought read from the headline label, the El Niño
season extrapolated), points the leaders kept
(resultados_2026-12-09/revisao_piores, item 12 of PLANO.md). A question
whose title matches a series gets its card just before the final-answer
line, on both arms of the prompt A/B, as data the agent cannot get from
Metaculus itself. Every URL was checked on 2026-12-09 (the CDC pages answer
browsers and not every script client).

SERIES_CARDS=0 turns the cards off.
"""

from __future__ import annotations

import os
import re

_CDC = """Series card (CDC Travel Health Notices, North America, monthly):
- Source: https://wwwnc.cdc.gov/travel/notices and its feed https://wwwnc.cdc.gov/travel/rss/notices.xml; history from archived snapshots, https://web.archive.org/web/<YYYYMMDD>000000/https://wwwnc.cdc.gov/travel/notices. The multi-country Global Dengue notice (https://wwwnc.cdc.gov/travel/notices/level1/dengue-global) was updated about monthly in 2026 and its country list changes.
- Past instances: October 2026 resolved Yes although no strictly new North American notice was found (the only item touching the region was the Oct 2 Global Dengue update listing Costa Rica). November 2026 resolved Yes (malaria in Panama on Nov 17, chikungunya in Honduras around Nov 25). Later questions say that being part of a newly issued multi-country notice counts.
- Base rate: in 2026 new North American notices came in clusters (June, July, August or September, September, November) and none from January to May. One archive reconstruction found about 1.5 to 2.5 new North American notices a year in 2017 to 2025 and no "New" one in any December of those years.
- Trap: the live page shows only notices still active, so counting it undercounts the past. We said 26% and 31%, others about 45% to 53%, and both resolved Yes. A strict reading of "newly issued" has not matched how this series resolved."""

_RONI = """Series card (El Nino, Relative Oceanic Nino Index, RONI):
- Source: NOAA CPC https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt (3-month seasons); monthly inputs in https://www.cpc.ncep.noaa.gov/data/indices/Rnino34.ascii.txt; weekly relative values in https://www.cpc.ncep.noaa.gov/data/indices/rel_wksst9120.txt; CPC's RONI outlook at https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/outlook/.
- Publication: monthly, early in the next month after NCEI's ERSSTv6 run. A season is the mean of three monthly relative Nino-3.4 values; when a question opens two of the three are usually published, so solve for the missing month.
- Past instances: ASO 2026 came out at 1.97 (a "2.10 or higher" question resolved No; with August 1.67 and September 2.08 published, October needed about 2.54, and we still said 52%). SON 2026 came out at 2.15 (our median 2.27; other forecasters 2.12 to 2.20).
- Trap: extrapolating the seasonal trend or reading the weekly OISST level as the monthly value (in October 2026 the ERSSTv6 monthly value ran about 0.3 below OISST). The latest month moves by up to about 0.15 between NCEI runs, and CPC's outlook median ran high for these seasons."""

_FALCON = """Series card (SpaceX Falcon 9 and Falcon Heavy launches per period):
- Source: https://en.wikipedia.org/wiki/List_of_Falcon_9_and_Falcon_Heavy_launches (raw table: https://en.wikipedia.org/w/index.php?title=List_of_Falcon_9_and_Falcon_Heavy_launches&action=raw); manifest at https://nextspaceflight.com/launches/, Launch Library 2 and launch hazard notices. Windows and dates are in UTC.
- Regime in late 2026: Florida Falcon 9 Starlink flights ended on Aug 25, 2026 and Florida Falcon 9 flights paused for about six weeks after Oct 20; most launches came from Vandenberg SLC-4E (one pad, one droneship), about one every 4 to 6 days. Half-month counts: Sep 1-15: 4, Sep 16-30: 3, Oct 1-15: 6, Oct 16-31: 5, Nov 1-15: 2, Nov 16-30: 5 or 6.
- Past instances: Oct 16-31 resolved "Five or Six" (we gave 29% to "Seven or more" from the old annual guidance); Nov 16-30 resolved "Five or Six" (we and most others had "Three or Four" as the mode, counting only dated missions).
- Trap: annual guidance or the 2025 cadence (too high after August 2026), or only the dated missions (too low: some undated ones flew). Check whether the Florida pause has ended."""

_MEAD = """Series card (Lake Mead end-of-month elevation):
- Source: Bureau of Reclamation end-of-month table https://www.usbr.gov/lc/region/g4000/hourly/mead-elv.html (first published value); daily levels https://www.usbr.gov/lc/region/g4000/hourly/levels.html; daily projections https://www.usbr.gov/lc/region/g4000/hourly/MeadReport.pdf; the monthly 24-Month Study (most probable) https://www.usbr.gov/lc/region/g4000/24mo_6.pdf, published mid-month.
- Past instance: end of November 2026 resolved 1,041.35 ft. On Nov 4 the lake read 1,039.29 ft and was rising on an autumn inflow pulse; we put the median near 1,038 ft, below the latest reading.
- What to weigh: the latest daily reading and a water balance over the days left (Glen Canyon release, side inflows, Hoover release, evaporation); the 24-Month Study as a check, knowing it missed the October and November 2026 month-ends by about 3.2 ft and 1.8 ft, too low.
- Trap: a median below the current reading while extra inflow is still arriving."""

_SWISS = """Series card (Swiss drought platform, regions per drought class):
- Source: https://www.trockenheit.admin.ch/en (Combined Drought Index, classes 1 to 5 over 38 regions). The page needs JavaScript; read the data instead: weekly GeoJSON layers https://data.geo.admin.ch/ch.bafu.trockenheitsindex/trockenheitsindex_0/trockenheitsindex_0_2056.json through trockenheitsindex_4 (successive weeks, observed and forecast; check the validity dates inside each file) or the STAC item https://data.geo.admin.ch/api/stac/v1/collections/ch.bafu.trockenheitsindex/items/trockenheitsindex_4. Bulletin: https://www.trockenheit.admin.ch/en/drought/drought-bulletin.
- The platform publishes its own weekly forecast of the index (ensemble median per region, field cdi_p50). For a forecast count, count regions per ensemble member when possible; the per-region median does not add up to the median count.
- Past instances: Nov 8 and Dec 1, 2026 both resolved below the lower bound (0 or 1 "Extremely dry"); the count fell from 17 (Oct 12-18) to 0 (Oct 26 to Nov 1). We put the Dec 1 median at 9 because our research read the national headline label, not the regional count.
- Trap: the headline label is not the count, and counts swing by 15 to 20 regions within two weeks; late-autumn class 5 regions are rare."""

_WWSCAN = """Series card (WastewaterSCAN national category):
- Source: https://data.wastewaterscan.org/; the category the dashboard shows is in https://data.wastewaterscan.org/data/categories/national.json and the national series in https://data.wastewaterscan.org/data/averages/national.csv; method at https://data.wastewaterscan.org/about/; monthly notes at https://wwscan.ghost.io/.
- Rule behind the category, as other forecasters reconstructed it (confirm on the method page): seasonal pathogens such as EV-D68 stay "High" while at least about half of the sites are in seasonal onset; commonly detected ones such as rotavirus use national tertiles plus a 21-day trend test.
- Past instances: EV-D68 on Dec 1, 2026 resolved High (late October showed High with 106 of 129 sites in onset; we gave High 21% because concentrations were falling and past Decembers were Low). RSV on Dec 1 resolved Low.
- Trap: extrapolating the concentration curve or past seasons; compute today's category with the rule and project the rule's inputs to the date. A gate on the share of sites keeps a category for weeks after the peak."""

_SHOOTINGS = """Series card (US mass shootings per month, Mass Shooting Tracker):
- Source: https://www.massshootingtracker.site/data/?year=2026 (needs JavaScript); the page loads https://mass-shooting-tracker-data.s3.us-east-2.amazonaws.com/2026-data.json, and past years sit at the same address with the year changed. Months are grouped in UTC.
- Past instances: October 2026 resolved 39; November 2026 resolved 46.
- What to weigh: the count already in the month from the data file, plus the daily rate for the rest of the month from the same weeks of past years of the same tracker (it falls from autumn into December), and holidays.
- Trap: a wide distribution when much of the month is already observed; the question's range changes between instances, so check where the outcome sits against the bounds."""

_MARKET = """Series card (market price, index or volatility value at a time or over a window):
- Source: the series the question names, read at the resolution's exact moment: Yahoo Finance chart data (query1.finance.yahoo.com/v8/finance/chart/<symbol>), Close for futures and indices, and Adj Close for stocks only if the question says so; volatility indices from Cboe's own files (https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv, and the same path with VVIX_History.csv); yields and spreads from FRED (https://fred.stlouisfed.org/graph/fredgraph.csv?id=SERIES).
- Continuous futures (ES=F, NQ=F, GC=F, CL=F) follow one contract and roll on Yahoo's own schedule: on its expiry day ES=F shows the special opening settlement and switches contract only the next day. Check which contract the series shows on the resolution date and whether a roll falls inside the window.
- If the question resolves at a time of day, the last bar before that minute is the starting point, not the previous close; if it resolves on the window's highest intraday value, the window's high so far is a floor.
- Width: take it from the series' own recent daily moves over the days left (trading days only, NYSE holidays out), wider when a scheduled event (results release, central bank decision, CPI or payrolls) falls inside the window."""

# (pattern on the question's title, card). The first match wins.
CARDS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"(?i)\bCDC\b.*\btravel (health )?(advisory|notice)"), _CDC),
    (re.compile(r"(?i)el ni(n|ñ)o index|\bRONI\b|oceanic ni(n|ñ)o"), _RONI),
    (re.compile(r"(?i)falcon (9|heavy)"), _FALCON),
    (re.compile(r"(?i)lake mead"), _MEAD),
    (re.compile(r"(?i)swiss\b.*\b(dry|drought)|switzerland.*\bdrought"), _SWISS),
    (re.compile(r"(?i)wastewater"), _WWSCAN),
    (re.compile(r"(?i)mass shooting"), _SHOOTINGS),
    (re.compile(r"(?i)(highest|lowest) (intraday|closing) (value|price|level)|"
                r"\b(close|closing (price|value|level)|settle(ment)?)\b.*\b(S&P|Nasdaq|Dow|VIX|VVIX|index|futures|"
                r"shares|stock|yield|Treasury|gold|oil|crude|bitcoin|ether|price of)\b"), _MARKET),
)

_FINAL_ANSWER = "\n\nThe last thing you write"


def card_for(title: str | None) -> str | None:
    """The card of the series this title belongs to, or None."""
    if not title or os.getenv("SERIES_CARDS", "1").strip() == "0":
        return None
    for pattern, card in CARDS:
        if pattern.search(title):
            return card
    return None


def with_card(prompt: str, title: str | None) -> str:
    """The prompt with the series card just before its final-answer line; unchanged when no card matches."""
    card = card_for(title)
    if card is None or _FINAL_ANSWER not in prompt:
        return prompt
    return prompt.replace(_FINAL_ANSWER, "\n\n" + card + _FINAL_ANSWER, 1)
