"""
Alternative ways to turn declared percentiles into a Metaculus CDF.

forecasting-tools interpolates linearly between the declared percentiles
(P10 to P90 plus anchors at the bounds), which puts flat density between
each pair of points and a kink at every percentile. SmoothDistribution
builds the same anchors but interpolates with PCHIP, a monotone cubic
(everywhere, or only between the declared percentiles), and can stretch the
percentiles away from the median before interpolating.

Everything else follows the library: the same anchors at the bounds, the same
log scaling, the same standardization and validation. With method="linear"
and widen=1.0 it reproduces the library's CDF, which numeric_replay.py checks.
"""

from __future__ import annotations

import re
from typing import Literal

import numpy as np
from forecasting_tools import NumericDistribution, Percentile
from forecasting_tools.data_models.numeric_report import NumericDefaults


def _edge_slope(h0: float, h1: float, m0: float, m1: float) -> float:
    """One-sided slope at an end point, limited so the curve keeps its shape."""
    d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    if np.sign(d) != np.sign(m0):
        return 0.0
    if np.sign(m0) != np.sign(m1) and abs(d) > 3 * abs(m0):
        return 3 * m0
    return d


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fritsch-Carlson slopes, as in scipy's PchipInterpolator."""
    h = np.diff(x)
    delta = np.diff(y) / h
    if len(x) == 2:
        return np.full(2, delta[0])
    slopes = np.zeros(len(x))
    w1 = 2 * h[1:] + h[:-1]
    w2 = h[1:] + 2 * h[:-1]
    same_sign = delta[:-1] * delta[1:] > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        harmonic = (w1 + w2) / (w1 / delta[:-1] + w2 / delta[1:])
    slopes[1:-1] = np.where(same_sign, harmonic, 0.0)
    slopes[0] = _edge_slope(h[0], h[1], delta[0], delta[1])
    slopes[-1] = _edge_slope(h[-1], h[-2], delta[-1], delta[-2])
    return slopes


def pchip(x: np.ndarray, y: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Monotone cubic interpolation of the points (x, y), evaluated at `at`."""
    slopes = _pchip_slopes(x, y)
    i = np.clip(np.searchsorted(x, at, side="right") - 1, 0, len(x) - 2)
    h = x[i + 1] - x[i]
    t = (at - x[i]) / h
    return (
        (1 + 2 * t) * (1 - t) ** 2 * y[i]
        + t * (1 - t) ** 2 * h * slopes[i]
        + t**2 * (3 - 2 * t) * y[i + 1]
        + t**2 * (t - 1) * h * slopes[i + 1]
    )


Method = Literal["pchip", "pchip-body", "linear"]

# Units that are counts of whole things; a question asked in one of them
# ("How many people...", "Number of cases...") resolves to an integer.
_COUNT_UNIT = re.compile(
    r"(?i)^(people|persons?|individuals?|cases?|deaths?|fatalities|launch(es)?|events?|flights?|"
    r"games?|goals?|seats?|votes?|countries|companies|bills?|attacks?|strikes?|earthquakes?|storms?|"
    r"hurricanes?|ships?|vessels?|incidents?|arrests?|charges?|members?|candidates?|patients?|"
    r"infections?|outbreaks?|medals?|drones?|missiles?|deals?|lawsuits?|executive orders?|orders?|"
    r"meetings?|visits?|posts?|tweets?|episodes?|titles?|wins?|losses?|nations?|teams?)$"
)
_COUNT_TEXT = re.compile(r"(?i)\bhow many\b|\bnumber of\b|\bcount of\b")


def is_count_question(question) -> bool:
    """
    A count asked on a continuous axis whose buckets are narrower than one
    unit: "How many" or "number of" in the title, a unit that counts whole
    things, a linear axis, and 200 buckets over fewer than 200 units. On such
    a question every integer spans several buckets, so a smooth CDF wastes
    most of each integer's mass on values the outcome cannot take. Discrete
    questions already have one bucket per value.
    """
    unit = (getattr(question, "unit_of_measure", "") or "").strip()
    size = getattr(question, "cdf_size", None) or NumericDefaults.DEFAULT_CDF_SIZE
    lo, hi = getattr(question, "lower_bound", None), getattr(question, "upper_bound", None)
    if size != NumericDefaults.DEFAULT_CDF_SIZE or getattr(question, "zero_point", None) is not None:
        return False
    if lo is None or hi is None or (hi - lo) / (size - 1) >= 1:
        return False
    return bool(_COUNT_TEXT.search(question.question_text or "")) and bool(_COUNT_UNIT.match(unit))


def integer_steps(heights: np.ndarray, lower: float, upper: float, keep: float = 0.1) -> np.ndarray:
    """
    A CDF on the evenly spaced grid from lower to upper with each integer's
    mass moved onto the integer, as a step. Metaculus scores bucket k as
    ((k-1)/N, k/N] (utils/the_math/formulas.py), so the height at a grid
    point x is the smooth CDF at floor(x) + 1/2: every integer up to x. A
    share `keep` of the smooth CDF stays as a guard in case the outcome is
    not an integer after all. The library's standardization then caps each
    bucket at 0.19 and adds its floor.
    """
    xs = np.linspace(lower, upper, len(heights))
    steps = np.interp(np.floor(xs + 1e-9) + 0.5, xs, heights)
    return (1 - keep) * steps + keep * heights


class Floored(list):
    """
    A member's recorded percentiles, [[percentile, value], ...], carrying the
    floor its answer stated (bot._read_floor), so every rebuild of the
    published forecast applies it as production did (live_score.load_records
    wraps the records; forecast_replay.published_cdf reads it).
    """

    def __init__(self, points, floor: float | None = None):
        super().__init__(points)
        self.floor = floor


def floor_of(points) -> float | None:
    return getattr(points, "floor", None)


def cut_below(heights: np.ndarray, locations: np.ndarray, cut: float) -> np.ndarray:
    """
    A CDF with no mass below `cut` (a location on the 0-1 axis): the mass that
    was below it is spread over the rest in proportion, so the CDF is 0 up to
    the cut and (h - m) / (1 - m) above, m being its height at the cut. Under
    a cumulative count's floor the outcome cannot fall, so the cut never costs
    and the outcome's bucket gains 50 ln(1 / (1 - m)) points (B17 on 22 past
    counts: +2.02 per count, resultados_2026-12-03/releituras/RESULTADO.md, 8).
    The library's standardization then puts back the minimum it requires.
    """
    if not 0.0 < cut < 1.0:
        return heights
    m = float(np.interp(cut, locations, heights))
    if m <= 0.0 or m >= 0.99:
        return heights
    return np.clip(np.where(locations <= cut, 0.0, (heights - m) / (1.0 - m)), 0.0, 1.0)


def minimum_step(heights: list[float], floor: float = 5.05e-05) -> list[float]:
    """
    A CDF whose smallest step between neighbouring points is at least what
    the library accepts. The library rejects a step below 5e-05, a floor
    written for 200 buckets, while its own standardization leaves 0.01 per
    bucket: 4e-05 on a question with 251 outcomes, where a flat tail then
    fails the check. Metaculus allows up to 400 outcomes on discrete
    questions since 2026-11-02, and on 2026-11-02 one such question failed 14
    times in a row. Mixing in a straight line between the same two end
    points raises the smallest step to the floor and leaves the mass outside
    the bounds as it was. A CDF that already passes is returned unchanged.
    """
    h = np.asarray(heights, dtype=float)
    smallest = float(np.diff(h).min())
    even = float(h[-1] - h[0]) / (len(h) - 1)
    if smallest >= 5e-05 or even <= floor:
        return heights
    share = (floor - smallest) / (even - smallest)
    line = h[0] + (h[-1] - h[0]) * np.arange(len(h)) / (len(h) - 1)
    return ((1 - share) * h + share * line).tolist()


class PooledDistribution(NumericDistribution):
    """
    A pooled CDF that get_cdf hands on as it is.

    NumericReport.aggregate_predictions pools the members' CDFs into a
    distribution whose declared percentiles are the pooled CDF itself, one
    per grid point, and the library's get_cdf runs any distribution through
    its standardization. A pool built that way meets it twice before it is
    sent (ForecastBot's aggregation of the samples, then publishing), while
    a single answer, already standardized by SmoothDistribution, meets it
    once. Wrapped in this class, the pool meets only the pass at publishing
    (NUMERIC_POOL_PASSES=1 in bot.py).
    """

    @classmethod
    def of(cls, pooled: NumericDistribution) -> PooledDistribution:
        return cls(**pooled.model_dump())

    def get_cdf(self) -> list[Percentile]:
        size = self.cdf_size or NumericDefaults.DEFAULT_CDF_SIZE
        if len(self.declared_percentiles) != size:
            raise ValueError(
                f"A pooled CDF has one percentile per grid point: got {len(self.declared_percentiles)} for {size}"
            )
        # The validators already ran on these points when the distribution
        # was built: rising by at least the library's floor at every step and
        # no bucket above its cap.
        return list(self.declared_percentiles)


def within_library_reach(percentiles: list[Percentile], question) -> list[Percentile]:
    """
    Moves declared percentiles that lie more than twice the bound range past
    a bound back inside that reach, keeping them past the bound and in order.

    forecasting-tools 0.3.1 refuses any percentile past lower - 2 x range or
    upper + 2 x range (NumericDistribution._check_too_far_from_bounds), even
    on an open bound. Only the mass past the bound reaches Metaculus, and
    that is the percentile's height, which stays; its position only shapes
    the slope of the interpolation at the bound. Points past 1.9 x range are
    squashed monotonically into the next 0.09 x range.
    """
    lo, hi = float(question.lower_bound), float(question.upper_bound)
    span = hi - lo
    if not span > 0:
        return list(percentiles)
    room = 0.09 * span

    def squash(excess: float) -> float:
        return room * excess / (excess + room)

    cap_hi, cap_lo = hi + 1.9 * span, lo - 1.9 * span
    out = []
    for p in percentiles:
        v = float(p.value)
        if v > cap_hi:
            v = cap_hi + squash(v - cap_hi)
        elif v < cap_lo:
            v = cap_lo - squash(cap_lo - v)
        out.append(p if v == p.value else Percentile(percentile=p.percentile, value=v))
    return out


def only_outer_tails_far(percentiles: list[Percentile], question) -> bool:
    """
    Whether an answer the library would refuse for a percentile more than
    twice the bound range past a bound is a wide forecast and not a unit slip:
    the median lies inside the bounds, the 20th to 80th percentiles inside
    that reach, and the far ones are past an open bound. On 2026-12-30 (post
    47325, bounds 0.95 to 10.05) three models with medians near 8 were dropped
    for a P90 to P99 of 30 to 130, the GPT partner among them; the slip of
    post 45517 had its 60th percentile already out of reach.
    """
    lo, hi = float(question.lower_bound), float(question.upper_bound)
    span = hi - lo
    points = sorted((float(p.percentile), float(p.value)) for p in percentiles)
    if not span > 0 or len(points) < 3 or not points[0][0] < 0.5 < points[-1][0]:
        return False
    heights, values = zip(*points)
    if not lo <= float(np.interp(0.5, heights, values)) <= hi:
        return False
    above = [h for h, v in points if v > hi + 2 * span]
    below = [h for h, v in points if v < lo - 2 * span]
    return (
        bool(above or below)
        and (not above or (min(above) > 0.8 and bool(getattr(question, "open_upper_bound", False))))
        and (not below or (max(below) < 0.2 and bool(getattr(question, "open_lower_bound", False))))
    )


class SmoothDistribution(NumericDistribution):
    # "pchip" runs the cubic through the declared percentiles and the bound
    # anchors. With only P10 to P90 declared, its slope at an open bound can
    # fall to zero, leaving the buckets next to the bound with the minimum
    # mass. "pchip-body" uses the cubic between the declared percentiles
    # only and keeps the library's linear tails.
    method: Method = "pchip"
    # Stretch factor for the distance of each declared percentile from the
    # median, measured on the question's axis (log axis on log questions).
    widen: float = 1.0
    # Optional separate factor below the median. A model's low percentiles
    # often sit on a known floor (a count already confirmed), which
    # stretching would push below; widen_low=1 keeps them where they are.
    widen_low: float | None = None
    # Steps at the integers (integer_steps), for counts asked on a continuous
    # axis (is_count_question).
    integer: bool = False
    # A value the outcome cannot fall below (a cumulative count's latest
    # official figure, never above the answer's own lowest percentile):
    # no mass below the grid point just under it (cut_below).
    floor: float | None = None

    @classmethod
    def build(
        cls,
        percentiles: list[Percentile],
        question,
        method: Method = "pchip",
        widen: float = 1.0,
        widen_low: float | None = None,
        integer: bool = False,
        pull_far_tails: bool = False,
        floor: float | None = None,
    ) -> SmoothDistribution:
        # A statistical baseline's far tails are real (within_library_reach).
        # A model's answer keeps the library's refusal, because a tail that far
        # out can be a unit slip (post 45517: an answer in percent on a question
        # in fractions), unless only its outer tails are far.
        if pull_far_tails or only_outer_tails_far(percentiles, question):
            percentiles = within_library_reach(percentiles, question)
        base = NumericDistribution.from_question(percentiles, question)
        return cls(**base.model_dump(), method=method, widen=widen, widen_low=widen_low, integer=integer, floor=floor)

    def _stretched(self, declared: list[Percentile]) -> list[Percentile]:
        heights = np.array([p.percentile for p in declared])
        locations = np.array([self._nominal_location_to_cdf_location(p.value) for p in declared])
        median = float(np.interp(0.5, heights, locations))
        low = self.widen if self.widen_low is None else self.widen_low
        factor = np.where(locations < median, low, self.widen)
        stretched = median + factor * (locations - median)
        return [
            Percentile(percentile=float(h), value=self._cdf_location_to_nominal_location(float(loc)))
            for h, loc in zip(heights, stretched)
        ]

    def _anchor_points(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Declared percentiles plus the library's bound anchors, on the 0-1
        axis, and a mask of which points were declared.
        """
        declared = self.declared_percentiles
        if self.widen != 1.0 or self.widen_low is not None:
            declared = self._stretched(declared)
        anchors = self._add_explicit_upper_lower_bound_percentiles(declared)
        x = np.array([self._nominal_location_to_cdf_location(p.value) for p in anchors])
        y = np.array([p.percentile for p in anchors])
        # Points clamped onto a closed bound can coincide; the interpolant
        # needs strictly increasing positions.
        for k in range(1, len(x)):
            if x[k] <= x[k - 1]:
                x[k] = x[k - 1] + 1e-9
        is_declared = np.isin(np.round(y, 9), np.round([p.percentile for p in declared], 9))
        return x, y, is_declared

    def get_cdf(self) -> list[Percentile]:
        size = self.cdf_size or NumericDefaults.DEFAULT_CDF_SIZE
        # Same grid as the library, so CDFs from both can be aggregated together.
        locations = np.array([i / (size - 1) for i in range(size)])
        x, y, is_declared = self._anchor_points()
        heights = np.interp(locations, x, y)
        if self.method == "pchip":
            heights = pchip(x, y, locations)
        elif self.method == "pchip-body" and is_declared.sum() >= 2:
            xd, yd = x[is_declared], y[is_declared]
            body = (locations >= xd[0]) & (locations <= xd[-1])
            heights[body] = pchip(xd, yd, locations[body])
        heights = np.clip(heights, 0.0, 1.0)
        if self.integer and self.zero_point is None:
            heights = integer_steps(heights, self.lower_bound, self.upper_bound)
        if self.floor is not None:
            # One grid step under the floor, so the floor's own bucket keeps its mass.
            heights = cut_below(heights, locations, self._nominal_location_to_cdf_location(self.floor) - 1 / (size - 1))
        heights = heights.tolist()
        if self.standardize_cdf:
            heights = minimum_step(self._standardize_cdf(heights))
        percentiles = [
            Percentile(value=self._cdf_location_to_nominal_location(float(loc)), percentile=h)
            for loc, h in zip(locations, heights)
        ]
        # Same validation the library runs on its own CDFs.
        NumericDistribution.model_validate(
            NumericDistribution(
                declared_percentiles=percentiles,
                open_upper_bound=self.open_upper_bound,
                open_lower_bound=self.open_lower_bound,
                upper_bound=self.upper_bound,
                lower_bound=self.lower_bound,
                zero_point=self.zero_point,
                standardize_cdf=self.standardize_cdf,
            )
        )
        return percentiles
