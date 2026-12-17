"""Hidden-variable model that links combo legs.

Each leg is a region of a standard normal variable, sized so the leg keeps its own fair probability.
Legs decided by the same quantity (a game's margin, its total, one race) share one variable, so
"over 2.5 implies over 1.5" and "only one side can win" hold exactly. Different variables are correlated.
"""

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import Protocol

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from rfqbot.config import DEFAULT, Config
from rfqbot.pricing.legs import RejectReason
from rfqbot.types import MarketInfo

INF = math.inf
PERIODS = ("first_half", "second_half", "q1", "q2", "q3", "q4")
# Typical spread of final margins, used only to tell which team is the favorite.
MARGIN_SD = {"soccer": 1.6, "nfl": 13.0, "cfb": 16.0, "nba": 12.0}
Interval = tuple[float, float]
Siblings = Sequence[tuple[MarketInfo, float]]


@dataclass(frozen=True, slots=True)
class Var:
    """One hidden variable. `kind` is what correlations are estimated for, e.g. "margin" or "total"."""

    name: str
    event_id: str
    sport: str
    kind: str
    theme: str = ""


@dataclass(frozen=True, slots=True)
class Region:
    var: Var
    intervals: tuple[Interval, ...]


@dataclass(frozen=True, slots=True)
class Rho:
    value: float
    lo: float
    hi: float
    n: int


class CorrelationModel(Protocol):
    def rho(self, a: Var, b: Var) -> Rho: ...


class Rejected(Exception):
    def __init__(self, reason: RejectReason):
        super().__init__(reason)
        self.reason = reason


# --- Mapping legs to variables ---------------------------------------------------------------


def _split_bet_type(bet_type: str) -> tuple[str, str] | None:
    """("first_half:", "margin") for first_half_spreads. None when the bet has its own variable."""
    for period in ("", *PERIODS):
        prefix = f"{period}_" if period else ""
        label = f"{period}:" if period else ""
        if bet_type in (f"{prefix}moneyline", f"{prefix}spreads"):
            return label, "margin"
        if bet_type == f"{prefix}totals":
            return label, "total"
    return None


def _is_margin(leg: MarketInfo) -> bool:
    split = _split_bet_type(leg.bet_type)
    return split is not None and split[1] == "margin"


def _theme(leg: MarketInfo, cfg: Config) -> str:
    return "" if leg.sport else next((t for t in cfg.theme_tags if t in leg.tags), "")


def leg_var(leg: MarketInfo, cfg: Config = DEFAULT) -> Var:
    event, theme = leg.event_id, _theme(leg, cfg)
    split = _split_bet_type(leg.bet_type)
    if split is not None:
        kind = "".join(split)
        return Var(f"{event}:{kind}", event, leg.sport, kind, theme)
    if leg.exclusive_event:
        kind = f"winner:{leg.bet_type}"
        return Var(f"{event}:{kind}", event, leg.sport, kind, theme)
    key = leg.market_id
    if leg.subject in ("over", "under") and leg.line is not None:
        # Different lines of one prop share a variable, so drop the number from the question.
        key = re.sub(rf"(?<![\d.]){re.escape(f'{leg.line:g}')}(?![\d.])", "#", leg.question)
    kind = leg.bet_type or "market"
    return Var(f"{event}:{kind}:{key}", event, leg.sport, kind, theme)


def favorites(legs: Iterable[MarketInfo], probs: dict[str, float], siblings: Siblings = ()) -> dict[str, str]:
    """The stronger team per game. Margins are measured in its favor, whichever legs are in the combo."""
    views: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for leg, p in [*((leg, probs[leg.leg_id]) for leg in legs), *siblings]:
        if _is_margin(leg) and leg.subject != "draw":
            p = min(max(1 - p if leg.negated else p, 1e-6), 1 - 1e-6)
            margin = -_team_line(leg) + MARGIN_SD.get(leg.sport, 12.0) * float(ndtri(p))
            views[leg.event_id][leg.subject].append(margin)
    result = {}
    for event, teams in views.items():
        if len(teams) > 2:
            raise Rejected(RejectReason.AMBIGUOUS_TEAMS)
        mean = {t: sum(v) / len(v) for t, v in teams.items()}
        names = sorted(mean)
        if len(names) == 1:
            result[event] = names[0] if mean[names[0]] >= 0 else f"not {names[0]}"
        else:
            result[event] = names[0] if mean[names[0]] >= mean[names[1]] else names[1]
    return result


def _team_line(leg: MarketInfo) -> float:
    """The leg wins when its team's margin plus this line is above zero."""
    if leg.line is not None and leg.bet_type.endswith("spreads"):
        return leg.line
    return -0.5 if leg.exclusive_event else 0.0  # a three-way win must beat the draw


def _claim(leg: MarketInfo, favorite: dict[str, str]) -> Interval:
    """Outcomes of the underlying quantity for which the market's YES side is true."""
    if _is_margin(leg):
        if leg.subject == "draw":
            return -0.5, 0.5
        line, ref = _team_line(leg), favorite[leg.event_id]
        is_ref = leg.subject == ref if not ref.startswith("not ") else False
        return (-line, INF) if is_ref else (-INF, line)
    if leg.subject == "under":
        return -INF, leg.line or 0.0
    return (leg.line or 0.0, INF) if leg.subject == "over" else (0.0, INF)


def _complement(claim: Interval) -> list[Interval]:
    lo, hi = claim
    return [iv for iv in ((-INF, lo), (hi, INF)) if iv[0] < iv[1]]


def _intersect(a: list[Interval], b: list[Interval]) -> list[Interval]:
    pairs = ((max(x[0], y[0]), min(x[1], y[1])) for x in a for y in b)
    return [iv for iv in pairs if iv[0] < iv[1]]


# --- Turning leg prices into regions ---------------------------------------------------------


def _scaled_group(leg: MarketInfo, probs: dict[str, float], legs, siblings: Siblings) -> dict[str, float]:
    """YES probability per market for the leg's one-winner group, using the legs' own prices first."""
    key = (leg.event_id, leg.bet_type)
    group, subjects = {}, {}
    for other, p in siblings:
        if other.exclusive_event and (other.event_id, other.bet_type) == key:
            group[other.market_id] = 1 - p if other.negated else p
            subjects[other.market_id] = other.subject
    for other in legs:
        if other.exclusive_event and (other.event_id, other.bet_type) == key:
            p = probs[other.leg_id]
            group[other.market_id] = 1 - p if other.negated else p
            subjects[other.market_id] = other.subject
    total = sum(group.values())
    complete = len(group) == 3 and "draw" in subjects.values()
    if total > 1 or complete:
        group = {m: p / total for m, p in group.items()}
    return group


def _survival(points: list[tuple[float, float]], cfg: Config) -> dict[float, float]:
    """P(quantity > t) at each line. It must fall as t rises. Small violations are averaged away."""
    by_line: dict[float, list[float]] = defaultdict(list)
    for t, s in points:
        by_line[t].append(s)
    highest_later = -INF
    for t in sorted(by_line, reverse=True):
        highest_later = max(highest_later, *by_line[t])
        if highest_later - min(by_line[t]) > cfg.price_order_tolerance + 1e-9:
            raise Rejected(RejectReason.INCONSISTENT_PRICES)
    pools: list[list] = []  # [mean, weight, lines]
    for t in sorted(by_line):
        pools.append([sum(by_line[t]) / len(by_line[t]), len(by_line[t]), [t]])
        while len(pools) > 1 and pools[-1][0] > pools[-2][0]:
            mean, weight, lines = pools.pop()
            prev = pools[-1]
            prev[0] = (prev[0] * prev[1] + mean * weight) / (prev[1] + weight)
            prev[1] += weight
            prev[2] += lines
    return {t: mean for mean, _, lines in pools for t in lines}


def _threshold_region(var: Var, legs: list[MarketInfo], probs, siblings, favorite, cfg) -> Region:
    allowed, points = [(-INF, INF)], []
    for leg in legs:
        claim = _claim(leg, favorite)
        allowed = _intersect(allowed, _complement(claim) if leg.negated else [claim])
        yes = 1 - probs[leg.leg_id] if leg.negated else probs[leg.leg_id]
        if leg.exclusive_event:
            group = _scaled_group(leg, probs, legs, siblings)
            yes = group[leg.market_id]
            if leg.subject == "draw":
                wins = [(s, group[s.market_id]) for s, _ in siblings
                        if s.market_id in group and s.subject != "draw" and s.bet_type == leg.bet_type]
                if len(wins) != 2:
                    raise Rejected(RejectReason.MISSING_SIBLING)
                for team, p in wins:
                    lo, _ = _claim(team, favorite)
                    points.append((0.5, p) if lo > -INF else (-0.5, 1 - p))
                continue
        points.append((claim[0], yes) if claim[1] == INF else (claim[1], 1 - yes))
    if not allowed:
        raise Rejected(RejectReason.IMPOSSIBLE_COMBO)
    survival = _survival(points, cfg) | {-INF: 1.0, INF: 0.0}

    def z(t: float) -> float:
        return float(-ndtri(min(max(survival[t], 0.0), 1.0)))

    intervals = tuple(sorted((z(lo), z(hi)) for lo, hi in allowed))
    if sum(ndtr(hi) - ndtr(lo) for lo, hi in intervals) < 1e-6:
        raise Rejected(RejectReason.INCONSISTENT_PRICES)  # possible in theory, but the prices leave no room
    return Region(var, intervals)


def _winner_region(var: Var, legs: list[MarketInfo], probs, siblings, cfg) -> Region:
    """One race with one winner. The named winner, or every excluded candidate, sits at the top."""
    group = _scaled_group(legs[0], probs, legs, siblings)
    winners = {leg.market_id for leg in legs if not leg.negated}
    losers = {leg.market_id for leg in legs if leg.negated}
    if len(winners) > 1 or winners & losers:
        raise Rejected(RejectReason.IMPOSSIBLE_COMBO)
    if winners:
        return Region(var, ((float(-ndtri(group[winners.pop()])), INF),))
    excluded = sum(group[m] for m in losers)
    if excluded >= 1 - 1e-6:
        raise Rejected(RejectReason.INCONSISTENT_PRICES)
    return Region(var, ((-INF, float(-ndtri(excluded))),))


def regions_or_raise(legs: Sequence[MarketInfo], probs, siblings: Siblings, favorite, cfg: Config) -> list[Region]:
    by_var: dict[Var, list[MarketInfo]] = defaultdict(list)
    for leg in legs:
        by_var[leg_var(leg, cfg)].append(leg)
    per_event: dict[str, list[MarketInfo]] = defaultdict(list)
    for leg in legs:
        per_event[leg.event_id].append(leg)
    for group in per_event.values():
        if len(group) > 1 and any(leg.bet_type in cfg.score_exact_types for leg in group):
            raise Rejected(RejectReason.UNSUPPORTED_COMBO)
    return [
        _winner_region(var, group, probs, siblings, cfg) if var.kind.startswith("winner:")
        else _threshold_region(var, group, probs, siblings, favorite, cfg)
        for var, group in sorted(by_var.items(), key=lambda kv: kv[0].name)
    ]


def build_regions(
    legs: Sequence[MarketInfo], probs: dict[str, float], siblings: Siblings = (), cfg: Config = DEFAULT
) -> list[Region] | RejectReason:
    """One region per hidden variable, with all legs on that variable already combined."""
    try:
        return regions_or_raise(legs, probs, siblings, favorites(legs, probs, siblings), cfg)
    except Rejected as exc:
        return exc.reason


# --- Joint probability -----------------------------------------------------------------------

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(48)


def bvn_cdf(h, k, rho):
    """P(X < h, Y < k) for standard normals with correlation rho. Accepts arrays."""
    h, k = np.clip(h, -10, 10), np.clip(k, -10, 10)
    half = np.arcsin(rho) / 2
    theta = half[..., None] * (_NODES + 1) if np.ndim(half) else half * (_NODES + 1)
    s, c2 = np.sin(theta), np.cos(theta) ** 2
    h_, k_ = np.asarray(h)[..., None], np.asarray(k)[..., None]
    integrand = np.exp(-(h_**2 + k_**2 - 2 * h_ * k_ * s) / (2 * c2))
    return ndtr(h) * ndtr(k) + half * (integrand @ _WEIGHTS) / (2 * np.pi)


@lru_cache(maxsize=16)
def _sobol(dims: int) -> np.ndarray:
    points = qmc.Sobol(dims, scramble=True, seed=7).random(4096)
    return np.clip(points, 1e-12, 1 - 1e-12)


def _rectangle(lo: np.ndarray, hi: np.ndarray, corr: np.ndarray) -> float:
    n = len(lo)
    if n == 1:
        return float(ndtr(hi[0]) - ndtr(lo[0]))
    if n == 2:
        r = float(corr[0, 1])
        f = bvn_cdf(np.array([hi[0], lo[0], hi[0], lo[0]]), np.array([hi[1], hi[1], lo[1], lo[1]]), r)
        return float(f[0] - f[1] - f[2] + f[3])
    # Genz separation of variables on a fixed set of quasi-random points, so results never vary.
    chol, points = np.linalg.cholesky(corr), _sobol(n - 1)
    a, b = np.full(len(points), ndtr(lo[0])), np.full(len(points), ndtr(hi[0]))
    total, y = b - a, np.empty((n - 1, len(points)))
    for i in range(1, n):
        y[i - 1] = ndtri(np.clip(a + points[:, i - 1] * (b - a), 1e-300, 1 - 1e-16))
        shift = chol[i, :i] @ y[:i]
        a, b = ndtr((lo[i] - shift) / chol[i, i]), ndtr((hi[i] - shift) / chol[i, i])
        total = total * (b - a)
    return float(total.mean())


@lru_cache(maxsize=8192)
def _block_prob(intervals: tuple[tuple[Interval, ...], ...], corr: tuple[tuple[float, ...], ...]) -> float:
    matrix = np.array(corr)
    return sum(
        _rectangle(np.array([c[0] for c in choice]), np.array([c[1] for c in choice]), matrix)
        for choice in product(*intervals)
    )


def blocks(corr: np.ndarray) -> list[list[int]]:
    """Groups of variables connected by any correlation. Separate groups are independent."""
    unseen, out = set(range(len(corr))), []
    while unseen:
        stack, group = [min(unseen)], set()
        while stack:
            i = stack.pop()
            if i in group:
                continue
            group.add(i)
            stack += [j for j in unseen if j not in group and corr[i, j] != 0]
        unseen -= group
        out.append(sorted(group))
    return out


def joint_prob(regions: Sequence[Region], corr: np.ndarray) -> float:
    prob = 1.0
    for group in blocks(corr):
        sub = tuple(tuple(float(corr[i, j]) for j in group) for i in group)
        prob *= _block_prob(tuple(regions[i].intervals for i in group), sub)
    return min(max(prob, 0.0), 1.0)


joint_prob.cache_clear = _block_prob.cache_clear


def nearest_psd(matrix: np.ndarray) -> np.ndarray:
    """Closest usable correlation matrix: clip negative eigenvalues, then restore the unit diagonal."""
    values, vectors = np.linalg.eigh(matrix)
    if values[0] >= 1e-6:
        return matrix
    fixed = (vectors * np.maximum(values, 1e-6)) @ vectors.T
    scale = 1 / np.sqrt(np.diag(fixed))
    fixed = fixed * scale[:, None] * scale[None, :]
    np.fill_diagonal(fixed, 1.0)
    return (fixed + fixed.T) / 2
