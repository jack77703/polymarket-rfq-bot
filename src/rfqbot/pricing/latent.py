"""Hidden-variable model for legs that are not priced from a soccer score table.

Each leg is a region of a standard normal variable, sized so the leg keeps its own fair probability.
Legs decided by the same quantity (a game's margin, its total, one race) share one variable, so
"over 44.5 implies over 41.5" and "only one side can win" hold exactly. Different variables are correlated.
"""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import Protocol

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from rfqbot.config import DEFAULT, Config
from rfqbot.pricing.legs import Rejected, RejectReason
from rfqbot.pricing.scores import ScoreModel, tolerance
from rfqbot.types import MarketInfo

INF = math.inf
PERIODS = ("first_half", "second_half", "q1", "q2", "q3", "q4")
Interval = tuple[float, float]


@dataclass(frozen=True, slots=True)
class Var:
    """One hidden variable. `kind` is what correlations are estimated for, e.g. "margin" or "total"."""

    name: str
    event_id: str
    sport: str
    kind: str
    themes: tuple[str, ...] = ()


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

    def score_model(self) -> ScoreModel: ...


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


def themes(leg: MarketInfo, cfg: Config = DEFAULT) -> tuple[str, ...]:
    return () if leg.sport else tuple(t for t in cfg.theme_tags if t in leg.tags)


def leg_var(leg: MarketInfo, cfg: Config = DEFAULT) -> Var:
    def var(kind: str, key: str = "") -> Var:
        name = f"{leg.event_id}:{kind}" + (f":{key}" if key else "")
        return Var(name, leg.event_id, leg.sport, kind, themes(leg, cfg))

    period, quantity = _split_bet_type(leg.bet_type) or ("", "")
    yes_no_winner = quantity == "margin" and leg.line is None and (leg.exclusive_event or leg.subject == "draw")
    if quantity and not yes_no_winner:
        return var(period + quantity)
    if leg.exclusive_event or yes_no_winner:
        return var(f"winner:{leg.bet_type}")
    if leg.subject in ("over", "under") and leg.line is not None:
        # Different lines of one prop share a variable, so drop the number from the question.
        number = re.escape(f"{leg.line:g}")
        return var(leg.bet_type, re.sub(rf"(?<![\d.]){number}(?![\d.])", "#", leg.question))
    return var(leg.bet_type or "market", leg.market_id)


def reference_team(legs: Sequence[MarketInfo], favorite: str | None = None) -> str:
    """The team whose margin counts as positive."""
    names = sorted({leg.subject for leg in legs})
    if len(set(names) | ({favorite} if favorite else set())) > 2:
        raise Rejected(RejectReason.AMBIGUOUS_TEAMS)
    return favorite or names[0]


def claim(leg: MarketInfo, var: Var, ref: str | None) -> tuple[bool, float]:
    """(True, t) when the leg wins above t on its variable, (False, t) when it wins below t."""
    line = leg.line or 0.0
    if var.kind.endswith("margin"):
        above, at = (True, -line) if leg.subject == ref else (False, line)
    else:
        above, at = leg.subject != "under", line
    return above != leg.negated, at


def threshold_region(
    var: Var, legs: Sequence[MarketInfo], probs: dict[str, float], ref: str | None, cfg: Config
) -> tuple[Region, Interval]:
    """All legs on one variable combined, plus the range of the real quantity they leave open."""
    above, below = {}, {}  # line -> lowest price seen for winning above / below it
    for leg in legs:
        is_above, at = claim(leg, var, ref)
        side = above if is_above else below
        side[at] = min(side.get(at, 1.0), probs[leg.leg_id])
    lo, hi = max(above, default=-INF), min(below, default=INF)
    if lo >= hi:
        raise Rejected(RejectReason.IMPOSSIBLE_COMBO)
    points = [(t, p) for t, p in above.items()] + [(t, 1 - p) for t, p in below.items()]
    for t, p in points:
        for u, q in points:
            if u > t and q - p > tolerance(min(p, q), cfg) + 1e-9:
                raise Rejected(RejectReason.INCONSISTENT_PRICES)  # a harder line cannot be likelier
    # The cheapest leg on each side sets the edge, so the result never beats any single leg.
    p_above, p_below = min(above.values(), default=1.0), min(below.values(), default=1.0)
    if p_above + p_below - 1 < 1e-9:
        raise Rejected(RejectReason.INCONSISTENT_PRICES)
    return Region(var, ((float(-ndtri(p_above)), float(ndtri(p_below))),)), (lo, hi)


def winner_region(var: Var, legs: Sequence[MarketInfo], probs: dict[str, float], cfg: Config) -> Region:
    """One race with one winner. The named winner sits at the top, excluded candidates are cut from it."""
    winners = {leg.market_id: probs[leg.leg_id] for leg in legs if not leg.negated}
    losers = {leg.market_id: 1 - probs[leg.leg_id] for leg in legs if leg.negated}
    if len(winners) > 1 or winners.keys() & losers.keys():
        raise Rejected(RejectReason.IMPOSSIBLE_COMBO)
    total = sum((winners | losers).values())
    if total > 1 + cfg.group_sum_tolerance + 1e-9:
        raise Rejected(RejectReason.INCONSISTENT_PRICES)
    if winners:
        return Region(var, ((float(-ndtri(*winners.values())), INF),))
    if total >= 1 - 1e-6:
        raise Rejected(RejectReason.INCONSISTENT_PRICES)
    return Region(var, ((-INF, float(-ndtri(total))),))


def variable_region(var: Var, legs: Sequence[MarketInfo], probs: dict[str, float], cfg: Config) -> Region:
    if var.kind.startswith("winner:"):
        return winner_region(var, legs, probs, cfg)
    ref = reference_team(legs) if var.kind.endswith("margin") else None
    return threshold_region(var, legs, probs, ref, cfg)[0]


# --- Correlation between variables -----------------------------------------------------------


def leans_up(region: Region) -> bool:
    """Whether the region sits in the upper half of its variable."""
    density = [np.exp(-np.square(iv) / 2) for iv in region.intervals]
    return sum(d[0] - d[1] for d in density) >= 0


def correlation_matrix(regions: Sequence[Region], model: CorrelationModel, side: int = 0) -> np.ndarray:
    """side 0: best estimate. +1 / -1: each pair at whichever end raises / lowers the combo price."""
    corr = np.eye(len(regions))
    for i, a in enumerate(regions):
        for j in range(i):
            b = regions[j]
            rho = model.rho(a.var, b.var)
            direction = side if leans_up(a) == leans_up(b) else -side
            corr[i, j] = corr[j, i] = rho.value if side == 0 else rho.hi if direction > 0 else rho.lo
    for group in blocks(corr):
        corr[np.ix_(group, group)] = nearest_psd(corr[np.ix_(group, group)])
    return corr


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
