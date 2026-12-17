"""Correlations estimated from finished games.

For each game we know the pre-game price and result of, say, the favorite winning and the total going
over. The correlation is the one that makes the observed joint results most likely given those prices.
Small samples are pulled toward a cautious default, and a bootstrap gives the range.
"""

import statistics
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Literal

import numpy as np
from scipy.special import ndtri

from rfqbot.config import Config
from rfqbot.pricing.latent import Rho, Var, bvn_cdf

GRID = np.linspace(-0.95, 0.95, 77)
PairKey = tuple[str, str, str]  # sport, then two variable kinds in alphabetical order


@dataclass(frozen=True, slots=True)
class GameLeg:
    """One resolved leg. For margins, `favorite` says which team it backs. Other legs must be the
    OVER or YES side, and their `favorite` value is ignored."""

    event_id: str
    sport: str
    var_type: str  # same names as Var.kind: "margin", "total", "first_half:margin", "both_teams_to_score"
    favorite: bool
    prob: float
    won: bool
    known_ms: int
    price_age_ms: int


def shrink(estimate: float, n: int, default: float, k: int) -> float:
    return (n * estimate + k * default) / (n + k)


def _clip(x: float, limit: float) -> float:
    return min(max(x, -limit), limit)


@dataclass(frozen=True)
class FittedCorrelation:
    pairs: dict[PairKey, Rho]
    price_age_ms: dict[PairKey, float]
    cfg: Config
    multiplier: float = 1.0
    endpoint: Literal["lo", "hi"] | None = None

    def rho(self, a: Var, b: Var) -> Rho:
        base = self._base(a, b)
        if self.endpoint:
            base = replace(base, value=getattr(base, self.endpoint))
        m, limit = self.multiplier, self.cfg.rho_limit
        return Rho(_clip(base.value * m, limit), _clip(base.lo * m, limit), _clip(base.hi * m, limit), base.n)

    def _base(self, a: Var, b: Var) -> Rho:
        if a.event_id == b.event_id:
            if not a.sport:
                return Rho(*self.cfg.rho_same_event, 0)
            fitted = self.pairs.get((a.sport, *sorted((a.kind, b.kind))))
            return fitted or Rho(*self.cfg.rho_same_game, 0)
        if a.theme and a.theme == b.theme:
            return Rho(*self.cfg.rho_same_theme, 0)
        return Rho(0.0, 0.0, 0.0, 0)

    def scale(self, multiplier: float) -> "FittedCorrelation":
        return replace(self, multiplier=multiplier)

    def at_endpoint(self, endpoint: Literal["lo", "hi"]) -> "FittedCorrelation":
        return replace(self, endpoint=endpoint)

    def table(self) -> list[dict]:
        return [
            {"sport": key[0], "pair": f"{key[1]} / {key[2]}", "games": r.n, "rho": round(r.value, 4),
             "lo": round(r.lo, 4), "hi": round(r.hi, 4),
             "median_price_age_hours": round(self.price_age_ms[key] / 3_600_000, 2)}
            for key, r in sorted(self.pairs.items())
        ]


def _upper_side(leg: GameLeg) -> tuple[float, bool]:
    """Restate an underdog result as the favorite's side, so every margin points the same way."""
    if leg.var_type.endswith("margin") and not leg.favorite:
        return 1 - leg.prob, not leg.won
    return leg.prob, leg.won


def _log_likelihood(rows: np.ndarray) -> np.ndarray:
    """Log probability of each game's joint result (rows) at each correlation on the grid (columns)."""
    p, won_p, q, won_q = rows.T
    p, q = np.clip(p, 1e-4, 1 - 1e-4), np.clip(q, 1e-4, 1 - 1e-4)
    h, k = ndtri(p), ndtri(q)
    out = np.empty((len(rows), len(GRID)))
    for i, rho in enumerate(GRID):
        both = bvn_cdf(h, k, rho)
        joint = np.where(won_p > 0, np.where(won_q > 0, both, p - both), np.where(won_q > 0, q - both, 1 - p - q + both))
        out[:, i] = np.log(np.maximum(joint, 1e-12))
    return out


def _peak(curves: np.ndarray) -> np.ndarray:
    """Maximum of each curve, refined between grid points with a parabola."""
    best = curves.argmax(axis=1)
    i = np.clip(best, 1, len(GRID) - 2)
    rows = np.arange(len(curves))
    left, mid, right = curves[rows, i - 1], curves[rows, i], curves[rows, i + 1]
    bend = left - 2 * mid + right
    offset = np.where(bend < 0, 0.5 * (left - right) / np.where(bend < 0, bend, 1), 0)
    refined = GRID[i] + np.clip(offset, -1, 1) * (GRID[1] - GRID[0])
    return np.where(best == i, refined, GRID[best])


def fit(history: Iterable[GameLeg], as_of_ms: int, cfg: Config) -> FittedCorrelation:
    """Estimate every same-game pair seen in history, using only results known by as_of_ms."""
    by_game: dict[tuple[str, str], dict[str, GameLeg]] = defaultdict(dict)
    for leg in history:
        if leg.known_ms > as_of_ms:
            continue
        kinds = by_game[leg.sport, leg.event_id]
        current = kinds.get(leg.var_type)
        # One line per quantity per game, the most balanced one. Extra lines are not new evidence.
        rank = (abs(leg.prob - 0.5), leg.prob, leg.won)
        if current is None or rank < (abs(current.prob - 0.5), current.prob, current.won):
            kinds[leg.var_type] = leg

    rows: dict[PairKey, list] = defaultdict(list)
    ages: dict[PairKey, list[int]] = defaultdict(list)
    for (sport, _), kinds in sorted(by_game.items()):
        for a, b in combinations(sorted(kinds), 2):
            rows[sport, a, b].append((*_upper_side(kinds[a]), *_upper_side(kinds[b])))
            ages[sport, a, b].append(max(kinds[a].price_age_ms, kinds[b].price_age_ms))

    pairs, default, k = {}, cfg.rho_same_game, cfg.rho_shrink_games
    for key, data in rows.items():
        curves, n = _log_likelihood(np.array(data, dtype=float)), len(data)
        weights = np.random.default_rng(7).multinomial(n, np.full(n, 1 / n), size=cfg.bootstrap_runs)
        lo, hi = np.quantile(_peak(weights @ curves), [0.05, 0.95])
        value = float(_peak(curves.sum(axis=0, keepdims=True))[0])
        pairs[key] = Rho(
            shrink(value, n, default[0], k),
            shrink(min(float(lo), value), n, default[1], k),
            shrink(max(float(hi), value), n, default[2], k),
            n,
        )
    return FittedCorrelation(pairs, {key: statistics.median(a) for key, a in ages.items()}, cfg)
