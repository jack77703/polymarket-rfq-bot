"""Links between legs, estimated from finished games.

For each game we know the pre-game price and the result of, say, the favorite winning and the total going
over. The estimate is the value that makes the observed joint results most likely given those prices.
Small samples are pulled toward a cautious default, and a bootstrap over games gives the range.

Two things are estimated: the margin-total correlation in American football and basketball, and the
low-score (Dixon-Coles) correction of the soccer score table.
"""

import statistics
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import combinations
from typing import Literal

import numpy as np
from scipy.special import ndtri

from rfqbot.config import Config
from rfqbot.pricing.combo import MARGIN_TOTAL_SPORTS, favorite_strength
from rfqbot.pricing.latent import Rho, Var, bvn_cdf
from rfqbot.pricing.scores import (
    FIRST,
    SECOND,
    ScoreModel,
    base_table,
    goals_from_total,
    share_from_win,
)

GRID = np.linspace(-0.95, 0.95, 77)
DC_GRID = np.linspace(-0.3, 0.2, 51)
SOCCER_KINDS = ("both_teams_to_score", "margin", "total")


@dataclass(frozen=True, slots=True)
class GameLeg:
    """One resolved leg. Totals must be the OVER side and both teams to score the YES side."""

    event_id: str
    sport: str
    var_type: str  # "margin", "total" or "both_teams_to_score"
    favorite: bool  # for margins: whether the leg backs the favorite
    prob: float  # last price before the game
    won: bool
    known_ms: int
    price_age_ms: int
    line: float | None = None  # required for soccer totals. None on a margin means a plain win
    favorite_prob: float | None = None  # moneyline price of the favorite, needed when this is a spread


def shrink(estimate: float, n: int, default: float, k: int) -> float:
    return (n * estimate + k * default) / (n + k)


def _clip(x: float, limit: float) -> float:
    return min(max(x, -limit), limit)


@dataclass(frozen=True)
class FittedCorrelation:
    cfg: Config
    pairs: dict[str, Rho] = field(default_factory=dict)  # margin-total correlation by sport
    low_score: Rho | None = None
    price_age_ms: dict[str, float] = field(default_factory=dict)  # by sport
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
            return self.pairs.get(a.sport) or Rho(*self.cfg.rho_same_game, 0)
        if set(a.themes) & set(b.themes):
            return Rho(*self.cfg.rho_same_theme, 0)
        return Rho(0.0, 0.0, 0.0, 0)

    def score_model(self) -> ScoreModel:
        dc = self.low_score or Rho(*self.cfg.dixon_coles, 0)
        low, high = self.cfg.link_strength_range
        strength = {None: 1.0, "lo": low, "hi": high}[self.endpoint]
        value = getattr(dc, self.endpoint or "value")
        return ScoreModel(value, dc.lo, dc.hi, strength * self.multiplier)

    def scale(self, multiplier: float) -> "FittedCorrelation":
        return replace(self, multiplier=multiplier)

    def at_endpoint(self, endpoint: Literal["lo", "hi"]) -> "FittedCorrelation":
        return replace(self, endpoint=endpoint)

    def table(self) -> list[dict]:
        rows = [(sport, "margin / total", r) for sport, r in sorted(self.pairs.items())]
        if self.low_score:
            rows.append(("soccer", "score table, low-score correction", self.low_score))
        return [
            {"sport": sport, "pair": pair, "games": r.n, "rho": round(r.value, 4), "lo": round(r.lo, 4),
             "hi": round(r.hi, 4), "median_price_age_hours": round(self.price_age_ms[sport] / 3_600_000, 2)}
            for sport, pair, r in rows
        ]


# --- Likelihood of each game's results, one row per game and one column per candidate value --


def _joint_to_log(p, q, won_p, won_q, both) -> np.ndarray:
    """Log chance of the observed pair of results, given the chance that both legs win."""
    joint = np.where(won_p, np.where(won_q, both, p - both), np.where(won_q, q - both, 1 - p - q + both))
    return np.log(np.maximum(joint, 1e-12))


def _margin_total_curves(games: list[dict[str, GameLeg]]) -> tuple[np.ndarray, list[int]]:
    rows, ages = [], []
    for kinds in games:
        if not {"margin", "total"} <= kinds.keys():
            continue
        margin, total = kinds["margin"], kinds["total"]
        # Restate an underdog result from the favorite's side, so every margin points the same way.
        p, won = (margin.prob, margin.won) if margin.favorite else (1 - margin.prob, not margin.won)
        strength = favorite_strength(margin.favorite_prob if margin.favorite_prob is not None else p)
        if strength > 0:
            rows.append((p, won, total.prob, total.won, strength))
            ages.append(max(margin.price_age_ms, total.price_age_ms))
    if not rows:
        return np.empty((0, len(GRID))), []
    p, won_p, q, won_q, strength = np.array(rows, dtype=float).T
    p, q = np.clip(p, 1e-4, 1 - 1e-4), np.clip(q, 1e-4, 1 - 1e-4)
    h, k = ndtri(p), ndtri(q)
    columns = [_joint_to_log(p, q, won_p > 0, won_q > 0, bvn_cdf(h, k, rho * strength)) for rho in GRID]
    return np.stack(columns, axis=1), ages


@lru_cache(maxsize=20_000)
def _score_odds(goals: float, win_prob: float | None, kinds: tuple[str, ...], line: float) -> np.ndarray:
    """Odds ratio between each pair of results, for every candidate low-score correction."""
    shares = [0.5 if win_prob is None else share_from_win(goals, win_prob, dc) for dc in DC_GRID]
    tables = base_table(goals, shares, DC_GRID)
    masks = {"margin": FIRST > SECOND, "total": FIRST + SECOND > line,
             "both_teams_to_score": (FIRST > 0) & (SECOND > 0)}
    out = []
    for a, b in combinations(kinds, 2):
        x, y = masks[a], masks[b]
        both, neither, only_a, only_b = (
            np.maximum(tables[:, m].sum(axis=1), 1e-9) for m in (x & y, ~x & ~y, x & ~y, ~x & y)
        )
        out.append(both * neither / (only_a * only_b))
    return np.array(out)


def _both_from_odds(p: float, q: float, odds: np.ndarray) -> np.ndarray:
    """Chance both legs win, from their own prices and the odds ratio between them."""
    d = odds - 1
    safe = np.where(np.abs(d) < 1e-9, 1.0, d)
    s = 1 + (p + q) * d
    root = np.sqrt(np.maximum(s**2 - 4 * odds * d * p * q, 0))
    return np.where(np.abs(d) < 1e-9, p * q, (s - root) / (2 * safe))


def _score_curves(games: list[dict[str, GameLeg]], cfg: Config) -> tuple[np.ndarray, list[int]]:
    curves, ages = [], []
    for legs in games:
        kinds = tuple(k for k in SOCCER_KINDS if k in legs)
        if len(kinds) < 2:
            continue
        total, margin = legs.get("total"), legs.get("margin")
        line = total.line if total else 2.5
        goals = goals_from_total(line, total.prob) if total else cfg.neutral_goals[0]
        odds = _score_odds(goals, margin.prob if margin else None, kinds, line)
        curve = np.zeros(len(DC_GRID))
        for (a, b), ratio in zip(combinations(kinds, 2), odds, strict=True):
            x, y = legs[a], legs[b]
            curve += _joint_to_log(x.prob, y.prob, x.won, y.won, _both_from_odds(x.prob, y.prob, ratio))
        curves.append(curve)
        ages.append(max(legs[k].price_age_ms for k in kinds))
    return np.array(curves).reshape(-1, len(DC_GRID)), ages


# --- Estimate, shrinkage and range -----------------------------------------------------------


def _peak(curves: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Maximum of each curve, refined between grid points with a parabola."""
    best = curves.argmax(axis=1)
    i = np.clip(best, 1, len(grid) - 2)
    rows = np.arange(len(curves))
    left, mid, right = curves[rows, i - 1], curves[rows, i], curves[rows, i + 1]
    bend = left - 2 * mid + right
    offset = np.where(bend < 0, 0.5 * (left - right) / np.where(bend < 0, bend, 1), 0)
    refined = grid[i] + np.clip(offset, -1, 1) * (grid[1] - grid[0])
    return np.where(best == i, refined, grid[best])


def _estimate(curves: np.ndarray, grid: np.ndarray, default: tuple[float, float, float], cfg: Config) -> Rho:
    n, k = len(curves), cfg.rho_shrink_games
    weights = np.random.default_rng(7).multinomial(n, np.full(n, 1 / n), size=cfg.bootstrap_runs)
    lo, hi = np.quantile(_peak(weights @ curves, grid), [0.05, 0.95])
    value = float(_peak(curves.sum(axis=0, keepdims=True), grid)[0])
    return Rho(
        shrink(value, n, default[0], k),
        shrink(min(float(lo), value), n, default[1], k),
        shrink(max(float(hi), value), n, default[2], k),
        n,
    )


def _usable(leg: GameLeg) -> bool:
    if leg.sport in MARGIN_TOTAL_SPORTS:
        return leg.var_type in ("margin", "total")
    if leg.sport != "soccer":
        return False
    if leg.var_type == "margin":
        return leg.line in (None, -0.5)  # only a plain win fixes how the goals are shared
    return leg.var_type == "both_teams_to_score" or (leg.var_type == "total" and leg.line is not None)


def fit(history: Iterable[GameLeg], as_of_ms: int, cfg: Config) -> FittedCorrelation:
    """Estimate every link from history, using only results known by as_of_ms."""

    def rank(leg: GameLeg):
        # One line per quantity per game, the most balanced one. Extra lines are not new evidence.
        vague = leg.var_type == "margin" and leg.line is not None and leg.favorite_prob is None
        return vague, abs(leg.prob - 0.5), leg.prob, leg.won, leg.line or 0.0

    by_game: dict[str, dict[str, dict[str, GameLeg]]] = defaultdict(lambda: defaultdict(dict))
    for leg in history:
        if leg.known_ms > as_of_ms or not _usable(leg):
            continue
        kinds = by_game[leg.sport][leg.event_id]
        if leg.var_type not in kinds or rank(leg) < rank(kinds[leg.var_type]):
            kinds[leg.var_type] = leg

    pairs, ages, low_score = {}, {}, None
    for sport, found in by_game.items():
        games = [found[event] for event in sorted(found)]
        if sport == "soccer":
            curves, age = _score_curves(games, cfg)
            if age:
                low_score = _estimate(curves, DC_GRID, cfg.dixon_coles, cfg)
        else:
            curves, age = _margin_total_curves(games)
            if age:
                pairs[sport] = _estimate(curves, GRID, cfg.rho_same_game, cfg)
        if age:
            ages[sport] = statistics.median(age)
    return FittedCorrelation(cfg, pairs, low_score, ages)
