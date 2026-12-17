"""Soccer combos priced from a table of final scores.

Every full-game soccer market is a statement about the final score, so the links between legs come from
the score itself: both teams scoring means at least two goals, a draw means few goals, and so on.
The table starts from two Poisson goal counts with a Dixon-Coles correction for low scores. It is then
tilted as little as possible until it agrees with the market price of every leg in the combo.
"""

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import gammaln

from rfqbot.config import Config
from rfqbot.pricing.legs import Rejected, RejectReason
from rfqbot.types import MarketInfo

MAX_GOALS = 10
GOALS = np.arange(MAX_GOALS + 1)
FIRST, SECOND = (g.ravel() for g in np.meshgrid(GOALS, GOALS, indexing="ij"))  # goals by team 1 and team 2
SHARES = np.linspace(0.02, 0.98, 97)
RATES = np.linspace(0.1, 9.0, 357)
GRID_TYPES = (
    "moneyline", "spreads", "totals", "both_teams_to_score", "soccer_exact_score", "soccer_team_totals"
)
Siblings = Sequence[tuple[MarketInfo, float]]


@dataclass(frozen=True, slots=True)
class ScoreModel:
    """Low-score correction, and how strongly legs are linked: 0 is independent, 1 is the score table."""

    dc: float
    dc_lo: float
    dc_hi: float
    strength: float = 1.0


# --- Base table ------------------------------------------------------------------------------


def _poisson(rate) -> np.ndarray:
    rate = np.asarray(rate, dtype=float)[..., None]
    return np.exp(GOALS * np.log(rate) - rate - gammaln(GOALS + 1))


def base_table(total: float, share, dc) -> np.ndarray:
    """Chance of every final score. Arrays of shares and corrections give one row per pair."""
    share, dc = np.asarray(share, dtype=float), np.asarray(dc, dtype=float)
    a, b = total * share, total * (1 - share)
    table = _poisson(a)[..., :, None] * _poisson(b)[..., None, :]
    for x, y, factor in ((0, 0, 1 - a * b * dc), (0, 1, 1 + a * dc), (1, 0, 1 + b * dc), (1, 1, 1 - dc)):
        table[..., x, y] *= np.maximum(factor, 1e-6)
    table = table.reshape(*table.shape[:-2], -1)
    return table / table.sum(axis=-1, keepdims=True)


@lru_cache(maxsize=64)
def _over_curve(line: float) -> np.ndarray:
    return 1 - _poisson(RATES)[:, GOALS < line].sum(axis=1)


def goals_from_total(line: float, over: float) -> float:
    """Expected goals that give this chance of going over the line."""
    return float(np.interp(over, _over_curve(line), RATES))


@lru_cache(maxsize=512)
def _result_curves(total: float) -> tuple[np.ndarray, np.ndarray]:
    """Chance of a win by team 1 and by team 2, for each way of sharing the goals."""
    p, q = _poisson(total * SHARES), _poisson(total * (1 - SHARES))
    p_below, q_below = (np.cumsum(x, axis=1) - x for x in (p, q))
    return (p * q_below).sum(axis=1), (q * p_below).sum(axis=1)


def share_from_supremacy(total: float, difference: float) -> float:
    win, lose = _result_curves(total)
    return float(np.interp(difference, win - lose, SHARES))


def share_from_win(total: float, win_prob: float, dc: float) -> float:
    # The low-score correction moves both teams' win chances by the same amount.
    shift = dc * total**2 * SHARES * (1 - SHARES) * np.exp(-total)
    return float(np.interp(win_prob, _result_curves(total)[0] + shift, SHARES))


# --- Legs as sets of scores ------------------------------------------------------------------


def team_names(siblings: Siblings) -> tuple[str, str] | None:
    """Both teams, when the full win / draw / win market is available."""
    subjects = {leg.subject for leg, _ in siblings if leg.bet_type == "moneyline"}
    teams = sorted(subjects - {"draw"})
    return (teams[0], teams[1]) if "draw" in subjects and len(teams) == 2 else None


def _team_index(name: str, teams: tuple[str, str] | None) -> int:
    if teams is None:
        raise Rejected(RejectReason.MISSING_SIBLING)
    if name not in teams:
        raise Rejected(RejectReason.AMBIGUOUS_TEAMS)
    return teams.index(name)


def leg_mask(leg: MarketInfo, teams: tuple[str, str] | None) -> tuple[str, np.ndarray]:
    """Which quantity the leg is about, and the final scores for which it wins."""
    kind, line = leg.bet_type, leg.line or 0.0
    if kind == "moneyline" and leg.subject == "draw":
        group, mask = "margin", FIRST == SECOND
    elif kind in ("moneyline", "spreads"):
        margin = FIRST - SECOND if _team_index(leg.subject, teams) == 0 else SECOND - FIRST
        group, mask = "margin", margin + (line if kind == "spreads" else 0) > 0
    elif kind == "both_teams_to_score":
        group, mask = "both_score", (FIRST > 0) & (SECOND > 0)
    elif kind == "soccer_exact_score":
        found = re.search(r"Exact Score:\s*(.+?)\s+(\d+)\s*-\s*(\d+)\s+(.+?)\s*\??$", leg.question)
        if not found:
            raise Rejected(RejectReason.UNSUPPORTED_COMBO)  # e.g. "any other score"
        left, x, y, right = found.groups()
        if _team_index(left, teams) == _team_index(right, teams):
            raise Rejected(RejectReason.AMBIGUOUS_TEAMS)
        ours, theirs = (FIRST, SECOND) if _team_index(left, teams) == 0 else (SECOND, FIRST)
        group, mask = "exact", (ours == int(x)) & (theirs == int(y))
    elif kind in ("totals", "soccer_team_totals"):
        goals, group = FIRST + SECOND, "total"
        if kind == "soccer_team_totals":
            named = [t for t in teams or () if re.search(rf"(^|: ){re.escape(t)}( Team Total:)? O/U", leg.question)]
            team = _team_index(named[0] if len(named) == 1 else "", teams)
            goals, group = (FIRST, SECOND)[team], f"team_total:{team}"
        mask = goals < line if leg.subject == "under" else goals > line
    else:
        raise Rejected(RejectReason.UNSUPPORTED_COMBO)
    return group, ~mask if leg.negated else mask


# --- Agreeing with market prices -------------------------------------------------------------


def tolerance(p: float, cfg: Config) -> float:
    """How far two related prices may disagree. Tight for longshots, where 2 cents is a lot."""
    return max(0.0015, min(cfg.price_order_tolerance, 0.25 * min(p, 1 - p)))


def fit_table(base: np.ndarray, masks: np.ndarray, targets: np.ndarray, cfg: Config) -> np.ndarray:
    """The table closest to `base` in which each set of scores has its market probability."""
    theta, log_base = np.zeros(len(targets)), np.log(base)

    def tilt(t: np.ndarray) -> tuple[np.ndarray, float]:
        logits = log_base + t @ masks
        top = logits.max()
        weights = np.exp(logits - top)
        return weights / weights.sum(), float(np.log(weights.sum()) + top - t @ targets)

    table, loss = tilt(theta)
    converged = False
    for _ in range(40):
        means = masks @ table
        gap = means - targets
        if np.abs(gap).max() < 1e-9:
            converged = True
            break
        curvature = (masks * table) @ masks.T - np.outer(means, means) + 1e-11 * np.eye(len(targets))
        step = np.linalg.solve(curvature, gap)
        step *= min(1.0, 5 / np.abs(step).max())
        for _ in range(8):
            new_table, new_loss = tilt(theta - step)
            if new_loss <= loss + 1e-12:
                break
            step /= 2
        theta, table, loss = theta - step, new_table, new_loss
        if np.abs(theta).max() > 60:
            break
    if not converged:
        table = _closest_match(base, masks, targets, cfg)
    positive = table > 0
    if float((table[positive] * np.log(table[positive] / base[positive])).sum()) > cfg.max_grid_divergence:
        raise Rejected(RejectReason.INCONSISTENT_PRICES)
    return table


def _closest_match(base, masks, targets, cfg: Config) -> np.ndarray:
    """Prices that slightly contradict each other: cycle through them and accept a small mismatch."""
    table = base.copy()
    for _ in range(60):
        for mask, p in zip(masks, targets, strict=True):
            inside = float(mask @ table)
            if not 1e-12 < inside < 1 - 1e-12:
                raise Rejected(RejectReason.INCONSISTENT_PRICES)
            table = table * np.where(mask > 0, p / inside, (1 - p) / (1 - inside))
    if any(abs(g) > tolerance(p, cfg) for g, p in zip(masks @ table - targets, targets, strict=True)):
        raise Rejected(RejectReason.INCONSISTENT_PRICES)
    return table


def result_prices(legs: Sequence[MarketInfo], probs: dict[str, float], siblings: Siblings, cfg: Config):
    """Win / draw / win probabilities that sum to 1. The combo's own legs keep their prices."""
    group = {leg.subject: 1 - p if leg.negated else p for leg, p in siblings if leg.bet_type == "moneyline"}
    total = sum(group.values())
    if abs(total - 1) > cfg.group_sum_tolerance + 1e-9:
        raise Rejected(RejectReason.INCONSISTENT_PRICES)
    own = {}
    for leg in legs:
        if leg.bet_type == "moneyline" and leg.subject in group:
            own[leg.subject] = (1 - probs[leg.leg_id] if leg.negated else probs[leg.leg_id]) / total
    rest = sum(p for s, p in group.items() if s not in own)
    left = 1 - sum(own.values())
    if len(own) == len(group):
        return {s: p / (1 - left) for s, p in own.items()}
    if left <= 1e-6:
        raise Rejected(RejectReason.INCONSISTENT_PRICES)
    return own | {s: p * left / rest for s, p in group.items() if s not in own}


class GamePricer:
    """Prices any subset of one soccer game's legs."""

    def __init__(self, legs: Sequence[MarketInfo], siblings: Siblings, model: ScoreModel, cfg: Config):
        self.siblings = [(s, p) for s, p in siblings if s.bet_type == "moneyline"]
        self.teams = team_names(self.siblings)
        if self.teams is None:
            if any(leg.bet_type != "totals" for leg in legs):
                raise Rejected(RejectReason.MISSING_SIBLING)
            self.siblings = []
        self.model, self.cfg = model, cfg
        self.masks = {leg.leg_id: leg_mask(leg, self.teams) for leg in legs}

    def table(self, legs, probs, dc: float, neutral: float) -> np.ndarray:
        rows, targets, share = [], [], 0.5
        overs = [(leg.line, 1 - probs[leg.leg_id] if leg.subject == "under" else probs[leg.leg_id])
                 for leg in legs if leg.bet_type == "totals"]
        goals = sum(goals_from_total(*x) for x in overs) / len(overs) if overs else neutral
        if self.teams:
            result = result_prices(legs, probs, self.siblings, self.cfg)
            first, second = (result[t] for t in self.teams)
            share = share_from_supremacy(goals, first - second)
            rows += [FIRST > SECOND, SECOND > FIRST]
            targets += [first, second]
        for leg in legs:
            if leg.bet_type != "moneyline":
                rows.append(self.masks[leg.leg_id][1])
                targets.append(probs[leg.leg_id])
        return fit_table(base_table(goals, share, dc), np.array(rows, dtype=float), np.array(targets), self.cfg)

    def win_prob(self, legs: Sequence[MarketInfo], probs: dict[str, float], side: int = 0) -> float:
        """Chance all legs win. side -1 / +1: the low / high end of the model's range."""
        groups: dict[str, np.ndarray] = defaultdict(lambda: np.ones(len(FIRST), dtype=bool))
        for leg in legs:
            group, mask = self.masks[leg.leg_id]
            groups[group] = groups[group] & mask
        if not np.logical_and.reduce(list(groups.values())).any():
            raise Rejected(RejectReason.IMPOSSIBLE_COMBO)
        m, neutral = self.model, self.cfg.neutral_goals
        if side == 0:
            return linked_prob(self.table(legs, probs, m.dc, neutral[0]), groups, m.strength)
        options = [(m.dc_lo, neutral[0], 1.0), (m.dc_hi, neutral[0], 1.0),
                   *((m.dc, neutral[0], s) for s in self.cfg.link_strength_range)]
        if not any(leg.bet_type == "totals" for leg in legs):
            options += [(m.dc, goals, 1.0) for goals in neutral[1:]]
        values = []
        for dc, goals, strength in options:
            try:
                values.append(linked_prob(self.table(legs, probs, dc, goals), groups, m.strength * strength))
            except Rejected:
                continue
        return (max if side > 0 else min)(values) if values else self.win_prob(legs, probs)


def linked_prob(table: np.ndarray, groups: dict[str, np.ndarray], strength: float) -> float:
    """Moves between independence (0) and the score table (1), never past what logic allows."""
    masks = list(groups.values())
    for mask in list(masks):  # drop anything the other legs already guarantee
        others = [m for m in masks if m is not mask]
        if others and not (np.logical_and.reduce(others) & ~mask).any():
            masks = others
    joint = float(table[np.logical_and.reduce(masks)].sum())
    if strength == 1 or len(masks) == 1:
        return joint
    each = [float(table[m].sum()) for m in masks]
    apart = float(np.prod(each))
    return float(np.clip(apart + strength * (joint - apart), max(0.0, sum(each) - len(each) + 1), min(each)))
