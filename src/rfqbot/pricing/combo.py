"""Fair value of a combo: linked legs, settlement at 50-50, and how sure we are of it.

Legs are split into groups that can influence each other: one game, or markets sharing a theme.
Groups are independent, so their values multiply. Inside a group, soccer uses the score table,
American football and basketball link the margin with the total, and themes use a correlation.
"""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import ceil, floor, inf, prod

import numpy as np

from rfqbot.config import Config
from rfqbot.pricing.latent import (
    CorrelationModel,
    Region,
    Rho,
    Var,
    correlation_matrix,
    joint_prob,
    leg_var,
    reference_team,
    themes,
    threshold_region,
    variable_region,
)
from rfqbot.pricing.legs import LegEstimate, Rejected, RejectReason
from rfqbot.pricing.scores import GRID_TYPES, GamePricer, Siblings, result_prices, team_names
from rfqbot.types import MarketInfo

MARGIN_TOTAL_SPORTS = ("nfl", "cfb", "nba")
Legs = tuple[MarketInfo, ...]
# (legs, probabilities, side) -> chance that all legs win. side is -1 / 0 / +1 for low / best / high.
WinProb = Callable[[Legs, dict[str, float], int], float]


@dataclass(frozen=True, slots=True)
class ComboPrice:
    independent: float  # product of the legs' own values
    fair: float
    fair_lo: float  # at the least favorable end of the model's range
    fair_hi: float
    leg_sensitivity: tuple[tuple[str, float], ...]  # price change when one leg moves by its sigma
    unrelated_events: int  # independent groups beyond the first
    regions: tuple[Region, ...] = ()  # kept for callers of the first version, always empty
    corr: tuple[tuple[float, ...], ...] = ()


def linked_groups(legs: Sequence[MarketInfo], cfg: Config) -> list[Legs]:
    """Legs that can influence each other: same event, or a shared theme."""
    groups: list[tuple[set[str], list[MarketInfo]]] = []
    for leg in legs:
        keys, members = {leg.event_id, *(f"theme:{t}" for t in themes(leg, cfg))}, [leg]
        for group in [g for g in groups if g[0] & keys]:
            groups.remove(group)
            keys |= group[0]
            members = group[1] + members
        groups.append((keys, members))
    return [tuple(members) for _, members in groups]


# --- How each kind of group is linked --------------------------------------------------------


def favorite_strength(p_favorite: float) -> float:
    """The margin and total are only linked through who is favored. An even game has no link."""
    return min(max((p_favorite - 0.5) / 0.15, 0.0), 1.0)


def favorite_of(siblings: Siblings, event_id: str, cfg: Config) -> tuple[str, float]:
    """The moneyline favorite and how much of the margin-total correlation applies."""
    market = {leg.subject: p for leg, p in siblings if leg.event_id == event_id and leg.bet_type == "moneyline"}
    if len(market) != 2:
        raise Rejected(RejectReason.MISSING_SIBLING)
    total = sum(market.values())
    if abs(total - 1) > cfg.group_sum_tolerance + 1e-9:
        raise Rejected(RejectReason.INCONSISTENT_PRICES)
    name = max(sorted(market), key=market.get)
    return name, favorite_strength(market[name] / total)


def _margin_total(siblings: Siblings, model: CorrelationModel, cfg: Config) -> WinProb:
    def win(legs: Legs, probs: dict[str, float], side: int) -> float:
        by_var: dict[Var, list[MarketInfo]] = defaultdict(list)
        for leg in legs:
            by_var[leg_var(leg, cfg)].append(leg)
        if len(by_var) == 1:
            ((var, members),) = by_var.items()
            return joint_prob([variable_region(var, members, probs, cfg)], np.eye(1))
        favorite, strength = favorite_of(siblings, legs[0].event_id, cfg)
        margin, total = sorted(by_var, key=lambda v: v.kind)
        ref = reference_team(by_var[margin], favorite)
        m_region, (m_lo, m_hi) = threshold_region(margin, by_var[margin], probs, ref, cfg)
        t_region, (t_lo, t_hi) = threshold_region(total, by_var[total], probs, None, cfg)
        # A win by more than x points needs more than x points in total.
        needed = max(floor(m_lo) + 1 if m_lo > 0 else 0, floor(-m_hi) + 1 if m_hi < 0 else 0)
        if t_hi < inf and needed > ceil(t_hi) - 1:
            raise Rejected(RejectReason.IMPOSSIBLE_COMBO)
        if t_hi == inf and needed > t_lo:
            return joint_prob([m_region], np.eye(1))
        rho: Rho = model.rho(margin, total)

        def at(r: float) -> float:
            return joint_prob([m_region, t_region], np.array([[1, r * strength], [r * strength, 1]]))

        return at(rho.value) if side == 0 else (max if side > 0 else min)(at(rho.lo), at(rho.hi))

    return win


def _by_variable(model: CorrelationModel, cfg: Config) -> WinProb:
    """Races and markets in different events, correlated when they share a theme."""

    def win(legs: Legs, probs: dict[str, float], side: int) -> float:
        by_var: dict[Var, list[MarketInfo]] = defaultdict(list)
        for leg in legs:
            by_var[leg_var(leg, cfg)].append(leg)
        regions: list[Region] = [
            variable_region(v, by_var[v], probs, cfg) for v in sorted(by_var, key=lambda v: v.name)
        ]
        return joint_prob(regions, correlation_matrix(regions, model, side))

    return win


def _linker(legs: Legs, siblings: Siblings, model: CorrelationModel, cfg: Config) -> WinProb:
    """Chooses the model for a group of linked legs, or refuses it."""
    by_event: dict[str, set[Var]] = defaultdict(set)
    for leg in legs:
        by_event[leg.event_id].add(leg_var(leg, cfg))
    sport = legs[0].sport
    if sport == "soccer" and all(leg.bet_type in GRID_TYPES for leg in legs):
        game = [(s, p) for s, p in siblings if s.event_id == legs[0].event_id]
        return GamePricer(legs, game, model.score_model(), cfg).win_prob
    if sport in MARGIN_TOTAL_SPORTS and {v.kind for v in by_event[legs[0].event_id]} <= {"margin", "total"}:
        return _margin_total(siblings, model, cfg)
    if any(len(variables) > 1 for variables in by_event.values()):
        raise Rejected(RejectReason.UNSUPPORTED_COMBO)
    return _by_variable(model, cfg)


# --- Value of one group ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _GroupValue:
    fair: float
    lo: float
    hi: float
    moves: dict[str, float]


def _value_group(legs: Legs, single: dict[str, float], ests, siblings: Siblings, model, cfg: Config) -> _GroupValue:
    if len(legs) == 1:
        leg_id = legs[0].leg_id
        return _GroupValue(single[leg_id], single[leg_id], single[leg_id], {leg_id: ests[leg_id].sigma})
    if len(legs) > cfg.max_linked_legs:
        raise Rejected(RejectReason.TOO_MANY_LEGS)
    void = cfg.void_probability

    def without_void(price: float) -> float:
        return min(max((price - 0.5 * void) / (1 - void), 1e-6), 1 - 1e-6)

    base = {leg.leg_id: without_void(ests[leg.leg_id].prob) for leg in legs}
    win = _linker(legs, [(s, without_void(p)) for s, p in siblings], model, cfg)
    direct = win(legs, base, 0)

    # A combo is never worth more than the same combo with a leg removed.
    best: dict[Legs, float] = {(leg,): without_void(single[leg.leg_id]) for leg in legs}
    for size in range(2, len(legs) + 1):
        for subset in combinations(legs, size):
            value = min(best[subset[:i] + subset[i + 1:]] for i in range(size))
            try:
                value = min(value, direct if subset == legs else win(subset, base, 0))
            except Rejected:
                pass  # the full combo prices fine, so fall back to the cap
            best[subset] = value

    no_void = 1 - len(legs) * void
    fair = no_void * best[legs]
    fair += sum(0.5 * void * best[legs[:i] + legs[i + 1:]] for i in range(len(legs)))
    cap = min(single[leg.leg_id] for leg in legs)
    fair = min(fair, cap)
    lo, hi = (fair + no_void * (win(legs, base, side) - direct) for side in (-1, 1))

    def move(leg_id: str, sigma: float) -> float:
        """Price change when one leg moves by its sigma, up if possible, otherwise down."""
        for step in (sigma, -sigma):
            moved = base[leg_id] + step
            if 0 < moved < 1:
                try:
                    return no_void * abs(win(legs, base | {leg_id: moved}, 0) - direct)
                except Rejected:
                    continue  # the move would contradict another leg's price
        return fair

    moves = {leg.leg_id: move(leg.leg_id, ests[leg.leg_id].sigma) for leg in legs}
    return _GroupValue(fair, min(max(lo, 0.0), fair), min(max(hi, fair), cap), moves)


def _single_values(legs: Legs, ests: dict[str, LegEstimate], siblings: Siblings, cfg: Config) -> dict[str, float]:
    """Each leg on its own. Soccer results are scaled so win, draw and loss sum to 1."""
    values = {leg.leg_id: ests[leg.leg_id].prob for leg in legs}
    for leg in legs:
        game = [(s, p) for s, p in siblings if s.event_id == leg.event_id and s.bet_type == "moneyline"]
        if leg.sport == "soccer" and leg.bet_type == "moneyline" and team_names(game):
            scaled = result_prices([leg], values, game, cfg)
            if leg.subject in scaled:
                p = scaled[leg.subject]
                values[leg.leg_id] = min(values[leg.leg_id], 1 - p if leg.negated else p)
    return values


def price_combo(
    legs: Sequence[MarketInfo],
    ests: dict[str, LegEstimate],
    model: CorrelationModel,
    cfg: Config,
    siblings: Siblings = (),
) -> ComboPrice | RejectReason:
    """siblings: the full-game moneyline legs, with prices, of every game in the combo."""
    legs = tuple({leg.leg_id: leg for leg in legs}.values())
    if len(legs) > cfg.max_legs:
        return RejectReason.TOO_MANY_LEGS
    try:
        single = _single_values(legs, ests, siblings, cfg)
        groups = [_value_group(g, single, ests, siblings, model, cfg) for g in linked_groups(legs, cfg)]
    except Rejected as exc:
        return exc.reason
    fair, moves = prod(g.fair for g in groups), {}
    for i, group in enumerate(groups):
        others = prod(g.fair for j, g in enumerate(groups) if j != i)
        moves |= {leg_id: m * others for leg_id, m in group.moves.items()}
    return ComboPrice(
        prod(single.values()), fair, prod(g.lo for g in groups), prod(g.hi for g in groups),
        tuple((leg.leg_id, moves[leg.leg_id]) for leg in legs), len(groups) - 1,
    )
