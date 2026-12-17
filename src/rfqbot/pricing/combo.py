"""Fair value of a combo: correlated legs, settlement at 50-50, and how sure we are of it."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from rfqbot.config import Config
from rfqbot.pricing.latent import (
    CorrelationModel,
    Region,
    Rejected,
    Siblings,
    blocks,
    favorites,
    joint_prob,
    nearest_psd,
    regions_or_raise,
)
from rfqbot.pricing.legs import LegEstimate, RejectReason
from rfqbot.types import MarketInfo


@dataclass(frozen=True, slots=True)
class ComboPrice:
    independent: float  # product of the legs' own values
    fair: float
    fair_lo: float  # at the least favorable end of the correlation range
    fair_hi: float
    leg_sensitivity: tuple[tuple[str, float], ...]  # price change when one leg moves by its sigma
    unrelated_events: int  # independent groups beyond the first
    regions: tuple[Region, ...]
    corr: tuple[tuple[float, ...], ...]


def _leans_up(region: Region) -> bool:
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
            direction = side if _leans_up(a) == _leans_up(b) else -side
            corr[i, j] = corr[j, i] = rho.value if side == 0 else rho.hi if direction > 0 else rho.lo
    return nearest_psd(corr)


def price_combo(
    legs: Sequence[MarketInfo],
    ests: dict[str, LegEstimate],
    model: CorrelationModel,
    cfg: Config,
    siblings: Siblings = (),
) -> ComboPrice | RejectReason:
    legs = list({leg.leg_id: leg for leg in legs}.values())
    if len(legs) > cfg.max_legs:
        return RejectReason.TOO_MANY_LEGS
    void = cfg.void_probability

    def without_void(price: float) -> float:
        return min(max((price - 0.5 * void) / (1 - void), 1e-6), 1 - 1e-6)

    base = {leg.leg_id: without_void(ests[leg.leg_id].prob) for leg in legs}
    siblings = [(leg, without_void(p)) for leg, p in siblings]

    def value(subset: Sequence[MarketInfo], probs: dict[str, float], side: int = 0) -> float:
        """Expected payout, allowing for one leg settling at 50-50."""

        def all_win(chosen: Sequence[MarketInfo]) -> float:
            if not chosen:
                return 1.0
            regions = regions_or_raise(chosen, probs, siblings, favorite, cfg)
            return joint_prob(regions, correlation_matrix(regions, model, side))

        total = (1 - len(subset) * void) * all_win(subset)
        if void:
            total += sum(void * 0.5 * all_win([x for x in subset if x is not leg]) for leg in subset)
        return total

    try:
        favorite = favorites(legs, base, siblings)
        regions = regions_or_raise(legs, base, siblings, favorite, cfg)
        corr = correlation_matrix(regions, model)
        fair = value(legs, base)
        independent = 1.0
        for leg in legs:
            independent *= value([leg], base)
        low, high = value(legs, base, -1), value(legs, base, +1)
        sensitivity = []
        for leg in legs:
            sensitivity.append((leg.leg_id, _move(value, legs, base, leg.leg_id, ests[leg.leg_id].sigma, fair)))
    except Rejected as exc:
        return exc.reason
    return ComboPrice(
        independent, fair, min(low, fair), max(high, fair), tuple(sensitivity),
        len(blocks(corr)) - 1, tuple(regions), tuple(tuple(map(float, row)) for row in corr),
    )


def _move(value, legs, base: dict[str, float], leg_id: str, sigma: float, fair: float) -> float:
    """Price change when one leg moves by its sigma, up if possible, otherwise down."""
    for step in (sigma, -sigma):
        moved = base[leg_id] + step
        if 0 < moved < 1:
            try:
                return abs(value(legs, base | {leg_id: moved}) - fair)
            except Rejected:
                continue  # the move would make nested prices cross
    return fair
