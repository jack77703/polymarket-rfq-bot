"""Fair probability of one leg, with an honest measure of how unsure we are."""

from dataclasses import dataclass, replace
from enum import StrEnum

from rfqbot.config import Config
from rfqbot.types import E6, LegPrice, MarketInfo


class RejectReason(StrEnum):
    NO_TWO_SIDED_BOOK = "NO_TWO_SIDED_BOOK"
    CROSSED_BOOK = "CROSSED_BOOK"
    WIDE_SPREAD = "WIDE_SPREAD"
    STALE_PRICE = "STALE_PRICE"
    IN_PLAY = "IN_PLAY"
    CLOSED = "CLOSED"
    IMPOSSIBLE_COMBO = "IMPOSSIBLE_COMBO"
    INCONSISTENT_PRICES = "INCONSISTENT_PRICES"
    MISSING_SIBLING = "MISSING_SIBLING"
    AMBIGUOUS_TEAMS = "AMBIGUOUS_TEAMS"
    UNSUPPORTED_COMBO = "UNSUPPORTED_COMBO"
    TOO_MANY_LEGS = "TOO_MANY_LEGS"
    PRICE_OUT_OF_RANGE = "PRICE_OUT_OF_RANGE"
    NO_EDGE = "NO_EDGE"


class Rejected(Exception):
    """Raised inside the pricing code when a combo cannot be priced responsibly."""

    def __init__(self, reason: RejectReason):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class LegEstimate:
    leg_id: str
    prob: float
    sigma: float


def estimate_leg(price: LegPrice, info: MarketInfo, now_ms: int, cfg: Config) -> LegEstimate | RejectReason:
    if info.status in ("closed", "disabled"):
        return RejectReason.CLOSED
    if info.start_ms is not None and now_ms >= info.start_ms:
        return RejectReason.IN_PLAY
    if price.bid_e6 is None or price.ask_e6 is None:
        return RejectReason.NO_TWO_SIDED_BOOK
    bid, ask = price.bid_e6 / E6, price.ask_e6 / E6
    age_ms = now_ms - price.confirmed_ms

    if price.kind == "bar":
        if not 0 <= age_ms <= cfg.max_bar_age_ms:
            return RejectReason.STALE_PRICE
        return LegEstimate(price.leg_id, (bid + ask) / 2, cfg.bar_sigma)

    bid_depth, ask_depth = price.bid_depth_e6 / E6, price.ask_depth_e6 / E6
    if bid_depth <= 0 or ask_depth <= 0:
        return RejectReason.NO_TWO_SIDED_BOOK
    if bid > ask:
        return RejectReason.CROSSED_BOOK
    if price.ask_e6 - price.bid_e6 > cfg.max_leg_spread * E6:
        return RejectReason.WIDE_SPREAD
    if not 0 <= age_ms <= cfg.max_book_age_ms:
        return RejectReason.STALE_PRICE
    prob = (bid * ask_depth + ask * bid_depth) / (bid_depth + ask_depth)
    sigma = (ask - bid) / 2 + cfg.sigma_per_second * age_ms / 1000
    if min(bid_depth * bid, ask_depth * ask) < cfg.thin_depth_usd:
        sigma += cfg.thin_depth_sigma
    return LegEstimate(price.leg_id, prob, sigma)


def normalize_exclusive(ests: list[LegEstimate]) -> list[LegEstimate]:
    """Scale a complete set of mutually exclusive outcomes so it sums to 1."""
    total = sum(e.prob for e in ests)
    return [replace(e, prob=e.prob / total, sigma=e.sigma / total) for e in ests]
