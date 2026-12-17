"""Events and shared domain types. Money, prices and sizes are integers in millionths (e6)."""

from dataclasses import dataclass
from typing import Literal

E6 = 1_000_000
Direction = Literal["BUY", "SELL"]


def to_e6(x: float) -> int:
    return round(x * E6)


@dataclass(frozen=True, slots=True)
class RfqReceived:
    seq: int
    recv_ms: int
    source: str
    rfq_id: str
    condition_id: str
    leg_ids: tuple[str, ...]
    direction: Direction
    size_unit: Literal["notional", "shares"]
    size_e6: int
    deadline_ms: int


@dataclass(frozen=True, slots=True)
class MarketTrade:
    seq: int
    recv_ms: int
    source: str
    rfq_id: str
    condition_id: str
    leg_ids: tuple[str, ...]
    direction: Direction
    price_e6: int
    size_e6: int
    executed_ms: int


@dataclass(frozen=True, slots=True)
class LegPrice:
    seq: int
    recv_ms: int
    source: str
    leg_id: str
    bid_e6: int | None
    ask_e6: int | None
    bid_depth_e6: int
    ask_depth_e6: int
    confirmed_ms: int
    kind: Literal["book", "bar"] = "book"


@dataclass(frozen=True, slots=True)
class MarketInfo:
    seq: int
    recv_ms: int
    source: str
    leg_id: str
    market_id: str
    event_id: str
    outcome: str
    outcome_index: int
    question: str
    sport: str
    bet_type: str
    line: float | None
    tags: tuple[str, ...]
    start_ms: int | None
    exclusive_event: bool
    status: str
    # What the market's YES side claims: a team name, "draw", "over", "under", or "yes" for anything else.
    subject: str = "yes"
    # True when this leg is the opposite (NO) side of that claim.
    negated: bool = False
    # Order book token. It differs from leg_id on older markets.
    token_id: str = ""


@dataclass(frozen=True, slots=True)
class LegSettled:
    seq: int
    recv_ms: int
    source: str
    leg_id: str
    payout_e6: int


@dataclass(frozen=True, slots=True)
class FeedGap:
    seq: int
    recv_ms: int
    source: str
    start_ms: int
    end_ms: int | None  # None while the feed is still down


Event = RfqReceived | MarketTrade | LegPrice | MarketInfo | LegSettled | FeedGap
EVENT_TYPES = {c.__name__: c for c in (RfqReceived, MarketTrade, LegPrice, MarketInfo, LegSettled, FeedGap)}
