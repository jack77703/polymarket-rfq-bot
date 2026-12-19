"""Raw payload to normalized events, one function per kind of raw record."""

import json

from rfqbot.market_data.metadata import parse_gamma_market
from rfqbot.types import Event, FeedGap, LegPrice, LegSettled, MarketTrade, RfqReceived


def _checked(direction: str, legs, *positive: int) -> tuple[str, ...]:
    if direction not in ("BUY", "SELL"):
        raise ValueError(f"unknown direction {direction!r}")
    if not isinstance(legs, list) or not legs or not all(isinstance(x, str) for x in legs):
        raise ValueError("legs must be a non-empty list of IDs")
    if any(x <= 0 for x in positive):
        raise ValueError("price and size must be positive")
    return tuple(legs)


def rfq_message(payload: str, seq: int, recv_ms: int, source: str) -> list[Event]:
    d = json.loads(payload)
    match d.get("type"):
        case "RFQ_REQUEST":
            size = int(d["requested_size"]["value_e6"])
            unit = d["requested_size"]["unit"]
            if unit not in ("notional", "shares"):
                raise ValueError(f"unknown size unit {unit!r}")
            legs = _checked(d["direction"], d["leg_position_ids"], size)
            return [RfqReceived(seq, recv_ms, source, d["rfq_id"], d["condition_id"], legs, d["direction"],
                                unit, size, int(d["submission_deadline"]))]
        case "RFQ_TRADE":
            price, size = int(d["price_e6"]), int(d["size_e6"])
            legs = _checked(d["direction"], d["leg_position_ids"], price, size)
            return [MarketTrade(seq, recv_ms, source, d["rfq_id"], d["condition_id"], legs, d["direction"],
                                price, size, int(d["executed_at"]))]
    return []


def leg_price(payload: str, seq: int, recv_ms: int, source: str) -> list[Event]:
    return [LegPrice(seq, recv_ms, source, **json.loads(payload))]


def settlement(payload: str, seq: int, recv_ms: int, source: str) -> list[Event]:
    d = json.loads(payload)
    return [LegSettled(seq, recv_ms, source, d["leg_id"], d["payout_e6"])]


def gap(payload: str, seq: int, recv_ms: int, source: str) -> list[Event]:
    d = json.loads(payload)
    return [FeedGap(seq, recv_ms, source, d["start_ms"], d["end_ms"])]


def gamma_market(payload: str, seq: int, recv_ms: int, source: str) -> list[Event]:
    return parse_gamma_market(json.loads(payload), seq, recv_ms, source)


NORMALIZERS = {
    "rfq_ws": rfq_message,
    "rfq_traded": rfq_message,  # outside the random sample, saved only because it traded
    "leg_price": leg_price,
    "settlement": settlement,
    "gap": gap,
    "gamma_market": gamma_market,
}
