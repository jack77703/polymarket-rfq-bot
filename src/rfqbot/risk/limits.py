"""Turns inventory into a response: quote normally, widen, reduce or reject."""

from dataclasses import dataclass
from typing import Literal

from rfqbot.config import Config
from rfqbot.risk.portfolio import Portfolio, exposure_keys
from rfqbot.types import E6, Direction, MarketInfo

Response = Literal["NORMAL", "WIDEN", "REDUCE", "REJECT"]


@dataclass(frozen=True, slots=True)
class SizeDecision:
    shares_e6: int
    loss_e6: int
    usage: float
    response: Response
    binding_limit: str  # the limit with the least room


def _limit_e6(kind: str, cfg: Config) -> int:
    return getattr(cfg, f"limit_{kind}") * E6


def touched_usage(infos: list[MarketInfo], portfolio: Portfolio, es_e6: int, cfg: Config) -> float:
    """The fullest limit this combo would add to, counting pending and executed exposure."""
    shares = [portfolio.used_e6(key) / _limit_e6(key[0], cfg) for key in exposure_keys(infos)]
    return max([*shares, es_e6 / _limit_e6("expected_shortfall", cfg)])


def blocked_by(cost_e6: int, infos: list[MarketInfo], portfolio: Portfolio, es_e6: int, cfg: Config) -> str | None:
    """The first limit a fill of this cost would break, or None. For fills that no longer hold reserved capital."""
    if cost_e6 > portfolio.available_e6:
        return "cash"
    for key in sorted(exposure_keys(infos)):
        if portfolio.used_e6(key) + cost_e6 > _limit_e6(key[0], cfg):
            return key[0]
    return "expected_shortfall" if es_e6 + cost_e6 > _limit_e6("expected_shortfall", cfg) else None


def decide_size(
    direction: Direction, quote_e6: int, requested_e6: int, infos: list[MarketInfo], portfolio: Portfolio,
    es_e6: int, daily_fall_e6: int, cfg: Config,
) -> SizeDecision:
    """requested_e6 is dollars for a BUY and shares for a SELL."""
    usage = touched_usage(infos, portfolio, es_e6, cfg)
    if daily_fall_e6 >= _limit_e6("daily_loss", cfg):
        return SizeDecision(0, 0, usage, "REJECT", "daily_loss")

    room = {"rfq": _limit_e6("rfq", cfg), "cash": portfolio.available_e6}
    for key in exposure_keys(infos):
        left = _limit_e6(key[0], cfg) - portfolio.used_e6(key)
        room[key[0]] = min(left, room.get(key[0], left))
    # The scenario result is as of the last fill, so add what pending quotes are likely to become. The limits
    # above still count every pending quote in full.
    pending = portfolio.exposure("total", "pending").get("total", 0)
    room["expected_shortfall"] = _limit_e6("expected_shortfall", cfg) - es_e6 - int(pending * cfg.pending_fill_weight)
    binding = min(room, key=lambda name: (room[name], name))

    buy = direction == "BUY"
    unit_loss = E6 - quote_e6 if buy else quote_e6
    requested = requested_e6 * E6 // quote_e6 if buy else requested_e6
    shares = min(requested, max(room[binding], 0) * E6 // unit_loss)
    if usage >= cfg.reduce_from_usage:
        shares = int(shares * max(0.0, (1 - usage) / (1 - cfg.reduce_from_usage)))
    if shares < E6:  # a combo paying out less than $1 is not worth quoting
        return SizeDecision(0, 0, usage, "REJECT", binding if requested >= E6 else "request_too_small")
    loss = -(-shares * unit_loss // E6)
    response = "REDUCE" if usage >= cfg.reduce_from_usage else "WIDEN" if usage >= cfg.inventory_start else "NORMAL"
    return SizeDecision(shares, loss, usage, response, binding)
