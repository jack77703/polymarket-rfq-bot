"""Turns finished markets into the resolved legs that the correlation fit reads."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from rfqbot.pricing.correlation import GameLeg
from rfqbot.types import MarketInfo

KINDS = {"moneyline": "margin", "spreads": "margin", "totals": "total", "both_teams_to_score": "both_teams_to_score"}


@dataclass(frozen=True, slots=True)
class Resolved:
    info: MarketInfo
    price: float  # last price before the game
    won: bool
    known_ms: int
    price_age_ms: int


def resolved_legs(results: Iterable[Resolved], winner_prices: dict[str, float] | None = None) -> list[GameLeg]:
    """All results must belong to one game. winner_prices adds team prices whose result is not known yet."""
    results = [r for r in results if r.info.bet_type in KINDS and r.info.event_id.startswith("game:")]
    winners = dict(winner_prices or {})
    for r in results:
        if r.info.bet_type == "moneyline" and not r.info.negated and r.info.subject != "draw":
            winners[r.info.subject] = r.price
    if not winners:
        return []
    favorite = max(sorted(winners), key=winners.get)
    unique = {}
    for r in results:
        info, price, won = r.info, r.price, r.won
        if info.subject == "draw":
            continue
        if info.negated or info.subject == "under":  # restate as the YES or OVER side
            price, won = 1 - price, not won
        kind, line = KINDS[info.bet_type], None if info.bet_type == "moneyline" else info.line
        key = (info.market_id, info.subject if kind == "margin" else "")
        unique[key] = GameLeg(info.event_id, info.sport, kind, info.subject == favorite, price, won, r.known_ms,
                              r.price_age_ms, line, winners[favorite])
    return list(unique.values())


def by_game(results: Iterable[Resolved]) -> dict[str, list[Resolved]]:
    games: dict[str, list[Resolved]] = defaultdict(list)
    for r in results:
        games[r.info.event_id].append(r)
    return games
