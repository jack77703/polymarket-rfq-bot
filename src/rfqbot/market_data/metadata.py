"""Turns Polymarket's market records into one MarketInfo per leg."""

import json
import re
from datetime import datetime

from rfqbot.config import DEFAULT, Config
from rfqbot.types import MarketInfo

SPORT_TAGS = (
    "soccer", "nfl", "cfb", "nba", "ncaab", "nhl", "mlb", "tennis", "cricket", "esports", "ufc", "golf", "f1"
)
CATEGORY_TAGS = ("politics", "geopolitics", "crypto", "finance", "economy", "tech", "culture", "weather", "world")


def _list(value) -> list[str]:
    """Gamma returns some lists as JSON text."""
    return json.loads(value) if isinstance(value, str) else list(value or [])


def _sport(tags: tuple[str, ...]) -> str:
    """The sport, or an empty string for anything that is not a sport."""
    for name in SPORT_TAGS:
        if name in tags:
            return name
    return "other_sport" if "sports" in tags else ""


def category(info: MarketInfo) -> str:
    """Reporting label: the sport, or the topic for everything else."""
    return info.sport or next((name for name in CATEGORY_TAGS if name in info.tags), "other")


def _to_ms(text: str | None) -> int | None:
    if not text:
        return None
    if text.endswith("+00"):
        text += ":00"
    return int(datetime.fromisoformat(text).timestamp() * 1000)


def _claim(market: dict, outcome: str, index: int, bet_type: str) -> tuple[str, bool, float | None]:
    """What this leg says: (subject, negated, line)."""
    line = market.get("line")
    name = outcome.lower()
    if name in ("over", "under"):
        return name, False, line
    if name in ("yes", "no"):
        title = market.get("groupItemTitle") or ""
        if bet_type == "moneyline" and title:
            return "draw" if title.startswith("Draw") else title, index == 1, line
        return "yes", index == 1, line
    return outcome, False, line if line is None or index == 0 else -line


def game_key(market: dict) -> str | None:
    """Names the game a sports market belongs to, or None.

    One game is spread over several Polymarket events, such as epl-cry-mun-2026-12-13-total-corners. Their slugs
    share everything up to the date. The game ID alone is not enough, because corner markets and some winner
    markets do not have one.
    """
    event = (market.get("events") or [{}])[0]
    if market.get("sportsMarketType") and (dated := re.match(r".+?\d{4}-\d{2}-\d{2}", event.get("slug") or "")):
        return dated[0]
    return str(event["gameId"]) if event.get("gameId") else None


def parse_gamma_market(market: dict, seq: int, recv_ms: int, source: str) -> list[MarketInfo]:
    event = (market.get("events") or [{}])[0]
    game = game_key(market)
    event_id = f"game:{game}" if game else str(event.get("id") or market["conditionId"])
    tags = tuple(t["slug"] for t in market.get("tags") or [])
    bet_type = market.get("sportsMarketType") or ""
    tokens = _list(market.get("clobTokenIds"))
    legs = []
    for i, (leg_id, outcome) in enumerate(
        zip(_list(market["positionIds"]), _list(market["outcomes"]), strict=True)
    ):
        subject, negated, line = _claim(market, outcome, i, bet_type)
        legs.append(MarketInfo(
            seq=seq, recv_ms=recv_ms, source=source, leg_id=leg_id, market_id=market["conditionId"],
            event_id=event_id, outcome=outcome, outcome_index=i, question=market["question"],
            sport=_sport(tags), bet_type=bet_type, line=line, tags=tags,
            start_ms=_to_ms(market.get("gameStartTime")), exclusive_event=bool(market.get("negRisk")),
            status="closed" if market.get("closed") else market.get("comboStatus") or "unknown",
            subject=subject, negated=negated, token_id=tokens[i] if i < len(tokens) else leg_id,
        ))
    return legs


def theme_keys(info: MarketInfo, cfg: Config = DEFAULT) -> tuple[str, ...]:
    """Games are their own theme. Other markets belong to every listed theme they are tagged with."""
    if info.event_id.startswith("game:"):
        return (info.event_id,)
    return tuple(f"theme:{tag}" for tag in cfg.theme_tags if tag in info.tags) or (info.event_id,)
