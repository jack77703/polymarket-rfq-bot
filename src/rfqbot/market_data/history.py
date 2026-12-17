"""Finished games with the last price before the start and the result, used to estimate correlations."""

import asyncio
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import httpx

from rfqbot.market_data.client import DATA, GAMMA, PolymarketClient
from rfqbot.market_data.metadata import parse_gamma_market

LEAGUES = {
    "epl": "soccer", "la-liga": "soccer", "bundesliga": "soccer", "ligue-1": "soccer", "mls": "soccer", "ucl": "soccer",
    "nfl": "nfl", "cfb": "cfb", "nba": "nba",
}
KINDS = ("moneyline", "totals", "spreads", "both_teams_to_score")
KEEP = ("id", "conditionId", "question", "outcomes", "positionIds", "clobTokenIds", "line", "sportsMarketType",
        "groupItemTitle", "gameStartTime", "negRisk", "closed", "outcomePrices", "volume")
PAUSE_S = 0.12


def price_before(points: list[dict], start_s: float) -> tuple[float, int] | None:
    """Latest price strictly before the game. Later points already contain the result."""
    before = [p for p in points if p["timestamp"] < start_s]
    if not before:
        return None
    last = max(before, key=lambda p: p["timestamp"])
    return float(last["price"]), int(last["timestamp"])


def pick_markets(markets: list[dict]) -> list[dict]:
    """All winner markets, plus the most traded line of every other kind. Ties and refunds are left out."""
    best: dict[tuple, dict] = {}
    for m in markets:
        kind = m.get("sportsMarketType")
        if kind not in KINDS or not m.get("gameStartTime") or not m.get("positionIds"):
            continue
        if sorted(float(x) for x in json.loads(m.get("outcomePrices") or "[]")) != [0.0, 1.0]:
            continue
        key = (kind, m["conditionId"]) if kind == "moneyline" else (kind,)
        if key not in best or float(m.get("volume") or 0) > float(best[key].get("volume") or 0):
            best[key] = m
    return list(best.values())


async def fetch_league(client: PolymarketClient, tag: str, out: Path, max_games: int, days: int = 88) -> int:
    """Add games we do not have yet. 30-minute prices are kept for about 90 days."""
    out.mkdir(parents=True, exist_ok=True)
    path, sport = out / f"{tag}.jsonl", LEAGUES[tag]
    have = {r["game_id"] for r in _read(path)}
    oldest = time.time() - days * 86_400
    games: dict[int, list[dict]] = defaultdict(list)
    cursor, reached_end = None, False
    while not reached_end:
        params = {"limit": 50, "closed": "true", "tag_slug": tag, "order": "startTime", "ascending": "false"}
        if cursor:
            params["after_cursor"] = cursor
        page = await client._get(f"{GAMMA}/events/keyset", params)
        for event in page["events"]:
            if event.get("gameId"):
                games[event["gameId"]] += event.get("markets") or []
        starts = [m["gameStartTime"] for e in page["events"] for m in e.get("markets") or [] if m.get("gameStartTime")]
        new = page.get("next_cursor")
        reached_end = (not new or new == cursor or len(games) > max_games + 5
                       or bool(starts) and _seconds(max(starts)) < oldest)
        cursor = new
        await asyncio.sleep(PAUSE_S)
    added = 0
    with open(path, "a") as f:  # noqa: ASYNC230 - tiny local writes
        for game_id, markets in list(games.items())[:max_games]:
            picked = pick_markets(markets)
            if game_id in have or len({m["sportsMarketType"] for m in picked}) < 2:
                continue
            rows = []
            for m in picked:
                start = _seconds(m["gameStartTime"])
                if start < oldest:
                    continue
                reply = await client._get(f"{DATA}/v2/prices-history", {
                    "tokenId": json.loads(m["clobTokenIds"])[0], "start": int(start) - 7_200, "end": int(start),
                    "bucketSeconds": 1800})
                await asyncio.sleep(PAUSE_S)
                if found := price_before(reply.get("data") or [], start):
                    price, at = found
                    rows.append({"game_id": game_id, "sport": sport, "start_ms": int(start * 1000),
                                 "known_ms": int(_seconds(m["closedTime"]) * 1000), "price": price,
                                 "price_ms": at * 1000, "market": {k: m.get(k) for k in KEEP}})
            f.writelines(json.dumps(row) + "\n" for row in rows)
            f.flush()
            added += bool(rows)
    return added


def _seconds(text: str) -> float:
    return datetime.fromisoformat(text + ":00" if text.endswith("+00") else text).timestamp()


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def read_rows(folder: Path) -> list[dict]:
    return [row for path in sorted(folder.glob("*.jsonl")) for row in _read(path)]


def load_history(folder: Path) -> list:
    """Saved games as resolved legs, ready for fitting."""
    from rfqbot.pricing.resolved import Resolved, by_game, resolved_legs

    results = []
    for row in read_rows(folder):
        game = {"id": row["game_id"], "gameId": row["game_id"]}
        market = {**row["market"], "events": [game], "tags": [{"slug": "sports"}, {"slug": row["sport"]}]}
        info = parse_gamma_market(market, 0, 0, "history")[0]
        won = float(json.loads(market["outcomePrices"])[0]) == 1
        results.append(Resolved(info, row["price"], won, row["known_ms"], row["start_ms"] - row["price_ms"]))
    return [leg for game in by_game(results).values() for leg in resolved_legs(game)]


async def fetch_all(folder: Path, max_games: int, leagues: list[str] | None = None) -> None:
    client = PolymarketClient()
    for tag in leagues or LEAGUES:
        try:
            added = await fetch_league(client, tag, folder, max_games)
            print(f"  {tag:<12} {added} new games", flush=True)
        except httpx.HTTPError as exc:
            print(f"  {tag:<12} stopped: {type(exc).__name__}. Run again to continue.", flush=True)
