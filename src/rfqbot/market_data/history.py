"""Finished games with the last price before the start and the result, used to estimate correlations."""

import asyncio
import json
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path

import httpx

from rfqbot.market_data.client import GAMMA, PolymarketClient
from rfqbot.market_data.metadata import parse_gamma_market

LEAGUES = {
    "epl": "soccer", "la-liga": "soccer", "bundesliga": "soccer", "ligue-1": "soccer", "mls": "soccer", "ucl": "soccer",
    "nfl": "nfl", "cfb": "cfb", "nba": "nba",
}
KINDS = ("moneyline", "both_teams_to_score", "totals")
KEEP = ("id", "conditionId", "question", "outcomes", "positionIds", "clobTokenIds", "line", "sportsMarketType",
        "groupItemTitle", "gameStartTime", "negRisk", "closed", "outcomePrices", "volume")
PAUSE_S = 0.12


def price_before(points: list[dict], start_s: float) -> tuple[float, int] | None:
    """Latest price from a period that ended by the start of the game."""
    before = [p for p in points if p["timestamp"] <= start_s]
    if not before:
        return None
    last = max(before, key=lambda p: p["timestamp"])
    if not 0 < last["price"] < 1:  # only a decided market trades at exactly 0 or 1
        return None
    return float(last["price"]), int(last["timestamp"])


def pick_markets(markets: list[dict]) -> tuple[list[dict], list[dict]]:
    """Finished markets to use: (winner and both-teams-to-score markets, all totals lines in order)."""
    fixed, totals = [], []
    for m in markets:
        kind = m.get("sportsMarketType")
        if kind not in KINDS or not m.get("gameStartTime") or not m.get("positionIds"):
            continue
        if sorted(float(x) for x in json.loads(m.get("outcomePrices") or "[]")) != [0.0, 1.0]:
            continue
        if kind != "totals":
            fixed.append(m)
        elif m.get("line") is not None:
            totals.append(m)
    return sorted(fixed, key=lambda m: KINDS.index(m["sportsMarketType"])), sorted(totals, key=lambda m: m["line"])


async def balanced_line(totals: list[dict], price: Callable[[dict], Awaitable]) -> tuple[dict, tuple] | None:
    """The line whose pre-game price is closest to 50%. Volume must not be used to choose: it includes trading
    during the game, so a high line is only busy when many goals were scored."""
    best, lo, hi = None, 0, len(totals) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        found = await price(totals[mid])
        if found is None:  # nobody traded this line before the game, so try its neighbor
            totals = totals[:mid] + totals[mid + 1 :]
            hi -= 1
            continue
        if best is None or abs(found[0] - 0.5) < abs(best[1][0] - 0.5):
            best = totals[mid], found
        if found[0] > 0.5:
            lo = mid + 1
        else:
            hi = mid - 1
    return best


async def fetch_league(client: PolymarketClient, tag: str, out: Path, max_games: int, days: int = 88) -> int:
    """Add games we do not have yet. 30-minute prices are kept for about 90 days."""
    out.mkdir(parents=True, exist_ok=True)
    path, sport = out / f"{tag}.jsonl", LEAGUES[tag]
    have = {r["game_id"] for r in _read(path)}
    oldest = time.time() - days * 86_400
    games: dict[int, list[dict]] = defaultdict(list)
    slugs: dict[int, str] = {}
    cursor, reached_end = None, False
    while not reached_end:
        params = {"limit": 50, "closed": "true", "tag_slug": tag, "order": "startTime", "ascending": "false"}
        if cursor:
            params["after_cursor"] = cursor
        page = await client._get(f"{GAMMA}/events/keyset", params)
        for event in page["events"]:
            if event.get("gameId"):
                games[event["gameId"]] += event.get("markets") or []
                slugs.setdefault(event["gameId"], event.get("slug", ""))
        starts = [m["gameStartTime"] for e in page["events"] for m in e.get("markets") or [] if m.get("gameStartTime")]
        new = page.get("next_cursor")
        reached_end = (not new or new == cursor or len(games) > max_games + 5
                       or bool(starts) and _seconds(max(starts)) < oldest)
        cursor = new
        await asyncio.sleep(PAUSE_S)
    async def price(market: dict) -> tuple[float, int] | None:
        start = _seconds(market["gameStartTime"])
        points = await client.price_history(json.loads(market["clobTokenIds"])[0], int(start) - 7_200, int(start), 1800)
        await asyncio.sleep(PAUSE_S)
        return price_before(points, start)

    added = 0
    with open(path, "a") as f:  # noqa: ASYNC230 - tiny local writes
        for game_id, markets in list(games.items())[:max_games]:
            fixed, totals = pick_markets(markets)
            if game_id in have or not fixed or not totals or _seconds(fixed[0]["gameStartTime"]) < oldest:
                continue
            chosen = [(m, await price(m)) for m in fixed]
            if line := await balanced_line(totals, price):
                chosen.append(line)
            rows = [{
                "game_id": game_id, "slug": slugs[game_id], "sport": sport, "start_ms": int(_seconds(m["gameStartTime"]) * 1000),
                "known_ms": int(_seconds(m["closedTime"]) * 1000), "price": found[0], "price_ms": found[1] * 1000,
                "market": {k: m.get(k) for k in KEEP},
            } for m, found in chosen if found]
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
        game = {"id": row["game_id"], "gameId": row["game_id"], "slug": row.get("slug", "")}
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
