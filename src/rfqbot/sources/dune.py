"""Imports real executed combos exported from Dune, with leg prices from just before each one.

The blockchain shows only requests that traded, so this data supports pricing, risk and P&L, but not rates.
"""

import asyncio
import csv
import itertools
import json
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from rfqbot.market_data.metadata import game_key
from rfqbot.market_data.settlements import resolved_payouts
from rfqbot.recorder import MARKET_FIELDS
from rfqbot.store.events import EventStore

RFQ_LEAD_MS = 5_000  # assumed time from the request to its trade appearing on chain
SETTLE_LAG_MS = 60_000
PARALLEL = 4  # price requests at once, to stay polite


@dataclass(frozen=True, slots=True)
class ImportSummary:
    imported: int
    skipped: dict[str, int]


def _ms(text: str) -> int:
    moment = datetime.fromisoformat(re.sub(r"(\s*UTC|\+00)$", "", text.strip()))
    return int((moment if moment.tzinfo else moment.replace(tzinfo=UTC)).timestamp() * 1000)


async def import_dune(path: Path, store: EventStore, client) -> ImportSummary:
    skipped: Counter = Counter()
    trades = []
    with open(path, newline="") as f:  # noqa: ASYNC230 - small local file
        for row in csv.DictReader(f):
            legs = re.findall(r"\d{5,}", row["legs"] or "")
            if row["outcome"].lower() != "yes":
                skipped["traded the No side"] += 1
            elif len(legs) < 2:
                skipped["legs are missing"] += 1
            elif min(float(row[k] or 0) for k in ("price", "shares", "amount")) < 1e-6:
                skipped["price or size is zero"] += 1
            else:
                trades.append((_ms(row["block_time"]), row, legs))

    markets, of_leg = {}, {}

    def learn(found: list[dict]) -> None:
        for m in found:
            if not m.get("positionIds") or not m.get("events"):
                continue
            kept = {k: m[k] for k in (*MARKET_FIELDS, "closedTime") if k in m}
            # Replay must see the market as it was when the request arrived.
            kept |= {"closed": False, "comboStatus": "enabled",
                     "events": [{k: e[k] for k in ("id", "slug", "gameId") if k in e} for e in m["events"][:1]],
                     "tags": [{"slug": t["slug"]} for t in m.get("tags") or []]}
            markets[m["conditionId"]] = kept
            ids = m["positionIds"] if isinstance(m["positionIds"], list) else json.loads(m["positionIds"])
            for i, leg in enumerate(ids):
                of_leg[leg] = (m["conditionId"], i)

    wanted = sorted({x for _, _, legs in trades for x in legs})
    for i in range(0, len(wanted), 25):
        learn(await client.markets_by_legs(wanted[i : i + 25]))

    winners: dict[str, list[str]] = defaultdict(list)  # game to its winner-market legs
    slugs = {re.match(r".*?\d{4}-\d{2}-\d{2}|.*", m["events"][0].get("slug", ""))[0]
             for m in markets.values() if game_key(m)}
    for slug in sorted(slugs):
        learn(await client.event_by_slug(slug))
    for condition, m in markets.items():
        if m.get("sportsMarketType") == "moneyline" and game_key(m):
            sides = [leg for leg, (c, _) in of_leg.items() if c == condition]
            two_teams = "Yes" not in json.loads(m["outcomes"])
            winners[game_key(m)] += sides if two_teams else sides[:1]

    uses: dict[str, list[int]] = defaultdict(list)
    plans = []
    for at, row, legs in trades:
        if any(x not in of_leg for x in legs):
            skipped["a leg has no market record"] += 1
            continue
        games = {game_key(markets[of_leg[x][0]]) or "" for x in legs}
        needed = list(dict.fromkeys([*legs, *(w for g in sorted(games) for w in winners.get(g, ()))]))
        plans.append((at, row, legs, needed))
        for leg in needed:
            uses[leg].append(at)

    history: dict[str, tuple[list[int], list[float]]] = {}
    slots = asyncio.Semaphore(PARALLEL)

    async def load(leg: str, times: list[int]) -> None:
        condition, index = of_leg[leg]
        token = json.loads(markets[condition]["clobTokenIds"])[index]
        async with slots:
            points = await client.price_history(token, min(times) // 1000 - 7_200, max(times) // 1000, 60)
        if len(history) % 500 == 499:
            print(f"  prices for {len(history) + 1:,} of {len(uses):,} legs", flush=True)
        history[leg] = [p["timestamp"] * 1000 for p in points], [float(p["price"]) for p in points]

    await asyncio.gather(*(load(leg, times) for leg, times in uses.items()))

    todo, order, known = [], itertools.count(), set()

    def add(ms: int, kind: str, payload: dict) -> None:
        todo.append((ms, next(order), kind, payload))

    for at, row, legs, needed in plans:
        asked = at - RFQ_LEAD_MS
        for leg in needed:
            if (condition := of_leg[leg][0]) not in known:
                known.add(condition)
                add(asked - 2, "gamma_market", {k: v for k, v in markets[condition].items() if k != "closedTime"})
            stamps, prices = history[leg]
            i = bisect_left(stamps, asked - 1) - 1  # strictly before the request
            if i >= 0:
                price = round(prices[i] * 1e6)
                add(asked - 1, "leg_price", {"leg_id": leg, "bid_e6": price, "ask_e6": price, "bid_depth_e6": 0,
                                             "ask_depth_e6": 0, "confirmed_ms": stamps[i], "kind": "bar"})
        buy = row["trader_side"].upper() == "BUY"
        common = {"rfq_id": f"{row['tx_hash']}:{row['evt_index']}", "condition_id": row["market_id"],
                  "leg_position_ids": legs, "direction": "BUY" if buy else "SELL"}
        size = {"unit": "notional" if buy else "shares", "value_e6": round(float(row["amount" if buy else "shares"]) * 1e6)}
        add(asked, "rfq_ws", {"type": "RFQ_REQUEST", **common, "requested_size": size, "submission_deadline": asked + 400})
        add(at, "rfq_ws", {"type": "RFQ_TRADE", **common, "price_e6": round(float(row["price"]) * 1e6),
                           "size_e6": round(float(row["shares"]) * 1e6), "executed_at": at})

    payouts = resolved_payouts(await client.resolutions(sorted(known)))
    last_ms = max((ms for ms, *_ in todo), default=0)
    for leg in uses:
        condition, index = of_leg[leg]
        if condition in payouts:
            closed = markets[condition].get("closedTime")
            when = _ms(closed) + SETTLE_LAG_MS if closed else last_ms + SETTLE_LAG_MS
            add(when, "settlement", {"leg_id": leg, "payout_e6": payouts[condition][index]})
    for ms, _, kind, payload in sorted(todo, key=lambda x: x[:2]):
        store.record("dune", kind, json.dumps(payload), ms, "import")
    return ImportSummary(len(plans), dict(skipped))
