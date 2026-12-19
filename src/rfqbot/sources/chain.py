"""Reads real combo trades from the public Polygon blockchain. Read-only, and needs no account.

Each combo trade is an OrdersMatched event on Polymarket's exchange, written from the requester's side. The legs
of a combo are in a separate event from when that combo was first registered. Requests that nobody filled leave
no trace on the blockchain.
"""

import asyncio
import csv
from datetime import UTC, datetime
from pathlib import Path

import httpx

RPC_URL = "https://polygon-bor-rpc.publicnode.com"
EXCHANGE = "0xe3333700cA9d93003F00f0F71f8515005F6c00Aa"
COMBO_MODULE = "0x30000034706c7d8e12009dab006be20000c031a8"
MATCHED = "0x174b3811690657c217184f89418266767c87e4805d09680c39fc9c031c0cab7c"
PREPARED = "0x51c89d7ee51515f7235e928930da7f81be08212bc14870a6a37c64744492db96"
COMBO_PREFIX = "03"  # the first byte of a position ID names its module, and 3 is the combo module
BLOCKS_PER_CALL = 9_000  # the public server allows 10,000
IDS_PER_CALL = 400
PAUSE_S = 0.2
COLUMNS = ("block_time", "tx_hash", "evt_index", "market_id", "outcome", "trader_side", "price", "shares", "amount",
           "legs")


class PolygonRpc:
    def __init__(self, url: str = RPC_URL):
        self.url = url
        self.http = httpx.AsyncClient(timeout=40, headers={"User-Agent": "paper-rfq-bot"})

    async def call(self, method: str, params: list):
        for attempt in range(5):
            try:
                reply = await self.http.post(self.url, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
                body = reply.json() if reply.status_code == 200 else {"error": f"HTTP {reply.status_code}"}
            except (httpx.TransportError, ValueError) as exc:
                body = {"error": type(exc).__name__}
            if "result" in body:
                await asyncio.sleep(PAUSE_S)
                return body["result"]
            await asyncio.sleep(2**attempt)
        raise RuntimeError(f"{method} failed: {body['error']}")

    async def logs(self, address: str, topics: list, first: int, last: int) -> list[dict]:
        return await self.call("eth_getLogs", [{"address": address, "topics": topics, "fromBlock": hex(first),
                                                "toBlock": hex(last)}])

    async def latest_block(self) -> int:
        return int(await self.call("eth_blockNumber", []), 16)

    async def block_time(self, block: int) -> int:
        return int((await self.call("eth_getBlockByNumber", [hex(block), False]))["timestamp"], 16)

    async def block_at(self, when_s: int) -> int:
        """The last block at or before a time."""
        high = await self.latest_block()
        low = max(0, high - 1_000_000)
        while low < high:
            middle = (low + high + 1) // 2
            if await self.block_time(middle) <= when_s:
                low = middle
            else:
                high = middle - 1
        return low


def _words(data: str) -> list[str]:
    return [data[i : i + 64] for i in range(2, len(data), 64)]


def sample_windows(first: int, last: int, windows: int, blocks: int) -> list[tuple[int, int]]:
    """Evenly spaced block ranges, so that no hour or sport is picked by hand."""
    step = max((last - first + 1) // windows, blocks)
    return [(a, a + blocks - 1) for a in range(first, last - blocks + 2, step)][:windows]


async def fetch_combo_trades(rpc, windows: list[tuple[int, int]], look_back: int) -> list[dict]:
    """Every combo trade in the given block ranges. look_back is how far to search for the legs, in blocks."""
    rows = []
    for first, last in windows:
        for log in await rpc.logs(EXCHANGE, [MATCHED], first, last):
            side, token, making, taking = _words(log["data"])
            if not token.startswith(COMBO_PREFIX):
                continue
            buy = int(side, 16) == 0
            dollars, shares = (int(x, 16) / 1e6 for x in ((making, taking) if buy else (taking, making)))
            when = datetime.fromtimestamp(int(log["blockTimestamp"], 16), UTC)
            rows.append({
                "block_time": f"{when:%Y-%m-%d %H:%M:%S}.000 UTC", "tx_hash": log["transactionHash"],
                "evt_index": int(log["logIndex"], 16), "market_id": "0x" + token[:62] + "00",
                "outcome": "Yes" if token.endswith("00") else "No", "trader_side": "BUY" if buy else "SELL",
                "price": round(dollars / shares, 6) if shares else 0, "shares": shares, "amount": dollars, "legs": "",
            })
    legs = await _legs_of({r["market_id"] for r in rows}, rpc, windows[-1][1], windows[0][0] - look_back)
    for row in rows:
        row["legs"] = legs.get(row["market_id"], "")
    return rows


async def _legs_of(conditions: set[str], rpc, newest: int, oldest: int) -> dict[str, str]:
    found: dict[str, str] = {}
    while newest >= oldest and (wanted := sorted(conditions - found.keys())):
        start = max(newest - BLOCKS_PER_CALL + 1, oldest)
        for i in range(0, len(wanted), IDS_PER_CALL):
            for log in await rpc.logs(COMBO_MODULE, [PREPARED, wanted[i : i + IDS_PER_CALL]], start, newest):
                _, count, *ids = _words(log["data"])
                found[log["topics"][1]] = f"[{' '.join(str(int(x, 16)) for x in ids[: int(count, 16)])}]"
        newest = start - 1
    return found


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, COLUMNS)
        out.writeheader()
        out.writerows(rows)
