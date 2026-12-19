import csv
import itertools

from rfqbot.sources.chain import (
    BLOCKS_PER_CALL,
    MATCHED,
    PREPARED,
    fetch_combo_trades,
    sample_windows,
    write_csv,
)

COMBO, OTHER, MISSING = ("03" + c * 32 + "0" * 28 for c in "abc")  # condition IDs, without the outcome byte
LEG1, LEG2 = "01" + "1" * 32 + "0" * 29 + "1", "02" + "2" * 32 + "0" * 30


def word(x):
    return x if isinstance(x, str) else f"{x:064x}"


def matched(block, token, side, making, taking, index=7):
    return {"topics": [MATCHED, "0x01", "0x02"], "data": "0x" + "".join(map(word, (side, token, making, taking))),
            "blockNumber": hex(block), "blockTimestamp": hex(1_797_000_000 + block), "transactionHash": f"0xt{block}",
            "logIndex": hex(index)}


class FakeRpc:
    """Serves logs the way a public server does, including its limit on the block range."""

    def __init__(self, trades, prepared):
        self.trades, self.prepared, self.calls = trades, prepared, []

    async def logs(self, address, topics, first, last):
        assert last - first < BLOCKS_PER_CALL
        self.calls.append((topics[0], first, last))
        if topics[0] == MATCHED:
            return [t for t in self.trades if first <= int(t["blockNumber"], 16) <= last]
        return [{"topics": [PREPARED, "0x" + c + "00"], "blockNumber": hex(b),
                 "data": "0x" + word(32) + word(len(legs)) + "".join(legs)}
                for b, c, legs in self.prepared if first <= b <= last and "0x" + c + "00" in topics[1]]


TRADES = [
    matched(100_050, COMBO + "00", 0, 31_000_000, 100_000_000),   # requester buys 100 YES for $31
    matched(100_060, OTHER + "00", 1, 50_000_000, 14_000_000),    # requester sells 50 YES for $14
    matched(100_070, COMBO + "01", 0, 7_000_000, 10_000_000),     # a NO trade
    matched(100_080, "01" + "9" * 62, 0, 5_000_000, 10_000_000),  # an ordinary market, not a combo
    matched(100_090, MISSING + "00", 0, 5_000_000, 10_000_000),   # its legs were registered too long ago
]
PREPARED_LOGS = [(99_000, COMBO, [LEG1, LEG2]), (90_500, OTHER, [LEG1, LEG2])]


async def fetch():
    rpc = FakeRpc(TRADES, PREPARED_LOGS)
    return rpc, await fetch_combo_trades(rpc, [(100_000, 100_099)], look_back=20_000)


async def test_buys_and_sells_are_read_from_the_requesters_side():
    _, rows = await fetch()
    buy, sell = rows[0], rows[1]
    assert (buy["trader_side"], buy["price"], buy["shares"], buy["amount"]) == ("BUY", 0.31, 100.0, 31.0)
    assert (sell["trader_side"], sell["price"], sell["shares"], sell["amount"]) == ("SELL", 0.28, 50.0, 14.0)
    assert buy["tx_hash"] == "0xt100050" and buy["evt_index"] == 7 and buy["outcome"] == "Yes"


async def test_legs_are_found_even_when_the_combo_was_registered_earlier():
    _, rows = await fetch()
    assert rows[0]["legs"] == rows[1]["legs"] == f"[{int(LEG1, 16)} {int(LEG2, 16)}]"


async def test_only_combos_are_kept_and_missing_legs_stay_visible():
    _, rows = await fetch()
    assert [r["outcome"] for r in rows] == ["Yes", "Yes", "No", "Yes"]
    assert rows[3]["legs"] == ""  # the importer counts this as "legs are missing"


async def test_csv_has_the_columns_the_importer_reads(tmp_path):
    _, rows = await fetch()
    write_csv(tmp_path / "t.csv", rows)
    [first, *_] = csv.DictReader((tmp_path / "t.csv").read_text().splitlines())
    assert first["block_time"] == "2026-12-12 18:27:30.000 UTC"
    assert set(first) >= {"block_time", "tx_hash", "evt_index", "market_id", "outcome", "trader_side", "price",
                          "shares", "amount", "legs"}


def test_windows_are_spread_evenly_and_do_not_overlap():
    windows = sample_windows(0, 99_999, windows=10, blocks=100)
    assert len(windows) == 10 and all(b - a == 99 for a, b in windows)
    assert {b[0] - a[0] for a, b in itertools.pairwise(windows)} == {10_000}
    assert sample_windows(0, 999, windows=50, blocks=100) == [(i, i + 99) for i in range(0, 1_000, 100)]
