from dataclasses import replace

import pytest

from rfqbot.backtest.replay import replay
from rfqbot.backtest.sensitivity import CASES, full_rerun, same_trades
from rfqbot.config import DEFAULT
from rfqbot.sources.generator import generate
from rfqbot.sources.normalize import NORMALIZERS
from rfqbot.store.decisions import DecisionStore
from rfqbot.store.events import EventStore

CFG = replace(DEFAULT, scenario_draws=500, bootstrap_runs=20)


@pytest.fixture(scope="module")
def base():
    events, store = EventStore(":memory:", NORMALIZERS), DecisionStore(":memory:")
    generate(events, seed=12, n_rfqs=250, days=3)
    return events, store, replay(events, store, CFG)


def test_repricing_the_same_trades_at_1x_matches_the_base_run(base):
    events, store, result = base
    rows = {r["case"]: r for r in same_trades(events, store, result.run, CFG)}
    expected = sum(f["expected_pnl_e6"] for f in store.rows("fills", result.run)) / 1e6
    assert list(rows) == [c.name for c in CASES]
    assert rows["1x"]["expected"] == pytest.approx(expected, abs=0.05)
    assert rows["0x"]["expected"] != pytest.approx(expected, abs=0.05)
    assert len({r["fills"] for r in rows.values()}) == 1


def test_full_rerun_at_1x_matches_the_base_run(base):
    events, store, result = base
    rows = {r["case"]: r for r in full_rerun(events, CFG)}
    fills, done = store.rows("fills", result.run), store.rows("settlements", result.run)
    assert rows["1x"]["fills"] == len(fills)
    assert rows["1x"]["realized"] == pytest.approx(sum(s["pnl_e6"] for s in done) / 1e6)
    assert rows["0x"]["fills"] != rows["1x"]["fills"] or rows["0x"]["realized"] != rows["1x"]["realized"]
