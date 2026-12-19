import json
import sqlite3
from dataclasses import replace

import pytest

from rfqbot.cli import PAST_TRADES, single_writer
from rfqbot.config import DEFAULT
from rfqbot.engine.league import League
from rfqbot.pricing.strategies import load_trades
from rfqbot.sources.generator import generate
from rfqbot.sources.normalize import NORMALIZERS
from rfqbot.store.decisions import DecisionStore
from rfqbot.store.events import EventStore

CFG = replace(DEFAULT, scenario_draws=500)
TABLES = ("rfqs", "quotes", "fills", "settlements", "lifecycle")


@pytest.fixture(scope="module")
def log(tmp_path_factory):
    path = tmp_path_factory.mktemp("league") / "events.db"
    store = EventStore(path, NORMALIZERS)
    generate(store, seed=11, n_rfqs=250, days=3)
    store.close()
    return path


def play(path, folder=None, past=True):
    events = EventStore(path, read_only=True)
    [start] = events.db.execute("SELECT min(recv_ms) FROM events").fetchone()
    early = {"ms": 0, "traded_ms": 0, "known": 0}  # the real trades happened after the made-up ones, so move them
    trades = [{**t, **early} for t in load_trades(PAST_TRADES)] if past else load_trades(PAST_TRADES)
    assert past or min(t["traded_ms"] for t in trades) > start
    league = League(events, folder, CFG, trades, source="generated")
    league.step()
    return league


def decisions(league):
    return {n: {t: s.rows(t, n) for t in TABLES} for n, s in league.stores.items()}


@pytest.fixture(scope="module")
def full(log):
    return decisions(play(log))


def partial(log, path, share):
    """The first part of a recording, as it looked at that moment."""
    source = sqlite3.connect(log)
    cut = source.execute("SELECT max(seq) FROM raw_messages").fetchone()[0] * share
    store = EventStore(path, NORMALIZERS)
    for seq, *row in source.execute("SELECT seq, source, kind, payload, recv_ms FROM raw_messages ORDER BY seq"):
        if seq <= cut:
            store.record(*row)
    return store, source, cut


def test_strategies_trade_separately_and_the_current_one_has_no_learned_margin(full):
    assert full["current"]["fills"] and full["win_logistic"]["fills"]
    assert full["current"]["fills"] != full["win_logistic"]["fills"]
    assert not any("learned_margin" in (q["adjustments"] or "") for q in full["current"]["quotes"])
    assert any("learned_margin" in (q["adjustments"] or "") for q in full["win_logistic"]["quotes"])


def test_following_a_growing_recording_matches_a_rebuild_from_the_start(log, tmp_path, full):
    path = tmp_path / "growing.db"
    writer, source, cut = partial(log, path, 0.5)
    league = play(path)
    for row in source.execute("SELECT source, kind, payload, recv_ms FROM raw_messages WHERE seq > ? ORDER BY seq", (cut,)):
        writer.record(*row)
    assert league.step() > 0
    assert decisions(league) == full


def test_changing_future_results_changes_no_earlier_decision_of_any_strategy(log, tmp_path, full):
    times = [r["recv_ms"] for r in full["current"]["rfqs"]]
    cutoff = times[len(times) // 2]
    store = EventStore(tmp_path / "flipped.db", NORMALIZERS)
    for source, kind, payload, ms in sqlite3.connect(log).execute(
        "SELECT source, kind, payload, recv_ms FROM raw_messages ORDER BY seq"):
        if kind == "settlement" and ms > cutoff:
            payload = json.dumps({**json.loads(payload), "payout_e6": 1_000_000 - json.loads(payload)["payout_e6"]})
        store.record(source, kind, payload, ms)
    other = decisions(play(tmp_path / "flipped.db"))
    for name, tables in full.items():
        assert [q for q in other[name]["quotes"] if q["made_ms"] < cutoff] == [
            q for q in tables["quotes"] if q["made_ms"] < cutoff], name
    assert other != full


def test_current_strategy_matches_the_normal_replay(log, full):
    from rfqbot.backtest.replay import replay
    store = DecisionStore(":memory:")
    result = replay(EventStore(log, read_only=True), store, CFG, sources=["generated"], run="current")
    assert store.rows("quotes", result.run) == full["current"]["quotes"]


def test_strategies_quote_like_the_current_bot_until_they_have_learned(log):
    league = play(log, past=False)
    first = {n: s.rows("quotes", n)[0] for n, s in league.stores.items()}
    assert len({q["quote_e6"] for q in first.values()}) == 1


def test_the_log_cannot_be_written_through_a_read_only_store(log):
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        EventStore(log, read_only=True).db.execute("DELETE FROM events")


def test_table_lists_every_strategy(log):
    league = play(log)
    league.finish()
    table = league.table()
    assert [r["strategy"] for r in table] == ["current", "recalibrated", "win_logistic", "win_trees", "careful"]
    assert all(r["value"] > 0 for r in table)


def test_a_second_league_on_the_same_folder_is_refused(tmp_path):
    def use():
        return single_writer(tmp_path / "out", "paper trading")

    with use(), pytest.raises(SystemExit, match="already paper trading"), use():
        pass
