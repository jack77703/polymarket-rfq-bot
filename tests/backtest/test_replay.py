import json
from dataclasses import replace

import pytest

from rfqbot.backtest.replay import history_from_events, replay
from rfqbot.config import DEFAULT
from rfqbot.engine.engine import Engine
from rfqbot.sources.generator import generate
from rfqbot.sources.normalize import NORMALIZERS
from rfqbot.store.decisions import TABLES, DecisionStore
from rfqbot.store.events import EventStore

CFG = replace(DEFAULT, scenario_draws=500, bootstrap_runs=20)


@pytest.fixture(scope="module")
def events():
    store = EventStore(":memory:", NORMALIZERS)
    generate(store, seed=11, n_rfqs=250, days=3)
    return store


@pytest.fixture(scope="module")
def full(events):
    return run(events)


def run(events, **kw):
    store = DecisionStore(":memory:")
    result = replay(events, store, CFG, **kw)
    return {t: [{k: v for k, v in r.items() if k != "run"} for r in store.rows(t, result.run)] for t in TABLES}


def before(rows, cutoff, key="ms"):
    return [r for r in rows if r[key] < cutoff]


def test_replay_quotes_fills_and_settles(full):
    assert len(full["rfqs"]) == 250 and len(full["fills"]) > 10 and len(full["settlements"]) > 10
    assert {r["decision"] for r in full["rfqs"]} >= {"QUOTED", "REJECTED"}
    assert {r["market"] for r in full["rfqs"]} >= {"EXECUTED", "EXPIRED", "UNKNOWN"}


def test_two_replays_are_identical(events, full):
    assert run(events) == full


@pytest.mark.parametrize("share", [0.2, 0.4, 0.6, 0.8])
def test_decisions_before_a_cutoff_match_the_full_replay(events, full, share):
    times = [r["recv_ms"] for r in full["rfqs"]]
    cutoff = times[int(len(times) * share)]
    part = run(events, until_ms=cutoff)
    assert before(part["quotes"], cutoff, "made_ms") == before(full["quotes"], cutoff, "made_ms")
    for table in ("lifecycle", "fills", "settlements"):
        assert before(part[table], cutoff) == before(full[table], cutoff), table


def test_changing_future_results_changes_no_earlier_decision(events, full):
    times = [r["recv_ms"] for r in full["rfqs"]]
    cutoff = times[len(times) // 2]
    flipped = EventStore(":memory:", NORMALIZERS)
    for source, kind, payload, ms in events.db.execute(
        "SELECT source, kind, payload, recv_ms FROM raw_messages ORDER BY seq"
    ):
        if kind == "settlement" and ms > cutoff:
            body = json.loads(payload)
            payload = json.dumps({**body, "payout_e6": 1_000_000 - body["payout_e6"]})
        flipped.record(source, kind, payload, ms)
    other = run(flipped)
    assert before(other["quotes"], cutoff, "made_ms") == before(full["quotes"], cutoff, "made_ms")
    assert before(other["fills"], cutoff) == before(full["fills"], cutoff)
    assert other["settlements"] != full["settlements"]


def test_history_only_uses_prices_from_before_the_game(events):
    history = history_from_events(events)
    start = {i: s for i, s in events.db.execute("SELECT event_id, max(start_ms) FROM markets GROUP BY event_id")}
    assert len(history) > 20
    assert all(h.known_ms > start[h.event_id] and h.price_age_ms >= 0 for h in history)


def test_replay_matches_an_engine_fed_one_event_at_a_time(events, full):
    from rfqbot.backtest.replay import model_provider

    store = DecisionStore(":memory:")
    engine = Engine(CFG, model_provider(history_from_events(events), CFG), store, run="live")
    for event in events.stream():
        engine.on_event(event)
    engine.finish()
    live = [{k: v for k, v in r.items() if k != "run"} for r in store.rows("quotes", "live")]
    assert live == full["quotes"]
