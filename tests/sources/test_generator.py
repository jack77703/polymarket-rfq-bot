import numpy as np
import pytest

from rfqbot.sources.generator import MockWorld, generate
from rfqbot.sources.normalize import NORMALIZERS
from rfqbot.store.events import EventStore


@pytest.fixture(scope="module")
def world():
    return MockWorld(seed=3, games=6, topics=1)


def leg(world, game, bet_type, subject=None, line=None, negated=False):
    event = f"game:{world.games[game].event_id}"
    return next(x.leg_id for x in world.infos if x.event_id == event and x.bet_type == bet_type
                and (subject is None or x.subject == subject) and (line is None or x.line == line)
                and x.negated == negated)


def test_soccer_results_come_from_real_scores(world):
    both = leg(world, 0, "both_teams_to_score")
    over, under = leg(world, 0, "totals", "over", 1.5), leg(world, 0, "totals", "under", 1.5)
    assert world.true_prob([both, under]) == 0
    assert world.true_prob([both, over]) == world.true_prob([both])


def test_three_way_winner_market_adds_up_to_one(world):
    event = f"game:{world.games[0].event_id}"
    legs = [x.leg_id for x in world.infos if x.event_id == event and x.bet_type == "moneyline" and not x.negated]
    assert len(legs) == 3 and sum(world.true_prob([x]) for x in legs) == pytest.approx(1)


def test_games_are_independent_and_topic_markets_are_linked(world):
    a, b = leg(world, 0, "moneyline"), leg(world, 1, "moneyline")
    assert world.true_prob([a, b]) == pytest.approx(world.true_prob([a]) * world.true_prob([b]))
    x, y = [i.leg_id for i in world.infos if not i.event_id.startswith("game:") and not i.negated][:2]
    assert world.true_prob([x, y]) > world.true_prob([x]) * world.true_prob([y]) + 0.02


@pytest.fixture(scope="module")
def stores():
    out = []
    for seed in (5, 5, 6):
        store = EventStore(":memory:", NORMALIZERS)
        generate(store, seed=seed, n_rfqs=300, days=3)
        out.append(store)
    return out


def test_generator_is_reproducible_from_its_seed(stores):
    a, b, c = ([e for e in s.stream()] for s in stores)
    assert a == b and a != c


def test_generated_data_is_labeled_and_covers_every_kind_of_event(stores):
    events = list(stores[0].stream())
    assert {e.source for e in events} == {"generated"}
    assert {type(e).__name__ for e in events} == {
        "RfqReceived", "MarketTrade", "LegPrice", "MarketInfo", "LegSettled", "FeedGap"}
    rfqs = [e for e in events if type(e).__name__ == "RfqReceived"]
    assert len(rfqs) == 300 and {r.direction for r in rfqs} == {"BUY", "SELL"}
    assert {len(r.leg_ids) for r in rfqs} == {2, 3, 4, 5, 6}


def test_rfqs_only_use_markets_that_are_still_open(stores):
    start = {}
    for e in stores[0].stream():
        if type(e).__name__ == "MarketInfo":
            start[e.leg_id] = e.start_ms
        elif type(e).__name__ == "RfqReceived":
            assert all(start[x] is None or start[x] > e.recv_ms for x in e.leg_ids)


def test_prices_are_close_to_the_truth_but_noisy(world):
    gaps = np.array([world.mid[x] - world.true_prob([x]) for x in world.mid])
    assert 0.002 < gaps.std() < 0.02
