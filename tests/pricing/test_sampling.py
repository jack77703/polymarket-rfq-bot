from dataclasses import replace

import numpy as np
import pytest
from factories import Const, both_sides, nfl, price, soccer, topic
from test_scores import LEGS, SIBLINGS, chance, truth

from rfqbot.config import DEFAULT as CFG
from rfqbot.pricing.correlation import fit
from rfqbot.pricing.sampling import sample_payouts

N = 40_000
MODEL = fit([], 0, CFG)
A, OVER = nfl("moneyline", "A"), nfl("totals", "over", 44.5)


def sample(pairs, siblings=(), model=MODEL, n=N, seed=1):
    return sample_payouts([leg for leg, _ in pairs], {leg.leg_id: p for leg, p in pairs}, model, n, seed, siblings)


def joint(out, *cols):
    return out[:, list(cols)].all(axis=1).mean()


def named(*names):
    return [(LEGS[n][0], chance(LEGS[n][1])) for n in names]


def test_shape_values_and_reproducibility():
    out = sample([(A, 0.6), (OVER, 0.5)], both_sides(0.6))
    assert out.shape == (N, 2) and set(np.unique(out)) == {0, 1}
    assert (out == sample([(A, 0.6), (OVER, 0.5)], both_sides(0.6))).all()
    assert (out != sample([(A, 0.6), (OVER, 0.5)], both_sides(0.6), seed=2)).any()


def test_every_leg_keeps_its_own_probability():
    pairs = named(*LEGS) + [(A, 0.65), (OVER, 0.5), (topic("x", "iran"), 0.1), (topic("y"), 0.8)]
    out = sample(pairs, SIBLINGS + both_sides(0.65))
    assert out.mean(axis=0) == pytest.approx([p for _, p in pairs], abs=0.01)


def test_soccer_legs_follow_the_score_table():
    out = sample(named("draw", "under 2.5", "btts", "under 1.5"), SIBLINGS, Const())
    assert joint(out, 0, 1) == pytest.approx(truth("draw", "under 2.5"), abs=0.01)
    assert joint(out, 2, 3) == 0


def test_football_samples_match_the_priced_combo():
    pairs, siblings = [(A, 0.65), (OVER, 0.5)], both_sides(0.65)
    assert joint(sample(pairs, siblings), 0, 1) == pytest.approx(price(pairs, MODEL, siblings=siblings).fair, abs=0.01)


def test_games_are_independent_and_do_not_depend_on_the_other_legs():
    second = [(replace(leg, event_id="game:2", leg_id="2" + leg.leg_id, market_id="2" + leg.market_id), p)
              for leg, p in named("home")]
    siblings = SIBLINGS + [(replace(leg, event_id="game:2"), p) for leg, p in SIBLINGS]
    out = sample(named("home") + second, siblings)
    assert joint(out, 0, 1) == pytest.approx(truth("home") ** 2, abs=0.01)
    assert (out[:, 0] == sample(named("home"), SIBLINGS)[:, 0]).all()


def test_themes_are_linked_and_scale_to_independence():
    pairs = [(topic("a", "iran"), 0.5), (topic("b", "iran"), 0.5)]
    assert joint(sample(pairs), 0, 1) > 0.28
    assert joint(sample(pairs, model=MODEL.scale(0)), 0, 1) == pytest.approx(0.25, abs=0.01)


def test_one_winner_per_race_and_opposite_legs_never_agree():
    x, y = (topic(n, event="office", exclusive=True) for n in "xy")
    no_x = topic("x", event="office", exclusive=True, negated=True)
    out = sample([(x, 0.4), (y, 0.3), (no_x, 0.6)])
    assert joint(out, 0, 1) == 0 and (out[:, 0] + out[:, 2] == 1).all()


def test_date_ladder_is_fully_linked():
    out = sample([(topic("jan", event="strike"), 0.3), (topic("feb", event="strike"), 0.4)])
    assert joint(out, 0, 1) == pytest.approx(0.3, abs=0.01)


def test_unsupported_mix_is_fully_linked():
    pairs = [(OVER, 0.5), (nfl("first_half_totals", "over", 20.5), 0.4)]
    assert joint(sample(pairs), 0, 1) == pytest.approx(0.4, abs=0.01)
    corners = soccer("total_corners", "over", 9.5, question="Corners: O/U 9.5")
    out = sample([*named("home", "over 2.5"), (corners, 0.3)], SIBLINGS)
    both = joint(out, 0, 1)
    assert joint(out, 0, 1, 2) == pytest.approx(min(both, 0.3), abs=0.01)


@pytest.mark.parametrize("half,full", [("over", "under"), ("under", "over"), ("under", "under")])
def test_unsupported_legs_win_together_whatever_their_side(half, full):
    out = sample([(nfl("first_half_totals", half, 20.5), 0.4), (nfl("totals", full, 44.5), 0.5)])
    assert joint(out, 0, 1) == pytest.approx(0.4, abs=0.01)


def test_weaker_soccer_links_still_keep_each_price():
    pairs = named("home", "over 2.5")
    none, full = (sample(pairs, SIBLINGS, MODEL.scale(m)) for m in (0, 1))
    assert joint(none, 0, 1) == pytest.approx(truth("home") * truth("over 2.5"), abs=0.01)
    assert joint(full, 0, 1) > joint(none, 0, 1) + 0.04
    assert none.mean(axis=0) == pytest.approx([p for _, p in pairs], abs=0.01)


def test_never_raises_for_awkward_books():
    pairs = named(*LEGS)
    sample(pairs)  # no moneyline siblings at all
    sample([(leg, min(0.99, p * 1.4)) for leg, p in pairs], SIBLINGS)  # prices that contradict each other
    sample([(A, 0.6), (nfl("spreads", "C", -3.5), 0.4), (OVER, 0.5)], both_sides(0.6))
    sample([(nfl("moneyline", "A", sport="mlb"), 0.6), (nfl("totals", "over", 8.5, sport="mlb"), 0.5)])
    sample([(topic(f"r{i}", "iran", event="e", exclusive=i % 2 == 0), 0.6) for i in range(8)])
    assert sample([]).shape == (N, 0)
    assert sample([(topic("x"), 0.0), (topic("y"), 1.0)]).mean(axis=0).tolist() == [0, 1]
