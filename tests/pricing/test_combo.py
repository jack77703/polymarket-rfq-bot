"""Combos outside the soccer score table: linked variables, races, themes and general rules."""

import os
import time
from dataclasses import replace

import numpy as np
import pytest
from factories import Const, both_sides, info, nfl, price, soccer, topic
from scipy.special import ndtri
from scipy.stats import multivariate_normal

from rfqbot.config import DEFAULT as CFG
from rfqbot.pricing.latent import Region, Var, correlation_matrix, joint_prob
from rfqbot.pricing.legs import RejectReason

FAST_S = 1.0 if os.environ.get("CI") else 0.05  # shared GitHub machines can be slow

NO_VOID = replace(CFG, void_probability=0.0)
A, B = nfl("moneyline", "A"), nfl("moneyline", "B")
OVER, UNDER = nfl("totals", "over", 44.5), nfl("totals", "under", 44.5)
STRONG = both_sides(0.65)  # a clear favorite gets the full correlation


def fair(pairs, rho=0.0, siblings=STRONG, cfg=NO_VOID):
    out = price(pairs, Const(rho), cfg, siblings)
    return out if isinstance(out, RejectReason) else out.fair


# American football and basketball


def test_zero_correlation_equals_product():
    out = price([(A, 0.62), (OVER, 0.55)], cfg=NO_VOID, siblings=STRONG)
    assert out.fair == pytest.approx(0.3410, abs=5e-4) and out.fair == pytest.approx(out.independent)


@pytest.mark.parametrize("rho,expected", [(0.15, 0.3637), (0.30, 0.3871), (0.45, 0.4117)])
def test_matches_numerical_integration(rho, expected):
    assert fair([(A, 0.62), (OVER, 0.55)], rho) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("team", ["A", "B"])
@pytest.mark.parametrize("side", ["over", "under"])
@pytest.mark.parametrize("strong", ["A", "B"])
def test_sign_table(team, side, strong):
    favored = team == strong
    siblings = both_sides(0.65 if strong == "A" else 0.35)
    p = {leg.subject: q for leg, q in siblings}[team]
    out = price([(nfl("moneyline", team), p), (nfl("totals", side, 44.5), 0.5)], Const(0.3), NO_VOID, siblings)
    assert (out.fair > out.independent) == (favored == (side == "over"))
    assert abs(out.fair - out.independent) > 0.02


def test_price_is_continuous_as_the_favorite_changes():
    low, high = (fair([(A, p), (OVER, 0.5)], 0.6, both_sides(p)) for p in (0.499, 0.501))
    assert abs(high - low) < 0.003


def test_even_game_prices_add_up_to_the_over():
    even = both_sides(0.5)
    assert fair([(A, 0.5), (OVER, 0.5)], 0.6, even) + fair([(B, 0.5), (OVER, 0.5)], 0.6, even) == pytest.approx(0.5)


def test_correlation_grows_with_how_strong_the_favorite_is():
    full = fair([(A, 0.5), (OVER, 0.5)], 0.3, both_sides(0.65))
    half = fair([(A, 0.5), (OVER, 0.5)], 0.3, both_sides(0.575))
    assert full == pytest.approx(fair([(A, 0.5), (OVER, 0.5)], 0.3, both_sides(0.9)))
    assert 0.25 < half < full


def test_extra_spread_leg_does_not_change_the_orientation():
    near_certain = (nfl("spreads", "B", 40.5), 0.995)
    assert fair([(A, 0.65), (OVER, 0.5), near_certain], 0.3) == pytest.approx(
        fair([(A, 0.65), (OVER, 0.5)], 0.3), abs=0.006)


def test_mixed_game_without_both_moneylines_is_rejected():
    assert fair([(A, 0.6), (OVER, 0.5)], siblings=()) is RejectReason.MISSING_SIBLING
    assert fair([(A, 0.6), (OVER, 0.5)], siblings=STRONG[:1]) is RejectReason.MISSING_SIBLING


def test_nested_totals_and_the_band_between():
    high = nfl("totals", "over", 47.5)
    assert fair([(OVER, 0.55), (high, 0.45)], siblings=()) == pytest.approx(0.45)
    assert fair([(OVER, 0.55), (nfl("totals", "under", 47.5), 0.55)], siblings=()) == pytest.approx(0.10)
    assert fair([(UNDER, 0.45), (high, 0.45)], siblings=()) is RejectReason.IMPOSSIBLE_COMBO


def test_margin_legs_combine_exactly():
    assert fair([(A, 0.62), (nfl("spreads", "A", -3.5), 0.45)], siblings=()) == pytest.approx(0.45)
    assert fair([(A, 0.62), (nfl("spreads", "B", 3.5), 0.55)], siblings=()) == pytest.approx(0.17)
    assert fair([(A, 0.62), (B, 0.38)], siblings=()) is RejectReason.IMPOSSIBLE_COMBO


def test_slightly_contradicting_prices_never_beat_the_cheapest_leg():
    assert fair([(OVER, 0.55), (nfl("totals", "over", 47.5), 0.56)], siblings=()) == pytest.approx(0.55)
    assert fair([(OVER, 0.55), (nfl("totals", "over", 47.5), 0.58)], siblings=()) is RejectReason.INCONSISTENT_PRICES


def test_longshot_prices_get_a_tighter_tolerance():
    legs = [(nfl("totals", "over", 60.5), 0.020), (nfl("totals", "over", 63.5), 0.035)]
    assert fair(legs, siblings=()) is RejectReason.INCONSISTENT_PRICES
    close = [(nfl("totals", "over", 60.5), 0.020), (nfl("totals", "over", 63.5), 0.0215)]
    assert fair(close, siblings=()) == pytest.approx(0.020)


def test_blowout_win_cannot_meet_a_lower_total():
    assert fair([(nfl("spreads", "A", -30.5), 0.1), (nfl("totals", "under", 30.5), 0.1)]) is RejectReason.IMPOSSIBLE_COMBO
    assert fair([(nfl("spreads", "A", -29.5), 0.1), (nfl("totals", "under", 30.5), 0.1)]) is not RejectReason.IMPOSSIBLE_COMBO


def test_blowout_win_implies_a_lower_over():
    blowout, over = (nfl("spreads", "A", -45.5), 0.06), (OVER, 0.5)
    assert fair([blowout, over], 0.1) == pytest.approx(0.06)
    assert fair([blowout, (nfl("totals", "over", 46.5), 0.5)], 0.1) < 0.05


def test_three_team_names_in_one_game_are_rejected():
    legs = [(nfl("spreads", n, -3.5 - i), 0.4) for i, n in enumerate(("A", "B", "49ers"))]
    assert fair(legs, siblings=()) is RejectReason.AMBIGUOUS_TEAMS


# What we refuse to price


@pytest.mark.parametrize("other", [
    nfl("first_half_totals", "over", 20.5), nfl("q1_moneyline", "A"),
    nfl("team_totals", "over", 20.5, question="A Team Total: O/U 20.5"),
    info(leg_id="x", market_id="x", event_id="game:9", sport="nfl", bet_type="exact_margin"),
])
def test_unsupported_mix_in_one_game_is_rejected(other):
    assert fair([(OVER, 0.5), (other, 0.5)]) is RejectReason.UNSUPPORTED_COMBO
    assert fair([(other, 0.5)]) == pytest.approx(0.5)


def test_other_sports_only_allow_legs_on_one_quantity():
    def mlb(kind, subject, line=None):
        return nfl(kind, subject, line, sport="mlb")

    siblings = both_sides(0.6, sport="mlb")
    assert fair([(mlb("moneyline", "A"), 0.6), (mlb("totals", "over", 8.5), 0.5)], siblings=siblings) \
        is RejectReason.UNSUPPORTED_COMBO
    assert fair([(mlb("totals", "over", 7.5), 0.6), (mlb("totals", "over", 8.5), 0.5)]) == pytest.approx(0.5)


def test_props_of_one_player_nest_and_different_players_are_refused():
    def prop(player, line, p):
        return nfl("assists", "over", line, question=f"{player} Assists: O/U {line}", sport="nba"), p

    nested = [(replace(leg, leg_id=f"{i}", market_id=f"{i}"), p)
              for i, (leg, p) in enumerate([prop("X", 5.5, 0.5), prop("X", 7.5, 0.3), prop("Y", 5.5, 0.4)])]
    assert fair(nested[:2]) == pytest.approx(0.3)
    assert fair([nested[0], nested[2]]) is RejectReason.UNSUPPORTED_COMBO


def test_date_ladder_in_one_event_is_refused():
    jan, feb = topic("by-jan", event="strike"), topic("by-feb", event="strike")
    assert fair([(jan, 0.3), (feb, 0.4)]) is RejectReason.UNSUPPORTED_COMBO
    assert fair([(jan, 0.3), (replace(feb, negated=True), 0.6)]) is RejectReason.UNSUPPORTED_COMBO


# Races with one winner


def candidate(name, negated=False, *tags):
    return topic(name, *tags, event="office", exclusive=True, negated=negated)


def test_candidate_combinations_in_one_race():
    assert fair([(candidate("x"), 0.4), (candidate("y"), 0.3)]) is RejectReason.IMPOSSIBLE_COMBO
    assert fair([(candidate("x"), 0.4), (candidate("x", True), 0.6)]) is RejectReason.IMPOSSIBLE_COMBO
    assert fair([(candidate("x"), 0.4), (candidate("y", True), 0.7)]) == pytest.approx(0.4)
    assert fair([(candidate("x", True), 0.6), (candidate("y", True), 0.7)]) == pytest.approx(0.3)


def test_race_prices_that_sum_too_high_are_rejected():
    legs = [(candidate("x"), 0.9), (candidate("y", True), 0.1), (candidate("z", True), 0.7)]
    assert fair(legs) is RejectReason.INCONSISTENT_PRICES


def test_race_legs_lean_the_right_way_against_a_linked_market():
    linked = (topic("deal", "iran"), 0.5)
    assert fair([(candidate("x", False, "iran"), 0.4), linked], 0.3) > 0.2
    assert fair([(candidate("x", True, "iran"), 0.6), linked], 0.3) < 0.3
    nos = [(candidate("x", True, "iran"), 0.6), (candidate("y", True, "iran"), 0.7)]
    assert fair([*nos, linked], 0.3) < 0.15


# Themes


def test_any_shared_tag_links_two_markets():
    p = [(topic("a", "iran", "trump"), 0.5), (topic("b", "trump"), 0.5)]
    assert fair(p, 0.3) > 0.28
    assert fair([p[0], (topic("c", "cuba"), 0.5)], 0.3) == pytest.approx(0.25)


def test_unrelated_events_counts_events_and_themes_not_zero_correlations():
    legs = [(A, 0.6), (OVER, 0.5), (topic("a", "iran"), 0.5), (topic("b", "iran"), 0.5), (topic("c"), 0.5)]
    assert price(legs, Const(0), siblings=STRONG).unrelated_events == 2


def test_three_linked_markets_match_scipy():
    legs = [(topic(n, "iran"), p) for n, p in (("a", 0.3), ("b", 0.5), ("c", 0.6))]
    exact = multivariate_normal(cov=np.full((3, 3), 0.4) + 0.6 * np.eye(3)).cdf(ndtri([0.3, 0.5, 0.6]))
    assert fair(legs, 0.4) == pytest.approx(exact, abs=2e-4)


def test_impossible_correlations_are_repaired_without_linking_independent_groups():
    class Star(Const):
        def rho(self, a, b):
            return replace(self.value, value=0.9 if "hub" in (a.name, b.name) and "far" not in (a.name, b.name) else 0.0)

    regions = [Region(Var(n, n, "", "market"), ((0.0, np.inf),)) for n in ("hub", "x", "y", "z", "far")]
    corr = correlation_matrix(regions, Star())
    assert np.linalg.eigvalsh(corr)[0] > 0
    assert (corr[4, :4] == 0).all()
    assert joint_prob(regions, corr) == pytest.approx(joint_prob(regions[:4], corr[:4, :4]) / 2)


# General rules


def test_duplicate_leg_changes_nothing():
    pairs = [(A, 0.62), (OVER, 0.55)]
    one, two = price(pairs, Const(0.3), siblings=STRONG), price([*pairs, pairs[0]], Const(0.3), siblings=STRONG)
    assert one == two


def test_single_leg_is_worth_its_own_price():
    for leg, p in ((A, 0.62), (topic("x", "iran"), 0.031), (soccer("both_teams_to_score"), 0.5)):
        assert price([(leg, p)]).fair == pytest.approx(p, abs=1e-12)


def test_void_chance_adds_value_to_a_linked_longshot():
    v = 0.02
    legs = [(topic("a", "iran"), 0.05), (topic("b", "iran"), 0.05)]
    p = (0.05 - 0.5 * v) / (1 - v)
    expected = (1 - 2 * v) * p * p + 2 * v * 0.5 * p
    assert fair(legs, 0, cfg=replace(CFG, void_probability=v)) == pytest.approx(expected)


def test_correlation_range_brackets_fair_for_matching_and_opposing_legs():
    for leg, p in ((OVER, 0.55), (UNDER, 0.45)):
        out = price([(A, 0.65), (leg, p)], Const(0.3, 0.15, 0.45), siblings=STRONG)
        assert out.fair_lo < out.fair - 0.01 and out.fair + 0.01 < out.fair_hi


def test_correlation_range_for_theme_legs_that_pull_apart():
    out = price([(topic("a", "iran"), 0.5), (topic("b", "iran", negated=True), 0.5)], Const(0.3, 0.1, 0.5))
    assert out.fair_lo < out.fair - 0.02 and out.fair + 0.02 < out.fair_hi


def test_void_chance_never_lifts_a_combo_above_a_tiny_leg():
    assert price([(topic("a", "iran"), 0.0005), (topic("b", "iran"), 0.999)]).fair <= 0.0005


def test_leg_sensitivity_matches_hand_calculation():
    out = price([(A, 0.62), (OVER, 0.55)], cfg=NO_VOID, siblings=STRONG, sigma=0.02)
    assert dict(out.leg_sensitivity)[A.leg_id] == pytest.approx(0.02 * 0.55, abs=1e-9)


def test_sensitivity_moves_down_when_moving_up_is_impossible():
    legs = [(OVER, 0.50), (nfl("totals", "over", 47.5), 0.50)]
    moves = dict(price(legs, cfg=NO_VOID, sigma=0.03).leg_sensitivity)
    # Raising the higher line would break the order of prices, so it is lowered instead: 0.50 to 0.47.
    assert moves[legs[1][0].leg_id] == pytest.approx(0.03)


def test_sensitivity_that_cannot_be_measured_counts_as_the_whole_price():
    legs = [(nfl("totals", "over", x), p) for x, p in ((44.5, 0.5), (46.5, 0.5), (48.5, 0.5))]
    out = price(legs, cfg=NO_VOID, sigma=0.03)
    assert dict(out.leg_sensitivity)[legs[1][0].leg_id] == pytest.approx(out.fair)


def test_too_many_legs_or_linked_legs_are_rejected():
    assert fair([(topic(str(i)), 0.9) for i in range(13)]) is RejectReason.TOO_MANY_LEGS
    assert fair([(topic(str(i), "iran"), 0.9) for i in range(7)]) is RejectReason.TOO_MANY_LEGS
    assert fair([(topic(str(i)), 0.9) for i in range(12)]) == pytest.approx(0.9**12)


def random_combo(rng):
    """Legs across games and topics at prices that roughly make sense together."""
    p = float(rng.uniform(0.3, 0.7))
    siblings = both_sides(p)
    t = float(rng.uniform(0.4, 0.6))
    pool = [(A, p), (nfl("spreads", "A", -3.5), p * 0.8), (nfl("spreads", "B", 7.5), 1 - p * 0.6), (OVER, t),
            (nfl("totals", "over", 47.5), t * 0.8), (nfl("totals", "under", 50.5), 1 - t * 0.6),
            *((topic(f"t{i}", "iran"), float(rng.uniform(0.05, 0.95))) for i in range(3)), (topic("solo"), 0.4)]
    size = int(rng.integers(2, 6))
    return [pool[i] for i in rng.permutation(len(pool))[:size]], siblings


def test_price_is_capped_by_the_cheapest_leg_and_adding_a_leg_never_raises_it():
    rng, priced = np.random.default_rng(5), 0
    model = Const(0.5, 0.2, 0.8)
    for _ in range(150):
        legs, siblings = random_combo(rng)
        whole = price(legs, model, siblings=siblings)
        if isinstance(whole, RejectReason):
            continue
        priced += 1
        assert whole.fair_lo <= whole.fair <= whole.fair_hi <= min(p for _, p in legs) + 1e-12
        for i in range(len(legs)):
            part = price(legs[:i] + legs[i + 1:], model, siblings=siblings)
            if not isinstance(part, RejectReason):
                assert whole.fair <= part.fair + 1e-12
    assert priced > 80


def test_leg_and_its_opposite_split_the_other_leg():
    total = fair([(A, 0.65), (OVER, 0.55)], 0.4) + fair([(A, 0.65), (UNDER, 0.45)], 0.4)
    assert total == pytest.approx(0.65)
    x, y, no = (topic("x", "iran"), 0.3), (topic("y", "iran"), 0.6), (topic("y", "iran", negated=True), 0.4)
    assert fair([x, y], 0.4) + fair([x, no], 0.4) == pytest.approx(0.3)


def test_worst_case_is_fast_and_reproducible():
    legs = [(topic(f"t{i}", "iran"), 0.5) for i in range(6)] + [(topic(f"u{i}", "cuba"), 0.5) for i in range(4)]
    legs += [(A, 0.65), (OVER, 0.5)]
    model = Const(0.3, 0.0, 0.6)
    price(legs, model, siblings=STRONG)
    joint_prob.cache_clear()
    start = time.perf_counter()
    first = price(legs, model, siblings=STRONG)
    took = time.perf_counter() - start
    joint_prob.cache_clear()
    assert price(legs, model, siblings=STRONG) == first
    assert took < FAST_S

