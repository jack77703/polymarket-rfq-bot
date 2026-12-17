import time
from dataclasses import replace

import numpy as np
import pytest
from factories import info

from rfqbot.config import DEFAULT as CFG
from rfqbot.pricing.combo import price_combo
from rfqbot.pricing.latent import Region, Rho, Var, build_regions, joint_prob
from rfqbot.pricing.legs import LegEstimate, RejectReason

NO_VOID = replace(CFG, void_probability=0.0)
GAME = {"event_id": "game:1"}


class Const:
    """Every distinct pair of hidden variables gets the same correlation."""

    def __init__(self, value, lo=None, hi=None):
        self.r = Rho(value, value if lo is None else lo, value if hi is None else hi, 0)

    def rho(self, a, b):
        return self.r


class SameEvent(Const):
    def rho(self, a, b):
        return self.r if a.event_id == b.event_id else Rho(0, 0, 0, 0)


def two_way(team, p, line=None, n="ml", **kw):
    bet = "moneyline" if line is None else "spreads"
    leg = info(leg_id=f"{n}-{team}", market_id=n, subject=team, bet_type=bet, line=line, sport="nfl", **(GAME | kw))
    return leg, p


def total(side, line, p, **kw):
    return info(leg_id=f"{side}{line}", market_id=f"t{line}", subject=side, bet_type="totals", line=line,
                **(GAME | kw)), p


def three_way(subject, p, negated=False):
    return info(leg_id=f"{subject}{'-no' if negated else ''}", market_id=f"w-{subject}", subject=subject,
                negated=negated, exclusive_event=True, **GAME), p


def candidate(name, p, negated=False, **kw):
    return info(leg_id=f"{name}{'-no' if negated else ''}", market_id=name, event_id="office", sport="",
                bet_type="", exclusive_event=True, negated=negated, **kw), p


HOME, DRAW, AWAY = three_way("Home", 0.5), three_way("draw", 0.3), three_way("Away", 0.2)
THREE = [HOME, DRAW, AWAY]


def price(pairs, model=None, cfg=NO_VOID, siblings=(), sigma=0.01):
    ests = {i.leg_id: LegEstimate(i.leg_id, p, sigma) for i, p in pairs}
    return price_combo([i for i, _ in pairs], ests, model or Const(0), cfg, siblings)


A, OVER = two_way("A", 0.62), total("over", 2.5, 0.55)


def test_zero_correlation_equals_product():
    out = price([A, OVER])
    assert out.fair == pytest.approx(0.3410, abs=5e-4)
    assert out.fair == pytest.approx(out.independent, abs=1e-9)


@pytest.mark.parametrize("rho,expected", [(0.15, 0.3637), (0.30, 0.3871), (0.45, 0.4117)])
def test_matches_numerical_integration(rho, expected):
    assert price([A, OVER], Const(rho)).fair == pytest.approx(expected, abs=1e-4)


def test_three_variable_block_matches_one_factor_integral():
    v = [Var(str(i), "e", "nfl", str(i)) for i in range(3)]
    regions = [Region(x, ((0.0, np.inf),)) for x in v]
    corr = np.full((3, 3), 0.5) + 0.5 * np.eye(3)
    assert joint_prob(regions, corr) == pytest.approx(0.25, abs=1e-3)  # orthant: 1/8 + 3*asin(.5)/(4*pi)


def test_favorite_and_over_move_together_but_underdog_moves_against():
    rho = Const(0.3)
    fav, dog = price([A, OVER], rho), price([two_way("B", 0.38), OVER], rho)
    assert fav.fair > fav.independent and dog.fair < dog.independent


def test_favorite_is_found_from_the_spread_line():
    # Laying 7.5 points at 30% still marks the stronger team in an NFL game.
    out = price([two_way("A", 0.30, -7.5), OVER], Const(0.3))
    assert out.fair > out.independent


def test_over_25_and_over_15_equals_over_25():
    assert price([OVER, total("over", 1.5, 0.75)]).fair == pytest.approx(0.55)


def test_over_15_and_under_25_is_the_band_between():
    assert price([total("over", 1.5, 0.75), total("under", 2.5, 0.45)]).fair == pytest.approx(0.20)


def test_under_15_and_over_25_is_impossible():
    assert price([total("under", 1.5, 0.25), OVER]) is RejectReason.IMPOSSIBLE_COMBO


def test_two_sides_of_one_game_are_impossible():
    assert price([A, two_way("B", 0.38)]) is RejectReason.IMPOSSIBLE_COMBO


def test_spread_cover_implies_the_win():
    assert price([A, two_way("A", 0.45, -3.5, n="s")]).fair == pytest.approx(0.45)


def test_underdog_with_points_and_favorite_win_is_the_close_win():
    # A wins, but by less than 3.5: P(A wins) - P(A covers).
    assert price([A, two_way("B", 0.55, 3.5, n="s")]).fair == pytest.approx(0.17)


def test_home_win_and_away_win_is_impossible():
    assert price([HOME, AWAY], siblings=THREE) is RejectReason.IMPOSSIBLE_COMBO


def test_home_win_and_not_draw_equals_home_win():
    assert price([HOME, three_way("draw", 0.7, True)], siblings=THREE).fair == pytest.approx(0.5)


def test_not_draw_is_two_separate_regions():
    regions = build_regions([three_way("draw", 0.7, True)[0]], {"draw-no": 0.7}, THREE)
    assert len(regions[0].intervals) == 2
    assert joint_prob(regions, np.eye(1)) == pytest.approx(0.7)


def test_draw_without_the_other_outcomes_is_rejected():
    assert price([DRAW, OVER]) is RejectReason.MISSING_SIBLING


def test_three_way_prices_are_scaled_to_one():
    rich = [three_way("Home", 0.52), three_way("draw", 0.32), three_way("Away", 0.21)]
    assert price([rich[0]], siblings=rich).fair == pytest.approx(0.52 / 1.05)


def test_prices_out_of_order_by_more_than_2_cents_are_rejected():
    assert price([OVER, total("over", 3.5, 0.58)]) is RejectReason.INCONSISTENT_PRICES
    assert price([OVER, total("over", 3.5, 0.56)]).fair == pytest.approx(0.555)


def test_duplicate_leg_changes_nothing():
    one, two = price([A, OVER], Const(0.3)), price([A, OVER, A], Const(0.3))
    assert (one.fair, one.independent) == (two.fair, two.independent)


def test_two_candidates_for_one_office_is_impossible():
    assert price([candidate("x", 0.4), candidate("y", 0.3)]) is RejectReason.IMPOSSIBLE_COMBO


def test_candidate_combinations_in_one_race():
    assert price([candidate("x", 0.4), candidate("y", 0.7, True)]).fair == pytest.approx(0.4)
    assert price([candidate("x", 0.6, True), candidate("y", 0.7, True)]).fair == pytest.approx(0.3)


def test_period_total_is_separate_from_the_full_game_total():
    half = info(leg_id="h", market_id="h", subject="over", bet_type="first_half_totals", line=2.5, **GAME)
    regions = build_regions([OVER[0], half], {"over2.5": 0.55, "h": 0.2})
    assert {r.var.kind for r in regions} == {"total", "first_half:total"}


def test_props_of_different_players_are_separate_but_lines_of_one_player_nest():
    def prop(player, line, p):
        return info(leg_id=f"{player}{line}", market_id=f"{player}{line}", bet_type="assists", line=line,
                    subject="over", question=f"{player} Assists: O/U {line}", sport="nba", **GAME), p

    assert price([prop("X", 5.5, 0.5), prop("Y", 5.5, 0.4)]).fair == pytest.approx(0.2)
    assert price([prop("X", 5.5, 0.5), prop("X", 7.5, 0.3)]).fair == pytest.approx(0.3)


def test_exact_margin_with_another_leg_of_that_game_is_unsupported():
    exact = info(leg_id="x", market_id="x", bet_type="exact_margin", sport="nfl", **GAME), 0.1
    assert price([exact, A]) is RejectReason.UNSUPPORTED_COMBO


def test_five_leg_price_is_identical_across_runs_and_fast():
    def prop(i):
        return info(leg_id=f"p{i}", market_id=f"p{i}", bet_type=f"prop{i}", sport="nfl", **GAME), 0.5

    legs = [A, OVER, prop(1), prop(2), prop(3)]
    price([A, OVER], Const(0.1))
    joint_prob.cache_clear()
    start = time.perf_counter()
    first = price(legs, Const(0.2, 0.1, 0.3), CFG)
    took = time.perf_counter() - start
    joint_prob.cache_clear()
    assert price(legs, Const(0.2, 0.1, 0.3), CFG) == first
    assert took < 0.05


def test_void_adjustment_leaves_single_leg_price_unchanged():
    assert price([A], cfg=CFG).fair == pytest.approx(0.62, abs=1e-9)


def test_void_chance_adds_value_to_a_longshot():
    legs = [total("over", 2.5, 0.05, event_id=f"game:{i}") for i in range(2)]
    legs = [(replace(i, leg_id=f"l{n}", market_id=f"l{n}"), p) for n, (i, p) in enumerate(legs)]
    big = replace(CFG, void_probability=0.02)
    v, p = 0.02, (0.05 - 0.01) / 0.98
    assert price(legs, cfg=big).fair == pytest.approx((1 - 2 * v) * p * p + 2 * v * 0.5 * p, abs=1e-9)


def test_correlation_range_brackets_fair_for_matching_and_opposing_legs():
    for side, p in (("over", 0.55), ("under", 0.45)):
        out = price([A, total(side, 2.5, p)], Const(0.3, 0.15, 0.45))
        assert out.fair_lo < out.fair < out.fair_hi


def test_leg_sensitivity_matches_hand_calculation():
    out = price([A, OVER], sigma=0.02)
    assert dict(out.leg_sensitivity)["ml-A"] == pytest.approx(0.02 * 0.55, abs=1e-9)


def test_leg_sensitivity_is_not_lost_when_siblings_are_given():
    out = price([HOME, OVER], siblings=THREE, sigma=0.02)
    assert dict(out.leg_sensitivity)["Home"] > 0.004


def test_unrelated_events_are_counted():
    far = (replace(OVER[0], event_id="game:2", leg_id="z", market_id="z"), 0.5)
    out = price([A, OVER, far], SameEvent(0.3))
    assert out.unrelated_events == 1
    assert out.fair == pytest.approx(0.3871 * 0.5, abs=1e-4)


def test_too_many_legs_is_rejected():
    legs = [(replace(OVER[0], event_id=f"game:{i}", leg_id=str(i), market_id=str(i)), 0.9) for i in range(13)]
    assert price(legs) is RejectReason.TOO_MANY_LEGS


def test_sensitivity_of_a_leg_pinned_by_a_nested_leg_stays_small():
    out = price([OVER, total("over", 1.5, 0.555)], sigma=0.025)
    assert all(move <= 0.026 for _, move in out.leg_sensitivity)
