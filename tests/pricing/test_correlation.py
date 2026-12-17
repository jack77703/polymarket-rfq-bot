from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ndtri

from rfqbot.config import DEFAULT as CFG
from rfqbot.pricing.correlation import GameLeg, fit, shrink
from rfqbot.pricing.latent import Var, nearest_psd
from rfqbot.pricing.scores import FIRST, SECOND, base_table

MARGIN, TOTAL = (Var(f"g:{k}", "g", "nfl", k) for k in ("margin", "total"))


def games(n, rho, seed=1, known_ms=100, underdog=False, sport="nfl", age_ms=0):
    """Games whose hidden margin and total have a known correlation."""
    rng = np.random.default_rng(seed)
    p, q = rng.uniform(0.5, 0.8, n), rng.uniform(0.35, 0.65, n)
    r = rho * np.clip((p - 0.5) / 0.15, 0, 1)
    x = rng.standard_normal(n)
    y = r * x + np.sqrt(1 - r**2) * rng.standard_normal(n)
    out = []
    for i in range(n):
        fav_won = bool(x[i] > -ndtri(p[i]))
        prob, won = (1 - p[i], not fav_won) if underdog else (p[i], fav_won)
        out.append(GameLeg(f"{sport}{i}", sport, "margin", not underdog, float(prob), won, known_ms, age_ms))
        out.append(GameLeg(f"{sport}{i}", sport, "total", True, float(q[i]), bool(y[i] > -ndtri(q[i])), known_ms, age_ms))
    return out


NO_SHRINK = replace(CFG, rho_shrink_games=0)


@pytest.mark.parametrize("underdog", [False, True])
def test_recovers_known_correlation_from_5000_synthetic_games(underdog):
    # Averaged over samples: one sample of 5,000 games has a standard error of about 0.02.
    fits = [fit(games(5000, 0.35, s, underdog=underdog), 1000, NO_SHRINK).rho(MARGIN, TOTAL) for s in range(10)]
    assert np.mean([r.value for r in fits]) == pytest.approx(0.35, abs=0.02)
    assert all(abs(r.value - 0.35) < 0.08 and r.n == 5000 for r in fits)


def test_90_percent_range_usually_contains_the_truth():
    fits = [fit(games(1000, 0.35, s), 1000, NO_SHRINK).rho(MARGIN, TOTAL) for s in range(20)]
    assert 15 <= sum(r.lo < 0.35 < r.hi for r in fits) <= 20


def test_recovers_negative_correlation():
    assert fit(games(5000, -0.4), 1000, NO_SHRINK).rho(MARGIN, TOTAL).value == pytest.approx(-0.4, abs=0.05)


def test_shrinkage_formula_exact():
    assert shrink(0.5, 200, 0.1, 200) == pytest.approx(0.3)


def test_small_sample_stays_near_default():
    rho = fit(games(10, 0.9), 1000, CFG).rho(MARGIN, TOTAL)
    assert abs(rho.value - CFG.rho_same_game[0]) < 0.06


def test_no_history_gives_working_defaults():
    model = fit([], 0, CFG)
    rho = model.rho(MARGIN, TOTAL)
    assert (rho.value, rho.lo, rho.hi, rho.n) == (*CFG.rho_same_game, 0)
    assert model.table() == []


def test_games_known_after_as_of_are_ignored():
    past, future = games(300, 0.3, known_ms=100), games(5000, -0.9, seed=2, known_ms=101)
    renamed = [replace(g, event_id="f" + g.event_id) for g in future]
    assert fit(past + renamed, 100, CFG).rho(MARGIN, TOTAL) == fit(past, 100, CFG).rho(MARGIN, TOTAL)


def test_sports_are_fitted_separately():
    model = fit(games(3000, 0.5) + games(3000, -0.5, sport="nba"), 1000, CFG)
    nba = [replace(v, sport="nba") for v in (MARGIN, TOTAL)]
    assert model.rho(MARGIN, TOTAL).value > 0.3 and model.rho(*nba).value < -0.3


def test_rho_does_not_depend_on_argument_order():
    model = fit(games(500, 0.3), 1000, CFG)
    assert model.rho(MARGIN, TOTAL) == model.rho(TOTAL, MARGIN)


def test_several_lines_of_one_game_count_once():
    data = games(400, 0.3)
    extra = [replace(g, prob=0.97, won=True) for g in data if g.var_type == "total"]
    assert fit(data + extra, 1000, CFG).rho(MARGIN, TOTAL) == fit(data, 1000, CFG).rho(MARGIN, TOTAL)


def test_interval_narrows_as_sample_grows():
    small, large = (fit(games(n, 0.3), 1000, CFG).rho(MARGIN, TOTAL) for n in (300, 5000))
    assert large.hi - large.lo < small.hi - small.lo < CFG.rho_same_game[2] - CFG.rho_same_game[1]


def test_unrelated_and_same_theme_defaults():
    def var(event, *tags):
        return Var(event, event, "", "market", tags)

    model = fit([], 0, CFG)
    assert model.rho(var("a"), var("b")).value == 0
    assert model.rho(var("a", "iran", "trump"), var("b", "trump")).value == CFG.rho_same_theme[0]
    assert model.rho(var("a", "iran"), var("b", "cuba")).value == 0
    assert model.rho(MARGIN, replace(TOTAL, event_id="other")).value == 0


def test_scale_zero_gives_independence():
    rho = fit(games(500, 0.3), 1000, CFG).scale(0).rho(MARGIN, TOTAL)
    assert (rho.value, rho.lo, rho.hi) == (0, 0, 0)


def test_scale_is_capped_below_one():
    assert fit(games(5000, 0.8), 1000, CFG).scale(1.5).rho(MARGIN, TOTAL).value == CFG.rho_limit


def test_endpoint_moves_the_best_estimate_to_the_edge_of_its_range():
    model = fit(games(500, 0.3), 1000, CFG)
    base = model.rho(MARGIN, TOTAL)
    assert model.at_endpoint("lo").rho(MARGIN, TOTAL).value == base.lo
    assert model.at_endpoint("hi").rho(MARGIN, TOTAL).value == base.hi


def test_fit_is_reproducible():
    data = games(300, 0.3)
    assert fit(data, 1000, CFG).table() == fit(list(reversed(data)), 1000, CFG).table()


def test_table_reports_sample_size_and_price_age():
    row = fit(games(300, 0.3, age_ms=7_200_000), 1000, CFG).table()[0]
    assert row["sport"] == "nfl" and row["pair"] == "margin / total" and row["games"] == 300
    assert row["lo"] < row["rho"] < row["hi"] and row["median_price_age_hours"] == 2.0


def test_range_has_the_width_of_a_90_percent_interval():
    # Over 150 seeds the estimate has a standard deviation of 0.0256, so 90% is about 0.084 wide
    # and 80% would be 0.066.
    fits = [fit(games(5000, 0.35, s), 1000, NO_SHRINK).rho(MARGIN, TOTAL) for s in range(10)]
    assert np.mean([r.hi - r.lo for r in fits]) == pytest.approx(0.084, abs=0.009)


def test_favorite_strength_can_be_given_for_spread_legs():
    # A spread price near 50% says nothing about who is favored, so history supplies it.
    data = games(5000, 0.35)
    assert fit(data, 1000, CFG).rho(MARGIN, TOTAL).value > 0.2
    even = [replace(g, favorite_prob=0.5) for g in data]
    flat = fit(even, 1000, NO_SHRINK).rho(MARGIN, TOTAL)
    assert flat.n == 0 and flat.value == CFG.rho_same_game[0]


# Soccer score table


def soccer_games(n, dc, seed=1, home=1.5, away=1.1):
    rng = np.random.default_rng(seed)
    table = base_table(home + away, home / (home + away), dc)
    over, both = FIRST + SECOND > 2.5, (FIRST > 0) & (SECOND > 0)
    legs = (("margin", -0.5, FIRST > SECOND), ("total", 2.5, over), ("both_teams_to_score", None, both))
    cells = rng.choice(len(table), n, p=table)
    return [GameLeg(f"s{i}", "soccer", kind, True, float(table[mask].sum()), bool(mask[c]), 100, 0, line=line)
            for i, c in enumerate(cells) for kind, line, mask in legs]


def test_low_score_correction_is_recovered():
    # One fit on 5000 games has a standard deviation near 0.05, so average 30 of them.
    fits = [fit(soccer_games(5000, -0.12, s), 1000, NO_SHRINK).score_model() for s in range(30)]
    assert np.mean([m.dc for m in fits]) == pytest.approx(-0.12, abs=0.025)
    assert sum(m.dc_lo < -0.12 < m.dc_hi for m in fits) >= 23


def test_low_score_correction_shrinks_and_respects_as_of():
    few = fit(soccer_games(10, 0.1), 1000, CFG)
    assert abs(few.score_model().dc - CFG.dixon_coles[0]) < 0.02
    assert fit(soccer_games(500, 0.1), 99, CFG).score_model() == fit([], 0, CFG).score_model()
    default = fit([], 0, CFG).score_model()
    assert (default.dc, default.dc_lo, default.dc_hi, default.strength) == (*CFG.dixon_coles, 1.0)


def test_soccer_row_appears_in_the_table():
    row = fit(soccer_games(400, -0.05), 1000, CFG).table()[0]
    assert row["sport"] == "soccer" and row["games"] == 400 and "score" in row["pair"]


def test_soccer_price_age_is_the_oldest_leg_of_each_game():
    data = [replace(g, price_age_ms=3_600_000 * (1 + (g.var_type == "total"))) for g in soccer_games(50, 0)]
    assert fit(data, 1000, CFG).table()[0]["median_price_age_hours"] == 2.0


def test_scale_and_endpoint_reach_the_score_model():
    model = fit([], 0, CFG)
    assert model.scale(0.5).score_model().strength == 0.5
    lo, hi = model.at_endpoint("lo").score_model(), model.at_endpoint("hi").score_model()
    assert (lo.dc, hi.dc) == (CFG.dixon_coles[1], CFG.dixon_coles[2])
    assert (lo.strength, hi.strength) == CFG.link_strength_range


def test_nearest_psd_repairs_invalid_matrix_and_keeps_unit_diagonal():
    bad = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])
    fixed = nearest_psd(bad)
    assert np.linalg.eigvalsh(fixed)[0] > 0
    assert np.diag(fixed) == pytest.approx([1, 1, 1])
    good = np.array([[1, 0.3], [0.3, 1]])
    assert nearest_psd(good) is good
