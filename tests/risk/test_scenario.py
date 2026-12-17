import numpy as np
import pytest

from rfqbot.config import DEFAULT
from rfqbot.risk.portfolio import Position
from rfqbot.risk.scenario import BookScenario
from rfqbot.types import E6

PROB = 0.5


def sampler(linked):
    """Legs all move together, or are all independent."""
    def sample(legs, n, seed):
        u = np.random.default_rng(seed).random((n, 1 if linked else len(legs)))
        return np.broadcast_to(u < PROB, (n, len(legs))).astype(float)
    return sample


def pos(rfq, side, legs, shares=100, price=0.5):
    return Position(rfq, side, shares * E6, round(shares * price * E6), legs, 1, 1)


def test_empty_book_has_no_risk():
    assert BookScenario([], sampler(True), DEFAULT).es_e6 == 0


def test_single_position_worst_case_is_its_full_cost():
    assert BookScenario([pos("a", "YES", ("x",))], sampler(True), DEFAULT).es_e6 == 50 * E6


def test_linked_positions_are_riskier_than_independent_ones():
    book = [pos(str(i), "YES", (f"x{i}",)) for i in range(20)]
    linked, loose = (BookScenario(book, sampler(x), DEFAULT).es_e6 for x in (True, False))
    assert linked == 1_000 * E6 and loose < 0.8 * linked


def test_risk_without_correlation_is_reported_for_comparison():
    book = [pos(str(i), "YES", (f"x{i}",)) for i in range(20)]
    linked, loose = (BookScenario(book, sampler(x), DEFAULT) for x in (True, False))
    assert linked.es_independent_e6 < 0.8 * linked.es_e6
    assert loose.es_independent_e6 == pytest.approx(loose.es_e6, rel=0.08)


def test_opposite_sides_of_one_combo_offset():
    s = BookScenario([pos("a", "YES", ("x",))], sampler(True), DEFAULT)
    assert s.lowers_risk(pos("b", "NO", ("x",))) and not s.lowers_risk(pos("b", "YES", ("x",)))


def test_unseen_leg_is_never_assumed_to_lower_risk():
    s = BookScenario([pos("a", "YES", ("x",))], sampler(True), DEFAULT)
    assert not s.lowers_risk(pos("b", "NO", ("new",)))


def test_result_is_identical_across_runs():
    book = [pos(str(i), "YES", (f"x{i}", f"y{i}")) for i in range(10)]
    assert BookScenario(book, sampler(False), DEFAULT).es_e6 == BookScenario(book, sampler(False), DEFAULT).es_e6


def test_yes_wins_only_if_every_leg_wins():
    s = BookScenario([pos("a", "YES", ("x", "y"), price=0.0)], sampler(False), DEFAULT)
    assert s.pnl.mean() == pytest.approx(25, abs=2)
