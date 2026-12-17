import pytest
from factories import info

from rfqbot.config import DEFAULT as CFG
from rfqbot.pricing.legs import LegEstimate, RejectReason, estimate_leg, normalize_exclusive
from rfqbot.types import LegPrice, to_e6

NOW = 100_000_000
HOUR = 3_600_000


def book(bid=0.40, ask=0.42, bd=5000, ad=5000, age_ms=0, kind="book"):
    return LegPrice(0, 0, "mock", "L", bid and to_e6(bid), ask and to_e6(ask), to_e6(bd), to_e6(ad),
                    NOW - age_ms, kind)


def est(price, **kw):
    return estimate_leg(price, info(**({"start_ms": NOW + HOUR} | kw)), NOW, CFG)


def test_midpoint_leans_toward_the_thinner_side():
    assert est(book(bd=900, ad=100)).prob == pytest.approx(0.418)


def test_one_sided_book_is_rejected():
    assert est(book(ask=None)) is RejectReason.NO_TWO_SIDED_BOOK
    assert est(book(bd=0)) is RejectReason.NO_TWO_SIDED_BOOK


def test_spread_over_10_cents_is_rejected():
    assert est(book(0.40, 0.501)) is RejectReason.WIDE_SPREAD
    assert isinstance(est(book(0.40, 0.50)), LegEstimate)


def test_book_unconfirmed_for_31s_is_rejected():
    assert est(book(age_ms=31_000)) is RejectReason.STALE_PRICE


def test_crossed_book_is_rejected_but_a_locked_one_is_not():
    assert est(book(0.42, 0.40)) is RejectReason.CROSSED_BOOK
    assert est(book(0.41, 0.41)).prob == pytest.approx(0.41)


def test_book_confirmed_in_the_future_is_rejected():
    assert est(book(age_ms=-1)) is RejectReason.STALE_PRICE


def test_quiet_but_confirmed_book_is_accepted():
    quiet = LegPrice(0, 0, "mock", "L", to_e6(0.4), to_e6(0.42), to_e6(5000), to_e6(5000), NOW - 1000)
    assert isinstance(est(quiet), LegEstimate)


def test_started_game_is_rejected():
    assert est(book(), start_ms=NOW) is RejectReason.IN_PLAY


def test_closed_market_is_rejected():
    assert est(book(), status="closed") is RejectReason.CLOSED


def test_sigma_grows_with_spread_age_and_thin_depth():
    assert est(book()).sigma == pytest.approx(0.01)
    assert est(book(age_ms=10_000)).sigma == pytest.approx(0.015)
    assert est(book(ad=100)).sigma == pytest.approx(0.02)


def test_three_way_outcomes_sum_to_one():
    out = normalize_exclusive([LegEstimate(n, p, 0.01) for n, p in (("a", 0.5), ("b", 0.3), ("c", 0.25))])
    assert sum(e.prob for e in out) == pytest.approx(1)
    assert out[0].prob == pytest.approx(0.5 / 1.05)


def bar(age_ms):
    return book(0.41, 0.41, 0, 0, age_ms, "bar")


def test_bar_price_has_wider_sigma_than_book_price():
    out = est(bar(HOUR))
    assert out.prob == pytest.approx(0.41) and out.sigma == 0.02 > est(book()).sigma


def test_bar_older_than_3_hours_or_from_the_future_is_rejected():
    assert est(bar(3 * HOUR + 1)) is RejectReason.STALE_PRICE
    assert est(bar(-1)) is RejectReason.STALE_PRICE
