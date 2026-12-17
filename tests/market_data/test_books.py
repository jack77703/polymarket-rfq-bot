from rfqbot.market_data.books import BookCache

BOOK = {"event_type": "book", "asset_id": "t", "bids": [{"price": "0.30", "size": "999"},
        {"price": "0.39", "size": "50"}, {"price": "0.40", "size": "100"}],
        "asks": [{"price": "0.60", "size": "999"}, {"price": "0.43", "size": "20"}, {"price": "0.42", "size": "10"}]}


def change(price, size, side):
    return {"event_type": "price_change", "price_changes": [
        {"asset_id": "t", "price": price, "size": size, "side": side}]}


def cache():
    c = BookCache()
    c.apply(BOOK, 1000)
    return c


def test_depth_counts_only_levels_within_2_cents_of_touch():
    assert cache().snapshot("t") == {
        "bid_e6": 400_000, "ask_e6": 420_000, "bid_depth_e6": 150_000_000, "ask_depth_e6": 30_000_000,
        "confirmed_ms": 1000}


def test_apply_reports_tokens_whose_best_price_changed():
    c = cache()
    assert c.apply(change("0.41", "5", "BUY"), 2000) == {"t"}
    assert c.apply(change("0.35", "5", "BUY"), 2000) == set()
    assert c.snapshot("t")["bid_e6"] == 410_000


def test_size_zero_removes_the_level():
    c = cache()
    c.apply(change("0.40", "0", "BUY"), 2000)
    assert c.snapshot("t")["bid_e6"] == 390_000


def test_quiet_book_is_confirmed_without_a_price_change():
    c = cache()
    c.confirm(9000)
    assert c.snapshot("t")["confirmed_ms"] == 9000


def test_one_sided_book_has_no_ask():
    c = BookCache()
    c.apply({**BOOK, "asks": []}, 1)
    assert c.snapshot("t")["ask_e6"] is None and c.snapshot("t")["ask_depth_e6"] == 0


def test_unknown_token_has_no_snapshot():
    assert BookCache().snapshot("x") is None


def test_new_full_book_replaces_old_levels():
    c = cache()
    c.apply({**BOOK, "bids": [{"price": "0.20", "size": "1"}]}, 2000)
    assert c.snapshot("t")["bid_e6"] == 200_000
