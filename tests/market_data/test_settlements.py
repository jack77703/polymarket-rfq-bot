from rfqbot.market_data.settlements import resolved_payouts


def test_resolved_rows_give_exact_payouts():
    rows = [{"condition_id": "a", "status": "resolved", "payouts": [1_000_000, 0]},
            {"condition_id": "b", "status": "resolved", "payouts": [500_000, 500_000]}]
    assert resolved_payouts(rows) == {"a": [1_000_000, 0], "b": [500_000, 500_000]}


def test_unresolved_or_incomplete_rows_are_ignored():
    rows = [{"condition_id": "a", "status": "proposed", "payouts": [1_000_000, 0]},
            {"condition_id": "b", "status": "resolved"}, {"condition_id": "c", "status": "resolved", "payouts": []},
            {"condition_id": "d", "status": "resolved", "payouts": [2_000_000, 0]}]
    assert resolved_payouts(rows) == {}
