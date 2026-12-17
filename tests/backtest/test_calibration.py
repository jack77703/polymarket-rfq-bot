import json

import numpy as np
import pytest

from rfqbot.backtest.calibration import compare, real_game_check
from rfqbot.config import DEFAULT


def test_compare_prefers_the_forecast_that_matches_the_results():
    rows = [{"group": "g", "event": str(i), "model": 0.4, "independent": 0.25, "won": i % 5 < 2} for i in range(500)]
    [r] = compare(rows)
    assert (r["combos"], r["games"]) == (500, 500) and r["hit_rate"] == pytest.approx(0.4)
    assert r["model_loss"] < r["independent_loss"] and r["gain_lo"] > 0


def test_real_games_are_priced_only_with_earlier_results(tmp_path):
    rng = np.random.default_rng(3)
    lines, hour = [], 3_600_000
    for g in range(60):
        home, away = rng.poisson(1.6), rng.poisson(1.0)
        facts = [("moneyline", None, "A", 0.51, home > away), ("moneyline", None, "Draw (A vs. B)", 0.24, home == away),
                 ("moneyline", None, "B", 0.25, home < away), ("totals", 2.5, "", 0.48, home + away > 2.5),
                 ("both_teams_to_score", None, "", 0.50, min(home, away) > 0)]
        for i, (kind, line, title, price, won) in enumerate(facts):
            two = ["Over", "Under"] if kind == "totals" else ["Yes", "No"]
            market = {"conditionId": f"c{g}-{i}", "question": f"q{i}", "outcomes": json.dumps(two), "line": line,
                      "positionIds": [f"{g}-{i}-0", f"{g}-{i}-1"], "clobTokenIds": "[]", "sportsMarketType": kind,
                      "groupItemTitle": title, "gameStartTime": "2026-12-01 20:00:00+00", "negRisk": kind == "moneyline",
                      "outcomePrices": json.dumps(["1", "0"] if won else ["0", "1"]), "closed": True}
            start = (g + 1) * 24 * hour
            lines.append(json.dumps({"game_id": g, "sport": "soccer", "start_ms": start, "known_ms": start + 2 * hour,
                                     "price": price, "price_ms": start - hour, "market": market}))
    (tmp_path / "x.jsonl").write_text("\n".join(lines))
    rows = real_game_check(tmp_path, DEFAULT)
    assert {r["event"] for r in rows} == {f"game:{g}" for g in range(60)}
    assert all(0 < r["model"] < 1 for r in rows)
    first = [r for r in rows if r["event"] == "game:0"]
    (tmp_path / "x.jsonl").write_text("\n".join(lines[:5]))  # later games removed
    assert real_game_check(tmp_path, DEFAULT) == first
    by = {r["group"]: r for r in compare(rows)}
    assert by["All soccer pairs"]["model_loss"] < by["All soccer pairs"]["independent_loss"]


def test_no_history_gives_no_rows(tmp_path):
    assert real_game_check(tmp_path, DEFAULT) == [] and compare([]) == []
