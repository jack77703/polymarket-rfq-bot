"""Does the dependence model predict real combos better than multiplying the legs?

For every finished game we price pairs of legs from the last prices before the start, using only results known
by then, and compare the two forecasts with what happened.
"""

import json
from collections import defaultdict
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np

from rfqbot.config import Config
from rfqbot.market_data.history import load_history, read_rows
from rfqbot.market_data.metadata import parse_gamma_market
from rfqbot.pricing.combo import ComboPrice, price_combo
from rfqbot.pricing.correlation import fit
from rfqbot.pricing.legs import LegEstimate

DAY_MS = 86_400_000
NAMES = {"moneyline": "winner", "totals": "total", "both_teams_to_score": "both teams score"}


def real_game_check(folder: Path, cfg: Config) -> list[dict]:
    history = load_history(folder)
    model_at = cache(lambda ms: fit(history, ms, cfg))
    games: dict[int, list[dict]] = defaultdict(list)
    for row in read_rows(folder):
        games[row["game_id"]].append(row)
    out = []
    for game_id, rows in games.items():
        tags = [{"slug": "sports"}, {"slug": rows[0]["sport"]}]
        legs, probs, won, siblings = [], {}, {}, []
        for row in rows:
            m = {**row["market"], "events": [{"id": game_id, "gameId": game_id}], "tags": tags}
            infos = parse_gamma_market(m, 0, 0, "history")
            first_won = float(json.loads(m["outcomePrices"])[0]) == 1
            for i, info in enumerate(infos):
                probs[info.leg_id] = row["price"] if i == 0 else 1 - row["price"]
                won[info.leg_id] = first_won == (i == 0)
                if info.bet_type == "moneyline" and not info.negated:
                    siblings.append((info, probs[info.leg_id]))
            # One side of each market is enough: the other side carries the same information.
            legs.append(infos[0])
        model = model_at(min(r["start_ms"] for r in rows) // DAY_MS * DAY_MS)
        for a, b in combinations(legs, 2):
            if a.bet_type == b.bet_type:
                continue
            ests = {x.leg_id: LegEstimate(x.leg_id, probs[x.leg_id], 0.0) for x in (a, b)}
            price = price_combo([a, b], ests, model, cfg, siblings)
            if isinstance(price, ComboPrice):
                kinds = sorted("draw" if x.subject == "draw" else NAMES[x.bet_type] for x in (a, b))
                out.append({"group": f"{rows[0]['sport']}: {' + '.join(kinds)}", "event": f"game:{game_id}",
                            "model": price.fair, "independent": price.independent,
                            "won": won[a.leg_id] and won[b.leg_id]})
    return out


def compare(rows: list[dict]) -> list[dict]:
    """Average log loss of both forecasts. Lower is better. The gain has a 95% range from resampling games."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
        if ":" in r["group"]:
            groups[f"All {r['group'].split(':')[0]} pairs"].append(r)
    out = []
    for name, data in sorted(groups.items(), key=lambda x: (x[0][:3] != "All", x[0])):
        won = np.array([r["won"] for r in data], dtype=float)

        def loss(field: str, data=data, won=won) -> np.ndarray:
            p = np.clip([r[field] for r in data], 1e-4, 1 - 1e-4)
            return -(won * np.log(p) + (1 - won) * np.log(1 - p))

        gain = loss("independent") - loss("model")
        games = sorted({r["event"] for r in data})
        index = {g: i for i, g in enumerate(games)}
        where = np.array([index[r["event"]] for r in data])
        total, count = np.bincount(where, gain), np.bincount(where)
        picks = np.random.default_rng(7).integers(0, len(games), (1_000, len(games)))
        lo, hi = np.percentile(total[picks].sum(axis=1) / count[picks].sum(axis=1), [2.5, 97.5])
        out.append({
            "group": name, "games": len(games), "combos": len(data), "hit_rate": float(won.mean()),
            "model": float(np.mean([r["model"] for r in data])),
            "independent": float(np.mean([r["independent"] for r in data])),
            "model_loss": float(loss("model").mean()), "independent_loss": float(loss("independent").mean()),
            "gain": float(gain.mean()), "gain_lo": float(lo), "gain_hi": float(hi),
        })
    return out
