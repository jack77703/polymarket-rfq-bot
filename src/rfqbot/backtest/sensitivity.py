"""How much do results depend on the correlation estimate?

same_trades keeps the trades fixed and reprices them, which isolates pricing. full_rerun repeats the whole
backtest, so quotes, fills and inventory change too.
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache

from rfqbot.backtest.metrics import compute
from rfqbot.backtest.replay import history_from_events, model_provider, replay
from rfqbot.config import Config
from rfqbot.pricing.combo import ComboPrice, price_combo
from rfqbot.pricing.correlation import GameLeg
from rfqbot.pricing.legs import LegEstimate
from rfqbot.store.decisions import DecisionStore
from rfqbot.store.events import EventStore
from rfqbot.types import E6, MarketInfo

DAY_MS = 86_400_000


@dataclass(frozen=True, slots=True)
class Case:
    name: str
    multiplier: float = 1.0
    endpoint: str | None = None


CASES = (Case("0x", 0.0), Case("0.5x", 0.5), Case("1x"), Case("1.5x", 1.5), Case("low end", endpoint="lo"),
         Case("high end", endpoint="hi"))


def same_trades(events: EventStore, store: DecisionStore, run: str, cfg: Config,
                sources: Iterable[str] | None = None, extra_history: Iterable[GameLeg] = ()) -> list[dict]:
    infos = {e.leg_id: e for e in events.stream(sources=sources) if isinstance(e, MarketInfo)}
    history = [*extra_history, *history_from_events(events, sources)]
    first_ms = next((e.recv_ms for e in events.stream(sources=sources)), 0)
    used = {}
    for q in store.rows("quotes", run):  # the last quote that was ready in time is the one that filled
        if q["in_time"] and q["action"] == "QUOTE":
            used[q["rfq_id"]] = q
    fills = store.rows("fills", run)
    out = []
    for case in CASES:
        at = cache(model_provider(history, cfg, case.multiplier, case.endpoint))
        expected, repriced = 0.0, 0
        for f in fills:
            q = used[f["rfq_id"]]
            # the engine fits at its first event, then at each UTC midnight
            model = at(max(first_ms, q["made_ms"] // DAY_MS * DAY_MS))
            probs, siblings = json.loads(q["leg_probs"]), json.loads(q["sibling_probs"])
            price = price_combo([infos[x] for x in probs], {k: LegEstimate(k, p, 0.0) for k, p in probs.items()},
                                model, cfg, [(infos[k], p) for k, p in siblings.items()])
            if not isinstance(price, ComboPrice):
                continue
            repriced += 1
            win = price.fair if f["side"] == "YES" else 1 - price.fair
            expected += f["shares_e6"] / E6 * win - f["cost_e6"] / E6
        out.append({"case": case.name, "fills": len(fills), "repriced": repriced, "expected": expected})
    return out


def full_rerun(events: EventStore, cfg: Config, sources: Iterable[str] | None = None,
               extra_history: Iterable[GameLeg] = (), fill_mode: str = "conservative",
               outside: frozenset[str] = frozenset()) -> list[dict]:
    out = []
    for case in CASES:
        store = DecisionStore(":memory:")
        result = replay(events, store, cfg, sources=sources, rho_multiplier=case.multiplier, endpoint=case.endpoint,
                        fill_mode=fill_mode, extra_history=extra_history)
        m = compute(store, result.run, outside_sample=outside)
        out.append({"case": case.name, "quoted": m["counts"]["quoted"], "fills": m["counts"]["filled"],
                    "expected": m["pnl"]["expected"], "realized": m["pnl"]["realized"] or 0.0,
                    "downswing": m["downswing"].amount_e6 / E6})
        store.close()
    return out
