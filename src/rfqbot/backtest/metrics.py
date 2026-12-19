"""Backtest results from the decision log. Dollar amounts in the output are floats, for display."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from rfqbot.store.decisions import DecisionStore
from rfqbot.types import E6


@dataclass(frozen=True, slots=True)
class Swing:
    amount_e6: int
    pct: float
    start: int  # positions in the path
    end: int


def max_downswing(path: list[int]) -> Swing:
    """Largest fall from a high to a later low."""
    best, high = Swing(0, 0.0, 0, 0), 0
    for i, x in enumerate(path):
        if x > path[high]:
            high = i
        if path[high] - x > best.amount_e6:
            best = Swing(path[high] - x, (path[high] - x) / path[high], high, i)
    return best


def max_upswing(path: list[int]) -> Swing:
    """Largest rise from a low to a later high."""
    best, low = Swing(0, 0.0, 0, 0), 0
    for i, x in enumerate(path):
        if x < path[low]:
            low = i
        if x - path[low] > best.amount_e6:
            best = Swing(x - path[low], (x - path[low]) / path[low], low, i)
    return best


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _interval(pnl: list[tuple[str, float]], runs: int = 1_000) -> tuple[float, float] | None:
    """95% range for total P&L. Whole events are resampled, since bets on one event win and lose together."""
    if not pnl:
        return None
    events = Counter()
    for event, amount in pnl:
        events[event] += amount
    totals = np.array(list(events.values()))
    if len(totals) < 5:
        return None
    draws = np.random.default_rng(7).choice(totals, (runs, len(totals))).sum(axis=1)
    return tuple(float(x) for x in np.percentile(draws, [2.5, 97.5]))


def _leg_group(r: dict) -> str:
    return f"{r['legs']} legs" if r["legs"] < 6 else "6+ legs"


GROUPS: dict[str, Callable[[dict], str]] = {
    "market_type": lambda r: r["category"] or "unknown",
    "bet_type": lambda r: "mixed" if "," in (r["bet_types"] or "") else r["bet_types"] or "unknown",
    "combo_size": _leg_group,
    "same_game": lambda r: "legs share a game" if r["same_game"] else "separate games",
}


def compute(store: DecisionStore, run: str, trades_only: bool = False, outside_sample: frozenset[str] = frozenset(),
            feed: tuple[int, int] | None = None) -> dict:
    """trades_only: the data holds only RFQs that traded, so rates would be meaningless.

    A live recording has a random sample of all RFQs, plus every other RFQ that traded (outside_sample). Fills and
    profit use both. Counts and rates use only the sample, or trades would look far too common. feed is the number
    of requests and trades on the whole feed. With it, all our fills are compared with all the quotes we would
    have made: the sample's quotes, scaled up by how many requests the sample left out.
    """
    all_rfqs = store.rows("rfqs", run)
    rfqs = [r for r in all_rfqs if r["rfq_id"] not in outside_sample]
    fills = {r["rfq_id"]: r for r in store.rows("fills", run)}
    settled = {r["rfq_id"]: r for r in store.rows("settlements", run)}
    snapshots = store.rows("snapshots", run)

    decisions, markets = Counter(r["decision"] for r in rfqs), Counter(r["market"] for r in rfqs)
    # RFQs close to an outage are left out whatever happened to them, or the rates would be too high.
    known = [r for r in rfqs if r["market"] in ("EXECUTED", "EXPIRED") and not r["near_gap"]]
    quoted_known = [r for r in known if r["decision"] == "QUOTED"]
    open_fills = [f for k, f in fills.items() if k not in settled]
    event = {r["rfq_id"]: r["first_event"] for r in all_rfqs}
    fill_rate = _rate(sum(r["rfq_id"] in fills for r in quoted_known), len(quoted_known))
    market_rate = _rate(sum(r["market"] == "EXECUTED" for r in known), len(known))
    if outside_sample and feed and rfqs:
        ours = sum(r["rfq_id"] in fills and r["market"] == "EXECUTED" and not r["near_gap"] for r in all_rfqs)
        fill_rate, market_rate = _rate(ours, len(quoted_known) * feed[0] / len(rfqs)), _rate(feed[1], feed[0])
    path = [s["equity_e6"] for s in snapshots]

    def dollars(rows, field: str) -> float:
        return sum(r[field] for r in rows) / E6

    def breakdown(group: Callable[[dict], str]) -> list[dict]:
        rows: dict[str, list[str]] = {}
        for r in all_rfqs:
            rows.setdefault(group(r), []).append(r["rfq_id"])
        by_id = {r["rfq_id"]: r for r in rfqs}
        return [{
            "group": name, "received": sum(i in by_id for i in ids),
            "quoted": sum(i in by_id and by_id[i]["decision"] == "QUOTED" for i in ids),
            "filled": sum(i in fills for i in ids),
            "expected": dollars([fills[i] for i in ids if i in fills], "expected_pnl_e6"),
            "realized": dollars([settled[i] for i in ids if i in settled], "pnl_e6"),
            "settled": sum(i in settled for i in ids),
        } for name, ids in sorted(rows.items(), key=lambda x: -len(x[1]))]

    return {
        "counts": {
            "received": len(rfqs), "quoted": decisions["QUOTED"], "rejected": decisions["REJECTED"],
            "late": decisions["LATE"], "cancelled": decisions["CANCELLED"], "expired": markets["EXPIRED"],
            "executed": markets["EXECUTED"], "unknown": markets["UNKNOWN"], "still_open": markets[None],
            "filled": len(fills), "settled": len(settled),
            "trades": sum(r["market"] == "EXECUTED" for r in all_rfqs),
            "trades_unpriced": sum(r["market"] == "EXECUTED" and r["reason"] in ("NO_MARKET_DATA", "STALE_PRICE") for r in all_rfqs),
            "trades_quoted": sum(r["market"] == "EXECUTED" and r["decision"] == "QUOTED" for r in all_rfqs),
        },
        "rates": {
            "quote": _rate(decisions["QUOTED"], len(rfqs)),
            "fill": None if trades_only else fill_rate,
            "market_execution": None if trades_only else market_rate,
        },
        "reject_reasons": dict(Counter(r["reason"] for r in rfqs if r["decision"] == "REJECTED").most_common()),
        "pnl": {
            "expected": dollars(fills.values(), "expected_pnl_e6"),
            "expected_on_settled": dollars([fills[k] for k in settled], "expected_pnl_e6"),
            "realized": dollars(settled.values(), "pnl_e6") if settled else None,
            "interval": _interval([(event[k], s["pnl_e6"] / E6) for k, s in settled.items()]),
            "open_positions": len(open_fills), "open_cost": dollars(open_fills, "cost_e6"),
            "ending_equity": path[-1] / E6 if path else None,
            "capital_used": dollars(fills.values(), "cost_e6"),
        },
        "downswing": max_downswing(path), "upswing": max_upswing(path), "snapshots": snapshots,
        "breakdowns": {name: breakdown(group) for name, group in GROUPS.items()},
    }
