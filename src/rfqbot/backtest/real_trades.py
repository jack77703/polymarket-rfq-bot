"""Compares our fair prices with the prices real combos traded at, and with what really happened."""

from math import prod

import numpy as np

from rfqbot.store.events import EventStore
from rfqbot.types import E6


def resolved_combos(legs: dict[str, list[str]], payouts: dict[str, int]) -> dict[str, float]:
    """What each combo paid per share, for combos already decided: any lost leg is enough, else every leg is needed."""
    out = {}
    for rfq_id, ids in legs.items():
        known = [payouts.get(x) for x in ids]
        if 0 in known:
            out[rfq_id] = 0.0
        elif None not in known:
            out[rfq_id] = prod(x / E6 for x in known)
    return out


def load_resolved(events: EventStore, source: str) -> dict[str, float]:
    legs: dict[str, list[str]] = {}
    for rfq_id, leg in events.db.execute("SELECT rfq_id, leg_id FROM rfq_legs WHERE source = ?", (source,)):
        legs.setdefault(rfq_id, []).append(leg)
    payouts = dict(events.db.execute("SELECT leg_id, payout_e6 FROM settlements WHERE source = ?", (source,)))
    return resolved_combos(legs, payouts)


GAPS = (("less than 2 cents", -1.0, 0.02), ("2 to 5 cents", 0.02, 0.05), ("more than 5 cents", 0.05, 2.0))


def _last_quotes(store, run: str) -> dict:
    last = {}
    for q in store.rows("quotes", run):
        if q["action"] == "QUOTE" and q["revision"] >= last.get(q["rfq_id"], q)["revision"]:
            last[q["rfq_id"]] = q
    return last


def fills_by_gap(store, run: str) -> list[dict]:
    """Our fills, grouped by how much more than our fair price the real maker charged. A large gap often means that
    the maker knew something we did not. Expected and realized profit cover settled fills only."""
    last = _last_quotes(store, run)
    fills = {f["rfq_id"]: f["expected_pnl_e6"] / E6 for f in store.rows("fills", run)}
    pnl = {s["rfq_id"]: s["pnl_e6"] / E6 for s in store.rows("settlements", run)}
    out = []
    for name, low, high in GAPS:
        ids = []
        for r in store.rows("rfqs", run):
            if r["decision"] == "QUOTED" and r["trade_price_e6"] and r["rfq_id"] in last:
                gap = (r["trade_price_e6"] - last[r["rfq_id"]]["fair_e6"]) / E6 * (1 if r["direction"] == "BUY" else -1)
                if low <= gap < high:
                    ids.append(r["rfq_id"])
        settled = [i for i in ids if i in fills and i in pnl]
        out.append({"gap": name, "combos": len(ids), "fills": sum(i in fills for i in ids), "settled": len(settled),
                    "expected": sum(fills[i] for i in settled), "realized": sum(pnl[i] for i in settled)})
    return out


def price_check(store, run: str, paid: dict[str, float]) -> list[dict]:
    """Average prices and squared errors by group. A positive gain means our price was closer to the result than
    multiplying the legs. The 95% range comes from resampling events, because combos on one game share its result."""
    last = _last_quotes(store, run)
    data = []
    for r in store.rows("rfqs", run):
        q = last.get(r["rfq_id"])
        if q and r["rfq_id"] in paid and r["trade_price_e6"]:
            data.append((r["same_game"], r["first_event"], paid[r["rfq_id"]], q["fair_e6"] / E6,
                         q["independent_e6"] / E6, r["trade_price_e6"] / E6))
    groups = {"All": data, "Same game": [d for d in data if d[0]], "Separate events": [d for d in data if not d[0]]}
    return [_summary(name, rows) for name, rows in groups.items() if rows]


def _summary(name: str, rows: list[tuple]) -> dict:
    paid, ours, plain, traded = (np.array([r[i] for r in rows], dtype=float) for i in (2, 3, 4, 5))
    names = {e: i for i, e in enumerate(sorted({r[1] for r in rows}))}
    where = np.array([names[r[1]] for r in rows])
    gain = (plain - paid) ** 2 - (ours - paid) ** 2
    total, count = np.bincount(where, gain), np.bincount(where)
    picks = np.random.default_rng(7).integers(0, len(names), (1_000, len(names)))
    lo, hi = np.percentile(total[picks].sum(axis=1) / count[picks].sum(axis=1), [2.5, 97.5])
    return {"group": name, "within_1c": float(np.mean(np.abs(ours - traded) <= 0.01)), "combos": len(rows), "events": len(names), "paid": float(paid.mean()),
            "ours": float(ours.mean()), "multiplied": float(plain.mean()), "traded": float(traded.mean()),
            "error_ours": float(((ours - paid) ** 2).mean()), "error_traded": float(((traded - paid) ** 2).mean()),
            "gain": float(gain.mean()), "gain_lo": float(lo), "gain_hi": float(hi)}
