"""Compares ways to price and quote real combo trades, with the same code the strategies use.

Run: uv run python experiments/compare_models.py [--save TRADES.jsonl.gz EVENTS.db:DECISIONS.db ...]

Every model is refitted at each UTC midnight. It sees only trades made, and results known, before that midnight,
and is scored on the trades of the next day. Fills use the strict rule: our price must beat the real trade by 0.1 cents.
"""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rfqbot.cli import PAST_TRADES
from rfqbot.pricing.strategies import (
    ENOUGH,
    RecalibratedFair,
    WinChance,
    beats,
    edges,
    known_before,
    load_trades,
    logit,
    loss_to_informed,
    quoted_trades,
    save_trades,
)
from rfqbot.sources.normalize import NORMALIZERS
from rfqbot.store.decisions import DecisionStore
from rfqbot.store.events import EventStore

DAY = 86_400_000


def ranges(rows: list[dict], values: np.ndarray, mean: bool) -> tuple[float, float]:
    """95% range. Whole events are resampled, because combos on one event win and lose together."""
    names = {e: i for i, e in enumerate(sorted({r["event"] for r in rows}))}
    where = np.array([names[r["event"]] for r in rows])
    total, count = np.bincount(where, values), np.bincount(where)
    picks = np.random.default_rng(7).integers(0, len(names), (4_000, len(names)))
    sums = total[picks].sum(axis=1)
    return tuple(np.percentile(sums / count[picks].sum(axis=1) if mean else sums, [2.5, 97.5]))


def forecasts(train: list[dict], test: list[dict]) -> dict[str, np.ndarray]:
    """The chance that the combo pays, by each method."""
    def table(rows):
        return np.array([[logit(r["fair"]), logit(r["independent"]), *r["x"]] for r in rows], dtype=float)

    won = np.array([r["paid"] for r in train])
    whole = np.isin(won, (0, 1))
    x, y = table(train)[whole], won[whole].astype(int)
    fair = np.array([r["fair"] for r in test])
    out = {"Multiply the legs": np.array([r["independent"] for r in test]), "Our model": fair}
    out["Our model, recalibrated"] = LogisticRegression(alpha=1).fit(x[:, :1], y).predict_proba(table(test)[:, :1])[:, 1]
    out["Logistic regression"] = make_pipeline(StandardScaler(), LogisticRegression(alpha=10)).fit(x, y).predict_proba(table(test))[:, 1]
    trees = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=80, min_samples_leaf=40, random_state=7)
    out["Gradient boosted trees"] = trees.fit(x, y).predict_proba(table(test))[:, 1]
    out["The price that traded"] = np.array([r["traded"] for r in test])
    return out


def pnl(rows: list[dict], margins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dollars made on each trade at the given margin. A margin that is not a number means no quote."""
    gap, side, fair, paid, shares = (np.array([r[k] for r in rows], dtype=float)
                                     for k in ("gap", "side", "fair", "paid", "shares"))
    filled = beats(gap, margins)
    return np.where(filled, shares * (margins - side * (paid - fair)), 0.0), filled


def collect(pairs: list[str]) -> list[dict]:
    rows = {}
    for pair in pairs:
        events, store = (kind(path, *more) for kind, path, more in zip(
            (EventStore, DecisionStore), pair.split(":"), ((NORMALIZERS,), ()), strict=True))
        rows |= {r["id"]: r for r in quoted_trades(events, store, "dune/conservative/1x")}
    return sorted(rows.values(), key=lambda r: r["ms"])


def main(rows: list[dict]) -> None:
    settled = [r for r in rows if r["paid"] is not None]
    print(f"{len(rows)} quoted real trades, {len(settled)} settled, {len({r['event'] for r in settled})} events")

    tested, predicted, chosen = [], defaultdict(list), defaultdict(list)
    for day in range(rows[0]["ms"] // DAY + 1, rows[-1]["ms"] // DAY + 1):
        start = day * DAY
        past, past_settled = known_before(rows, start)
        test = [r for r in settled if start <= r["ms"] < start + DAY]
        if len(past_settled) < ENOUGH or not test:
            continue
        print(f"  day {day - rows[0]['ms'] // DAY}: {len(past_settled)} settled trades to learn from, {len(test)} to test")
        tested += test
        for name, p in forecasts(past_settled, test).items():
            predicted[name].append(p)
        chosen["Bot today"].append(np.array([r["ours"] for r in test]))
        for cents in (0.2, 0.5, 1, 2, 3, 5):
            chosen[f"Fixed {cents} cents"].append(np.array([edges(r["fair"], r["side"], [cents / 100])[0] for r in test]))
        recalibrated = RecalibratedFair()
        recalibrated.fit(past, past_settled)
        # Today's margin added to the corrected fair price, measured from our usual fair price.
        chosen["Bot today, recalibrated fair price"].append(np.array([
            edges(r["fair"], r["side"], [r["side"] * (recalibrated.plan(r["fair"], []).fair - r["fair"]) + r["ours"]])[0]
            for r in test]))
        cost = loss_to_informed(past_settled)
        edge = np.array([edges(r["fair"], r["side"]) for r in test])
        rows_at = np.arange(len(test))
        for name in ("logistic", "trees"):
            p = WinChance(past, name)([r["x"] for r in test])
            chosen[f"Win chance ({name})"].append(edge[rows_at, np.nan_to_num(p * edge, nan=-1).argmax(axis=1)])
            value = np.nan_to_num(p * (edge - cost), nan=-1)
            best = value.argmax(axis=1)
            chosen[f"Win chance ({name}) + informed traders"].append(
                np.where(value.max(axis=1) > 0, edge[rows_at, best], np.nan))

    won = np.array([r["paid"] for r in tested])
    base = np.clip(np.concatenate(predicted["Our model"]), 1e-4, 1 - 1e-4)

    def log_loss(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return -(won * np.log(p) + (1 - won) * np.log(1 - p))

    print(f"\n1. FORECASTS on {len(tested)} later trades, {len({r['event'] for r in tested})} events. Lower error is better.")
    print(f"{'method':<28}{'error':>8}   better than our model by (95% range)")
    for name, parts in predicted.items():
        loss = log_loss(np.concatenate(parts))
        gain = log_loss(base) - loss
        lo, hi = ranges(tested, gain, mean=True)
        print(f"{name:<28}{loss.mean():>8.4f}   {gain.mean():+.4f} ({lo:+.4f} to {hi:+.4f})")

    print("\n2. QUOTING the same trades, strict fills, no inventory limits")
    print(f"{'method':<42}{'fills':>6}{'P&L':>9}   95% range")
    for name, parts in chosen.items():
        money, filled = pnl(tested, np.concatenate(parts))
        lo, hi = ranges(tested, money, mean=False)
        print(f"{name:<42}{int(filled.sum()):>6}{money.sum():>9,.0f}   {lo:,.0f} to {hi:,.0f}")

    print("\n3. WHO IS RIGHT when the trade price differs from ours? (settled trades)")
    gap, side = np.array([r["gap"] for r in settled]), np.array([r["side"] for r in settled])
    moved = side * (np.array([r["paid"] for r in settled]) - np.array([r["fair"] for r in settled]))
    for lo_gap, hi_gap in ((-1, -0.01), (-0.01, 0.01), (0.01, 0.02), (0.02, 0.05), (0.05, 2)):
        pick = (gap >= lo_gap) & (gap < hi_gap)
        some = [r for r, k in zip(settled, pick, strict=True) if k]
        if len(some) > 20:
            lo, hi = ranges(some, moved[pick], mean=True)
            print(f"  maker charged {lo_gap * 100:+.0f} to {hi_gap * 100:+.0f} cents over our fair: {len(some):>5} trades, "
                  f"average gap {gap[pick].mean() * 100:+.1f}c, result went {moved[pick].mean() * 100:+.1f}c ({lo * 100:+.1f} to {hi * 100:+.1f})")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--save"]:
        save_trades(collect(sys.argv[3:]), Path(sys.argv[2]))
    main(load_trades(PAST_TRADES))
