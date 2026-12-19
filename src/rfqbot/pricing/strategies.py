"""Other ways to choose a price or a margin. They are learned from real trades the bot quoted on.

Each learner is refitted at UTC midnight on trades made, and results known, before that midnight.
"""

import gzip
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rfqbot.backtest.real_trades import resolved_combos
from rfqbot.pricing.legs import RejectReason
from rfqbot.pricing.quote import Plan
from rfqbot.store.decisions import DecisionStore
from rfqbot.store.events import EventStore
from rfqbot.types import E6

TICK = 0.001  # a fill must beat the real trade by this much
MARGINS = np.array([0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10])
SPORTS = ("soccer", "nfl", "nba", "cfb", "nhl", "mixed")
CAUTION = 200  # how many settled fills it takes to trust our own average as much as the real maker's price
ENOUGH = 200  # settled trades needed before anything is learned
NEVER = 2**62


def edges(fair: float, side: int, margins: np.ndarray = MARGINS) -> np.ndarray:
    """What each margin really earns once the quote is rounded to a whole tick, as build_quote does.

    Not a number where the quote would not be between 0 and 1.
    """
    exact = round(fair * E6) + side * np.round(np.asarray(margins, dtype=float) * E6)
    tick = round(TICK * E6)
    quote = side * np.ceil(side * exact / tick) * tick
    return np.where((quote > 0) & (quote < E6), side * (quote / E6 - fair), np.nan)


def beats(gap, edge):
    """Would a quote with this edge have beaten the real trade? False where there is no quote."""
    return np.asarray(gap) - edge >= TICK - 1e-9


def features(fair: float, independent: float, fair_lo: float, fair_hi: float, legs: int, same_game: bool, side: int,
             dollars: float, category: str) -> list[float]:
    """Everything here is known when the request arrives. side is +1 when the requester buys YES from us."""
    return [fair, fair * (1 - fair), independent - fair, legs, int(same_game), side,
            float(np.log(max(dollars, 0.01))), fair_hi - fair_lo, *(int(category == s) for s in SPORTS)]


def quoted_trades(events: EventStore, store: DecisionStore, run: str) -> list[dict]:
    """Every real trade the run quoted: what was known then, the trade, and what the combo finally paid."""
    quotes = {q["rfq_id"]: q for q in store.rows("quotes", run) if q["action"] == "QUOTE" and q["in_time"]}
    rfqs = [r for r in store.rows("rfqs", run)
            if r["decision"] == "QUOTED" and r["trade_price_e6"] and r["rfq_id"] in quotes]
    wanted = {r["rfq_id"] for r in rfqs}
    legs: dict[str, list[str]] = defaultdict(list)
    for rfq_id, leg in events.db.execute("SELECT rfq_id, leg_id FROM rfq_legs"):
        if rfq_id in wanted:
            legs[rfq_id].append(leg)
    paid, known = {}, {}
    for leg, payout, ms in events.db.execute("SELECT leg_id, payout_e6, recv_ms FROM settlements"):
        paid[leg], known[leg] = payout, ms
    results = resolved_combos(legs, paid)
    units = dict(events.db.execute("SELECT rfq_id, size_unit FROM rfqs"))
    traded_ms = dict(events.db.execute("SELECT rfq_id, recv_ms FROM market_trades"))
    out = []
    for r in rfqs:
        q, side = quotes[r["rfq_id"]], 1 if r["direction"] == "BUY" else -1
        fair, traded = q["fair_e6"] / E6, r["trade_price_e6"] / E6
        out.append({
            "id": r["rfq_id"], "ms": r["recv_ms"], "traded_ms": traded_ms.get(r["rfq_id"], NEVER), "event": r["first_event"],
            "side": side, "fair": fair, "independent": q["independent_e6"] / E6, "traded": traded,
            "gap": side * (traded - fair), "ours": side * (q["quote_e6"] / E6 - fair),
            "shares": min(q["shares_e6"], r["trade_size_e6"]) / E6, "paid": results.get(r["rfq_id"]),
            "known": max((known.get(x, NEVER) for x in legs[r["rfq_id"]]), default=NEVER),
            "x": features(fair, q["independent_e6"] / E6, q["fair_lo_e6"] / E6, q["fair_hi_e6"] / E6, r["legs"],
                          r["same_game"], side, r["size_e6"] / E6 * (fair if units[r["rfq_id"]] == "shares" else 1),
                          r["category"])})
    return out


def save_trades(rows: list[dict], path: Path) -> None:
    with gzip.open(path, "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def load_trades(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def known_before(rows: list[dict], ms: int) -> tuple[list[dict], list[dict]]:
    """(trades reported, trades whose result was known) before this moment."""
    traded = [r for r in rows if r["traded_ms"] < ms]
    return traded, [r for r in traded if r["paid"] is not None and r["known"] < ms]


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


class WinChance:
    """The chance that each of our possible margins beats the real trade."""

    def __init__(self, trades: list[dict], kind: str):
        x = self._table([r["x"] for r in trades])
        y = np.concatenate([beats(r["gap"], edges(r["fair"], r["side"])) for r in trades]).astype(int)
        if kind == "logistic":
            self.model = make_pipeline(StandardScaler(), LogisticRegression(alpha=10, max_iter=500))
        else:
            self.model = HistGradientBoostingClassifier(
                max_depth=4, learning_rate=0.05, max_iter=120, min_samples_leaf=200,
                monotonic_cst=[-1, -1] + [0] * len(trades[0]["x"]), random_state=7)
        self.model.fit(x, y)

    @staticmethod
    def _table(xs: Sequence[list[float]]) -> np.ndarray:
        rows = []
        for x in xs:
            edge = edges(x[0], x[5])
            rows += [[e, np.log(e), *x] for e in np.where(np.isnan(edge), MARGINS, edge)]
        return np.array(rows, dtype=float)

    def __call__(self, xs: Sequence[list[float]]) -> np.ndarray:
        return self.model.predict_proba(self._table(xs))[:, 1].reshape(len(xs), -1)


def loss_to_informed(settled: list[dict]) -> np.ndarray:
    """For each margin: how far results went against our fair price, on average, when that margin would have won.

    With few fills, the average is pulled toward the cautious guess that the real maker's price was right.
    """
    out = []
    for i, m in enumerate(MARGINS):
        won = [r for r in settled if beats(r["gap"], edges(r["fair"], r["side"])[i])]
        actual = sum(r["side"] * (r["paid"] - r["fair"]) for r in won)
        cautious = float(np.mean([r["gap"] for r in won])) if won else m
        out.append((actual + CAUTION * cautious) / (len(won) + CAUTION))
    return np.array(out)


@dataclass
class LearnedMargin:
    """Quotes the margin with the highest chance of winning times profit."""
    kind: str  # logistic or trees
    careful: bool = False  # also subtract what better informed traders are expected to cost us
    chance: WinChance | None = None
    cost: np.ndarray | None = None

    def fit(self, traded: list[dict], settled: list[dict]) -> None:
        self.chance = WinChance(traded, self.kind)
        self.cost = loss_to_informed(settled) if self.careful else np.zeros(len(MARGINS))

    def plan(self, fair: float, x: list[float]) -> Plan | RejectReason | None:
        if self.chance is None:
            return None
        edge = edges(fair, x[5])
        if np.isnan(edge).all():
            return RejectReason.PRICE_OUT_OF_RANGE
        chance = self.chance([x])[0]
        value = np.nan_to_num(chance * (edge - self.cost), nan=-1.0)
        best = int(value.argmax())
        if value[best] <= 0:
            return RejectReason.NO_EDGE
        cost = f", less {self.cost[best] * 100:.1f} cents expected to be lost to better informed traders" if self.careful else ""
        return Plan(margin=float(MARGINS[best]), reason=(
            f"A {MARGINS[best] * 100:.2g} cent margin has the best expected profit: {chance[best]:.0%} chance of winning{cost}."))


@dataclass
class RecalibratedFair:
    """Keeps today's margins but corrects our fair price by how similar prices turned out in the past."""
    model: LogisticRegression | None = None

    def fit(self, traded: list[dict], settled: list[dict]) -> None:
        whole = [r for r in settled if r["paid"] in (0, 1)]
        x = logit(np.array([[r["fair"]] for r in whole]))
        self.model = LogisticRegression(alpha=1).fit(x, np.array([int(r["paid"]) for r in whole]))

    def plan(self, fair: float, x: list[float]) -> Plan | None:
        if self.model is None:
            return None
        new = float(self.model.predict_proba(logit(np.array([[fair]])))[0, 1])
        return Plan(fair=new, reason=f"Past combos priced near {fair:.3f} paid about {new:.3f} on average.")


Strategy = LearnedMargin | RecalibratedFair


def all_strategies() -> dict[str, Strategy | None]:
    return {
        "current": None, "recalibrated": RecalibratedFair(), "win_logistic": LearnedMargin("logistic"),
        "win_trees": LearnedMargin("trees"), "careful": LearnedMargin("logistic", careful=True),
    }
