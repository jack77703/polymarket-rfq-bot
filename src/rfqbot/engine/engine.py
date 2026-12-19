"""The quoting engine. Live trading and replay both feed it the same events through on_event.

Time comes only from the events. Nothing here reads a clock, so the same events always give the same result.
"""

import heapq
import json
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np

from rfqbot.config import Config
from rfqbot.engine.fills import FillMode, paper_fill
from rfqbot.market_data.metadata import category
from rfqbot.pricing.combo import ComboPrice, price_combo
from rfqbot.pricing.legs import LegEstimate, RejectReason, estimate_leg
from rfqbot.pricing.quote import InventoryView, Quote, build_quote
from rfqbot.risk.limits import SizeDecision, blocked_by, decide_size, touched_usage
from rfqbot.risk.portfolio import Portfolio, Position, Settled
from rfqbot.risk.scenario import BookScenario
from rfqbot.store.decisions import DecisionStore
from rfqbot.types import E6, Event, FeedGap, LegPrice, LegSettled, MarketInfo, MarketTrade, RfqReceived, to_e6

MARK_MS, HOUR_MS, DAY_MS = 300_000, 3_600_000, 86_400_000
Latency = Callable[[str, int, int], int]  # (RFQ ID, revision, time now) to milliseconds needed


@dataclass(slots=True)
class Draft:
    """A priced and sized quote that has not been stored yet."""
    price: ComboPrice
    quote: Quote
    size: SizeDecision
    probs: dict[str, float]
    siblings: dict[str, float]


@dataclass(slots=True)
class OpenRfq:
    rfq: RfqReceived
    revisions: int = 0
    live: Draft | None = None  # the newest quote
    final: Draft | None = None  # the newest quote that was ready by the deadline. Only this one can fill
    reason: str = "NO_MARKET_DATA"
    was_late: bool = False
    closed: bool = False  # the quote deadline has passed
    market: str | None = None
    expiry_ms: int = 0
    infos: list[MarketInfo] = field(default_factory=list)


class Engine:
    def __init__(
        self, cfg: Config, model_at: Callable[[int], object], store: DecisionStore, mode: FillMode = "conservative",
        run: str = "", label: str = "", sample: Callable | None = None, latency: Latency | None = None,
        strategy=None,
    ):
        """strategy replaces the usual margins or fair price. See pricing/strategies.py."""
        self.strategy = strategy
        if sample is None:
            from rfqbot.pricing.sampling import sample_payouts as sample
        self.cfg, self.model_at, self.store, self.mode, self.sample = cfg, model_at, store, mode, sample
        self.measured = latency is not None
        self.latency = latency or (lambda rfq_id, revision, now: cfg.replay_latency_ms)
        self.portfolio = Portfolio(cfg.starting_cash_e6)
        self.infos: dict[str, MarketInfo] = {}
        self.prices: dict[str, LegPrice] = {}
        self.moneylines: dict[str, set[str]] = defaultdict(set)  # game to its winner-market legs
        self.open: dict[str, OpenRfq] = {}
        self.done: dict[str, OpenRfq] = {}  # expired or unknown, kept in case the trade is reported late
        self.recent: deque[tuple[int, int, str]] = deque()  # (expiry, received, RFQ ID), oldest first
        self.seen: set[tuple[str, str]] = set()
        self.watching: dict[str, set[str]] = defaultdict(set)  # leg or game to open RFQ IDs
        self.held: dict[str, list[MarketInfo]] = {}  # filled RFQ ID to its legs
        self.marks: dict[str, tuple[tuple, int]] = {}  # filled RFQ ID to (inputs, fair YES price)
        self.entry_probs: dict[str, float] = {}
        self.timers: list[tuple[int, int, str, str]] = []
        self.timer_count = 0
        self.now = 0
        self.model = None
        self.scenario: BookScenario | None = None
        self.day_start_equity = cfg.starting_cash_e6
        store.start_run(run or f"engine-{mode}", mode, label, asdict(cfg))

    # Events and timers

    def on_event(self, event: Event) -> None:
        if self.model is None:
            self._start(event.recv_ms)
        self.advance(event.recv_ms)
        match event:
            case RfqReceived():
                self._on_rfq(event)
            case MarketTrade():
                self._on_trade(event)
            case LegPrice():
                self._on_price(event)
            case MarketInfo():
                self._on_info(event)
            case LegSettled():
                self._on_settled(event)
            case FeedGap():
                self._on_gap(event)

    def advance(self, now: int) -> None:
        """Run every timer that is due, in time order, then move the clock."""
        while self.timers and self.timers[0][0] <= now:
            ms, _, kind, rfq_id = heapq.heappop(self.timers)
            self.now = max(self.now, ms)
            getattr(self, f"_timer_{kind}")(rfq_id)
        self.now = max(self.now, now)

    def finish(self) -> None:
        self._mark_book()
        self._snapshot(detail=True)
        self.store.commit()

    def _start(self, ms: int) -> None:
        self.now = ms
        self.model = self.model_at(ms)
        self._rescore()
        self._timer("hour", ms // HOUR_MS * HOUR_MS + HOUR_MS)
        self._timer("mark", ms // MARK_MS * MARK_MS + MARK_MS)
        self._snapshot()

    def _timer_mark(self, _: str) -> None:
        """Keeps the portfolio value current, so the daily loss stop reacts between fills."""
        if self.portfolio.positions:
            self._mark_book()
        self._timer("mark", self.now + MARK_MS)

    def _timer(self, kind: str, ms: int, rfq_id: str = "") -> None:
        self.timer_count += 1
        heapq.heappush(self.timers, (ms, self.timer_count, kind, rfq_id))

    def _timer_hour(self, _: str) -> None:
        new_day = self.now % DAY_MS == 0
        if new_day:
            self.model = self.model_at(self.now)
        self._mark_book()
        if new_day:
            self._rescore()
            self.day_start_equity = self.equity_e6()
        self._snapshot(detail=True)
        self._timer("hour", self.now + HOUR_MS)
        self.store.commit()

    # Market data

    def _on_info(self, info: MarketInfo) -> None:
        self.infos[info.leg_id] = info
        if info.bet_type == "moneyline" and not info.negated and info.event_id.startswith("game:"):
            self.moneylines[info.event_id].add(info.leg_id)
        self._reprice(info)

    def _on_price(self, price: LegPrice) -> None:
        self.prices[price.leg_id] = price
        if info := self.infos.get(price.leg_id):
            self._reprice(info)

    def _reprice(self, info: MarketInfo) -> None:
        names = set(self.watching.get(info.leg_id, ()))
        if info.leg_id in self.moneylines.get(info.event_id, ()):
            names |= self.watching.get(info.event_id, set())
        for rfq_id in sorted(names):
            if rfq_id in self.open:
                self._update_quote(self.open[rfq_id])

    # One RFQ from request to outcome

    def _on_rfq(self, rfq: RfqReceived) -> None:
        if (rfq.source, rfq.rfq_id) in self.seen:
            return
        self.seen.add((rfq.source, rfq.rfq_id))
        item = self.open[rfq.rfq_id] = OpenRfq(rfq)
        self.store.put("rfqs", rfq_id=rfq.rfq_id, source=rfq.source, recv_ms=rfq.recv_ms,
                       deadline_ms=rfq.deadline_ms, direction=rfq.direction, size_e6=rfq.size_e6,
                       legs=len(set(rfq.leg_ids)), near_gap=0)
        self._log(rfq.rfq_id, "RECEIVED")
        for leg in rfq.leg_ids:
            self.watching[leg].add(rfq.rfq_id)
        self._timer("deadline", rfq.deadline_ms, rfq.rfq_id)
        self._timer("quiet", rfq.deadline_ms + self.cfg.accept_window_ms, rfq.rfq_id)
        item.expiry_ms = rfq.deadline_ms + self.cfg.accept_window_ms + self.cfg.expiry_grace_ms
        self._timer("expiry", item.expiry_ms, rfq.rfq_id)
        self.recent.append((item.expiry_ms, rfq.recv_ms, rfq.rfq_id))
        self._update_quote(item)

    def _update_quote(self, item: OpenRfq) -> None:
        """Quote, revise or cancel. Until the deadline a rejected RFQ is retried as prices arrive."""
        rfq = item.rfq
        before = item.live
        if before and (moved := self._largest_move(before, rfq)) is None:
            return
        if before is None and item.closed:
            return
        self.portfolio.release(rfq.rfq_id)  # size it as if our own earlier quote were not there
        result = self._draft(item)
        if isinstance(result, str):
            item.reason = result
            if before:
                self._store_quote(item, None, f"{moved}: {result}")
        else:
            self._store_quote(item, result, moved if before else "first quote")
        if item.final:
            self.portfolio.reserve(rfq.rfq_id, item.infos, item.final.size.loss_e6)

    def _largest_move(self, draft: Draft, rfq: RfqReceived) -> str | None:
        """Describe the biggest leg change since the last quote, or None if it is under one tick."""
        biggest, text = 0.0, None
        for leg in dict.fromkeys(rfq.leg_ids):
            est = estimate_leg(self.prices[leg], self.infos[leg], self.now, self.cfg)
            old, name = draft.probs[leg], self.infos[leg].question
            if isinstance(est, RejectReason):
                return f"{name} can no longer be priced"
            change = abs(est.prob - old)
            if change >= self.cfg.tick_e6 / E6 and change > biggest:
                biggest, text = change, f"{name} moved from {old:.3f} to {est.prob:.3f}"
        return text

    def _draft(self, item: OpenRfq) -> Draft | str:
        rfq, cfg = item.rfq, self.cfg
        legs = list(dict.fromkeys(rfq.leg_ids))
        if any(x not in self.infos for x in legs):
            return "NO_MARKET_DATA"
        infos = item.infos = [self.infos[x] for x in legs]
        for info in infos:
            if info.event_id.startswith("game:"):
                self.watching[info.event_id].add(rfq.rfq_id)
        if any(x in self.portfolio.payouts for x in legs):
            return "ALREADY_SETTLED"
        if any(x not in self.prices for x in legs):
            return "NO_MARKET_DATA"
        ests = {}
        for info in infos:
            est = estimate_leg(self.prices[info.leg_id], info, self.now, cfg)
            if isinstance(est, RejectReason):
                return str(est)
            ests[info.leg_id] = est
        siblings = self._siblings(infos)
        price = price_combo(infos, ests, self.model, cfg, siblings)
        if isinstance(price, RejectReason):
            return str(price)

        plan = None
        if self.strategy:
            from rfqbot.pricing.strategies import features

            kinds, games = {category(i) for i in infos}, [i.event_id for i in infos]
            dollars = rfq.size_e6 / E6 * (price.fair if rfq.size_unit == "shares" else 1)
            plan = self.strategy.plan(price.fair, features(
                price.fair, price.independent, price.fair_lo, price.fair_hi, len(legs), len(set(games)) < len(games),
                1 if rfq.direction == "BUY" else -1, dollars, kinds.pop() if len(kinds) == 1 else "mixed"))
            if isinstance(plan, RejectReason):
                return str(plan)

        side = "NO" if rfq.direction == "BUY" else "YES"
        yes_cost = round(price.fair * E6)
        trial = Position(rfq.rfq_id, side, 100 * E6, 100 * (E6 - yes_cost if side == "NO" else yes_cost),
                         tuple(legs), yes_cost, self.now)
        es = self.scenario.es_e6
        usage = touched_usage(infos, self.portfolio, es, cfg)
        quote = build_quote(rfq.direction, price, ests, InventoryView(usage, not self.scenario.lowers_risk(trial)), cfg, plan)
        if isinstance(quote, RejectReason):
            return str(quote)
        # A request can be sized in dollars or shares. Limits expect dollars for BUY and shares for SELL.
        requested = rfq.size_e6
        if rfq.direction == "BUY" and rfq.size_unit == "shares":
            requested = requested * quote.quote_e6 // E6
        elif rfq.direction == "SELL" and rfq.size_unit == "notional":
            requested = requested * E6 // quote.quote_e6
        size = decide_size(rfq.direction, quote.quote_e6, requested, infos, self.portfolio, es,
                           self.day_start_equity - self.equity_e6(), cfg)
        if size.response == "REJECT":
            return size.binding_limit.upper() if size.binding_limit == "request_too_small" else (
                f"LIMIT_{size.binding_limit.upper()}")
        return Draft(price, quote, size, {k: e.prob for k, e in ests.items()},
                     {i.leg_id: p for i, p in siblings})

    def _siblings(self, infos: list[MarketInfo]) -> list[tuple[MarketInfo, float]]:
        """Winner-market prices for every game in the combo. They say who the favorite is."""
        out = []
        for event_id in dict.fromkeys(i.event_id for i in infos):
            for leg in sorted(self.moneylines.get(event_id, ())):
                if leg in self.prices:
                    est = estimate_leg(self.prices[leg], self.infos[leg], self.now, self.cfg)
                    if isinstance(est, LegEstimate):
                        out.append((self.infos[leg], est.prob))
        return out

    def _store_quote(self, item: OpenRfq, draft: Draft | None, why: str) -> None:
        rfq_id, now = item.rfq.rfq_id, self.now
        item.revisions += 1
        needed = self.latency(rfq_id, item.revisions, now)
        if self.measured:
            self.store.save_latency(rfq_id, item.revisions, needed)
        ready = now + needed
        in_time = ready <= item.rfq.deadline_ms
        row = {"rfq_id": rfq_id, "revision": item.revisions, "action": "QUOTE" if draft else "CANCEL", "made_ms": now,
                   "ready_ms": ready, "in_time": int(in_time), "why": why}
        if draft:
            p, q, s = draft.price, draft.quote, draft.size
            row |= {
                "independent_e6": q.independent_e6, "fair_e6": q.fair_e6, "fair_lo_e6": round(p.fair_lo * E6),
                "fair_hi_e6": round(p.fair_hi * E6), "quote_e6": q.quote_e6, "shares_e6": s.shares_e6, "loss_e6": s.loss_e6,
                "expected_edge_e6": q.edge_per_share_e6 * s.shares_e6 // E6, "usage": round(s.usage, 6),
                "response": s.response, "binding_limit": s.binding_limit,
                "adjustments": json.dumps([asdict(a) for a in q.adjustments]), "leg_probs": json.dumps(draft.probs), "sibling_probs": json.dumps(draft.siblings)}
        self.store.put("quotes", **row)
        item.live = draft
        if in_time:
            item.final = draft
        elif item.final is None and draft:
            item.was_late = True
        state = "CANCELLED" if draft is None else "REVISED" if item.revisions > 1 else (
            "QUOTED" if in_time else "LATE")
        self._log(rfq_id, state, why if in_time else f"{why} (ready after the deadline)")

    def _timer_deadline(self, rfq_id: str) -> None:
        if (item := self.open.get(rfq_id)) and not item.closed:
            self._close_quoting(item)

    def _close_quoting(self, item: OpenRfq) -> None:
        """The decision is now final."""
        item.closed = True
        if item.final:
            decision, reason = "QUOTED", None
        elif item.was_late:
            decision, reason = "LATE", "LATE"
        elif item.revisions:
            decision, reason = "CANCELLED", item.reason
        else:
            decision, reason = "REJECTED", item.reason
            self._log(item.rfq.rfq_id, "REJECTED", reason)
        known = [self.infos[x] for x in dict.fromkeys(item.rfq.leg_ids) if x in self.infos]
        games = [i.event_id for i in known]
        kinds = {category(i) for i in known}
        self.store.update_rfq(
            item.rfq.rfq_id, decision=decision, reason=reason, games=len(set(games)),
            same_game=int(len(set(games)) < len(games)),
            category=kinds.pop() if len(kinds) == 1 else "mixed" if kinds else "unknown",
            bet_types=",".join(sorted({i.bet_type or "other" for i in known})),
            first_event=min(games, default=""))

    def _timer_quiet(self, rfq_id: str) -> None:
        """Nobody can still act on our quote, so stop revising it."""
        if item := self.open.get(rfq_id):
            self._stop_watching(item)

    def _stop_watching(self, item: OpenRfq) -> None:
        for key in (*item.rfq.leg_ids, *(i.event_id for i in item.infos)):
            self.watching[key].discard(item.rfq.rfq_id)
            if not self.watching[key]:
                del self.watching[key]

    def _timer_expiry(self, rfq_id: str) -> None:
        if item := self.open.get(rfq_id):
            self._end(item, "EXPIRED", "no trade was reported")

    def _end(self, item: OpenRfq, market: str, detail: str) -> None:
        rfq_id = item.rfq.rfq_id
        if not item.closed:
            self._close_quoting(item)
        item.market = market
        self.portfolio.release(rfq_id)
        self._stop_watching(item)
        self.open.pop(rfq_id, None)
        if market != "EXECUTED":
            self.done[rfq_id] = item
        self.store.update_rfq(rfq_id, market=market)
        self._log(rfq_id, market, detail)

    def _on_gap(self, gap: FeedGap) -> None:
        """While disconnected we could not see trades, so those RFQs have no known outcome."""
        end = self.now if gap.end_ms is None else gap.end_ms
        for item in list(self.open.values()):
            if item.rfq.recv_ms <= end:
                self._end(item, "UNKNOWN", "the feed was disconnected")
        while self.recent and self.recent[0][0] <= gap.start_ms:
            self.recent.popleft()
        for _, received, rfq_id in self.recent:
            if received > end:
                continue
            self.store.update_rfq(rfq_id, near_gap=1)
            item = self.done.get(rfq_id)
            if item and item.market == "EXPIRED":  # its timer ran while we could not see trades
                item.market = "UNKNOWN"
                self.store.update_rfq(rfq_id, market="UNKNOWN")
                self._log(rfq_id, "UNKNOWN", "the feed was disconnected before it expired")

    def _on_trade(self, trade: MarketTrade) -> None:
        item = self.open.get(trade.rfq_id) or self.done.pop(trade.rfq_id, None)
        if item is None:
            return
        reserved = item.market is None  # capital is released once an RFQ expires or its outcome is unknown
        late = "" if reserved else " (reported late)"
        self._end(item, "EXECUTED", f"traded at {trade.price_e6 / E6:.3f}{late}")
        self.store.update_rfq(trade.rfq_id, trade_price_e6=trade.price_e6, trade_size_e6=trade.size_e6)
        if item.final is None:
            return
        quote, size = item.final.quote, item.final.size
        shares = paper_fill(trade.direction, quote.quote_e6, size.shares_e6, trade.price_e6, trade.size_e6,
                            self.mode, trade.rfq_id, self.cfg.seed)
        if shares:
            self._fill(item, shares, reserved)

    def _fill(self, item: OpenRfq, shares: int, reserved: bool) -> None:
        rfq, quote = item.rfq, item.final.quote
        side = "NO" if rfq.direction == "BUY" else "YES"
        price = E6 - quote.quote_e6 if side == "NO" else quote.quote_e6
        position = Position(rfq.rfq_id, side, shares, -(-shares * price // E6), tuple(i.leg_id for i in item.infos),
                            to_e6(item.final.price.fair), self.now)  # every strategy is valued by the same model
        if not reserved and (limit := blocked_by(position.cost_e6, item.infos, self.portfolio, self.scenario.es_e6, self.cfg)):
            self._log(rfq.rfq_id, "NOT_FILLED", f"reported too late to fit the {limit} limit")
            return
        self.store.put("fills", rfq_id=rfq.rfq_id, ms=self.now, side=side, shares_e6=shares, price_e6=price,
                       cost_e6=position.cost_e6, expected_pnl_e6=quote.edge_per_share_e6 * shares // E6)
        self._log(rfq.rfq_id, "FILLED", f"{shares / E6:.2f} {side} shares at {price / E6:.3f}")
        self.held[rfq.rfq_id] = item.infos
        for leg, prob in item.final.probs.items():
            self.entry_probs.setdefault(leg, prob)
        self._store_settled(self.portfolio.fill(position, item.infos))
        self._rescore()
        self._snapshot()

    def _on_settled(self, event: LegSettled) -> None:
        affected = any(event.leg_id in p.leg_ids for p in self.portfolio.positions.values())
        self._store_settled(self.portfolio.settle_leg(event.leg_id, event.payout_e6))
        if affected:
            self._mark_book()
            self._rescore()
            self._snapshot()

    def _store_settled(self, settled: list[Settled]) -> None:
        for s in settled:
            self.held.pop(s.rfq_id, None)
            self.marks.pop(s.rfq_id, None)
            self.store.put("settlements", rfq_id=s.rfq_id, ms=self.now, payout_e6=s.payout_e6, pnl_e6=s.pnl_e6)
            self._log(s.rfq_id, "SETTLED", f"profit {s.pnl_e6 / E6:.2f}")

    # The book as a whole

    def equity_e6(self) -> int:
        return self.portfolio.equity_e6({k: value for k, (_, value) in self.marks.items()})

    def _mid(self, leg: str) -> float:
        """Last known chance of a leg. Positions are valued even when the book is too old to quote from."""
        p = self.prices.get(leg)
        if p and p.bid_e6 is not None and p.ask_e6 is not None:
            return min(max((p.bid_e6 + p.ask_e6) / 2 / E6, 0.001), 0.999)
        return self.entry_probs.get(leg, 0.5)

    def _mark_book(self) -> None:
        """Revalue open positions whose inputs have changed."""
        for rfq_id in self.portfolio.positions:
            infos = self.held[rfq_id]
            known = [self.portfolio.payouts[i.leg_id] / E6 for i in infos if i.leg_id in self.portfolio.payouts]
            left = [i for i in infos if i.leg_id not in self.portfolio.payouts]
            inputs = (*known, *(round(self._mid(i.leg_id), 3) for i in left))
            if rfq_id in self.marks and self.marks[rfq_id][0] == inputs:
                continue
            ests = {i.leg_id: LegEstimate(i.leg_id, self._mid(i.leg_id), 0.0) for i in left}
            siblings = [(self.infos[x], self._mid(x)) for e in dict.fromkeys(i.event_id for i in left)
                        for x in sorted(self.moneylines.get(e, ()))
                        if x in self.prices and x not in self.portfolio.payouts]
            price = price_combo(left, ests, self.model, self.cfg, siblings)
            if isinstance(price, ComboPrice):
                self.marks[rfq_id] = inputs, round(price.fair * float(np.prod(known)) * E6)

    def _rescore(self) -> None:
        """Re-run the whole-book simulation. Called only after fills, settlements and daily refits."""
        infos = {i.leg_id: i for held in self.held.values() for i in held}

        def sample(legs: list[str], n: int, seed: int) -> np.ndarray:
            out = np.ones((n, len(legs)))
            left = [x for x in legs if x not in self.portfolio.payouts]
            for i, leg in enumerate(legs):
                if leg in self.portfolio.payouts:
                    out[:, i] = self.portfolio.payouts[leg] / E6
            if left:
                chosen = [infos[x] for x in left]
                siblings = [(self.infos[x], self._mid(x)) for e in dict.fromkeys(i.event_id for i in chosen)
                            for x in sorted(self.moneylines.get(e, ())) if x in self.prices]
                out[:, [legs.index(x) for x in left]] = self.sample(
                    chosen, {x: self._mid(x) for x in left}, self.model, n, seed, siblings)
            return out

        self.scenario = BookScenario(list(self.portfolio.positions.values()), sample, self.cfg)

    def _snapshot(self, detail: bool = False) -> None:
        p = self.portfolio
        pending = p.exposure("total", "pending").get("total", 0)
        self.store.put("snapshots", ms=self.now, cash_e6=p.cash_e6, locked_e6=p.locked_e6, pending_e6=pending,
                       equity_e6=self.equity_e6(), realized_e6=p.realized_e6, es_e6=self.scenario.es_e6,
                       es_independent_e6=self.scenario.es_independent_e6,
                       positions=len(p.positions))
        if detail:
            for kind in ("market", "event", "theme"):
                waiting, executed = p.exposure(kind, "pending"), p.exposure(kind, "executed")
                for key in sorted(waiting.keys() | executed.keys()):
                    self.store.put("exposures", ms=self.now, kind=kind, key=key,
                                   pending_e6=waiting.get(key, 0), executed_e6=executed.get(key, 0))

    def _log(self, rfq_id: str, state: str, detail: str = "") -> None:
        self.store.put("lifecycle", rfq_id=rfq_id, ms=self.now, state=state, detail=detail)
