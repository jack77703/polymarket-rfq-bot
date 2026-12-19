"""Paper trades several strategies on the same events. Each has its own engine, its own $50,000 and its own file.

A strategy quotes like the current bot until there are enough settled trades to learn from.
"""

from collections.abc import Callable, Iterable
from functools import cache
from pathlib import Path

from rfqbot.backtest.metrics import compute
from rfqbot.backtest.replay import history_from_events, model_provider
from rfqbot.config import Config
from rfqbot.engine.engine import DAY_MS, Engine
from rfqbot.pricing.strategies import ENOUGH, all_strategies, known_before, quoted_trades
from rfqbot.store.decisions import DecisionStore
from rfqbot.store.events import EventStore
from rfqbot.types import E6


class League:
    def __init__(self, events: EventStore, folder: Path | None, cfg: Config, past_trades: list[dict],
                 past_games: Iterable = (), source: str = "live", sample: Callable | None = None):
        self.events, self.cfg, self.past_trades, self.source = events, cfg, past_trades, source
        self.seq, self.day = 0, None
        self.strategies = all_strategies()
        if folder:
            folder.mkdir(parents=True, exist_ok=True)
        past_games = list(past_games)

        @cache
        def model_at(ms: int):
            return model_provider([*past_games, *history_from_events(events, [source])], cfg)(ms)

        self.stores = {n: DecisionStore(folder / f"{n}.db" if folder else ":memory:") for n in self.strategies}
        self.engines = {n: Engine(cfg, model_at, self.stores[n], run=n, strategy=s, sample=sample)
                        for n, s in self.strategies.items()}

    def step(self) -> int:
        """Handle every event saved since the last call. Returns how many there were."""
        count = 0
        for count, event in enumerate(self.events.stream(after_seq=self.seq, sources=[self.source]), 1):
            if (day := event.recv_ms // DAY_MS) != self.day:
                self.day = day
                self._learn(day * DAY_MS)
            for engine in self.engines.values():
                engine.on_event(event)
            self.seq = event.seq
        for store in self.stores.values():
            store.commit()
        return count

    def _learn(self, midnight: int) -> None:
        rows = {r["id"]: r for r in [*self.past_trades, *quoted_trades(self.events, self.stores["current"], "current")]}
        traded, settled = known_before(list(rows.values()), midnight)
        for strategy in self.strategies.values():
            if strategy and len(settled) >= ENOUGH:
                strategy.fit(traded, settled)

    def finish(self) -> None:
        for engine in self.engines.values():
            if engine.model:
                engine.finish()

    def table(self) -> list[dict]:
        outside, feed = frozenset(self.events.trade_only_ids(self.source)), self.events.feed_totals(self.source)
        out = []
        for name, store in self.stores.items():
            m = compute(store, name, outside_sample=outside, feed=feed)
            out.append({"strategy": name, "trades": m["counts"]["trades"], "quoted": m["counts"]["trades_quoted"],
                        "fills": m["counts"]["filled"], "settled": m["counts"]["settled"], "expected": m["pnl"]["expected"],
                        "realized": m["pnl"]["realized"], "range": m["pnl"]["interval"],
                        "value": self.engines[name].equity_e6() / E6})
        return out
