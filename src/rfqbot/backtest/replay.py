"""Feeds a recorded event log through the same engine that runs live."""

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

from rfqbot.config import Config
from rfqbot.engine.engine import Engine
from rfqbot.engine.fills import FillMode
from rfqbot.pricing.correlation import FittedCorrelation, GameLeg, fit
from rfqbot.pricing.resolved import Resolved, by_game, resolved_legs
from rfqbot.store.decisions import DecisionStore
from rfqbot.store.events import EventStore
from rfqbot.types import E6, LegPrice, LegSettled, MarketInfo


@dataclass(frozen=True, slots=True)
class RunResult:
    run: str
    events: int
    model: FittedCorrelation  # as fitted at the end of the run


def history_from_events(events: EventStore, sources: Iterable[str] | None = None) -> list[GameLeg]:
    """Settled legs with their last price before the game. Each row says when its result became known,
    and the fit ignores rows that were not known yet."""
    infos: dict[str, MarketInfo] = {}
    last: dict[str, LegPrice] = {}
    winners: dict[str, dict[str, float]] = defaultdict(dict)  # game to last price of each team
    results = []
    for e in events.stream(sources=sources):
        if isinstance(e, MarketInfo):
            infos[e.leg_id] = e
        elif isinstance(e, LegPrice):
            info = infos.get(e.leg_id)
            if info is None or info.start_ms is None or e.recv_ms >= info.start_ms:
                continue
            if e.bid_e6 is not None and e.ask_e6 is not None:
                last[e.leg_id] = e
                if info.bet_type == "moneyline" and not info.negated and info.subject != "draw":
                    winners[info.event_id][info.subject] = _mid(e)
        elif isinstance(e, LegSettled) and e.leg_id in last and e.payout_e6 in (0, E6):
            info, price = infos[e.leg_id], last[e.leg_id]
            results.append(Resolved(info, _mid(price), e.payout_e6 == E6, e.recv_ms, info.start_ms - price.recv_ms))
    return [leg for game, rows in by_game(results).items() for leg in resolved_legs(rows, winners[game])]


def _mid(price: LegPrice) -> float:
    return (price.bid_e6 + price.ask_e6) / 2 / E6


def model_provider(history: list[GameLeg], cfg: Config, rho_multiplier: float = 1.0,
                   endpoint: str | None = None) -> Callable[[int], FittedCorrelation]:
    """The correlation model as it could have been fitted at a given moment."""
    def at(ms: int) -> FittedCorrelation:
        model = fit(history, ms, cfg)
        if endpoint:
            model = model.at_endpoint(endpoint)
        return model if rho_multiplier == 1 else model.scale(rho_multiplier)
    return at


def replay(
    events: EventStore, store: DecisionStore, cfg: Config, *, until_ms: int | None = None,
    sources: Iterable[str] | None = None, rho_multiplier: float = 1.0, endpoint: str | None = None,
    fill_mode: FillMode = "conservative", extra_history: Iterable[GameLeg] = (), run: str = "", label: str = "",
) -> RunResult:
    sources = list(sources) if sources is not None else None
    name = run or f"{'+'.join(sources or ['all'])}/{fill_mode}/{endpoint or f'{rho_multiplier:g}x'}"
    history = [*extra_history, *history_from_events(events, sources)]
    engine = Engine(replace(cfg), model_provider(history, cfg, rho_multiplier, endpoint), store, fill_mode,
                    run=name, label=label)
    count = 0
    for count, event in enumerate(events.stream(until_ms=until_ms, sources=sources), 1):
        engine.on_event(event)
    if count:
        engine.finish()
    return RunResult(name, count, engine.model)
