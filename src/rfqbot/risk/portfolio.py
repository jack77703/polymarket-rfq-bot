"""Cash, open positions and exposure. All amounts are integers in millionths of a dollar."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from rfqbot.market_data.metadata import theme_keys
from rfqbot.types import E6, MarketInfo

Kind = Literal["market", "event", "theme", "total"]


def exposure_keys(infos: list[MarketInfo]) -> set[tuple[Kind, str]]:
    """Everything a combo's possible loss counts toward. Each key is counted once per combo."""
    keys: set[tuple[Kind, str]] = {("total", "total")}
    for info in infos:
        keys |= {("market", info.market_id), ("event", info.event_id)}
        if not info.event_id.startswith("game:"):
            keys |= {("theme", key) for key in theme_keys(info)}
    return keys


@dataclass(frozen=True, slots=True)
class Position:
    rfq_id: str
    side: Literal["YES", "NO"]
    shares_e6: int
    cost_e6: int  # also the most we can lose
    leg_ids: tuple[str, ...]
    fair_e6: int  # fair YES price when opened
    opened_ms: int

    def value_e6(self, yes_price_e6: int) -> int:
        price = yes_price_e6 if self.side == "YES" else E6 - yes_price_e6
        return self.shares_e6 * price // E6


@dataclass(frozen=True, slots=True)
class Settled:
    rfq_id: str
    payout_e6: int
    cost_e6: int

    @property
    def pnl_e6(self) -> int:
        return self.payout_e6 - self.cost_e6


class Portfolio:
    def __init__(self, cash_e6: int):
        self.cash_e6 = cash_e6
        self.realized_e6 = 0
        self.positions: dict[str, Position] = {}
        self.payouts: dict[str, int] = {}  # settled leg ID to payout
        self._keys: dict[str, set] = {}
        self._pending: dict[str, tuple[set, int]] = {}
        self._totals = {"pending": defaultdict(int), "executed": defaultdict(int)}

    @property
    def locked_e6(self) -> int:
        return self._totals["executed"]["total", "total"]

    @property
    def available_e6(self) -> int:
        return self.cash_e6 - self._totals["pending"]["total", "total"]

    def exposure(self, kind: Kind, state: Literal["pending", "executed"]) -> dict[str, int]:
        return {key: x for (k, key), x in self._totals[state].items() if k == kind and x}

    def used_e6(self, key: tuple[Kind, str]) -> int:
        return self._totals["pending"].get(key, 0) + self._totals["executed"].get(key, 0)

    def _add(self, state: str, keys: set, amount: int) -> None:
        for key in keys:
            self._totals[state][key] += amount

    def reserve(self, rfq_id: str, infos: list[MarketInfo], loss_e6: int) -> None:
        """Hold capital for a draft quote as if it will fill. Replaces any earlier hold for the RFQ."""
        self.release(rfq_id)
        keys = exposure_keys(infos)
        self._pending[rfq_id] = keys, loss_e6
        self._add("pending", keys, loss_e6)

    def release(self, rfq_id: str) -> None:
        if held := self._pending.pop(rfq_id, None):
            self._add("pending", held[0], -held[1])

    def fill(self, position: Position, infos: list[MarketInfo]) -> list[Settled]:
        self.release(position.rfq_id)
        self.cash_e6 -= position.cost_e6
        self.positions[position.rfq_id] = position
        self._keys[position.rfq_id] = exposure_keys(infos)
        self._add("executed", self._keys[position.rfq_id], position.cost_e6)
        return self._settle_if_known(position)

    def settle_leg(self, leg_id: str, payout_e6: int) -> list[Settled]:
        self.payouts[leg_id] = payout_e6
        affected = [p for p in self.positions.values() if leg_id in p.leg_ids]
        return [done for p in affected for done in self._settle_if_known(p)]

    def _settle_if_known(self, position: Position) -> list[Settled]:
        """A combo is decided once any leg pays nothing, or once every leg has settled."""
        known = [self.payouts.get(leg) for leg in position.leg_ids]
        if 0 in known:
            yes = 0
        elif None in known:
            return []
        else:
            yes = E6
            for payout in known:
                yes = yes * payout // E6
        done = Settled(position.rfq_id, position.value_e6(yes), position.cost_e6)
        del self.positions[position.rfq_id]
        self._add("executed", self._keys.pop(position.rfq_id), -position.cost_e6)
        self.cash_e6 += done.payout_e6
        self.realized_e6 += done.pnl_e6
        return [done]

    def equity_e6(self, fair_e6: dict[str, int]) -> int:
        """Cash plus open positions, at the given fair YES prices by RFQ ID."""
        return self.cash_e6 + sum(p.value_e6(fair_e6.get(r, p.fair_e6)) for r, p in self.positions.items())
