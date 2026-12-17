"""Simulates the whole book at once, so linked positions are seen to lose together."""

from collections.abc import Callable

import numpy as np

from rfqbot.config import Config
from rfqbot.risk.portfolio import Position
from rfqbot.types import E6

Sampler = Callable[[list[str], int, int], np.ndarray]  # (leg IDs, draws, seed) to a draws x legs 0/1 array


class BookScenario:
    """P&L of every open position across the same simulated outcomes, in dollars."""

    def __init__(self, positions: list[Position], sample: Sampler, cfg: Config):
        self.cfg = cfg
        legs = sorted({leg for p in positions for leg in p.leg_ids})
        self.column = {leg: i for i, leg in enumerate(legs)}
        self.outcomes = sample(legs, cfg.scenario_draws, cfg.seed) if legs else np.zeros((cfg.scenario_draws, 0))
        self.pnl = np.zeros(cfg.scenario_draws)
        for p in positions:
            self.pnl += self._pnl(p)
        self.es_e6 = self._shortfall(self.pnl)
        # The same legs with every link removed: each leg's outcomes are shuffled on their own.
        rng = np.random.default_rng(cfg.seed)
        loose = rng.permuted(self.outcomes, axis=0)
        self.es_independent_e6 = self._shortfall(sum((self._pnl(p, loose) for p in positions), np.zeros(cfg.scenario_draws)))

    def _pnl(self, p: Position, outcomes: np.ndarray | None = None) -> np.ndarray:
        yes = (self.outcomes if outcomes is None else outcomes)[:, [self.column[leg] for leg in p.leg_ids]].prod(axis=1)
        return (p.shares_e6 * (yes if p.side == "YES" else 1 - yes) - p.cost_e6) / E6

    def _shortfall(self, pnl: np.ndarray) -> int:
        """Average loss over the worst outcomes, never below zero."""
        count = max(1, int(len(pnl) * self.cfg.scenario_tail))
        return max(0, round(-float(np.partition(pnl, count - 1)[:count].mean()) * E6))

    def lowers_risk(self, p: Position) -> bool:
        """Only true when we can see the offset. Legs we do not hold are assumed to add risk."""
        if not all(leg in self.column for leg in p.leg_ids):
            return False
        return self._shortfall(self.pnl + self._pnl(p)) < self.es_e6
