"""Decides whether a draft quote would have won, given the trade that really happened."""

import hashlib
from typing import Literal

from rfqbot.types import Direction

FillMode = Literal["conservative", "middle", "optimistic"]
TICK_E6 = 1_000


def paper_fill(
    direction: Direction, quote_e6: int, shares_e6: int, trade_price_e6: int, trade_size_e6: int,
    mode: FillMode, rfq_id: str, seed: int,
) -> int:
    """Shares filled, or 0. The trade price is the best quote that really competed, so we must beat it."""
    better_by = trade_price_e6 - quote_e6 if direction == "BUY" else quote_e6 - trade_price_e6
    if better_by >= TICK_E6:
        won = True
    elif better_by < 0 or mode == "conservative":
        won = False
    elif mode == "optimistic":
        won = True
    else:
        won = hashlib.sha256(f"{seed}:{rfq_id}".encode()).digest()[0] % 2 == 0
    return min(shares_e6, trade_size_e6) if won else 0
