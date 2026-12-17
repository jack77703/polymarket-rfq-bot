"""Every tunable value in one place."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    starting_cash_e6: int = 50_000_000_000


DEFAULT = Config()
