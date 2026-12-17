"""Every tunable value in one place."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    starting_cash_e6: int = 50_000_000_000

    # Markets sharing one of these tags are treated as one correlated theme. First match wins.
    theme_tags: tuple[str, ...] = ("iran", "russia", "ukraine", "china", "venezuela", "cuba", "trump")


DEFAULT = Config()
