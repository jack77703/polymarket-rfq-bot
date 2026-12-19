"""Turns a fair combo price into a quote, one named and explained step at a time."""

from collections.abc import Callable
from dataclasses import dataclass

from rfqbot.config import Config
from rfqbot.pricing.combo import ComboPrice
from rfqbot.pricing.legs import LegEstimate, RejectReason
from rfqbot.types import E6, Direction, to_e6


@dataclass(frozen=True, slots=True)
class InventoryView:
    usage: float  # highest share of any risk limit already used, 0 to 1
    adds_risk: bool


@dataclass(frozen=True, slots=True)
class Plan:
    """What another strategy wants: its own fair price, or one margin in place of the usual ones."""
    reason: str
    fair: float | None = None
    margin: float | None = None


@dataclass(frozen=True, slots=True)
class Adjustment:
    name: str
    amount_e6: int  # signed change to the price
    reason: str


@dataclass(frozen=True, slots=True)
class Quote:
    independent_e6: int
    fair_e6: int
    quote_e6: int
    adjustments: tuple[Adjustment, ...]  # independent_e6 plus these equals quote_e6 exactly
    edge_per_share_e6: int


def build_quote(
    direction: Direction, price: ComboPrice, ests: dict[str, LegEstimate], inv: InventoryView, cfg: Config,
    plan: Plan | None = None,
) -> Quote | RejectReason:
    """BUY means the requester buys YES from us, so a higher price is in our favor. SELL is the reverse."""
    favor = 1 if direction == "BUY" else -1
    independent, fair = to_e6(price.independent), to_e6(price.fair)
    usage = min(max(inv.usage, 0.0), 1.0)
    steps = [Adjustment(
        "correlation", fair - independent,
        f"The legs are linked: fair value is {price.fair:.4f}, against {price.independent:.4f} if independent."
        if abs(fair - independent) >= 100 else "The legs are from separate events, so the chances simply multiply.",
    )]

    if plan and plan.fair is not None:
        steps.append(Adjustment("recalibration", to_e6(plan.fair) - fair, plan.reason))
        fair = to_e6(plan.fair)

    def widen(name: str, amount: float, reason: str) -> None:
        steps.append(Adjustment(name, favor * to_e6(amount), reason))

    if plan and plan.margin is not None:
        widen("learned_margin", plan.margin, plan.reason)
    else:
        _usual_margins(price, ests, cfg, widen)
    over = max(0.0, (usage - cfg.inventory_start) / (1 - cfg.inventory_start))
    widen("inventory_width", cfg.inventory_width * over,
          f"The tightest risk limit is {usage:.0%} used. Width is added above {cfg.inventory_start:.0%}.")

    skew, why = 0, f"No skew below {cfg.inventory_start:.0%} of the tightest risk limit."
    if usage >= cfg.inventory_start:
        if inv.adds_risk:
            skew, why = to_e6(cfg.skew_adding * usage), "This trade adds to risk we already hold, so it costs more."
        else:
            margin = favor * (independent + sum(s.amount_e6 for s in steps) - fair)
            skew = -min(to_e6(cfg.skew_reducing * usage), max(0, margin - cfg.min_edge_e6))
            why = "This trade lowers our risk, so it gets a better price."
    steps.append(Adjustment("inventory_skew", favor * skew, why))

    exact = independent + sum(s.amount_e6 for s in steps)
    tick = cfg.tick_e6
    quoted = -(-exact // tick) * tick if favor > 0 else exact // tick * tick
    steps.append(Adjustment("rounding", quoted - exact, f"Rounded to the nearest {tick / E6:g} in our favor."))
    if not 0 < quoted < E6:
        return RejectReason.PRICE_OUT_OF_RANGE
    return Quote(independent, fair, quoted, tuple(steps), favor * (quoted - fair))


def _usual_margins(price: ComboPrice, ests: dict[str, LegEstimate], cfg: Config, widen: Callable) -> None:
    widen("base_margin", max(cfg.base_margin_min, cfg.base_margin_scale * price.fair * (1 - price.fair)),
          "Standard margin, largest for combos near 50%.")
    worst = max(price.leg_sensitivity, key=lambda m: m[1], default=("", 0.0))
    sigma = ests[worst[0]].sigma if worst[0] in ests else 0.0
    widen("leg_uncertainty", cfg.uncertainty_weight * sum(m for _, m in price.leg_sensitivity),
          f"Leg prices are uncertain. The most important leg could be off by {sigma:.3f}.")
    doubts = []
    if price.fair_hi - price.fair_lo >= 1e-4:
        doubts.append(f"Fair value runs from {price.fair_lo:.4f} to {price.fair_hi:.4f} across the correlation range.")
    if price.unrelated_events:
        doubts.append(f"Includes {cfg.unrelated_event_charge:g} for each of {price.unrelated_events} extra events we treat "
                      "as unrelated.")
    widen("correlation_uncertainty",
          cfg.uncertainty_weight * (price.fair_hi - price.fair_lo) / 2
          + cfg.unrelated_event_charge * price.unrelated_events,
          " ".join(doubts) or "The links between these legs are certain.")
    legs = len(price.leg_sensitivity)
    widen("leg_count", cfg.extra_leg_charge * max(0, legs - 2), f"{legs} legs, with a charge for each above two.")
