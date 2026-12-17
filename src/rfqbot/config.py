"""Every tunable value in one place."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    starting_cash_e6: int = 50_000_000_000

    # Leg prices
    max_leg_spread: float = 0.10
    max_book_age_ms: int = 30_000
    max_bar_age_ms: int = 3 * 3_600_000
    sigma_per_second: float = 0.0005
    thin_depth_usd: float = 500
    thin_depth_sigma: float = 0.01
    bar_sigma: float = 0.02

    # Dependence between legs. Estimates are (value, low, high).
    void_probability: float = 0.002
    price_order_tolerance: float = 0.02
    group_sum_tolerance: float = 0.06
    max_legs: int = 12
    max_linked_legs: int = 6  # legs of one game or theme
    rho_same_game: tuple[float, float, float] = (0.2, -0.3, 0.7)
    rho_same_theme: tuple[float, float, float] = (0.3, 0.0, 0.6)
    rho_shrink_games: int = 200
    rho_limit: float = 0.95
    bootstrap_runs: int = 200
    theme_tags: tuple[str, ...] = ("iran", "russia", "ukraine", "china", "venezuela", "cuba", "trump")

    # Soccer score grid
    dixon_coles: tuple[float, float, float] = (-0.05, -0.15, 0.05)
    neutral_goals: tuple[float, float, float] = (2.7, 2.3, 3.2)  # used when the combo has no total
    link_strength_range: tuple[float, float] = (0.85, 1.15)
    max_grid_divergence: float = 0.25  # how far prices may bend the score model before we distrust them

    # Quote construction
    tick_e6: int = 1_000
    min_edge_e6: int = 1_000
    base_margin_min: float = 0.003
    base_margin_scale: float = 0.042
    uncertainty_weight: float = 0.25
    unrelated_event_charge: float = 0.001
    extra_leg_charge: float = 0.001
    inventory_start: float = 0.5
    inventory_width: float = 0.01
    skew_adding: float = 0.01
    skew_reducing: float = 0.005

    # Risk limits, in dollars of possible loss
    limit_rfq: int = 500
    limit_market: int = 1_500
    limit_event: int = 2_500
    limit_theme: int = 5_000
    limit_total: int = 30_000
    limit_expected_shortfall: int = 5_000
    limit_daily_loss: int = 2_500
    reduce_from_usage: float = 0.75
    pending_fill_weight: float = 0.35  # share of pending quotes assumed to fill, in the shortfall limit only
    scenario_draws: int = 10_000
    scenario_tail: float = 0.01
    seed: int = 7

    # RFQ timing and paper fills
    replay_latency_ms: int = 100  # time from receiving an RFQ to having a quote ready
    accept_window_ms: int = 11_000  # 10 s to accept plus 1 s last look
    release_after_ms: int = 16_000  # free the capital 5 s after a quote can no longer be accepted
    expiry_grace_ms: int = 120_000  # extra wait for a late trade report


DEFAULT = Config()
