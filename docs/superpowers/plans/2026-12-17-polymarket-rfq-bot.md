# Polymarket Combo RFQ Paper-Trading Bot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A paper market maker for Polymarket combos that records RFQs, prices them with correlation, manages $50k of simulated risk, and reports its performance through replay.

**Architecture:** An always-on recorder writes an append-only event log (`events.db`). A deterministic engine reads that log, live or replayed, and writes decisions (`decisions.db`). The report reads both.

**Tech Stack:** Python 3.13 via `uv`, `asyncio`, `websockets`, `httpx`, SQLite (WAL), NumPy, SciPy, matplotlib, `pytest`, `pytest-asyncio`, `ruff`.

**Spec:** `docs/superpowers/specs/2026-12-17-polymarket-rfq-bot-design.md`

## Global Constraints

- The RFQ socket may send only the `auth` message and control frames. No quotes, orders or confirmations, ever.
- Prices, sizes and dollars are stored as integers in millionths (`_e6`). Times are integer Unix milliseconds (`_ms`).
- Engine, pricing and risk code never read the system clock or use unseeded randomness.
- The recorder alone writes `events.db`. The engine alone writes `decisions.db`.
- Every record carries `source`: `live`, `mock`, `dune` or `generated`. Headline numbers never mix sources.
- Code, comments and output are in English. No em dashes in written documents.
- Credentials live only in `.env`, which is git-ignored, and never appear in logs or the database.
- Commit at the end of each task with the message shown.

## Review Focus

1. **The Mac sleeps or the feed goes silent:** record a gap and mark open RFQs `UNKNOWN`, do not call them expired (Task 2, Task 11).
2. **The same RFQ is sent again after a reconnect:** count and quote it once (Task 3, Task 11).
3. **A trade arrives for an RFQ we never saw:** store it, create no fill and leave the rates unchanged (Task 11).
4. **A longshot combo:** $100 at 1 cent is 10,000 shares. Cap it by risk. Reject a SELL whose quote rounds down to zero (Task 9, Task 10).
5. **No fills or no settlements yet:** the report still renders and shows "n/a", not a crash or a misleading 0% (Task 14, Task 15).

## File Structure

```
src/rfqbot/
  types.py            event and domain dataclasses, e6 helpers
  config.py           every limit, margin and threshold
  recorder.py         runs all sources, sole writer of events.db
  cli.py              record, run, replay, report, demo, check-live, setup-credentials
  store/              events.py, decisions.py
  sources/            rfq_ws.py, normalize.py, mock_server.py, dune.py, generator.py
  market_data/        metadata.py, books.py, settlements.py, history.py
  pricing/            legs.py, latent.py, correlation.py, combo.py, quote.py
  risk/               portfolio.py, limits.py, scenario.py
  engine/             engine.py, fills.py
  backtest/           replay.py, metrics.py, sensitivity.py, report.py
tests/                mirrors src/rfqbot/
```

---

### Task 1: Project, types and event store

**Files:** Create `pyproject.toml`, `.gitignore`, `.env.example`, `src/rfqbot/types.py`, `src/rfqbot/config.py`, `src/rfqbot/store/events.py`; Test `tests/store/test_events.py`

**Interfaces, produces:**
- Frozen dataclasses, all with `seq: int`, `recv_ms: int`, `source: str`:
  `RfqReceived(rfq_id, condition_id, leg_ids: tuple[str, ...], direction: Literal["BUY","SELL"], size_unit: Literal["notional","shares"], size_e6, deadline_ms)`,
  `MarketTrade(rfq_id, condition_id, leg_ids, direction, price_e6, size_e6, executed_ms)`,
  `LegPrice(leg_id, bid_e6, ask_e6, bid_depth_e6, ask_depth_e6, confirmed_ms, kind: Literal["book","bar"])`,
  `MarketInfo(leg_id, market_id, event_id, outcome, question, sport, bet_type, line, tags, start_ms, exclusive_event: bool, status)`,
  `LegSettled(leg_id, payout_e6)`, `FeedGap(start_ms, end_ms)`
- `Event` = union of the above
- `EventStore(path)`: `append_raw(source, kind, payload: str, recv_ms, conn_id) -> int`, `add(event) -> None`, `stream(after_seq=0, until_ms=None, sources=None) -> Iterator[Event]`, `rebuild_normalized() -> None`
- `Config`, a frozen dataclass holding the values named in later tasks

- [ ] **Step 1:** Run `git init`, then `uv init --package --python 3.13` and add the dependencies. `.gitignore` covers `.env`, `*.db*`, `data/`, `.venv/`.
- [ ] **Step 2: Write failing tests**
```python
def test_raw_payload_round_trips_byte_for_byte(store): ...   # stored == '{"b":1, "a":2}'
def test_raw_messages_are_append_only(store):                 # UPDATE and DELETE raise sqlite3.IntegrityError (triggers)
def test_stream_is_ordered_by_recv_ms_then_seq(store): ...
def test_stream_until_ms_excludes_later_events(store): ...
def test_rebuild_normalized_reproduces_identical_events(store): ...
```
- [ ] **Step 3:** Run `uv run pytest tests/store -v`. Expected: FAIL on import.
- [ ] **Step 4:** Implement with the table names in spec 5.1. Enforce append-only with SQLite triggers. `rebuild_normalized` uses the normalizer registry that Task 3 fills, and the Task 1 test registers a stub.
- [ ] **Step 5:** Run the tests. Expected: PASS. Commit `feat: event types and append-only event store`.

### Task 2: RFQ listener and mock server

**Files:** Create `sources/rfq_ws.py`, `sources/mock_server.py`; Test `tests/sources/test_rfq_ws.py`

**Interfaces, produces:**
- `RfqFeed(url, creds: Credentials, on_message: Callable[[str, int, str], None], on_gap: Callable[[int, int], None], clock=...)` with `async run()`
- `Credentials(api_key, secret, passphrase, signer_address, maker_address, signature_type)`, whose `repr` shows no secrets
- `AuthFailed`, `ForbiddenOutbound` exceptions
- `MockRfqServer(script: list[MockStep])`, steps: `send`, `drop`, `silence`, `refuse_auth`, `garbage`

- [ ] **Step 1: Write failing tests**
```python
async def test_auth_is_first_message_and_matches_schema(): ...
async def test_any_outbound_type_except_auth_raises_forbidden(): ...  # RFQ_QUOTE, RFQ_QUOTE_CANCEL, RFQ_CONFIRMATION_RESPONSE
async def test_reconnects_and_reauthenticates_after_drop(): ...
async def test_drop_reports_one_gap_with_start_and_end(): ...
async def test_silence_over_90s_counts_as_a_gap(): ...               # fake clock; gap starts at the last message or ping
async def test_auth_refused_raises_and_does_not_retry(): ...
async def test_garbage_message_is_passed_on_raw_and_feed_continues(): ...
def test_backoff_grows_from_1s_and_is_capped_at_60s(): ...
def test_credentials_repr_contains_no_secret(): ...
```
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. All sending goes through one `_send(type, payload)` with an allowlist of `{"auth"}`. Use wall time as well as monotonic time to detect sleep. The live URL is `wss://combos-rfq-gateway-quoter.polymarket.com/ws/rfq`.
- [ ] **Step 4:** Run. Expected: PASS. Commit `feat: listen-only RFQ feed with safe reconnect`.

### Task 3: Normalizer and market metadata

**Files:** Create `sources/normalize.py`, `market_data/metadata.py`; Test `tests/sources/test_normalize.py`, `tests/market_data/test_metadata.py`, `tests/fixtures/*.json`

**Interfaces:**
- Consumes: Task 1 types and store
- Produces: `normalize(kind: str, payload: str, seq, recv_ms, source) -> list[Event]`; `parse_gamma_market(d: dict) -> list[MarketInfo]` (one per outcome); `async fetch_combo_markets(client) -> AsyncIterator[dict]` from Gamma `/markets/keyset` with `combo_status=enabled`; `async fetch_by_leg_ids(client, leg_ids)`; `theme_key(info: MarketInfo) -> str`

- [ ] **Step 1:** Save fixtures: the `RFQ_REQUEST` and `RFQ_TRADE` examples from Polymarket's docs, and public Gamma responses for one soccer event (three-way), one NFL event and one politics event.
- [ ] **Step 2: Write failing tests**
```python
def test_rfq_request_buy_is_notional_and_sell_is_shares(): ...
def test_unknown_message_type_returns_empty_list(): ...
def test_duplicate_rfq_request_adds_one_normalized_row(store): ...     # raw keeps both
def test_nfl_moneyline_outcomes_map_to_teams_by_index(): ...
def test_soccer_moneyline_event_is_marked_exclusive(): ...             # negRisk true
def test_theme_key_uses_theme_tag_then_falls_back_to_event_id(): ...
```
- [ ] **Step 3:** Run (FAIL), implement, run (PASS). `theme_key` returns the first match in `Config.theme_tags = ("iran","russia","ukraine","china","venezuela","trump","cuba")`, otherwise the event ID. Sports events always use their event ID.
- [ ] **Step 4:** Commit `feat: message normalizer and market metadata`.

### Task 4: Leg prices, settlements and the recorder

**Files:** Create `market_data/books.py`, `market_data/settlements.py`, `recorder.py`, `cli.py`; Test `tests/market_data/test_books.py`, `tests/market_data/test_settlements.py`, `tests/test_recorder.py`

**Interfaces, produces:**
- `BookCache`: `apply(msg) -> LegPrice | None` (returns a price only when the top or depth changed), `confirm(now_ms)`, `snapshot(leg_id, now_ms) -> LegPrice | None`
- `async poll_settlements(client, open_leg_ids) -> list[LegSettled]`
- `Recorder(config, store, feed, ...)` with `async run()`; command `rfqbot record [--mock]`

- [ ] **Step 1: Write failing tests**
```python
def test_depth_counts_only_levels_within_2_cents_of_touch(): ...
def test_unchanged_book_emits_nothing_but_advances_confirmed_ms(): ...
def test_rfq_triggers_snapshot_of_every_leg_before_any_later_event(): ...
def test_fractional_payout_is_kept(): ...                    # 0.5 -> 500_000
def test_settlement_recv_ms_is_when_we_learned_it(): ...
async def test_unknown_leg_triggers_metadata_fetch(): ...
async def test_store_write_failure_stops_the_recorder_with_error(): ...
```
- [ ] **Step 2:** Run (FAIL), implement, run (PASS). Books come from the public CLOB market WebSocket, with `POST /books` used at start and after reconnects. Subscribe to legs of events starting within 72 hours plus any leg seen in an RFQ. Respect `Retry-After`.
- [ ] **Step 3:** Run `uv run rfqbot record --mock --seconds 20`. Expected: a summary with non-zero RFQs, legs, leg prices and gaps.
- [ ] **Step 4:** Commit `feat: recorder for RFQs, leg prices and settlements`.

### Task 5: Credentials and live check

Needs the user. May be postponed without blocking later tasks.

**Files:** Create `credentials.py`; Modify `cli.py`; Test `tests/test_credentials.py`

**Interfaces, produces:** `rfqbot setup-credentials` (writes `.env` with mode 600), `rfqbot check-live --minutes 3`

- [ ] **Step 1:** Look for a way to get CLOB credentials for a Google-login account without exporting the private key. Report the options to the user. **Stop and ask before any step that involves a private key.**
- [ ] **Step 2:** Test and implement `setup-credentials`. It reads input with `getpass`, calls `GET /auth/derive-api-key` first and `POST /auth/api-key` only if none exist, and never stores or prints a private key.
- [ ] **Step 3:** The user runs `check-live`. It reports login success, message counts by type, RFQs per minute, and any field not in our schema. Stop if login is refused and record the reason in the README.
- [ ] **Step 4:** If it works, start `rfqbot record` under `caffeinate -i` and leave it running. Commit `feat: credential setup and live feed check`.

### Task 6: Fair probability for each leg

**Files:** Create `pricing/legs.py`; Test `tests/pricing/test_legs.py`

**Interfaces, produces:**
- `LegEstimate(leg_id, prob: float, sigma: float)`; `RejectReason` (string enum)
- `estimate_leg(price: LegPrice, info: MarketInfo, now_ms, cfg) -> LegEstimate | RejectReason`
- `normalize_exclusive(ests: list[LegEstimate]) -> list[LegEstimate]`

- [ ] **Step 1: Write failing tests**
```python
def test_midpoint_leans_toward_the_thinner_side(): ...     # bid .40 depth 900, ask .42 depth 100 -> .418
def test_one_sided_book_is_rejected(): ...                 # NO_TWO_SIDED_BOOK
def test_spread_over_10_cents_is_rejected(): ...           # WIDE_SPREAD
def test_book_unconfirmed_for_31s_is_rejected(): ...       # STALE_PRICE
def test_quiet_but_confirmed_book_is_accepted(): ...
def test_started_game_is_rejected(): ...                   # IN_PLAY
def test_three_way_outcomes_sum_to_one(): ...
def test_bar_price_has_wider_sigma_than_book_price(): ...
```
- [ ] **Step 2:** Run (FAIL), implement, run (PASS). Probability is `(bid * ask_depth + ask * bid_depth) / (bid_depth + ask_depth)`. Sigma is `spread/2 + 0.0005 * age_seconds`, plus `0.01` if the thinner side holds under $500. Bars use sigma `0.02` and skip the 30 s rule, but must have ended before the RFQ and within 3 hours.
- [ ] **Step 3:** Commit `feat: leg fair probabilities`.

### Task 7: Dependence model and combo price

**Files:** Create `pricing/latent.py`, `pricing/combo.py`; Test `tests/pricing/test_latent.py`, `tests/pricing/test_combo.py`

**Interfaces, produces:**
- `Region(var: str, intervals: tuple[tuple[float, float], ...])` on a standard normal variable
- `build_regions(legs: list[MarketInfo], probs: dict[str, float], siblings: dict[str, float]) -> list[Region] | RejectReason`
- `CorrelationModel` protocol: `rho(var_a, var_b) -> Rho`, where `Rho(value, lo, hi, n)`
- `joint_prob(regions, corr: np.ndarray) -> float`
- `price_combo(legs, ests, model, cfg) -> ComboPrice | RejectReason`; `ComboPrice(independent, fair, fair_lo, fair_hi, regions, corr)`

**Rules**
- Variables are keyed `event:margin`, `event:total`, or `event:<bet_type>:<line>`. Margin is oriented so that positive means the pre-game favorite.
- Mutually exclusive outcomes, including non-sports ones, are stacked as neighboring intervals on one variable. A NO leg is the complement, which can be two intervals.
- Legs on one variable are intersected. An empty result is `IMPOSSIBLE_COMBO`. Nested prices out of order by more than 2 cents are `INCONSISTENT_PRICES`.
- Independent blocks are computed separately and multiplied. Within a block, use Genz separation of variables with 4,096 fixed-seed Sobol points.
- Default correlation: same game, unfitted pair `0.2 [-0.3, 0.7]`; same non-exclusive event `0.7 [0.3, 0.95]`; same theme `0.3 [0, 0.6]`; unrelated `0`.
- Void adjustment, with void chance `v = 0.002` per leg: `p = (price - 0.5v) / (1 - v)`, then `fair = (1 - sum(v)) * P(all) + sum(v_i * 0.5 * P(all except i))`.

- [ ] **Step 1: Write failing tests**
```python
def test_zero_correlation_equals_product(): ...            # .62 * .55 = .3410, abs 5e-4
def test_matches_numerical_integration(): ...              # rho .30 -> .3871; rho .15 -> .3637; rho .45 -> .4117
def test_over_25_and_over_15_equals_over_25(): ...
def test_home_win_and_away_win_is_impossible(): ...
def test_home_win_and_not_draw_equals_home_win(): ...
def test_duplicate_leg_changes_nothing(): ...
def test_two_candidates_for_one_office_is_impossible(): ...
def test_five_leg_price_is_identical_across_runs(): ...
def test_void_adjustment_leaves_single_leg_price_unchanged(): ...
```
- [ ] **Step 2:** Run (FAIL), implement, run (PASS).
- [ ] **Step 3:** Check that a 5-leg same-game price takes under 50 ms. Commit `feat: correlated combo pricing`.

### Task 8: Correlation estimation

**Files:** Create `pricing/correlation.py`, `market_data/history.py`; Test `tests/pricing/test_correlation.py`

**Interfaces, produces:**
- `GameLeg(event_id, sport, var_type, favorite: bool, prob, won: bool, known_ms, price_age_ms)`
- `fit(history: list[GameLeg], as_of_ms: int, cfg) -> FittedCorrelation` (implements `CorrelationModel`; has `scale(multiplier)` and `table() -> list[dict]`)
- `nearest_psd(m: np.ndarray) -> np.ndarray` (clip eigenvalues at 1e-6, rescale the diagonal to 1)
- `async fetch_history(client, sport, since) -> list[GameLeg]`; command `rfqbot fetch-history`

- [ ] **Step 1: Write failing tests**
```python
def test_recovers_known_correlation_from_5000_synthetic_games(): ...  # true .35, abs .05
def test_small_sample_stays_near_default(): ...                       # n=10, k=200
def test_shrinkage_formula_exact(): ...                               # n=200, est .5, default .1 -> .3
def test_games_known_after_as_of_are_ignored(): ...
def test_nearest_psd_repairs_invalid_matrix_and_keeps_unit_diagonal(): ...
def test_interval_narrows_as_sample_grows(): ...
def test_scale_zero_gives_independence(): ...
```
- [ ] **Step 2:** Run (FAIL), implement, run (PASS). Maximize the pairwise bivariate-normal likelihood of joint outcomes given each game's own probabilities, with rho in (-0.95, 0.95). Bootstrap 200 times by game, with a fixed seed.
- [ ] **Step 3:** Fetch soccer and NFL history and save the fitted table, with sample sizes, to `data/correlations.json`. Show it to the user. If a group has under 100 games, say so in the table.
- [ ] **Step 4:** Commit `feat: correlation estimation from resolved games`.

### Task 9: Quote construction

**Files:** Create `pricing/quote.py`; Test `tests/pricing/test_quote.py`

**Interfaces:**
- Consumes: `ComboPrice`, `LegEstimate`
- Produces: `InventoryView(usage: float, adds_risk: bool)`; `Adjustment(name, amount_e6, reason)`; `build_quote(direction, price: ComboPrice, ests, inv: InventoryView, cfg) -> Quote | RejectReason`; `Quote(fair_e6, quote_e6, adjustments: tuple[Adjustment, ...], edge_per_share_e6)`

| Adjustment | Amount, always in our favor unless noted |
|---|---|
| `correlation` | `fair - independent` (signed) |
| `base_margin` | `max(0.003, 0.042 * fair * (1 - fair))` |
| `leg_uncertainty` | `0.25 * sum(abs(price change when leg i moves by its sigma))` |
| `correlation_uncertainty` | `0.25 * (fair_hi - fair_lo) / 2`, plus `0.001` per extra unrelated event |
| `leg_count` | `0.001` per leg above 2 |
| `inventory_width` | `0.01 * max(0, (usage - 0.5) / 0.5)` |
| `inventory_skew` | at usage of 0.5 or more: `0.01 * usage` if it adds risk, `-0.005 * usage` if it lowers risk. Otherwise 0 |
| `rounding` | up to 0.001 for BUY, down for SELL |

- [ ] **Step 1: Write failing tests**
```python
def test_independent_plus_adjustments_equals_quote_exactly(): ...      # integer equality, property test over random inputs
def test_buy_quotes_above_fair_and_sell_quotes_below(): ...
def test_higher_usage_never_improves_price_for_risk_adding_trade(): ...
def test_risk_reducing_trade_gets_better_price_but_keeps_edge(): ...   # edge >= 0.001
def test_sell_quote_rounding_to_zero_is_rejected(): ...                # PRICE_OUT_OF_RANGE
def test_buy_quote_at_or_above_one_is_rejected(): ...
def test_every_adjustment_has_a_non_empty_reason(): ...
```
- [ ] **Step 2:** Run (FAIL), implement, run (PASS). Commit `feat: explainable quote construction`.

### Task 10: Portfolio, limits and scenario risk

**Files:** Create `risk/portfolio.py`, `risk/limits.py`, `risk/scenario.py`, `store/decisions.py`; Test `tests/risk/`

**Interfaces, produces:**
- `Position(rfq_id, condition_id, side: Literal["YES","NO"], shares_e6, cost_e6, leg_ids, fair_e6, opened_ms)`
- `Portfolio(cash_e6=50_000_000_000)`: `reserve(...)`, `release(rfq_id)`, `fill(position)`, `settle_leg(leg_id, payout_e6) -> list[Settled]`, `equity_e6(marks)`, `exposure(kind: Literal["market","event","theme","total"], state: Literal["pending","executed"]) -> dict[str, int]`
- `decide_size(direction, quote, rfq, portfolio, es_e6, cfg) -> SizeDecision(shares_e6, usage, response: "NORMAL"|"WIDEN"|"REDUCE"|"REJECT", binding_limit)`
- `scenario_es(positions, model, cfg, rho_multiplier=1.0) -> int` (10,000 draws, mean of the worst 100, seed fixed)

Limits, in dollars: RFQ 500, market 1,500, event 2,500, theme 5,000, total 30,000, expected shortfall 5,000, daily equity fall 2,500.

- [ ] **Step 1: Write failing tests**
```python
def test_buy_yes_request_locks_one_minus_quote_per_share(): ...
def test_limits_count_pending_plus_executed(): ...
def test_100_dollars_at_one_cent_is_capped_at_500_dollar_loss(): ...
def test_size_shrinks_linearly_from_75_to_100_percent_usage(): ...     # multiplier (1 - usage) / 0.25
def test_room_under_one_dollar_is_rejected_with_the_binding_limit(): ...
def test_daily_fall_of_2500_stops_quotes_until_next_utc_day(): ...
def test_no_position_settles_as_soon_as_one_leg_loses(): ...
def test_yes_combo_with_one_half_leg_pays_half(): ...
def test_cash_plus_locked_cost_reconciles_after_any_sequence(): ...    # property test
def test_no_limit_is_exceeded_by_500_random_rfqs(): ...                # property test
def test_es_is_higher_with_correlation_for_same_game_yes_positions(): ...
def test_es_is_identical_across_runs(): ...
```
- [ ] **Step 2:** Run (FAIL), implement, run (PASS). Usage is the highest pending-plus-executed share across the limits the RFQ touches. A trade lowers risk only if `scenario_es` falls when it is added.
- [ ] **Step 3:** Commit `feat: portfolio, limits and scenario risk`.

### Task 11: Engine, RFQ lifecycle and paper fills

**Files:** Create `engine/engine.py`, `engine/fills.py`; Modify `store/decisions.py`, `cli.py`; Test `tests/engine/`

**Interfaces:**
- Consumes: everything above
- Produces: `Engine(cfg, model_provider: Callable[[int], CorrelationModel], decisions: DecisionStore, fill_mode)` with `on_event(event) -> None`, `finish()`; `paper_fill(quote, rfq, trade, mode: Literal["conservative","middle","optimistic"], seed) -> int` (filled shares, 0 for none)
- States: `RECEIVED, QUOTED, REJECTED, LATE, CANCELLED, EXPIRED, EXECUTED, UNKNOWN`. Market result and our paper result are separate columns.

**Rules**
- Timers (deadline, expiry) fire in event order: before handling an event, run all timers due at or before its `recv_ms`.
- Expiry is `deadline + 10 s + 1 s + 120 s`. A later trade appends a correction.
- The quote that counts for a fill is the last revision ready by `submission_deadline`. Later revisions and cancellations are stored but cannot change or avoid a fill, and the reservation stays until the outcome is known.
- Live latency is measured and stored. Replay uses the stored value, or `Config.replay_latency_ms = 100` if there is none.
- Refit correlations at each UTC day change. Run scenario risk after every fill, settlement and refit.

- [ ] **Step 1: Write failing tests**
```python
def test_conservative_requires_beating_trade_by_one_tick(): ...     # BUY trade .412: .411 fills, .412 does not
def test_optimistic_fills_on_tie(): ...
def test_sell_comparison_is_reversed(): ...
def test_fill_uses_our_price_and_smaller_size(): ...
def test_revision_after_deadline_does_not_affect_fill(): ...
def test_cancel_after_deadline_does_not_avoid_fill(): ...
def test_quote_ready_after_400ms_is_late_and_never_fills(): ...
def test_one_tick_leg_move_stores_revision_with_reason(): ...
def test_no_trade_expires_after_grace_period(): ...
def test_late_trade_after_expiry_appends_correction(): ...
def test_gap_during_open_rfq_marks_unknown_and_releases_reservation(): ...
def test_trade_for_unseen_rfq_creates_no_fill_and_no_received_count(): ...
def test_duplicate_rfq_is_quoted_once(): ...
def test_restart_from_event_log_reaches_identical_state(): ...
```
- [ ] **Step 2:** Run (FAIL), implement, run (PASS).
- [ ] **Step 3:** Add `rfqbot run`, which follows `events.db` live, and `rfqbot explain <rfq_id>`, which prints the price build-up. Run both against the mock recorder. Commit `feat: quoting engine with paper fills`.

### Task 12: Replay without lookahead

**Files:** Create `backtest/replay.py`; Modify `cli.py`; Test `tests/backtest/test_replay.py`

**Interfaces, produces:** `replay(events: EventStore, out: Path, cfg, until_ms=None, sources=None, rho_multiplier=1.0, fill_mode="conservative") -> RunResult(run_id, decisions_path)`

- [ ] **Step 1: Write failing tests**
```python
def test_decisions_before_cutoff_match_full_replay(): ...            # at 5 cutoffs, row-for-row
def test_changing_future_settlements_changes_no_earlier_decision(): ...
def test_two_replays_produce_identical_decisions(): ...
def test_replay_matches_live_engine_on_same_events(): ...
```
- [ ] **Step 2:** Run (FAIL), implement, run (PASS). Replay only feeds `EventStore.stream` into the Task 11 `Engine`, with no separate pricing path.
- [ ] **Step 3:** Commit `feat: deterministic replay with lookahead tests`.

### Task 13: Dune import and generated RFQs

**Files:** Create `sources/dune.py`, `sources/generator.py`, `queries/combo_trades.sql`; Test `tests/sources/test_dune.py`, `tests/sources/test_generator.py`

**Interfaces, produces:** `import_dune(csv: Path, store, client) -> ImportSummary(imported, skipped_by_reason)`; `generate(store, seed, n_rfqs, true_rho, fill_rate) -> None`

- [ ] **Step 1:** Save the query from the conversation to `queries/combo_trades.sql`, adding `t.evt_index`. The user runs it on Dune and provides the CSV. If export is unavailable, skip the import and note it in the README.
- [ ] **Step 2: Write failing tests**
```python
def test_dune_row_becomes_rfq_then_trade(): ...            # RFQ placed 5 s before block_time, id "tx_hash:evt_index"
def test_no_outcome_rows_are_skipped_and_counted(): ...    # RFQs concern YES only
def test_leg_bar_ends_before_rfq_time(): ...
def test_generated_records_are_labeled_generated(): ...
def test_generator_true_correlation_differs_from_pricing_default(): ...
def test_generator_is_reproducible_from_seed(): ...
```
- [ ] **Step 3:** Run (FAIL), implement, run (PASS). The generator produces 2 to 6 legs, BUY and SELL, expired RFQs, competitor prices with noise, voids and one feed gap. Commit `feat: Dune import and RFQ generator`.

### Task 14: Metrics

**Files:** Create `backtest/metrics.py`; Test `tests/backtest/test_metrics.py`

**Interfaces, produces:** `compute(run: RunResult, events: EventStore) -> Metrics`; `max_downswing(equity: list[int]) -> Swing(amount_e6, pct, start_i, end_i)`; `max_upswing(...) -> Swing`

- [ ] **Step 1: Write failing tests**
```python
def test_downswing_and_upswing_on_known_path(): ...        # 100,120,90,130,125 -> down 30 (25%), up 40 (44.4%)
def test_rates_exclude_unknown(): ...
def test_execution_rate_is_none_for_dune_source(): ...
def test_expected_pnl_is_sum_of_edge_at_fill(): ...
def test_open_positions_are_not_in_realized_pnl(): ...
def test_breakdowns_sum_to_totals(): ...                   # category, bet type, leg count, same-game
def test_zero_fills_gives_none_not_zero_rate_or_error(): ...
```
- [ ] **Step 2:** Run (FAIL), implement, run (PASS). A combo with several categories or bet types goes in `mixed`, so breakdowns add up. Equity points are taken at each fill, settlement and UTC hour. Intervals use 1,000 bootstrap samples by event. Commit `feat: backtest metrics`.

### Task 15: Correlation sensitivity and report

**Files:** Create `backtest/sensitivity.py`, `backtest/report.py`, `backtest/template.html`; Modify `cli.py`; Test `tests/backtest/test_sensitivity.py`, `tests/backtest/test_report.py`

**Interfaces, produces:** `same_trades(run, multipliers) -> list[dict]`; `full_rerun(events, cfg, multipliers) -> list[dict]`; `render(metrics, sensitivity, out_dir) -> Path`

- [ ] **Step 1: Write failing tests**
```python
def test_same_trades_at_1x_equals_base_run(): ...
def test_full_rerun_at_1x_equals_base_run(): ...
def test_report_contains_every_required_metric_heading(): ...  # parametrized over the assignment's list
def test_each_source_has_its_own_section_and_label(): ...
def test_report_renders_with_no_fills(): ...
def test_every_chart_has_a_csv(): ...
```
- [ ] **Step 2:** Run (FAIL), implement, run (PASS). Runs cover 0x, 0.5x, 1x, 1.5x and both interval ends. The report is one self-contained HTML file. It includes the fitted correlation table, all three fill modes, expected against realized P&L on fills, and the limits from spec sections 2 and 5.6.
- [ ] **Step 3:** Open the report and check every chart by eye. Commit `feat: sensitivity analysis and HTML report`.

### Task 16: Demo, README and final check

**Files:** Create `README.md`, `sample_data/`; Modify `cli.py`; Test `tests/test_demo.py`

- [ ] **Step 1:** Write a failing test that `rfqbot demo --out <tmp>` exits 0 with no network and no `.env`, and writes `report.html`.
- [ ] **Step 2:** Implement: mock feed, recorder, replay, sensitivity, report, on seeded generated data. Run (PASS).
- [ ] **Step 3:** Write the README: quick start, architecture, how correlations are estimated, fill assumptions, results with sample sizes, known limits, and how to connect the live feed.
- [ ] **Step 4:** Tune margins on the first 70% of real data only, fix them, then run the final report on the last 30%. If there is no real data, say that clearly at the top of the results.
- [ ] **Step 5:** Walk the spec's section 12 table and record the test or report section that proves each line. Run `uv run pytest && uv run ruff check`. Expected: all pass. Commit `docs: README, demo and requirement check`.
