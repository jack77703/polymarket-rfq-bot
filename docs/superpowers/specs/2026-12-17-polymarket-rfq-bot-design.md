# Polymarket Combo RFQ Paper-Trading Bot: Design

Date: 2026-12-17. Status: approved 2026-12-17.

Items marked **[call]** are choices made by the designer, not stated in the assignment. Every one can be changed.

## 1. Intent

This is a take-home project for Totalis, which runs a combo platform priced by market makers through RFQs. The readers know this problem well, so pricing logic, honest assumptions and easy review matter more than extra features.

Build a bot that acts as a market maker for Polymarket combos (parlays) using simulated money. It listens to requests for quotes (RFQs), prices them with correlation, controls risk on $50,000 of paper capital, and shows through replay how it would have performed.

**Goals**
- Meet every line of the assignment (traceability table in section 12).
- Use the same pricing, risk and fill code live and in replay.
- Make every quote explainable, down to each price adjustment.
- Be honest about what the data can and cannot prove.
- Let a reviewer run it with one command, without a Polymarket account.

**Non-goals**
- Real orders, real quotes, deposits, or on-chain actions.
- A web dashboard, multiple servers, or competing on speed.

**This has failed if**
- it can send a quote or order;
- the backtest uses information from the future;
- simulated RFQs are reported as if they were real.

## 2. Constraints from Polymarket

| Fact | Effect on the design |
|---|---|
| The RFQ WebSocket needs CLOB API credentials | Live feed is one of several sources and can be switched off |
| Terms restrict residents and citizens of some countries, and prohibit VPN workarounds | The user has stated they are eligible. The bot contains no location workaround |
| Makers get 400 ms to quote, requesters get 10 s to accept | All prices and metadata are cached before an RFQ arrives |
| The feed sends requests and completed trades only. It does not show other makers' quotes, requester cancellations or expirations | Expirations are inferred. Market cancellations cannot be observed |
| Trade broadcasts are best-effort and may repeat after a reconnect | Deduplicate by `rfq_id` and tolerate late trades |
| Requests only concern the YES side. BUY is sized in dollars, SELL in shares | Two payoff cases, section 5.4 |
| A leg can settle at 50-50 or another fraction. Combo YES pays the product of its legs | Settlement and pricing support fractions |
| Combo taker fee is 0.05 x shares x p x (1 - p). Makers pay none | Our P&L has no fee. The taker's fee is recorded for context |

## 3. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (picked)** | One event-driven engine for live and replay | More care up front, slower replay. Results describe the real bot |
| B | Recorder plus a separate backtest notebook | Fast to start. Pricing is written twice and can drift, and lookahead is easier to introduce |
| C | Separate services with Postgres, a queue and a dashboard | Most effort goes into plumbing instead of pricing and risk |

A was recommended and the user told the designer to proceed with the full spec.

## 4. Architecture

```
 live RFQ feed --+
 mock RFQ feed --+
 leg prices    --+--> recorder --> events.db --> engine --> decisions.db --> report
 settlements   --+   (always on)  (event log)   pricing      quotes, fills,
 Dune trades   --+                              risk         positions, equity
                                                fills
```

| Module | Responsibility |
|---|---|
| `sources/` | Live feed, mock feed, Dune import. All emit the same event types |
| `market_data/` | Market metadata, leg order books, leg settlements |
| `store/` | Raw messages, normalized records, as-of queries |
| `pricing/` | Leg probabilities, correlation, combo price, quote |
| `risk/` | Exposure, limits, scenario risk, quote response |
| `engine/` | Clock, event loop, quote lifecycle, fills |
| `backtest/` | Replay, metrics, sensitivity runs, report |

Tools **[call]**: Python managed by `uv`, `asyncio`, SQLite in WAL mode, NumPy and SciPy. Money and prices are stored as integers in millionths, matching Polymarket's `_e6` fields.

**Two processes [call].** The recorder and the engine run separately, so a pricing bug or restart never stops recording. The recorder is the only writer of `events.db`. The engine reads it and is the only writer of `decisions.db`. The cost is a few milliseconds of delay, which counts toward measured quote latency.

The engine never reads the system clock. It receives time from the event being processed, so live and replay behave the same.

## 5. Component design

### 5.1 Listener and storage

**Connection**
- Log in, then listen. The outbound code can send only the `auth` message and WebSocket control frames. Any other message type raises an error, and a test enforces this.
- Reconnect with exponential backoff and jitter, from 1 s up to 60 s. Log in again each time.
- Treat the connection as dead after 90 s without a message or ping.
- Stop on a login failure instead of retrying repeatedly.
- Record every disconnect as a gap with start and end times. RFQs that were open during a gap become `UNKNOWN`. They are counted separately and left out of rate calculations, because their result may have been missed.

**Storage rule:** write the raw message first, then normalize. Normalized tables can be rebuilt from raw messages at any time.

| Table | Contents |
|---|---|
| `raw_messages` | Exact payload, source, receive time, connection ID. Append-only |
| `connection_gaps` | Disconnect and reconnect times |
| `rfqs` | RFQ ID, combo ID, direction, size, deadline, receive time, source |
| `rfq_legs` | One row per leg: position ID, market, event, side, market type |
| `rfq_events` | Append-only lifecycle history |
| `quote_revisions` | Every version of each draft quote, with price, size, edge, adjustments and reason |
| `market_trades` | Completed combo trades reported by the feed |
| `paper_fills` | Our simulated fills |
| `leg_prices` | Top of book, depth near the touch, observation time. Saved on change, plus a snapshot of every leg for each RFQ |
| `settlements` | Leg payout and the time we learned it |
| `positions`, `equity` | Inventory and P&L history |

**How each lifecycle event is captured**

| Event | Source |
|---|---|
| RFQ received | `RFQ_REQUEST` message |
| Draft quote revision | Our engine. A new version is stored when a leg price or our inventory moves the quote by at least one tick while the RFQ is open |
| Cancellation | Our engine cancels a draft when a risk limit is hit, a leg goes stale or a leg closes. Requester cancellations are not broadcast, so the report says so |
| Expiration | Inferred when no trade arrives within the 10 s acceptance window, 1 s last look and a 120 s grace period for on-chain confirmation **[call]** |
| Execution | `RFQ_TRADE` for the market. Our own paper fill is stored separately |
| Settlement | Polling public market resolution data |

A trade that arrives after an inferred expiration adds a correcting event. History is never overwritten. In replay, the correction is visible only from the moment it arrived.

### 5.2 Fair probability for each leg

1. Take the depth-weighted midpoint of the leg's order book near the touch. A plain midpoint is easy to distort in thin markets.
2. Where an event's outcomes are exhaustive, such as home/draw/away, normalize them to sum to 1.
3. Calculate an uncertainty from spread, depth and price age.
4. Reject the RFQ if any leg has no two-sided book, a spread above 10 cents, a book not confirmed within the last 30 s, or has already closed **[call]**. A quiet book is not stale: age is measured from the last confirmation by the price feed, not the last price change.
5. Reject legs whose game has already started **[call]**. In-play prices move within seconds, and correlations estimated from pre-game prices do not apply once the score has changed. The report counts these rejections separately so their share is visible.

When only historical price bars exist, as with Dune data, use the last bar that ended before the RFQ and apply a wider uncertainty.

### 5.3 Dependence between legs

**Model.** A Gaussian copula: each leg is linked to a hidden normal variable, and the leg wins if that variable lands in a set region. The region is chosen so that each leg keeps its own fair probability. Correlating the hidden variables produces the combo probability.

**Same-game structure.** Legs of one game share hidden variables:
- *margin* drives moneyline, draw and spread legs;
- *total* drives over/under legs;
- other types, such as both teams to score or player props, get their own variable correlated with those two.

Because legs on the same variable are regions of one number, logical links work automatically. "Over 2.5" implies "over 1.5", and "home wins" excludes "away wins". If quoted leg prices contradict that ordering, reject the RFQ.

**Scope [call].** Soccer and NFL are fitted first, because they made up most of the eligible markets sampled on 2026-12-17. Other sports use cautious defaults with a wider correlation charge until they are fitted.

**How correlations are estimated**
1. Collect finished games, their results, and the last leg prices from before the game started. Older price history is only kept in 3-hour and 12-hour bars, so this price can be a few hours old. Record its age.
2. Group leg pairs by sport, pair of market types, and whether the side is the favorite.
3. For each group, find the correlation that makes the observed joint results most likely given the pre-game prices (a tetrachoric estimate).
4. Pull it toward a default: `rho = (n * rho_estimated + k * rho_default) / (n + k)`, with `k = 200` pairs **[call]**. Small samples stay close to the default.
5. Adjust the full matrix if needed so that it is mathematically valid (positive semidefinite).
6. Save the sample size and a 90% bootstrap interval. The interval feeds the quote width.

| Relationship | Treatment |
|---|---|
| Same leg listed twice, or duplicate events | Treated as one leg |
| Impossible combination | Probability 0, rejected |
| Same game | Estimated as above |
| Same theme, e.g. two Iran markets | Conservative default of 0.3, with wide uncertainty **[call]** |
| Unrelated events | 0, with a small uncertainty charge |

Prices of past combo trades are used only as a diagnostic, because they include the winning maker's margin.

Fractional settlement: each leg has a small probability of a 50-50 result, set by sport from history. The fair price is the expected product of leg payouts, not just the chance that all legs win.

### 5.4 Quote construction

| Request | Our position | Cost per share | We profit when | Edge per share |
|---|---|---|---|---|
| BUY YES | Buy NO at `1 - q` | `1 - q` | combo loses | `q - fair` |
| SELL YES | Buy YES at `q` | `q` | combo wins | `fair - q` |

The record starts from the independent price (simple product), then shows the **correlation adjustment** that gives the fair price. Further adjustments are added one at a time and stored by name, so they always add up exactly from the independent price to the quote:

1. base margin;
2. leg price uncertainty;
3. correlation uncertainty, from repricing at both ends of the interval;
4. number of legs;
5. inventory width, always in our favor;
6. inventory skew, which moves the price toward trades that reduce our risk and away from trades that add to it;
7. rounding to a 0.001 price step **[call]**, always in our favor.

**Worked example** (illustrative adjustments). Request: BUY $100 of "Team A wins" (62%) and "over 2.5 goals" (55%), correlation 0.30.

| Step | Price |
|---|---|
| If the legs were independent | 0.3410 |
| Correlation adjustment | +0.0461 |
| **Fair price** | **0.3871** |
| Base margin | +0.0100 |
| Leg price uncertainty | +0.0050 |
| Correlation uncertainty (range 0.15 to 0.45 gives 0.364 to 0.412) | +0.0060 |
| Inventory width | +0.0020 |
| Inventory skew, already exposed to Team A | +0.0019 |
| **Quote** | **0.4120** |

Size is 242.7 shares, capital at risk is $142.72, and expected edge is $6.04. A bot that assumed independence and added the same margin would quote 0.3659, which is below fair value, and lose about 2 cents a share on average.

Size is the smallest of the requested size, remaining room under each limit, and available cash. If the result is under $1, reject.

**Every decision records:** leg probabilities, fair price, quote, size, expected edge, each adjustment with a one-line explanation, and a reason code if rejected.

### 5.5 Inventory and risk

Starting capital is $50,000. Full cost is locked when a trade fills and released at settlement. No borrowing.

| Limit **[call]** | Amount | Share of capital |
|---|---|---|
| Loss on one RFQ | $500 | 1% |
| One market | $1,500 | 3% |
| One event | $2,500 | 5% |
| One correlated theme | $5,000 | 10% |
| Total capital locked | $30,000 | 60% |
| Portfolio 99% expected shortfall | $5,000 | 10% |
| Fall in equity since 00:00 UTC that stops new quotes | $2,500 | 5% |

- **Pending** exposure is every open draft quote, counted as if it will fill. **Executed** exposure is filled and unsettled. Limits apply to the sum. A pending reservation is released when the draft is cancelled before the submission deadline, the RFQ expires, another maker wins, or the RFQ becomes `UNKNOWN` after a feed gap.
- A combo's full possible loss counts toward every market and event it contains. This overstates risk on purpose. Offsets are recognized only in the portfolio calculation.
- **Portfolio risk** simulates 10,000 joint outcomes of all held legs with the pricing copula and reports the average loss in the worst 1%. It also runs stressed correlations. It runs at fixed points in the event sequence: after every fill, settlement or correlation update. It never runs on a timer or in the background, so identical replays give identical results. Random draws use a fixed seed. The quote path uses the latest result plus the full possible loss of anything added since.

| Highest limit usage | Response |
|---|---|
| Below 50% | Normal quote |
| 50% to 75% | **Widen** and **skew** |
| 75% to 100% | Also **reduce** size in proportion to the remaining room |
| Above 100% after the trade | **Reject** |

A trade that lowers simulated portfolio risk gets a favorable skew, but must still pass the cash and hard limits.

### 5.6 Paper fills

We never send quotes, so fills must be inferred. When a market trade arrives for an RFQ we quoted, compare our quote with the reported trade price. The quote that counts is the last version ready by the 400 ms submission deadline, because real makers cannot improve a quote after that. Later revisions and cancellations are recorded, but they cannot change or avoid a fill:

| Mode | We win if |
|---|---|
| Conservative (headline) | our price beats the trade by at least one tick |
| Middle | we beat it, or tie and win a seeded coin flip |
| Optimistic | we beat or tie it |

- "Beat" means a lower price on BUY and a higher price on SELL.
- We fill at our own price, for the smaller of our size and the traded size.
- The quote must have been ready inside the 400 ms window, using the latency actually recorded. Otherwise it counts as late.
- If nobody traded, we assume no fill, even though a better price from us might have been accepted.
- The reported trade price can be a blend of several makers' fills, so it is an approximation of the price we had to beat.
- The fill is known only when the trade message arrived, never earlier.

**Known bias:** reported trades are ones another maker was willing to make. Beating that price often can mean our price is wrong. The report compares expected with realized P&L on fills to expose this.

## 6. Data sources

| Source | Real? | Supports | Limits |
|---|---|---|---|
| Live feed | Yes | Everything, including quote and execution rates | Needs credentials and a machine that stays on |
| Dune combo trades | Yes | Pricing, risk, P&L, settlement | Only filled RFQs, so market execution rates are meaningless. Leg prices come from bars |
| Generated RFQs | No | Testing, and expired or unfilled cases | Cannot show real profitability |

Every record carries its source. The report never combines sources into one headline number. Generated RFQs use a different correlation from the pricing model, so the test is not circular.

## 7. Backtest

- Events are replayed in the order **we received them**, not the order they happened.
- All data access goes through as-of queries that return only records received by the current replay time. Settlements appear when we learned of them.
- Correlations are refitted on a rolling basis, using only games settled before the simulated day.
- Limits and margins are fixed before the final test period is run. The first part of the data is for tuning, the last part is for reporting.

**Lookahead test:** replay the data cut off at time T, then replay all of it. Every decision up to T must be identical.

### Report

| Required metric | Definition |
|---|---|
| Received, quoted, rejected, expired, executed | Counts, plus late and unknown. Rejections are split by reason. Market executions and our paper fills are shown separately |
| Quote rate | Quoted / received, excluding unknown |
| Execution rate | Our paper fills / quoted, excluding unknown |
| Expected P&L | Sum of edge at the time of each fill |
| Realized P&L | Payout minus cost on settled positions |
| Maximum downswing | Largest fall in equity from a peak to a later low, in $ and % |
| Maximum upswing | Largest rise in equity from a low to a later peak, in $ and % |
| Inventory over time | Capital locked, pending and executed, by market and event |
| Correlated exposure over time | Exposure by theme, and expected shortfall with correlation against without it |
| Market type and combo size | All main metrics by category (soccer, NFL, politics and so on), by bet type (moneyline, spread, total and so on), by 2, 3, 4 and 5+ legs, and same-game against cross-game |
| Correlation sensitivity | See below |

Equity is cash plus open positions at current fair value. Unsettled positions at the end are reported separately, not counted as realized.

**Correlation sensitivity** runs correlations at 0x, 0.5x, 1x, 1.5x and at each end of the estimated interval, in two ways:
1. *Same trades, new prices:* how much the value of our book depends on correlation.
2. *Full rerun:* how quotes, fills, risk and P&L change when the bot believes something different.

With few settled trades, P&L is mostly luck. The report gives bootstrap intervals, resampled by event, and the sample size beside each result.

**Hand-in package.** `README.md` covers setup, the correlation method in plain language, assumptions, results and known limits. A bundled sample dataset and one command run the mock feed, replay and report without credentials. Any bundled real data is included only if its source allows redistribution. Otherwise the import query is provided.

Output: one HTML report with charts, CSV files behind every chart, and a per-quote explanation log.

## 8. Failure handling

| Problem | Response |
|---|---|
| Unknown message type | Store raw, log, continue |
| Leg missing from metadata | Reject with a reason, then fetch the market in the background |
| Leg prices stale | Cancel affected drafts, reject new RFQs on that leg |
| Process crash | Rebuild state from the event log on restart |
| Disk write fails | Stop quoting. Never trade on events that were not saved |
| Disputed or delayed settlement | Keep capital locked and flag it |

Credentials live in a git-ignored `.env` file and are removed from logs.

## 9. Testing

- **Listener:** against a mock server that drops connections, repeats trades, sends trades late, sends bad messages and refuses login.
- **Pricing:** independent legs equal the simple product, nested and exclusive legs give exact answers, adjustments sum to the quote, simulation matches numerical integration, and known correlations are recovered from synthetic data.
- **Risk:** limits hold under random sequences of RFQs, including several pending at once.
- **Backtest:** the lookahead test, identical results from identical inputs, and cash plus positions always reconciling.
- **Safety:** nothing except `auth` can be sent.

## 10. Build order

1. Event store, listener and mock server
2. Market metadata, leg price recorder and settlements
3. Live feed check: log in, listen for a few minutes, inspect what arrives, then leave it recording
4. Leg pricing and the correlation model
5. Quotes, inventory and risk
6. Paper fills and replay engine
7. Dune import and generated RFQs
8. Report, sensitivity runs, README and one-command demo

Step 3 can be delayed without blocking anything after it.

## 11. Open risks

- **The deadline is unknown.** It decides how much live data can be recorded before hand-in.
- **Feed access is untested.** An unfunded account may be refused. If so, requirement 1 is demonstrated on the mock feed, and the report says so.
- **Google login.** Creating credentials may need an exported private key. Look for a safer route first.
- **Little live data.** A short recording gives few settled combos. Dune data adds more trades, but not unfilled RFQs.
- **The Dune query has not been run**, and the free plan's export limits are unchecked.
- **Correlation history** may be thin for smaller sports. Those groups stay near the default with wider quotes.
- **The public data API** is documented for developers, but the terms also restrict automated extraction. Keep request rates low and ask Polymarket if unsure.

## 12. Requirement traceability

| Assignment requirement | Section |
|---|---|
| Listen for new RFQs and lifecycle updates | 5.1 |
| Reconnect safely after a disconnect | 5.1 Connection |
| Store raw messages and normalized records | 5.1 tables |
| Capture RFQs, legs, timestamps, draft quote revisions, cancellations, expirations, executions, settlements | 5.1 lifecycle table |
| Fair probability for every leg | 5.2 |
| Model dependence between legs | 5.3 |
| Explain how correlations are estimated | 5.3, repeated in the README and report |
| Fair price, quoted price, size, expected edge, explanation of each adjustment | 5.4 |
| $50k initial capital | 5.5 |
| Pending and executed exposure by market and event, plus total portfolio risk | 5.5 |
| Widen, skew, reduce or reject as inventory grows | 5.5 response table |
| Replay without future information | 7, lookahead test |
| RFQ counts, quote and execution rates | 7 report |
| Expected and realized P&L | 7 report |
| Maximum downswing and upswing | 7 report |
| Inventory and correlated exposure over time | 7 report |
| Results by market type and combo size | 7 report |
| Sensitivity to correlation | 7 sensitivity |

## 13. Left to the builder

Exact margin sizes (tuned on the first part of the data), file layout inside modules, chart styling, and default correlations for each sport before data is available.
