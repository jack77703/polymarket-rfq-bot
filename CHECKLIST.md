# Assignment checklist

Each requirement, where it is built, and how to check it.

## 1. RFQ listener and storage

| Requirement | Status | Where | Evidence |
|---|---|---|---|
| Listen for new RFQs and lifecycle updates | Done | `sources/rfq_ws.py`, `recorder.py` | Recorded 28 hours of the live feed from 19 to 21 December 2026: 34 million requests and 16,612 trades, with two real disconnects recovered by themselves. Saves a random share of combos plus every trade, because the full feed is about 19,000 requests a minute |
| Reconnect safely after a disconnect | Done | `sources/rfq_ws.py` | `tests/sources/test_rfq_ws.py`: drops, frozen connections, sleep, refused logins. Every outage is recorded |
| Store raw messages and normalized records | Done | `store/events.py` | Raw rows cannot be changed or deleted, and all other tables can be rebuilt from them |
| RFQs, legs, timestamps | Done | `events.db` | Tables `rfqs`, `rfq_legs` |
| Draft quote revisions | Done | `decisions.db` | Table `quotes`, one row per revision, with the reason |
| Cancellations | Done | `decisions.db` | Our own drafts only. The feed does not report other makers' cancellations |
| Expirations | Done | `decisions.db` | Inferred when no trade is reported in time. The feed does not send them |
| Executions | Done | `events.db` | Table `market_trades`, with 5,861 real ones in `sample_data/onchain` |
| Settlements | Done | `events.db` | Table `settlements`, from Polymarket's resolution data |

## 2. Pricing and correlation

| Requirement | Status | Where | Evidence |
|---|---|---|---|
| Fair probability for every leg | Done | `pricing/legs.py` | Shown by `rfqbot explain` and in each report's example |
| Model dependence between legs | Done | `pricing/scores.py`, `latent.py`, `combo.py` | Beats multiplying the legs on 580 real soccer games. No proven gain for NFL, college football or NBA |
| Explain how correlations are estimated | Done | README, "How correlations are estimated" | Fitted values and ranges are in each report |
| Fair price, quoted price, size, expected edge | Done | `pricing/quote.py`, `risk/limits.py` | 75% to 80% of real trades were within 1 cent of our fair price |
| Short explanation of each adjustment | Done | `pricing/quote.py` | `rfqbot explain <rfq_id>`. The steps add up exactly to the quote |

## 3. Inventory and risk, with $50,000

| Requirement | Status | Where | Evidence |
|---|---|---|---|
| Pending and executed exposure by market and event | Done | `risk/portfolio.py` | Tracked apart, with limits on their sum |
| Total portfolio risk | Done | `risk/scenario.py` | Average loss in the worst 1% of 10,000 simulated outcomes, with and without correlation |
| Widen, skew, reduce, reject as inventory grows | Done | `pricing/quote.py`, `risk/limits.py` | From 50%, 50%, 75% and 100% of a limit. `test_no_limit_is_ever_exceeded_by_random_requests` |

## 4. Backtest

| Requirement | Status | Where | Evidence |
|---|---|---|---|
| Replay the collected dataset | Done | `backtest/replay.py` | The live recording: 343,474 sampled requests and 16,600 trades ([report](docs/reports/live/report.html)). Also 5,861 blockchain trades |
| No future information | Done | `engine/engine.py` | `test_changing_future_results_changes_no_earlier_decision`, `test_decisions_before_a_cutoff_match_the_full_replay` |
| RFQs received, quoted, rejected, expired, executed | Done | Reports | Live: 343,474 received, 111,343 quoted, 230,757 rejected, 341,297 expired |
| Quote and execution rates | Done | Reports | Live: quote rate 32.4%. The market executed 0.048% of requests, and our fills were 0.002% of our quotes |
| Expected and realized P&L | Done | Reports | Live: expected $529, realized $771 on settled fills. Blockchain sample B: expected $357, realized -$2,410 |
| Maximum downswing and upswing | Done | Reports | Live: $1,828 and $2,687. Blockchain sample B: $2,665 and $647 |
| Inventory and correlated exposure over time | Done | Reports | Four charts, each with its CSV file |
| Results by market type and combo size | Done | Reports | |
| Sensitivity to correlation | Done | Reports | Same trades repriced, and the whole backtest rerun |

## What is left

Every requirement is met. The main open question is not in the spec: no strategy has yet shown a profit whose whole 95% range
is above zero. The live recording covers one weekend, so a longer one is the next step.
