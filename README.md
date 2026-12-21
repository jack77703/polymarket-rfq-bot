# Polymarket RFQ paper-trading bot

Listens for combo (parlay) requests on Polymarket, works out what it would quote, manages a pretend $50,000 book, and
replays recorded requests to measure how it did. **It never sends a quote or an order.** The only message it can send on
the RFQ socket is the login.

## Summary

**What it does.** Records the live request feed, prices each combo with a model of how its legs are linked, sizes the quote
against risk limits, and replays recordings through the same engine that runs live.

**What happened on the live feed.** Over 28 hours (19 to 21 December 2026) the feed carried 34 million requests and 16,600
trades. Replaying a random 1% of the requests and every trade, the bot quoted 32% of requests. Most of the rest were for
games already under way. It would have won 204 trades. On the 147 that settled it expected $529 and made $771, but the 95%
range is -$2,174 to $3,674, so this does not show an edge.

**What happened on blockchain trades.** Replaying 2,888 real trades from the Polygon blockchain, from the week before, it
quoted 47% and won 98. It expected to make $357 on the settled ones and lost $2,410 (95% range -$5,259 to -$310).

**What I learned**
- **Prices were mostly right.** 75% to 84% of real trades were within 1 cent of our fair price.
- **Winning is the hard part.** We win mostly when other makers ask for much more than our fair price. On the blockchain
  samples those makers were usually right, which points to adverse selection. On the live feed the same kind of fill made money.
  Neither sample is big enough to settle it.
- **Links between legs matter.** On live same-game combos our price beat multiplying the legs (95% range of the gain +0.0051 to
  +0.0196), and so did the soccer score model on finished games. For the NFL, NBA and college football alone there is no proven
  gain yet.
- **Learned margins and a recalibrated price** lost less in tests, but none is proven to make money.

**Where to look first:** [results](#results), [how correlations are estimated](#how-correlations-are-estimated),
[known limits](#known-limits), [what production would need](#what-production-would-need), and [CHECKLIST.md](CHECKLIST.md), which
maps each requirement to its evidence.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). No account and no network are needed after the install.

```sh
uv sync
uv run rfqbot demo          # simulate 3,000 RFQs and write reports/demo/report.html (about 5 minutes)
uv run rfqbot demo --rfqs 500 --days 4   # a quicker version
uv run pytest               # run the tests
```

| Command | What it does |
|---|---|
| `rfqbot record --mock` | Record from a local mock feed that drops the connection on purpose |
| `rfqbot run` | Paper-quote on RFQs while a recorder is saving them. Run it in a second window |
| `rfqbot league` | Paper trade five pricing strategies side by side on a recording. See [Trying other models](#trying-other-models) |
| `rfqbot explain <rfq_id>` | Show each pricing step and the full history of one RFQ |
| `rfqbot report` | Backtest a recorded event log and write the HTML report |
| `rfqbot setup-credentials`, `check-live`, `record` | Connect to the real feed |
| `rfqbot fetch-trades` | Download a sample of real combo trades from the Polygon blockchain. No account needed |
| `rfqbot import-dune <csv>` | Add leg prices and results to those trades. Also accepts [this Dune query](queries/combo_trades.sql) |
| `rfqbot archive` | Save an event log as one small file that can be shared |
| `rfqbot fetch-history` | Download finished games for the correlation estimate |

## How it works

```
RFQ feed ─┐
Order books ─┤                          ┌─ live ──┐
Market list ─┼─> recorder ─> events.db ─┤         ├─> engine ─> decisions.db ─> report
Results ─────┘                          └─ replay ┘
                engine: leg prices ─> combo price ─> risk check ─> draft quote ─> paper fill ─> portfolio
```

- The **recorder** only records. It saves each raw message before parsing it, so a pricing crash or a parsing bug cannot
  lose data.
- The **engine** reads time only from events. Live and replay use the same code, so the same events give the same decisions.
- After a restart, the engine rebuilds its state from the event log.

## Pricing

**One leg.** The fair probability is the order book midpoint, leaning toward the side with less depth. Its uncertainty grows
with the spread, the age of the book and thin depth. Legs with a one-sided, wide or old book, or whose game has started, are
rejected.

**Legs in the same soccer game** are priced on a table of final scores. The table starts as a Poisson model with a low-score
correction, and is then adjusted until it agrees with the market price of every leg and of the winner market. The combo price
is the total probability of the scores where every leg wins. Logical links therefore come out exactly: "both teams score"
already implies "over 1.5", and contradicts "under 1.5".

**Legs in the same NFL, college football or NBA game** use a Gaussian copula on two quantities, the favorite's margin and total
points. The link fades to zero as the game approaches a coin flip, because then neither side is a favorite.

**Political markets with a shared topic** use a default correlation of 0.3, with a range of 0 to 0.6. Different games are
treated as independent.

**Combinations with no sound model are rejected**, for example player props mixed with the same game's result.

### How correlations are estimated

1. For each finished game, take the last price before the start and the result of each leg.
2. Find the link strength that makes the joint results most likely, given those prices.
3. Pull it toward a cautious default when there are few games: weight `n / (n + 200)`.
4. Resample whole games to get a range. The range sets part of the quote's margin.
5. Refit at each UTC midnight, using only results known by then.

The fit uses 1,091 real finished games in `sample_data/history`. Totals lines are chosen by their price before the game. An
earlier version used the most traded line, which leaked results: a 6.5 line is busy only when many goals are scored.

### From fair price to quote

Every step is stored with its size and reason: independent price, correlation, base margin, leg uncertainty, correlation
uncertainty, leg count, inventory width, inventory skew, rounding. They add up exactly to the quote.

## Risk

| Limit on possible loss | Amount |
|---|---|
| One RFQ | $500 |
| One market | $1,500 |
| One event | $2,500 |
| One topic | $5,000 |
| Whole book | $30,000 |
| Average loss in the worst 1% of simulated outcomes | $5,000 |
| Fall in value since UTC midnight | $2,500, then no new quotes |

Market, event, topic and whole-book limits count pending quotes as if all of them will fill. As the fullest limit fills up:
below 50% the bot quotes normally, from 50% it **widens** and **skews**, from 75% it also **reduces** size, and at the limit
it **rejects**. A trade that lowers simulated risk gets a better price.

## Paper fills

The bot never sends quotes, so fills are inferred. If the feed reports that an RFQ traded, and our last quote ready by the
deadline was better for the requester than the trade price, we count a fill at our own price. The main results need us to
win by at least one tick. The report also shows two looser rules for ties.

This is an estimate. A trade can blend several makers' prices. Beating real makers often may also mean our price is wrong,
so the report compares expected with realized profit on our fills.

## Results

Reports with charts, to download and open in a browser: [live feed](docs/reports/live/report.html),
[blockchain trades](docs/reports/real_b/report.html), [blockchain trades, first sample](docs/reports/real_a/report.html) and
[simulated RFQs](docs/reports/simulated/report.html). [CHECKLIST.md](CHECKLIST.md) maps each requirement to its evidence.

**Live feed.** Recorded by `rfqbot record --keep-trades` from 21:00 UTC on 19 December to 01:00 UTC on 21 December 2026, then
replayed with `rfqbot report`. The feed carried 34,294,238 requests and 16,612 trades. The recording keeps a random 1% of
requests, which give the counts and rates, and every request that traded, which give the fills and profit.

| Measure | Result |
|---|---|
| Requests in the random sample | 343,474 |
| Quoted, rejected | 111,343 (32.4%), 230,757 |
| Main reasons for rejecting | Game already started 173,392, no buyers or sellers for a leg 23,365, leg spread too wide 19,046 |
| Expired, executed by the market | 341,297, 0.048% of requests |
| Real trades replayed, of which we had quoted | 16,600, 7,230 |
| Real trades within 1 cent of our fair price | 84% |
| Our fills, settled | 204, 147 |
| Our execution rate | 0.002% of quotes |
| Expected P&L, all fills and settled fills | $840, $529 |
| **Realized P&L** | **$771** |
| 95% range | -$2,174 to $3,674 |
| Maximum downswing, upswing | $1,828 (3.6%), $2,687 (5.5%) |

The execution rate is tiny because the bot only wins when it beats the maker who really traded, and only 0.048% of requests
trade at all. The profit is not significant. $1,226 of it came from 12 esports fills.

Where our fills came from tells a different story from the blockchain samples below. When the real maker charged more than
5 cents over our fair price, our 49 settled fills made $831 instead of losing. Fills against makers 2 to 5 cents above us
roughly broke even (-$19 on 94).

In same-game combos our fair price was closer to the results than multiplying the legs (gain +0.0133, 95% range +0.0051 to
+0.0196, 705 combos in 92 events). This is the first live evidence that the correlation model helps.

Turning correlation down hurt. Rerunning the whole replay with no correlation lost $4,411, and at half strength it lost $3,667,
against $771 at full strength and $1,130 at 1.5 times. With no correlation the bot lost more than $2,500 in a day, so the daily
loss limit stopped 25,189 quotes. At full strength that limit never triggered. One weekend is not enough to call this proven.

Caveats: the feed dropped twice on 20 December, for 17 and 70 seconds, and reconnected by itself. 1,526 requests from those
gaps have an unknown outcome and are left out of the rates. Requests outside the sample are priced but do not reserve capital,
so pending exposure is lower than it would be live. 159 trades had no recent leg price on record.

**Blockchain trades.** 5,861 real trades from 12 to 18 December 2026, read from the Polygon blockchain, with the leg prices
from just before each trade and the real results.

| | Sample A | Sample B |
|---|---|---|
| Trades replayed | 2,973 | 2,888 |
| Quoted | 1,434 (48%) | 1,356 (47%) |
| Real trades within 1 cent of our fair price | 75% | 80% |
| Our fills, settled | 119, 107 | 98, 90 |
| Expected P&L on settled fills | $228 | $357 |
| **Realized P&L** | **-$1,786** | **-$2,410** |
| 95% range | -$3,928 to $216 | -$5,259 to -$310 |
| Maximum downswing, upswing | $2,416, $398 | $2,665, $647 |

**The bot would have lost money, most likely to better informed makers.** Its prices usually agree with the market. But a maker only wins the
requests where it is cheaper than everyone else, and 197 of the 217 fills were ones where the real maker charged at least 2
cents more than our fair price. Those makers probably had fresher information. That would be adverse selection, costing more
than the margin we charge. It fits the evidence, but the samples are too small to rule out other causes. The correlation setting does not change this: the loss is similar in every sensitivity run.

What I would try next, on new data: live order books instead of one-minute prices, so that wide or moving markets are refused;
no quotes in the last minutes before a start; and a wider margin for esports and tennis, where the losses were largest. None of
this was tuned on these results, because it would make the backtest look better than it is.

Sample A exposed a bug: Polymarket gives no game ID to corner markets and some winner markets, so the bot treated them as separate
games. Sample B was collected after finding it, from other time slots in the same week, to test the fix on unseen trades. In
same-game combos the model beat multiplying the legs in sample A (95% range of the gain +0.0018 to +0.0303). Sample B points the
same way but is not conclusive (-0.0018 to +0.0230).

To repeat it offline: `uv run rfqbot report --db sample_data/onchain/trades_b.jsonl.gz --out reports/real`

**Real games: does the correlation model help?** For 1,091 finished games we priced pairs of legs from pre-game prices and
compared the forecasts with the results. The model used only games that had finished earlier.

| Pairs | Games | Happened | Model | Multiplying the legs | Forecast gain, 95% range |
|---|---|---|---|---|---|
| Soccer, all | 580 | 21.4% | 21.9% | 20.1% | +0.0029 to +0.0092 |
| Soccer, both teams score + over | 580 | 42.1% | 42.2% | 30.4% | +0.0093 to +0.0502 |
| NFL, winner + over | 182 | 29.7% | 22.6% | 22.8% | -0.0108 to +0.0039 |
| College football, winner + over | 133 | 21.8% | 21.5% | 21.7% | -0.0068 to +0.0155 |
| NBA, winner + over | 196 | 29.1% | 22.1% | 22.6% | -0.0137 to +0.0095 |

The soccer model is clearly better than assuming independence. For the other sports there is **no evidence of a benefit yet**,
and both forecasts were too low for the NFL and NBA.

**Simulated RFQs (`rfqbot demo`).** This tests the software, not the strategy.

| Measure | Result |
|---|---|
| Received, quoted, rejected, late, cancelled | 3,000, 2,724, 163, 62, 51 |
| Market executed, expired, unknown | 1,761, 1,238, 1 |
| Quote rate, execution rate | 90.8%, 18.5% |
| Our fills | 503 |
| Expected P&L from the model | $1,126 |
| Worth of the same fills at the simulator's true odds | $703 |
| Realized P&L, 95% range | -$51 (-$4,246 to $3,338) |
| Maximum downswing, upswing | $1,848 (3.7%), $1,533 (3.1%) |

The model overstates its edge by about a third. That is the winner's curse: we win more often when our price is wrong. Realized
P&L is mostly luck at this sample size, as the wide range shows.

## Trying other models

`uv run rfqbot league --db data/live_full.db` paper trades five strategies on the same recording while it grows. Each has
its own $50,000. Nothing is ever sent to Polymarket, and the main reports always use the current bot.

| Strategy | What changes |
|---|---|
| `current` | Nothing. This is the bot described above |
| `recalibrated` | Corrects our fair price by how similar prices turned out before |
| `win_logistic` | Picks the margin with the best chance of winning times profit, using logistic regression |
| `win_trees` | The same, with gradient boosted trees |
| `careful` | Also subtracts what we expect to lose to better informed traders, and refuses if nothing is left |

They learn from 2,790 real trades and are refitted at each UTC midnight, on trades made and results known before it.

`uv run python experiments/compare_models.py` tests the ideas on the real trades, each day using only earlier days
(1,768 test trades, 234 events, strict fills, no inventory limits):

| Method | Fills | P&L | 95% range |
|---|---|---|---|
| Current bot | 144 | -$4,011 | -$7,931 to -$896 |
| Current bot, recalibrated fair price | 262 | $178 | -$1,554 to $1,848 |
| Win chance, logistic | 85 | -$1,299 | -$2,647 to -$94 |
| Win chance, trees | 84 | -$827 | -$2,079 to $257 |
| Careful | 0 | $0 | no trades |

No method is proven to make money. Recalibrating the fair price did best, but its range includes losses as large as its
gains, and we picked it out after looking at several methods, so it needs new data to confirm it. The learned margins lose
less mainly because they trade less.

When the real maker charged at least 5 cents more than our fair price, the results moved against us by 16.6 cents on
average, about the same as the maker's extra charge (16.1 cents). In other words, the maker was right and we were wrong.

## Known limits

- **The live recording is short.** It covers 28 hours over one weekend, so it cannot show how results change from week to week.
  Two real disconnects on 20 December recovered by themselves; other reconnect cases are tested on a mock server.
- The live feed sends about 19,000 requests a minute but only about 10 trades. `rfqbot record` therefore saves every message for a
  random 1 in 100 combos (`--share`), and a count of everything it skipped.
- `rfqbot record --keep-trades` also saves every other request that traded, with the prices known when it arrived. Which requests will
  trade is not known in advance, so everything waits about two minutes and is then saved in its original order. Because traded
  requests are picked after the fact, the report uses only the random sample for counts and rates, and all trades for fills and
  profit.
- The feed does not publish expirations or cancellations by other makers. An RFQ counts as expired when no trade is reported
  within 131 seconds of its deadline. Cancellations are cancellations of our own drafts.
- RFQs open during a disconnect are marked `UNKNOWN` and left out of the execution rate.
- The soccer low-score correction sits at the edge of its allowed range before shrinking, so treat it as rough.
- If a trade is reported after its RFQ expired, the capital is no longer reserved. The fill then counts only if it still fits
  every limit. Otherwise it is logged as `NOT_FILLED`. This never happened in the demo.
- Open quotes are revised when a leg price moves, but not when only our inventory changes.
- Pending quotes count in full toward every exposure limit, but at 35% toward the simulated worst-case limit.
- Margins and limits are judgment calls, not fitted to real fills.
- The topic correlation is a default. There was not enough settled political data to estimate it.
- The blockchain holds only requests that traded, so expiry and execution rates on real data come from the live feed only.
- In the live replay, requests outside the random sample do not reserve capital, so pending exposure is understated.
- Past order books are not public, so real trades are priced from one-minute prices with an assumed uncertainty. The request time
  is assumed to be 5 seconds before the trade.
- Both real samples come from the same week, so they are not two independent tests.

## What production would need

This is a paper-trading project. Before it could quote for real, I would add:

- **Speed.** Makers have about 0.3 seconds to answer. I would move the feed, the order books and the quoting path to Rust, and keep
  Python for research, model fitting and reports. The event log is a clean boundary between the two.
- **Quoting and real fills.** Signed quotes, confirmations, and reconciling our positions with the exchange. Real fills would replace
  the estimated ones, which are the weakest part of this backtest.
- **Safety.** A kill switch, hard limits checked outside the pricing code, and quotes withdrawn as soon as prices go stale.
- **Monitoring.** Alerts on feed gaps, stale books, quote delay, and results drifting away from expected profit.
- **Scale.** The feed sends about 19,000 requests a minute and this version samples them. Pricing them all needs shared caches for leg
  prices and game models, and storage built for that volume instead of SQLite.
- **Proof.** A profit on unseen data with the whole 95% range above zero, then very small real quotes.

## Layout

`src/rfqbot/`: `sources` (feeds), `store` (databases), `market_data`, `pricing`, `risk`, `engine`, `backtest`, `recorder.py`,
`cli.py`. Every setting is in `config.py`. The design is in `docs/superpowers/specs`, and a diagram is in
`docs/diagram/index.html`.
