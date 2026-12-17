# Polymarket RFQ paper-trading bot

Listens for combo (parlay) requests on Polymarket, works out what it would quote, manages a pretend $50,000 book, and
replays recorded requests to measure how it did. **It never sends a quote or an order.** The only message it can send on
the RFQ socket is the login.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). No account and no network are needed after the install.

```sh
uv sync
uv run rfqbot demo          # simulate 3,000 RFQs, backtest them, write reports/demo/report.html
uv run pytest               # run the tests
```

| Command | What it does |
|---|---|
| `rfqbot record --mock` | Record from a local mock feed that drops the connection on purpose |
| `rfqbot run` | Paper-quote on RFQs while a recorder is saving them. Run it in a second window |
| `rfqbot explain <rfq_id>` | Show each pricing step and the full history of one RFQ |
| `rfqbot report` | Backtest a recorded event log and write the HTML report |
| `rfqbot setup-credentials`, `check-live`, `record` | Connect to the real feed |
| `rfqbot import-dune <csv>` | Import real past combo trades, using [this query](queries/combo_trades.sql) |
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

The fit uses {GAMES} real finished games in `sample_data/history`. Totals lines are chosen by their price before the game. An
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

{RESULTS}

## Known limits

- **The live feed is untested.** {LIVE}
- The feed does not publish expirations or cancellations by other makers. An RFQ counts as expired when no trade is reported
  within 131 seconds of its deadline. Cancellations are cancellations of our own drafts.
- RFQs open during a disconnect are marked `UNKNOWN` and left out of the execution rate.
- Margins and limits are judgment calls, not fitted to real fills.
- The topic correlation is a default. There was not enough settled political data to estimate it.
- Past trades from Dune contain no unfilled requests, so they cannot give quote or execution rates.

## Layout

`src/rfqbot/`: `sources` (feeds), `store` (databases), `market_data`, `pricing`, `risk`, `engine`, `backtest`, `recorder.py`,
`cli.py`. Every setting is in `config.py`. The design is in `docs/superpowers/specs`, and a diagram is in
`docs/diagram/index.html`.
