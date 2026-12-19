"""Runs every backtest variant and writes one self-contained HTML report, with a section per data source."""

import csv
import json
from html import escape
from pathlib import Path

from rfqbot.backtest.calibration import compare
from rfqbot.backtest.charts import bar_chart, line_chart, money
from rfqbot.backtest.metrics import Swing, compute
from rfqbot.backtest.real_trades import fills_by_gap, load_resolved, price_check
from rfqbot.backtest.replay import replay
from rfqbot.backtest.sensitivity import full_rerun, same_trades
from rfqbot.config import Config
from rfqbot.pricing.correlation import fit
from rfqbot.store.decisions import DecisionStore
from rfqbot.store.events import EventStore
from rfqbot.types import E6

SOURCES = {
    "live": ("Recorded Polymarket RFQs",
             ("Real requests and trades recorded by this bot. Fills are estimates, because the bot never sends quotes.")),
    "dune": ("Past Polymarket combo trades",
             ("Real trades from the blockchain. Only requests that traded are on record, so quote and execution rates "
              "cannot be measured here. Leg prices are one-minute prices, because past order books are not public.")),
    "generated": ("Simulated data",
                  ("Simulated games, prices and requests. This proves the system works end to end. It says nothing about "
                   "profit on the real market.")),
    "mock": ("Simulated data, live-style recording",
             "A short recording from the local mock feed. Not real market activity."),
}
MODES = {"conservative": "Strict: must beat the trade price", "middle": "Middle: wins half of ties",
         "optimistic": "Generous: wins every tie"}
REASONS = {
    "NO_MARKET_DATA": "No price or market record", "STALE_PRICE": "Leg price too old", "WIDE_SPREAD": "Leg spread too wide",
    "NO_TWO_SIDED_BOOK": "No buyers or no sellers for a leg", "IN_PLAY": "Game already started", "CLOSED": "Market closed",
    "ALREADY_SETTLED": "A leg has already settled",
    "IMPOSSIBLE_COMBO": "Legs cannot all win", "INCONSISTENT_PRICES": "Leg prices contradict each other",
    "MISSING_SIBLING": "Winner market price missing", "AMBIGUOUS_TEAMS": "Teams could not be matched",
    "UNSUPPORTED_COMBO": "No sound model for these legs together", "TOO_MANY_LEGS": "Too many legs",
    "PRICE_OUT_OF_RANGE": "Quote would be outside 0 to 1", "NO_EDGE": "No margin is expected to make money", "REQUEST_TOO_SMALL": "Request under $1",
    "LIMIT_RFQ": "Limit per request", "LIMIT_MARKET": "Market limit", "LIMIT_EVENT": "Event limit", "LIMIT_THEME": "Theme limit",
    "LIMIT_TOTAL": "Total limit", "LIMIT_CASH": "Not enough free cash",
    "LIMIT_EXPECTED_SHORTFALL": "Portfolio loss limit", "LIMIT_DAILY_LOSS": "Daily loss stop",
}
CSS = """
:root{color-scheme:light dark;--bg:light-dark(#fff,#191919);--ink:light-dark(#191919,#efefef);
--soft:light-dark(#666,#9c9c9c);--line:light-dark(#e4e4e4,#333);--s1:light-dark(#257de0,#338ced);
--s2:light-dark(#f47230,#e76624);--s3:light-dark(#00b894,#00a888)}
*{box-sizing:border-box}body{margin:0 auto;max-width:980px;padding:32px 20px 80px;background:var(--bg);color:var(--ink);
font:16px/1.55 system-ui,sans-serif}h1{font-size:34px;line-height:1.1;margin:0 0 8px}h2{font-size:26px;margin:56px 0 4px}
h3{font-size:17px;margin:32px 0 8px}p{max-width:70ch}a{color:inherit}.soft,figcaption{color:var(--soft);font-size:14px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:18px;margin:20px 0}
.tiles div span{display:block;color:var(--soft);font-size:14px}.tiles b{font-size:25px;font-weight:600}
table{border-collapse:collapse;width:100%;font-size:14.5px}th,td{padding:7px 14px 7px 0;border-bottom:1px solid var(--line);
text-align:right;font-variant-numeric:tabular-nums;vertical-align:top}th{color:var(--soft);font-weight:500}
th:first-child,td:first-child,td.text,th.text{text-align:left}.scroll{overflow-x:auto}figure{margin:0}
svg{display:block;width:100%;min-width:560px;height:auto;font-size:12px}svg text{fill:var(--soft)}svg .ink{fill:var(--ink)}
.grid{stroke:var(--line)}.axis{stroke:var(--soft)}.limit{stroke:var(--soft);stroke-width:1.5;stroke-dasharray:6 4}
polyline{fill:none;stroke-width:2;stroke-linejoin:round}.s1{stroke:var(--s1)}.s2{stroke:var(--s2)}.s3{stroke:var(--s3)}
.f1{fill:var(--s1)}.f2{fill:var(--s2)}.f3{fill:var(--s3)}.hit{fill:transparent}.hit:hover{fill:var(--line);opacity:.5}
"""


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3%}" if 0 < x < 0.01 else f"{x:.1%}"


def _table(header: list[str], rows: list[list], text: tuple[int, ...] = ()) -> str:
    def cell(tag, i, value):
        return f'<{tag}{" class=text" if i in text else ""}>{escape(str(value))}</{tag}>'
    head = "".join(cell("th", i, h) for i, h in enumerate(header))
    body = "".join("<tr>" + "".join(cell("td", i, v) for i, v in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _tiles(items: list[tuple[str, str]]) -> str:
    return '<div class="tiles">' + "".join(f"<div><span>{escape(k)}</span><b>{escape(v)}</b></div>"
                                           for k, v in items) + "</div>"


def _swing(s: Swing) -> str:
    return f"{money(s.amount_e6 / E6)} ({s.pct:.1%})"


def _breakdown(rows: list[dict]) -> str:
    return _table(["Group", "Received", "Quoted", "Filled", "Settled", "Expected P&L", "Realized P&L"],
                  [[r["group"], r["received"], r["quoted"], r["filled"], r["settled"], money(r["expected"]),
                    money(r["realized"])] for r in rows])


def _true_edge(events: EventStore, store: DecisionStore, run: str, source: str) -> float | None:
    """What our fills were really worth, which only a simulation can tell us."""
    sql = "SELECT payload FROM raw_messages WHERE kind = 'simulation_truth' AND source = ?"
    truth = {d["rfq_id"]: d["prob"] for d in (json.loads(r[0]) for r in events.db.execute(sql, (source,)))}
    if not truth:
        return None
    return sum(f["shares_e6"] / E6 * (truth[f["rfq_id"]] if f["side"] == "YES" else 1 - truth[f["rfq_id"]])
               - f["cost_e6"] / E6 for f in store.rows("fills", run))


def _example(events: EventStore, store: DecisionStore, run: str) -> str:
    """One real decision, step by step. Prefers a filled quote with a visible correlation effect."""
    quotes = [q for q in store.rows("quotes", run) if q["action"] == "QUOTE" and q["in_time"]]
    if not quotes:
        return "<p>No quotes were made.</p>"
    filled = {f["rfq_id"] for f in store.rows("fills", run)}
    q = max(quotes, key=lambda q: (q["rfq_id"] in filled, q["fair_hi_e6"] - q["fair_lo_e6"] >= 1_000,
                                   abs(q["fair_e6"] - q["independent_e6"])))
    rows, price = [["Legs multiplied as if independent", "", f"{q['independent_e6'] / E6:.4f}", ""]], q["independent_e6"]
    for a in json.loads(q["adjustments"]):
        price += a["amount_e6"]
        rows.append([a["name"].replace("_", " ").capitalize(), f"{a['amount_e6'] / E6:+.4f}", f"{price / E6:.4f}",
                     a["reason"]])
    facts = (f"Quoted {q['quote_e6'] / E6:.3f} for {q['shares_e6'] / E6:,.1f} shares. Most we could lose: "
             f"{money(q['loss_e6'] / E6)}. Expected edge: ${q['expected_edge_e6'] / E6:,.2f}. "
             f"Risk response: {q['response'].lower()}, with the tightest limit {q['usage']:.0%} used.")
    probs = json.loads(q["leg_probs"])
    marks = ",".join("?" * len(probs))
    names = dict(events.db.execute(f"SELECT leg_id, question || ': ' || outcome FROM markets WHERE leg_id IN ({marks})",
                                   tuple(probs)))
    legs = _table(["Leg", "Chance of this leg"], [[names[k], f"{p:.1%}"] for k, p in probs.items()])
    return f"<p>{facts}</p>" + legs + "<br>" + _table(["Step", "Change", "Price", "Why"], rows, text=(3,))


def _section(events: EventStore, store: DecisionStore, cfg: Config, out: Path, source: str, extra_history) -> str:
    title, note = SOURCES.get(source, (source, ""))
    print(f"  {title}: main backtest", flush=True)
    runs = {mode: replay(events, store, cfg, sources=[source], fill_mode=mode, extra_history=extra_history)
            for mode in MODES}
    outside, feed = frozenset(events.trade_only_ids(source)), events.feed_totals(source)
    results = {mode: compute(store, r.run, source == "dune", outside, feed) for mode, r in runs.items()}
    base_run, m = runs["conservative"], results["conservative"]
    c, rates, pnl, shots = m["counts"], m["rates"], m["pnl"], m["snapshots"]
    times = [s["ms"] for s in shots]

    def column(field: str) -> list[float]:
        return [s[field] / E6 for s in shots]

    parts = [f'<section id="source-{source}"><h2>{escape(title)}</h2><p class="soft">{escape(note)}</p>']
    if outside:
        parts.append(
            f"<p>The whole feed carried {feed[0] if feed else 0:,} requests and {feed[1] if feed else 0:,} trades, too many to save in full. "
            f"This recording keeps a random sample of {c['received']:,} requests, and every other request that traded. Requests received, "
            "quoted, rejected and expired come from the random sample. Fills and profit come from all "
            f"{c['trades']:,} trades, {c['trades_quoted']:,} of which we had quoted. For {c['trades_unpriced']:,} we had no recent price on record. The execution rate compares all our fills with the "
            "quotes we would have made on the whole feed, so it is an estimate. Quotes on requests that were not saved do not "
            "use up any limits here, so pending exposure is lower than it would be live.</p>")
    if not c["filled"]:
        parts.append("<p><b>No paper fills under the strict rule</b>, so profit figures are zero by definition.</p>")
    parts.append(_tiles([
        ("RFQs received", f"{c['received']:,}"), ("Quoted", f"{c['quoted']:,}"), ("Rejected", f"{c['rejected']:,}"),
        ("Expired", f"{c['expired']:,}"), ("Executed by the market", f"{c['trades']:,}"),
        ("Filled by us", f"{c['filled']:,}"), ("Quote rate", _pct(rates["quote"])),
        ("Execution rate", _pct(rates["fill"])), ("Expected P&L", money(pnl["expected"])),
        ("Realized P&L", money(pnl["realized"])), ("Maximum downswing", _swing(m["downswing"])),
        ("Maximum upswing", _swing(m["upswing"]))]))
    interval = pnl["interval"]
    spread = (f"The 95% range for realized P&L is {money(interval[0])} to {money(interval[1])}." if interval
              else "There are too few settled events for a range on realized P&L.")
    parts.append(
        f"<p>Execution rate is our fills divided by quoted RFQs whose outcome is known. The market as a whole executed "
        f"{_pct(rates['market_execution'])} of RFQs. {c['late']} quotes were late, {c['cancelled']} were cancelled in time, "
        f"{c['unknown']} RFQs have an unknown outcome because the feed was down, and {c['still_open']} were still open at "
        f"the end. {c['settled']} of {c['filled']} fills have settled: we expected {money(pnl['expected_on_settled'])} on "
        f"those and got {money(pnl['realized'])}. {spread}</p>")

    true_edge = _true_edge(events, store, base_run.run, source)
    parts.append(
        "<p><b>Expected P&L is optimistic.</b> We win an RFQ when our price is better than everyone else's, and that happens "
        "more often when our price is wrong. This is the winner's curse, and expected P&L does not correct for it."
        + (f" Because this data is simulated, we can check: by the true odds of the simulation, these fills were worth "
           f"{money(true_edge)}, against the {money(pnl['expected'])} our model expected. The rest of the gap to realized P&L is "
           "luck." if true_edge is not None and c["filled"] else "") + "</p>")
    parts.append("<h3>Results under each fill assumption</h3>" + _table(
        ["Assumption", "Fills", "Execution rate", "Expected P&L", "Realized P&L", "Downswing"],
        [[MODES[k], r["counts"]["filled"], _pct(r["rates"]["fill"]), money(r["pnl"]["expected"]),
          money(r["pnl"]["realized"]), _swing(r["downswing"])] for k, r in results.items()]))
    if times:
        parts.append(line_chart(out, f"{source}_equity.csv", "Portfolio value over time (cash plus open positions at model value)", times,
                                {"Portfolio": column("equity_e6")}, zero=False))
        parts.append(line_chart(out, f"{source}_inventory.csv", "Inventory over time", times,
                                {"Executed": column("locked_e6"), "Pending": column("pending_e6")}))
        largest: dict[int, dict[str, float]] = {}
        for e in store.rows("exposures", base_run.run):
            row = largest.setdefault(e["ms"], {})
            row[e["kind"]] = max(row.get(e["kind"], 0), (e["pending_e6"] + e["executed_e6"]) / E6)
        hours = sorted(largest) or times[:1]
        parts.append(line_chart(
            out, f"{source}_event_exposure.csv", "Correlated exposure over time: largest single event", hours,
            {"Largest event": [largest.get(t, {}).get("event", 0.0) for t in hours],
             "Largest theme": [largest.get(t, {}).get("theme", 0.0) for t in hours]},
            limit=("Event limit", cfg.limit_event)))
        parts.append(line_chart(
            out, f"{source}_shortfall.csv", "Average portfolio loss in the worst 1% of simulated outcomes", times,
            {"Our correlations": column("es_e6"), "No correlation": column("es_independent_e6")}, limit=("Limit", cfg.limit_expected_shortfall)))
        parts.append("<p class='soft'>\"No correlation\" shuffles every leg's outcomes separately. It can be higher or lower, "
                     "because links between legs add risk to some positions and offset others.</p>")

    if source in ("live", "dune"):
        parts.append(_real_prices(out, source, price_check(store, base_run.run, load_resolved(events, source)),
                                  fills_by_gap(store, base_run.run)))

    names = {"market_type": "Results by market type", "bet_type": "Results by bet type",
             "combo_size": "Results by combo size", "same_game": "Same game against separate games"}
    parts += [f"<h3>{names[k]}</h3>{_breakdown(rows)}" for k, rows in m["breakdowns"].items()]
    parts.append("<h3>Why RFQs were rejected</h3>" + _table(
        ["Reason", "RFQs"], [[REASONS.get(k, k), n] for k, n in m["reject_reasons"].items()]))

    print(f"  {title}: sensitivity to correlation", flush=True)
    fixed = same_trades(events, store, base_run.run, cfg, [source], extra_history)
    rerun = full_rerun(events, cfg, [source], extra_history, outside=outside)
    parts.append("<h3>Sensitivity to correlation</h3><p>First, the same trades repriced under other correlations. If "
                 "expected profit falls sharply, the edge depends on the correlation estimate.</p>")
    parts.append(bar_chart(out, f"{source}_same_trades.csv", "Expected P&L on the same trades",
                           [(r["case"], round(r["expected"], 2)) for r in fixed]))
    parts.append("<p>Second, the whole backtest repeated, so quotes, fills and inventory all change.</p>")
    parts.append(bar_chart(out, f"{source}_rerun.csv", "Realized P&L after a full rerun",
                           [(r["case"], round(r["realized"], 2)) for r in rerun]))
    parts.append(_table(["Correlation", "Quoted", "Fills", "Expected P&L", "Realized P&L", "Downswing"],
                        [[r["case"], r["quoted"], r["fills"], money(r["expected"]), money(r["realized"]),
                          money(r["downswing"])] for r in rerun]))
    parts.append("<h3>How correlations are estimated</h3><p>For finished games we know the last price before the start and "
                 "the result of each leg. We find the strength of the link that makes the observed pairs of results most "
                 "likely, then pull it toward a cautious default when there are few games. The range comes from resampling "
                 "games. Refits happen at each UTC midnight and use only results known by then.</p>")
    table = base_run.model.table()
    if table:
        keys = list(table[0])
        parts.append(_table([k.replace("_", " ") for k in keys],
                            [[f"{r[k]:.3f}" if isinstance(r[k], float) else r[k] for k in keys] for r in table]))
    else:
        parts.append("<p>No game had two settled legs yet, so defaults were used.</p>")
    parts.append("<h3>Example quote</h3>" + _example(events, store, base_run.run) + "</section>")
    return "".join(parts)


def _real_prices(out: Path, source: str, rows: list[dict], gaps: list[dict]) -> str:
    if not rows:
        return ""
    with open(out / f"{source}_price_check.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return ("<h3>Our prices against real trades and real results</h3><p>For every combo we quoted that is now decided. "
            "\"Really paid\" is the average payout per $1 share, so a good price is close to it. Gain is how much closer our "
            "price was to the results than multiplying the legs, in squared error. It is convincing only if its whole "
            f"95% range is above zero. {_pct(rows[0]['within_1c'])} of these trades were within 1 cent of our fair price.</p>"
            + _table(
                ["Combos", "Number", "Events", "Really paid", "Our fair price", "Multiplied legs", "Traded at", "Gain",
                 "95% range"],
                [[r["group"], r["combos"], r["events"], *(f"{r[k]:.3f}" for k in ("paid", "ours", "multiplied", "traded")),
                  f"{r['gain']:+.4f}", f"{r['gain_lo']:+.4f} to {r['gain_hi']:+.4f}"] for r in rows])
            + f'<p class="soft">Data: <a href="{source}_price_check.csv">{source}_price_check.csv</a></p>'
            + "<h3>Where our fills came from</h3><p>We win when our price beats the maker who really traded. If that maker "
            "charged much more than our fair price, they may have known something we did not. Profit covers settled fills.</p>"
            + _table(["The real maker charged over our fair price", "Combos", "Our fills", "Settled", "Expected P&L",
                      "Realized P&L"],
                     [[g["gap"], g["combos"], g["fills"], g["settled"], money(g["expected"]), money(g["realized"])]
                      for g in gaps]))


def _real_check(out: Path, rows: list[dict], cfg: Config, history) -> str:
    """Forecast check on finished real games. It needs no RFQs."""
    if not rows:
        return ""
    results = compare(rows)
    with open(out / "real_games_check.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    model = fit(history, 2**62, cfg).table()
    keys = list(model[0]) if model else []
    return (
        '<section id="real-check" data-csv="real_games_check.csv"><h2>Correlation check on real games</h2><p>This part uses '
        "real Polymarket prices from before each game and real results. Each pair of legs is priced twice: by the model, and "
        "by simply multiplying the legs. The model only uses games that finished earlier. A positive gain means the model "
        "forecast better, and the gain is convincing only if its whole 95% range is above zero.</p>" + _table(
            ["Pair", "Games", "Really happened", "Model said", "Multiplying said", "Gain (log loss)", "95% range"],
            [[r["group"], r["games"], _pct(r["hit_rate"]), _pct(r["model"]), _pct(r["independent"]), f"{r['gain']:+.4f}",
              f"{r['gain_lo']:+.4f} to {r['gain_hi']:+.4f}"] for r in results])
        + "<h3>Correlations fitted on all of these games</h3>" + _table(
            [k.replace("_", " ") for k in keys],
            [[f"{r[k]:.3f}" if isinstance(r[k], float) else r[k] for k in keys] for r in model])
        + '<p class="soft">Data: <a href="real_games_check.csv">real_games_check.csv</a></p></section>')


def build_report(events: EventStore, store: DecisionStore, cfg: Config, out: Path, extra_history=(),
                 real_games: list[dict] = ()) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    found = {r[0] for r in events.db.execute("SELECT DISTINCT source FROM rfqs")}
    order = [s for s in SOURCES if s in found] + sorted(found - set(SOURCES))
    real = bool(found & {"live", "dune"})
    intro = ("Paper trading only. The bot never sends a quote or an order." if real else
             "Paper trading only. <b>No real RFQs have been recorded yet</b>, so treat every profit figure as a "
             "test of the software, not as evidence of an edge.")
    sections = "".join(_section(events, store, cfg, out, s, extra_history if s in ("live", "dune") else ()) for s in order)
    html = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f"<title>RFQ bot backtest</title><style>{CSS}</style></head><body><h1>RFQ bot backtest</h1><p>{intro} "
            f"Starting capital is {money(cfg.starting_cash_e6 / E6)}. Each data source has its own section and they are "
            f"never added together.</p>{sections or '<p>No RFQs have been recorded.</p>'}"
            f"{_real_check(out, real_games, cfg, extra_history)}</body></html>")
    path = out / "report.html"
    path.write_text(html)
    return path
