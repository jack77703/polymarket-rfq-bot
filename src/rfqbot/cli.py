"""Command line entry point."""

import argparse
import asyncio
import contextlib
import fcntl
import json
import logging
import os
import signal
import sys
import time
from collections import Counter
from pathlib import Path

from rfqbot.credentials import login_options, prompt_for_env, read_env, write_env
from rfqbot.sources.rfq_ws import LIVE_URL, AuthFailed, RecorderFailed, RfqFeed

ENV = Path(".env")
PAST_TRADES = Path(__file__).parents[2] / "sample_data/onchain/quoted_trades.jsonl.gz"  # for learning margins
HISTORY = Path(__file__).parents[2] / "sample_data/history"  # real finished games


@contextlib.contextmanager
def single_writer(db: Path, doing: str = "recording"):
    """Only one program at a time may write this file or folder."""
    db.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{db}.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{db} is already {doing} in another window") from None
        yield


def _open_recorder(db: Path, client, source: str, stream_factory=None, share: float = 1.0,
                   keep_trades: bool = False):
    from rfqbot.recorder import Recorder
    from rfqbot.sources.normalize import NORMALIZERS
    from rfqbot.store.events import EventStore

    recorder = Recorder(EventStore(db, NORMALIZERS), client, source, share=share, keep_trades=keep_trades)
    if stream_factory:
        recorder.stream = stream_factory(recorder)
    return recorder


def _print_summary(recorder) -> None:
    for name, count in recorder.summary().items():
        print(f"  {name:<16} {count:>9,}")


async def _find_login():
    """Try each possible wallet type once and remember the one that works."""
    env = read_env(ENV)
    for creds in login_options(env):
        feed = RfqFeed(LIVE_URL, creds, lambda *a: None, lambda *a: None)
        task = asyncio.create_task(feed.run())
        try:
            async with asyncio.timeout(40):
                while feed.last_alive_ms is None and not task.done():
                    await asyncio.sleep(0.1)
            if task.done():
                task.result()
            write_env(ENV, {**env, "SIGNATURE_TYPE": str(creds.signature_type)})
            return creds
        except AuthFailed as exc:
            print(f"Login as wallet type {creds.signature_type} was refused: {exc}", file=sys.stderr)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    raise AuthFailed("no wallet type was accepted")


async def _check_live(minutes: float) -> None:
    creds = await _find_login()
    print(f"Login accepted (wallet type {creds.signature_type}). Listening for {minutes:g} minutes...")
    kinds, fields = Counter(), {}

    def on_message(text: str, ms: int, conn: str) -> None:
        with contextlib.suppress(ValueError, AttributeError):
            message = json.loads(text)
            kinds[message.get("type")] += 1
            fields.setdefault(message.get("type"), set()).update(message)

    feed = RfqFeed(LIVE_URL, creds, on_message, lambda *a: None)
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(minutes * 60):
            await feed.run()
    for kind, count in kinds.most_common():
        print(f"  {kind}: {count} ({count / minutes:.1f} per minute), fields: {', '.join(sorted(fields[kind]))}")
    if not kinds:
        print("  Connected, but no messages arrived.")


async def _record_live(db: Path, share: float, keep_trades: bool) -> None:
    from rfqbot.market_data.client import BookStream, PolymarketClient

    creds = await _find_login()
    recorder = _open_recorder(
        db, PolymarketClient(), "live",
        lambda r: BookStream(r.on_book_message, lambda tokens: r.books.confirm(r.now_ms(), tokens)), share, keep_trades)
    feed = RfqFeed(LIVE_URL, creds, recorder.on_rfq, recorder.on_gap, down_since_ms=recorder.store.last_ms)

    async def report() -> None:
        while True:
            await asyncio.sleep(60)
            counts = recorder.summary()
            print(time.strftime("%H:%M"), " ".join(f"{k}={v:,}" for k, v in counts.items()), flush=True)

    reporter = asyncio.create_task(report())
    recording = asyncio.create_task(recorder.run(feed, catalog_every_s=1800))
    stopping = []

    def stop() -> None:  # a second Ctrl-C must not interrupt saving what still waits in memory
        if not stopping:
            stopping.append(recording.cancel())

    for name in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(name, stop)
    try:
        await recording
    except asyncio.CancelledError:
        print("Stopped.")
    finally:
        reporter.cancel()
        _print_summary(recorder)


def _record(args) -> None:
    with single_writer(args.db):
        if not args.mock:
            asyncio.run(_record_live(args.db, args.share, args.keep_trades))
            return
        from rfqbot.sources.generator import MockWorld
        from rfqbot.sources.rfq_ws import wall_ms

        recorder = _open_recorder(args.db, MockWorld(seed=args.seed, start_ms=wall_ms()), "mock")
        asyncio.run(recorder.run_mock(args.seconds))
        print("Recorded from the mock feed:")
        _print_summary(recorder)


def _open_log(db: Path):
    from rfqbot.sources.normalize import NORMALIZERS
    from rfqbot.store.events import EventStore

    if not db.exists():
        raise SystemExit(f"{db} does not exist. Record something first, or run `uv run rfqbot demo`.")
    if db.name.endswith(".jsonl.gz"):
        from rfqbot.store.archive import load_archive

        return load_archive(db, NORMALIZERS)
    return EventStore(db, NORMALIZERS)


def _archive(args) -> None:
    from rfqbot.store.archive import save_archive

    save_archive(_open_log(args.db), args.out)
    print(f"Saved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


def _run(args) -> None:
    """Quote on RFQs as the recorder saves them. A restart rebuilds the same state from the event log."""
    from rfqbot.backtest.replay import history_from_events, model_provider
    from rfqbot.config import DEFAULT
    from rfqbot.engine.engine import Engine
    from rfqbot.market_data.history import load_history
    from rfqbot.sources.rfq_ws import wall_ms
    from rfqbot.store.decisions import DecisionStore

    events, store = _open_log(args.db), DecisionStore(args.decisions)
    past_games = load_history(HISTORY)
    known = store.latencies("live-run")

    def latency(rfq_id: str, revision: int, made_ms: int) -> int:
        return known.get((rfq_id, revision)) or max(DEFAULT.replay_latency_ms, wall_ms() - made_ms)

    def model_at(ms: int):
        return model_provider([*past_games, *history_from_events(events)], DEFAULT)(ms)

    engine = Engine(DEFAULT, model_at, store, run="live-run", latency=latency)
    seq, stop = 0, time.monotonic() + args.seconds if args.seconds else None
    last_print = 0.0
    while stop is None or time.monotonic() < stop:
        before = seq
        for event in events.stream(after_seq=seq):
            engine.on_event(event)
            seq = event.seq
        if engine.model and seq == before:
            engine.advance(wall_ms() - 5_000)  # expire RFQs while the feed is quiet
        store.commit()
        if time.monotonic() - last_print > 10:
            last_print = time.monotonic()
            p = engine.portfolio
            print(f"{time.strftime('%H:%M:%S')} RFQs {len(engine.seen):,} | open positions {len(p.positions)} | "
                  f"at risk ${p.locked_e6 / 1e6:,.0f} | value ${engine.equity_e6() / 1e6:,.2f}", flush=True)
        time.sleep(0.02)
    engine.finish()


def _league(args) -> None:
    """Paper trade every strategy on the recording as it grows. A restart rebuilds the same results."""
    # One core is faster for single requests, and leaves the others to the recorder. Must be set before numpy loads.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(name, "1")
    from rfqbot.config import DEFAULT
    from rfqbot.engine.league import League
    from rfqbot.market_data.history import load_history
    from rfqbot.pricing.strategies import load_trades
    from rfqbot.store.events import EventStore

    if not args.db.exists():
        raise SystemExit(f"{args.db} does not exist. Record something first with `rfqbot record`.")
    with single_writer(args.out, "paper trading"):
        _follow_league(args, League(EventStore(args.db, read_only=True), args.out, DEFAULT,
                                    load_trades(PAST_TRADES), load_history(HISTORY)))


def _follow_league(args, league) -> None:
    def show() -> None:
        print(f"\n{time.strftime('%d %b %H:%M')}  {'strategy':<14}{'trades':>8}{'quoted':>8}{'fills':>7}{'settled':>9}"
              f"{'expected':>10}{'realized':>10}{'value':>12}")
        for r in league.table():
            realized = "n/a" if r["realized"] is None else f"{r['realized']:,.2f}"
            print(f"{'':14}{r['strategy']:<14}{r['trades']:>8,}{r['quoted']:>8,}{r['fills']:>7,}{r['settled']:>9,}"
                  f"{r['expected']:>10,.2f}{realized:>10}{r['value']:>12,.2f}", flush=True)

    league.step()
    show()
    shown = time.monotonic()
    while not args.once:
        time.sleep(1)
        league.step()
        if time.monotonic() - shown > args.every * 60:
            shown = time.monotonic()
            show()
    league.finish()


def _explain(args) -> None:
    from rfqbot.store.decisions import DecisionStore

    store = DecisionStore(args.decisions)
    runs = [r[0] for r in store.db.execute("SELECT DISTINCT run FROM rfqs WHERE rfq_id = ?", (args.rfq_id,))]
    if not runs:
        raise SystemExit(f"No decision about {args.rfq_id} in {args.decisions}")
    run = args.in_run or runs[0]
    names = {}
    if args.db.exists():
        names = dict(_open_log(args.db).db.execute("SELECT leg_id, question || ': ' || outcome FROM markets"))
    print(f"{args.rfq_id} in run {run}")
    for q in store.db.execute("SELECT * FROM quotes WHERE run = ? AND rfq_id = ? ORDER BY revision", (run, args.rfq_id)):
        print(f"\nRevision {q['revision']} {q['action']}: {q['why']}{'' if q['in_time'] else ' (too late to count)'}")
        if q["action"] == "QUOTE":
            for leg, prob in json.loads(q["leg_probs"]).items():
                print(f"  leg {names.get(leg, leg)[:60]:<60} {prob:.1%}")
            price = q["independent_e6"]
            print(f"  {'independent legs':<24} {'':>8} {price / 1e6:.4f}")
            for a in json.loads(q["adjustments"]):
                price += a["amount_e6"]
                print(f"  {a['name']:<24} {a['amount_e6'] / 1e6:>+8.4f} {price / 1e6:.4f}  {a['reason']}")
            print(f"  size {q['shares_e6'] / 1e6:,.1f} shares, at risk ${q['loss_e6'] / 1e6:,.2f}, expected edge "
                  f"${q['expected_edge_e6'] / 1e6:,.2f}, response {q['response']}")
    print("\nHistory")
    for row in store.db.execute("SELECT * FROM lifecycle WHERE run = ? AND rfq_id = ? ORDER BY rowid", (run, args.rfq_id)):
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(row["ms"] / 1000))
        print(f"  {stamp}.{row['ms'] % 1000:03d}  {row['state']:<10} {row['detail']}")


def _fetch_history(args) -> None:
    from rfqbot.market_data.history import fetch_all

    asyncio.run(fetch_all(args.out, args.max_games, args.leagues))


def _fetch_trades(args) -> None:
    """Sample real combo trades from the blockchain, evenly over the chosen days."""
    from rfqbot.sources.chain import PolygonRpc, fetch_combo_trades, sample_windows, write_csv

    async def fetch() -> list[dict]:
        rpc, now = PolygonRpc(), int(time.time())
        first = await rpc.block_at(now - round(args.from_days * 86_400))
        last = await rpc.block_at(now - round(args.to_days * 86_400))
        a_day = (last - first) / (args.from_days - args.to_days)
        return await fetch_combo_trades(rpc, sample_windows(first, last, args.windows, args.blocks), round(3 * a_day))

    if not args.from_days > args.to_days >= 0:
        raise SystemExit("--from-days must be larger than --to-days")
    rows = asyncio.run(fetch())
    write_csv(args.out, rows)
    print(f"Saved {len(rows):,} combo trades to {args.out}")
    print(f"Next: uv run rfqbot import-dune {args.out}")


def _import_dune(args) -> None:
    from rfqbot.market_data.client import PolymarketClient
    from rfqbot.sources.dune import import_dune
    from rfqbot.sources.normalize import NORMALIZERS
    from rfqbot.store.events import EventStore

    with single_writer(args.db):
        if args.db.exists():
            raise SystemExit(f"{args.db} already exists. Past data needs its own new file.")
        summary = asyncio.run(import_dune(args.csv, EventStore(args.db, NORMALIZERS), PolymarketClient()))
    print(f"Imported {summary.imported} combos into {args.db}")
    for reason, count in summary.skipped.items():
        print(f"  skipped {count}: {reason}")
    print(f"Next: uv run rfqbot report --db {args.db} --out reports/dune")


def _report(args) -> None:
    from rfqbot.backtest.calibration import real_game_check
    from rfqbot.backtest.report import build_report
    from rfqbot.config import DEFAULT
    from rfqbot.market_data.history import load_history
    from rfqbot.store.decisions import DecisionStore

    args.out.mkdir(parents=True, exist_ok=True)
    path = build_report(_open_log(args.db), DecisionStore(args.out / "decisions.db"), DEFAULT, args.out,
                        load_history(HISTORY), real_game_check(HISTORY, DEFAULT))
    print(f"Report: {path.resolve()}")


def _demo(args) -> None:
    """Simulated dataset, backtest and report, with no account and no network."""
    from rfqbot.sources.generator import generate
    from rfqbot.sources.normalize import NORMALIZERS
    from rfqbot.store.events import EventStore

    args.out.mkdir(parents=True, exist_ok=True)
    args.db = args.out / "events.db"
    for old in (args.db, args.out / "decisions.db"):
        for suffix in ("", "-wal", "-shm"):
            Path(f"{old}{suffix}").unlink(missing_ok=True)
    print(f"Simulating {args.rfqs:,} RFQs over {args.days:g} days...")
    events = EventStore(args.db, NORMALIZERS)
    events.db.execute("BEGIN")
    generate(events, args.seed, args.rfqs, args.days)
    events.db.execute("COMMIT")
    events.close()
    print("Running the backtest and the correlation sensitivity runs...")
    _report(args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rfqbot", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)

    record = commands.add_parser("record", help="record RFQs, leg prices and settlements")
    record.add_argument("--mock", action="store_true", help="use a local simulated feed, no account needed")
    record.add_argument("--seconds", type=float, default=20, help="length of a mock recording")
    record.add_argument("--seed", type=int, default=1)
    record.add_argument("--db", type=Path, default=Path("data/events.db"))
    record.add_argument("--share", type=float, default=0.01,
                        help="part of all combos to record from the live feed, picked at random (default 1 in 100)")
    record.add_argument("--keep-trades", action="store_true",
                        help="also record every trade on the live feed with its request. Saving runs about two minutes "
                             "behind, so do not combine it with `rfqbot run`")
    record.set_defaults(run=_record)

    commands.add_parser("setup-credentials", help="save feed credentials to .env").set_defaults(
        run=lambda args: prompt_for_env(ENV))
    check = commands.add_parser("check-live", help="log in, listen briefly and describe what arrives")
    check.add_argument("--minutes", type=float, default=3)
    check.set_defaults(run=lambda args: asyncio.run(_check_live(args.minutes)))

    run = commands.add_parser("run", help="paper-quote on RFQs while the recorder is saving them")
    run.add_argument("--db", type=Path, default=Path("data/events.db"))
    run.add_argument("--decisions", type=Path, default=Path("data/decisions.db"))
    run.add_argument("--seconds", type=float, help="stop after this long")
    run.set_defaults(run=_run)

    league = commands.add_parser("league", help="paper trade several pricing strategies side by side on a recording")
    league.add_argument("--db", type=Path, default=Path("data/events.db"))
    league.add_argument("--out", type=Path, default=Path("data/league"), help="one decision file per strategy")
    league.add_argument("--every", type=float, default=10, help="minutes between results tables")
    league.add_argument("--once", action="store_true", help="stop at the end of the recording")
    league.set_defaults(run=_league)

    explain = commands.add_parser("explain", help="show how one RFQ was priced and what happened to it")
    explain.add_argument("rfq_id")
    explain.add_argument("--decisions", type=Path, default=Path("data/decisions.db"))
    explain.add_argument("--db", type=Path, default=Path("data/events.db"), help="for leg names")
    explain.add_argument("--run", dest="in_run", help="which run, if the RFQ is in several")
    explain.set_defaults(run=_explain)

    history = commands.add_parser("fetch-history", help="download finished games for the correlation estimate")
    history.add_argument("--out", type=Path, default=HISTORY)
    history.add_argument("--max-games", type=int, default=250, help="per league")
    history.add_argument("--leagues", nargs="*")
    history.set_defaults(run=_fetch_history)

    chain = commands.add_parser("fetch-trades", help="download a sample of real combo trades from the blockchain")
    chain.add_argument("--from-days", type=float, default=6, help="oldest trades, in days ago (minute prices last about 7)")
    chain.add_argument("--to-days", type=float, default=1, help="newest trades, in days ago")
    chain.add_argument("--windows", type=int, default=160, help="number of evenly spaced samples")
    chain.add_argument("--blocks", type=int, default=100, help="blocks in each sample, about 1.5 seconds each")
    chain.add_argument("--out", type=Path, default=Path("sample_data/onchain/combo_trades.csv"))
    chain.set_defaults(run=_fetch_trades)
    dune = commands.add_parser("import-dune", help="import real past combo trades from fetch-trades or a Dune CSV export")
    dune.add_argument("csv", type=Path)
    dune.add_argument("--db", type=Path, default=Path("data/dune.db"))
    dune.set_defaults(run=_import_dune)

    archive = commands.add_parser("archive", help="save an event log as one small file that can be shared")
    archive.add_argument("--db", type=Path, default=Path("data/events.db"))
    archive.add_argument("--out", type=Path, default=Path("data/events.jsonl.gz"))
    archive.set_defaults(run=_archive)

    report = commands.add_parser("report", help="backtest a recorded event log and write the report")
    report.add_argument("--db", type=Path, default=Path("data/events.db"), help="an event log, or a file from archive")
    report.add_argument("--out", type=Path, default=Path("reports/latest"))
    report.set_defaults(run=_report)

    demo = commands.add_parser("demo", help="simulate a dataset and report on it, offline")
    demo.add_argument("--rfqs", type=int, default=3000)
    demo.add_argument("--days", type=float, default=14)
    demo.add_argument("--seed", type=int, default=1)
    demo.add_argument("--out", type=Path, default=Path("reports/demo"))
    demo.set_defaults(run=_demo)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s: %(message)s")
    logging.getLogger("websockets").setLevel(logging.WARNING)  # its debug output can include credentials
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        args.run(args)
    except KeyboardInterrupt:
        print("\nStopped.")
    except AuthFailed as exc:
        print(f"Polymarket refused the login: {exc}", file=sys.stderr)
        return 1
    except RecorderFailed as exc:
        print(f"Recording stopped so no data is lost silently: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"{exc}\nRun `uv run rfqbot setup-credentials` first.", file=sys.stderr)
        return 1
    return 0
