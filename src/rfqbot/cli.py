"""Command line entry point."""

import argparse
import asyncio
import contextlib
import fcntl
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

from rfqbot.credentials import login_options, prompt_for_env, read_env, write_env
from rfqbot.sources.rfq_ws import LIVE_URL, AuthFailed, RecorderFailed, RfqFeed

ENV = Path(".env")


@contextlib.contextmanager
def single_writer(db: Path):
    """Only one recorder may write an event log."""
    db.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{db}.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{db} is already recording in another window") from None
        yield


def _open_recorder(db: Path, client, source: str, stream_factory=None):
    from rfqbot.recorder import Recorder
    from rfqbot.sources.normalize import NORMALIZERS
    from rfqbot.store.events import EventStore

    recorder = Recorder(EventStore(db, NORMALIZERS), client, source)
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


async def _record_live(db: Path) -> None:
    from rfqbot.market_data.client import BookStream, PolymarketClient

    creds = await _find_login()
    recorder = _open_recorder(
        db, PolymarketClient(), "live",
        lambda r: BookStream(r.on_book_message, lambda tokens: r.books.confirm(r.now_ms(), tokens)))
    last = recorder.store.db.execute("SELECT max(recv_ms) FROM raw_messages").fetchone()[0]
    feed = RfqFeed(LIVE_URL, creds, recorder.on_rfq, recorder.on_gap, down_since_ms=last)

    async def report() -> None:
        while True:
            await asyncio.sleep(60)
            counts = recorder.summary()
            print(time.strftime("%H:%M"), " ".join(f"{k}={v:,}" for k, v in counts.items()), flush=True)

    reporter = asyncio.create_task(report())
    try:
        await recorder.run(feed, catalog_every_s=1800)
    finally:
        reporter.cancel()
        _print_summary(recorder)


def _record(args) -> None:
    with single_writer(args.db):
        if not args.mock:
            asyncio.run(_record_live(args.db))
            return
        from rfqbot.sources.generator import MockWorld
        from rfqbot.sources.rfq_ws import wall_ms

        recorder = _open_recorder(args.db, MockWorld(seed=args.seed, start_ms=wall_ms()), "mock")
        asyncio.run(recorder.run_mock(args.seconds))
        print("Recorded from the mock feed:")
        _print_summary(recorder)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rfqbot", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)

    record = commands.add_parser("record", help="record RFQs, leg prices and settlements")
    record.add_argument("--mock", action="store_true", help="use a local simulated feed, no account needed")
    record.add_argument("--seconds", type=float, default=20, help="length of a mock recording")
    record.add_argument("--seed", type=int, default=1)
    record.add_argument("--db", type=Path, default=Path("data/events.db"))
    record.set_defaults(run=_record)

    commands.add_parser("setup-credentials", help="save feed credentials to .env").set_defaults(
        run=lambda args: prompt_for_env(ENV))
    check = commands.add_parser("check-live", help="log in, listen briefly and describe what arrives")
    check.add_argument("--minutes", type=float, default=3)
    check.set_defaults(run=lambda args: asyncio.run(_check_live(args.minutes)))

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
