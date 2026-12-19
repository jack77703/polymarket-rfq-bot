"""Append-only event log. Raw messages are saved first, then normalized into queryable tables."""

import json
import logging
import sqlite3
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict
from pathlib import Path

from rfqbot.types import (
    EVENT_TYPES,
    Event,
    FeedGap,
    LegPrice,
    LegSettled,
    MarketInfo,
    MarketTrade,
    RfqReceived,
)

log = logging.getLogger(__name__)
Normalizer = Callable[[str, int, int, str], list[Event]]

RAW_SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_messages(
  seq INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL, kind TEXT NOT NULL,
  conn_id TEXT NOT NULL, recv_ms INTEGER NOT NULL, payload TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS raw_no_update BEFORE UPDATE ON raw_messages
  BEGIN SELECT RAISE(ABORT, 'raw_messages is append-only'); END;
CREATE TRIGGER IF NOT EXISTS raw_no_delete BEFORE DELETE ON raw_messages
  BEGIN SELECT RAISE(ABORT, 'raw_messages is append-only'); END;
"""
NORMALIZED_SCHEMA = """
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY, seq INTEGER NOT NULL, recv_ms INTEGER NOT NULL, source TEXT NOT NULL,
  type TEXT NOT NULL, body TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS events_seq ON events(seq, id);
CREATE TABLE IF NOT EXISTS rfqs(
  rfq_id TEXT, condition_id TEXT, direction TEXT, size_unit TEXT, size_e6 INTEGER,
  deadline_ms INTEGER, recv_ms INTEGER, source TEXT, PRIMARY KEY(source, rfq_id));
CREATE TABLE IF NOT EXISTS rfq_legs(
  source TEXT, rfq_id TEXT, leg_index INTEGER, leg_id TEXT, PRIMARY KEY(source, rfq_id, leg_index));
CREATE TABLE IF NOT EXISTS market_trades(
  rfq_id TEXT, condition_id TEXT, direction TEXT, price_e6 INTEGER, size_e6 INTEGER,
  executed_ms INTEGER, recv_ms INTEGER, source TEXT, PRIMARY KEY(source, rfq_id));
CREATE TABLE IF NOT EXISTS leg_prices(
  leg_id TEXT, recv_ms INTEGER, bid_e6 INTEGER, ask_e6 INTEGER, bid_depth_e6 INTEGER,
  ask_depth_e6 INTEGER, confirmed_ms INTEGER, kind TEXT, source TEXT);
CREATE INDEX IF NOT EXISTS leg_prices_asof ON leg_prices(leg_id, recv_ms);
CREATE TABLE IF NOT EXISTS markets(
  leg_id TEXT, market_id TEXT, event_id TEXT, outcome TEXT, question TEXT, sport TEXT, bet_type TEXT,
  line REAL, start_ms INTEGER, status TEXT, recv_ms INTEGER);
CREATE INDEX IF NOT EXISTS markets_leg ON markets(leg_id, recv_ms);
CREATE TABLE IF NOT EXISTS settlements(
  leg_id TEXT, payout_e6 INTEGER, recv_ms INTEGER, source TEXT, PRIMARY KEY(source, leg_id));
CREATE TABLE IF NOT EXISTS connection_gaps(start_ms INTEGER, end_ms INTEGER, recv_ms INTEGER, source TEXT);
"""
NORMALIZED_TABLES = (
    "events", "rfqs", "rfq_legs", "market_trades", "leg_prices", "markets", "settlements", "connection_gaps"
)


class EventStore:
    def __init__(self, path: str | Path, normalizers: dict[str, Normalizer] | None = None,
                 read_only: bool = False):
        """read_only lets another program follow a log while the recorder writes it, without ever touching it."""
        if read_only:
            self.db = sqlite3.connect(f"{Path(path).absolute().as_uri()}?mode=ro", uri=True, isolation_level=None)
            self.db.execute("PRAGMA busy_timeout=5000")
            self.normalizers, self._last_ms = {}, 0
            return
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA busy_timeout=5000")
        self.db.executescript(RAW_SCHEMA + NORMALIZED_SCHEMA)
        self.normalizers = normalizers or {}
        self._last_ms = self.db.execute("SELECT coalesce(max(recv_ms), 0) FROM raw_messages").fetchone()[0]
        self._normalize_rows("seq > (SELECT coalesce(max(seq), 0) FROM events)")  # finish after a crash

    def close(self) -> None:
        self.db.close()

    @property
    def last_ms(self) -> int | None:
        """When the newest message was received, or None for an empty log."""
        return self._last_ms or None

    def append_raw(self, source: str, kind: str, payload: str, recv_ms: int, conn_id: str = "") -> int:
        """Receive times never go backwards, so arrival order, live order and replay order all agree."""
        if recv_ms < self._last_ms - 60_000:
            log.warning("clock moved back by %s ms, holding receive time", self._last_ms - recv_ms)
        recv_ms = self._last_ms = max(recv_ms, self._last_ms)
        cur = self.db.execute(
            "INSERT INTO raw_messages(source, kind, conn_id, recv_ms, payload) VALUES(?,?,?,?,?)",
            (source, kind, conn_id, recv_ms, payload),
        )
        return cur.lastrowid

    def record(self, source: str, kind: str, payload: str, recv_ms: int, conn_id: str = "") -> int:
        """Save a raw message, then its normalized events. A bad payload never loses the raw row."""
        seq = self.append_raw(source, kind, payload, recv_ms, conn_id)
        self._normalize(seq, source, kind, payload, self._last_ms)
        return seq

    def _normalize(self, seq: int, source: str, kind: str, payload: str, recv_ms: int) -> None:
        normalizer = self.normalizers.get(kind)
        if normalizer is None:
            return
        self.db.execute("SAVEPOINT message")
        try:
            for event in normalizer(payload, seq, recv_ms, source):
                self.add(event)
        except sqlite3.OperationalError:  # the database itself failed, so stop instead of losing data
            self.db.execute("ROLLBACK TO message")
            self.db.execute("RELEASE message")
            raise
        except Exception as exc:  # noqa: BLE001 - any malformed payload: keep the raw row and carry on
            self.db.execute("ROLLBACK TO message")
            log.warning("could not normalize %s message seq=%s: %s", kind, seq, type(exc).__name__)
        self.db.execute("RELEASE message")

    def add(self, event: Event) -> None:
        """Store one normalized event. Repeated RFQs, trades and settlements are ignored."""
        if not self._insert_typed(event):
            return
        body = asdict(event)
        for key in ("seq", "recv_ms", "source"):
            del body[key]
        self.db.execute(
            "INSERT INTO events(seq, recv_ms, source, type, body) VALUES(?,?,?,?,?)",
            (event.seq, event.recv_ms, event.source, type(event).__name__, json.dumps(body)),
        )

    def _insert_typed(self, e: Event) -> bool:
        def put(table: str, *values) -> bool:
            marks = ",".join("?" * len(values))
            return self.db.execute(f"INSERT OR IGNORE INTO {table} VALUES({marks})", values).rowcount == 1

        match e:
            case RfqReceived():
                new = put("rfqs", e.rfq_id, e.condition_id, e.direction, e.size_unit, e.size_e6,
                          e.deadline_ms, e.recv_ms, e.source)
                if new:
                    for i, leg in enumerate(e.leg_ids):
                        put("rfq_legs", e.source, e.rfq_id, i, leg)
                return new
            case MarketTrade():
                return put("market_trades", e.rfq_id, e.condition_id, e.direction, e.price_e6, e.size_e6,
                           e.executed_ms, e.recv_ms, e.source)
            case LegPrice():
                return put("leg_prices", e.leg_id, e.recv_ms, e.bid_e6, e.ask_e6, e.bid_depth_e6,
                           e.ask_depth_e6, e.confirmed_ms, e.kind, e.source)
            case MarketInfo():
                return put("markets", e.leg_id, e.market_id, e.event_id, e.outcome, e.question, e.sport,
                           e.bet_type, e.line, e.start_ms, e.status, e.recv_ms)
            case LegSettled():
                return put("settlements", e.leg_id, e.payout_e6, e.recv_ms, e.source)
            case FeedGap():
                return put("connection_gaps", e.start_ms, e.end_ms, e.recv_ms, e.source)

    def stream(
        self, after_seq: int = 0, until_ms: int | None = None, sources: Iterable[str] | None = None
    ) -> Iterator[Event]:
        sql, args = "SELECT seq, recv_ms, source, type, body FROM events WHERE seq > ?", [after_seq]
        if until_ms is not None:
            sql += " AND recv_ms <= ?"
            args.append(until_ms)
        if sources is not None:
            names = list(sources)
            sql += f" AND source IN ({','.join('?' * len(names))})"
            args += names
        for seq, recv_ms, source, name, body in self.db.execute(sql + " ORDER BY seq, id", args):
            fields = json.loads(body)
            for key in ("leg_ids", "tags"):
                if key in fields:
                    fields[key] = tuple(fields[key])
            yield EVENT_TYPES[name](seq=seq, recv_ms=recv_ms, source=source, **fields)

    def trade_only_ids(self, source: str) -> set[str]:
        """Requests outside the random sample, saved only because they traded. They must not count in any rate."""
        sql = ("SELECT json_extract(e.body, '$.rfq_id') FROM raw_messages r JOIN events e ON e.seq = r.seq "
               "WHERE r.kind = 'rfq_traded' AND r.source = ? AND e.type = 'RfqReceived'")
        return {rfq_id for (rfq_id,) in self.db.execute(sql, (source,))}

    def feed_totals(self, source: str) -> tuple[int, int] | None:
        """Requests and trades on the whole feed while recording, including those that were not saved."""
        sql = ("SELECT sum(json_extract(payload, '$.requests')), sum(json_extract(payload, '$.trades')) "
               "FROM raw_messages WHERE kind = 'feed_volume' AND source = ?")
        requests, trades = self.db.execute(sql, (source,)).fetchone()
        return (requests, trades) if requests else None

    def rebuild_normalized(self) -> None:
        if not self.normalizers:
            raise ValueError("cannot rebuild without normalizers")
        self.db.execute("BEGIN")
        try:
            for table in NORMALIZED_TABLES:
                self.db.execute(f"DELETE FROM {table}")
            self._normalize_rows("1")
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def _normalize_rows(self, where: str) -> None:
        sql = f"SELECT seq, source, kind, payload, recv_ms FROM raw_messages WHERE {where} ORDER BY seq"
        for row in self.db.execute(sql).fetchall():
            self._normalize(*row)
