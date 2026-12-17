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
CREATE INDEX IF NOT EXISTS events_order ON events(recv_ms, seq, id);
CREATE INDEX IF NOT EXISTS events_seq ON events(seq);
CREATE TABLE IF NOT EXISTS rfqs(
  rfq_id TEXT PRIMARY KEY, condition_id TEXT, direction TEXT, size_unit TEXT, size_e6 INTEGER,
  deadline_ms INTEGER, recv_ms INTEGER, source TEXT);
CREATE TABLE IF NOT EXISTS rfq_legs(
  rfq_id TEXT, leg_index INTEGER, leg_id TEXT, PRIMARY KEY(rfq_id, leg_index));
CREATE TABLE IF NOT EXISTS market_trades(
  rfq_id TEXT PRIMARY KEY, condition_id TEXT, direction TEXT, price_e6 INTEGER, size_e6 INTEGER,
  executed_ms INTEGER, recv_ms INTEGER, source TEXT);
CREATE TABLE IF NOT EXISTS leg_prices(
  leg_id TEXT, recv_ms INTEGER, bid_e6 INTEGER, ask_e6 INTEGER, bid_depth_e6 INTEGER,
  ask_depth_e6 INTEGER, confirmed_ms INTEGER, kind TEXT, source TEXT);
CREATE INDEX IF NOT EXISTS leg_prices_asof ON leg_prices(leg_id, recv_ms);
CREATE TABLE IF NOT EXISTS markets(
  leg_id TEXT, market_id TEXT, event_id TEXT, outcome TEXT, question TEXT, sport TEXT, bet_type TEXT,
  line REAL, start_ms INTEGER, status TEXT, recv_ms INTEGER);
CREATE INDEX IF NOT EXISTS markets_leg ON markets(leg_id, recv_ms);
CREATE TABLE IF NOT EXISTS settlements(
  leg_id TEXT PRIMARY KEY, payout_e6 INTEGER, recv_ms INTEGER, source TEXT);
CREATE TABLE IF NOT EXISTS connection_gaps(start_ms INTEGER, end_ms INTEGER, recv_ms INTEGER, source TEXT);
"""
NORMALIZED_TABLES = (
    "events", "rfqs", "rfq_legs", "market_trades", "leg_prices", "markets", "settlements", "connection_gaps"
)


class EventStore:
    def __init__(self, path: str | Path, normalizers: dict[str, Normalizer] | None = None):
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA busy_timeout=5000")
        self.db.executescript(RAW_SCHEMA + NORMALIZED_SCHEMA)
        self.normalizers = normalizers or {}

    def close(self) -> None:
        self.db.close()

    def append_raw(self, source: str, kind: str, payload: str, recv_ms: int, conn_id: str = "") -> int:
        cur = self.db.execute(
            "INSERT INTO raw_messages(source, kind, conn_id, recv_ms, payload) VALUES(?,?,?,?,?)",
            (source, kind, conn_id, recv_ms, payload),
        )
        return cur.lastrowid

    def record(self, source: str, kind: str, payload: str, recv_ms: int, conn_id: str = "") -> int:
        """Save a raw message, then its normalized events. A bad payload never loses the raw row."""
        seq = self.append_raw(source, kind, payload, recv_ms, conn_id)
        self._normalize(seq, source, kind, payload, recv_ms)
        return seq

    def _normalize(self, seq: int, source: str, kind: str, payload: str, recv_ms: int) -> None:
        normalizer = self.normalizers.get(kind)
        if normalizer is None:
            return
        try:
            events = normalizer(payload, seq, recv_ms, source)
        except (ValueError, KeyError, TypeError) as exc:
            log.warning("could not normalize %s message seq=%s: %s", kind, seq, exc)
            return
        self.db.execute("BEGIN")
        try:
            for event in events:
                self.add(event)
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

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
                        put("rfq_legs", e.rfq_id, i, leg)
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
        for seq, recv_ms, source, name, body in self.db.execute(sql + " ORDER BY recv_ms, seq, id", args):
            fields = json.loads(body)
            for key in ("leg_ids", "tags"):
                if key in fields:
                    fields[key] = tuple(fields[key])
            yield EVENT_TYPES[name](seq=seq, recv_ms=recv_ms, source=source, **fields)

    def rebuild_normalized(self) -> None:
        for table in NORMALIZED_TABLES:
            self.db.execute(f"DELETE FROM {table}")
        rows = self.db.execute(
            "SELECT seq, source, kind, payload, recv_ms FROM raw_messages ORDER BY seq"
        ).fetchall()
        for seq, source, kind, payload, recv_ms in rows:
            self._normalize(seq, source, kind, payload, recv_ms)
