"""Everything the engine decided, and why. Written only by the engine, one set of rows per run."""

import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(run TEXT PRIMARY KEY, fill_mode TEXT, label TEXT, config TEXT);
CREATE TABLE IF NOT EXISTS rfqs(
  run TEXT, rfq_id TEXT, source TEXT, recv_ms INTEGER, deadline_ms INTEGER, direction TEXT, size_e6 INTEGER,
  legs INTEGER, games INTEGER, same_game INTEGER, category TEXT, bet_types TEXT, first_event TEXT, near_gap INTEGER,
  decision TEXT, reason TEXT, market TEXT, trade_price_e6 INTEGER, trade_size_e6 INTEGER,
  PRIMARY KEY(run, rfq_id));
CREATE TABLE IF NOT EXISTS quotes(
  run TEXT, rfq_id TEXT, revision INTEGER, action TEXT, made_ms INTEGER, ready_ms INTEGER, in_time INTEGER,
  why TEXT, independent_e6 INTEGER, fair_e6 INTEGER, fair_lo_e6 INTEGER, fair_hi_e6 INTEGER, quote_e6 INTEGER,
  shares_e6 INTEGER, loss_e6 INTEGER, expected_edge_e6 INTEGER, usage REAL, response TEXT, binding_limit TEXT,
  adjustments TEXT, leg_probs TEXT, sibling_probs TEXT, PRIMARY KEY(run, rfq_id, revision));
CREATE TABLE IF NOT EXISTS lifecycle(run TEXT, rfq_id TEXT, ms INTEGER, state TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS fills(
  run TEXT, rfq_id TEXT, ms INTEGER, side TEXT, shares_e6 INTEGER, price_e6 INTEGER, cost_e6 INTEGER,
  expected_pnl_e6 INTEGER, PRIMARY KEY(run, rfq_id));
CREATE TABLE IF NOT EXISTS settlements(
  run TEXT, rfq_id TEXT, ms INTEGER, payout_e6 INTEGER, pnl_e6 INTEGER, PRIMARY KEY(run, rfq_id));
CREATE TABLE IF NOT EXISTS snapshots(
  run TEXT, ms INTEGER, cash_e6 INTEGER, locked_e6 INTEGER, pending_e6 INTEGER, equity_e6 INTEGER,
  realized_e6 INTEGER, es_e6 INTEGER, es_independent_e6 INTEGER, positions INTEGER);
CREATE TABLE IF NOT EXISTS latencies(  -- kept when a run is rebuilt, so old quotes are timed as they really were
  run TEXT, rfq_id TEXT, revision INTEGER, ms INTEGER, PRIMARY KEY(run, rfq_id, revision));
CREATE TABLE IF NOT EXISTS exposures(
  run TEXT, ms INTEGER, kind TEXT, key TEXT, pending_e6 INTEGER, executed_e6 INTEGER);
"""
TABLES = ("rfqs", "quotes", "lifecycle", "fills", "settlements", "snapshots", "exposures")


class DecisionStore:
    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA busy_timeout=5000")
        self.db.executescript(SCHEMA)
        self.run = ""

    def close(self) -> None:
        self.commit()
        self.db.close()

    def start_run(self, run: str, fill_mode: str, label: str, config: dict) -> None:
        """Begin a run, replacing any earlier run with the same name. The event log can always rebuild it."""
        self.commit()
        self.run = run
        self.db.execute("BEGIN")
        for table in ("runs", *TABLES):
            self.db.execute(f"DELETE FROM {table} WHERE run = ?", (run,))
        self.db.execute("INSERT INTO runs VALUES(?,?,?,?)", (run, fill_mode, label, json.dumps(config)))

    def commit(self) -> None:
        if self.db.in_transaction:
            self.db.execute("COMMIT")

    def put(self, table: str, **row) -> None:
        if not self.db.in_transaction:
            self.db.execute("BEGIN")
        row = {"run": self.run, **row}
        marks = ",".join("?" * len(row))
        self.db.execute(f"INSERT INTO {table}({','.join(row)}) VALUES({marks})", tuple(row.values()))

    def update_rfq(self, rfq_id: str, **changes) -> None:
        if not self.db.in_transaction:
            self.db.execute("BEGIN")
        names = ", ".join(f"{k} = ?" for k in changes)
        self.db.execute(f"UPDATE rfqs SET {names} WHERE run = ? AND rfq_id = ?",
                        (*changes.values(), self.run, rfq_id))

    def rows(self, table: str, run: str | None = None) -> list[dict]:
        sql = f"SELECT * FROM {table} WHERE run = ? ORDER BY rowid"
        return [dict(r) for r in self.db.execute(sql, (run or self.run,))]

    def save_latency(self, rfq_id: str, revision: int, ms: int) -> None:
        if not self.db.in_transaction:
            self.db.execute("BEGIN")
        self.db.execute("INSERT OR IGNORE INTO latencies VALUES(?,?,?,?)", (self.run, rfq_id, revision, ms))

    def latencies(self, run: str) -> dict[tuple[str, int], int]:
        """How long each stored quote took, so a restarted live run reaches the same decisions."""
        sql = "SELECT rfq_id, revision, ms FROM latencies WHERE run = ?"
        return {(r[0], r[1]): r[2] for r in self.db.execute(sql, (run,))}
