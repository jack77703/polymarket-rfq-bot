"""Saves an event log as one small file that can be shared, and loads it back."""

import gzip
import json
from pathlib import Path

from rfqbot.store.events import EventStore

FIELDS = ("source", "kind", "payload", "recv_ms", "conn_id")


def save_archive(events: EventStore, path: Path) -> None:
    """Only the raw messages are saved. Everything else is rebuilt from them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for row in events.db.execute(f"SELECT {', '.join(FIELDS)} FROM raw_messages ORDER BY seq"):
            f.write(json.dumps(dict(zip(FIELDS, row, strict=True))) + "\n")


def load_archive(path: Path, normalizers) -> EventStore:
    events = EventStore(":memory:", normalizers)
    with gzip.open(path, "rt") as f:
        for line in f:
            events.record(**json.loads(line))
    return events
