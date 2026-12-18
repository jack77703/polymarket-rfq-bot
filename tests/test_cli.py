import re
import sqlite3
import time

import pytest

from rfqbot.cli import main, single_writer


def test_mock_recording_prints_a_summary(tmp_path, capsys):
    assert main(["record", "--mock", "--seconds", "1.5", "--db", str(tmp_path / "e.db")]) == 0
    out = capsys.readouterr().out
    assert "rfqs" in out and "connection_gaps" in out


def test_second_recorder_on_the_same_file_is_refused(tmp_path):
    db = tmp_path / "e.db"
    with single_writer(db), pytest.raises(SystemExit, match="already recording"), single_writer(db):
        pass


def test_live_recording_without_credentials_explains_what_to_do(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["record", "--db", str(tmp_path / "e.db")]) == 1
    assert "setup-credentials" in capsys.readouterr().err


def test_mock_recording_can_be_quoted_and_explained(tmp_path, capsys):
    db, decisions = str(tmp_path / "e.db"), str(tmp_path / "d.db")
    assert main(["record", "--mock", "--seconds", "3", "--db", db]) == 0
    assert main(["run", "--db", db, "--decisions", decisions, "--seconds", "1"]) == 0
    with sqlite3.connect(decisions) as d:
        (rfq,) = d.execute("SELECT rfq_id FROM quotes LIMIT 1").fetchone()
    capsys.readouterr()
    assert main(["explain", rfq, "--decisions", decisions, "--db", db]) == 0
    text = capsys.readouterr().out
    assert len(re.findall(r"^  leg .*[A-Za-z]{4}.* \d+\.\d%$", text, re.MULTILINE)) >= 2  # names, not just IDs
    assert "base_margin" in text and "RECEIVED" in text


def test_restarted_mock_recording_records_the_gap_and_new_rfqs(tmp_path, monkeypatch):
    db = str(tmp_path / "e.db")
    count = lambda sql: sqlite3.connect(db).execute(sql).fetchone()[0]
    assert main(["record", "--mock", "--seconds", "1.5", "--db", db]) == 0
    rfqs, gaps = count("SELECT count(*) FROM rfqs"), count("SELECT count(*) FROM connection_gaps")
    time.sleep(1.1)
    assert main(["record", "--mock", "--seconds", "1.5", "--db", db]) == 0
    assert count("SELECT count(*) FROM rfqs") >= rfqs + 5
    longest = count("SELECT max(end_ms - start_ms) FROM connection_gaps")
    assert count("SELECT count(*) FROM connection_gaps") > gaps and longest >= 1_000
