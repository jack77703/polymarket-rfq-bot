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
