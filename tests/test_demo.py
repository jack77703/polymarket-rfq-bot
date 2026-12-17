import socket

from rfqbot.cli import main


def test_demo_needs_no_network_and_no_credentials(tmp_path, monkeypatch, capsys):
    def blocked(*args, **kwargs):
        raise AssertionError("the demo must work offline")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.chdir(tmp_path)
    assert main(["demo", "--rfqs", "60", "--days", "2", "--out", str(tmp_path / "out")]) == 0
    assert "Simulated data" in (tmp_path / "out" / "report.html").read_text()
    assert "report.html" in capsys.readouterr().out
