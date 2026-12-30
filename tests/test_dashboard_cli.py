from __future__ import annotations

from pathlib import Path

from turbo_edge_live.cli import build_parser, main


def test_dashboard_parser_defaults() -> None:
    parser = build_parser()
    args = parser.parse_args(["dashboard"])
    assert args.command == "dashboard"
    assert args.port == 8503
    assert args.host == "127.0.0.1"
    assert args.db_path is None
    assert args.headless is False


def test_dashboard_command_invokes_streamlit(monkeypatch, tmp_path: Path) -> None:
    calls: dict[str, object] = {}

    def fake_run(cmd, env, check):
        calls["cmd"] = cmd
        calls["env"] = env
        calls["check"] = check
        class R:
            returncode = 0
        return R()

    monkeypatch.setattr("turbo_edge_live.cli.subprocess.run", fake_run)
    db_path = tmp_path / "live.db"
    rc = main(["dashboard", "--port", "8503", "--host", "127.0.0.1", "--db-path", str(db_path), "--headless"])
    assert rc == 0
    cmd = calls["cmd"]
    assert cmd[1:4] == ["-m", "streamlit", "run"]
    assert "--server.port" in cmd
    assert "8503" in cmd
    assert "--server.address" in cmd
    assert "127.0.0.1" in cmd
    env = calls["env"]
    assert env["TURBO_EDGE_LIVE_DB_PATH"] == str(db_path)
