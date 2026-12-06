"""Desktop launcher and `lister review --chrome`."""

import os
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest
from typer.testing import CliRunner

from lister import launcher, platform_info, review_ui


def test_render_mac():
    text = launcher.render(
        "Darwin",
        PurePosixPath("/Users/me/mercari-lister"),
        PurePosixPath("/Users/me/.local/bin/uv"),
    )
    assert text.startswith("#!/bin/bash\n") and "\r" not in text
    assert 'cd "/Users/me/mercari-lister" || exit 1' in text
    assert 'export PATH="/Users/me/.local/bin:' in text
    assert text.rstrip().endswith("uv run lister start")


def test_render_windows():
    text = launcher.render(
        "Windows",
        PureWindowsPath(r"C:\Users\me\mercari-lister"),
        PureWindowsPath(r"C:\tools\uv\uv.exe"),
    )
    assert text.startswith("@echo off\r\n") and "\n" not in text.replace("\r\n", "")
    assert "chcp 65001 >nul" in text
    assert r'set "PATH=C:\tools\uv;%PATH%"' in text
    assert r'cd /d "C:\Users\me\mercari-lister" || goto :fail' in text
    assert "uv run lister start" in text
    assert "pause" in text


def test_render_without_uv_on_path():
    text = launcher.render("Windows", PureWindowsPath(r"C:\p"), None)
    assert 'set "PATH=' not in text and "uv run lister start" in text


def test_render_refuses_quote_in_path():
    with pytest.raises(ValueError, match="double quote"):
        launcher.render("Darwin", PurePosixPath('/Users/a"b/x'), None)


def test_unsupported_system():
    with pytest.raises(RuntimeError, match="No launcher"):
        launcher.file_name("linux")


@pytest.mark.parametrize("system", ["Darwin", "Windows"])
def test_install_writes_launcher(tmp_path, system):
    path = launcher.install(desktop=tmp_path, system=system)
    assert path.parent == tmp_path
    raw = path.read_bytes()
    if system == "Darwin":
        assert path.name == "Mercari Lister.command" and b"\r\n" not in raw
        if os.name == "posix":
            assert path.stat().st_mode & 0o777 == 0o755
    else:
        assert path.name == "Mercari Lister.bat" and b"\r\n" in raw
    assert str(launcher.PROJECT_ROOT).encode() in raw
    launcher.install(desktop=tmp_path, system=system)  # overwrites quietly
    assert len(list(tmp_path.iterdir())) == 1


def test_desktop_dir_exists_here():
    assert launcher.desktop_dir().name  # some folder; on Windows from the registry


def test_open_in_chrome_per_os(monkeypatch):
    calls = []
    monkeypatch.setattr(review_ui.webbrowser, "open", lambda url: calls.append(("web", url)))

    class Done:
        returncode = 0

    monkeypatch.setattr(
        review_ui.subprocess, "run", lambda cmd, **kw: calls.append(("run", cmd)) or Done()
    )
    monkeypatch.setattr(review_ui.subprocess, "Popen", lambda cmd: calls.append(("popen", cmd)))

    monkeypatch.setattr(platform_info, "IS_MACOS", True)
    assert review_ui.open_in_chrome("http://127.0.0.1:7860/") == "Google Chrome"
    assert calls[-1] == ("run", ["open", "-a", "Google Chrome", "http://127.0.0.1:7860/"])

    monkeypatch.setattr(platform_info, "IS_MACOS", False)
    monkeypatch.setattr("lister.doctor.find_chrome", lambda: Path("C:/Chrome/chrome.exe"))
    assert review_ui.open_in_chrome("http://127.0.0.1:7860/") == "Google Chrome"
    assert calls[-1] == ("popen", [str(Path("C:/Chrome/chrome.exe")), "http://127.0.0.1:7860/"])

    monkeypatch.setattr("lister.doctor.find_chrome", lambda: None)
    assert "default browser" in review_ui.open_in_chrome("http://127.0.0.1:7860/")
    assert calls[-1] == ("web", "http://127.0.0.1:7860/")


def test_review_chrome_when_already_running(monkeypatch):
    from lister import cli

    opened = []
    monkeypatch.setattr(review_ui, "is_serving", lambda port=7860: True)
    monkeypatch.setattr(review_ui, "open_in_chrome", lambda url: opened.append(url) or "Chrome")

    def no_launch(*a, **k):
        raise AssertionError("must not start a second server")

    monkeypatch.setattr(review_ui, "launch", no_launch)
    result = CliRunner().invoke(cli.app, ["review", "--chrome", "--no-browser"])
    assert result.exit_code == 0, result.output
    assert opened == ["http://127.0.0.1:7860/"] and "already running" in result.output


def test_review_chrome_opens_after_start(monkeypatch):
    from lister import cli

    seen = {}
    monkeypatch.setattr(review_ui, "is_serving", lambda port=7860: False)
    monkeypatch.setattr(review_ui, "open_in_chrome", lambda url: seen.setdefault("url", url))

    def fake_launch(cfg, db_path, open_browser=True, open_with=None, **kw):
        seen["open_browser"] = open_browser
        open_with(review_ui.url_for())

    monkeypatch.setattr(review_ui, "launch", fake_launch)
    result = CliRunner().invoke(cli.app, ["review", "--chrome", "--no-browser"])
    assert result.exit_code == 0, result.output
    assert seen == {"open_browser": False, "url": "http://127.0.0.1:7860/"}


def test_is_serving_on_a_free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]
    assert review_ui.is_serving(free) is False
    assert sys.platform  # keep imports used on every OS


class FakeApp:
    def __init__(self, order):
        self.order = order

    def block_thread(self):
        self.order.append("block")


def fake_start_env(monkeypatch, tmp_path, order, serving=False):
    from lister import cli

    cfg = {"paths": {k: tmp_path / k for k in ("inbox", "output", "posted")}}
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(review_ui, "is_serving", lambda port=7860: serving)
    monkeypatch.setattr(review_ui, "open_in_chrome", lambda url: order.append("chrome") or "C")
    monkeypatch.setattr(cli.keystore, "get_gemini_key", lambda: "k")

    def fake_launch(cfg, db_path, open_browser=True, block=True, open_with=None, **kw):
        assert block is False and open_browser is False
        order.append("serve")
        open_with(review_ui.url_for())
        return FakeApp(order)

    monkeypatch.setattr(review_ui, "launch", fake_launch)
    return cli


def test_start_opens_review_then_prepares(monkeypatch, tmp_path):
    order = []
    cli = fake_start_env(monkeypatch, tmp_path, order)
    monkeypatch.setattr(cli, "prepare", lambda **kw: order.append("prepare"))
    result = CliRunner().invoke(cli.app, ["start"])
    assert result.exit_code == 0, result.output
    assert order == ["serve", "chrome", "prepare", "block"]
    assert all((tmp_path / k).is_dir() for k in ("inbox", "output", "posted"))


def test_start_keeps_review_open_if_prepare_fails(monkeypatch, tmp_path):
    order = []
    cli = fake_start_env(monkeypatch, tmp_path, order)

    def boom(**kw):
        raise RuntimeError("disk full")

    monkeypatch.setattr(cli, "prepare", boom)
    result = CliRunner().invoke(cli.app, ["start"])
    assert result.exit_code == 0, result.output
    assert order == ["serve", "chrome", "block"] and "disk full" in result.output


def test_start_when_already_open_just_shows_it(monkeypatch, tmp_path):
    order = []
    cli = fake_start_env(monkeypatch, tmp_path, order, serving=True)
    monkeypatch.setattr(cli, "prepare", lambda **kw: order.append("prepare"))
    assert CliRunner().invoke(cli.app, ["start"]).exit_code == 0
    assert order == ["chrome"]
