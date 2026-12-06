"""`lister launcher`: a double-click icon on the Desktop that starts the review page in Chrome.

macOS: "Mercari Lister.command" (opens in Terminal; close that window to stop).
Windows: "Mercari Lister.bat".
The project folder and uv's folder are written into the file, so run `lister launcher`
again if the project folder moves.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from lister.config import PROJECT_ROOT

NAME = "Mercari Lister"
COMMAND = "uv run lister start"


def file_name(system: str) -> str:
    if system == "Darwin":
        return f"{NAME}.command"
    if system == "Windows":
        return f"{NAME}.bat"
    raise RuntimeError(f"No launcher for {system}: run `uv run lister review --chrome` instead.")


def _quoted(path: Path) -> str:
    text = str(path)
    if '"' in text:
        raise ValueError(f"Path contains a double quote, which a launcher cannot hold: {text}")
    return text


def render(system: str, project_root: Path, uv_path: Path | None) -> str:
    """The launcher's text for 'Darwin' or 'Windows'."""
    project = _quoted(project_root)
    uv_dir = _quoted(uv_path.parent) if uv_path else None
    if system == "Darwin":
        path = (
            f"{uv_dir}:" if uv_dir else ""
        ) + "$HOME/.local/bin:/usr/local/bin:/opt/homebrew/bin"
        lines = [
            "#!/bin/bash",
            "# Mercari Lister: prepares new photos, then opens the review page in Chrome.",
            "# Close this Terminal window (or press Ctrl+C) to stop it.",
            f'export PATH="{path}:$PATH"',
            f'cd "{project}" || exit 1',
            COMMAND,
            "",
        ]
        return "\n".join(lines)
    if system == "Windows":
        lines = [
            "@echo off",
            "rem Mercari Lister: prepares new photos, then opens the review page in Chrome.",
            "rem Close this window (or press Ctrl+C) to stop it.",
            "chcp 65001 >nul",
        ]
        if uv_dir:
            lines.append(f'set "PATH={uv_dir};%PATH%"')
        lines += [
            f'cd /d "{project}" || goto :fail',
            COMMAND,
            "if errorlevel 1 goto :fail",
            "exit /b 0",
            ":fail",
            "echo Mercari Lister stopped with an error (see above).",
            "pause",
            "",
        ]
        return "\r\n".join(lines)
    raise RuntimeError(f"No launcher for {system}.")


def current_system() -> str:
    if sys.platform == "darwin":
        return "Darwin"
    if sys.platform == "win32":
        return "Windows"
    return sys.platform


def desktop_dir() -> Path:
    """The Desktop folder (on Windows also when OneDrive has moved it)."""
    if sys.platform == "win32":
        try:
            import winreg

            key = r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
                value, _ = winreg.QueryValueEx(k, "Desktop")
            path = Path(os.path.expandvars(value))
            if path.is_dir():
                return path
        except OSError:
            pass
    return Path.home() / "Desktop"


def install(desktop: Path | None = None, system: str | None = None) -> Path:
    """Write (or overwrite) the launcher on the Desktop and return its path."""
    system = system or current_system()
    target = (desktop or desktop_dir()) / file_name(system)
    uv = shutil.which("uv")
    text = render(system, PROJECT_ROOT, Path(uv) if uv else None)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as f:  # keep LF / CRLF as rendered
        f.write(text)
    if system == "Darwin":
        target.chmod(0o755)
    return target
