"""`lister schedule on|off|status`: run `lister prepare` every night with launchd (iMac only).

The plist lives in ~/Library/LaunchAgents, so the job runs in the logged-in user's session
and can read the Gemini key from the login Keychain. It calls the project's .venv python
directly, so it needs neither uv nor a PATH.
"""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path
from typing import Any

from lister.config import LOGS_DIR, PROJECT_ROOT
from lister.platform_info import require_macos

LABEL = "com.mercari-lister.prepare"
FEATURE = "lister schedule (launchd)"
WAKE_HINT = (
    "If the iMac sleeps at night, let it wake for the job:\n"
    "  sudo pmset repeat wakeorpoweron MTWRFSU 01:55:00"
)


def plist_path(home: Path | None = None) -> Path:
    return (home or Path.home()) / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def build_plist(
    project_root: Path = PROJECT_ROOT,
    python: Path | str | None = None,
    logs_dir: Path = LOGS_DIR,
    hour: int = 2,
    minute: int = 0,
) -> dict[str, Any]:
    """The launchd job as a dict (pure: testable on any OS)."""
    log = str(logs_dir / "launchd-prepare.log")
    return {
        "Label": LABEL,
        "ProgramArguments": [str(python or sys.executable), "-m", "lister.cli", "prepare"],
        "WorkingDirectory": str(project_root),
        "StartCalendarInterval": {"Hour": int(hour), "Minute": int(minute)},
        "StandardOutPath": log,
        "StandardErrorPath": log,
        "EnvironmentVariables": {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
        "ProcessType": "Background",
        "LowPriorityIO": True,
        "RunAtLoad": False,
    }


def render(plist: dict[str, Any]) -> bytes:
    return plistlib.dumps(plist)


def _domain() -> str:
    return f"gui/{os.getuid()}"  # type: ignore[attr-defined]  # macOS only


def _launchctl(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True, check=check)


def turn_on(cfg: dict[str, Any]) -> str:
    require_macos(FEATURE)
    sched = cfg.get("schedule", {})
    hour, minute = int(sched.get("hour", 2)), int(sched.get("minute", 0))
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    path = plist_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(render(build_plist(hour=hour, minute=minute)))
    _launchctl("bootout", f"{_domain()}/{LABEL}", check=False)  # reload if already on
    _launchctl("bootstrap", _domain(), str(path))
    return f"lister prepare will run every day at {hour:02d}:{minute:02d}.\nPlist: {path}"


def turn_off() -> str:
    require_macos(FEATURE)
    _launchctl("bootout", f"{_domain()}/{LABEL}", check=False)
    path = plist_path()
    existed = path.exists()
    path.unlink(missing_ok=True)
    return "Nightly prepare turned off." if existed else "Nightly prepare was not on."


def status() -> str:
    require_macos(FEATURE)
    r = _launchctl("print", f"{_domain()}/{LABEL}", check=False)
    if r.returncode != 0:
        return "Off (no launchd job loaded)."
    keep = ("state =", "last exit code", "runs =", "path =")
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith(keep)]
    return "On.\n" + "\n".join(dict.fromkeys(lines))
