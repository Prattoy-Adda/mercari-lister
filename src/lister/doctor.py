"""`lister doctor`: check that this machine can run the lister."""

from __future__ import annotations

import importlib
import os
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lister import keystore
from lister.platform_info import IS_MACOS, IS_WINDOWS

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"

# (import name, why it is needed). Proves every dependency installed and loads.
REQUIRED_IMPORTS: list[tuple[str, str]] = [
    ("typer", "CLI"),
    ("rich", "tables and progress"),
    ("yaml", "config"),
    ("pydantic", "listing schema"),
    ("keyring", "API key storage"),
    ("google.genai", "Gemini API"),
    ("psutil", "RAM check"),
    ("numpy", "image math"),
    ("PIL", "images"),
    ("pillow_heif", "iPhone HEIC photos"),
    ("onnxruntime", "background removal / CLIP runtime"),
    ("rembg", "background removal"),
    ("fastembed", "CLIP grouping"),
    ("gradio", "review page"),
    ("selenium", "form filling"),
]


@dataclass
class Check:
    name: str
    status: str
    detail: str


def check_python() -> Check:
    v = sys.version_info
    ok = (v.major, v.minor) == (3, 12)
    return Check("Python", PASS if ok else FAIL, f"{v.major}.{v.minor}.{v.micro} (need 3.12)")


def check_imports() -> Check:
    failed = []
    for mod, _why in REQUIRED_IMPORTS:
        try:
            importlib.import_module(mod)
        except Exception as e:  # noqa: BLE001 - report any import failure
            failed.append(f"{mod}: {type(e).__name__}")
    if failed:
        return Check("Packages", FAIL, "; ".join(failed))
    return Check("Packages", PASS, f"{len(REQUIRED_IMPORTS)} packages import")


def check_key() -> Check:
    key = keystore.get_gemini_key()
    backend = keystore.keyring_backend_name().rsplit(".", 1)[-1]
    if key:
        # Never show the key itself.
        return Check("Gemini key", PASS, f"stored in {backend}")
    return Check("Gemini key", FAIL, f"not stored; run `uv run lister set-key` ({backend})")


def check_gemini(cfg: dict[str, Any], call: Callable[[str, str], str] | None = None) -> Check:
    key = keystore.get_gemini_key()
    model = cfg.get("gemini", {}).get("model", "")
    if not key:
        return Check("Gemini call", SKIP, "no key stored")
    try:
        reply = (call or _gemini_ping)(key, model)
    except Exception as e:  # noqa: BLE001
        # Message only; never include request details that could contain the key.
        return Check("Gemini call", FAIL, f"{model}: {type(e).__name__}: {str(e)[:120]}")
    return Check("Gemini call", PASS, f"{model} replied {reply.strip()[:20]!r}")


def _gemini_ping(key: str, model: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=30_000))
    resp = client.models.generate_content(model=model, contents="Reply with the single word OK.")
    return resp.text or ""


def find_chrome() -> Path | None:
    candidates: list[Path] = []
    if IS_MACOS:
        candidates += [
            Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            Path.home() / "Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        ]
    elif IS_WINDOWS:
        for env in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            base = os.environ.get(env)
            if base:
                candidates.append(Path(base) / "Google/Chrome/Application/chrome.exe")
    for name in ("google-chrome", "google-chrome-stable", "chrome", "chromium"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    return next((c for c in candidates if c.exists()), None)


def check_chrome() -> Check:
    path = find_chrome()
    if path:
        return Check("Chrome", PASS, str(path))
    return Check("Chrome", FAIL, "Google Chrome not found")


def check_disk(cfg: dict[str, Any]) -> Check:
    need = float(cfg.get("doctor", {}).get("min_free_disk_gb", 5))
    free = shutil.disk_usage(Path.home()).free / 1e9
    status = PASS if free >= need else FAIL
    return Check("Free disk", status, f"{free:.1f} GB free (need {need:g})")


def check_ram(cfg: dict[str, Any]) -> Check:
    import psutil

    need = float(cfg.get("doctor", {}).get("min_free_ram_gb", 1.5))
    vm = psutil.virtual_memory()
    avail = vm.available / 1e9
    status = PASS if avail >= need else WARN
    return Check("Free RAM", status, f"{avail:.1f} of {vm.total / 1e9:.1f} GB (want {need:g})")


def check_folders(cfg: dict[str, Any]) -> Check:
    paths = cfg.get("paths", {})
    missing = [k for k in ("inbox", "output", "posted") if k in paths and not paths[k].exists()]
    if missing:
        return Check("Photo folders", WARN, f"missing: {', '.join(missing)}")
    return Check("Photo folders", PASS, str(paths.get("inbox", "?")).rsplit(os.sep, 1)[0])


def check_state(db_path: Path | None = None, logs_dir: Path | None = None) -> Check:
    """data/app.db opens with SQLite and logs/ is writable."""
    import sqlite3

    from lister import config

    db_path = db_path or config.DB_PATH
    logs_dir = logs_dir or config.LOGS_DIR
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(db_path) as con:
            con.execute("select 1")
        probe = logs_dir / ".write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except Exception as e:  # noqa: BLE001
        return Check("State (db, logs)", FAIL, f"{type(e).__name__}: {e}")
    detail = f"{db_path.parent.name}/{db_path.name}, {logs_dir.name}/"
    return Check("State (db, logs)", PASS, detail)


def check_config(cfg: dict[str, Any]) -> Check:
    src: Path = cfg["_source"]
    if src.name == "config.example.yaml":
        return Check("Config", WARN, "using config.example.yaml; copy it to config.local.yaml")
    return Check("Config", PASS, src.name)


def run_checks(cfg: dict[str, Any]) -> list[Check]:
    return [
        check_python(),
        check_config(cfg),
        check_imports(),
        check_key(),
        check_gemini(cfg),
        check_chrome(),
        check_disk(cfg),
        check_ram(cfg),
        check_folders(cfg),
        check_state(),
    ]
