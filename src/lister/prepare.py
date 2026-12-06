"""`lister prepare`: group -> clean -> describe over the whole inbox, filling the queue.

Safe to run again at any time (the nightly launchd job does exactly that):
- photos already grouped are skipped by sha256; cleaned / described products are not redone;
- failed products are retried on later runs, after the new ones, until they have failed
  `prepare.max_attempts` times in a row (then they are listed as "gave up");
- when the Gemini daily quota is used up, describe stops cleanly and the next run continues.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from lister import db

log = logging.getLogger("lister.prepare")

# progress(stage, done, total, product_id)
Progress = Callable[[str, int, int, str], None]

DAILY_LIMIT_NOTE = "Gemini daily limit reached; the rest continues on the next run."


@dataclass
class Failure:
    product_id: str
    stage: str
    reason: str


@dataclass
class PrepareSummary:
    new_products: int = 0
    already_grouped: int = 0
    cleaned: int = 0
    ready: list[str] = field(default_factory=list)
    failed: list[Failure] = field(default_factory=list)
    gave_up: list[Failure] = field(default_factory=list)
    waiting: int = 0  # products still to be described (e.g. after the daily limit)
    queue_ready: int = 0
    gemini_calls: int = 0
    gemini_today: int = 0
    gemini_per_day: int = 0
    stopped: str = ""
    no_key: bool = False
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)


def pending(
    con: sqlite3.Connection,
    new_status: str,
    failed_status: str,
    max_attempts: int | None,
) -> tuple[list[str], list[sqlite3.Row]]:
    """(ids to work on: new ones first, then failed ones to retry; failed rows given up on)."""
    new = [
        r[0]
        for r in con.execute("select id from products where status=? order by id", (new_status,))
    ]
    failed = con.execute(
        "select id, error, attempts from products where status=? order by id", (failed_status,)
    ).fetchall()
    retry = [r["id"] for r in failed if max_attempts is None or r["attempts"] < max_attempts]
    gave_up = [r for r in failed if max_attempts is not None and r["attempts"] >= max_attempts]
    return new + retry, gave_up


def run_prepare(
    cfg: dict[str, Any],
    con: sqlite3.Connection,
    *,
    client: Any = None,
    embedder: Any = None,
    remover: Any = None,
    use_gemini_group: bool = True,
    retry_failed: bool = False,
    progress: Progress | None = None,
) -> PrepareSummary:
    """Run every stage. Heavy parts (Gemini client, CLIP, rembg) can be injected for tests."""
    from lister.gemini import DailyLimitReached, GeminiCaller

    t0 = time.perf_counter()
    s = PrepareSummary()
    report = progress or (lambda stage, done, total, pid: None)
    output: Path = cfg["paths"]["output"]
    max_attempts = None if retry_failed else int(cfg.get("prepare", {}).get("max_attempts", 3))
    s.gemini_per_day = int(cfg.get("gemini", {}).get("requests_per_day", 250))
    log.info("prepare started (config %s)", cfg.get("_source", "?"))

    try:
        caller: GeminiCaller | None = GeminiCaller(cfg, con, client)
    except RuntimeError as e:  # no key stored
        caller = None
        s.no_key = True
        s.stopped = f"{e} Grouping and cleaning ran; describing was skipped."
        log.warning("%s", e)

    _stage_group(cfg, con, caller, embedder, use_gemini_group, s, report)
    _stage_clean(cfg, con, output, remover, max_attempts, s, report)

    ids, gave_up = pending(con, "cleaned", "describe_failed", max_attempts)
    s.gave_up += [Failure(r["id"], "describe", r["error"] or "") for r in gave_up]
    if caller is not None:
        from lister import describe as desc

        report("describe", 0, len(ids), "")
        for i, pid in enumerate(ids):
            report("describe", i, len(ids), pid)
            try:
                r = desc.describe_product(con, pid, output, cfg, caller)
            except DailyLimitReached as e:
                s.stopped = DAILY_LIMIT_NOTE
                log.warning("describe stopped at %s: %s", pid, e)
                break
            if r.ok:
                s.ready.append(pid)
                log.info("describe %s: ready (price ¥%s)", pid, r.listing.get("price_jpy"))
            else:
                s.failed.append(Failure(pid, "describe", r.error))
                log.warning("describe %s failed: %s", pid, r.error)
            report("describe", i + 1, len(ids), pid)
        s.gemini_calls = caller.calls

    s.waiting = con.execute("select count(*) from products where status='cleaned'").fetchone()[0]
    s.queue_ready = con.execute(
        "select count(*) from products where status='ready_for_review'"
    ).fetchone()[0]
    s.gemini_today = db.gemini_calls_today(con)
    s.seconds = time.perf_counter() - t0
    log.info(
        "prepare done: %d new, %d cleaned, %d ready, %d failed, %d gave up, %d waiting, "
        "Gemini calls %d (today %d, limit %d per model)%s",
        s.new_products,
        s.cleaned,
        len(s.ready),
        len(s.failed),
        len(s.gave_up),
        s.waiting,
        s.gemini_calls,
        s.gemini_today,
        s.gemini_per_day,
        f"; stopped: {s.stopped}" if s.stopped else "",
    )
    return s


def _stage_group(cfg, con, caller, embedder, use_gemini_group, s, report) -> None:
    from lister import group as grp
    from lister.gemini import GeminiSameProduct

    inbox: Path = cfg["paths"]["inbox"]
    report("group", 0, 1, "")
    if not inbox.is_dir():
        s.notes.append(f"Inbox folder not found: {inbox}")
        log.warning("inbox not found: %s", inbox)
        report("group", 1, 1, "")
        return
    try:
        embed = embedder or grp.ClipEmbedder(cfg["grouping"]["clip_model"], con)
        judge = GeminiSameProduct(cfg, con, caller=caller) if caller and use_gemini_group else None
        res = grp.run_group(cfg, con, embed, judge)
    except Exception as e:  # noqa: BLE001 - still clean/describe what is already queued
        s.failed.append(Failure("(inbox)", "group", f"{type(e).__name__}: {str(e)[:300]}"))
        log.exception("group failed")
        report("group", 1, 1, "")
        return
    s.new_products = len(res.groups)
    s.already_grouped = len(res.duplicates)
    s.notes += list(dict.fromkeys(res.notes))
    for g in res.groups:
        log.info("group %s: %d photos (%s)", g.product_id, len(g.photos), g.method)
    if res.separators:
        log.info("separator photos dropped: %s", ", ".join(p.name for p in res.separators))
    report("group", 1, 1, "")


def _stage_clean(cfg, con, output, remover, max_attempts, s, report) -> None:
    from lister import images

    ids, gave_up = pending(con, "grouped", "clean_failed", max_attempts)
    s.gave_up += [Failure(r["id"], "clean", r["error"] or "") for r in gave_up]
    report("clean", 0, len(ids), "")
    if not ids:
        return
    icfg = cfg.get("images", {})
    rem = remover
    if rem is None and images.remove_background(cfg):  # rembg only when turned on
        rem = images.BackgroundRemover(
            icfg.get("rembg_model", "isnet-general-use"), icfg.get("rembg_fallback_model", "u2net")
        )
    try:
        for i, pid in enumerate(ids):
            report("clean", i, len(ids), pid)
            r = images.clean_product(con, pid, output, cfg, rem)
            if r.ok:
                s.cleaned += 1
                log.info("clean %s: %d photos in %.1f s", pid, r.photos, r.seconds)
            else:
                s.failed.append(Failure(pid, "clean", r.error))
                log.warning("clean %s failed: %s", pid, r.error)
            for note in r.notes:
                log.info("clean %s: %s", pid, note)
            report("clean", i + 1, len(ids), pid)
    finally:
        if remover is None and rem is not None:
            rem.close()  # free the rembg model before Gemini work (8 GB iMac)


# ---------- logging and single-run lock ----------


def setup_logging(logs_dir: Path, echo: bool = False) -> Path:
    """Log to logs/prepare-YYYYMMDD.log (and to stdout when `echo`, e.g. under launchd)."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / f"prepare-{datetime.now():%Y%m%d}.log"
    root = logging.getLogger("lister")
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    if echo:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        root.addHandler(sh)
    return path


class AlreadyRunning(RuntimeError):
    pass


@contextmanager
def run_lock(path: Path) -> Iterator[None]:
    """Stop a second prepare (e.g. the nightly job while one is run by hand)."""
    import psutil

    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                pid = int(path.read_text(encoding="utf-8").strip() or 0)
            except (OSError, ValueError):
                pid = 0
            if pid and psutil.pid_exists(pid):
                raise AlreadyRunning(f"lister prepare is already running (pid {pid}).") from None
            path.unlink(missing_ok=True)  # left over from a crash
    else:
        raise AlreadyRunning(f"Could not take the lock {path}.")
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        path.unlink(missing_ok=True)
