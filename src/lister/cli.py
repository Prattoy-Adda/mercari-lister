"""The `lister` command line."""

from __future__ import annotations

import getpass
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from lister import __version__, keystore
from lister.config import load_config

app = typer.Typer(help="Mercari Lister: photos -> listing queue -> human-posted Mercari forms.")
console = Console()

STATUS_STYLE = {"PASS": "green", "WARN": "yellow", "FAIL": "red", "SKIP": "dim"}


@app.callback()
def main() -> None:
    """Mercari Lister."""


@app.command()
def version() -> None:
    """Print the version."""
    console.print(__version__)


@app.command("set-key")
def set_key() -> None:
    """Store the Gemini API key in the OS keyring (Credential Manager / Keychain)."""
    value = getpass.getpass("Paste your Gemini API key (it will not be shown): ")
    try:
        keystore.set_gemini_key(value)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from e
    console.print(f"[green]Stored[/green] in {keystore.keyring_backend_name()}.")


@app.command()
def doctor() -> None:
    """Check Python, packages, the stored key, a tiny Gemini call, Chrome, disk and RAM."""
    from lister.doctor import FAIL, run_checks

    cfg = load_config()
    checks = run_checks(cfg)
    table = Table(title="lister doctor")
    table.add_column("Check")
    table.add_column("Result")
    table.add_column("Detail", overflow="fold")
    for c in checks:
        style = STATUS_STYLE.get(c.status, "")
        table.add_row(c.name, f"[{style}]{c.status}[/{style}]", c.detail)
    console.print(table)
    if any(c.status == FAIL for c in checks):
        raise typer.Exit(1)


@app.command()
def group(
    no_gemini: bool = typer.Option(False, "--no-gemini", help="Never ask Gemini; CLIP only."),
) -> None:
    """Split the inbox into products and copy originals to output/<id>/originals/."""
    from lister import db
    from lister import group as grp

    cfg = load_config()
    con = db.connect()
    try:
        embedder = grp.ClipEmbedder(cfg["grouping"]["clip_model"], con)
        judge = None
        if not no_gemini:
            from lister.gemini import GeminiSameProduct

            try:
                judge = GeminiSameProduct(cfg, con)
            except RuntimeError as e:
                console.print(f"[yellow]{e} Borderline splits use CLIP only.[/yellow]")
        with console.status("Grouping photos..."):
            result = grp.run_group(cfg, con, embedder, judge)
    finally:
        con.close()

    table = Table(title=f"lister group: {len(result.groups)} products")
    for col in ("Product", "Photos", "First file", "Method"):
        table.add_column(col)
    for g in result.groups:
        table.add_row(g.product_id, str(len(g.photos)), g.photos[0].path.name, g.method)
    console.print(table)
    if result.separators:
        console.print("Separator photos dropped: " + ", ".join(p.name for p in result.separators))
    if result.duplicates:
        console.print(f"Skipped {len(result.duplicates)} duplicate or already-grouped photos.")
    console.print(f"Gemini same-product checks: {result.gemini_calls}")
    for note in dict.fromkeys(result.notes):
        console.print(f"[yellow]{note}[/yellow]")


@app.command()
def clean(
    product: str = typer.Option(None, help="Clean only this product id."),
    redo: bool = typer.Option(False, "--redo", help="Also redo products already cleaned."),
    refresh: bool = typer.Option(
        False,
        "--refresh",
        help="Re-render existing listing photos with the current crop settings "
        "(keeps status, text and photo order; no Gemini).",
    ),
) -> None:
    """Make listing photos: cropped to the product and centred, real background, 1080x1080."""
    from lister import db, images

    cfg = load_config()
    icfg = cfg.get("images", {})
    con = db.connect()
    if refresh:
        try:
            with console.status("Re-rendering listing photos..."):
                r = images.refresh_photos(con, cfg)
        finally:
            con.close()
        console.print(f"Re-rendered {r.photos} photos of {r.products} products.")
        if r.skipped:
            console.print(f"[yellow]Skipped {r.skipped} (file or original missing).[/yellow]")
        return
    remover = None
    if images.remove_background(cfg):
        remover = images.BackgroundRemover(
            icfg.get("rembg_model", "isnet-general-use"), icfg.get("rembg_fallback_model", "u2net")
        )
    ids = [product] if product else images.products_to_clean(con, redo)
    if not ids:
        console.print("Nothing to clean. Run `lister group` first (or use --redo).")
        con.close()
        return
    results = []
    try:
        for i, pid in enumerate(ids, start=1):
            with console.status(f"Cleaning {pid} ({i}/{len(ids)})..."):
                results.append(images.clean_product(con, pid, cfg["paths"]["output"], cfg, remover))
    finally:
        if remover is not None:
            remover.close()
        con.close()

    table = Table(title=f"lister clean: {sum(r.ok for r in results)}/{len(results)} cleaned")
    for col in ("Product", "Result", "Photos", "Main photo from", "Seconds"):
        table.add_column(col)
    for r in results:
        status = "[green]ok[/green]" if r.ok else f"[red]{r.error[:60]}[/red]"
        table.add_row(r.product_id, status, str(r.photos), r.main_source, f"{r.seconds:.1f}")
    console.print(table)
    ok = [r.seconds for r in results if r.ok]
    if ok:
        console.print(
            f"Average {sum(ok) / len(ok):.1f} s per product (includes model load on the first)."
        )
    for r in results:
        for note in r.notes:
            console.print(f"[yellow]{r.product_id}: {note}[/yellow]")


@app.command()
def describe(
    product: str = typer.Option(None, help="Describe only this product id."),
    redo: bool = typer.Option(False, "--redo", help="Also redo products already described."),
    show: bool = typer.Option(True, help="Print each listing.json (research text shortened)."),
) -> None:
    """Gemini researches prices (Google Search) and writes the listing JSON."""
    import json

    from lister import db
    from lister import describe as desc
    from lister.gemini import DailyLimitReached, GeminiCaller

    cfg = load_config()
    con = db.connect()
    try:
        caller = GeminiCaller(cfg, con)
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from e
    ids = [product] if product else desc.products_to_describe(con, redo)
    if not ids:
        console.print("Nothing to describe. Run `lister clean` first (or use --redo).")
    results = []
    try:
        for i, pid in enumerate(ids, start=1):
            with console.status(f"Describing {pid} ({i}/{len(ids)})..."):
                try:
                    results.append(
                        desc.describe_product(
                            con, pid, cfg["paths"]["output"], cfg, caller, reuse_research=not redo
                        )
                    )
                except DailyLimitReached:
                    console.print("[yellow]Gemini daily limit reached; continue tomorrow.[/yellow]")
                    break
    finally:
        con.close()

    for r in results:
        if not r.ok:
            console.print(f"[red]{r.product_id}: {r.error}[/red]")
            continue
        if show:
            shown = dict(r.listing)
            text = shown["research"]["text"]
            shown["research"] = {
                **shown["research"],
                "text": text[:300] + ("…" if len(text) > 300 else ""),
            }
            console.rule(r.product_id)
            console.print_json(json.dumps(shown, ensure_ascii=False))
    ok = sum(r.ok for r in results)
    console.print(f"{ok}/{len(results)} ready for review. Gemini calls this run: {caller.calls}")


@app.command()
def prepare(
    retry_failed: bool = typer.Option(
        False, "--retry-failed", help="Also retry products that failed max_attempts times."
    ),
    no_gemini_group: bool = typer.Option(
        False, "--no-gemini-group", help="Group with CLIP only (save Gemini calls for listings)."
    ),
) -> None:
    """Run group -> clean -> describe over the whole inbox. Safe to rerun; resumes."""
    from rich.progress import BarColumn, MofNCompleteColumn, TextColumn, TimeElapsedColumn
    from rich.progress import Progress as Bar

    from lister import db
    from lister import prepare as prep
    from lister.config import DATA_DIR, LOGS_DIR

    cfg = load_config()
    interactive = sys.stdout.isatty()
    log_path = prep.setup_logging(LOGS_DIR, echo=not interactive)
    try:
        with prep.run_lock(DATA_DIR / "prepare.lock"):
            con = db.connect()
            try:
                if interactive:
                    columns = (
                        TextColumn("{task.description}"),
                        BarColumn(),
                        MofNCompleteColumn(),
                        TimeElapsedColumn(),
                    )
                    with Bar(*columns, console=console) as bar:
                        tasks: dict[str, int] = {}

                        def update(stage: str, done: int, total: int, pid: str) -> None:
                            if stage not in tasks:
                                tasks[stage] = bar.add_task(stage, total=max(total, 1))
                            label = f"{stage:<9} {pid}" if pid else stage
                            bar.update(
                                tasks[stage],
                                completed=done if total else 1,
                                total=max(total, 1),
                                description=label,
                            )

                        summary = prep.run_prepare(
                            cfg,
                            con,
                            use_gemini_group=not no_gemini_group,
                            retry_failed=retry_failed,
                            progress=update,
                        )
                else:
                    summary = prep.run_prepare(
                        cfg, con, use_gemini_group=not no_gemini_group, retry_failed=retry_failed
                    )
            finally:
                con.close()
    except prep.AlreadyRunning as e:
        console.print(f"[yellow]{e}[/yellow]")
        return
    _print_prepare_summary(summary, log_path)
    if summary.no_key:
        raise typer.Exit(1)


def _print_prepare_summary(s, log_path) -> None:
    t = Table(title="lister prepare", show_header=False)
    t.add_column("What")
    t.add_column("Count", justify="right")
    t.add_row("New products grouped", str(s.new_products))
    t.add_row("Photos skipped (already grouped)", str(s.already_grouped))
    t.add_row("Cleaned", str(s.cleaned))
    t.add_row("[green]Ready for review (this run)[/green]", f"[green]{len(s.ready)}[/green]")
    t.add_row("Ready for review (whole queue)", str(s.queue_ready))
    t.add_row("[red]Failed this run[/red]" if s.failed else "Failed this run", str(len(s.failed)))
    t.add_row("Gave up (failed too often)", str(len(s.gave_up)))
    t.add_row("Waiting for Gemini", str(s.waiting))
    t.add_row("Gemini calls this run", str(s.gemini_calls))
    t.add_row("Gemini calls today", f"{s.gemini_today} (limit {s.gemini_per_day} per model)")
    t.add_row("Time", f"{s.seconds / 60:.1f} min")
    console.print(t)
    for f in s.failed:
        console.print(f"[red]failed[/red] {f.product_id} ({f.stage}): {f.reason}")
    for f in s.gave_up:
        console.print(
            f"[yellow]gave up[/yellow] {f.product_id} ({f.stage}): {f.reason}"
            "  (retry with --retry-failed)"
        )
    for note in s.notes:
        console.print(f"[yellow]{note}[/yellow]")
    if s.stopped:
        console.print(f"[yellow]{s.stopped}[/yellow]")
    console.print(f"Log: {log_path}")


@app.command()
def review(
    browser: bool = typer.Option(
        True, "--browser/--no-browser", help="Open the page in the default browser."
    ),
    chrome: bool = typer.Option(False, "--chrome", help="Open the page in Google Chrome."),
) -> None:
    """Check, fix and approve listings on http://127.0.0.1:7860 (this computer only)."""
    from lister import config, review_ui

    url = review_ui.url_for()
    if review_ui.is_serving():
        # Already running (e.g. a second double-click on the launcher): just show it.
        console.print(f"The review page is already running at {url}")
        if chrome or browser:
            used = review_ui.open_in_chrome(url) if chrome else None
            if used is None:
                import webbrowser

                webbrowser.open(url)
        return
    console.print(f"Review page: {url}  (close this window or press Ctrl+C to stop)")

    def opened(u: str) -> None:
        console.print(f"Opened in {review_ui.open_in_chrome(u)}.")

    review_ui.launch(
        load_config(),
        config.DB_PATH,
        open_browser=browser and not chrome,
        open_with=opened if chrome else None,
    )


@app.command()
def start(
    skip_prepare: bool = typer.Option(False, "--skip-prepare", help="Only open the review page."),
) -> None:
    """One click: open the review page in Chrome, then prepare any new photos in the inbox
    while it is open (new products appear as they finish). The Desktop icon runs this."""
    from lister import config, review_ui

    cfg = load_config()
    paths = cfg.get("paths", {})
    for key in ("inbox", "output", "posted"):
        if key in paths:
            Path(paths[key]).mkdir(parents=True, exist_ok=True)

    if review_ui.is_serving():  # already open from an earlier click: just show it
        review(browser=False, chrome=True)
        return

    def opened(u: str) -> None:
        console.print(f"Review page: {u}  (opened in {review_ui.open_in_chrome(u)})")

    app_ = review_ui.launch(cfg, config.DB_PATH, open_browser=False, block=False, open_with=opened)
    if not skip_prepare:
        console.rule("Preparing new photos (the review page is already open)")
        console.print(f"Inbox: {paths.get('inbox', '?')}")
        if not keystore.get_gemini_key() and sys.stdin.isatty():
            console.print("[yellow]No Gemini API key stored yet.[/yellow]")
            try:
                set_key()
            except typer.Exit:
                console.print("Skipping the listing text for now; photos are still prepared.")
        try:
            prepare(retry_failed=False, no_gemini_group=False)
        except typer.Exit:
            pass  # summary already printed (e.g. no key); the review page stays open
        except Exception as e:  # noqa: BLE001 - never take the review page down
            console.print(f"[red]Prepare stopped: {type(e).__name__}: {e}[/red]")
            console.print("Details are in logs/. The review page stays open.")
    console.rule("Ready")
    console.print(
        "The review page is open in Chrome. Keep this window open while you work; "
        "close it (or press Ctrl+C) when you are done."
    )
    app_.block_thread()


@app.command()
def launcher() -> None:
    """Put a 'Mercari Lister' icon on the Desktop that opens the review page in Chrome."""
    from lister import launcher as lnch

    try:
        path = lnch.install()
    except RuntimeError as e:
        console.print(f"[yellow]{e}[/yellow]")
        raise typer.Exit(1) from e
    console.print(f"Created {path}")
    if path.suffix == ".command":
        console.print(
            "First time: right-click it > Open (macOS asks once). It opens in Terminal; "
            "close that window to stop the review page."
        )
    else:
        console.print(
            "Double-click it: it prepares new photos, then opens the review page. "
            "Close its window to stop."
        )


@app.command()
def post(
    login: bool = typer.Option(False, "--login", help="Open Mercari in Chrome to log in by hand."),
    snapshot: bool = typer.Option(
        False, "--snapshot", help="Save the sell page HTML + screenshot to logs/ (no filling)."
    ),
    mark_posted: str = typer.Option(None, "--mark-posted", help="Mark this product posted."),
    url: str = typer.Option(None, "--url", help="Item URL for --mark-posted."),
    cancel: bool = typer.Option(False, "--cancel", help="Put the product being filled back."),
) -> None:
    """Fill the Mercari sell form for the next approved product. You press 出品する."""
    import time

    from lister import db
    from lister import post as pst
    from lister.review import ReviewError

    cfg = load_config()
    con = db.connect()
    try:
        if mark_posted:
            try:
                dst = pst.mark_posted(con, cfg, mark_posted, url)
            except ReviewError as e:
                console.print(f"[red]{e}[/red]")
                raise typer.Exit(1) from e
            console.print(f"Marked {mark_posted} posted; folder moved to {dst}")
            return
        if cancel:
            console.print(pst.cancel_fill(con))
            return
        session = pst.PostSession(cfg)
        try:
            if login:
                console.print(pst.open_login(session))
                typer.prompt(
                    "Press Enter here when you are logged in", default="", show_default=False
                )
                return
            if snapshot:
                html, png = pst.snapshot(session)
                console.print(f"Saved {html}\n      {png}")
                return
            res = pst.fill_next(con, cfg, session)
            style = "green" if res.ok else "red"
            console.print(f"[{style}]{res.message}[/{style}]")
            if not res.ok:
                raise typer.Exit(1)
            console.print(
                "Waiting for 出品する (Ctrl+C to stop waiting; the product stays 'filling')."
            )
            try:
                while True:
                    done = pst.check_done(con, cfg, session)
                    if done:
                        console.print(f"[green]{done}[/green]")
                        return
                    if pst.filling_product(con) is None:
                        console.print("The product is no longer being filled.")
                        return
                    time.sleep(3)
            except KeyboardInterrupt:
                console.print(
                    "Stopped waiting. Later: `lister post --mark-posted ID --url ...` "
                    "or `lister post --cancel`."
                )
        except pst.RefusedHere as e:
            console.print(f"[yellow]{e}[/yellow]")
            raise typer.Exit(1) from e
        finally:
            if login or snapshot:
                session.close()
    finally:
        con.close()


class ScheduleAction(StrEnum):
    on = "on"
    off = "off"
    status = "status"


@app.command()
def schedule(
    action: Annotated[ScheduleAction, typer.Argument(help="on, off or status")],
) -> None:
    """Run `lister prepare` every night (02:00 by default) with launchd. iMac only."""
    from lister import schedule as sch
    from lister.platform_info import MacOnlyFeature

    try:
        if action is ScheduleAction.on:
            console.print(sch.turn_on(load_config()))
            console.print(sch.WAKE_HINT)
        elif action is ScheduleAction.off:
            console.print(sch.turn_off())
        else:
            console.print(sch.status())
    except MacOnlyFeature as e:
        console.print(f"[yellow]{e}[/yellow]")


@app.command()
def benchmark(
    photos_per_product: int = typer.Option(5, help="Assumed photos per product for the estimate."),
) -> None:
    """Time grouping, background removal and one Gemini call; estimate 50 products."""
    from lister.benchmark import estimate_50, run_benchmark

    cfg = load_config()
    with console.status("Benchmarking (first run downloads models)..."):
        res = run_benchmark(cfg)

    def fmt(s: float | None) -> str:
        return "n/a" if s is None else f"{s:.1f} s"

    t = Table(title=f"lister benchmark: {res.photos} photos -> {res.products} products")
    t.add_column("Step")
    t.add_column("Time")
    t.add_row("CLIP model load", fmt(res.clip_load_s))
    t.add_row(f"Grouping ({res.photos} photos)", fmt(res.group_s))
    t.add_row("rembg model load", fmt(res.rembg_load_s))
    t.add_row("Background removal, 1 photo", fmt(res.rembg_photo_s))
    t.add_row("One Gemini call", fmt(res.gemini_s))
    console.print(t)

    est = estimate_50(res, cfg, photos_per_product)
    e = Table(title=f"Estimate for 50 products ({photos_per_product} photos each)")
    e.add_column("Stage")
    e.add_column("Minutes")
    for stage, secs in est.items():
        e.add_row(stage, f"{secs / 60:.1f}")
    e.add_row("[bold]Total (without other photo fixes)[/bold]", f"{sum(est.values()) / 60:.1f}")
    console.print(e)
    for note in res.notes:
        console.print(f"[yellow]{note}[/yellow]")


if __name__ == "__main__":
    app()
