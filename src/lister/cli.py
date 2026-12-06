"""The `lister` command line."""

from __future__ import annotations

import getpass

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
) -> None:
    """Make listing photos: main photo on white, others gently fixed, 1080x1080."""
    from lister import db, images

    cfg = load_config()
    icfg = cfg.get("images", {})
    con = db.connect()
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
                        desc.describe_product(con, pid, cfg["paths"]["output"], cfg, caller)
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
