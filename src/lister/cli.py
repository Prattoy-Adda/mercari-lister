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


if __name__ == "__main__":
    app()
