"""SQLite queue at data/app.db: products, photos, embedding cache, Gemini call log."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np

from lister import config

SCHEMA = """
create table if not exists products (
    id          text primary key,
    status      text not null,
    method      text not null,
    created_at  text not null
);
create table if not exists photos (
    sha256      text primary key,
    product_id  text references products(id),
    position    integer not null,
    source_path text not null,
    copy_path   text,
    captured_at text not null,
    time_source text not null
);
create table if not exists embeddings (
    sha256  text not null,
    model   text not null,
    vector  blob not null,
    primary key (sha256, model)
);
create table if not exists clean_photos (
    product_id  text not null references products(id),
    position    integer not null,
    kind        text not null,  -- 'main_cleaned', 'main_original', 'photo'
    path        text not null,
    source_sha  text not null,
    primary key (product_id, kind, position)
);
create table if not exists gemini_calls (
    id      integer primary key autoincrement,
    kind    text not null,
    model   text not null,
    at      text not null,
    ok      integer not null
);
"""


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    _migrate(con)
    return con


def _migrate(con: sqlite3.Connection) -> None:
    cols = {r[1] for r in con.execute("pragma table_info(products)")}
    if "error" not in cols:
        con.execute("alter table products add column error text")
    con.commit()


def set_status(con: sqlite3.Connection, product_id: str, status: str, error: str | None = None):
    con.execute("update products set status=?, error=? where id=?", (status, error, product_id))
    con.commit()


def known_hashes(con: sqlite3.Connection) -> set[str]:
    return {r[0] for r in con.execute("select sha256 from photos")}


def get_embedding(con: sqlite3.Connection, sha256: str, model: str) -> np.ndarray | None:
    row = con.execute(
        "select vector from embeddings where sha256=? and model=?", (sha256, model)
    ).fetchone()
    return None if row is None else np.frombuffer(row[0], dtype=np.float32)


def put_embedding(con: sqlite3.Connection, sha256: str, model: str, vec: np.ndarray) -> None:
    con.execute(
        "insert or replace into embeddings(sha256, model, vector) values (?,?,?)",
        (sha256, model, np.asarray(vec, dtype=np.float32).tobytes()),
    )


def log_gemini_call(con: sqlite3.Connection, kind: str, model: str, ok: bool) -> None:
    con.execute(
        "insert into gemini_calls(kind, model, at, ok) values (?,?,?,?)",
        (kind, model, datetime.now().isoformat(timespec="seconds"), int(ok)),
    )


def gemini_calls_today(con: sqlite3.Connection) -> int:
    today = datetime.now().date().isoformat()
    return con.execute("select count(*) from gemini_calls where at >= ?", (today,)).fetchone()[0]


def next_product_ids(con: sqlite3.Connection, count: int, day: str | None = None) -> list[str]:
    """IDs like 20261206-001, continuing today's numbering."""
    day = day or datetime.now().strftime("%Y%m%d")
    rows = con.execute("select id from products where id like ?", (f"{day}-%",)).fetchall()
    start = max((int(r[0].split("-")[1]) for r in rows), default=0) + 1
    return [f"{day}-{n:03d}" for n in range(start, start + count)]
