"""Review queue logic for `lister review` (no Gradio here, so all of it is testable).

listing.json in output/<id>/ is the hand-off to the Phase 6 poster. Review edits it in place:
`photos` is the final ordered list (photo 1 may be 01.jpg, cropped, or
01_original.jpg, the full photo), and the text fields and `price_jpy` hold the owner's edits.

Products are never removed from the database (status deleted / merged instead), so the
sha256 dedupe keeps `lister prepare` from importing those photos again.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from lister import db
from lister.describe import (
    CONDITIONS,
    EMOJI_RE,
    PRICE_MAX,
    PRICE_MIN,
    TITLE_MAX,
    _read_research,
    apply_price_rules,
    write_listing,
)

DESC_LIMIT = 1000  # Mercari's description limit
MAX_PHOTOS = 20
FIELDS = ("title_ja", "description_ja", "category_path_ja", "condition", "price_jpy")
MAIN_CLEANED, MAIN_ORIGINAL = "01.jpg", "01_original.jpg"
GONE = ("deleted", "merged", "posted")


class ReviewError(ValueError):
    """A problem to show to the owner (not a crash)."""


@dataclass
class Item:
    product_id: str
    status: str
    fields: dict[str, Any]
    photos: list[str]
    price_low: int = 0
    price_high: int = 0
    suggested: int = 0
    confidence: float = 0.0
    reason: str = ""
    price_rules: list[str] = field(default_factory=list)
    sources: list[dict[str, str]] = field(default_factory=list)
    web_search: bool = False


# ---------- queue ----------


def counters(con: sqlite3.Connection) -> dict[str, int]:
    rows = dict(con.execute("select status, count(*) from products group by status").fetchall())
    today = datetime.now().date().isoformat()
    posted_today = con.execute(
        "select count(*) from products where status='posted' and posted_at >= ?", (today,)
    ).fetchone()[0]
    return {
        "grouped": rows.get("grouped", 0) + rows.get("cleaned", 0),
        "ready": rows.get("ready_for_review", 0),
        "approved": rows.get("approved", 0),
        "filling": rows.get("filling", 0),
        "posted_today": posted_today,
        "failed": rows.get("clean_failed", 0) + rows.get("describe_failed", 0),
    }


def queue(con: sqlite3.Connection) -> list[str]:
    rows = con.execute("select id from products where status='ready_for_review' order by id")
    return [r[0] for r in rows]


def next_id(con: sqlite3.Connection, current: str | None) -> str | None:
    """The next product waiting for review after `current` (wrapping), or None."""
    ids = [i for i in queue(con) if i != current]
    if not ids:
        return None
    if current is None:
        return ids[0]
    return next((i for i in ids if i > current), ids[0])


# ---------- one product ----------


def listing_path(output: Path, pid: str) -> Path:
    return output / pid / "listing.json"


def read_listing(output: Path, pid: str) -> dict[str, Any]:
    path = listing_path(output, pid)
    if not path.exists():
        raise ReviewError(f"{pid} has no listing.json yet (run `lister prepare`).")
    return json.loads(path.read_text(encoding="utf-8"))


def write_listing_file(output: Path, pid: str, listing: dict[str, Any]) -> None:
    """Atomic write: a crash never leaves a half-written listing.json."""
    path = listing_path(output, pid)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(listing, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load(con: sqlite3.Connection, output: Path, pid: str) -> Item:
    row = con.execute("select status from products where id=?", (pid,)).fetchone()
    if row is None:
        raise ReviewError(f"Unknown product {pid}.")
    lst = read_listing(output, pid)
    research = lst.get("research") or {}
    return Item(
        product_id=pid,
        status=row[0],
        fields={k: lst.get(k, "") for k in FIELDS},
        photos=[p for p in lst.get("photos", []) if Path(p).exists()],
        price_low=int(lst.get("price_low_jpy") or 0),
        price_high=int(lst.get("price_high_jpy") or 0),
        suggested=int(lst.get("suggested_price_jpy") or 0),
        confidence=float(lst.get("confidence") or 0),
        reason=lst.get("price_reason_ja", ""),
        price_rules=list(lst.get("price_rules", [])),
        sources=[s for s in research.get("sources", []) if _is_web(s.get("uri", ""))],
        web_search=bool(research.get("web_search")),
    )


def _is_web(uri: str) -> bool:
    return uri.startswith(("https://", "http://"))


def parse_price(value: Any) -> int | None:
    text = re.sub(r"[¥,\s円]", "", str(value if value is not None else ""))
    try:
        return int(float(text))
    except ValueError:
        return None


def validate(fields: dict[str, Any], photos: list[str]) -> list[str]:
    errors = []
    title = str(fields.get("title_ja") or "").strip()
    if not title:
        errors.append("Title is empty.")
    elif len(title) > TITLE_MAX:
        errors.append(f"Title is {len(title)} characters; max {TITLE_MAX}.")
    if EMOJI_RE.search(title):
        errors.append("Title contains emoji.")
    desc = str(fields.get("description_ja") or "").strip()
    if not desc:
        errors.append("Description is empty.")
    elif len(desc) > DESC_LIMIT:
        errors.append(f"Description is {len(desc)} characters; max {DESC_LIMIT}.")
    if not str(fields.get("category_path_ja") or "").strip():
        errors.append("Category is empty.")
    if fields.get("condition") not in CONDITIONS:
        errors.append("Pick a condition.")
    price = parse_price(fields.get("price_jpy"))
    if price is None:
        errors.append("Price must be a whole number of yen.")
    elif not PRICE_MIN <= price <= PRICE_MAX:
        errors.append(f"Price must be ¥{PRICE_MIN:,} to ¥{PRICE_MAX:,}.")
    if not photos:
        errors.append("At least one photo is needed.")
    elif len(photos) > MAX_PHOTOS:
        errors.append(f"{len(photos)} photos; Mercari allows {MAX_PHOTOS}.")
    return errors


def save(output: Path, pid: str, fields: dict[str, Any], photos: list[str], **extra) -> None:
    """Save edits without checking them (so nothing typed is lost when moving on)."""
    lst = read_listing(output, pid)
    for k in FIELDS:
        if k in fields and fields[k] is not None:
            lst[k] = fields[k]
    price = parse_price(fields.get("price_jpy"))
    if price is not None:
        lst["price_jpy"] = price
    for k in ("title_ja", "description_ja", "category_path_ja"):
        if isinstance(lst.get(k), str):
            lst[k] = lst[k].strip()
    lst["photos"] = list(photos)
    lst.update(extra)
    write_listing_file(output, pid, lst)


def approve(
    con: sqlite3.Connection, output: Path, pid: str, fields: dict[str, Any], photos: list[str]
) -> list[str]:
    """Check, save and approve. Returns the problems instead if there are any."""
    errors = validate(fields, photos)
    if errors:
        return errors
    now = datetime.now().isoformat(timespec="seconds")
    save(output, pid, fields, photos, reviewed_at=now)
    with con:
        con.execute(
            "update products set status='approved', reviewed_at=?, error=null where id=?",
            (now, pid),
        )
    return []


def delete_product(con: sqlite3.Connection, pid: str) -> None:
    with con:
        con.execute("update products set status='deleted', error=null where id=?", (pid,))


# ---------- photo list ----------


def move(photos: list[str], i: int, delta: int) -> list[str]:
    out = list(photos)
    j = i + delta
    if 0 <= i < len(out) and 0 <= j < len(out):
        out[i], out[j] = out[j], out[i]
    return out


def remove(photos: list[str], i: int) -> list[str]:
    """Drop a photo from the listing (the file itself is kept)."""
    if len(photos) <= 1:
        raise ReviewError("A listing needs at least one photo.")
    return [p for k, p in enumerate(photos) if k != i]


def toggle_main(photos: list[str]) -> list[str]:
    """Swap the main shot between the cropped version and the full photo."""
    swap = {MAIN_CLEANED: MAIN_ORIGINAL, MAIN_ORIGINAL: MAIN_CLEANED}
    out = []
    changed = False
    for p in photos:
        path = Path(p)
        if path.name in swap and not changed and (path.parent / swap[path.name]).exists():
            out.append(str(path.parent / swap[path.name]))
            changed = True
        else:
            out.append(p)
    if not changed:
        raise ReviewError("The main photo is not in the list.")
    return out


def real_background(photos: list[str]) -> list[str]:
    """Photos as Gemini should see them: the main shot with its real background."""
    return [
        str(Path(p).with_name(MAIN_ORIGINAL)) if Path(p).name == MAIN_CLEANED else p for p in photos
    ]


# ---------- regenerate ----------


def regenerate(
    con: sqlite3.Connection,
    output: Path,
    pid: str,
    cfg: dict[str, Any],
    caller: Any,
    photos: list[str],
) -> dict[str, Any]:
    """New title/description/price from Gemini, reusing the saved research (1 call)."""
    from lister.gemini import DailyLimitReached
    from lister.images import load_image

    lst = read_listing(output, pid)
    cached = _read_research(output / pid / "research.json")
    text = cached[0] if cached else (lst.get("research") or {}).get("text", "")
    imgs = [load_image(Path(p), 768) for p in real_background(photos)[:4]]
    try:
        draft = write_listing(caller, imgs, text)
    except DailyLimitReached as e:
        raise ReviewError("Gemini daily limit reached; try again tomorrow.") from e
    except ValueError as e:
        raise ReviewError(f"Gemini did not give a valid listing: {e}") from e
    price, steps = apply_price_rules(draft, cfg)
    lst.update(draft.model_dump())
    lst.update(
        price_jpy=price,
        price_rules=steps,
        photos=list(photos),
        model=caller.last_model,
        regenerated_at=datetime.now().isoformat(timespec="seconds"),
    )
    write_listing_file(output, pid, lst)
    return {k: lst[k] for k in FIELDS}


# ---------- merge / split ----------


def _photo_number(path: Path) -> int:
    m = re.fullmatch(r"(\d+)(?:_original)?\.jpg", path.name)
    return int(m.group(1)) if m else 0


def _listing_or_clean_photos(con, output: Path, pid: str) -> list[str]:
    path = listing_path(output, pid)
    if path.exists():
        return list(json.loads(path.read_text(encoding="utf-8")).get("photos", []))
    rows = con.execute(
        "select path from clean_photos where product_id=? and kind!='main_original'"
        " order by position",
        (pid,),
    )
    return [r[0] for r in rows]


def _sha_for(con, pid: str, path: str) -> str | None:
    row = con.execute(
        "select source_sha from clean_photos where product_id=? and path=?", (pid, path)
    ).fetchone()
    return row[0] if row else None


def _move_originals(con, output: Path, shas: list[str], to_pid: str, start: int) -> None:
    dest = output / to_pid / "originals"
    dest.mkdir(parents=True, exist_ok=True)
    for k, sha in enumerate(shas):
        row = con.execute(
            "select source_path, copy_path from photos where sha256=?", (sha,)
        ).fetchone()
        if row is None:
            continue
        pos = start + k
        target = dest / f"{pos:02d}_{Path(row['source_path']).name}"
        if row["copy_path"] and Path(row["copy_path"]).exists():
            shutil.move(row["copy_path"], target)
        con.execute(
            "update photos set product_id=?, position=?, copy_path=? where sha256=?",
            (to_pid, pos, str(target), sha),
        )


def previous_product(con: sqlite3.Connection, pid: str) -> str | None:
    marks = ",".join("?" * len(GONE))
    row = con.execute(
        f"select id from products where id < ? and status not in ({marks})"
        " order by id desc limit 1",
        (pid, *GONE),
    ).fetchone()
    return row[0] if row else None


def merge_into_previous(con: sqlite3.Connection, output: Path, pid: str) -> tuple[str, str]:
    """Append this product's photos to the previous product. Returns (prev_id, note)."""
    prev = previous_product(con, pid)
    if prev is None:
        raise ReviewError("There is no earlier product to merge into.")
    mine = real_background(_listing_or_clean_photos(con, output, pid))
    theirs = _listing_or_clean_photos(con, output, prev)
    prev_dir = output / prev / "photos"
    prev_dir.mkdir(parents=True, exist_ok=True)
    number = max((_photo_number(p) for p in prev_dir.glob("*.jpg")), default=0)
    max_pos = con.execute(
        "select coalesce(max(position), 0) from photos where product_id=?", (prev,)
    ).fetchone()[0]

    copied: list[str] = []
    try:
        with con:
            shas = []
            for src in mine:
                sha = _sha_for(con, pid, src)
                number += 1
                target = prev_dir / f"{number:02d}.jpg"
                shutil.copy2(src, target)
                copied.append(str(target))
                con.execute(
                    "insert or replace into clean_photos(product_id, position, kind, path,"
                    " source_sha) values (?,?,?,?,?)",
                    (prev, number, "photo", str(target), sha or ""),
                )
                if sha:
                    shas.append(sha)
            rest = [
                r[0]
                for r in con.execute(
                    "select sha256 from photos where product_id=? order by position", (pid,)
                )
                if r[0] not in shas
            ]  # photos that never made it into the listing still move with the product
            _move_originals(con, output, shas + rest, prev, max_pos + 1)
            con.execute(
                "update products set status='merged', error=? where id=?",
                (f"merged into {prev}", pid),
            )
            con.execute(
                "update products set status='ready_for_review' where id=? and status='approved'",
                (prev,),
            )
    except Exception:
        for c in copied:
            Path(c).unlink(missing_ok=True)
        raise

    note = ""
    combined = theirs + copied
    if len(combined) > MAX_PHOTOS:
        note = f"{len(combined)} photos; kept the first {MAX_PHOTOS} in the listing."
        combined = combined[:MAX_PHOTOS]
    if listing_path(output, prev).exists():
        lst = read_listing(output, prev)
        lst["photos"] = combined
        write_listing_file(output, prev, lst)
    return prev, note


def split(con: sqlite3.Connection, output: Path, pid: str, positions: list[int]) -> str:
    """Move the photos at these 1-based positions into a new product (status grouped);
    the next `lister prepare` cleans and describes it. Returns the new id."""
    photos = list(read_listing(output, pid)["photos"])
    chosen = sorted({int(p) for p in positions})
    if not chosen:
        raise ReviewError("Tick the photos that belong to the new product first.")
    if any(not 1 <= p <= len(photos) for p in chosen):
        raise ReviewError("Unknown photo number.")
    if 1 in chosen or any(
        Path(photos[p - 1]).name in (MAIN_CLEANED, MAIN_ORIGINAL) for p in chosen
    ):
        raise ReviewError(
            "Photo 1 stays with this product; move another photo to position 1 first."
        )
    if len(chosen) >= len(photos):
        raise ReviewError("At least one photo must stay with this product.")
    moving = [photos[p - 1] for p in chosen]
    shas = [s for s in (_sha_for(con, pid, p) for p in moving) if s]
    if not shas:
        raise ReviewError("Could not find the original files for those photos.")

    new_id = db.next_product_ids(con, 1)[0]
    now = datetime.now().isoformat(timespec="seconds")
    with con:
        con.execute(
            "insert into products(id, status, method, created_at) values (?,?,?,?)",
            (new_id, "grouped", "split", now),
        )
        _move_originals(con, output, shas, new_id, 1)
        con.executemany(
            "delete from clean_photos where product_id=? and path=?", [(pid, p) for p in moving]
        )
    lst = read_listing(output, pid)
    lst["photos"] = [p for p in photos if p not in moving]
    write_listing_file(output, pid, lst)
    return new_id
