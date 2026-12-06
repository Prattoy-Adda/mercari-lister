"""`lister group`: split the inbox into products.

Order of evidence:
1. Subfolders of the inbox: each subfolder is one product.
2. Loose photos, sorted by capture time:
   a. separator photos (a blank sheet with NEXT written on it) split and are dropped;
      when any are found, only separators are used to split,
   b. otherwise split at time gaps over `grouping.time_gap_seconds`,
   c. and where CLIP similarity between neighbours drops below `grouping.clip_similarity`.
      Borderline similarities (within `grouping.borderline_margin`) are checked by Gemini.
Originals are never modified; they are copied to output/<product_id>/originals/.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from lister import config, db

register_heif_opener()

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic"}
EXIF_IFD = 0x8769
EXIF_DATETIME_ORIGINAL = 36867
EXIF_DATETIME = 306
SMALL_PX = 256  # working size for separator detection and CLIP


@dataclass
class PhotoFile:
    path: Path
    sha256: str
    captured_at: datetime
    time_source: str  # "exif" or "file"
    folder: str | None = None  # subfolder name when the inbox uses subfolders


@dataclass
class Group:
    photos: list[PhotoFile]
    method: str
    product_id: str = ""


@dataclass
class GroupResult:
    groups: list[Group]
    duplicates: list[Path] = field(default_factory=list)
    separators: list[Path] = field(default_factory=list)
    gemini_calls: int = 0
    notes: list[str] = field(default_factory=list)


# ---------- scanning ----------


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def capture_time(path: Path) -> tuple[datetime, str]:
    """EXIF DateTimeOriginal, then EXIF DateTime, then the file's modified time."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            raw = exif.get_ifd(EXIF_IFD).get(EXIF_DATETIME_ORIGINAL) or exif.get(EXIF_DATETIME)
        if raw:
            return datetime.strptime(str(raw).strip("\x00 "), "%Y:%m:%d %H:%M:%S"), "exif"
    except (OSError, ValueError):
        pass
    return datetime.fromtimestamp(path.stat().st_mtime), "file"


def _image_files(folder: Path, recursive: bool) -> list[Path]:
    it = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(
        p
        for p in it
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")
    )


def scan_inbox(inbox: Path, known: set[str]) -> tuple[list[PhotoFile], list[Path]]:
    """All new photos in the inbox (loose and in subfolders), and the skipped duplicates."""
    seen = set(known)
    photos: list[PhotoFile] = []
    duplicates: list[Path] = []
    entries: list[tuple[Path, str | None]] = [(p, None) for p in _image_files(inbox, False)]
    for sub in sorted(d for d in inbox.iterdir() if d.is_dir() and not d.name.startswith(".")):
        entries += [(p, sub.name) for p in _image_files(sub, True)]
    for path, folder in entries:
        digest = file_sha256(path)
        if digest in seen:
            duplicates.append(path)
            continue
        seen.add(digest)
        when, source = capture_time(path)
        photos.append(PhotoFile(path, digest, when, source, folder))
    return photos, duplicates


def load_small(path: Path, size: int = SMALL_PX) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im.draft("RGB", (size * 2, size * 2))  # fast JPEG downscale on decode
        im = im.convert("RGB")
        im.thumbnail((size, size))
        return im.copy()


# ---------- separator card ----------


def is_separator(img: Image.Image, cfg: dict[str, Any] | None = None) -> bool:
    """Cheap check for a mostly blank, low-colour sheet with a little dark writing on it."""
    s = (cfg or {}).get("separator", {})
    im = img.convert("RGB")
    w, h = im.size
    crop = im.crop((int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)))
    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    sat = np.asarray(crop.convert("HSV"), dtype=np.float32)[..., 1]
    paper = float(np.median(gray))
    if paper < s.get("min_paper_brightness", 140):
        return False
    if float(sat.mean()) > s.get("max_mean_saturation", 40):
        return False
    flat = float((np.abs(gray - paper) < 30).mean())
    ink = float((gray < paper - 80).mean())
    return flat >= s.get("min_flat_fraction", 0.75) and (
        s.get("min_ink_fraction", 0.003) <= ink <= s.get("max_ink_fraction", 0.2)
    )


# ---------- CLIP ----------


class ClipEmbedder:
    """fastembed CLIP vision model (ONNX, CPU) with a SQLite cache keyed by file hash."""

    def __init__(self, model_name: str, con: sqlite3.Connection):
        self.model_name = model_name
        self.con = con
        self._model = None

    def _load(self):
        if self._model is None:
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            from fastembed import ImageEmbedding

            # Keep the model in data/models, not the OS temp folder (which gets cleaned).
            cache = config.DATA_DIR / "models"
            cache.mkdir(parents=True, exist_ok=True)
            self._model = ImageEmbedding(
                model_name=self.model_name, cache_dir=str(cache), threads=2
            )
        return self._model

    def __call__(self, items: list[tuple[str, Image.Image]]) -> list[np.ndarray]:
        out: dict[str, np.ndarray] = {}
        todo = []
        for digest, img in items:
            cached = db.get_embedding(self.con, digest, self.model_name)
            if cached is not None:
                out[digest] = cached
            else:
                todo.append((digest, img))
        if todo:
            vecs = list(self._load().embed([img for _, img in todo], batch_size=8))
            for (digest, _), vec in zip(todo, vecs, strict=True):
                vec = np.asarray(vec, dtype=np.float32)
                vec = vec / (np.linalg.norm(vec) or 1.0)
                db.put_embedding(self.con, digest, self.model_name, vec)
                out[digest] = vec
            self.con.commit()
        return [out[d] for d, _ in items]


Embedder = Callable[[list[tuple[str, Image.Image]]], list[np.ndarray]]
Judge = Callable[[Image.Image, Image.Image], bool]


# ---------- splitting ----------


def split_loose(
    photos: list[PhotoFile],
    cfg: dict[str, Any],
    embed: Embedder,
    judge: Judge | None,
    result: GroupResult,
) -> list[Group]:
    if not photos:
        return []
    g = cfg.get("grouping", {})
    photos = sorted(photos, key=lambda p: (p.captured_at, p.path.name))
    small = {p.sha256: load_small(p.path) for p in photos}

    # a. separator cards
    flags = [is_separator(small[p.sha256], g) for p in photos]
    if any(flags):
        result.separators += [p.path for p, f in zip(photos, flags, strict=True) if f]
        groups: list[Group] = []
        current: list[PhotoFile] = []
        method = "first"
        for p, sep in zip(photos, flags, strict=True):
            if sep:
                if current:
                    groups.append(Group(current, method))
                current, method = [], "separator"
            else:
                current.append(p)
        if current:
            groups.append(Group(current, method))
        return groups

    # b + c. time gaps and CLIP similarity
    gap_s = float(g.get("time_gap_seconds", 90))
    thr = float(g.get("clip_similarity", 0.75))
    margin = float(g.get("borderline_margin", 0.05))
    vecs = embed([(p.sha256, small[p.sha256]) for p in photos])

    groups = [Group([photos[0]], "first")]
    for i in range(1, len(photos)):
        prev, cur = photos[i - 1], photos[i]
        gap = (cur.captured_at - prev.captured_at).total_seconds()
        sim = float(np.dot(vecs[i - 1], vecs[i]))
        if gap > gap_s:
            split, method = True, "time_gap"
        elif sim < thr - margin:
            split, method = True, "clip"
        elif sim < thr + margin and judge is not None:
            try:
                same = judge(load_small(prev.path, 384), load_small(cur.path, 384))
                result.gemini_calls += 1
                split, method = (not same), "gemini"
            except Exception as e:  # noqa: BLE001 - fall back to the threshold
                result.notes.append(f"Gemini check failed ({type(e).__name__}); used CLIP only")
                split, method = sim < thr, "clip"
        else:
            split, method = sim < thr, "clip"
        if split:
            groups.append(Group([cur], method))
        else:
            groups[-1].photos.append(cur)
    return groups


def group_photos(
    photos: list[PhotoFile],
    cfg: dict[str, Any],
    embed: Embedder,
    judge: Judge | None,
    result: GroupResult,
) -> list[Group]:
    groups: list[Group] = []
    folders: dict[str, list[PhotoFile]] = {}
    for p in photos:
        if p.folder is not None:
            folders.setdefault(p.folder, []).append(p)
    for name in sorted(folders):
        groups.append(Group(sorted(folders[name], key=lambda p: p.path.name), "subfolder"))
    loose = [p for p in photos if p.folder is None]
    groups += split_loose(loose, cfg, embed, judge, result)
    return groups


# ---------- saving ----------


def save_groups(con: sqlite3.Connection, groups: list[Group], output: Path) -> None:
    """Insert products and photos and copy originals. All-or-nothing per run."""
    ids = db.next_product_ids(con, len(groups))
    now = datetime.now().isoformat(timespec="seconds")
    copied: list[Path] = []
    try:
        with con:
            for grp, pid in zip(groups, ids, strict=True):
                grp.product_id = pid
                dest = output / pid / "originals"
                dest.mkdir(parents=True, exist_ok=True)
                con.execute(
                    "insert into products(id, status, method, created_at) values (?,?,?,?)",
                    (pid, "grouped", grp.method, now),
                )
                for pos, p in enumerate(grp.photos, start=1):
                    target = dest / f"{pos:02d}_{p.path.name}"
                    shutil.copy2(p.path, target)
                    copied.append(target)
                    con.execute(
                        "insert into photos(sha256, product_id, position, source_path, copy_path,"
                        " captured_at, time_source) values (?,?,?,?,?,?,?)",
                        (
                            p.sha256,
                            pid,
                            pos,
                            str(p.path),
                            str(target),
                            p.captured_at.isoformat(timespec="seconds"),
                            p.time_source,
                        ),
                    )
    except Exception:
        for c in copied:
            c.unlink(missing_ok=True)
        raise


def run_group(
    cfg: dict[str, Any],
    con: sqlite3.Connection,
    embed: Embedder,
    judge: Judge | None,
    inbox: Path | None = None,
    output: Path | None = None,
) -> GroupResult:
    inbox = inbox or cfg["paths"]["inbox"]
    output = output or cfg["paths"]["output"]
    photos, duplicates = scan_inbox(inbox, db.known_hashes(con))
    result = GroupResult(groups=[], duplicates=duplicates)
    result.groups = group_photos(photos, cfg, embed, judge, result)
    if result.groups:
        save_groups(con, result.groups, output)
    return result


def method_counts(groups: Iterable[Group]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for g in groups:
        counts[g.method] = counts.get(g.method, 0) + 1
    return counts
