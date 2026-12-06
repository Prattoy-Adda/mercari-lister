"""`lister clean`: turn each grouped product's originals into listing photos.

Per product, one at a time:
1. Pick the main photo: sharpest (Laplacian variance) with the product filling the frame.
2. Main photo: rembg background removal, product centred on pure white with a soft shadow.
3. Other photos: gentle auto brightness and white balance, padded to a square. Kept real.
4. Saved as output/<id>/photos/01.jpg, 02.jpg ... (max 20). The untouched-background
   version of photo 1 is kept as 01_original.jpg so the review page can switch.
Only one rembg session is ever loaded; memory is freed after each product.
"""

from __future__ import annotations

import gc
import shutil
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from pillow_heif import register_heif_opener

from lister import db

register_heif_opener()

ANALYSIS_PX = 512
REMBG_MAX_PX = 1600  # downscale before rembg to keep memory low on 8 GB


# ---------- scoring ----------


def load_image(path: Path, max_px: int | None = None) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if max_px:
            im.draft("RGB", (max_px, max_px))
        im = im.convert("RGB")
        if max_px:
            im.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
        return im.copy()


def sharpness(img: Image.Image) -> float:
    """Variance of the Laplacian on a grayscale copy (higher = sharper)."""
    g = np.asarray(img.convert("L"), dtype=np.float32)
    lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


def fill_fraction(img: Image.Image) -> float:
    """Share of the frame that differs from the background (estimated from the border)."""
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    b = max(2, min(a.shape[:2]) // 20)
    border = np.concatenate(
        [
            a[:b].reshape(-1, 3),
            a[-b:].reshape(-1, 3),
            a[:, :b].reshape(-1, 3),
            a[:, -b:].reshape(-1, 3),
        ]
    )
    bg = np.median(border, axis=0)
    diff = np.abs(a - bg).max(axis=2)
    return float((diff > 35).mean())


def fill_score(fill: float, ideal: float = 0.55) -> float:
    """1.0 when the product fills about half the frame; lower when tiny or cropped."""
    return float(max(0.0, 1.0 - abs(fill - ideal) / ideal))


def choose_main(images: list[Image.Image], sharp_weight: float = 0.6) -> int:
    sharp = [sharpness(im) for im in images]
    top = max(sharp) or 1.0
    scores = [
        sharp_weight * (s / top) + (1 - sharp_weight) * fill_score(fill_fraction(im))
        for s, im in zip(sharp, images, strict=True)
    ]
    return int(np.argmax(scores))


# ---------- photo fixes ----------


def gentle_fix(img: Image.Image, strength: float = 0.5) -> Image.Image:
    """Mild gray-world white balance and auto levels, blended at `strength`."""
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    means = a.reshape(-1, 3).mean(0)
    gains = np.clip(means.mean() / np.maximum(means, 1.0), 0.88, 1.12)
    gains = 1 + (gains - 1) * strength
    balanced = Image.fromarray(np.clip(a * gains, 0, 255).astype(np.uint8))
    leveled = ImageOps.autocontrast(balanced, cutoff=1)
    return Image.blend(balanced, leveled, strength)


def pad_square(img: Image.Image, size: int, color=(255, 255, 255)) -> Image.Image:
    im = img.copy()
    im.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), color)
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


def on_white(
    cutout: Image.Image, size: int, fill: float = 0.82, shadow_opacity: float = 0.28
) -> Image.Image:
    """Centre an RGBA cut-out on pure white with a soft drop shadow."""
    alpha = cutout.getchannel("A")
    box = alpha.point(lambda v: 255 if v > 10 else 0).getbbox()
    if box is None:
        raise ValueError("background removal left nothing")
    obj = cutout.crop(box)
    scale = min(size * fill / obj.width, size * fill / obj.height)
    obj = obj.resize(
        (max(1, round(obj.width * scale)), max(1, round(obj.height * scale))),
        Image.Resampling.LANCZOS,
    )
    x, y = (size - obj.width) // 2, (size - obj.height) // 2
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    blur = max(4, size // 60)
    shadow_mask = Image.new("L", (size, size), 0)
    shadow_mask.paste(obj.getchannel("A"), (x, y + size // 90))
    shadow_mask = shadow_mask.filter(ImageFilter.GaussianBlur(blur))
    shadow_mask = shadow_mask.point(lambda v: int(v * shadow_opacity))
    canvas.paste((90, 90, 90), (0, 0), shadow_mask)
    canvas.paste(obj, (x, y), obj)
    return canvas


# ---------- background removal ----------


class BackgroundRemover:
    """Holds at most one rembg session; switches to the fallback model if the first fails."""

    def __init__(self, model: str, fallback: str | None):
        self.models = [m for m in (model, fallback) if m]
        self._session = None
        self._model_name: str | None = None

    def _load(self, name: str):
        if self._model_name != name:
            self.close()
            from rembg import new_session

            self._session = new_session(name)
            self._model_name = name
        return self._session

    def close(self) -> None:
        self._session = None
        self._model_name = None
        gc.collect()

    def __call__(self, img: Image.Image) -> tuple[Image.Image, str]:
        from rembg import remove

        work = img.copy()
        work.thumbnail((REMBG_MAX_PX, REMBG_MAX_PX), Image.Resampling.LANCZOS)
        last: Exception | None = None
        for name in list(self.models):
            try:
                session = self._load(name)
            except Exception as e:  # noqa: BLE001 - model can't load: stop trying it
                self.models.remove(name)
                last = e
                continue
            try:
                out = remove(work, session=session)
                a = np.asarray(out.getchannel("A"))
                if (a > 10).mean() < 0.01:
                    raise ValueError("almost nothing kept")
                return out, name
            except Exception as e:  # noqa: BLE001 - this photo failed: try the fallback
                last = e
        raise RuntimeError(f"background removal failed with {self.models}: {last}")


Remover = Callable[[Image.Image], tuple[Image.Image, str]]


# ---------- per product ----------


@dataclass
class CleanResult:
    product_id: str
    ok: bool
    seconds: float
    photos: int = 0
    main_source: str = ""
    model: str = ""
    error: str = ""
    notes: list[str] = field(default_factory=list)


def clean_product(
    con: sqlite3.Connection,
    product_id: str,
    output: Path,
    cfg: dict[str, Any],
    remover: Remover,
) -> CleanResult:
    t0 = time.perf_counter()
    icfg = cfg.get("images", {})
    size = int(icfg.get("size_px", 1080))
    quality = int(icfg.get("jpeg_quality", 90))
    max_photos = int(icfg.get("max_photos", 20))
    rows = con.execute(
        "select sha256, copy_path from photos where product_id=? order by position", (product_id,)
    ).fetchall()
    res = CleanResult(product_id, ok=False, seconds=0.0)
    if not rows:
        res.error = "no photos"
        db.set_status(con, product_id, "clean_failed", res.error)
        return res
    if len(rows) > max_photos:
        res.notes.append(f"{len(rows)} photos; kept the first {max_photos}")

    dest = output / product_id / "photos"
    try:
        smalls = [load_image(Path(r["copy_path"]), ANALYSIS_PX) for r in rows]
        main_i = choose_main(smalls)
        del smalls
        order = [main_i] + [i for i in range(len(rows)) if i != main_i]
        order = order[:max_photos]

        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        saved: list[tuple[int, str, Path, str]] = []

        main_row = rows[main_i]
        main_img = load_image(Path(main_row["copy_path"]))
        cutout, res.model = remover(main_img)
        on_white(cutout, size).save(dest / "01.jpg", quality=quality)
        saved.append((1, "main_cleaned", dest / "01.jpg", main_row["sha256"]))
        pad_square(gentle_fix(main_img), size).save(dest / "01_original.jpg", quality=quality)
        saved.append((1, "main_original", dest / "01_original.jpg", main_row["sha256"]))
        del main_img, cutout

        for pos, i in enumerate(order[1:], start=2):
            img = load_image(Path(rows[i]["copy_path"]), max(size * 2, 2048))
            path = dest / f"{pos:02d}.jpg"
            pad_square(gentle_fix(img), size).save(path, quality=quality)
            saved.append((pos, "photo", path, rows[i]["sha256"]))
            del img

        with con:
            con.execute("delete from clean_photos where product_id=?", (product_id,))
            con.executemany(
                "insert into clean_photos(product_id, position, kind, path, source_sha)"
                " values (?,?,?,?,?)",
                [(product_id, pos, kind, str(p), sha) for pos, kind, p, sha in saved],
            )
            con.execute(
                "update products set status='cleaned', error=null, attempts=0 where id=?",
                (product_id,),
            )
        res.ok = True
        res.photos = len(order)
        res.main_source = Path(main_row["copy_path"]).name
    except Exception as e:  # noqa: BLE001 - record and move to the next product
        res.error = f"{type(e).__name__}: {e}"
        db.set_status(con, product_id, "clean_failed", res.error)
    finally:
        gc.collect()
    res.seconds = time.perf_counter() - t0
    return res


def products_to_clean(con: sqlite3.Connection, redo: bool = False) -> list[str]:
    statuses = ("grouped", "clean_failed", "cleaned") if redo else ("grouped", "clean_failed")
    marks = ",".join("?" * len(statuses))
    rows = con.execute(
        f"select id from products where status in ({marks}) order by id", statuses
    ).fetchall()
    return [r[0] for r in rows]
