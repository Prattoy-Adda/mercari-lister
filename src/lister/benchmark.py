"""`lister benchmark`: time grouping, background removal and one Gemini call on the sample inbox.

Nothing is written to the real queue: grouping runs against a temporary database and
output folder.
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lister import db, group


@dataclass
class BenchResult:
    photos: int = 0
    products: int = 0
    clip_load_s: float = 0.0
    group_s: float = 0.0
    rembg_load_s: float | None = None
    rembg_photo_s: float | None = None
    gemini_s: float | None = None
    notes: list[str] = field(default_factory=list)


def _timed(fn):
    t = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - t


def run_benchmark(cfg: dict[str, Any], inbox: Path | None = None) -> BenchResult:
    inbox = inbox or cfg["paths"]["inbox"]
    res = BenchResult()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        con = db.connect(tmp_path / "bench.db")
        try:
            embedder = group.ClipEmbedder(cfg["grouping"]["clip_model"], con)
            _, res.clip_load_s = _timed(embedder._load)
            gr, res.group_s = _timed(
                lambda: group.run_group(cfg, con, embedder, None, inbox, tmp_path / "out")
            )
            res.products = len(gr.groups)
            res.photos = sum(len(g.photos) for g in gr.groups)
            first = [g.photos[0].path for g in gr.groups]
        finally:
            con.close()
    if not first:
        res.notes.append("Inbox is empty; nothing to time.")
        return res

    res.rembg_load_s, res.rembg_photo_s = _bench_rembg(cfg, first[0], res)
    res.gemini_s = _bench_gemini(cfg, first[:2], res)
    return res


def _bench_rembg(cfg: dict[str, Any], photo: Path, res: BenchResult):
    from rembg import new_session, remove

    img = group.load_small(photo, int(cfg.get("images", {}).get("size_px", 1080)))
    model = cfg.get("images", {}).get("rembg_model", "isnet-general-use")
    try:
        session, load_s = _timed(lambda: new_session(model))
        _, photo_s = _timed(lambda s=session: remove(img, session=s))
    except Exception as e:  # noqa: BLE001
        res.notes.append(f"Background removal failed: {type(e).__name__}: {e}")
        return None, None
    return load_s, photo_s


def _bench_gemini(cfg: dict[str, Any], photos: list[Path], res: BenchResult) -> float | None:
    from lister.gemini import GeminiSameProduct

    a = group.load_small(photos[0], 384)
    b = group.load_small(photos[-1], 384)
    con = db.connect()  # real db, so the call counts toward today's quota
    try:
        judge = GeminiSameProduct(cfg, con)
        _, secs = _timed(lambda: judge(a, b))
        return secs
    except Exception as e:  # noqa: BLE001
        res.notes.append(f"Gemini call skipped/failed: {type(e).__name__}: {str(e)[:120]}")
        return None
    finally:
        con.close()


def estimate_50(res: BenchResult, cfg: dict[str, Any], photos_per_product: int) -> dict[str, float]:
    """Seconds for 50 products, by stage. Phase 3 makes 2 Gemini calls per product."""
    n = 50
    per_photo_group = res.group_s / max(res.photos, 1)
    rpm = float(cfg.get("gemini", {}).get("requests_per_minute", 10))
    gemini_calls = 2 * n
    gemini_latency = (res.gemini_s or 0.0) * gemini_calls
    gemini_rate_floor = gemini_calls * 60.0 / max(rpm, 0.1)
    return {
        "grouping": res.clip_load_s + per_photo_group * photos_per_product * n,
        "background removal (photo 1)": (res.rembg_load_s or 0) + (res.rembg_photo_s or 0) * n,
        "Gemini (2 calls/product)": max(gemini_latency, gemini_rate_floor),
    }
