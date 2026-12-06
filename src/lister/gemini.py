"""Thin Gemini wrapper. The key comes from the OS keyring and is never logged."""

from __future__ import annotations

import io
import sqlite3
import time
from typing import Any, Protocol

from PIL import Image

from lister import db, keystore

SAME_PRODUCT_PROMPT = (
    "These two photos were taken one after another by a seller photographing items "
    "to sell. Do they show the same product (same physical item, possibly from a "
    "different angle or a close-up)? Answer with exactly one word: yes or no."
)


class SameProductJudge(Protocol):
    def __call__(self, a: Image.Image, b: Image.Image) -> bool: ...


def thumbnail_bytes(img: Image.Image, size: int = 384) -> bytes:
    im = img.convert("RGB")
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def make_client(cfg: dict[str, Any]):
    from google import genai
    from google.genai import types

    key = keystore.get_gemini_key()
    if not key:
        raise RuntimeError("No Gemini key stored. Run `uv run lister set-key`.")
    timeout_ms = int(cfg.get("gemini", {}).get("timeout_seconds", 60) * 1000)
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=timeout_ms))


class DailyLimitReached(RuntimeError):
    pass


class GeminiCaller:
    """Shared Gemini access: requests-per-minute pacing, daily cap, retries, call log."""

    def __init__(self, cfg: dict[str, Any], con: sqlite3.Connection, client: Any = None):
        g = cfg.get("gemini", {})
        self.model = g.get("model", "")
        self.min_interval = 60.0 / max(float(g.get("requests_per_minute", 10)), 0.1)
        self.per_day = int(g.get("requests_per_day", 250))
        self.con = con
        self.client = client or make_client(cfg)
        self.calls = 0
        self._last = 0.0

    def generate(self, contents: Any, kind: str, config: Any = None, retries: int = 2):
        """generate_content with backoff on 429/5xx. Every attempt is logged as one call."""
        for attempt in range(retries + 1):
            if db.gemini_calls_today(self.con) >= self.per_day:
                raise DailyLimitReached("Gemini daily request limit reached")
            wait = self._last + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.calls += 1
            ok = False
            try:
                kwargs = {"model": self.model, "contents": contents}
                if config is not None:
                    kwargs["config"] = config
                resp = self.client.models.generate_content(**kwargs)
                ok = True
                return resp
            except Exception as e:
                if attempt >= retries or not _retryable(e):
                    raise
                time.sleep(5 * 2**attempt)
            finally:
                db.log_gemini_call(self.con, kind, self.model, ok)
                self.con.commit()
        raise AssertionError("unreachable")


def image_part(img: Image.Image, size: int = 384):
    from google.genai import types

    return types.Part.from_bytes(data=thumbnail_bytes(img, size), mime_type="image/jpeg")


class GeminiSameProduct:
    """Asks Gemini whether two neighbouring photos show the same product."""

    def __init__(self, cfg: dict[str, Any], con: sqlite3.Connection, client: Any = None):
        self.caller = GeminiCaller(cfg, con, client)

    @property
    def calls(self) -> int:
        return self.caller.calls

    def __call__(self, a: Image.Image, b: Image.Image) -> bool:
        parts = [image_part(a), image_part(b), SAME_PRODUCT_PROMPT]
        resp = self.caller.generate(parts, "same_product")
        return (resp.text or "").strip().lower().startswith("y")


def _retryable(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    return code == 429 or (isinstance(code, int) and 500 <= code < 600)
