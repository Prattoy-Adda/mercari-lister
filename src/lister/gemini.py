"""Thin Gemini wrapper. The key comes from the OS keyring and is never logged."""

from __future__ import annotations

import io
import json
import logging
import re
import sqlite3
import time
from typing import Any, Protocol

from PIL import Image

from lister import db, keystore

log = logging.getLogger("lister.gemini")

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
        self.fallback_model = g.get("fallback_model") or None
        self.last_model = self.model
        self._main_out_of_quota = False  # after a 429, use the fallback for the rest of the run
        self.min_interval = 60.0 / max(float(g.get("requests_per_minute", 10)), 0.1)
        self.per_day = int(g.get("requests_per_day", 250))
        self.max_429_retries = int(g.get("max_429_retries", 4))
        self.con = con
        self.client = client or make_client(cfg)
        self.calls = 0
        self.exhausted: set[str] = set()  # models whose daily quota is used up (this run)
        self._last = 0.0

    def generate(self, contents: Any, kind: str, config: Any = None, retries: int = 2):
        """generate_content with backoff on 429/5xx. If the main model stays overloaded or
        out of quota, try `gemini.fallback_model`. When every model's daily quota is used up,
        raise DailyLimitReached so a run stops instead of failing every product.
        Every attempt is logged."""
        models = [self.model] + ([self.fallback_model] if self.fallback_model else [])
        for i, model in enumerate(models):
            if model in self.exhausted:
                continue
            try:
                return self._generate(model, contents, kind, config, retries)
            except DailyLimitReached:
                # A quota refusal for a tool (e.g. Google Search) says nothing about plain calls.
                if not getattr(config, "tools", None):
                    self.exhausted.add(model)
                if i + 1 == len(models):
                    raise
            except Exception as e:
                if i + 1 < len(models) and _retryable(e):
                    continue
                raise _as_limit(e) from e
        raise DailyLimitReached("Gemini daily request limit reached for every model")

    def _generate(self, model: str, contents: Any, kind: str, config: Any, retries: int):
        max_429 = self.max_429_retries if retries > 0 else 0
        n5xx = n429 = 0
        while True:
            if db.gemini_calls_today(self.con, model) >= self.per_day:
                raise DailyLimitReached(f"Gemini daily request limit reached ({model})")
            wait = self._last + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.calls += 1
            ok = False
            try:
                kwargs = {"model": model, "contents": contents}
                if config is not None:
                    kwargs["config"] = config
                resp = self.client.models.generate_content(**kwargs)
                ok = True
                self.last_model = model
                return resp
            except Exception as e:
                code = getattr(e, "code", None)
                if code == 429:
                    daily, delay = _quota_info(e)
                    if daily:
                        log.warning("Gemini %s: daily quota used up", model)
                        raise DailyLimitReached(f"Gemini daily quota used up ({model})") from e
                    if n429 >= max_429:
                        raise
                    n429 += 1
                    pause = min(delay if delay is not None else 60.0, 120.0)
                    log.warning("Gemini %s: 429 rate limit; waiting %.0f s", model, pause)
                    time.sleep(pause)
                elif _retryable(e) and n5xx < retries:
                    pause = 5 * 2**n5xx
                    n5xx += 1
                    log.warning("Gemini %s: error %s; retrying in %d s", model, code, pause)
                    time.sleep(pause)
                else:
                    raise
            finally:
                db.log_gemini_call(self.con, kind, model, ok)
                self.con.commit()
                log.info("Gemini call kind=%s model=%s ok=%s", kind, model, ok)


def image_part(img: Image.Image, size: int = 384):
    from google.genai import types

    return types.Part.from_bytes(data=thumbnail_bytes(img, size), mime_type="image/jpeg")


class GeminiSameProduct:
    """Asks Gemini whether two neighbouring photos show the same product."""

    def __init__(
        self,
        cfg: dict[str, Any],
        con: sqlite3.Connection,
        client: Any = None,
        caller: GeminiCaller | None = None,
    ):
        self.caller = caller or GeminiCaller(cfg, con, client)

    @property
    def calls(self) -> int:
        return self.caller.calls

    def __call__(self, a: Image.Image, b: Image.Image) -> bool:
        parts = [image_part(a), image_part(b), SAME_PRODUCT_PROMPT]
        resp = self.caller.generate(parts, "same_product")
        return (resp.text or "").strip().lower().startswith("y")


def _as_limit(exc: Exception) -> Exception:
    if getattr(exc, "code", None) == 429 and not isinstance(exc, DailyLimitReached):
        return DailyLimitReached(f"Gemini quota exhausted: {str(exc)[:160]}")
    return exc


RETRY_DELAY_RE = re.compile(r"retryDelay\W{0,4}(\d+(?:\.\d+)?)s")


def _quota_info(exc: Exception) -> tuple[bool, float | None]:
    """From a 429 error: (is the daily quota used up?, seconds Google asks us to wait).

    The error body lists violated quotas (quotaId like
    'GenerateRequestsPerDayPerProjectPerModel-FreeTier') and a RetryInfo retryDelay ('37s')."""
    text = str(exc)
    details = getattr(exc, "details", None)
    if details is not None:
        try:
            text += " " + json.dumps(details, default=str)
        except (TypeError, ValueError):
            text += " " + str(details)
    m = RETRY_DELAY_RE.search(text)
    return "PerDay" in text, float(m.group(1)) if m else None


def _retryable(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    return code == 429 or (isinstance(code, int) and 500 <= code < 600)
