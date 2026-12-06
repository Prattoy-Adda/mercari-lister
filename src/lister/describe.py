"""`lister describe`: Gemini researches the price, then writes the listing as strict JSON.

Call 1 (research): up to 3 photos + the Google Search grounding tool. Identify the item and
find asking/sold prices on Japanese sites and the new retail price. Text + source URLs saved.
Call 2 (listing): up to 4 photos + the research text -> JSON validated with pydantic,
retried twice on bad JSON or rule breaks. Then the owner's price rules from config are applied.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, Field, ValidationError, field_validator

from lister import db
from lister.gemini import GeminiCaller, image_part
from lister.images import load_image

CONDITIONS = (
    "新品、未使用",
    "未使用に近い",
    "目立った傷や汚れなし",
    "やや傷や汚れあり",
    "傷や汚れあり",
    "全体的に状態が悪い",
)
Condition = Literal[
    "新品、未使用",
    "未使用に近い",
    "目立った傷や汚れなし",
    "やや傷や汚れあり",
    "傷や汚れあり",
    "全体的に状態が悪い",
]
SECTIONS = ("商品説明", "状態", "サイズ", "注意事項")
TITLE_MAX = 40
DESC_MIN, DESC_MAX = 400, 1000
PRICE_MIN, PRICE_MAX = 300, 9_999_999

# Emoji and pictographs (titles must have none).
EMOJI_RE = re.compile("[\U0001f000-\U0001faff\U00002600-\U000027bf\U0001f900-\U0001f9ff⬀-⯿️]")

RESEARCH_PROMPT = """あなたはメルカリ出品の価格調査アシスタントです。
写真の商品を特定し、日本のサイトでの相場を調べてください。

1. 商品の特定: ブランド、商品名、型番、サイズ、色。
   写真で見えるもの、または検索で確認できたものだけ。
   分からない項目は「不明」と書くこと。推測で型番やブランドを作らないこと。
2. 同じ商品、または近い商品の現在の出品価格(販売中)と売り切れ価格(SOLD)を、
   日本のフリマ・中古サイト(メルカリ、ラクマ、Yahoo!フリマ、ヤフオク、駿河屋など)で調べる。
3. 新品の定価(メーカー希望小売価格や公式ストア価格)が分かれば書く。
4. 写真から分かる状態(傷、汚れ、使用感)を簡潔に書く。

価格は円で、根拠となる例をいくつか挙げてください。"""

LISTING_PROMPT = """あなたはメルカリの出品文を書くアシスタントです。写真と下の価格調査をもとに、
出品データをJSONで返してください。

ルール:
- title_ja: 40文字以内。ブランド + 商品名 + 主な仕様。絵文字・記号の装飾は禁止。
- description_ja: 丁寧な日本語で{dmin}〜{dmax}文字。次の見出しをこの順で必ず含める:
  【商品説明】【状態】【サイズ】【注意事項】
  写真で見える傷・汚れ・使用感は正直に書く。
- 写真でも調査でも確認できないブランド・サイズ・型番は作らず「不明」と書き、confidenceを下げる。
- condition: 次の6つのどれか1つ: {conditions}
- category_path_ja: 例「レディース > トップス > Tシャツ/カットソー(半袖/袖なし)」
- price_low_jpy / price_high_jpy: 調査から見た相場の下限と上限(円、整数)。
- suggested_price_jpy: 中古品として数日以内に売れそうな価格。{pmin}〜{pmax}円。
- price_reason_ja: 価格の根拠を1〜3文で。
- confidence: 0〜1。商品の特定と価格にどれだけ自信があるか。

価格調査:
{research}"""


class ListingDraft(BaseModel):
    title_ja: str = Field(description="Max 40 characters, no emoji")
    description_ja: str
    category_path_ja: str
    brand: str
    condition: Condition
    price_low_jpy: int
    price_high_jpy: int
    suggested_price_jpy: int
    price_reason_ja: str
    confidence: float = Field(ge=0, le=1)

    @field_validator("title_ja")
    @classmethod
    def _title(cls, v: str) -> str:
        v = v.strip()
        if len(v) > TITLE_MAX:
            raise ValueError(f"title_ja is {len(v)} characters; max {TITLE_MAX}")
        if EMOJI_RE.search(v):
            raise ValueError("title_ja contains emoji")
        if not v:
            raise ValueError("title_ja is empty")
        return v

    @field_validator("description_ja")
    @classmethod
    def _description(cls, v: str) -> str:
        v = v.strip()
        if not DESC_MIN <= len(v) <= DESC_MAX:
            raise ValueError(f"description_ja is {len(v)} characters; need {DESC_MIN}-{DESC_MAX}")
        missing = [s for s in SECTIONS if s not in v]
        if missing:
            raise ValueError(f"description_ja is missing sections: {', '.join(missing)}")
        return v

    @field_validator("suggested_price_jpy", "price_low_jpy", "price_high_jpy")
    @classmethod
    def _price(cls, v: int) -> int:
        if v < 0:
            raise ValueError("price must be positive")
        return v


def response_schema() -> dict[str, Any]:
    """JSON schema sent to Gemini (structure only; the rules are checked by pydantic)."""
    return {
        "type": "object",
        "properties": {
            "title_ja": {"type": "string", "maxLength": TITLE_MAX},
            "description_ja": {"type": "string"},
            "category_path_ja": {"type": "string"},
            "brand": {"type": "string"},
            "condition": {"type": "string", "enum": list(CONDITIONS)},
            "price_low_jpy": {"type": "integer"},
            "price_high_jpy": {"type": "integer"},
            "suggested_price_jpy": {"type": "integer"},
            "price_reason_ja": {"type": "string"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": list(ListingDraft.model_fields),
    }


# ---------- price rules ----------


def apply_price_rules(draft: ListingDraft, cfg: dict[str, Any]) -> tuple[int, list[str]]:
    p = cfg.get("prices", {})
    lo = max(int(p.get("minimum_jpy", PRICE_MIN)), PRICE_MIN)
    hi = min(int(p.get("maximum_jpy", PRICE_MAX)), PRICE_MAX)
    step = max(int(p.get("round_to_jpy", 10)), 1)
    price = float(draft.suggested_price_jpy)
    steps = [f"Gemini suggested ¥{draft.suggested_price_jpy:,}"]
    for prefix, factor in (p.get("category_factors") or {}).items():
        if draft.category_path_ja.startswith(prefix):
            price *= float(factor)
            steps.append(f"category '{prefix}' x{factor}")
            break
    quick = float(p.get("quick_sale_factor", 1.0))
    if quick != 1.0:
        price *= quick
        steps.append(f"quick sale x{quick}")
    final = int(round(price / step) * step)
    if final < lo or final > hi:
        steps.append(f"clamped to ¥{lo:,}-¥{hi:,}")
    final = min(max(final, lo), hi)
    if final % step:  # clamp may have produced an off-step value
        final = min(((final + step - 1) // step) * step, hi)
    steps.append(f"rounded to ¥{step} -> ¥{final:,}")
    return final, steps


# ---------- Gemini calls ----------


def sources_from(resp: Any) -> tuple[list[dict[str, str]], list[str]]:
    sources: list[dict[str, str]] = []
    queries: list[str] = []
    for cand in getattr(resp, "candidates", None) or []:
        gm = getattr(cand, "grounding_metadata", None)
        if not gm:
            continue
        queries += list(gm.web_search_queries or [])
        for chunk in gm.grounding_chunks or []:
            web = getattr(chunk, "web", None)
            if web and web.uri and all(s["uri"] != web.uri for s in sources):
                sources.append(
                    {"title": web.title or "", "uri": web.uri, "domain": web.domain or ""}
                )
    return sources, queries


NO_SEARCH_NOTE = (
    "\n\n(ウェブ検索は使えません。あなたの知識から一般的な相場を推定し、"
    "推定であることを明記してください。)"
)


def research(
    caller: GeminiCaller, photos: list[Image.Image], use_search: bool = True
) -> tuple[str, list, list, bool]:
    """Returns (text, sources, queries, searched). Falls back to no search on a 429/403:
    Google Search grounding is not part of the free tier for Gemini 3 models."""
    from google.genai import types

    parts = [image_part(im, 768) for im in photos[:3]]
    if use_search:
        config = types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())], temperature=0.2
        )
        try:
            resp = caller.generate(parts + [RESEARCH_PROMPT], "research", config, retries=0)
            sources, queries = sources_from(resp)
            return (resp.text or "").strip(), sources, queries, True
        except Exception as e:  # noqa: BLE001
            from lister.gemini import DailyLimitReached

            if getattr(e, "code", None) not in (403, 429) and not isinstance(e, DailyLimitReached):
                raise
    config = types.GenerateContentConfig(temperature=0.2)
    resp = caller.generate(parts + [RESEARCH_PROMPT + NO_SEARCH_NOTE], "research", config)
    return (resp.text or "").strip(), [], [], False


def write_listing(
    caller: GeminiCaller, photos: list[Image.Image], research_text: str, attempts: int = 3
) -> ListingDraft:
    from google.genai import types

    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=response_schema(),
        temperature=0.4,
    )
    prompt = LISTING_PROMPT.format(
        dmin=DESC_MIN,
        dmax=DESC_MAX,
        conditions=" / ".join(CONDITIONS),
        pmin=PRICE_MIN,
        pmax=f"{PRICE_MAX:,}",
        research=research_text or "(調査結果なし)",
    )
    images = [image_part(im, 768) for im in photos[:4]]
    feedback = ""
    last_error = ""
    for _ in range(attempts):
        resp = caller.generate(images + [prompt + feedback], "listing", config)
        try:
            return ListingDraft.model_validate_json(resp.text or "")
        except ValidationError as e:
            last_error = "; ".join(err["msg"] for err in e.errors())
        except ValueError as e:
            last_error = str(e)
        feedback = f"\n\n前回の回答はルール違反でした。修正してください: {last_error}"
    raise ValueError(f"no valid listing after {attempts} tries: {last_error}")


# ---------- per product ----------


@dataclass
class DescribeResult:
    product_id: str
    ok: bool
    listing: dict[str, Any] = field(default_factory=dict)
    error: str = ""


def product_photos(con: sqlite3.Connection, product_id: str) -> list[Path]:
    """Photos with their real background (01_original first), in listing order."""
    rows = con.execute(
        "select kind, path from clean_photos where product_id=? and kind != 'main_cleaned'"
        " order by position",
        (product_id,),
    ).fetchall()
    return [Path(r["path"]) for r in rows]


def describe_product(
    con: sqlite3.Connection,
    product_id: str,
    output: Path,
    cfg: dict[str, Any],
    caller: GeminiCaller,
    reuse_research: bool = True,
) -> DescribeResult:
    """Research + listing for one product. The research result is cached in
    output/<id>/research.json, so a retry after a bad listing does not pay for it again."""
    res = DescribeResult(product_id, ok=False)
    try:
        paths = product_photos(con, product_id)
        if not paths:
            raise ValueError("no cleaned photos; run `lister clean` first")
        photos = [load_image(p, 768) for p in paths[:4]]
        cache = output / product_id / "research.json"
        cached = _read_research(cache) if reuse_research else None
        if cached:
            text, sources, queries, searched = cached
        else:
            use_search = bool(cfg.get("gemini", {}).get("price_search", True))
            text, sources, queries, searched = research(caller, photos, use_search)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(
                json.dumps(
                    {"text": text, "sources": sources, "queries": queries, "web_search": searched},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        draft = write_listing(caller, photos, text)
        price, steps = apply_price_rules(draft, cfg)
        listing = {
            "product_id": product_id,
            **draft.model_dump(),
            "price_jpy": price,
            "price_rules": steps,
            "photos": sorted(
                str(p)
                for p in (output / product_id / "photos").glob("*.jpg")
                if p.name != "01_original.jpg"
            ),
            "research": {
                "web_search": searched,
                "text": text,
                "sources": sources,
                "queries": queries,
            },
            "model": caller.last_model,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        (output / product_id).mkdir(parents=True, exist_ok=True)
        (output / product_id / "listing.json").write_text(
            json.dumps(listing, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        db.set_status(con, product_id, "ready_for_review")
        res.ok, res.listing = True, listing
    except Exception as e:  # noqa: BLE001 - record and continue
        from lister.gemini import DailyLimitReached

        if isinstance(e, DailyLimitReached):
            raise
        res.error = f"{type(e).__name__}: {str(e)[:300]}"
        db.set_status(con, product_id, "describe_failed", res.error)
    return res


def _read_research(path: Path) -> tuple[str, list, list, bool] | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if not d.get("text"):
            return None
        return d["text"], d.get("sources", []), d.get("queries", []), bool(d.get("web_search"))
    except (OSError, ValueError, KeyError, AttributeError):
        return None


def products_to_describe(con: sqlite3.Connection, redo: bool = False) -> list[str]:
    statuses = ["cleaned", "describe_failed"] + (["ready_for_review"] if redo else [])
    marks = ",".join("?" * len(statuses))
    rows = con.execute(
        f"select id from products where status in ({marks}) order by id", statuses
    ).fetchall()
    return [r[0] for r in rows]
