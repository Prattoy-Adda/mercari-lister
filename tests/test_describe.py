import json
from types import SimpleNamespace

import pytest
from PIL import Image

from lister import db, describe
from lister.gemini import GeminiCaller

GOOD = {
    "title_ja": "Apple iPhone 15 Pro 256GB ナチュラルチタニウム",
    "description_ja": "【商品説明】"
    + "あ" * 200
    + "【状態】目立った傷なし。【サイズ】不明。【注意事項】"
    + "い" * 200,
    "category_path_ja": "スマホ・タブレット・パソコン > スマートフォン本体",
    "brand": "Apple",
    "condition": "目立った傷や汚れなし",
    "price_low_jpy": 90000,
    "price_high_jpy": 120000,
    "suggested_price_jpy": 104567,
    "price_reason_ja": "SOLD相場から。",
    "confidence": 0.7,
}


class Err(Exception):
    def __init__(self, code):
        self.code = code


class FakeModels:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate_content(self, model, contents, config=None):
        self.calls.append(config)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def text_reply(text, sources=()):
    chunks = [SimpleNamespace(web=SimpleNamespace(uri=u, title=t, domain="x")) for t, u in sources]
    gm = SimpleNamespace(web_search_queries=["iphone 15 pro 中古"], grounding_chunks=chunks)
    return SimpleNamespace(text=text, candidates=[SimpleNamespace(grounding_metadata=gm)])


def caller(con, replies):
    models = FakeModels(replies)
    client = SimpleNamespace(models=models)
    cfg = {"gemini": {"model": "fake", "requests_per_minute": 1e6, "requests_per_day": 100}}
    return GeminiCaller(cfg, con, client), models


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "app.db")
    yield c
    c.close()


def test_listing_validation_rules():
    describe.ListingDraft.model_validate(GOOD)
    for bad in [
        {"title_ja": "あ" * 41},
        {"title_ja": "かわいい 🎉 バッグ"},
        {"description_ja": "短い"},
        {"description_ja": "あ" * 500},  # no sections
        {"condition": "良い"},
        {"confidence": 1.5},
    ]:
        with pytest.raises(ValueError):
            describe.ListingDraft.model_validate({**GOOD, **bad})


def test_price_rules():
    d = describe.ListingDraft.model_validate(GOOD)
    price, steps = describe.apply_price_rules(d, {"prices": {"round_to_jpy": 10}})
    assert price == 104570 and steps
    cfg = {
        "prices": {
            "round_to_jpy": 100,
            "quick_sale_factor": 0.9,
            "category_factors": {"スマホ": 0.5},
        }
    }
    price, _ = describe.apply_price_rules(d, cfg)
    assert price == round(104567 * 0.5 * 0.9 / 100) * 100
    cheap = describe.ListingDraft.model_validate({**GOOD, "suggested_price_jpy": 120})
    assert describe.apply_price_rules(cheap, {"prices": {}})[0] == 300


def test_write_listing_retries_then_succeeds(con):
    long_title = json.dumps({**GOOD, "title_ja": "あ" * 50}, ensure_ascii=False)
    c, models = caller(
        con, [text_reply("not json"), text_reply(long_title), text_reply(json.dumps(GOOD))]
    )
    draft = describe.write_listing(c, [Image.new("RGB", (50, 50))], "調査")
    assert draft.brand == "Apple" and len(models.calls) == 3


def test_write_listing_gives_up_after_three(con):
    c, _ = caller(con, [text_reply("x")] * 3)
    with pytest.raises(ValueError, match="no valid listing"):
        describe.write_listing(c, [Image.new("RGB", (50, 50))], "")


def test_research_falls_back_without_search(con):
    c, models = caller(con, [Err(429), text_reply("推定 ¥100,000")])
    text, sources, queries, searched = describe.research(c, [Image.new("RGB", (50, 50))])
    assert not searched and sources == [] and "推定" in text
    assert models.calls[0].tools and not models.calls[1].tools


def test_describe_product_end_to_end(tmp_path, con):
    pid = "20261207-001"
    photos = tmp_path / "out" / pid / "photos"
    photos.mkdir(parents=True)
    con.execute(
        "insert into products(id, status, method, created_at) values (?,?,?,?)",
        (pid, "cleaned", "first", "2026-12-07T10:00:00"),
    )
    for pos, kind, name in [
        (1, "main_cleaned", "01.jpg"),
        (1, "main_original", "01_original.jpg"),
        (2, "photo", "02.jpg"),
    ]:
        Image.new("RGB", (100, 100), "white").save(photos / name)
        con.execute(
            "insert into clean_photos values (?,?,?,?,?)", (pid, pos, kind, str(photos / name), "s")
        )
    con.commit()
    c, _ = caller(
        con,
        [
            text_reply("iPhone 15 Pro, 中古相場 ¥100,000", [("メルカリ", "https://example.com/a")]),
            text_reply(json.dumps(GOOD, ensure_ascii=False)),
        ],
    )
    res = describe.describe_product(con, pid, tmp_path / "out", {"prices": {}}, c)
    assert res.ok, res.error
    saved = json.loads((tmp_path / "out" / pid / "listing.json").read_text(encoding="utf-8"))
    assert saved["price_jpy"] == 104570
    assert saved["research"]["sources"][0]["uri"] == "https://example.com/a"
    assert saved["research"]["web_search"] is True
    assert [p.rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for p in saved["photos"]] == [
        "01.jpg",
        "02.jpg",
    ]
    status = con.execute("select status from products where id=?", (pid,)).fetchone()[0]
    assert status == "ready_for_review"
    assert describe.products_to_describe(con) == []


def test_overloaded_model_falls_back(con, monkeypatch):
    from lister import gemini

    monkeypatch.setattr(gemini.time, "sleep", lambda s: None)
    models = FakeModels([Err(503), Err(503), Err(503), text_reply("ok")])
    cfg = {"gemini": {"model": "main", "fallback_model": "lite", "requests_per_minute": 1e6}}
    c = GeminiCaller(cfg, con, SimpleNamespace(models=models))
    assert c.generate(["x"], "test").text == "ok"
    assert c.last_model == "lite"
