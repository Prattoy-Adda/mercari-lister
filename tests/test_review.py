"""`lister review` logic on prepared products (fake Gemini, fake rembg) + a UI smoke test."""

import json
import socket
from pathlib import Path

import pytest
from test_describe import GOOD
from test_prepare import ApiError, FakeGemini, make_cfg, make_inbox, run

from lister import db, gemini, review

FIELDS = {
    "title_ja": "テスト商品 ブルー",
    "description_ja": "【商品説明】テスト【状態】良好【サイズ】不明【注意事項】なし",
    "category_path_ja": "おもちゃ・ホビー・グッズ > その他",
    "condition": "目立った傷や汚れなし",
    "price_jpy": "1,980",
}


@pytest.fixture
def shop(tmp_path, monkeypatch):
    """3 products, 4 photos each, all ready_for_review."""
    monkeypatch.setattr(gemini.time, "sleep", lambda s: None)
    make_inbox(tmp_path, 3, photos_per_product=4)
    cfg = make_cfg(tmp_path)
    con = db.connect(tmp_path / "app.db")
    s = run(cfg, con, FakeGemini())
    assert len(s.ready) == 3
    yield cfg, con, cfg["paths"]["output"], s.ready
    con.close()


def status(con, pid):
    return con.execute("select status from products where id=?", (pid,)).fetchone()[0]


def names(photos):
    return [Path(p).name for p in photos]


# ---------- validation and approve ----------


def test_validate():
    photos = ["a.jpg"]
    assert review.validate(FIELDS, photos) == []
    for bad, why in [
        ({"title_ja": "あ" * 41}, "41 characters"),
        ({"title_ja": "かわいい🎉"}, "emoji"),
        ({"title_ja": "  "}, "empty"),
        ({"description_ja": "あ" * 1001}, "1001"),
        ({"condition": "良い"}, "condition"),
        ({"price_jpy": "299"}, "¥300"),
        ({"price_jpy": "10000000"}, "¥300"),
        ({"price_jpy": "abc"}, "whole number"),
        ({"category_path_ja": ""}, "Category"),
    ]:
        errors = review.validate({**FIELDS, **bad}, photos)
        assert any(why in e for e in errors), (bad, errors)
    assert review.validate(FIELDS, []) == ["At least one photo is needed."]
    assert "Mercari allows 20" in review.validate(FIELDS, ["p"] * 21)[0]
    assert review.parse_price("¥1,980円") == 1980


def test_load_approve_and_counters(shop):
    _, con, out, ids = shop
    item = review.load(con, out, ids[0])
    assert item.fields["title_ja"] == GOOD["title_ja"]
    assert names(item.photos) == ["01.jpg", "02.jpg", "03.jpg", "04.jpg"]
    assert item.price_low == 90000 and item.price_high == 120000 and item.sources == []
    assert review.counters(con) == {
        "grouped": 0, "ready": 3, "approved": 0, "filling": 0, "posted_today": 0, "failed": 0,
    }  # fmt: skip

    assert review.approve(con, out, ids[0], {**FIELDS, "title_ja": "あ" * 41}, item.photos)
    assert status(con, ids[0]) == "ready_for_review"

    assert review.approve(con, out, ids[0], FIELDS, item.photos[::-1]) == []
    assert status(con, ids[0]) == "approved"
    saved = json.loads((out / ids[0] / "listing.json").read_text("utf-8"))
    assert saved["title_ja"] == FIELDS["title_ja"] and saved["price_jpy"] == 1980
    assert names(saved["photos"]) == ["04.jpg", "03.jpg", "02.jpg", "01.jpg"]
    assert saved["reviewed_at"] and saved["research"]  # rest of the listing kept
    c = review.counters(con)
    assert c["ready"] == 2 and c["approved"] == 1

    assert review.queue(con) == ids[1:]
    assert review.next_id(con, ids[1]) == ids[2]
    assert review.next_id(con, ids[2]) == ids[1]  # wraps
    assert review.next_id(con, None) == ids[1]

    con.execute(
        "update products set status='posted', posted_at=datetime('now','localtime') where id=?",
        (ids[1],),
    )
    assert review.counters(con)["posted_today"] == 1


def test_photo_list_operations(shop):
    _, con, out, ids = shop
    photos = review.load(con, out, ids[0]).photos
    assert names(review.move(photos, 0, 1)) == ["02.jpg", "01.jpg", "03.jpg", "04.jpg"]
    assert review.move(photos, 0, -1) == photos  # can't move past the start
    assert names(review.remove(photos, 2)) == ["01.jpg", "02.jpg", "04.jpg"]
    with pytest.raises(review.ReviewError):
        review.remove(photos[:1], 0)
    toggled = review.toggle_main(review.move(photos, 0, 1))
    assert names(toggled) == ["02.jpg", "01_original.jpg", "03.jpg", "04.jpg"]
    assert names(review.toggle_main(toggled)) == names(review.move(photos, 0, 1))

    review.save(out, ids[0], FIELDS, review.remove(toggled, 3))
    item = review.load(con, out, ids[0])
    assert names(item.photos) == ["02.jpg", "01_original.jpg", "03.jpg"]
    assert item.fields["price_jpy"] == 1980
    assert (out / ids[0] / "photos" / "04.jpg").exists()  # removing never deletes files


# ---------- regenerate ----------


def test_regenerate_reuses_research(shop):
    cfg, con, out, ids = shop
    fake = FakeGemini(listing=lambda n: json.dumps({**GOOD, "title_ja": "新しいタイトル"}))
    caller = gemini.GeminiCaller(cfg, con, fake)
    photos = review.load(con, out, ids[0]).photos
    new = review.regenerate(con, out, ids[0], cfg, caller, photos)
    assert new["title_ja"] == "新しいタイトル"
    assert fake.kinds("listing") == 1 and fake.kinds("research") == 0
    assert review.load(con, out, ids[0]).fields["title_ja"] == "新しいタイトル"
    assert status(con, ids[0]) == "ready_for_review"

    daily = {"error": {"details": [{"violations": [{"quotaId": "RequestsPerDay"}]}]}}
    broke = FakeGemini(fail=lambda m, k, n: ApiError(429, daily))
    with pytest.raises(review.ReviewError, match="daily limit"):
        review.regenerate(con, out, ids[0], cfg, gemini.GeminiCaller(cfg, con, broke), photos)


# ---------- delete / merge / split ----------


def test_delete_is_not_reimported(shop):
    cfg, con, out, ids = shop
    review.delete_product(con, ids[1])
    assert review.queue(con) == [ids[0], ids[2]]
    s = run(cfg, con, FakeGemini())
    assert s.new_products == 0 and status(con, ids[1]) == "deleted"


def test_merge_into_previous(shop):
    cfg, con, out, ids = shop
    first = review.load(con, out, ids[0])
    review.approve(con, out, ids[0], FIELDS, first.photos)

    prev, note = review.merge_into_previous(con, out, ids[1])
    assert prev == ids[0] and note == ""
    assert status(con, ids[1]) == "merged" and status(con, ids[0]) == "ready_for_review"
    merged = review.load(con, out, ids[0])
    assert names(merged.photos) == [f"{n:02d}.jpg" for n in range(1, 9)]
    assert merged.fields["title_ja"] == FIELDS["title_ja"]  # the reviewed text is kept
    rows = con.execute(
        "select position, copy_path from photos where product_id=? order by position", (ids[0],)
    ).fetchall()
    assert [r[0] for r in rows] == list(range(1, 9))
    assert all(Path(r[1]).exists() and Path(r[1]).parent.parent.name == ids[0] for r in rows)
    assert (
        con.execute("select count(*) from clean_photos where product_id=?", (ids[0],)).fetchone()[0]
        == 9
    )  # 01, 01_original, 02-04, plus the 4 merged photos as 05-08

    with pytest.raises(review.ReviewError, match="no earlier product"):
        review.merge_into_previous(con, out, ids[0])

    s = run(cfg, con, FakeGemini())
    assert s.new_products == 0 and s.cleaned == 0


def test_split_into_new_product(shop):
    cfg, con, out, ids = shop
    with pytest.raises(review.ReviewError, match="Photo 1 stays"):
        review.split(con, out, ids[0], [1, 2])
    with pytest.raises(review.ReviewError, match="Tick the photos"):
        review.split(con, out, ids[0], [])

    new_id = review.split(con, out, ids[0], [3, 4])
    assert status(con, new_id) == "grouped"
    assert names(review.load(con, out, ids[0]).photos) == ["01.jpg", "02.jpg"]
    moved = con.execute(
        "select position, copy_path from photos where product_id=? order by position", (new_id,)
    ).fetchall()
    assert [r[0] for r in moved] == [1, 2]
    assert all(Path(r[1]).exists() for r in moved)
    assert (
        con.execute("select count(*) from photos where product_id=?", (ids[0],)).fetchone()[0] == 2
    )

    s = run(cfg, con, FakeGemini())  # next prepare: clean + describe the new product
    assert s.new_products == 0 and s.ready == [new_id]
    assert len(review.load(con, out, new_id).photos) == 2


# ---------- UI ----------


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_ui_serves_on_localhost_only(shop):
    import urllib.request

    from lister import review_ui

    cfg, con, out, ids = shop
    port = free_port()
    app = review_ui.launch(cfg, Path(con.execute("pragma database_list").fetchone()[2]),
                           open_browser=False, port=port, block=False)  # fmt: skip
    try:
        assert app.server_name == "127.0.0.1" and not app.share
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=20) as r:
            body = r.read().decode("utf-8", "replace")
        assert r.status == 200 and "gradio" in body.lower()
    finally:
        app.close()
