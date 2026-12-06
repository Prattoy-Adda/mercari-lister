"""`lister post` against tests/fixtures/fake_sell.html only (headless Chrome). Never Mercari."""

import dataclasses
import inspect
import json
from datetime import datetime
from pathlib import Path

import pytest
from fake_site import FAKE, SHIPPING
from test_prepare import FakeGemini, make_cfg, make_inbox, run
from test_review import FIELDS

from lister import config, db, gemini, platform_info, post, review
from lister.doctor import find_chrome

FAKE_FIELDS = {**FIELDS, "category_path_ja": "エンタメ/ホビー > フィギュア > アニメ/ゲーム"}


def nosleep(_s):
    pass


@pytest.fixture
def shop(tmp_path, monkeypatch):
    """3 products prepared and approved (oldest first), shipping configured."""
    monkeypatch.setattr(gemini.time, "sleep", nosleep)
    monkeypatch.setattr(config, "LOGS_DIR", tmp_path / "logs")
    make_inbox(tmp_path, 3, photos_per_product=3)
    cfg = make_cfg(tmp_path)
    cfg["paths"]["posted"] = tmp_path / "posted"
    cfg["shipping"] = dict(SHIPPING)
    cfg["posting"] = {"daily_fill_cap": 5, "step_delay_seconds": 0, "find_timeout_seconds": 3}
    con = db.connect(tmp_path / "app.db")
    ready = run(cfg, con, FakeGemini()).ready
    out = cfg["paths"]["output"]
    for pid in ready:
        photos = review.load(con, out, pid).photos
        assert review.approve(con, out, pid, FAKE_FIELDS, photos) == []
    yield cfg, con, ready
    con.close()


def results(con):
    return [r[0] for r in con.execute("select result from fills order by id")]


def status(con, pid):
    return con.execute("select status, error from products where id=?", (pid,)).fetchone()


# ---------- rules, no browser ----------


def test_guard_refuses_mercari_on_windows(monkeypatch):
    monkeypatch.setattr(platform_info, "IS_WINDOWS", True)
    for url in ("https://jp.mercari.com/sell/create", "https://login.jp.mercari.com/x"):
        with pytest.raises(post.RefusedHere):
            post.guard_url(url)
    post.guard_url(FAKE.sell_url)
    post.guard_url("https://notmercari.com.example/")
    monkeypatch.setattr(platform_info, "IS_WINDOWS", False)
    post.guard_url("https://jp.mercari.com/sell/create")  # the iMac may


def test_fill_refuses_mercari_here_without_opening_chrome(shop, monkeypatch):
    cfg, con, ids = shop
    monkeypatch.setattr(platform_info, "IS_WINDOWS", True)

    class NoChrome(post.PostSession):
        def driver(self):
            raise AssertionError("Chrome must not be opened")

    res = post.fill_next(con, cfg, NoChrome(cfg), sleep=nosleep)  # real MERCARI site
    assert not res.ok and "never opened from the Windows laptop" in res.message
    assert status(con, ids[0])[0] == "approved"
    assert con.execute("select count(*) from fills").fetchone()[0] == 0


def test_daily_cap_never_above_ten(shop):
    cfg, con, ids = shop
    assert post.daily_cap({"posting": {"daily_fill_cap": 50}}) == 10
    assert post.daily_cap({"posting": {"daily_fill_cap": 50, "hard_max_fills_per_day": 99}}) == 10
    assert post.daily_cap({"posting": {"daily_fill_cap": 3}}) == 3
    cfg["posting"]["daily_fill_cap"] = 50
    now = datetime.now().isoformat(timespec="seconds")
    con.executemany(
        "insert into fills(product_id, started_at, result) values (?,?,?)",
        [(ids[0], now, "cancelled")] * 10,
    )
    assert "Daily fill limit reached (10/10)" in post.refusal(con, cfg)


def test_refusals(shop):
    cfg, con, ids = shop
    assert post.refusal(con, cfg) is None
    assert post.next_approved(con) == ids[0]  # oldest approved first
    cfg["shipping"]["method"] = None
    assert "shipping" in post.refusal(con, cfg) and "method" in post.refusal(con, cfg)
    cfg["shipping"]["method"] = SHIPPING["method"]
    con.execute("update products set status='filling' where id=?", (ids[1],))
    assert "one form at a time" in post.refusal(con, cfg)
    con.execute("update products set status='ready_for_review'")
    assert "No approved products" in post.refusal(con, cfg)


def test_mark_posted_moves_folder_and_paths(shop):
    cfg, con, ids = shop
    pid = ids[0]
    dst = post.mark_posted(con, cfg, pid, "https://jp.mercari.com/item/m123")
    assert dst == cfg["paths"]["posted"] / pid and dst.is_dir()
    assert not (cfg["paths"]["output"] / pid).exists()
    row = con.execute("select status, posted_at, item_url from products where id=?", (pid,))
    st, posted_at, url = row.fetchone()
    assert st == "posted" and posted_at and url.endswith("m123")
    lst = json.loads((dst / "listing.json").read_text("utf-8"))
    assert lst["item_url"].endswith("m123") and lst["photos"]
    assert all(Path(p).exists() and dst in Path(p).parents for p in lst["photos"])
    for (path,) in con.execute("select copy_path from photos where product_id=?", (pid,)):
        assert Path(path).exists() and dst in Path(path).parents
    for (path,) in con.execute("select path from clean_photos where product_id=?", (pid,)):
        assert dst in Path(path).parents
    assert review.counters(con)["posted_today"] == 1
    with pytest.raises(review.ReviewError, match="already"):
        post.mark_posted(con, cfg, pid)


def test_cancel_fill(shop):
    cfg, con, ids = shop
    assert post.cancel_fill(con) == "Nothing is being filled."
    con.execute("update products set status='filling' where id=?", (ids[0],))
    assert "back in the approved queue" in post.cancel_fill(con)
    assert status(con, ids[0])[0] == "approved"


def test_code_never_submits():
    """出品する is only ever scrolled to: no click on submit_css, no form.submit()."""
    src = inspect.getsource(post)
    assert ".submit(" not in src  # no WebElement.submit() / form.submit()
    scroll = inspect.getsource(post.Filler.scroll_to_submit)
    assert "submit_css" in scroll and ".click(" not in scroll
    assert src.count("submit_css") == 1  # only in scroll_to_submit


# ---------- headless Chrome on the fake page ----------

needs_chrome = pytest.mark.skipif(find_chrome() is None, reason="Google Chrome not installed")


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    if find_chrome() is None:
        pytest.skip("Google Chrome not installed")
    s = post.PostSession({}, FAKE, headless=True, profile=tmp_path_factory.mktemp("profile"))
    yield s
    s.close()


def dom(session, js):
    return session.driver().execute_script(js)


@needs_chrome
def test_fill_then_human_posts(shop, session):
    cfg, con, ids = shop
    pid = ids[0]
    listing = review.read_listing(cfg["paths"]["output"], pid)

    res = post.fill_next(con, cfg, session, sleep=nosleep)
    assert res.ok, res.message
    assert "Check and press 出品する in Chrome" in res.message and res.product_id == pid

    got = dom(
        session,
        """const v = id => document.getElementById(id);
        const sel = id => v(id).options[v(id).selectedIndex].text;
        return {
          photos: [...document.querySelectorAll('#photo-list img')].map(i => i.dataset.name),
          category: v('category').dataset.value, condition: sel('condition'),
          title: v('title').value, description: v('description').value,
          payer: sel('shipping-payer'), method: v('shipping-method').dataset.value,
          from: sel('ship-from'), days: sel('days-to-ship'), price: v('price').value,
          formShown: !v('sell-form').hidden, completeHidden: v('complete').hidden,
          submitInView: (() => { const r = v('submit-button').getBoundingClientRect();
                                 return r.top >= 0 && r.bottom <= innerHeight; })(),
        };""",
    )
    assert got["photos"] == [Path(p).name for p in listing["photos"]]  # in order
    assert got["category"] == FAKE_FIELDS["category_path_ja"]
    assert got["condition"] == FAKE_FIELDS["condition"]
    assert got["title"] == FAKE_FIELDS["title_ja"]
    assert got["description"] == FAKE_FIELDS["description_ja"]
    assert got["payer"] == SHIPPING["who_pays"] and got["method"] == SHIPPING["method"]
    assert got["from"] == "東京都" and got["days"] == "1~2日で発送"
    assert got["price"] == "1980"
    # stopped before submitting: the form is still there, 出品する is in view, not pressed
    assert got["formShown"] and got["completeHidden"] and got["submitInView"]
    assert status(con, pid)[0] == "filling"
    assert results(con) == ["filled"]
    assert post.check_done(con, cfg, session) is None  # not posted yet

    # one form at a time
    again = post.fill_next(con, cfg, session, sleep=nosleep)
    assert not again.ok and "one form at a time" in again.message

    # the owner presses 出品する
    from selenium.webdriver.common.by import By

    session.driver().find_element(By.ID, "submit-button").click()
    msg = post.check_done(con, cfg, session)
    assert msg and msg.startswith(f"Posted {pid}") and "#item/m00000000000" in msg
    st = con.execute("select status, item_url from products where id=?", (pid,)).fetchone()
    assert st[0] == "posted" and st[1].endswith("#item/m00000000000")
    assert (cfg["paths"]["posted"] / pid / "listing.json").exists()
    assert results(con) == ["posted"]


@needs_chrome
def test_missing_option_stops_with_screenshot(shop, session):
    cfg, con, ids = shop
    pid = ids[0]
    out = cfg["paths"]["output"]
    lst = review.read_listing(out, pid)
    lst["category_path_ja"] = "スマホ・タブレット・パソコン > スマートフォン本体"  # level missing
    review.write_listing_file(out, pid, lst)

    res = post.fill_next(con, cfg, session, sleep=nosleep)
    assert not res.ok and res.message.startswith("Stopped at category")
    assert res.screenshot and res.screenshot.exists()
    assert res.screenshot.parent == config.LOGS_DIR
    st, err = status(con, pid)
    assert st == "approved" and "category" in err
    assert dom(session, "return document.getElementById('title').value") == ""  # stopped there
    assert results(con) == ["stopped: category"]
    assert post.fills_today(con) == 1  # still counts toward the cap


@needs_chrome
def test_missing_selector_stops(shop, session):
    cfg, con, ids = shop
    broken = dataclasses.replace(
        FAKE, fields={**FAKE.fields, "price": post.Field("text", "#no-such-price")}
    )
    real_site = session.site
    session.site = broken
    try:
        res = post.fill_next(con, cfg, session, sleep=nosleep)
    finally:
        session.site = real_site
    assert not res.ok and "Stopped at price" in res.message and "#no-such-price" in res.message
    assert res.screenshot.exists()


@needs_chrome
def test_not_logged_in(shop, session):
    cfg, con, ids = shop
    real_site = session.site
    session.site = dataclasses.replace(FAKE, login_url_patterns=(r"fake_sell\.html",))
    try:
        res = post.fill_next(con, cfg, session, sleep=nosleep)
    finally:
        session.site = real_site
    assert not res.ok and "Not logged in" in res.message
    assert status(con, ids[0])[0] == "approved"
    assert post.fills_today(con) == 0  # no form was opened


@needs_chrome
def test_nothing_hides_automation(session):
    opts = session.options()
    assert "excludeSwitches" not in opts.experimental_options
    assert "useAutomationExtension" not in opts.experimental_options
    assert dom(session, "return navigator.webdriver") is True


@needs_chrome
def test_review_page_has_post_section(shop, session):
    import gradio as gr

    from lister import review_ui

    cfg, con, _ = shop
    db_path = Path(con.execute("pragma database_list").fetchone()[2])
    app = review_ui.build_app(cfg, db_path, site=FAKE, session=session)
    labels = {b.value for b in app.blocks.values() if isinstance(b, gr.Button)}
    assert {"Fill next", "Mark posted", "Cancel fill", "Open Chrome to log in"} <= labels
