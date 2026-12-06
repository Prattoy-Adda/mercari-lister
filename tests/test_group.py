import os
from datetime import datetime

import numpy as np
import pytest
from PIL import Image, ImageDraw

from lister import db, group
from lister.benchmark import BenchResult, estimate_50

CFG = {
    "grouping": {
        "time_gap_seconds": 90,
        "clip_similarity": 0.75,
        "borderline_margin": 0.05,
        "clip_model": "fake",
    },
    "gemini": {"requests_per_minute": 10},
}


def make_photo(path, color, when=None, exif_time=None):
    img = Image.new("RGB", (400, 300), color)
    d = ImageDraw.Draw(img)
    d.ellipse((100, 50, 300, 250), fill=(color[2], color[0], color[1]))
    d.text((5, 5), path.name, fill=(color[2], color[0], color[1]))  # unique bytes per file
    kwargs = {}
    if exif_time:
        exif = Image.Exif()
        exif.get_ifd(0x8769)[36867] = exif_time.strftime("%Y:%m:%d %H:%M:%S")
        kwargs["exif"] = exif
    img.save(path, quality=90, **kwargs)
    if when:
        ts = when.timestamp()
        os.utime(path, (ts, ts))
    return path


def make_separator(path, when):
    img = Image.new("RGB", (400, 300), (235, 235, 230))
    d = ImageDraw.Draw(img)
    for i, x in enumerate(range(120, 280, 40)):  # thick strokes standing in for "NEXT"
        d.rectangle((x, 120, x + 12 + i, 180), fill=(20, 20, 20))
    img.save(path)
    ts = when.timestamp()
    os.utime(path, (ts, ts))
    return path


class ColorEmbedder:
    """Fake CLIP: vector = mean colour, so same-colour photos are 'the same product'."""

    def __init__(self):
        self.calls = 0

    def __call__(self, items):
        self.calls += 1
        out = []
        for _, img in items:
            v = np.asarray(img, dtype=np.float32).reshape(-1, 3).mean(0) - 128
            out.append(v / (np.linalg.norm(v) or 1))
        return out


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "app.db")
    yield c
    c.close()


T0 = datetime(2026, 12, 6, 10, 0, 0)


def at(seconds):
    return datetime.fromtimestamp(T0.timestamp() + seconds)


def test_subfolders_are_products(tmp_path, con):
    inbox = tmp_path / "inbox"
    for name, color in [("bag", (200, 30, 30)), ("shoes", (30, 30, 200))]:
        (inbox / name).mkdir(parents=True)
        for i in range(2):
            make_photo(inbox / name / f"{i}.jpg", (color[0], color[1] + i, color[2]))
    res = group.run_group(CFG, con, ColorEmbedder(), None, inbox, tmp_path / "out")
    assert [len(g.photos) for g in res.groups] == [2, 2]
    assert {g.method for g in res.groups} == {"subfolder"}
    assert (tmp_path / "out" / res.groups[0].product_id / "originals").is_dir()


def test_time_gap_and_clip_split(tmp_path, con):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    red, blue = (220, 30, 30), (30, 30, 220)
    make_photo(inbox / "a1.jpg", red, at(0))
    make_photo(inbox / "a2.jpg", red, at(10))
    make_photo(inbox / "b1.jpg", blue, at(20))  # colour change -> clip split
    make_photo(inbox / "c1.jpg", blue, at(300))  # long gap -> time split
    res = group.run_group(CFG, con, ColorEmbedder(), None, inbox, tmp_path / "out")
    assert [len(g.photos) for g in res.groups] == [2, 1, 1]
    assert [g.method for g in res.groups] == ["first", "clip", "time_gap"]


def test_exif_time_beats_file_time(tmp_path):
    p = make_photo(tmp_path / "x.jpg", (100, 100, 100), when=at(0), exif_time=at(-3600))
    when, source = group.capture_time(p)
    assert source == "exif" and when == at(-3600).replace(microsecond=0)


def test_separator_splits_and_is_dropped(tmp_path, con):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    red = (220, 30, 30)
    make_photo(inbox / "1.jpg", red, at(0))
    make_photo(inbox / "2.jpg", red, at(5))
    make_separator(inbox / "3.jpg", at(10))
    make_photo(inbox / "4.jpg", red, at(15))  # same colour, but the card says new product
    res = group.run_group(CFG, con, ColorEmbedder(), None, inbox, tmp_path / "out")
    assert [len(g.photos) for g in res.groups] == [2, 1]
    assert res.groups[1].method == "separator"
    assert [p.name for p in res.separators] == ["3.jpg"]


def test_separator_detector_rejects_product_photo(tmp_path):
    p = make_photo(tmp_path / "p.jpg", (40, 120, 200))
    assert not group.is_separator(group.load_small(p))
    blank = Image.new("RGB", (400, 300), (240, 240, 240))
    assert not group.is_separator(blank)  # no writing


def test_duplicates_and_rerun_are_skipped(tmp_path, con):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    make_photo(inbox / "a.jpg", (200, 30, 30), at(0))
    (inbox / "a_copy.jpg").write_bytes((inbox / "a.jpg").read_bytes())
    res = group.run_group(CFG, con, ColorEmbedder(), None, inbox, tmp_path / "out")
    assert len(res.groups) == 1 and len(res.duplicates) == 1
    again = group.run_group(CFG, con, ColorEmbedder(), None, inbox, tmp_path / "out")
    assert again.groups == [] and len(again.duplicates) == 2


def test_borderline_asks_judge(tmp_path, con, monkeypatch):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    make_photo(inbox / "a.jpg", (200, 30, 30), at(0))
    make_photo(inbox / "b.jpg", (200, 30, 31), at(5))

    def borderline(items):
        return [np.array([1.0, 0.0]), np.array([0.75, np.sqrt(1 - 0.75**2)])]

    asked = []
    res = group.run_group(
        CFG, con, borderline, lambda a, b: asked.append(1) or True, inbox, tmp_path / "out"
    )
    assert asked and res.gemini_calls == 1
    assert len(res.groups) == 1


def test_failed_judge_falls_back_to_clip(tmp_path, con):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    make_photo(inbox / "a.jpg", (200, 30, 30), at(0))
    make_photo(inbox / "b.jpg", (200, 30, 31), at(5))

    def judge(a, b):
        raise RuntimeError("quota")

    def emb(items):
        return [np.array([1.0, 0.0]), np.array([0.74, np.sqrt(1 - 0.74**2)])]

    res = group.run_group(CFG, con, emb, judge, inbox, tmp_path / "out")
    assert len(res.groups) == 2 and res.notes


def test_originals_untouched_and_ids_continue(tmp_path, con):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    p = make_photo(inbox / "a.jpg", (200, 30, 30), at(0))
    before = p.read_bytes()
    r1 = group.run_group(CFG, con, ColorEmbedder(), None, inbox, tmp_path / "out")
    make_photo(inbox / "b.jpg", (30, 30, 200), at(999))
    r2 = group.run_group(CFG, con, ColorEmbedder(), None, inbox, tmp_path / "out")
    assert p.read_bytes() == before
    n1 = int(r1.groups[0].product_id.split("-")[1])
    n2 = int(r2.groups[0].product_id.split("-")[1])
    assert n2 == n1 + 1
    row = con.execute("select status from products where id=?", (r2.groups[0].product_id,))
    assert row.fetchone()[0] == "grouped"


def test_embedding_cache(tmp_path, con):
    img = Image.new("RGB", (32, 32), "red")
    emb = group.ClipEmbedder("fake-model", con)

    class FakeModel:
        n = 0

        def embed(self, imgs, batch_size=8):
            FakeModel.n += 1
            return [np.array([3.0, 4.0]) for _ in imgs]

    emb._model = FakeModel()
    v1 = emb([("h1", img)])[0]
    v2 = emb([("h1", img)])[0]
    assert FakeModel.n == 1
    assert np.allclose(v1, [0.6, 0.8]) and np.allclose(v2, v1)


def test_estimate_respects_rate_limit():
    res = BenchResult(photos=10, products=2, group_s=10, gemini_s=1.0, rembg_photo_s=2.0)
    est = estimate_50(res, {"gemini": {"requests_per_minute": 10}}, 5)
    assert est["Gemini (2 calls/product)"] == pytest.approx(600)
    assert est["grouping"] == pytest.approx(250)
    assert est["background removal (photo 1)"] == pytest.approx(100)


def test_gemini_retry_logs_every_attempt(con, monkeypatch):
    from lister import gemini

    monkeypatch.setattr(gemini.time, "sleep", lambda s: None)

    class Err(Exception):
        code = 504

    class Models:
        n = 0

        def generate_content(self, model, contents):
            Models.n += 1
            if Models.n < 3:
                raise Err()
            return type("R", (), {"text": "yes"})()

    client = type("C", (), {"models": Models()})()
    caller = gemini.GeminiCaller({"gemini": {"requests_per_minute": 1e6}}, con, client)
    resp = caller.generate(["x"], "same_product")
    assert resp.text == "yes"
    assert db.gemini_calls_today(con) == 1  # failed attempts are not charged
    assert con.execute("select count(*) from gemini_calls").fetchone()[0] == 3
