from datetime import datetime

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from lister import db, images

CFG = {"images": {"size_px": 1080, "jpeg_quality": 90, "max_photos": 20}}
WHITE = {"images": {**CFG["images"], "remove_background": True}}  # old rembg path


def product_photo(sharp=True, fill=0.5, size=(800, 600), bg=(120, 140, 120)):
    img = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(img)
    w, h = size
    side = int((fill * w * h) ** 0.5)
    x0, y0 = (w - side) // 2, (h - side) // 2
    d.rectangle((x0, y0, x0 + side, y0 + side), fill=(200, 40, 40))
    for k in range(0, side, 12):  # texture so sharpness differs from blur
        d.line((x0 + k, y0, x0 + k, y0 + side), fill=(240, 240, 240), width=2)
    return img if sharp else img.filter(ImageFilter.GaussianBlur(4))


def fake_remover(img):
    """Keep the red-ish product, drop the background: stands in for rembg."""
    a = np.asarray(img.convert("RGB")).astype(int)
    mask = ((a[..., 0] > 150) & (a[..., 1] < 120)) | (a.min(axis=2) > 220)
    rgba = img.convert("RGBA")
    rgba.putalpha(Image.fromarray((mask * 255).astype(np.uint8)))
    return rgba, "fake"


def test_sharpness_prefers_sharp():
    assert images.sharpness(product_photo(True)) > images.sharpness(product_photo(False)) * 3


def test_fill_fraction_tracks_product_size():
    small = images.fill_fraction(product_photo(fill=0.1))
    big = images.fill_fraction(product_photo(fill=0.5))
    assert small < big
    assert 0.3 < big < 0.7


def test_choose_main_picks_sharp_well_framed():
    pics = [product_photo(False, 0.5), product_photo(True, 0.05), product_photo(True, 0.5)]
    assert images.choose_main(pics) == 2


def test_on_white_is_white_centered_with_shadow():
    cut, _ = fake_remover(product_photo(True, 0.3))
    out = images.on_white(cut, 1080)
    a = np.asarray(out)
    assert out.size == (1080, 1080)
    assert (a[5, 5] == 255).all() and (a[-5, -5] == 255).all()
    ys, xs = np.where(a[..., 0].astype(int) - a[..., 1] > 80)
    assert abs((xs.min() + xs.max()) / 2 - 540) < 20 and abs((ys.min() + ys.max()) / 2 - 540) < 20
    below = a[ys.max() + 8, (xs.min() + xs.max()) // 2]
    assert below.max() < 255  # soft shadow under the product


def test_on_white_rejects_empty_cutout():
    empty = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    with pytest.raises(ValueError):
        images.on_white(empty, 1080)


def test_gentle_fix_is_gentle():
    img = Image.new("RGB", (100, 100), (100, 120, 160))  # blue cast
    out = np.asarray(images.gentle_fix(img)).astype(int)[0, 0]
    assert out[2] - out[0] < 60  # cast reduced
    assert abs(int(out.mean()) - 127) < 40  # no blow-out


def test_pad_square():
    out = images.pad_square(Image.new("RGB", (400, 200), "black"), 1080)
    a = np.asarray(out)
    assert out.size == (1080, 1080) and (a[0, 0] == 255).all() and (a[540, 540] == 0).all()


class RecordingRemover:
    def __init__(self):
        self.calls = 0

    def __call__(self, img):
        self.calls += 1
        return fake_remover(img)


def setup_product(con, tmp_path, pics, pid="20261207-001"):
    orig = tmp_path / "out" / pid / "originals"
    orig.mkdir(parents=True)
    con.execute(
        "insert into products(id, status, method, created_at) values (?,?,?,?)",
        (pid, "grouped", "first", datetime.now().isoformat()),
    )
    for i, img in enumerate(pics, start=1):
        p = orig / f"{i:02d}_p{i}.jpg"
        img.save(p)
        con.execute(
            "insert into photos values (?,?,?,?,?,?,?)",
            (f"sha{pid}{i}", pid, i, str(p), str(p), "2026-12-07T10:00:00", "file"),
        )
    con.commit()
    return pid


def test_clean_product_end_to_end(tmp_path):
    con = db.connect(tmp_path / "app.db")
    pics = [product_photo(False, 0.5), product_photo(True, 0.5), product_photo(True, 0.1)]
    before = [p.tobytes() for p in pics]
    pid = setup_product(con, tmp_path, pics)
    rem = RecordingRemover()
    res = images.clean_product(con, pid, tmp_path / "out", WHITE, rem)
    assert res.ok, res.error
    assert rem.calls == 1  # only photo 1 goes through rembg
    photos = tmp_path / "out" / pid / "photos"
    names = sorted(p.name for p in photos.iterdir())
    assert names == ["01.jpg", "01_original.jpg", "02.jpg", "03.jpg"]
    assert res.main_source == "02_p2.jpg"  # the sharp, well-framed one
    for n in names:
        assert Image.open(photos / n).size == (1080, 1080)
    status = con.execute("select status from products where id=?", (pid,)).fetchone()[0]
    assert status == "cleaned"
    kinds = {r[0] for r in con.execute("select kind from clean_photos where product_id=?", (pid,))}
    assert kinds == {"main_cleaned", "main_original", "photo"}
    originals = sorted((tmp_path / "out" / pid / "originals").iterdir())
    assert [Image.open(p).size for p in originals] == [(800, 600)] * 3
    assert len(before) == 3
    assert images.products_to_clean(con) == []
    assert images.products_to_clean(con, redo=True) == [pid]


def test_max_photos(tmp_path):
    con = db.connect(tmp_path / "app.db")
    pid = setup_product(con, tmp_path, [product_photo(True, 0.4 + i * 0.01) for i in range(5)])
    res = images.clean_product(
        con, pid, tmp_path / "out", {"images": {"max_photos": 3}}, fake_remover
    )
    assert res.ok and res.photos == 3 and res.notes
    assert len(list((tmp_path / "out" / pid / "photos").glob("0[1-9].jpg"))) == 3


def test_failure_marks_product(tmp_path):
    con = db.connect(tmp_path / "app.db")
    pid = setup_product(con, tmp_path, [product_photo()])

    def broken(img):
        raise RuntimeError("model missing")

    res = images.clean_product(con, pid, tmp_path / "out", WHITE, broken)
    assert not res.ok and "model missing" in res.error
    row = con.execute("select status, error from products where id=?", (pid,)).fetchone()
    assert row[0] == "clean_failed" and "model missing" in row[1]
    assert images.products_to_clean(con) == [pid]  # retried next run


def test_background_remover_holds_one_session(monkeypatch):
    loaded = []

    class FakeRembg:
        @staticmethod
        def new_session(name):
            loaded.append(name)
            if name == "bad":
                raise RuntimeError("download failed")
            return name

        @staticmethod
        def remove(img, session):
            return fake_remover(img)[0]

    import sys

    monkeypatch.setitem(sys.modules, "rembg", FakeRembg)
    rem = images.BackgroundRemover("bad", "good")
    _, used = rem(product_photo())
    assert used == "good" and loaded == ["bad", "good"]
    assert rem._model_name == "good"  # the failed session was dropped
    rem(product_photo())
    assert loaded == ["bad", "good"]  # no reloads, no retrying the broken model


# ---------- crop and centre (default: real background kept) ----------


def off_centre_photo(size=(1200, 800), bg=(120, 140, 120)):
    img = Image.new("RGB", size, bg)
    ImageDraw.Draw(img).rectangle((850, 150, 1050, 350), fill=(200, 40, 40))
    return img


def red_centre(a):
    ys, xs = np.where(a[..., 0].astype(int) - a[..., 1] > 80)
    return (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, xs.max() - xs.min()


def test_product_box_finds_product():
    box = images.product_box(off_centre_photo())
    assert box is not None
    x0, y0, x1, y1 = box
    assert abs(x0 - 850) < 20 and abs(y0 - 150) < 20 and abs(x1 - 1050) < 20 and abs(y1 - 350) < 20


def test_crop_align_centres_and_keeps_background():
    out = images.crop_align(off_centre_photo(), 600)
    a = np.asarray(out)
    assert out.size == (600, 600)
    cx, cy, width = red_centre(a)
    assert abs(cx - 300) < 10 and abs(cy - 300) < 10
    assert 400 < width < 500  # product fills the frame minus the margin
    for corner in (a[3, 3], a[-3, -3], a[3, -3], a[-3, 3]):
        assert abs(int(corner[1]) - 140) < 15 and corner.max() < 200  # real background, not white


def test_crop_align_product_at_edge_pads_with_background():
    img = Image.new("RGB", (400, 1000), (120, 140, 120))  # tall, product nearly full width
    ImageDraw.Draw(img).rectangle((10, 400, 390, 600), fill=(200, 40, 40))
    a = np.asarray(images.crop_align(img, 500))
    assert a.shape[:2] == (500, 500)
    assert (a == 255).all(axis=2).mean() < 0.01  # no white bars


def test_crop_align_plain_photo_centre_square():
    img = Image.new("RGB", (900, 600), (90, 90, 90))
    assert images.product_box(img) is None
    out = images.crop_align(img, 300)
    assert out.size == (300, 300) and np.asarray(out)[150, 150].tolist() == [90, 90, 90]


def test_clean_product_default_never_uses_rembg(tmp_path):
    con = db.connect(tmp_path / "app.db")
    pid = setup_product(con, tmp_path, [off_centre_photo(), off_centre_photo()])

    def must_not_run(img):
        raise AssertionError("rembg must not run when remove_background is off")

    res = images.clean_product(con, pid, tmp_path / "out", CFG, must_not_run)
    assert res.ok, res.error
    assert res.model == "crop"
    photos = tmp_path / "out" / pid / "photos"
    assert sorted(p.name for p in photos.iterdir()) == ["01.jpg", "01_original.jpg", "02.jpg"]
    for name in ("01.jpg", "02.jpg"):
        a = np.asarray(Image.open(photos / name))
        assert a[3, 3].max() < 200  # background kept, not white
        cx, cy, _ = red_centre(a)
        assert abs(cx - 540) < 20 and abs(cy - 540) < 20
    # without a remover at all it works too
    assert images.clean_product(con, pid, tmp_path / "out", CFG).ok


def test_refresh_rerenders_in_place(tmp_path):
    con = db.connect(tmp_path / "app.db")
    pid = setup_product(con, tmp_path, [off_centre_photo(), off_centre_photo()])
    assert images.clean_product(con, pid, tmp_path / "out", WHITE, fake_remover).ok
    con.execute("update products set status='ready_for_review' where id=?", (pid,))
    con.commit()
    main = tmp_path / "out" / pid / "photos" / "01.jpg"
    assert (np.asarray(Image.open(main))[3, 3] > 240).all()  # on white before
    r = images.refresh_photos(con, CFG)
    assert (r.products, r.photos, r.skipped) == (1, 3, 0)
    a = np.asarray(Image.open(main))
    assert a[3, 3].max() < 200  # now the real background, cropped
    status = con.execute("select status from products where id=?", (pid,)).fetchone()[0]
    assert status == "ready_for_review"
