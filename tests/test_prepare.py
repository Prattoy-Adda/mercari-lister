"""`lister prepare` end to end with a fake Gemini client (no quota used), fake rembg and CLIP."""

import json
import logging
import sys
from datetime import datetime, timedelta

import pytest
from PIL import ImageDraw
from test_describe import GOOD
from test_group import ColorEmbedder
from test_images import fake_remover, product_photo

from lister import db, gemini, prepare, schedule
from lister.describe import LISTING_PROMPT, RESEARCH_PROMPT

DAILY_429 = {
    "error": {
        "code": 429,
        "status": "RESOURCE_EXHAUSTED",
        "details": [
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}],
            }
        ],
    }
}
MINUTE_429 = {
    "error": {
        "code": 429,
        "details": [
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}],
            },
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "7s"},
        ],
    }
}


class ApiError(Exception):
    """Shaped like google.genai.errors.APIError: .code and .details (the response JSON)."""

    def __init__(self, code, details=None):
        super().__init__(f"{code} error")
        self.code = code
        self.details = details


class Reply:
    def __init__(self, text):
        self.text = text
        self.candidates = []


class FakeGemini:
    """Answers by prompt: research text, or a valid listing. `fail(model, kind, n)` may return
    an exception to raise instead (n = how many calls of that kind came before)."""

    def __init__(self, fail=None, listing=None):
        self.fail = fail
        self.listing = listing or (lambda n: json.dumps(GOOD, ensure_ascii=False))
        self.log: list[tuple[str, str]] = []

    @property
    def models(self):
        return self

    def kinds(self, kind):
        return sum(1 for _, k in self.log if k == kind)

    def generate_content(self, model, contents, config=None):
        prompt = next(c for c in contents if isinstance(c, str))
        if prompt.startswith(RESEARCH_PROMPT[:30]):
            kind = "research"
        elif prompt.startswith(LISTING_PROMPT[:30]):
            kind = "listing"
        else:
            kind = "same_product"
        n = self.kinds(kind)
        self.log.append((model, kind))
        err = self.fail(model, kind, n) if self.fail else None
        if err:
            raise err
        if kind == "research":
            return Reply("中古相場 ¥90,000〜¥120,000(推定)")
        if kind == "listing":
            return Reply(self.listing(n))
        return Reply("yes")


@pytest.fixture
def sleeps(monkeypatch):
    waited: list[float] = []  # backoff waits only (not the tiny requests-per-minute pacing)
    monkeypatch.setattr(gemini.time, "sleep", lambda s: waited.append(s) if s >= 1 else None)
    return waited


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "app.db")
    yield c
    c.close()


def make_inbox(root, products, photos_per_product=2):
    """One subfolder per product; every photo has unique bytes (exact copies are deduped)."""
    inbox = root / "inbox"
    for i in range(products):
        folder = inbox / f"item{i:03d}"
        folder.mkdir(parents=True)
        for j in range(photos_per_product):
            img = product_photo(sharp=True, fill=0.3 + 0.1 * j, size=(320, 240))
            ImageDraw.Draw(img).text((4, 4), f"{i}-{j}", fill=(0, 0, 0))
            img.save(folder / f"IMG_{j:02d}.jpg", quality=85)
    return inbox


def make_cfg(tmp_path, **gem):
    return {
        "paths": {"inbox": tmp_path / "inbox", "output": tmp_path / "out"},
        "grouping": {"time_gap_seconds": 90, "clip_similarity": 0.75, "clip_model": "fake"},
        "images": {"size_px": 240, "jpeg_quality": 80, "max_photos": 20},
        "gemini": {
            "model": "main",
            "requests_per_minute": 1e6,
            "requests_per_day": 1000,
            "price_search": False,  # as in config.example.yaml (free tier)
            **gem,
        },
        "prices": {},
        "prepare": {"max_attempts": 2},
    }


def run(cfg, con, client, remover=fake_remover, **kw):
    return prepare.run_prepare(
        cfg, con, client=client, embedder=ColorEmbedder(), remover=remover, **kw
    )


def statuses(con):
    return dict(con.execute("select status, count(*) from products group by status").fetchall())


def new_day(con):
    """Pretend the Gemini quota day is over: move today's call log into the past."""
    con.execute("update gemini_calls set at='2000-01-01T00:00:00'")
    con.commit()


# ---------- the full run ----------


def test_prepare_50_products(tmp_path, con, sleeps):
    make_inbox(tmp_path, 50)
    cfg = make_cfg(tmp_path)
    fake = FakeGemini()
    progress = []
    log_path = prepare.setup_logging(tmp_path / "logs")
    try:
        s = run(cfg, con, fake, progress=lambda *a: progress.append(a))
    finally:
        for h in list(logging.getLogger("lister").handlers):
            logging.getLogger("lister").removeHandler(h)
            h.close()

    assert s.new_products == 50 and s.cleaned == 50
    assert len(s.ready) == 50 and s.queue_ready == 50
    assert s.failed == [] and s.gave_up == [] and s.stopped == "" and s.waiting == 0
    assert s.gemini_calls == 100 and s.gemini_today == 100  # research + listing each
    assert statuses(con) == {"ready_for_review": 50}
    for pid in s.ready:
        listing = json.loads((tmp_path / "out" / pid / "listing.json").read_text("utf-8"))
        assert listing["price_jpy"] == 104570
    assert {a[0] for a in progress} == {"group", "clean", "describe"}
    assert ("describe", 50, 50, s.ready[-1]) in progress
    text = log_path.read_text(encoding="utf-8")
    assert "prepare done: 50 new" in text and "Gemini call kind=listing" in text
    assert sleeps == []

    # A second run finds nothing to do and spends no quota.
    again = run(cfg, con, fake)
    assert again.new_products == 0 and again.already_grouped == 100
    assert again.cleaned == 0 and again.ready == [] and again.gemini_calls == 0


# ---------- Gemini limits ----------


def test_daily_cap_stops_cleanly_and_resumes_next_day(tmp_path, con, sleeps):
    make_inbox(tmp_path, 50)
    cfg = make_cfg(tmp_path, requests_per_day=10)
    fake = FakeGemini()

    s = run(cfg, con, fake)
    assert len(s.ready) == 5 and s.waiting == 45
    assert s.stopped == prepare.DAILY_LIMIT_NOTE and s.failed == []
    assert statuses(con) == {"ready_for_review": 5, "cleaned": 45}

    # Same day again: no calls at all.
    s = run(cfg, con, fake)
    assert s.ready == [] and s.gemini_calls == 0 and s.stopped

    days = 1
    while statuses(con).get("cleaned"):
        new_day(con)
        s = run(cfg, con, fake)
        days += 1
        assert s.new_products == 0 and s.cleaned == 0  # nothing regrouped or recleaned
        assert len(s.ready) == 5
    assert days == 10
    assert statuses(con) == {"ready_for_review": 50}
    assert fake.kinds("research") == 50  # nobody researched twice


def test_rate_limit_429_waits_for_retry_delay(tmp_path, con, sleeps):
    make_inbox(tmp_path, 3)
    fake = FakeGemini(fail=lambda m, k, n: ApiError(429, MINUTE_429) if n == 0 else None)
    s = run(make_cfg(tmp_path), con, fake)
    assert len(s.ready) == 3 and s.failed == []
    assert sleeps == [7.0, 7.0]  # first research and first listing call each waited once


def test_rate_limit_429_without_delay_waits_a_minute(tmp_path, con, sleeps):
    make_inbox(tmp_path, 1)
    fake = FakeGemini(fail=lambda m, k, n: ApiError(429) if k == "research" and n < 2 else None)
    s = run(make_cfg(tmp_path), con, fake)
    assert len(s.ready) == 1 and sleeps == [60.0, 60.0]


def test_daily_429_switches_to_fallback_then_stops(tmp_path, con, sleeps):
    make_inbox(tmp_path, 4)

    def fail(model, kind, n):
        if model == "main":
            return ApiError(429, DAILY_429)
        lite_calls = sum(1 for m, _ in fake.log if m == "lite")
        return ApiError(429, DAILY_429) if lite_calls > 4 else None

    fake = FakeGemini(fail=fail)
    s = run(make_cfg(tmp_path, fallback_model="lite"), con, fake)
    assert len(s.ready) == 2 and s.stopped == prepare.DAILY_LIMIT_NOTE and s.failed == []
    assert sum(1 for m, _ in fake.log if m == "main") == 1  # never retried once used up
    assert sleeps == []
    assert statuses(con) == {"ready_for_review": 2, "cleaned": 2}


# ---------- failures and resume ----------


def test_failures_are_retried_then_given_up(tmp_path, con, sleeps):
    inbox = make_inbox(tmp_path, 2)
    (inbox / "broken").mkdir()
    (inbox / "broken" / "IMG_00.jpg").write_bytes(b"this is not a jpeg")
    # The first product's listing is bad 3 times (all tries), then good.
    fake = FakeGemini(listing=lambda n: "not json" if n < 3 else json.dumps(GOOD))
    cfg = make_cfg(tmp_path)

    s = run(cfg, con, fake)
    assert len(s.ready) == 1
    reasons = {(f.stage, f.product_id): f.reason for f in s.failed}
    assert len(reasons) == 2
    assert any(st == "clean" and r for (st, _), r in reasons.items())
    assert any(st == "describe" and "no valid listing" in r for (st, _), r in reasons.items())
    assert fake.kinds("research") == 2

    # Next run retries both; the describe retry reuses the saved research.
    s = run(cfg, con, fake)
    assert len(s.ready) == 1 and fake.kinds("research") == 2
    assert [f.stage for f in s.failed] == ["clean"]

    # Third run: the broken product has failed max_attempts (2) times and is left alone.
    s = run(cfg, con, fake)
    assert s.failed == [] and [f.stage for f in s.gave_up] == ["clean"]
    assert s.gave_up[0].reason

    # --retry-failed tries it once more anyway.
    s = run(cfg, con, fake, retry_failed=True)
    assert [f.stage for f in s.failed] == ["clean"] and s.gave_up == []


def test_interrupted_run_resumes_without_duplicates(tmp_path, con, sleeps):
    make_inbox(tmp_path, 3)
    cfg = make_cfg(tmp_path)
    cfg["images"]["remove_background"] = True  # interrupt inside the rembg step
    calls = {"n": 0}

    def flaky_remover(img):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt  # Ctrl-C (or the Mac sleeping) mid-clean
        return fake_remover(img)

    with pytest.raises(KeyboardInterrupt):
        run(cfg, con, FakeGemini(), remover=flaky_remover)
    assert statuses(con) == {"cleaned": 1, "grouped": 2}

    s = run(cfg, con, FakeGemini())
    assert s.new_products == 0 and s.cleaned == 2 and len(s.ready) == 3
    assert con.execute("select count(*) from products").fetchone()[0] == 3
    assert con.execute("select count(*) from photos").fetchone()[0] == 6
    assert len(list((tmp_path / "out").iterdir())) == 3


def test_missing_key_still_groups_and_cleans(tmp_path, con, monkeypatch):
    make_inbox(tmp_path, 2)

    def no_key(cfg):
        raise RuntimeError("No Gemini key stored. Run `uv run lister set-key`.")

    monkeypatch.setattr(gemini, "make_client", no_key)
    s = prepare.run_prepare(make_cfg(tmp_path), con, embedder=ColorEmbedder(), remover=fake_remover)
    assert s.no_key and "set-key" in s.stopped
    assert s.cleaned == 2 and s.ready == [] and s.waiting == 2


def test_missing_inbox_is_a_note(tmp_path, con):
    s = run(make_cfg(tmp_path), con, FakeGemini())
    assert s.new_products == 0 and any("Inbox folder not found" in n for n in s.notes)


def test_run_lock(tmp_path):
    lock = tmp_path / "prepare.lock"
    with prepare.run_lock(lock):
        assert lock.exists()
        with pytest.raises(prepare.AlreadyRunning):
            with prepare.run_lock(lock):
                pass
    assert not lock.exists()
    lock.write_text("0", encoding="utf-8")  # stale lock from a crash
    with prepare.run_lock(lock):
        pass


# ---------- quota day ----------


def test_quota_day_starts_at_pacific_midnight(con):
    now = datetime(2026, 12, 8, 2, 0, tzinfo=db.PACIFIC).astimezone(db.PACIFIC)
    start = db.quota_day_start(now)
    start_pt = start.astimezone(db.PACIFIC)  # naive local -> aware
    assert (start_pt.hour, start_pt.minute) == (0, 0) and start_pt.date().day == 8

    real_start = db.quota_day_start()
    assert real_start <= datetime.now() < real_start + timedelta(hours=25)
    for at, ok in [(real_start - timedelta(seconds=1), 1), (real_start, 1), (real_start, 0)]:
        con.execute(
            "insert into gemini_calls(kind, model, at, ok) values ('t','m',?,?)",
            (at.isoformat(timespec="seconds"), ok),
        )
    assert db.gemini_calls_today(con) == 1


# ---------- launchd schedule ----------


def test_build_plist(tmp_path):
    plist = schedule.build_plist(tmp_path, "/proj/.venv/bin/python", tmp_path / "logs")
    assert plist["StartCalendarInterval"] == {"Hour": 2, "Minute": 0}
    assert plist["ProgramArguments"] == ["/proj/.venv/bin/python", "-m", "lister.cli", "prepare"]
    assert plist["WorkingDirectory"] == str(tmp_path)
    assert plist["Label"] == "com.mercari-lister.prepare"
    assert b"<key>StartCalendarInterval</key>" in schedule.render(plist)


@pytest.mark.skipif(sys.platform == "darwin", reason="checks the skip on other systems")
@pytest.mark.parametrize("action", ["on", "off", "status"])
def test_schedule_skips_off_mac(action):
    from typer.testing import CliRunner

    from lister.cli import app

    result = CliRunner().invoke(app, ["schedule", action])
    assert result.exit_code == 0
    assert "only works on the iMac" in result.output


# ---------- CLI ----------


@pytest.mark.parametrize("interactive", [True, False])
def test_prepare_cli_progress_and_summary(tmp_path, monkeypatch, interactive):
    from types import SimpleNamespace

    from typer.testing import CliRunner

    from lister import cli, config

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "app.db")
    monkeypatch.setattr(cli, "load_config", lambda: make_cfg(tmp_path))
    if interactive:
        tty = SimpleNamespace(stdout=SimpleNamespace(isatty=lambda: True))
        monkeypatch.setattr(cli, "sys", tty)

    def fake_run(cfg, con, progress=None, **kw):
        for stage, total in (("group", 1), ("clean", 0), ("describe", 2)):
            for done in range(total + 1):
                if progress:
                    progress(stage, done, total, f"p{done}")
        return prepare.PrepareSummary(
            ready=["20261207-001"],
            failed=[prepare.Failure("20261207-002", "describe", "ValueError: no valid listing")],
            gave_up=[prepare.Failure("20261207-003", "clean", "OSError: broken")],
            gemini_calls=7,
            gemini_today=7,
            gemini_per_day=20,
            stopped=prepare.DAILY_LIMIT_NOTE,
        )

    monkeypatch.setattr(prepare, "run_prepare", fake_run)
    try:
        result = CliRunner().invoke(cli.app, ["prepare"])
    finally:
        for h in list(logging.getLogger("lister").handlers):
            logging.getLogger("lister").removeHandler(h)
            h.close()
    assert result.exit_code == 0, result.output
    out = result.output
    assert "no valid listing" in out and "--retry-failed" in out
    assert "7 (limit 20 per model)" in out and "daily limit" in out
    assert not (tmp_path / "data" / "prepare.lock").exists()
