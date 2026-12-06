"""`lister post`: fill the Mercari sell form for ONE approved product in a visible Chrome.

Rules this module keeps (see CLAUDE.md):
- It never clicks 出品する. It scrolls the button into view; the owner checks and presses it.
- It never types, reads or stores a password. Login is done by hand in the Chrome window,
  which uses its own profile (paths.chrome_profile).
- One form at a time (status `filling`), at most min(posting.daily_fill_cap, 10) fills a day,
  no drafts, fixed calm pauses between fields.
- No tricks to hide automation: plain Selenium + the installed Chrome, default flags.
- If anything on the page is not found, it stops, saves a screenshot in logs/ and says which
  field and selector. It does not guess.
- It refuses to open Mercari from Windows (the laptop may be outside Japan).
"""

from __future__ import annotations

import atexit
import json
import logging
import re
import shutil
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from lister import config, platform_info, review
from lister.mercari_selectors import MERCARI, Field, Site

log = logging.getLogger("lister.post")

HARD_MAX_FILLS_PER_DAY = 10  # code limit; posting.daily_fill_cap can only be lower
SHIPPING_KEYS = {
    "shipping_payer": "who_pays",
    "shipping_method": "method",
    "ship_from": "ship_from_prefecture",
    "days_to_ship": "days_to_ship",
}
CHECK_NOTE = "Check and press 出品する in Chrome."


class RefusedHere(RuntimeError):
    """Opening this URL is not allowed on this computer."""


class FillStopped(RuntimeError):
    def __init__(self, field: str, detail: str, screenshot: Path | None = None):
        self.field, self.detail, self.screenshot = field, detail, screenshot
        where = f" Screenshot: {screenshot}" if screenshot else ""
        super().__init__(f"Stopped at {field}: {detail}.{where}")


@dataclass
class FillResult:
    ok: bool
    message: str
    product_id: str | None = None
    screenshot: Path | None = None


def guard_url(url: str) -> None:
    host = (urlparse(url).hostname or "").lower()
    if platform_info.IS_WINDOWS and (host == "mercari.com" or host.endswith(".mercari.com")):
        raise RefusedHere(
            "Mercari is never opened from the Windows laptop (it may be outside Japan). "
            "Use the iMac."
        )


def matches(url: str | None, patterns: tuple[str, ...]) -> bool:
    return bool(url) and any(re.search(p, url) for p in patterns)


def xpath_literal(text: str) -> str:
    if "'" not in text:
        return f"'{text}'"
    if '"' not in text:
        return f'"{text}"'
    parts = text.split("'")
    return "concat(" + ', "\'", '.join(f"'{p}'" for p in parts) + ")"


# ---------- Chrome ----------


class PostSession:
    """One Chrome window for the whole process, opened when first needed."""

    def __init__(
        self,
        cfg: dict[str, Any],
        site: Site = MERCARI,
        headless: bool = False,
        profile: Path | None = None,
    ):
        self.cfg = cfg
        self.site = site
        self.headless = headless
        default = config.DATA_DIR / "chrome-profile"
        self.profile = Path(profile or cfg.get("paths", {}).get("chrome_profile") or default)
        self.lock = threading.RLock()
        self._driver = None

    def options(self):
        from selenium import webdriver

        from lister.doctor import find_chrome

        opts = webdriver.ChromeOptions()
        # Plain Chrome with its own profile. Deliberately NO excludeSwitches,
        # useAutomationExtension or navigator.webdriver patches: nothing hides automation.
        opts.add_argument(f"--user-data-dir={self.profile}")
        opts.add_argument("--no-first-run")
        opts.add_argument("--no-default-browser-check")
        binary = find_chrome()
        if binary:
            opts.binary_location = str(binary)
        if self.headless:  # tests only
            opts.add_argument("--headless=new")
            opts.add_argument("--window-size=1200,1600")
        return opts

    def driver(self):
        from selenium import webdriver
        from selenium.common.exceptions import WebDriverException

        with self.lock:
            if self._driver is not None:
                try:
                    _ = self._driver.window_handles  # raises if the window was closed
                    return self._driver
                except WebDriverException:
                    self._driver = None
            self.profile.mkdir(parents=True, exist_ok=True)
            self._driver = webdriver.Chrome(options=self.options())
            atexit.register(self.close)  # don't leave chromedriver behind when lister exits
            return self._driver

    def is_open(self) -> bool:
        return self._driver is not None

    def get(self, url: str) -> None:
        guard_url(url)
        with self.lock:
            self.driver().get(url)

    def current_url(self) -> str | None:
        """The page Chrome shows now, without opening Chrome if it is closed."""
        from selenium.common.exceptions import WebDriverException

        with self.lock:
            if self._driver is None:
                return None
            try:
                return self._driver.current_url
            except WebDriverException:
                self._driver = None
                return None

    def screenshot(self, name: str) -> Path | None:
        config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        path = config.LOGS_DIR / f"post-{datetime.now():%Y%m%d-%H%M%S}-{name}.png"
        try:
            self.driver().save_screenshot(str(path))
            return path
        except Exception:  # noqa: BLE001 - a missing screenshot must not hide the real error
            log.exception("screenshot failed")
            return None

    def close(self) -> None:
        with self.lock:
            if self._driver is not None:
                try:
                    self._driver.quit()
                finally:
                    self._driver = None


# ---------- queue and limits ----------


def daily_cap(cfg: dict[str, Any]) -> int:
    p = cfg.get("posting", {})
    wanted = int(p.get("daily_fill_cap") or 5)
    hard = int(p.get("hard_max_fills_per_day") or HARD_MAX_FILLS_PER_DAY)
    hard = min(hard, HARD_MAX_FILLS_PER_DAY)
    return max(0, min(wanted, hard))


def fills_today(con: sqlite3.Connection) -> int:
    today = datetime.now().date().isoformat()
    return con.execute(
        "select count(*) from fills where started_at >= ? and result != 'not_logged_in'", (today,)
    ).fetchone()[0]


def filling_product(con: sqlite3.Connection) -> str | None:
    row = con.execute("select id from products where status='filling' order by id").fetchone()
    return row[0] if row else None


def next_approved(con: sqlite3.Connection) -> str | None:
    row = con.execute(
        "select id from products where status='approved' order by reviewed_at, id"
    ).fetchone()
    return row[0] if row else None


def refusal(con: sqlite3.Connection, cfg: dict[str, Any]) -> str | None:
    """Why Fill next must not run now, or None."""
    busy = filling_product(con)
    if busy:
        return (
            f"{busy} is still being filled. Press 出品する in Chrome, or use "
            "Mark posted / Cancel fill first (one form at a time)."
        )
    cap = daily_cap(cfg)
    done = fills_today(con)
    if done >= cap:
        return f"Daily fill limit reached ({done}/{cap}). Continue tomorrow."
    shipping = cfg.get("shipping") or {}
    missing = [k for k in SHIPPING_KEYS.values() if not shipping.get(k)]
    if missing:
        return "Fill in shipping in config.local.yaml first: " + ", ".join(missing)
    if next_approved(con) is None:
        return "No approved products. Approve some in the review page first."
    return None


def form_values(cfg: dict[str, Any], listing: dict[str, Any]) -> dict[str, Any]:
    shipping = cfg.get("shipping") or {}
    values: dict[str, Any] = {
        "photos": [str(Path(p)) for p in listing["photos"]],
        "category": listing["category_path_ja"],
        "condition": listing["condition"],
        "title": listing["title_ja"],
        "description": listing["description_ja"],
        "price": str(int(listing["price_jpy"])),
    }
    for fld, key in SHIPPING_KEYS.items():
        values[fld] = str(shipping[key])
    return values


def _set_result(con, pid: str, result: str) -> None:
    with con:
        con.execute(
            "update fills set result=? where id=(select max(id) from fills where product_id=?)",
            (result, pid),
        )


# ---------- filling ----------


class Filler:
    def __init__(self, session: PostSession, cfg: dict[str, Any], sleep: Callable = time.sleep):
        p = cfg.get("posting", {})
        self.s = session
        self.site = session.site
        self.pause = float(p.get("step_delay_seconds", 1.5))
        self.timeout = float(p.get("find_timeout_seconds", 15))
        self.sleep = sleep

    def stop(self, name: str, detail: str):
        shot = self.s.screenshot(name)
        log.warning("fill stopped at %s: %s (screenshot %s)", name, detail, shot)
        raise FillStopped(name, detail, shot)

    def find(self, name: str, css: str, clickable: bool = False, by_xpath: bool = False):
        from selenium.common.exceptions import TimeoutException
        from selenium.webdriver.common.by import By
        from selenium.webdriver.support import expected_conditions as EC
        from selenium.webdriver.support.ui import WebDriverWait

        by = By.XPATH if by_xpath else By.CSS_SELECTOR
        cond = EC.element_to_be_clickable if clickable else EC.presence_of_element_located
        try:
            return WebDriverWait(self.s.driver(), self.timeout).until(cond((by, css)))
        except TimeoutException:
            self.stop(name, f"element not found: {css}")

    def scroll(self, el) -> None:
        self.s.driver().execute_script("arguments[0].scrollIntoView({block: 'center'});", el)

    def fill(self, name: str, f: Field, value: Any) -> None:
        from selenium.common.exceptions import WebDriverException

        try:
            getattr(self, f"_{f.kind}")(name, f, value)
        except FillStopped:
            raise
        except WebDriverException as e:
            self.stop(name, f"{type(e).__name__}: {str(e).splitlines()[0][:200]}")

    def _text(self, name: str, f: Field, value: str) -> None:
        el = self.find(name, f.css, clickable=True)
        self.scroll(el)
        el.clear()
        el.send_keys(value)
        got = (el.get_attribute("value") or "").replace("\r\n", "\n").strip()
        if got != value.replace("\r\n", "\n").strip():
            self.stop(name, f"value read back differs ({len(got)} vs {len(value)} characters)")

    def _select(self, name: str, f: Field, value: str) -> None:
        from selenium.common.exceptions import NoSuchElementException
        from selenium.webdriver.support.ui import Select

        el = self.find(name, f.css)
        self.scroll(el)
        try:
            Select(el).select_by_visible_text(value)
        except NoSuchElementException:
            self.stop(name, f"no option {value!r} in {f.css}")
        if Select(el).first_selected_option.text.strip() != value:
            self.stop(name, f"option {value!r} did not stay selected")

    def _choose(self, name: str, f: Field, value: str) -> None:
        opener = self.find(name, f.css, clickable=True)
        self.scroll(opener)
        opener.click()
        parts = [p.strip() for p in value.split(">") if p.strip()]
        for part in parts:
            xp = f.option_xpath.format(text=xpath_literal(part))
            option = self.find(name, xp, clickable=True, by_xpath=True)
            self.scroll(option)
            option.click()
            self.sleep(self.pause / 3)
        check = self.find(name, f.check_css or f.css)
        shown = check.text or check.get_attribute("value") or ""
        if parts and parts[-1] not in shown:
            self.stop(name, f"after choosing, the page shows {shown[:60]!r}, not {parts[-1]!r}")

    def _files(self, name: str, f: Field, paths: list[str]) -> None:
        from selenium.common.exceptions import TimeoutException
        from selenium.webdriver.common.by import By
        from selenium.webdriver.support.ui import WebDriverWait

        missing = [p for p in paths if not Path(p).exists()]
        if missing:
            self.stop(name, f"photo file missing: {missing[0]}")
        el = self.find(name, f.css)
        if f.each:
            for p in paths:
                el.send_keys(p)
                self.sleep(self.pause)
        else:
            el.send_keys("\n".join(paths))
        if f.check_css:
            drv = self.s.driver()
            try:
                WebDriverWait(drv, max(self.timeout, 60)).until(
                    lambda d: len(d.find_elements(By.CSS_SELECTOR, f.check_css)) >= len(paths)
                )
            except TimeoutException:
                n = len(drv.find_elements(By.CSS_SELECTOR, f.check_css))
                self.stop(name, f"{n} of {len(paths)} photos shown after upload ({f.check_css})")

    def scroll_to_submit(self) -> bool:
        """Bring 出品する into view. Never clicks it."""
        from selenium.common.exceptions import TimeoutException
        from selenium.webdriver.common.by import By
        from selenium.webdriver.support import expected_conditions as EC
        from selenium.webdriver.support.ui import WebDriverWait

        try:
            el = WebDriverWait(self.s.driver(), self.timeout).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, self.site.submit_css))
            )
        except TimeoutException:
            return False
        self.scroll(el)
        return True


def fill_next(
    con: sqlite3.Connection,
    cfg: dict[str, Any],
    session: PostSession,
    sleep: Callable = time.sleep,
) -> FillResult:
    """Fill the sell form for the oldest approved product, then stop before 出品する."""
    reason = refusal(con, cfg)
    if reason:
        return FillResult(False, reason)
    pid = next_approved(con)
    output: Path = cfg["paths"]["output"]
    try:
        listing = review.read_listing(output, pid)
    except review.ReviewError as e:
        return FillResult(False, str(e), pid)
    fields = {k: listing.get(k) for k in review.FIELDS}
    problems = review.validate(fields, listing.get("photos", []))
    if problems:
        with con:
            con.execute(
                "update products set status='ready_for_review', error=? where id=?",
                ("; ".join(problems), pid),
            )
        return FillResult(False, f"{pid} went back to review: " + " ".join(problems), pid)
    values = form_values(cfg, listing)
    site = session.site
    try:
        guard_url(site.sell_url)
    except RefusedHere as e:
        return FillResult(False, str(e), pid)

    now = datetime.now().isoformat(timespec="seconds")
    with con:
        con.execute(
            "insert into fills(product_id, started_at, result) values (?,?,?)",
            (pid, now, "filling"),
        )
        con.execute("update products set status='filling', error=null where id=?", (pid,))
    log.info("fill %s started", pid)

    filler = Filler(session, cfg, sleep)
    try:
        with session.lock:
            session.get(site.sell_url)
            sleep(filler.pause)
            if matches(session.current_url(), site.login_url_patterns):
                _back_to_approved(con, pid, "not logged in")
                _set_result(con, pid, "not_logged_in")
                return FillResult(
                    False,
                    "Not logged in to Mercari. Log in by hand in the Chrome window, then click "
                    "Fill next again.",
                    pid,
                )
            for name, f in site.fields.items():
                filler.fill(name, f, values[name])
                log.info("fill %s: %s done", pid, name)
                sleep(filler.pause)
            scrolled = filler.scroll_to_submit()
    except FillStopped as e:
        _back_to_approved(con, pid, str(e))
        _set_result(con, pid, f"stopped: {e.field}")
        return FillResult(False, str(e), pid, e.screenshot)
    except Exception as e:  # noqa: BLE001 - e.g. Chrome failed to start: report, don't hang
        log.exception("fill %s failed", pid)
        _back_to_approved(con, pid, f"{type(e).__name__}: {e}")
        _set_result(con, pid, "error")
        return FillResult(False, f"Fill failed: {type(e).__name__}: {str(e)[:200]}", pid)

    _set_result(con, pid, "filled")
    note = CHECK_NOTE
    if not scrolled:
        note += " (Could not find the 出品する button to scroll to; find it on the page.)"
    log.info("fill %s complete; waiting for the owner to press 出品する", pid)
    return FillResult(True, f"{pid}: {note}", pid)


def _back_to_approved(con, pid: str, error: str) -> None:
    with con:
        con.execute("update products set status='approved', error=? where id=?", (error, pid))


# ---------- after 出品する ----------


def check_done(con: sqlite3.Connection, cfg: dict[str, Any], session: PostSession) -> str | None:
    """If the owner has posted the product being filled, file it away. Returns a message."""
    pid = filling_product(con)
    if pid is None or not session.is_open():
        return None
    if not session.lock.acquire(blocking=False):
        return None  # a fill is still typing; look again on the next tick
    try:
        url = session.current_url()
        if not matches(url, session.site.success_url_patterns):
            return None
        item_url = url
        try:
            from selenium.webdriver.common.by import By

            links = session.driver().find_elements(By.CSS_SELECTOR, session.site.item_link_css)
            href = links[0].get_attribute("href") if links else None
            if href:
                item_url = href
        except Exception:  # noqa: BLE001 - the URL alone is enough
            pass
    finally:
        session.lock.release()
    mark_posted(con, cfg, pid, item_url)
    return f"Posted {pid} → {item_url}"


def _moved(path: str, src: Path, dst: Path) -> str:
    try:
        return str(dst / Path(path).relative_to(src))
    except ValueError:
        return path


def mark_posted(
    con: sqlite3.Connection, cfg: dict[str, Any], pid: str, item_url: str | None = None
) -> Path:
    """Status posted (+ time and item URL); move output/<id> to posted/<id>."""
    row = con.execute("select status from products where id=?", (pid,)).fetchone()
    if row is None:
        raise review.ReviewError(f"Unknown product {pid}.")
    if row[0] == "posted":
        raise review.ReviewError(f"{pid} is already marked posted.")
    src = Path(cfg["paths"]["output"]) / pid
    dst = Path(cfg["paths"]["posted"]) / pid
    if dst.exists():
        raise review.ReviewError(f"{dst} already exists; move it away first.")
    now = datetime.now().isoformat(timespec="seconds")
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    with con:
        for sha, path in con.execute(
            "select sha256, copy_path from photos where product_id=?", (pid,)
        ).fetchall():
            if path:
                con.execute(
                    "update photos set copy_path=? where sha256=?", (_moved(path, src, dst), sha)
                )
        for kind, pos, path in con.execute(
            "select kind, position, path from clean_photos where product_id=?", (pid,)
        ).fetchall():
            con.execute(
                "update clean_photos set path=? where product_id=? and kind=? and position=?",
                (_moved(path, src, dst), pid, kind, pos),
            )
        con.execute(
            "update products set status='posted', posted_at=?, item_url=?, error=null where id=?",
            (now, item_url, pid),
        )
    listing_file = dst / "listing.json"
    if listing_file.exists():
        lst = json.loads(listing_file.read_text(encoding="utf-8"))
        lst["photos"] = [_moved(p, src, dst) for p in lst.get("photos", [])]
        lst.update(item_url=item_url, posted_at=now)
        tmp = listing_file.with_name("listing.json.tmp")
        tmp.write_text(json.dumps(lst, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(listing_file)
    _set_result(con, pid, "posted")
    log.info("posted %s (%s); folder moved to %s", pid, item_url or "no URL", dst)
    return dst


def cancel_fill(con: sqlite3.Connection, pid: str | None = None) -> str:
    pid = pid or filling_product(con)
    if pid is None:
        return "Nothing is being filled."
    _back_to_approved(con, pid, "fill cancelled")
    _set_result(con, pid, "cancelled")
    return f"{pid} is back in the approved queue. Close the form in Chrome without posting."


# ---------- login and snapshot ----------


def open_login(session: PostSession) -> str:
    session.get(session.site.home_url)
    return (
        "Chrome is open on Mercari. Log in there by hand (this program never types or stores "
        "your password), then use Fill next."
    )


def snapshot(session: PostSession) -> tuple[Path, Path | None]:
    """Save the sell page's HTML and a screenshot to logs/ (fills nothing), to fix selectors."""
    session.get(session.site.sell_url)
    time.sleep(5)  # let the page finish loading its scripts
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    html_path = config.LOGS_DIR / f"sell-page-{stamp}.html"
    with session.lock:
        html_path.write_text(session.driver().page_source, encoding="utf-8")
    return html_path, session.screenshot(f"sell-page-{stamp}")
