"""`lister review`: a Gradio page on 127.0.0.1:7860 to check, fix and approve listings.

Only reachable from this computer (bound to 127.0.0.1, never shared). Gradio analytics are
switched off before gradio is imported.
"""

# No `from __future__ import annotations`: Gradio reads the gr.SelectData hint at runtime.
import html
import os
import socket
import sqlite3
import subprocess
import webbrowser
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from lister import db, platform_info, review
from lister.describe import CONDITIONS, TITLE_MAX

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

HOST = "127.0.0.1"
PORT = 7860

CONFIRM = {
    "merge": "Merge with previous",
    "split": "Split into new product",
    "delete": "Delete product",
}

SHORTCUTS_JS = """
<script>
document.addEventListener('keydown', (e) => {
  if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
  let id = null;
  if (e.key === 'Enter' && !e.shiftKey) id = 'approve-btn';
  else if (e.key === 'ArrowRight') id = 'skip-btn';
  if (!id) return;
  const el = document.getElementById(id);
  if (!el) return;
  e.preventDefault();
  const btn = el.tagName === 'BUTTON' ? el : (el.querySelector('button') || el);
  if (document.activeElement) document.activeElement.blur();  // send the latest text first
  setTimeout(() => btn.click(), 50);
}, true);
</script>
"""

CSS = """
#counters {font-size: 1.05em}
.over-limit {color: #c62828; font-weight: bold}
#title-counter {text-align: right; margin-top: -0.5em}
"""


def _counter(title: str | None) -> str:
    n = len((title or "").strip())
    text = f"{n}/{TITLE_MAX}"
    return f'<span class="over-limit">{text}</span>' if n > TITLE_MAX else text


def _counters_md(c: dict[str, int]) -> str:
    md = (
        f"**Grouped** {c['grouped']} &nbsp;·&nbsp; **Ready** {c['ready']} &nbsp;·&nbsp; "
        f"**Approved** {c['approved']} &nbsp;·&nbsp; **Posted today** {c['posted_today']}"
    )
    if c.get("filling"):
        md += f" &nbsp;·&nbsp; **Filling** {c['filling']}"
    if c["failed"]:
        md += f" &nbsp;·&nbsp; <small>failed {c['failed']}</small>"
    return md


def _sources_html(item: review.Item) -> str:
    if not item.sources:
        return "<small>Web検索なし(推定) · no source links</small>"
    links = []
    for s in item.sources:
        title = html.escape(s.get("title") or s.get("domain") or s["uri"])
        uri = html.escape(s["uri"], quote=True)
        links.append(
            f'<li><a href="{uri}" target="_blank" rel="noopener noreferrer">{title}</a></li>'
        )
    return "<ul>" + "".join(links) + "</ul>"


def _gallery(photos: list[str]) -> list[tuple[str, str]]:
    out = []
    for k, p in enumerate(photos, start=1):
        tag = {review.MAIN_CLEANED: " (cropped)", review.MAIN_ORIGINAL: " (full photo)"}
        out.append((p, f"{k}{tag.get(Path(p).name, '')}"))
    return out


def build_app(cfg: dict[str, Any], db_path: Path, site=None, session=None):
    """`site` / `session` let tests point the Post section at the fake sell page."""
    import gradio as gr

    from lister import post
    from lister.mercari_selectors import MERCARI

    session = session or post.PostSession(cfg, site or MERCARI)

    output: Path = cfg["paths"]["output"]

    @contextmanager
    def connect() -> Iterator[sqlite3.Connection]:
        con = db.connect(db_path)  # one per handler: sqlite connections are per thread
        try:
            yield con
        finally:
            con.close()

    def fields_of(title, desc, category, condition, price) -> dict[str, Any]:
        return {
            "title_ja": title,
            "description_ja": desc,
            "category_path_ja": category,
            "condition": condition,
            "price_jpy": price,
        }

    # ---- components ----
    with gr.Blocks(title="Mercari Lister review") as app:
        pid_s = gr.State(None)
        photos_s = gr.State([])
        sel_s = gr.State(0)
        confirm_s = gr.State("")

        with gr.Row():
            counters_md = gr.Markdown(elem_id="counters")
        with gr.Row():
            picker = gr.Dropdown(label="Product", choices=[], scale=2, interactive=True)
            status_md = gr.Markdown()

        with gr.Row():
            with gr.Column(scale=5):
                gallery = gr.Gallery(
                    label="Photos (click one to select it)",
                    columns=4,
                    height=460,
                    object_fit="contain",
                    interactive=False,
                    allow_preview=True,
                    buttons=["download", "fullscreen"],  # no "share" on a local-only page
                )
                with gr.Row():
                    left_b = gr.Button("◀ Move", size="sm")
                    right_b = gr.Button("Move ▶", size="sm")
                    remove_b = gr.Button("Remove photo", size="sm")
                    toggle_b = gr.Button("Photo 1: cropped ⇄ full photo", size="sm")
                split_pick = gr.CheckboxGroup(
                    label="Photos for the new product (Split)", choices=[]
                )

            with gr.Column(scale=5):
                title = gr.Textbox(label="Title (タイトル)", buttons=["copy"], max_lines=2)
                title_count = gr.HTML(elem_id="title-counter")
                desc = gr.Textbox(label="Description (商品の説明)", lines=12, buttons=["copy"])
                category = gr.Textbox(label="Category (カテゴリー)", buttons=["copy"])
                condition = gr.Dropdown(label="Condition (商品の状態)", choices=list(CONDITIONS))
                price = gr.Textbox(label="Price (販売価格, ¥)", buttons=["copy"], max_lines=1)
                range_md = gr.Markdown()
                reason_md = gr.Markdown()
                sources_html = gr.HTML()

        with gr.Row():
            approve_b = gr.Button("Approve ✓", variant="primary", elem_id="approve-btn")
            regen_b = gr.Button("Regenerate text")
            skip_b = gr.Button("Skip ▶", elem_id="skip-btn")
            merge_b = gr.Button(CONFIRM["merge"])
            split_b = gr.Button(CONFIRM["split"])
            delete_b = gr.Button(CONFIRM["delete"], variant="stop")
        gr.Markdown("<small>Ctrl/⌘+Enter approve · Ctrl/⌘+→ skip</small>")

        with gr.Group():
            gr.Markdown("### Post to Mercari (one form at a time; you press 出品する)")
            post_md = gr.Markdown(elem_id="post-note")
            with gr.Row():
                login_b = gr.Button("Open Chrome to log in")
                fill_b = gr.Button("Fill next", variant="primary", elem_id="fill-btn")
                cancel_b = gr.Button("Cancel fill")
            with gr.Row():
                url_box = gr.Textbox(
                    label="Item URL (optional, for Mark posted)", scale=3, max_lines=1
                )
                mark_b = gr.Button("Mark posted", scale=1)
        post_timer = gr.Timer(3)

        field_inputs = [title, desc, category, condition, price]
        view = [
            counters_md, picker, status_md, gallery, split_pick, title, title_count, desc,
            category, condition, price, range_md, reason_md, sources_html,
            pid_s, photos_s, sel_s, confirm_s, merge_b, split_b, delete_b,
        ]  # fmt: skip

        # ---- rendering ----
        def render(pid: str | None, msg: str = "") -> list:
            with connect() as con:
                c = review.counters(con)
                ids = review.queue(con)
                item = None
                if pid is not None:
                    try:
                        item = review.load(con, output, pid)
                    except review.ReviewError as e:
                        msg = f"{msg} {e}".strip()
            labels = [gr.update(value=CONFIRM[k]) for k in ("merge", "split", "delete")]
            if item is None:
                return [
                    _counters_md(c),
                    gr.update(choices=ids, value=None),
                    msg or "**No products waiting for review.** Run `lister prepare`.",
                    [], gr.update(choices=[], value=[]), "", "", "", "", None, "", "", "", "",
                    None, [], 0, "", *labels,
                ]  # fmt: skip
            pos = f"{ids.index(pid) + 1} / {len(ids)}" if pid in ids else item.status
            f = item.fields
            rng = (
                f"相場 ¥{item.price_low:,}〜¥{item.price_high:,} · AI提案 ¥{item.suggested:,}"
                f" · 自信 {item.confidence:.2f}"
            )
            reason = item.reason + (
                "\n\n<small>" + " → ".join(item.price_rules) + "</small>"
                if item.price_rules
                else ""
            )
            choices = [str(k) for k in range(2, len(item.photos) + 1)]
            return [
                _counters_md(c),
                gr.update(choices=ids if pid in ids else [*ids, pid], value=pid),
                f"**{pid}** ({pos}) {msg}".strip(),
                _gallery(item.photos),
                gr.update(choices=choices, value=[]),
                f["title_ja"],
                _counter(f["title_ja"]),
                f["description_ja"],
                f["category_path_ja"],
                f["condition"] if f["condition"] in CONDITIONS else None,
                str(f["price_jpy"]),
                rng,
                reason,
                _sources_html(item),
                pid,
                item.photos,
                0,
                "",
                *labels,
            ]

        def keep(pid, photos, *fields):
            """Save edits quietly before leaving a product."""
            if pid and photos:
                try:
                    review.save(output, pid, fields_of(*fields), photos)
                except review.ReviewError:
                    pass

        def first_view():
            with connect() as con:
                return render(review.next_id(con, None))

        def pick(value, pid, photos, *fields):
            keep(pid, photos, *fields)
            return render(value)

        def skip(pid, photos, *fields):
            keep(pid, photos, *fields)
            with connect() as con:
                return render(review.next_id(con, pid))

        def approve(pid, photos, *fields):
            if not pid:
                return render(None)
            with connect() as con:
                errors = review.approve(con, output, pid, fields_of(*fields), photos)
                if errors:
                    out = render(pid, "")
                    # keep what was typed; only show the problems
                    out[view.index(status_md)] = "**Not approved:** " + " ".join(errors)
                    for comp, val in zip(field_inputs, fields, strict=True):
                        out[view.index(comp)] = val
                    out[view.index(title_count)] = _counter(fields[0])
                    out[view.index(gallery)] = _gallery(photos)
                    out[view.index(photos_s)] = photos
                    return out
                nxt = review.next_id(con, pid)
            return render(nxt, f"Approved {pid}.")

        def select_photo(evt: gr.SelectData):
            return evt.index, f"Photo {evt.index + 1} selected."

        def photo_op(op):
            def handler(pid, photos, sel, *fields):
                if not pid:
                    return photos, gr.update(), gr.update(), sel, ""
                try:
                    if op == "left":
                        new, sel2 = review.move(photos, sel, -1), max(sel - 1, 0)
                    elif op == "right":
                        new, sel2 = review.move(photos, sel, 1), min(sel + 1, len(photos) - 1)
                    elif op == "remove":
                        new, sel2 = review.remove(photos, sel), max(min(sel, len(photos) - 2), 0)
                    else:
                        new, sel2 = review.toggle_main(photos), sel
                    review.save(output, pid, fields_of(*fields), new)
                    msg = "Saved photo order."
                except review.ReviewError as e:
                    new, sel2, msg = photos, sel, str(e)
                choices = [str(k) for k in range(2, len(new) + 1)]
                return (
                    new,
                    gr.update(value=_gallery(new), selected_index=sel2),
                    gr.update(choices=choices, value=[]),
                    sel2,
                    msg,
                )

            return handler

        def regenerate(pid, photos, *fields):
            from lister.gemini import GeminiCaller

            if not pid:
                return [gr.update()] * 6 + ["Nothing to regenerate."]
            with connect() as con:
                try:
                    review.save(output, pid, fields_of(*fields), photos)
                    caller = GeminiCaller(cfg, con)
                    new = review.regenerate(con, output, pid, cfg, caller, photos)
                except (review.ReviewError, RuntimeError) as e:
                    return [gr.update()] * 6 + [f"**{e}**"]
            return [
                new["title_ja"],
                _counter(new["title_ja"]),
                new["description_ja"],
                new["category_path_ja"],
                new["condition"],
                str(new["price_jpy"]),
                f"Regenerated {pid} (1 Gemini call).",
            ]

        def confirmed(action):
            """Two clicks: the first arms the button, the second does it."""

            def handler(pid, photos, confirm, split_sel, *fields):
                if not pid:
                    return render(None)
                key = f"{action}:{pid}"
                if confirm != key:
                    out = render(pid)
                    # keep unsaved typing and the split ticks while asking
                    for comp, val in zip(field_inputs, fields, strict=True):
                        out[view.index(comp)] = val
                    out[view.index(split_pick)] = gr.update(value=split_sel)
                    out[view.index(confirm_s)] = key
                    btn = {"merge": merge_b, "split": split_b, "delete": delete_b}[action]
                    out[view.index(btn)] = gr.update(value=f"{CONFIRM[action]}: click again")
                    out[view.index(status_md)] = f"Click **{CONFIRM[action]}** again to confirm."
                    return out
                keep(pid, photos, *fields)
                with connect() as con:
                    try:
                        if action == "delete":
                            review.delete_product(con, pid)
                            return render(review.next_id(con, pid), f"Deleted {pid}.")
                        if action == "merge":
                            prev, note = review.merge_into_previous(con, output, pid)
                            return render(prev, f"Merged {pid} into {prev}. {note}")
                        new_id = review.split(con, output, pid, [int(s) for s in split_sel or []])
                        return render(
                            pid,
                            f"Moved photos to new product {new_id}; "
                            "the next `lister prepare` cleans and describes it.",
                        )
                    except review.ReviewError as e:
                        return render(pid, f"**{e}**")

            return handler

        # ---- events ----
        app.load(first_view, None, view)
        picker.input(pick, [picker, pid_s, photos_s, *field_inputs], view)
        # .input for each keystroke; .change also catches paste, IME composition and updates
        title.input(_counter, title, title_count, trigger_mode="always_last")
        title.change(_counter, title, title_count, trigger_mode="always_last")
        gallery.select(select_photo, None, [sel_s, status_md])
        photo_out = [photos_s, gallery, split_pick, sel_s, status_md]
        for btn, op in (
            (left_b, "left"),
            (right_b, "right"),
            (remove_b, "remove"),
            (toggle_b, "toggle"),
        ):
            btn.click(photo_op(op), [pid_s, photos_s, sel_s, *field_inputs], photo_out)
        approve_b.click(approve, [pid_s, photos_s, *field_inputs], view)
        skip_b.click(skip, [pid_s, photos_s, *field_inputs], view)
        regen_b.click(
            regenerate,
            [pid_s, photos_s, *field_inputs],
            [title, title_count, desc, category, condition, price, status_md],
        )
        for btn, action in ((merge_b, "merge"), (split_b, "split"), (delete_b, "delete")):
            btn.click(
                confirmed(action), [pid_s, photos_s, confirm_s, split_pick, *field_inputs], view
            )

        # ---- posting ----
        def post_note(extra: str = ""):
            with connect() as con:
                c = review.counters(con)
                done, cap = post.fills_today(con), post.daily_cap(cfg)
                busy = post.filling_product(con)
            line = f"Fills today {done}/{cap}" + (f" · filling **{busy}**" if busy else "")
            note = f"{extra}\n\n{line}" if extra else line
            return note, _counters_md(c)

        def do_login():
            try:
                return post_note(post.open_login(session))
            except Exception as e:  # noqa: BLE001 - e.g. RefusedHere on Windows, no Chrome
                return post_note(f"**{e}**")

        def do_fill():
            with connect() as con:
                res = post.fill_next(con, cfg, session)
            if res.ok:
                msg = f"**{res.message}**"
            else:
                msg = f"**Not filled:** {res.message}"
            return post_note(msg)

        def do_mark(url, pid):
            with connect() as con:
                target = post.filling_product(con)
                if target is None and pid:
                    row = con.execute("select status from products where id=?", (pid,)).fetchone()
                    target = pid if row and row[0] == "approved" else None
                if target is None:
                    return post_note("**Nothing to mark:** no product is being filled.")
                try:
                    dst = post.mark_posted(con, cfg, target, (url or "").strip() or None)
                except review.ReviewError as e:
                    return post_note(f"**{e}**")
            return post_note(f"Marked {target} posted; folder moved to {dst}.")

        def do_cancel():
            with connect() as con:
                return post_note(post.cancel_fill(con))

        def tick():
            with connect() as con:
                if post.filling_product(con) is None:
                    # keep the counters live while prepare adds products in the background
                    return gr.update(), _counters_md(review.counters(con))
                try:
                    done = post.check_done(con, cfg, session)
                except Exception as e:  # noqa: BLE001 - keep the page alive
                    return post_note(f"**Could not file the posted product:** {e}")
            return post_note(done) if done else (gr.update(), gr.update())

        post_out = [post_md, counters_md]
        app.load(lambda: post_note(), None, post_out)
        login_b.click(do_login, None, post_out)
        fill_b.click(do_fill, None, post_out)
        mark_b.click(do_mark, [url_box, pid_s], post_out)
        cancel_b.click(do_cancel, None, post_out)
        post_timer.tick(tick, None, post_out, concurrency_id="post-timer", show_progress="hidden")
    return app


def launch(
    cfg: dict[str, Any],
    db_path: Path,
    open_browser: bool = True,
    port: int = PORT,
    block: bool = True,
    site=None,
    session=None,
    open_with: Callable[[str], Any] | None = None,
):
    """Serve the review page on 127.0.0.1 only. Returns the app when `block` is False.

    `open_with(url)` is called once the server is up (e.g. open_in_chrome)."""
    app = build_app(cfg, db_path, site=site, session=session)
    app.queue(default_concurrency_limit=1)  # one change at a time: no racing edits
    app.launch(
        server_name=HOST,
        server_port=port,
        share=False,
        inbrowser=open_browser,
        allowed_paths=[str(cfg["paths"]["output"])],
        ssr_mode=False,
        head=SHORTCUTS_JS,
        css=CSS,
        prevent_thread_lock=True,
        quiet=True,  # no "set share=True for a public link" hint: this page stays local
    )
    if open_with is not None:
        open_with(url_for(port))
    if block:
        app.block_thread()
    return app


def url_for(port: int = PORT) -> str:
    return f"http://{HOST}:{port}/"


def is_serving(port: int = PORT) -> bool:
    """Is something already listening on 127.0.0.1:<port> (e.g. a review page from earlier)?"""
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((HOST, port)) == 0


def open_in_chrome(url: str) -> str:
    """Open `url` in the owner's normal Google Chrome (not the posting profile).
    Falls back to the default browser. Returns which one was used."""
    from lister.doctor import find_chrome

    try:
        if platform_info.IS_MACOS:
            r = subprocess.run(["open", "-a", "Google Chrome", url], capture_output=True)
            if r.returncode == 0:
                return "Google Chrome"
        else:
            chrome = find_chrome()
            if chrome:
                subprocess.Popen([str(chrome), url])
                return "Google Chrome"
    except OSError:
        pass
    webbrowser.open(url)
    return "default browser (Google Chrome not found)"
