# Mercari Lister

## Goal

Turn a folder of product photos into a local queue of ready Mercari Japan
listings, then fill the Mercari sell form one item at a time in Chrome so the
owner can review it and press the post button (出品する) themselves.

Stages: **prepare** (group photos -> clean images -> Gemini writes listing and
researches price -> SQLite queue), **review** (Gradio page on 127.0.0.1),
**post** (Selenium fills one form; a human presses 出品する).

## Two computers

Developed on a Windows 11 laptop; runs in production on a 2017 Intel iMac
(macOS 13.7 Ventura, x86_64, 8 GB RAM). All code must work on both:

- Use `pathlib` for every path; no hard-coded slashes or drive letters.
- Machine-specific settings (folders, daily caps, Chrome profile path) go in
  `config.local.yaml`, which is git-ignored. `config.example.yaml` is committed.
- The Gemini key is read with `keyring` (service `mercari-lister-gemini`,
  username = OS user): Windows Credential Manager / macOS Keychain.
  `lister set-key` stores it. Never write the key to a file.
- `pyproject.toml` sets `[tool.uv] required-environments` for Windows x86_64
  and macOS x86_64, so `uv.lock` only picks versions with Intel Mac wheels.
  `uv.lock` is committed.
- `.gitattributes` keeps LF endings for `.py`, `.sh`, `.command`; `.gitignore`
  covers `data/`, `logs/`, `config.local.yaml`, `.venv/`.
- macOS-only parts (launchd schedule, Keychain setup) must skip cleanly on
  Windows with a clear message: use `lister.platform_info.require_macos()`.
  `lister launcher` writes `Mercari Lister.command` on macOS and
  `Mercari Lister.bat` on Windows (Desktop; runs `lister start` = review page in
  Chrome first, then prepare in the same window; prepare errors never take the page down;
  db uses WAL + 30 s busy timeout for this).
- `scripts/update_imac.sh` runs `git pull`, `uv sync`, `uv run lister doctor`.
- `tests/fixtures/fake_sell.html` is a fake Mercari sell page so the Phase 6
  form filler can be tested on Windows. **Never open the real Mercari site from
  the Windows laptop** (it may be outside Japan; Mercari flags that).

## Machine limits (important)

- Production: 2017 Intel iMac, macOS 13.7 Ventura, 8 GB RAM, no GPU.
- No Ollama, no Playwright, no PyTorch (none support that Mac now).
- Only use packages that have macOS x86_64 wheels for Python 3.12.
- Keep memory use low: process one product at a time.

### Pinned for the Intel Mac

`required-environments` only forces wheels for packages that have no sdist.
Packages that do ship an sdist would silently compile on the iMac, so these
are pinned to the last release with macOS x86_64 (<= macOS 13) wheels:

| Package | Pin | Why |
|---|---|---|
| onnxruntime | ==1.23.2 | newer releases are Apple Silicon only on macOS |
| rembg | ==2.0.89 | verified to run a real background removal on onnxruntime 1.23.2 |
| numba / llvmlite | ==0.62.1 / ==0.45.1 | via rembg -> pymatting; newer are arm64 only |
| cryptography | <=48.0.1 | newer are arm64 only on macOS |

numba 0.62 caps numpy at 2.3.x. Before adding a dependency, run `uv lock` and
check every new binary package has a `macosx_*_x86_64` (or universal2) wheel
for cp312 with a macOS version <= 13.

## Rules

- AI: Google Gemini via the `google-genai` library. Model name in config.
  Read the API key with `keyring`. Never print, log or write the key anywhere.
- Never modify original photos. Never store Mercari passwords.
- Never fetch or scrape Mercari pages in the prepare stage.
- Listings in Japanese. Title max 40 characters. Fixed price in yen,
  300 to 9,999,999 (no auctions). Max 20 photos.
- State in SQLite at `data/app.db`, logs in `logs/`, folder paths in
  `config.local.yaml` (inbox, output, posted under `MercariPhotos` in the
  user's home folder).
- Code never presses 出品する, never saves drafts on Mercari, fills only one
  form at a time, respects the daily fill cap, and adds no tricks to hide
  automation.

## Layout

- `src/lister/cli.py`: typer app (`lister ...`)
- `src/lister/config.py`: config loading, project paths
- `src/lister/keystore.py`: Gemini key in the OS keyring
- `src/lister/doctor.py`: `lister doctor` checks (Python, config, package imports, key,
  Gemini ping, Chrome, disk, RAM, photo folders, data/app.db + logs/)
- `src/lister/platform_info.py`: OS helpers, `require_macos()`
- `src/lister/db.py`: SQLite schema (products, photos, embeddings cache, gemini_calls)
- `src/lister/gemini.py`: Gemini client (timeout, rpm pacing, per-day cap counted from
  midnight Pacific like Google's quota, per-minute 429 waits for retryDelay, per-day 429 ->
  fallback model -> DailyLimitReached, retry on 5xx, call log)
- `src/lister/group.py`: `lister group` (subfolders > NEXT separator card > time gap > CLIP,
  Gemini only for borderline CLIP scores); copies originals to output/<id>/originals/
- `src/lister/images.py`: `lister clean` (main photo = sharpness + fill score; every photo
  gentle fix + crop_align: square crop centred on the product, real background kept, no
  white bars; rembg on white only if `images.remove_background: true`, otherwise rembg is
  never loaded; photos/01.jpg.., 01_original.jpg = full photo 1 for the review toggle;
  status grouped -> cleaned / clean_failed; `--refresh` re-renders photos in place)
- `src/lister/describe.py`: `lister describe` (research cached in output/<id>/research.json,
  listing.json; status cleaned -> ready_for_review / describe_failed)
- `src/lister/prepare.py`: `lister prepare` = group -> clean -> describe. Resumes from the
  statuses; failed products retried up to `prepare.max_attempts` (`products.attempts`);
  stops cleanly on DailyLimitReached; logs to logs/prepare-YYYYMMDD.log; lock in data/
- `src/lister/schedule.py`: `lister schedule on|off|status` (launchd LaunchAgent, 02:00,
  runs .venv python -m lister.cli prepare; macOS only)
- `src/lister/review.py`: review logic, no Gradio (counters, queue, validate, save/approve,
  photo order, cleaned/original photo 1, regenerate with cached research = 1 call,
  merge into previous, split into a new `grouped` product, delete). listing.json is the
  hand-off to Phase 6: `photos` is the final order. Statuses added: approved, deleted,
  merged (rows are kept so prepare never re-imports those photos)
- `src/lister/review_ui.py`: `lister review` Gradio page. Binds 127.0.0.1:7860 only, never
  shared, analytics off, no gallery share button. Ctrl/⌘+Enter approve, Ctrl/⌘+→ skip.
  No `from __future__ import annotations` there (Gradio reads gr.SelectData at runtime)
- `src/lister/post.py`: `lister post` + the review page's Post section. Fills ONE approved
  product (oldest first) in a visible Chrome with its own profile (paths.chrome_profile):
  photos in order, category, condition, title, description, shipping from config, price, with
  fixed pauses; scrolls 出品する into view and never clicks it. Status `filling` until the
  item page / complete page is seen (or Mark posted), then `posted` + posted_at + item_url and
  output/<id> moves to posted/<id>. Cap min(posting.daily_fill_cap, 10) fills/day (`fills`
  table). Missing element -> stop + screenshot in logs/, product back to approved. Refuses to
  open mercari.com on Windows. No automation-hiding flags. Login by hand only.
- `src/lister/mercari_selectors.py`: every Mercari page selector (UNVERIFIED until checked
  with `lister post --snapshot` on the iMac). Tests use tests/fake_site.py + fake_sell.html.
- `src/lister/launcher.py`: `lister launcher` (Desktop .command / .bat with the project and
  uv folders written in; Windows Desktop read from the registry for OneDrive)
- `src/lister/benchmark.py`: `lister benchmark` (temp db; one real Gemini call)

Models are cached in `data/models` (fastembed CLIP) and `~/.rembg` (rembg, only if on).

## Commands

```
uv sync                 # install
uv run lister doctor    # check this machine
uv run lister set-key   # store the Gemini key
uv run lister prepare   # group -> clean -> describe the whole inbox (safe to rerun)
uv run lister schedule on   # iMac: run prepare every night at 02:00
uv run lister review    # review page on http://127.0.0.1:7860
uv run lister start     # open the review page, then prepare new photos (the icon runs this)
uv run lister launcher  # Desktop icon that opens the review page in Chrome
uv run lister post --login     # iMac, once: log in to Mercari by hand in Chrome
uv run lister post --snapshot  # iMac: save the sell page HTML to logs/ to fix selectors
uv run lister post             # fill the next approved product; you press 出品する
uv run pytest           # tests
uv run ruff check . && uv run ruff format .
```

## Open questions (placeholders in config.example.yaml)

- Product types sold (`product_types`).
- Shipping defaults: who pays, method, days to ship, ship-from prefecture.
