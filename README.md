# Mercari Lister

Turns a folder of product photos into ready Mercari Japan listings, then fills the sell
form one product at a time in Chrome. **You** check each form and press 出品する; the program
never does.

1. **Prepare** (automatic, every night on the iMac): group photos into products, crop
   each photo to the product and centre it (the real background is kept), let Gemini
   research the price and write the listing.
2. **Review** (the page you open from the Desktop): fix and approve each listing.
3. **Post**: "Fill next" fills the Mercari form in Chrome; you check it and press 出品する.

Developed on a Windows laptop, used on a 2017 Intel iMac (macOS 13 Ventura). `CLAUDE.md` has
the rules the code follows.

## Setup (each computer)

1. Install [uv](https://docs.astral.sh/uv/) and Google Chrome.
2. Get the code and install:
   ```
   git clone https://github.com/Prattoy-Adda/mercari-lister.git
   cd mercari-lister
   uv sync
   ```
3. Make your settings file and edit it:
   ```
   cp config.example.yaml config.local.yaml
   ```
   - `paths`: the photo folders (default `~/MercariPhotos/inbox`, `output`, `posted`).
   - `shipping`: who pays, method, days to ship, ship-from prefecture. Needed before posting.
     A method with a size is written as `らくらくメルカリ便 > ネコポス`.
   - `posting.daily_fill_cap`: start at 5. The program never allows more than 10 a day.
   - `config.local.yaml` stays on this computer (it is not in git).
4. Store the Gemini API key (kept in Windows Credential Manager / the macOS Keychain, never
   in a file):
   ```
   uv run lister set-key
   ```
5. Check the computer. Every line should say PASS (WARN is OK for the photo folders on the
   first run):
   ```
   uv run lister doctor
   ```
6. Put the **Mercari Lister** icon on the Desktop:
   ```
   uv run lister launcher
   ```
   On the Mac the first time: right-click the icon > Open (macOS asks once).
   From then on, **double-clicking the icon is all you need**: the review page opens in
   Chrome straight away, and any new photos in the inbox are prepared in the icon's window
   while you work (new products appear on the page as they finish).

### iMac only

```
uv run lister schedule on      # prepare runs every night at 02:00
uv run lister post --login     # Chrome opens Mercari: log in by hand, then press Enter
uv run lister post --snapshot  # saves the sell page to logs/ (fills nothing)
```

- If the iMac sleeps at night, let it wake for the job:
  `sudo pmset repeat wakeorpoweron MTWRFSU 01:55:00`
- The program never types or stores your Mercari password. Posting uses its own Chrome
  profile in `data/chrome-profile`.
- **Before the first real "Fill next"**: the page selectors in
  `src/lister/mercari_selectors.py` were written without seeing the real Mercari page and
  are marked UNVERIFIED. Use the `--snapshot` HTML in `logs/` to fix them (or send it for
  fixing). Until then a fill will most likely stop at some field with a screenshot.
- The Windows laptop never opens Mercari (the program refuses to).

## Daily use

1. **Photos**: drop them into `~/MercariPhotos/inbox`. Either one subfolder per product, or
   all in one folder with a sheet of paper saying **NEXT** photographed between products.
   Originals are never changed.
2. **Prepare** runs by itself at 02:00. To run it now: `uv run lister prepare`. The Gemini
   free tier allows about 20 requests a day (2 per product), so a big batch takes several
   nights; it stops cleanly and continues the next night.
3. **Review**: double-click **Mercari Lister** on the Desktop. The review page opens in
   Chrome; meanwhile the icon's window prepares any new photos (on the iMac most are already
   done overnight) and the counters at the top go up as products become ready.
   - Fix the title (40 characters max; the counter turns red over), description,
     category, condition and price. Reorder or remove photos, or switch photo 1 between
     the cropped version and the full photo.
   - **Approve** (Ctrl/⌘+Enter), **Skip** (Ctrl/⌘+→), **Regenerate text** (1 Gemini call),
     **Merge with previous**, **Split into new product**, **Delete**.
   - Copy buttons next to each field are there for posting by hand.
4. **Post**: click **Fill next**. Chrome fills the form for the oldest approved product and
   stops. Check it and press **出品する** yourself. When the item page appears, the product is
   marked posted and its folder moves to `~/MercariPhotos/posted`. If that is missed, use
   **Mark posted**; to give up on a form, **Cancel fill**.
   - One form at a time, at most `daily_fill_cap` fills a day.
   - If a fill stops ("Stopped at …"), the screenshot is in `logs/`.

Close the launcher's window (or press Ctrl+C in it) to stop the review page.

### Photo style

Photos keep their real background: each one is cropped around the product, centred in a
square (1080×1080) and given a gentle brightness / white-balance fix. In
`config.local.yaml`:

- `images.crop_margin` (default 0.12): space left around the product.
- `images.remove_background: true` puts the main photo on white instead (slower; uses
  rembg).

After changing these, `uv run lister clean --refresh` redoes the photos of products not
yet posted, without touching their text, order or status (no Gemini calls).

## Update the iMac

After new code is pushed:

```
cd ~/mercari-lister && ./scripts/update_imac.sh
```

It runs `git pull`, `uv sync` and `uv run lister doctor`. Run `uv run lister launcher` again
only if the project folder moved.

## Troubleshooting

- **doctor shows FAIL**: the detail column says what is missing (key, Chrome, disk, RAM…).
- **"Gemini daily limit reached"**: normal on the free tier; the next run continues. The
  day resets at midnight Pacific time (16:00/17:00 in Japan).
- **A fill "Stopped at <field>"**: Mercari's page differs from `mercari_selectors.py`.
  Look at the screenshot in `logs/`, run `uv run lister post --snapshot` and fix that
  field's selector. A wrong category name (it must match Mercari's own labels, level by
  level) also stops there: correct it on the review page.
- **The review page is already running**: double-clicking the icon again just opens it.
- **Logs**: `logs/prepare-YYYYMMDD.log`, `logs/launchd-prepare.log`, `logs/post-*.png`.

## Development

```
uv run pytest
uv run ruff check . && uv run ruff format .
```

Tests use a fake Gemini client, synthetic photos, fake background removal and the local fake sell page
`tests/fixtures/fake_sell.html` (headless Chrome). They never call Gemini or open Mercari.
