"""Everything `lister post` knows about the Mercari sell page, in one place.

!!! UNVERIFIED !!!
The selectors in MERCARI below are best guesses written without access to the real page
(it must never be opened from the Windows laptop). Expect the first real run on the iMac to
stop at some field with a screenshot in logs/. To fix them:

    uv run lister post --login      # once: log in by hand in the Chrome window
    uv run lister post --snapshot   # saves logs/sell-page-*.html and .png, fills nothing

then open the saved HTML, find each field and update its selector here. Nothing else in the
code needs to change when Mercari changes its page.

Field kinds:
  text    an <input>/<textarea>: cleared, typed, then read back and compared
  select  a native <select>: option chosen by its visible text
  choose  click `css` (the opener), then click the option whose text is exactly each part of
          the value, split on " > " (category path; shipping method > size). `option_xpath`
          has a {text} placeholder that becomes an XPath string literal. `check_css` (default:
          the opener) must afterwards show the last part.
  files   an <input type=file>: all photo paths at once (or one by one with each=True), then
          wait until `check_css` matches as many elements as photos were sent
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Field:
    kind: str  # text | select | choose | files
    css: str
    option_xpath: str = ""
    check_css: str = ""
    each: bool = False


@dataclass(frozen=True)
class Site:
    name: str
    home_url: str
    sell_url: str
    login_url_patterns: tuple[str, ...]  # regex on the URL: we were sent to log in
    success_url_patterns: tuple[str, ...]  # regex on the URL: listing done / item page
    item_link_css: str  # on the done page: link to the new item (optional)
    submit_css: str  # the 出品する button: ONLY scrolled into view, never clicked
    fields: dict[str, Field] = field(default_factory=dict)  # filled in this order


# Values come from: photos, title, description, category, condition, price -> listing.json;
# shipping_* / ship_from / days_to_ship -> `shipping:` in config.local.yaml.
FIELD_ORDER = (
    "photos",
    "category",
    "condition",
    "title",
    "description",
    "shipping_payer",
    "shipping_method",
    "ship_from",
    "days_to_ship",
    "price",
)

_OPTION = "//*[self::button or self::a or self::li or self::label][normalize-space()={text}]"

MERCARI = Site(
    name="mercari",
    home_url="https://jp.mercari.com",
    sell_url="https://jp.mercari.com/sell/create",
    login_url_patterns=(r"login\.jp\.mercari\.com", r"/signin", r"/login"),
    success_url_patterns=(r"^https://jp\.mercari\.com/item/m\d+", r"/sell/complete"),
    item_link_css='a[href*="/item/m"]',
    submit_css='button[type="submit"]',  # UNVERIFIED
    fields={
        # UNVERIFIED: every selector below is a guess. Fix from `lister post --snapshot`.
        "photos": Field("files", 'input[type="file"]', check_css='[data-testid="image-list"] img'),
        "category": Field(
            "choose",
            '[data-testid="category-link"]',
            option_xpath=_OPTION,
            check_css='[data-testid="category-link"]',
        ),
        "condition": Field(
            "choose",
            '[data-testid="item-condition"]',
            option_xpath=_OPTION,
            check_css='[data-testid="item-condition"]',
        ),
        "title": Field("text", 'input[name="name"]'),
        "description": Field("text", 'textarea[name="description"]'),
        "shipping_payer": Field("select", 'select[name="shippingPayer"]'),
        "shipping_method": Field(
            "choose",
            '[data-testid="shipping-method-link"]',
            option_xpath=_OPTION,
            check_css='[data-testid="shipping-method-link"]',
        ),
        "ship_from": Field("select", 'select[name="shippingFromArea"]'),
        "days_to_ship": Field("select", 'select[name="shippingDuration"]'),
        "price": Field("text", 'input[name="price"]'),
    },
)
