"""The fake sell page (tests/fixtures/fake_sell.html) described as a mercari_selectors.Site."""

from pathlib import Path

from lister.mercari_selectors import Field, Site

FIXTURE = Path(__file__).parent / "fixtures" / "fake_sell.html"


def _picker(name: str) -> str:
    return f"//div[@id='{name}-picker']//button[normalize-space()={{text}}]"


FAKE = Site(
    name="fake",
    home_url=FIXTURE.as_uri(),
    sell_url=FIXTURE.as_uri(),
    login_url_patterns=(r"#signin",),
    success_url_patterns=(r"#complete$",),
    item_link_css="#item-link",
    submit_css="#submit-button",
    fields={
        "photos": Field("files", "#photo-input", check_css="#photo-list img"),
        "category": Field("choose", "#category", option_xpath=_picker("category")),
        "condition": Field("select", "#condition"),
        "title": Field("text", "#title"),
        "description": Field("text", "#description"),
        "shipping_payer": Field("select", "#shipping-payer"),
        "shipping_method": Field("choose", "#shipping-method", option_xpath=_picker("shipping")),
        "ship_from": Field("select", "#ship-from"),
        "days_to_ship": Field("select", "#days-to-ship"),
        "price": Field("text", "#price"),
    },
)

SHIPPING = {
    "who_pays": "送料込み(出品者負担)",
    "method": "らくらくメルカリ便 > ネコポス",
    "days_to_ship": "1~2日で発送",
    "ship_from_prefecture": "東京都",
}
