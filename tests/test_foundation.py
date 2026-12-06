import importlib
from html.parser import HTMLParser
from pathlib import Path

import keyring
import pytest
from keyring.backend import KeyringBackend
from typer.testing import CliRunner

from lister import doctor, keystore
from lister.cli import app
from lister.config import EXAMPLE_CONFIG, PROJECT_ROOT, load_config
from lister.platform_info import IS_MACOS, MacOnlyFeature, require_macos

FIXTURES = Path(__file__).parent / "fixtures"


class MemoryKeyring(KeyringBackend):
    priority = 1

    def __init__(self):
        self.store = {}

    def get_password(self, service, username):
        return self.store.get((service, username))

    def set_password(self, service, username, password):
        self.store[(service, username)] = password

    def delete_password(self, service, username):
        self.store.pop((service, username), None)


@pytest.fixture
def mem_keyring():
    old = keyring.get_keyring()
    kr = MemoryKeyring()
    keyring.set_keyring(kr)
    yield kr
    keyring.set_keyring(old)


@pytest.mark.parametrize("mod", [m for m, _ in doctor.REQUIRED_IMPORTS])
def test_dependency_imports(mod):
    importlib.import_module(mod)


def test_example_config_loads_and_expands_paths():
    cfg = load_config(EXAMPLE_CONFIG)
    assert cfg["paths"]["inbox"] == Path.home() / "MercariPhotos" / "inbox"
    assert cfg["paths"]["chrome_profile"] == PROJECT_ROOT / "data" / "chrome-profile"
    assert cfg["listing"]["title_max_chars"] == 40
    assert cfg["prices"]["minimum_jpy"] == 300
    assert cfg["posting"]["hard_max_fills_per_day"] <= 10


def test_keystore_roundtrip(mem_keyring):
    assert keystore.get_gemini_key() is None
    keystore.set_gemini_key("  test-key  ")
    assert keystore.get_gemini_key() == "test-key"
    with pytest.raises(ValueError):
        keystore.set_gemini_key("   ")


def test_key_never_shown_by_doctor(mem_keyring):
    keystore.set_gemini_key("SECRET-123")
    check = doctor.check_key()
    assert check.status == doctor.PASS
    assert "SECRET-123" not in check.detail
    cfg = load_config(EXAMPLE_CONFIG)
    ping = doctor.check_gemini(cfg, call=lambda key, model: "OK")
    assert ping.status == doctor.PASS and "SECRET-123" not in ping.detail


def test_gemini_check_skips_without_key(mem_keyring):
    cfg = load_config(EXAMPLE_CONFIG)
    assert doctor.check_gemini(cfg).status == doctor.SKIP


def test_set_key_cli(mem_keyring, monkeypatch):
    monkeypatch.setattr("lister.cli.getpass.getpass", lambda prompt="": "abc")
    result = CliRunner().invoke(app, ["set-key"])
    assert result.exit_code == 0
    assert keystore.get_gemini_key() == "abc"
    assert "abc" not in result.output


def test_doctor_cli_runs(mem_keyring):
    result = CliRunner().invoke(app, ["doctor"])
    assert "Python" in result.output and "Gemini key" in result.output
    assert result.exit_code == 1  # no key stored in the test keyring


def test_require_macos():
    if IS_MACOS:
        require_macos("launchd schedule")
    else:
        with pytest.raises(MacOnlyFeature, match="only works on the iMac"):
            require_macos("launchd schedule")


def test_fake_sell_page_has_form_fields():
    ids = set()

    class P(HTMLParser):
        def handle_starttag(self, tag, attrs):
            d = dict(attrs)
            if "id" in d:
                ids.add(d["id"])

    P().feed((FIXTURES / "fake_sell.html").read_text(encoding="utf-8"))
    for needed in [
        "photo-input",
        "category",
        "condition",
        "title",
        "description",
        "shipping-payer",
        "shipping-method",
        "ship-from",
        "days-to-ship",
        "price",
        "submit-button",
    ]:
        assert needed in ids


def test_state_check_creates_db_and_logs(tmp_path):
    check = doctor.check_state(tmp_path / "data" / "app.db", tmp_path / "logs")
    assert check.status == doctor.PASS
    assert (tmp_path / "data" / "app.db").exists()
    assert (tmp_path / "logs").is_dir()
