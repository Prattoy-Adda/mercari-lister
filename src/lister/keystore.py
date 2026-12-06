"""Gemini API key storage through the OS keyring.

Windows: Credential Manager. macOS: Keychain. The key is never printed,
logged or written to any file by this project.
"""

from __future__ import annotations

import getpass

import keyring
from keyring.errors import KeyringError

SERVICE = "mercari-lister-gemini"


def _username() -> str:
    return getpass.getuser()


def get_gemini_key() -> str | None:
    """Return the stored key, or None if there is none (or the keyring fails)."""
    try:
        return keyring.get_password(SERVICE, _username())
    except KeyringError:
        return None


def set_gemini_key(value: str) -> None:
    value = value.strip()
    if not value:
        raise ValueError("Empty key; nothing stored.")
    keyring.set_password(SERVICE, _username(), value)


def keyring_backend_name() -> str:
    backend = keyring.get_keyring()
    return f"{type(backend).__module__}.{type(backend).__name__}"
