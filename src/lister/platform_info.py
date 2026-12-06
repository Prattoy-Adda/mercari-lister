"""Small helpers for the two machines this runs on (Windows dev laptop, Intel iMac)."""

from __future__ import annotations

import sys

IS_MACOS = sys.platform == "darwin"
IS_WINDOWS = sys.platform == "win32"


class MacOnlyFeature(RuntimeError):
    """Raised when a macOS-only feature is used on another OS."""


def require_macos(feature: str) -> None:
    """Stop cleanly, with a clear message, when a macOS-only feature runs elsewhere.

    Used by the launchd schedule, the .command launcher and similar iMac-only parts.
    """
    if not IS_MACOS:
        raise MacOnlyFeature(
            f"{feature} only works on the iMac (macOS). Skipped on {sys.platform}."
        )
