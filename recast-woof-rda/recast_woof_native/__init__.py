"""Prebuilt native programs for woof, read by ``woof.native_package``."""

from pathlib import Path


def bridges_path():
    """The directory of this platform's programs; it may not exist."""

    return Path(__file__).resolve().parent / "bridges"
