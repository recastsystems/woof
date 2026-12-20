"""Browser prerequisites for page tests using a local server."""

import pytest


def browser_api():
    try:
        from playwright import sync_api
    except ModuleNotFoundError as exc:
        if exc.name != "playwright":
            raise
        pytest.skip("Playwright is not installed, so the page cannot run in a browser")
    return sync_api


def launch_chromium(playwright, channels=("chrome", "msedge", None)):
    """Only a missing executable is a reason to try the next browser."""
    api = browser_api()
    for channel in channels:
        options = {"channel": channel} if channel else {}
        try:
            return playwright.chromium.launch(headless=True, **options)
        except api.Error as exc:
            message = str(exc).split("\n", 1)[0]
            if ("Executable doesn't exist at " in message or
                    ("Chromium distribution " in message and " is not found at " in message)):
                continue
            raise
    pytest.skip("no headless Chromium, Chrome or Edge on this machine")
