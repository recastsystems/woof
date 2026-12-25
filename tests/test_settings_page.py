"""docs/public/SETTINGS.md has every run-file setting, with a sentence or the page that explains it."""
from pathlib import Path

from woof import settings_page as page

ROOT = Path(__file__).resolve().parents[1]


def test_every_setting_has_a_sentence_or_a_page():
    missing = page.undocumented()
    assert not missing, ("write one sentence each in woof/settings_page.py SENTENCES, then run "
                         f"python -m woof.settings_page --page docs/public/SETTINGS.md: {missing}")


def test_the_sentences_name_settings_that_exist():
    names = {name for name, _ in page.settings()}
    assert not set(page.SENTENCES) - names
    assert all(text.endswith(".") and len(text) < 260 for text in page.SENTENCES.values())


def test_the_page_has_every_setting_with_its_default():
    """A link may lead to any page that names the setting, so an edit of another page does not stale this one."""
    run = "run: python -m woof.settings_page --page docs/public/SETTINGS.md"

    def rows(text):
        cells = [line.strip("|\n").split(" | ", 2) for line in text.splitlines() if line.startswith("| `")]
        return {name.strip(" `"): (default, what.strip()) for name, default, what in cells}

    written = rows((ROOT / "docs/public/SETTINGS.md").read_text(encoding="utf-8"))
    code, read = rows(page.settings_page()), page.pages()
    assert list(written) == list(code), run
    for name, (default, what) in code.items():
        assert written[name][0] == default, (name, run)
        if name in page.SENTENCES:
            assert written[name][1] == what, (name, run)
        else:
            link = written[name][1].rsplit("(", 1)[-1].rstrip(")")
            assert name in read[link], (name, link, run)


def test_a_new_setting_without_a_sentence_is_named(monkeypatch):
    rows = page.settings()
    monkeypatch.setattr(page, "settings", lambda: rows + [("a_setting_nobody_wrote_about", 0)])
    assert page.undocumented() == ["a_setting_nobody_wrote_about"]


def test_a_strict_mode_setting_shows_its_own_default():
    """Breakage: every setting whose default the strict mode moves was shown as true, solar_generation's word too."""

    from woof.settings_page import settings_page

    row = next(line for line in settings_page().splitlines() if line.startswith("| `solar_generation` |"))
    assert '| "almanac" |' in row      # the plain run's, whichever arithmetic this process holds
