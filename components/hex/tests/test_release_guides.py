"""Validate links, image targets and every shell example in the 0.7 release guides."""

import argparse
from importlib.metadata import distribution
from pathlib import Path
import re
import shlex
import tomllib
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / name for name in (
    "README.md", "docs/gfs-v17.md", "docs/gfs-v17-sensitivity.md",
    "docs/differentiable/hrrrv5-reference.md", "docs/kernel-packs.md",
)]
if (ROOT.parent / "tree" / "pyproject.toml").is_file():
    PAGES.append(ROOT.parent / "README.md")

#: Every page that ships: the package README and every page under docs/ (the engine patches are not pages).
#: THE BREAKAGE (0.7.13 docs): the test read the README and four guides of 113 pages, so about 20 pointers in the manual
#: and the gradient guides to README sections that had moved elsewhere ("README, *What is proven*", "*Limitations*",
#: "*The import namespace*", "*Running an MPAS physics suite*", "*The differentiable engine*") went unnoticed.
ALL_PAGES = [ROOT / "README.md", *sorted(path for path in (ROOT / "docs").rglob("*.md")
                                         if "engine-patches" not in path.parts)]

LINK = re.compile(r"\]\(([^\s)]+)\)")
FENCE = re.compile(r"^[ ]{0,3}```([^\n]*)\n(.*?)^[ ]{0,3}```[ \t]*$", re.M | re.S)
ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")


def commands(page):
    for language, body in FENCE.findall(page.read_text(encoding="utf-8")):
        if language.strip() not in ("", "sh", "bash", "shell"):
            continue
        for line in body.replace("\\\n", " ").splitlines():
            words = shlex.split(line, comments=True)
            while words and ASSIGNMENT.match(words[0]):
                words.pop(0)
            if words:
                yield words


def target_for(page, url):
    parts = urlsplit(url)
    path = unquote(parts.path)
    if parts.netloc:
        # PyPI and its image proxy need absolute URLs. Validate our versioned
        # documentation and raw images using the matching files in this checkout.
        path = path.split("/tree/", 1)
        if (len(path) != 2 or parts.netloc not in ("github.com", "raw.githubusercontent.com")
                or not path[0].startswith("/recastsystems/gpuwm-hex/")):
            return None
        return ROOT / path[1], parts.fragment
    if parts.scheme:
        return None
    return (page.parent / path if path else page), parts.fragment


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(ROOT.parent).as_posix())
def test_links_images_and_fragments(page):
    for link in LINK.findall(page.read_text(encoding="utf-8")):
        target = target_for(page, link)
        if target is None:
            continue
        path, fragment = target
        assert path.exists(), (page, link)
        if fragment:
            headings = re.findall(r"^#{1,6}\s+(.+)$", path.read_text(encoding="utf-8"), re.M)
            slugs = [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings]
            assert unquote(fragment) in slugs, (page, link)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(ROOT.parent).as_posix())
def test_fenced_entry_points_and_arguments(page):
    from woof.hex.cli import build_parser, join_negative_coordinates
    from woof.hex.option_spellings import own_words

    for words in commands(page):
        if words[:2] == ["woof", "hex"]:
            argv = join_negative_coordinates(words[2:])
            parser = build_parser(argv[0])
            args = parser.parse_args(own_words(parser, argv))
            if argv[0] == "global":
                assert args.work_dir is not None, (page, "global requires --work-dir")
                forecast_help = build_parser("forecast")._subparsers._group_actions[0].choices["forecast"]
                for value in args.forecast_arg or ():
                    assert value.split("=", 1)[0] in forecast_help._option_string_actions, (page, value)
        elif words[:3] == ["python", "-m", "pip"]:
            package = tomllib.loads((ROOT.parent.parent / "pyproject.toml").read_text())["project"]
            extra = re.fullmatch(r"recast-woof\[([\w-]+)\]", words[4])
            assert words[3] == "install" and len(words) == 5 and extra, (page, words)
            assert extra[1] in package["optional-dependencies"]
        elif words[:3] == ["python3", "-m", "venv"] or words[:1] == ["."]:
            made = words[3:] if words[0] == "python3" else [words[1].removesuffix("/bin/activate")]
            assert len(made) == 1 and re.fullmatch(r"[\w-]+", made[0]), (page, words)
        elif words == ["woof", "fetch-geog"]:
            assert any(ep.group == "console_scripts" and ep.name == "woof"
                       for ep in distribution("recast-woof").entry_points)
        else:
            pytest.fail(f"{page}: unchecked fenced command {shlex.join(words)}")


def test_documented_maps_match_their_run_receipts():
    import hashlib
    import json

    images = ROOT / "docs/img/0.7"
    freezing = json.loads((images / "freezing-level.receipt.json").read_text())
    gradient = json.loads((images / "theta-sensitivity.receipt.json").read_text())
    start = json.loads((images / "hrrr-start-radar.receipt.json").read_text())
    expected = {
        "hrrr-start-radar.png": start["source_sha256"]["hrrr-start-radar.png"],
        "freezing-level-f001.png": freezing["source_sha256"]["hex121km_north-america_freezing_level_f001.png"],
        "theta-sensitivity.png": gradient["map_sha256"],
    }
    for name, digest in expected.items():
        assert hashlib.sha256((images / name).read_bytes()).hexdigest() == digest
    assert gradient["verdict"] == "AGREES TO FIRST ORDER" and gradient["exit"] == 0
    assert gradient["offered_fields"] == ["dJ_dtheta_m"] and len(gradient["withheld_fields"]) == 4


def _headings(path):
    """Heading texts of a page, without their marks or section numbers, and its bold paragraph leads."""
    text = path.read_text(encoding="utf-8")
    heads = [re.sub(r"^\d+(\.\d+)*\.?\s+", "", h.strip()) for h in re.findall(r"^#{1,6}\s+(.+)$", text, re.M)]
    leads = re.findall(r"^\*\*([^*]+)\*\*", text, re.M)
    return [" ".join(h.replace("`", "").split()).lower() for h in heads + leads]


#: A README section cited by name: README, *Name* / the README's *Name* / README section *Name* / README (*Name*) /
#: [README.md](path), "Name".
README_CITATION = re.compile(
    r"""((?:[\w.-]+/)*)README(?:\.md)?(?:\]\(([^)\s]+)\))?(?:'s)?(?:,|\s+section|\s+\()?\s*(?:\*([^*]+)\*|"([^"]+)")""")
FENCED = re.compile(r"^[ ]{0,3}```.*?^[ ]{0,3}```", re.M | re.S)


@pytest.mark.parametrize("page", ALL_PAGES, ids=lambda p: p.relative_to(ROOT.parent).as_posix())
def test_every_page_links_and_anchors(page):
    text = FENCED.sub("", page.read_text(encoding="utf-8"))
    for link in LINK.findall(text):
        target = target_for(page, link)
        if target is None:
            continue
        path, fragment = target
        assert path.exists(), (page, link)
        if fragment and path.suffix == ".md":
            headings = re.findall(r"^#{1,6}\s+(.+)$", path.read_text(encoding="utf-8"), re.M)
            slugs = [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings]
            assert unquote(fragment) in slugs, (page, link)


@pytest.mark.parametrize("page", ALL_PAGES, ids=lambda p: p.relative_to(ROOT.parent).as_posix())
def test_every_readme_section_a_page_cites_exists(page):
    text = FENCED.sub("", page.read_text(encoding="utf-8"))
    for match in README_CITATION.finditer(text):
        name = " ".join((match.group(3) or match.group(4)).replace("`", "").split()).lower().rstrip(".")
        if match.group(2):
            target = target_for(page, match.group(2))
            candidates = [target[0]] if target else []
        elif match.group(1):
            candidates = [ROOT / match.group(1) / "README.md", page.parent / match.group(1) / "README.md"]
        else:
            candidates = [ROOT / "README.md", page.parent / "README.md"]
        found = [h for path in candidates if path.is_file() and path.suffix == ".md" for h in _headings(path)]
        assert any(h.startswith(name) or name.startswith(h) for h in found if h), \
            (page.relative_to(ROOT).as_posix(), f"cites README section {name!r}, which no README it names has")


def _hex_commands(page):
    """Every ``woof hex SUBCOMMAND ...`` line of a page's shell blocks (a ``$ `` prompt is dropped)."""
    for language, body in FENCE.findall(page.read_text(encoding="utf-8")):
        if language.strip() not in ("", "sh", "bash", "shell", "console"):
            continue
        for line in body.replace("\\\n", " ").splitlines():
            line = line.strip().removeprefix("$ ")
            if not line.startswith("woof hex "):
                continue
            try:
                words = ["woof hex", *shlex.split(line, comments=True)[2:]]   # (WOOF) the program is two words
            except ValueError:
                continue
            if len(words) >= 2 and not words[1].startswith("-") and not words[1].endswith(":"):   # not output
                yield words


def _subparser(parser, word):
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction) and word in action.choices:
            return action.choices[word]
    return None


@pytest.mark.parametrize("page", ALL_PAGES, ids=lambda p: p.relative_to(ROOT.parent).as_posix())
def test_every_page_gpuwm_hex_command_names_real_options(page):
    """Every ``--option`` a page's ``woof hex`` commands and synopses name is an option of that command today.
    Values are not checked here (synopses write ``N``, ``INDEX``, ``$stage``); the five release guides above are
    parsed whole."""
    from woof.hex.cli import build_parser, join_negative_coordinates
    from woof.hex.option_spellings import own_words

    for words in _hex_commands(page):
        argv = join_negative_coordinates(words[1:])
        top = build_parser(argv[0])
        try:
            argv = own_words(top, argv)
        except SystemExit:
            pass
        parser, rest = top, list(argv)
        while rest and not rest[0].startswith("-"):
            below = _subparser(parser, rest[0])
            if below is None:
                break
            parser, rest = below, rest[1:]
        if any(action.nargs == argparse.REMAINDER for action in parser._actions):
            continue   # the command hands the rest to its own program (tc-verify)
        known = parser._option_string_actions
        for word in rest:
            word = word.lstrip("[(").rstrip("])")
            if not word.startswith("--") or any(mark in word for mark in "<>|{}$*"):
                continue
            name = word.split("=", 1)[0]
            assert name in known, (page.relative_to(ROOT).as_posix(), shlex.join(words), f"{name} is not an option")


def test_the_gradient_guides_are_for_this_release_and_the_readme_links_them():
    """THE BREAKAGE (0.7.13 docs): LIMITS.md was titled "in 0.7.0" and still said the compiled reverse had no
    several-card door; the sensitivity guide called 0.7.0's 86-minute gradient "this release's code" and kept a known
    issue that 0.7.13 corrected; the manual refused the learned correction on several cards that run it; and the README
    linked none of the gradient engine, `ask`, hillclimb or the PyTorch pages."""

    def page(name):
        return " ".join((ROOT / name).read_text(encoding="utf-8").split())

    if not (ROOT / "pyproject.toml").is_file():
        pytest.skip("(WOOF) the pages carry gpuwm-hex's own number, and this README is WOOF's")
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    limits = page("docs/differentiable/LIMITS.md")
    assert limits.startswith("# Limits of the differentiable engine ") and " in 0.7.0 " not in limits[:60]
    assert f"This page is for woof hex {version}." in limits
    assert "calls with no door yet" not in limits and "`--cards A,B,...` on `adjoint-test` and `sensitivity`" in limits
    sensitivity = page("docs/gfs-v17-sensitivity.md")
    assert "this release's code" not in sensitivity and "Known issue (0.7.6)" not in sensitivity
    assert "0.7.13 corrects that build" in sensitivity
    assert "more than one rank is refused" not in page("docs/manual/11-new-in-0.6.2.md")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for guide in ("differentiable/README.md", "differentiable/LIMITS.md", "hillclimb-investigate.md",
                  "hillclimb-agents.md", "differentiable/TRAINING.md"):
        assert f"/tree/docs/{guide})" in readme, guide
