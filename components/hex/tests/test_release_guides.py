"""Validate links, image targets and every shell example in the 0.7 release guides."""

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

    for words in commands(page):
        if words[:2] == ["woof", "hex"]:
            argv = join_negative_coordinates(words[2:])
            args = build_parser(argv[0]).parse_args(argv)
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
    expected = {
        "freezing-level-f001.png": freezing["source_sha256"]["hex121km_north-america_freezing_level_f001.png"],
        "theta-sensitivity.png": gradient["map_sha256"],
    }
    for name, digest in expected.items():
        assert hashlib.sha256((images / name).read_bytes()).hexdigest() == digest
    assert gradient["verdict"] == "AGREES TO FIRST ORDER" and gradient["exit"] == 0
    assert gradient["offered_fields"] == ["dJ_dtheta_m"] and len(gradient["withheld_fields"]) == 4
