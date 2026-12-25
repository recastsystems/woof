"""The README (the PyPI long description) and the repository front page state this release's real facts.

THE BREAKAGE (woof hex 0.4.12 on PyPI, 2026-11-05): the repository README still said 0.4.10 and
``gpuwm>=2.9.7``, the long description cited ``kernel-packs-v0.4.9`` and NVRTC 12.9/13.0/13.4 only, and its
35 relative links resolved against pypi.org, where every one of them is a 404.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from woof.hex import assets

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
HRRRV5 = ROOT / "docs/differentiable/hrrrv5-reference.md"
FRONT = ROOT.parent / "README.md"
# (Recast WOOF) these facts are gpuwm-hex's own PyPI page and declaration; woof.hex ships inside recast-woof,
# whose README and pyproject say its own release and engine, so this tree carries no components/hex/pyproject.toml
if not (ROOT / "pyproject.toml").is_file():
    pytest.skip("gpuwm-hex's own PyPI description and declaration; woof.hex ships inside recast-woof",
                allow_module_level=True)
DECLARATION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
VERSION = DECLARATION["project"]["version"]
ENGINE = next(r for r in DECLARATION["project"]["dependencies"] if r.startswith("woof>="))


def _packs():
    pins = assets.load_pins()
    default_tag = pins["release_assets"]["tag"]
    return [(tuple(row["compiler"]["nvrtc"]), row.get("release_tag", default_tag), row)
            for row in pins["assets"].values() if row.get("kind") == "kernel-pack"]


def test_the_long_description_names_this_version_and_engine_range():
    text = README.read_text(encoding="utf-8")
    assert f"woof hex {VERSION} requires woof" in text
    assert f"(`{ENGINE}`)" in text


def test_the_kernel_reference_names_every_pinned_pack_and_release():
    text = " ".join((ROOT / "docs/kernel-packs.md").read_text(encoding="utf-8").split())
    section = text[text.index("### Kernel packs"):text.index("### The import namespace")]
    for version, tag, _ in _packs():
        assert ".".join(map(str, version)) in section, version
        assert f"`{tag}`" in section, tag
    named = set(re.findall(r"kernel-packs-v[0-9.]+[0-9]", section))
    assert named == {tag for _, tag, _ in _packs()}, named


def test_the_long_description_has_no_relative_links():
    text = README.read_text(encoding="utf-8")
    relative = [t for t in re.findall(r"\]\(([^)\s]+)\)", text) if not re.match(r"(https?:|mailto:|#)", t)]
    assert not relative, f"PyPI resolves these against pypi.org: {relative[:5]}"
    # The repository moved to recastsystems (2026-11-10); a link left on the old owner works only through
    # GitHub's redirect, which stops if a repo of the old name is ever created again.
    pinned = set(re.findall(r"github\.com/([^/]+)/gpuwm-hex/blob/(v[^/]+)/", text))
    assert pinned == {("recastsystems", f"v{VERSION}")}, pinned


def test_the_cu13_extra_sets_no_nvrtc_ceiling_of_its_own():
    """0.7.3: no hex-side NVRTC ceiling (it was the newest pack's exact version).  A pack serves every NVRTC of its CUDA
    major, a newer one too; the engine's own extra, pulled with the same name, still bounds the pair's CUDA stack."""
    extra = DECLARATION["project"]["optional-dependencies"]["gpu-cu13"]
    nvrtc = [r for r in extra if r.startswith("nvidia-cuda-nvrtc")]
    assert nvrtc and "<" not in nvrtc[0], extra
    assert "recast-woof[gpu-cu13]" in extra


def test_each_gpu_extra_pulls_the_engine_extra_of_the_same_name():
    """THE BREAKAGE (pair line, 2026-11-10): hex[gpu-cu13] required plain ``woof``, so the engine's own NVRTC cap
    (<13.5 under its gpu-cu13) did not apply and a fresh install resolved NVRTC 13.5.37, a stack the engine excludes
    and the gate never ran (hrrrv5 differed in 8,152,918 of 37,778,553 words).  Pulling ``woof[<same extra>]``
    makes pip resolve one CUDA stack for the pair."""
    extras = DECLARATION["project"]["optional-dependencies"]
    for name in ("gpu-cu12", "gpu-cu13"):
        assert f"woof[{name}]" in extras[name], (name, extras[name])


def test_the_repository_front_page_states_this_version():
    if not FRONT.is_file():
        pytest.skip("the repository front page is not part of an installed or sdist tree")
    text = FRONT.read_text(encoding="utf-8")
    assert f"woof hex {VERSION} requires woof" in text
    assert f"**New in {VERSION}:**" in text and "tree/docs/gfs-v17.md" in text
    assert f"(`{ENGINE}`)" in text
    assert not re.search(r"woof hex 0\.\d+\.\d+ ports", text.replace(f"woof hex {VERSION} ports", ""))


@pytest.mark.parametrize("page", ["README.md", "docs/global-door.md", "docs/manual/10-whats-new-0.4.md"])
def test_no_page_offers_the_retired_spectral_package(page):
    assert "gpuwm-global" not in (ROOT / page).read_text(encoding="utf-8")


def _figures(text):
    """``3.0e-06`` and ``3.0e-6`` alike, as numbers, in the order written."""
    return [float(token) for token in re.findall(r"\d(?:\.\d+)?e-\d+", text)]


def test_the_fast_against_exact_figures_are_the_ones_the_command_prints():
    """The README states no fast-against-exact figure for the 3 km example's default route, and the command prints none.

    THE BREAKAGE (the candidate's card job, 2026-11-14): the README and the command both said moisture 1.1e-06 and
    stored pressure 9.6e-05 where the card read 1.315e-06 and 9.778e-05. From dist48 the default route runs another
    linear model (the closure-live form), which differs from the exact route by design; the figures were measured with
    the form before it, and a page that kept them would state a difference no run of the shipped route measured."""
    from types import SimpleNamespace

    from woof.hex import ad_doors

    text = HRRRV5.read_text(encoding="utf-8")
    row_name = re.search(r"woof hex sensitivity --row (\S+) --steps (\d+) ", text)
    assert row_name, "the README's 3 km example command"
    row = ad_doors.load_table()["rows"][row_name.group(1)]
    route = row["gradient_line"]["boundary_layer"]["routes"]["tape-free"]
    context = SimpleNamespace(plan_how=f"the row's example plan ({row['example_plan']})", steps=int(row_name.group(2)))
    words, measured = ad_doors.route_error_words(context, route)
    assert not measured and words == route["error"]
    start = text.index("**The default route is fast")
    stated = _figures(text[start:text.index("\n\n", start)])
    before = _figures(" ".join(f"{v:.1e}" for v in (3.0e-06, 1.4e-06, 6.5e-06, 9.8e-05)))
    assert not set(stated) & set(before), stated


def test_the_pages_name_every_test_direction_adjoint_test_runs():
    """The README and the differentiable notes name every test direction `adjoint-test` runs, the word that picks
    them, and the word it prints for a direction that does not count.

    THE BREAKAGE (2026-11-14): `adjoint-test` went from one test direction to several, with a verdict over them,
    while both pages still described one bump and "PASS or FAIL against fixed bars": a user who read FAIL along a
    direction, or UNRESOLVED, found no word for it on either page."""
    from woof.hex import ad_doors

    directions = (ad_doors.load_table()["doors"]["adjoint-test"].get("directions") or {}).get("order")
    if not directions:
        pytest.skip("the table of this tree names no test directions: its adjoint-test runs the bump alone")
    for page in (HRRRV5, ROOT / "docs" / "differentiable" / "README.md"):
        text = page.read_text(encoding="utf-8")
        missing = [name for name in directions if f"`{name}`" not in text]
        assert not missing, (page.name, missing)
        assert "`--directions`" in text and "UNRESOLVED" in text, page.name
        assert "PASS or FAIL against fixed bars" not in text, page.name


#: The release whose derivative engine library and pinned downloads this one carries unchanged.
ENGINE_RELEASE = "0.6.0"


def test_every_text_that_names_this_release_names_the_declared_version():
    """THE BREAKAGE THIS PREVENTS (a sealed candidate, 2026-11-14): a candidate was stamped with the patch number
    after its release's own, and the package, the engine crate, the pin tag, the changelog heading and forty README
    lines all had to move back.  One number is declared in pyproject.toml; every text that names this release names
    that one, and the changelog has one entry for it."""
    readme = README.read_text(encoding="utf-8")
    assert f'pip install "recast-woof[ad-example]=={VERSION}"' in readme
    assert f"**New in {VERSION}:**" in readme
    assert set(re.findall(r"/gpuwm-hex/blob/v(\d+\.\d+\.\d+)/", readme)) == {VERSION}
    assert f'pip install "recast-woof[ad-example]=={VERSION}"' in (ROOT / "docs/differentiable/README.md").read_text(encoding="utf-8")
    changelog = ROOT / "CHANGELOG.md"
    if changelog.is_file():  # the repository carries it; the source package does not
        headings = re.findall(r"^## (\d+\.\d+\.\d+)$", changelog.read_text(encoding="utf-8"), re.M)
        assert headings[0] == VERSION and len(set(headings)) == len(headings), headings[:3]
        numbers = [tuple(map(int, h.split("."))) for h in headings]
        assert numbers == sorted(numbers, reverse=True), "newest entry first, one entry a release"
    # 0.6.1 and 0.6.2 are defect releases: they keep the files 0.6.0 published (the pinned downloads) and the derivative engine
    # library 0.6.0 built, so the pin tag and the engine crate stay at ENGINE_RELEASE while the package moves.
    pins = (ROOT / "../../woof/hex/data/ad-assets.json").read_text(encoding="utf-8")
    assert f'"tag": "ad-assets-v{ENGINE_RELEASE}"' in pins
    crate = ROOT / "rust/hexad/Cargo.toml"
    if crate.is_file():
        assert tomllib.loads(crate.read_text(encoding="utf-8"))["package"]["version"] == ENGINE_RELEASE
        lock = (ROOT / "rust/hexad/Cargo.lock").read_text(encoding="utf-8")
        assert f'name = "hexad-phys"\nversion = "{ENGINE_RELEASE}"' in lock
    helpers = ROOT / "licenses/THIRD-PARTY-LICENSES-helper-binaries.txt"
    assert f"  hexad-phys {ENGINE_RELEASE}\n" in helpers.read_text(encoding="utf-8")


def test_the_source_package_carries_the_changelog_this_file_reads():
    """THE BREAKAGE (the 0.6.0 candidate's source package, 2026-11-15): the test above reads CHANGELOG.md, and from
    an unpacked source package it failed with FileNotFoundError: MANIFEST.in did not include the file."""
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    assert "include CHANGELOG.md" in manifest
    assert (ROOT / "CHANGELOG.md").is_file()


def _as_front_page(text):
    """The long description with its pinned links written relative to the repository root, as the front page has them."""
    text = re.sub(r"https://github\.com/recastsystems/gpuwm-hex/blob/v[^/]+/tree/", "tree/", text)
    return re.sub(r"https://raw\.githubusercontent\.com/recastsystems/gpuwm-hex/v[^/]+/tree/", "tree/", text)


def test_the_repository_front_page_is_the_long_description():
    """THE BREAKAGE (0.7.6 walk, 2026-12-08): two commits edited only tree/README.md, so the GitHub front page lacked
    the REFS start, the regional ensemble, the exact-mode fix, the 24 GB forward-speed route and the coupled-ocean
    guide that the PyPI page carried.  The front page is the long description with relative links."""
    if not FRONT.is_file():
        pytest.skip("the repository front page is not part of an installed or sdist tree")
    assert FRONT.read_text(encoding="utf-8") == _as_front_page(README.read_text(encoding="utf-8"))


def test_zoom_roster_documents_donor_and_selector_requirements():
    guide = (ROOT / "docs/zoom-roster.md").read_text(encoding="utf-8")
    assert "REFS cannot supply a global donor" in guide
    assert "woof.ensemble.roster.select_members" in guide
    assert "--from-last-hour" in guide


def test_release_distinguishes_inside_and_outside_and_water_cells():
    entry = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8").split("\n## 0.7.7\n", 1)[1].split("\n## ", 1)[0]
    assert "hrrr-gefs --outside-member" in entry
    assert "refs-gefs --member" in entry
    assert "without an inside member" in entry
    for page in (README, FRONT):
        if page.is_file() and "New in 0.7.7:" in page.read_text(encoding="utf-8"):
            line = next(x for x in page.read_text(encoding="utf-8").splitlines() if "New in 0.7.7:" in x)
            assert "inland open water" in line and "ocean" in line
            assert "anywhere" not in line


def test_public_option_index_matches_parser():
    import argparse
    from woof.hex.cli import build_parser

    def entries(parser, prefix):
        flags = sorted(flag for a in parser._actions for flag in a.option_strings if flag not in ("-h", "--help"))
        if flags:
            yield prefix, flags
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                for key, child in sorted(action.choices.items()):
                    yield from entries(child, f"{prefix} {key}")

    index = ROOT / "docs/cli-options.md"
    assert index.is_file()
    actual = {}
    for block in index.read_text(encoding="utf-8").split("\n## ")[1:]:
        name, rows = block.strip().split("\n", 1)
        # One table row an option: its spellings stand in the row's first cell.
        cells = re.findall(r"^\| ((?:`-[^`]+`(?:, )?)+)[^\n]* \| [^\n|]", rows, re.M)
        actual[name.strip("`")] = sorted(flag for cell in cells for flag in re.findall(r"`(-[^ `]+)`", cell))
    assert actual == dict(entries(build_parser(), "woof hex"))


def test_every_public_option_says_what_it_does():
    """0.7.13 listed some 1,900 option names with no word on any of them, and 200 said nothing in --help either."""
    import argparse
    from woof.hex.cli import build_parser
    from woof.hex.option_help import commands

    silent = [f"{name} {action.option_strings[0]}" for name, parser, _ in commands(build_parser())
              for action in parser._actions
              if action.option_strings and action.help is None and "--help" not in action.option_strings]
    assert silent == []
    page = (ROOT / "docs/cli-options.md").read_text(encoding="utf-8")
    # A number of threads there was the core count of the computer that wrote the page.
    assert "| `--prep-threads` | threads of each member's preparation | all this computer's cores |" in page
    regional = page.split("\n## `woof hex regional`\n", 1)[1].split("\n## ", 1)[0]
    assert regional.index("`--point`") < regional.index("`--hours`") < regional.index("### More options")
    assert regional.index("### For work on hex itself") < regional.index("`--mesh-exe`")


def test_the_ledger_and_the_manual_agree_on_the_two_card_250_m_run():
    """THE BREAKAGE (0.7.13 docs): the benchmark ledger said "No 250 m two-card forecast has completed on record ...
    The 250 m run has not been repeated since" while the same-host manual tabulates that domain on two cards at
    0.7073 s per step, so a reader deciding on cards found two pages that disagree."""

    ledger = (ROOT / "docs/benchmark-ledger.md").read_text(encoding="utf-8")
    manual = (ROOT / "docs/manual/12-same-host-ranks.md").read_text(encoding="utf-8")
    row = re.search(r"^\| 250 m, 737,580 x 59 \|[^|]*\| ([0-9.]+) s per 1 s step", manual, re.M)
    assert row, "the manual's 250 m two-card row"
    assert "has not been repeated" not in ledger and "No 250 m two-card forecast has completed" not in ledger
    assert f"{row.group(1)} s per 1 s step" in " ".join(ledger.split())
