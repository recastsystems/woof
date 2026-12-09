"""The manual's source and physics counts equal a live registry read.

Chapter 5.8 and 9.1 said "GFS only" and "27 of 45" for releases after
`woof go` had moved to registry-row dispatch and the physics registry had
grown to 108 options.  These numbers are now read from the same functions
the doors use, so a registry change that moves a count fails here until the
manual is rewritten with it.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "docs" / "manual"


def _text(name: str) -> str:
    return " ".join((MANUAL / name).read_text(encoding="utf-8").split())


@pytest.fixture(scope="module")
def sources():
    from woof.source_adapters import source_adapters
    from woof.source_drivability import intent_drivability

    verdicts = intent_drivability()
    prepared = sorted(k for k, v in verdicts.items()
                      if "prepared" in v.get("routes", []))
    experiment = sorted(k for k, v in verdicts.items()
                        if "experiment" in v.get("routes", []))
    refused = sorted(k for k, v in verdicts.items() if not v.get("routes"))
    local = sorted(k for k in prepared
                   if verdicts[k].get("requires_source_root"))
    chains = collections.Counter(verdicts[k]["chain"] for k in prepared)
    status = collections.Counter(
        str(a.status.value) for a in source_adapters())
    certified = sorted(a.source_id for a in source_adapters()
                       if str(a.status.value) == "certified_stock_wrf")
    return dict(total=len(verdicts), prepared=prepared,
                experiment=experiment, refused=refused, local=local,
                chains=chains, status=status, certified=certified)


@pytest.fixture(scope="module")
def physics():
    registry = json.loads(
        (ROOT / "woof" / "physics_registry_v2.json").read_text("utf-8"))
    options = [o for c in registry["components"].values()
               for o in c["options"].values()]
    implemented = [o for o in options if o.get("implemented") is True]
    return dict(registered=len(options), implemented=len(implemented),
                maturity=collections.Counter(
                    o.get("maturity") for o in implemented))


def test_section_5_8_counts_are_the_registry(sources):
    text = _text("05-initialization.md")
    staged = sources["chains"]["prepared:staged"]
    assert f"of its {sources['total']} source rows" in text
    assert f"**{len(sources['prepared'])} sources launch on the prepared route**" in text
    assert f"and {staged} on the mapped preparation chain" in text
    assert sources["chains"]["prepared:go"] == 1
    assert sources["chains"]["prepared:hrrr"] == 1
    assert len(sources["prepared"]) == staged + 2
    local = ", ".join(f"`{s}`" for s in sources["local"])
    assert f"{len(sources['local'])} of the {len(sources['prepared'])} ({local}) take local bytes only" in text
    assert sources["experiment"] == ["era5"]
    assert f"**{len(sources['refused'])} rows are refused at the door" in text
    assert "mapped" in sources["refused"]
    assert f"{len(sources['certified'])} rows carry `certified_stock_wrf`" in text
    assert "orchestrates GFS only" not in text


def test_section_9_1_counts_are_the_registry(sources, physics):
    text = _text("09-limits-and-roadmap.md")
    assert (f"**{len(sources['refused'])} of {sources['total']} registered "
            "sources have no one-command launch.**") in text
    assert f"launches {len(sources['prepared'])} sources on the prepared route" in text
    names = ", ".join(f"`{s}`" for s in ("hrrr", "gfs", "era5"))
    assert sorted(sources["certified"]) == sorted(("hrrr", "gfs", "era5"))
    assert f"{len(sources['certified'])} rows ({names}) are `certified_stock_wrf`" in text
    other = sources["status"]["runnable_mapping_not_stock_wrf_certified"]
    assert f"the other {other} runnable rows" in text
    m = physics["maturity"]
    assert (f"**{m['implemented-unverified']} of {physics['implemented']} "
            "implemented physics options carry implemented-unverified** "
            f"({physics['registered']} registered)") in text
    assert (f"{m['supported']} are `supported`, {m['experimental-runtime']} "
            f"`experimental-runtime`, {m['wrf-matched-run-candidate']} "
            f"`wrf-matched-run-candidate`") in text
    assert f"{m['wrf-matched-run']} `wrf-matched-run`" in text
    assert "covers GFS only" not in text


def test_section_6_1_no_longer_says_gfs_only():
    assert "orchestrates GFS only" not in _text("06-pipeline.md")


def test_section_6_doctor_counts_every_registered_row(sources):
    # This sentence said 31 rows, the registry's size before it grew to 90.
    assert (f"accepts every registered source id, the {sources['total']} rows "
            "of section 5.1") in _text("06-pipeline.md")


def test_section_5_1_counts_and_table_are_the_registry(sources):
    from woof.fetch_routes import all_fetchable_sources
    from woof.source_adapters import source_adapters

    adapters = list(source_adapters())
    ids = {a.source_id for a in adapters}
    runnable = sum(1 for a in adapters if a.runnable)
    launch = len(sources["prepared"]) + len(sources["experiment"])
    fetch = len(set(all_fetchable_sources()) & ids)
    text = _text("05-initialization.md")
    assert (f"holds {len(adapters)} rows. {runnable} are runnable; {launch} of them "
            f"launch through `woof go` ({len(sources['prepared'])} on the prepared route") in text
    assert f"and {fetch} ids have a `woof fetch --source` door" in text
    assert f"`woof fetch --source` accepts {fetch} ids" in text
    assert f"The other {len(sources['refused'])} rows are registered and refused" in text
    raw = (MANUAL / "05-initialization.md").read_text(encoding="utf-8")
    section = raw[raw.index("## 5.1 "):raw.index("## 5.2 ")]
    listed = {line.split("`")[1] for line in section.splitlines()
              if line.startswith("| `")}
    assert listed == set(sources["prepared"]) | set(sources["experiment"])


def test_section_5_2_route_table_count_is_the_table():
    from woof.fetch_routes import LEGACY_ROUTE_SOURCES, table_route_sources

    text = _text("05-initialization.md")
    assert f"{len(table_route_sources())} sources ride a packaged route table" in text
    legacy = ", ".join(f"`{s}`" for s in LEGACY_ROUTE_SOURCES[:-1])
    assert f"{legacy}, and `{LEGACY_ROUTE_SOURCES[-1]}` keep hand-written transports" in text
    assert "Ten sources ride" not in text
