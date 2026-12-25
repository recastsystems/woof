"""Item 189: the download chapter says what the route table does.

DATA.md said every table route takes the whole published object (16 take
only their mapped records), that a changed record count stops the fetch
until --accept-inventory-change (the default since 3.0.11), and that the
table routes have no 'latest' to resolve (woof fetch resolves it).
"""
from __future__ import annotations

import re
from pathlib import Path

from woof import fetch_routes

REPO = Path(__file__).resolve().parents[1]
PAGE = (REPO / "docs/public/DATA.md").read_text(encoding="utf-8")


def _paragraph(start):
    index = PAGE.index(start)
    return PAGE[index:PAGE.index("\n\n", index)]


def test_the_page_names_exactly_the_routes_that_select_records():
    selecting = {source for source in fetch_routes.table_route_sources()
                 if any(getattr(row, "record_index", None)
                        for row in fetch_routes.route_for(source).files)}
    named = set(re.findall(r"`([a-z0-9-]+)`", _paragraph(
        "**The records the mapping reads, in parallel, by default.**")))
    named.discard("--fetch-workers")
    assert named - {"--mode", "idx-subset"} == selecting
    assert "Every table route takes the\nwhole published object" not in PAGE


def test_a_changed_record_count_is_described_as_the_default_handles_it():
    import argparse
    from woof import fetch
    source = Path(fetch.__file__).read_text(encoding="utf-8")
    assert re.search(r'"--accept-inventory-change", action="store_true", default=True', source)
    assert "until you pass `--accept-inventory-change`" not in PAGE
    assert "no accurate 'latest' to resolve" not in PAGE


def test_the_mode_help_does_not_say_every_other_source_moves_whole_objects():
    from woof import fetch
    source = Path(fetch.__file__).read_text(encoding="utf-8")
    assert "forecast sources take whole objects, and" not in source
    assert "takes only the records its mapping binds" in source


def test_latest_is_described_as_the_as_posted_default_resolves_it():
    from woof import fetch
    assert fetch.DEFAULT_AS_POSTED is True
    assert fetch._startable_rule_applies("gfs") and fetch._startable_rule_applies("hrrr")
    assert "resolves the newest cycle whose *final* requested\n  hour exists" not in PAGE
    assert "latest` requires both the final `wrfnat` and `wrfprs` objects to\n  exist (with" not in PAGE
    sources = (REPO / "docs/public/SOURCES.md").read_text(encoding="utf-8")
    assert "| table route (whole published objects, in parallel) |" not in sources
