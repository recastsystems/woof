"""HRRR version 1 cycles (before 23 Aug 2016 14Z) are fetched without the hydrometeor numbers they never published.

THE BREAKAGE THIS PREVENTS (LAST-MILE, 15 Dec 2026): `woof fetch --source hrrr --cycle 2016-01-01T00` refused in both
modes. Through the index subset, every wrfnat line of that era has an empty forecast field
(``614:287479322:d=2016010100:APCP:surface::``), and the strict index check counted 5 fields; by default, 150 of the
765 selectors (the NCONCD, NCCICE and SPNCR records of QNC, QNI and QNR on every level) matched no index record, and
the fetch fell back to a host that holds no 2016 cycle. HRRR version 2 started publishing the three numbers with its
23 Aug 2016 12Z cycle on AWS; the first cycle holding them is 14Z.
"""
from __future__ import annotations

from argparse import Namespace
from datetime import datetime, timezone
import gzip
from pathlib import Path

import pytest

from woof import preparation_assets as pa


@pytest.mark.parametrize("cycle", ["2016-01-01T00", "2016-08-23T11", datetime(2016, 1, 1),
                                   datetime(2016, 1, 1, tzinfo=timezone.utc), "2015-06-01T12:00:00Z"])
def test_a_version_one_cycle_asks_for_no_hydrometeor_numbers(cycle):
    extras = pa.hrrr_start_extras(cycle)
    assert not set(extras) & set(pa.HRRR_NUMBERS), extras
    assert "OMEGA" in extras


@pytest.mark.parametrize("cycle", ["2016-08-23T14", "2016-08-24T00", "2025-12-10T14", None, "latest",
                                   datetime(2026, 12, 1, 6)])
def test_later_cycles_and_latest_keep_every_number(cycle):
    assert pa.hrrr_start_extras(cycle) == pa.HRRR_START_EXTRAS


def test_the_fetch_argument_follows_the_cycle():
    from woof.fetch import _native_extras_argument
    old = _native_extras_argument(Namespace(source="hrrr", cycle="2016-01-01T00", native_extras=None))
    new = _native_extras_argument(Namespace(source="hrrr", cycle="2025-12-10T14", native_extras=None))
    assert not set(old) & set(pa.HRRR_NUMBERS)
    assert set(pa.HRRR_NUMBERS) <= set(new)


def test_the_fetch_hints_follow_the_cycle():
    hints = pa.hrrr_start_fetch_hints({"cycle": "2016-01-01T00"})
    assert not set(hints.get("native_extras", ())) & set(pa.HRRR_NUMBERS), hints


FIXTURE = Path(__file__).parent / "fixtures" / "hrrr-v1-2016010100-wrfnatf00.idx.gz"


def _index_keys(text: str) -> set[tuple[str, str]]:
    return {(fields[3], fields[4]) for fields in (line.split(":") for line in text.splitlines() if line)}


def _unmatched(selectors, keys) -> list[str]:
    out = []
    for selector in selectors:
        names, _, level = selector.partition(":")
        if not any((name, level) in keys for name in names.split("|")):
            out.append(selector)
    return out


def test_every_selector_of_a_version_one_cycle_is_in_its_index():
    """The 2016-01-01 00Z wrfnatf00 index as NOAA's AWS archive publishes it: every atmosphere selector the start of
    that cycle asks matches one of its lines, and the selectors of a version 2 start do not (they name the numbers)."""
    from tools import download_hrrr_native_subset as transport
    keys = _index_keys(gzip.decompress(FIXTURE.read_bytes()).decode())
    assert not _unmatched(transport.atmosphere_selectors(pa.hrrr_start_extras("2016-01-01T00")), keys)
    later = _unmatched(transport.atmosphere_selectors(pa.hrrr_start_extras("2016-08-23T14")), keys)
    assert len(later) == 150 and all(s.split(":")[0] in ("NCONCD", "NCCICE", "SPNCR") for s in later), later[:3]

# The strict index check that refused the same index in --mode idx-subset is pinned on the Rust side:
# tools/rustwx/crates/rw-fetch/src/plan.rs, strict_idx_accepts_hrrr_version_one_empty_forecast_fields.
