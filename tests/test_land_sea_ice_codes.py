"""The land/sea/ice code FV3 writes into GRIB2 LAND is read as what it is.

RRFS (an FV3 product) carries its ``slmsk`` code in the LAND record: 0
water, 1 land, 2 water under ice.  Before this was read, a single frozen
lake anywhere in the CONUS frame stopped the start with "mapped land
fraction value 2.0 is outside [0.0,1.0]" (WOOF, 25 Nov 2026, RRFS 12Z
cycle, from f007).  The excerpt below is real: RRFS 2026-11-25 12Z f008,
2dfld LAND and ICEC, grid rows 886-892 and columns 970-976 (Upper Red
Lake, Minnesota, 48.05-48.21 N 94.68-94.44 W); the coded cell is row 889
column 973, ICEC 0 there, 0.15-0.24 on two open-water neighbours.
"""
from dataclasses import replace

import numpy as np
import pytest

from woof.mapped_source import (
    mapped_frames_to_regular_snapshots,
    read_land_sea_ice_codes,
)
import test_mapped_frameset_streaming as fixture


RRFS_LAND_F008 = np.array([
    [1, 1, 0, 1, 1, 1, 1],
    [0, 0, 0, 1, 1, 1, 1],
    [0, 0, 0, 1, 1, 1, 1],
    [0, 0, 0, 2, 1, 1, 1],
    [0, 0, 0, 0, 0, 1, 1],
    [0, 1, 0, 0, 0, 1, 1],
    [1, 1, 1, 0, 0, 1, 1],
], dtype=np.float64)
RRFS_ICEC_F008 = np.zeros((7, 7))
RRFS_ICEC_F008[0, 2] = 0.24
RRFS_ICEC_F008[1, 0] = 0.15
RRFS_ICEC_F008[1, 1] = 0.18
ICE_CELL = (3, 3)
# RRFS 2026-11-25 18Z f000 (the start itself), rows 816-822, columns
# 993-999: Mille Lacs, Minnesota, 46.16-46.33 N 93.88-93.64 W, the coded
# cell at row 819 column 996 (ICE_CELL here); ICEC 0 there and 0.15-0.16 on
# three open-water cells.  The same excerpt as the WPS export's Rust tests.
RRFS_LAND_18Z_F000 = np.array([
    [1, 1, 1, 1, 1, 0, 0],
    [1, 1, 1, 1, 1, 0, 0],
    [1, 1, 1, 0, 0, 0, 0],
    [1, 1, 0, 2, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0],
    [1, 1, 1, 0, 0, 0, 0],
    [1, 1, 1, 0, 0, 0, 0],
], dtype=np.float64)
RRFS_ICEC_18Z_F000 = np.zeros((7, 7))
RRFS_ICEC_18Z_F000[1, 5] = 0.15
RRFS_ICEC_18Z_F000[2, 4] = 0.16
RRFS_ICEC_18Z_F000[3, 2] = 0.15


@pytest.fixture
def frame(monkeypatch):
    monkeypatch.setattr(fixture, "_NY", 7)
    monkeypatch.setattr(fixture, "_NX", 7)
    return fixture._one_frame()


def _with_surface(frame, land, sea_ice=None):
    fields = dict(frame.fields)
    fields["land_fraction"] = replace(fields["land_fraction"], values=land)
    if sea_ice is not None:
        fields["sea_ice_fraction"] = replace(
            fields["land_fraction"], name="sea_ice_fraction", values=sea_ice,
            source_references=("fixture:sea_ice_fraction",))
    return replace(frame, fields=fields)


def _pack(frame):
    return mapped_frames_to_regular_snapshots(
        (frame,), initialize_absent_hydrometeors=True)[0]


def test_the_rrfs_ice_code_starts_as_water_with_the_sources_own_ice(frame):
    # The code is FV3's ice state at the start of its last step, ICEC the
    # state at its end; the coded cell's ICEC 0 is the newer word, and the
    # cell starts as open water (RRFS 25 Nov 12Z f008, Upper Red Lake).
    snapshot = _pack(_with_surface(frame, RRFS_LAND_F008, RRFS_ICEC_F008))
    landsea = snapshot.fields["LANDSEA"]
    seaice = snapshot.fields["SEAICE"]
    expected_land = RRFS_LAND_F008.copy()
    expected_land[ICE_CELL] = 0.0
    assert landsea.tolist() == expected_land.tolist()
    assert seaice.tolist() == RRFS_ICEC_F008.tolist()
    assert seaice[ICE_CELL] == 0.0


def test_a_coded_start_puts_no_ice_where_rrfs_has_none(frame):
    # Mille Lacs at 18Z f000, the start of the Minnesota case: the packed
    # SEAICE is RRFS's ICEC word for word, 0 at the coded cell.
    snapshot = _pack(_with_surface(frame, RRFS_LAND_18Z_F000, RRFS_ICEC_18Z_F000))
    assert snapshot.fields["LANDSEA"][ICE_CELL] == 0.0
    assert snapshot.fields["SEAICE"].tolist() == RRFS_ICEC_18Z_F000.tolist()


def test_a_frame_without_the_code_packs_unchanged(frame):
    land = np.where(RRFS_LAND_F008 == 2.0, 0.0, RRFS_LAND_F008)
    snapshot = _pack(_with_surface(frame, land, RRFS_ICEC_F008))
    assert snapshot.fields["LANDSEA"].tolist() == land.tolist()
    assert snapshot.fields["SEAICE"].tolist() == RRFS_ICEC_F008.tolist()


def test_a_source_with_no_ice_field_reads_the_code_as_open_water(frame):
    snapshot = _pack(_with_surface(frame, RRFS_LAND_F008))
    assert snapshot.fields["LANDSEA"][ICE_CELL] == 0.0
    assert "SEAICE" not in snapshot.fields or \
        snapshot.fields["SEAICE"][ICE_CELL] == 0.0


def test_source_ice_at_a_coded_cell_is_kept_as_given():
    ice = RRFS_ICEC_F008.copy()
    ice[ICE_CELL] = 0.6
    land, sea_ice, count = read_land_sea_ice_codes(RRFS_LAND_F008, ice)
    assert count == 1 and land[ICE_CELL] == 0.0
    assert sea_ice.tolist() == ice.tolist()


@pytest.mark.parametrize("case", ["doubled_mask", "fraction_past_one"])
def test_a_value_outside_a_code_mask_is_still_refused_with_record_and_place(
        frame, case):
    if case == "doubled_mask":
        # A 0/1 mask doubled by a wrong unit factor: 0/2 with no 1 in it.
        land = np.where(RRFS_LAND_F008 >= 1.0, 2.0, 0.0)
    else:
        land = RRFS_LAND_F008.copy()
        land[ICE_CELL] = 0.0
        land[5, 5] = 1.5
    with pytest.raises(ValueError) as caught:
        _pack(_with_surface(frame, land, RRFS_ICEC_F008))
    message = str(caught.value)
    assert "is outside [0.0,1.0]" in message
    assert "Source field land_fraction from fixture:land_fraction" in message
    assert "fixture-streaming-source" in message
    assert "of the 7 x 7 source grid" in message
