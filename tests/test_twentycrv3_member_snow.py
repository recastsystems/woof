"""20CRv3 member files start a run with their own snow.

BREAKAGE THIS PREVENTS: the member files carry a snow depth at every valid time (their exact inventory names it, with a
bitmap), and the packaged table read none of it, so a start from a 20CRv3 member had bare ground in midwinter.

The files here are written to the archive's exact record inventory (``_expected_inventory``), at two valid times.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import struct

import numpy as np
import pytest

from woof.source_authorities import twentycrv3_authorities

NX, NY, LAT, LON = 13, 11, 42.0, 250.0
START = datetime(1932, 3, 21)
#: Land in the west; the file's bitmap leaves the open water out of its snow and soil records.
LAND = np.repeat((np.arange(NX) < 8)[None, :], NY, axis=0)
DEPTH = np.where(LAND & (np.arange(NY)[:, None] > 3), 0.4, 0.0)


def _section(number, length):
    value = bytearray(length)
    struct.pack_into(">I", value, 0, length)
    value[4] = number
    return value


def _record(valid, discipline, category, parameter, level_type, level, second_type, second, bitmap, values):
    s1 = _section(1, 21)
    struct.pack_into(">HHBBB", s1, 5, 7, 2, 2, 1, 1)
    struct.pack_into(">HBBBBB", s1, 12, valid.year, valid.month, valid.day, valid.hour, 0, 0)
    s3 = _section(3, 72)
    struct.pack_into(">I", s3, 6, NX * NY)
    s3[14] = 6
    struct.pack_into(">II", s3, 30, NX, NY)
    micro = lambda degrees: round(degrees * 1e6)
    struct.pack_into(">iiBii", s3, 46, micro(LAT), micro(LON), 0x30, micro(LAT + 0.5 * (NY - 1)), micro(LON + 0.5 * (NX - 1)))
    struct.pack_into(">II", s3, 63, 500000, 500000)
    s3[71] = 0x40
    s4 = _section(4, 34)
    s4[9], s4[10], s4[11], s4[13], s4[17] = category, parameter, 4, 195, 1
    for offset, kind, value in ((22, level_type, level), (28, second_type, second)):
        scale = 0 if float(value).is_integer() else 1
        s4[offset], s4[offset + 1] = kind, scale
        struct.pack_into(">I", s4, offset + 2, round(value * 10 ** scale))
    field = np.broadcast_to(np.asarray(values, dtype=float), (NY, NX))
    kept = field[LAND] if bitmap else field.ravel()
    low, step = float(kept.min()), 2.0 ** -10
    s5 = _section(5, 21)
    struct.pack_into(">IH", s5, 5, kept.size, 0)
    struct.pack_into(">fHH", s5, 11, low, 0x8000 | 10, 0)
    s5[19] = 24
    s6 = _section(6, 6)
    s6[5] = 255
    if bitmap:
        s6 = _section(6, 6 + (NX * NY + 7) // 8)
        s6[6:] = np.packbits(LAND.ravel()).tobytes()
    packed = b"".join(int(v).to_bytes(3, "big") for v in np.rint((kept - np.float32(low)) / step))
    s7 = _section(7, 5) + packed
    struct.pack_into(">I", s7, 0, len(s7))
    body = bytes(s1) + bytes(s3) + bytes(s4) + bytes(s5) + bytes(s6) + bytes(s7)
    return b"GRIB" + bytes([0, 0, discipline, 2]) + struct.pack(">Q", 20 + len(body)) + body + b"7777"


def _values(discipline, category, parameter, level_type, level):
    height = 44330.0 * (1.0 - (level / 101325.0) ** 0.19) if level_type == 100 else 0.0
    return {
        (0, 3, 5): height if level_type == 100 else 300.0,
        (0, 3, 0): 97500.0, (0, 3, 1): 101000.0,
        (0, 0, 0): max(288.0 - 0.0065 * height, 217.0) - (18.0 if level_type != 100 else 0.0),
        (0, 1, 0): 0.002, (0, 1, 1): 60.0, (0, 2, 2): 5.0, (0, 2, 3): -3.0,
        (2, 0, 192): 0.3, (0, 1, 11): DEPTH, (2, 0, 0): LAND.astype(float), (10, 2, 0): 0.0,
    }[(discipline, category, parameter)]


@pytest.fixture(scope="module")
def member_files(tmp_path_factory):
    import json

    from woof.twentycrv3_direct import _expected_inventory

    levels = json.loads(twentycrv3_authorities()["mapping"].read_text(encoding="utf-8"))["coordinates"]["vertical"]["levels"]
    root = tmp_path_factory.mktemp("member")
    files = []
    for hour in (0, 3):
        valid = START + timedelta(hours=hour)
        for role in ("pl", "sfc"):
            path = root / f"mem072_{valid:%Y%m%d%H}_{role}.grb2"
            path.write_bytes(b"".join(
                _record(valid, *row, _values(*row[:5])) for row in _expected_inventory(role, levels)))
            files.append(path)
    return tuple(files)


def _composed(files, work):
    from woof.mapped_authoring import author_input_manifest
    from woof.mapped_composition import decode_composed_source

    tables = twentycrv3_authorities()
    supplements = {"twentycrv3_in_band_surface": tuple(path for path in files if path.stem.endswith("sfc"))}
    provenance = {"twentycrv3_in_band_surface_provenance": tables["provenance"]}
    manifest = work / "inputs.json"
    author_input_manifest(
        manifest, mapping_path=tables["mapping"], composition_path=tables["composition"], primary_files=files,
        supplement_files=supplements, provenance_files=provenance, member="072",
        member_identity="filename_memNNN_not_grib2_pdt")
    return decode_composed_source(
        tables["composition"], tables["mapping"], files, supplements, provenance, input_manifest=manifest,
        input_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())


def test_the_files_are_the_archives_product(member_files):
    from woof.mapped_engine_bridge import engine_record_inventory
    from woof.mapped_source import load_mapping
    from woof.twentycrv3_direct import _verify_archive_inventory

    levels = load_mapping(twentycrv3_authorities()["mapping"])["coordinates"]["vertical"]["levels"]
    rows = [{"path": str(path), "role": path.stem.rsplit("_", 1)[1],
             "valid_time": (START + timedelta(hours=3 * (index // 2))).isoformat()}
            for index, path in enumerate(member_files)]
    inventories = engine_record_inventory(member_files)
    assert _verify_archive_inventory({"files": rows}, member_files, lambda path: inventories[path], levels)["status"].startswith("PASS")


def test_a_member_start_has_the_snow_of_its_own_files(member_files, tmp_path):
    from woof.mapped_composition import _RegularSnapshots

    snapshots = _RegularSnapshots(_composed(member_files, tmp_path))
    assert len(snapshots) == 2
    for snapshot in snapshots:
        depth, water = snapshot.fields["SNOWH"], snapshot.fields["SNOW"]
        # The open water the bitmap leaves out has no snow, and is no hole in the field.
        assert np.isfinite(depth).all() and not depth[~LAND].any()
        assert depth == pytest.approx(DEPTH, abs=1e-3)
        # The files have no snow water: real.exe's 200 kg/m3, 80 mm under 0.4 m.
        assert water == pytest.approx(200.0 * depth)
        # Placed by height on warm ground, as the ensemble mean's snow is.
        assert snapshot.snow_placement


def test_the_start_no_longer_says_its_ground_is_bare():
    import json

    fields = json.loads(twentycrv3_authorities()["mapping"].read_text(encoding="utf-8"))["fields"]
    assert "snow_depth" in fields and "sea_ice_fraction" in fields
