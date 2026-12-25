"""A start and its edges hold the cloud and rain the source publishes.

The breakage this prevents: GFS writes cloud water, cloud ice, rain, snow and
graupel on every lead, and a run from it started with a clear sky and let
nothing but vapour in through its edges, because WPS's Vtable.GFS has no row
for them.
"""
from __future__ import annotations

import json
from datetime import datetime
import hashlib

import numpy as np
import pytest

from woof import gfs_direct
from woof.gfs_direct import _PRESSURE_LEVELS_HPA, _THREE_D, _TWO_D, _load_bridge_snapshots

SPECIES = ("QC", "QI", "QR", "QS", "QG")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _decode(tmp_path, *, row, species=()):
    """A bridge decode of two leads on a 4 x 2 grid, with ``species`` arrays."""
    root = tmp_path / "decoded"
    root.mkdir()
    lines = ["hour\tvariable\tbytes\tsha256\tfilename"]
    for hour in (0, 3):
        folder = root / f"f{hour:03d}"
        folder.mkdir()
        for index, name in enumerate((*_THREE_D, *species, *_TWO_D)):
            shape = (2, 4) if name in _TWO_D else (21, 2, 4)
            value = np.full(shape, 1.0e-5 * (index + 1) if name in species else 1.0, "<f4")
            path = folder / f"{name}.f32le"
            value.tofile(path)
            lines.append(f"{hour}\t{name}\t{path.stat().st_size}\t{_sha(path)}\tf{hour:03d}/{name}.f32le")
    manifest = root / "decoded-sha256.tsv"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    inventory = root / "inventory.tsv"
    inventory.write_text("inventory\n", encoding="utf-8")
    grib = tmp_path / "lead.grib2"
    grib.write_bytes(b"GRIB")
    ladder = ",".join(str(int(level * 100)) for level in _PRESSURE_LEVELS_HPA)
    (root / "gate.tsv").write_text(
        "status\tPASS\nschema\tgpuwm-gfs-grib2-bridge-v1\ncycle\t2026-07-20 00:00:00\n"
        f"forecast_hours\t0,3\npressure_levels_pa\t{ladder}\n"
        + (f"hydrometeors\t{row}\n" if row is not None else "")
        + "nx\t4\nny\t2\nlat1\t20\nlon1\t250\ndx\t0.25\ndy\t0.25\nlat2\t20.25\nlon2\t250.75\n"
        "num_data_points\t8\noriginating_center\t7\nmaster_table_version\t2\nlocal_table_version\t1\n"
        "forecast_generating_process_ids\t0:81,3:96\nland_mask_parameter\t0\n"
        "invariant_fields\tSOURCE_OROGRAPHY,LANDSEA\ninvariant_fingerprint_fnv1a64\ta:b\n"
        f"source_sha256\t0:{_sha(grib)},3:{_sha(grib)}\ninventory_sha256\t{_sha(inventory)}\n"
        f"decoded_manifest_sha256\t{_sha(manifest)}\n", encoding="utf-8")
    return _load_bridge_snapshots(root, datetime(2026, 7, 20), ((0, grib), (3, grib)))


def test_a_gfs_lead_hands_its_cloud_and_rain_to_the_start(tmp_path):
    snapshots = _decode(tmp_path, row=",".join(f"{name}:21" for name in SPECIES), species=SPECIES)
    for snapshot in (snapshots[0], snapshots[1:][0]):
        assert snapshot.analyzed_species == SPECIES
        for index, name in enumerate(SPECIES):
            assert snapshot.fields[name].shape == (21, 2, 4)
            assert np.allclose(snapshot.fields[name], 1.0e-5 * (index + 6))


@pytest.mark.parametrize("row, said", [("none", "Fetch them again"), (None, "older than this woof")])
def test_a_gfs_lead_without_cloud_starts_clear_and_says_so(tmp_path, capsys, row, said):
    snapshot = _decode(tmp_path, row=row)[0]
    assert not snapshot.analyzed_species
    assert not set(SPECIES) & set(snapshot.fields)
    gfs_direct._announce_hydrometeors(snapshot.analyzed_species)
    text = capsys.readouterr().err
    assert "clear sky" in text and said in text


def test_the_gfs_fetch_takes_the_cloud_and_rain_records():
    from woof.fetch import GFS_SUBSET_RECORD_COUNT, container_record_count, gfs_record_selection
    from tools import download_gfs_native_subset as transport

    assert {"var_CLWMR", "var_ICMR", "var_RWMR", "var_SNMR", "var_GRLE"} <= set(
        transport.nomads_variables("gfs"))
    ladder = tuple(float(level) for level in transport.PRESSURE_LEVELS_HPA)
    assert container_record_count("gfs", ladder) == GFS_SUBSET_RECORD_COUNT == 21 * 10 + 21
    # 70 hPa carries no hydrometeor record, 50 hPa carries all five.
    assert container_record_count("gfs", (50.0, 70.0) + ladder) == GFS_SUBSET_RECORD_COUNT + 10 + 5
    names = "|".join(pair[0] for pair in gfs_record_selection("gfs", ladder)["select"])
    assert all(name in names for name in ("CLMR", "ICMR", "RWMR", "SNMR", "GRLE"))


def test_crops_fetched_without_the_cloud_are_refused_by_name(tmp_path):
    """Not as another model top's file, and not run as if the sky were clear."""
    import json
    from woof.fetch import Area, FETCH_MANIFEST_NAME, FETCH_MANIFEST_SCHEMA, fetch_gfs

    (tmp_path / "gfs.t00z.pgrb2.0p25.f000.subset.grib2").write_bytes(b"GRIB")
    area = Area(35.0, -105.0, 45.0, -95.0)
    (tmp_path / FETCH_MANIFEST_NAME).write_text(json.dumps({
        "schema": FETCH_MANIFEST_SCHEMA, "source": "gfs", "cycle": "2026-07-20T00:00:00Z", "area": area.as_manifest(),
        "mode": "nomads-cgi-subset", "requested_variables": ["var_HGT", "var_TMP"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="GFS crops were fetched without .*CLWMR"):
        fetch_gfs(cycle=datetime(2026, 7, 20), hours=(0, 3), area=area, out=tmp_path,
                  progress=lambda *_: None)


def test_the_default_reads_the_source_and_strict_matching_keeps_wrf(monkeypatch):
    from woof import numerics
    from woof.boundary_fields import source_boundary_species
    from woof.case_data import gfs_preparation_policy

    monkeypatch.setattr(numerics, "_mode", "fast")
    assert gfs_preparation_policy(None)["cloud_fields"] == "source"
    assert gfs_preparation_policy(None, {"cloud_fields": "wrf"})["cloud_fields"] == "wrf"
    monkeypatch.setattr(numerics, "_mode", "strict")
    assert gfs_preparation_policy(None)["cloud_fields"] == "wrf"
    assert gfs_preparation_policy(None, {"cloud_fields": "source"})["cloud_fields"] == "source"
    assert gfs_direct._hydrometeor_environment({"cloud_fields": "wrf"}) == {"GPUWM_GFS_HYDROMETEORS": "wps"}
    assert source_boundary_species("gfs") == ("qc", "qr", "qi", "qs", "qg")


def _era5(fields, *, direct=False):
    from datetime import datetime

    from woof.ingest.grib import Era5Snapshot
    from woof.ingest.regular_netcdf import RegularNetcdfSnapshot

    kind = RegularNetcdfSnapshot if direct else Era5Snapshot
    return kind(valid_time=datetime(2026, 7, 20, 18), levels_hpa=np.array([850.0, 1000.0]),
                latitude=np.array([40.0, 40.25, 40.5]), longitude=np.array([260.0, 260.25]),
                fields={name: np.full((2, 3, 2), 1.0e-4) for name in ("T", *fields)},
                **({"analyzed_species": ()} if direct else {}))


@pytest.mark.parametrize("held", [("QC", "QI"), ("QC", "QR", "QI", "QS")])
def test_era5_cloud_and_rain_reach_the_start_and_the_edges(held):
    from woof.ingest.source_cloud import era5_cloud, snapshot_boundary_species

    taken = era5_cloud(_era5(held), "source")
    assert taken.analyzed_species == held
    assert snapshot_boundary_species(taken) == tuple(name.lower() for name in held)
    for direct, nothing in ((False, None), (True, ())):
        cleared = era5_cloud(_era5(held, direct=direct), "wrf")
        assert set(cleared.fields) == {"T"} and cleared.analyzed_species == nothing
        assert snapshot_boundary_species(cleared) == ()


def test_an_era5_file_without_cloud_says_the_start_is_clear(monkeypatch, capsys):
    from woof.ingest import source_cloud

    monkeypatch.setattr(source_cloud, "_SAID", set())
    plain = _era5(())
    assert source_cloud.era5_cloud(plain, "source") is plain
    assert "starts with a clear sky" in capsys.readouterr().err
    assert source_cloud.era5_cloud(plain, "wrf") is plain
    assert capsys.readouterr().err == ""


def test_era5_requests_name_the_cloud_and_an_earlier_file_still_serves():
    from datetime import datetime

    from woof import era5_arco, fetch
    from woof.ingest.grib import _native_canonical_name

    area = fetch.Area(30.0, -110.0, 45.0, -90.0)
    asked = fetch.era5_request_template(cycle=datetime(2026, 7, 20, 18), hours=6, area=area, cadence=6)
    text = json.dumps(asked)
    for name in ("specific_cloud_liquid_water_content", "specific_cloud_ice_water_content",
                 "specific_rain_water_content", "specific_snow_water_content"):
        assert name in text
    rows = [{"output": name} for name in (*era5_arco._PRESSURE.values(), *era5_arco._SURFACE.values())]
    assert {"QC", "QI"} <= {row["output"] for row in rows}
    earlier = [{row["output"] for row in value["native_request"]["fields"]}
               for value in era5_arco._earlier_requests({"native_request": {"fields": rows}})]
    whole = {row["output"] for row in rows}
    assert earlier == [whole - {"QC", "QI"}, whole - {"QC", "QI", "SNOW_DEN"}]
    record = {"center": 98, "table_version": 128, "level_type": 100, "level": 850}
    assert [_native_canonical_name({**record, "parameter": number}, {}) for number in (246, 247, 75, 76)] == [
        "QC", "QI", "QR", "QS"]
    assert _native_canonical_name({**record, "table_version": 228, "parameter": 246}, {}) is None


def test_era5_cloud_a_shade_below_zero_is_none():
    """ERA5's packing leaves cloud ice down to -1.5e-11 kg/kg; the start refuses a negative mass, and a run stopped there."""
    from woof.ingest.source_cloud import era5_cloud

    raw = _era5(("QC", "QI"))
    ice = np.array(raw.fields["QI"]); ice.flat[0] = -1.4551915228366852e-11; ice.flat[1] = np.nan
    taken = era5_cloud(raw.with_fields({"QI": ice}), "source")
    assert taken.fields["QI"].flat[0] == 0.0 and np.isnan(taken.fields["QI"].flat[1])
    np.testing.assert_array_equal(taken.fields["QI"].ravel()[2:], ice.ravel()[2:])
    np.testing.assert_array_equal(taken.fields["QC"], raw.fields["QC"])
    assert taken.analyzed_species == ("QC", "QI")


def test_the_gfs_receipt_names_the_masses_its_files_held(tmp_path):
    """Files of an earlier woof hold no cloud; the run said so and its receipt named all five masses."""
    from woof import gfs_direct

    def words(row, fields="source"):
        (tmp_path / "gate.tsv").write_text(
            f"status\tPASS\nschema\t{gfs_direct.BRIDGE_SCHEMA}\nhydrometeors\t{row}\n")
        return gfs_direct._hydrometeor_words({"cloud_fields": fields}, tmp_path / "gate.tsv")

    assert words("none").startswith("zero: these files hold no cloud water")
    assert words("QC:3,QI:3,QR:3,QS:3,QG:3").startswith("GFS cloud water, cloud ice, rain, snow and graupel")
    assert words("QC:3") == "GFS QC, at the start and on every boundary frame; the others zero"
    assert words("none", "wrf").startswith("explicit zero")
