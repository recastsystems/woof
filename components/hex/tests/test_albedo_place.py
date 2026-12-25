"""The ground and snow albedo lie on their MODIS pixels in a plain run and where MPAS-A puts them in exact mode
(woof.hex.albedo_place, finding AL1)."""
import json
from pathlib import Path
import struct
import subprocess

import netCDF4
import numpy as np
import pytest

from woof.hex import albedo_place, correct_mode, prep_store, static_cache

GRID = "ab" * 32
N = 24
LAND = np.arange(N) % 4 != 0


def fields():
    """Native's two fields and how far the centred ones are from them, in per cent."""
    months = 12.0 + (np.arange(N * 12) * 37 % 211).reshape(N, 12) * 0.05
    snow = 35.0 + np.arange(N) * 1.3
    return months, snow, ((np.arange(N * 12) * 13 % 97).reshape(N, 12) - 48) * 0.021, (np.arange(N) * 7 % 19 - 9) * 0.31


def table(path: Path, grid: str = GRID) -> Path:
    """The packed forms, written from the format alone (static_builder/albedo_place.rs)."""
    import hashlib
    months, snow, shift, snow_shift = fields()
    steps = np.round(shift[LAND] / 1.0e-3).astype(np.int16)
    planes = [np.round(months[LAND, 6] / 1.3e-3).astype(np.uint16), np.round(snow[LAND] / 1.3e-3).astype(np.uint16),
              np.round(snow_shift[LAND] / 1.0e-3).astype(np.int16).view(np.uint16)]
    planes += [(steps[:, m] - (steps[:, m - 1] if m else 0)).astype(np.int16).view(np.uint16) for m in range(12)]
    header = json.dumps(dict(schema="rw-mpas-albedo-places/v1", n_cells=N, land_cells=int(LAND.sum()), supersample=3,
                             landmask_sha256=hashlib.sha256(LAND.astype(np.uint8).tobytes()).hexdigest(),
                             grid_sha256=grid)).encode()
    body = b"".join((p & 255).astype(np.uint8).tobytes() + (p >> 8).astype(np.uint8).tobytes() for p in planes)
    path.write_bytes(b"RWALBPL1" + struct.pack("<I", len(header)) + header + body)
    return path


def start(path: Path, *, centred: bool = False, sea_ice: int | None = None) -> Path:
    """A start on the 1st of July-like date: its background albedo is the months' own interpolation."""
    months, snow, shift, snow_shift = fields()
    if centred:
        months, snow = months + shift, snow + snow_shift
    months = np.where(LAND[:, None], months, 8.0)
    snow = np.where(LAND, snow, 8.0) / 100
    if sea_ice is not None:
        snow[sea_ice] = 0.75
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as data:
        for name, size in (("Time", None), ("nCells", N), ("nMonths", 12), ("maxEdges", 6), ("StrLen", 64)):
            data.createDimension(name, size)
        data.setncattr("rw_static_provenance_json", json.dumps({"grid_sha256": GRID}))
        if centred:
            data.setncattr(albedo_place.ATTRIBUTE, albedo_place.CENTRED)
        put = lambda name, kind, dims, values: data.createVariable(name, kind, dims).__setitem__(slice(None), values)
        put("albedo12m", "f4", ("nCells", "nMonths"), months)
        put("snoalb", "f4", ("nCells",), snow)
        put("landmask", "i4", ("nCells",), LAND.astype(np.int32))
        put("cellsOnCell", "i4", ("nCells", "maxEdges"), np.zeros((N, 6), np.int32))
        put("xCell", "f8", ("nCells",), np.arange(N, dtype=float))
        data.createVariable("xtime", "S1", ("Time", "StrLen"))[0] = np.array(
            list("2026-07-16_12:00:00".ljust(64)), dtype="S1")
        data.createVariable("sfc_albbck", "f4", ("Time", "nCells"))[0] = np.where(LAND, np.nan, 0.08)
    return path


def test_a_plain_run_asks_for_the_right_place_and_exact_mode_for_mpas_a_s():
    assert albedo_place.wanted_form("correct") == albedo_place.CENTRED
    assert albedo_place.wanted_form("exact") == albedo_place.NATIVE
    assert albedo_place.wanted_form("correct", ("AL1",)) == albedo_place.NATIVE
    # Every route can skip it by name: the start is read by all of them.
    assert "AL1" in correct_mode.known_findings()
    assert "AL1" in correct_mode.route_findings("arwen-column")
    assert correct_mode.validate("correct", ("AL1",)) == ("correct", ("AL1",))


def test_a_start_that_says_nothing_holds_mpas_a_s_places(tmp_path):
    assert albedo_place.declared_form(start(tmp_path / "old.nc")) == albedo_place.NATIVE
    assert albedo_place.declared_form(start(tmp_path / "new.nc", centred=True)) == albedo_place.CENTRED


def test_a_start_in_the_wanted_form_costs_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(albedo_place, "place", lambda *a, **k: pytest.fail("a side file was made for nothing"))
    said = []
    for centred, mode in ((True, "correct"), (False, "exact")):
        path = start(tmp_path / f"{mode}.nc", centred=centred)
        correct_mode.reset_run_record()
        assert albedo_place.with_places([path], mode, (), tmp_path / "s", log=said.append) == ([path], None)
        # The run's receipt says which form it read.
        receipt = correct_mode.run_record(mode)
        assert receipt["applied"] == (["AL1"] if centred else []) and ("start" in receipt) is centred
    assert len(said) == 1 and "MPAS-A's places" in said[0]


def builder():
    """An rw_mpas_static that carries the tool, or a skip."""
    from woof.hex import engines
    try:
        exe = engines.resolve(engines.STATIC)
    except engines.EngineRefusal as error:
        pytest.skip(f"no rw_mpas_static here: {str(error).splitlines()[0]}")
    if not albedo_place._speaks(Path(exe)):
        pytest.skip(f"{exe} predates albedo-place")
    return exe


@pytest.mark.parametrize("centred, mode", [(False, "correct"), (True, "exact")])
def test_a_start_in_the_other_form_is_given_the_run_s_own(tmp_path, monkeypatch, centred, mode):
    """THE BREAKAGE THIS PREVENTS: every start and published static made before hex 0.7.15 holds both fields 1.85 km
    south-east of their place, and a plain run read them there."""
    exe = builder()
    monkeypatch.setenv("GPUWM_WPS_GEOG", str(tmp_path / "none"))
    table(tmp_path / "mesh.bin")
    path = start(tmp_path / "init.nc", centred=centred, sea_ice=5)
    later = tmp_path / "restart-surface.nc"
    later.write_bytes(b"CDF\x01" + bytes(28))
    said = []
    correct_mode.reset_run_record()
    sources, record = albedo_place.with_places([path, later], mode, (), tmp_path / "scratch", log=said.append,
                                               builder=exe, tables=tmp_path)
    # The file is read right after the start, so a source read later keeps the last word.
    assert sources == [path, Path(record["file"]), later]
    assert record["held"] == ("centred" if centred else "native") and record["forms_from"] == "table"
    receipt = correct_mode.run_record(mode)
    if mode == "correct":
        assert receipt["applied"] == ["AL1"] and receipt["start"]["AL1"]["fields"] == record["fields"]
    else:
        assert receipt["applied"] == [] and "start" not in receipt
    months, snow, shift, snow_shift = fields()
    sign = 0 if centred else 1
    with netCDF4.Dataset(record["file"]) as data:
        got, got_snow = np.asarray(data["albedo12m"][:]), np.asarray(data["snoalb"][:]) * 100
        assert data.getncattr(albedo_place.ATTRIBUTE) == albedo_place.wanted_form(mode)
    assert np.abs(got[LAND] - (months + sign * shift)[LAND]).max() < 1e-3
    assert (got[~LAND] == 8.0).all()
    rest = LAND & (np.arange(N) != 5)
    assert np.abs(got_snow[rest] - (snow + sign * snow_shift)[rest]).max() < 1.5e-3
    assert got_snow[5] == 75.0  # sea ice, written by the init
    assert len(said) == 1 and said[0].startswith("ALBEDO")
    # The next rank, member or segment reads the same file.
    monkeypatch.setattr(albedo_place, "place", lambda *a, **k: pytest.fail("made twice"))
    again, _ = albedo_place.with_places(sources, mode, (), tmp_path / "scratch", log=said.append)
    assert again == sources and len(said) == 1


def geography(root: Path, *names: str) -> Path:
    for name in names:
        (root / name).mkdir(parents=True)
        (root / name / "index").write_text("type=continuous\n")
    return root


@pytest.mark.parametrize("mode, on_a_published_mesh, moves", [
    ("correct", False, True), ("correct", True, False), ("exact", True, True), ("exact", False, True)])
def test_the_drag_statistics_follow_except_on_a_published_mesh(tmp_path, monkeypatch, mode, on_a_published_mesh, moves):
    """THE BREAKAGE THIS PREVENTS: MPAS-A takes a cell's drag statistics from terrain 0.9 to 1.4 km north and east of it,
    a quarter of the standard deviation at 3 km. A start with its own static gets them around the cell; a published mesh
    keeps the ones it was published with, whether or not the machine holds the terrain."""
    monkeypatch.setattr(albedo_place, "_speaks", lambda exe: True)
    if on_a_published_mesh:
        table(tmp_path / "mesh.bin")
    argv = []

    def run(words, **_):
        argv.extend(words)
        receipt, out = (Path(words[words.index(name) + 1]) for name in ("--receipt", "--out"))
        out.write_bytes(b"side")
        shift = dict(changed=7, shift_rms_percent=0.1, shift_max_percent=1.0)
        receipt.write_text(json.dumps(dict(
            held="native", fields=dict(albedo12m=shift, snoalb=shift), background_changed=7, forms_from="geography",
            output_path=str(out), drag=None if "--keep-drag" in words else dict(
                cells=N, changed=N, held_neither=0, var2d_shift_rms_m=3.6, var2d_rms_m=14.0))))
        return subprocess.CompletedProcess(words, 0, "", "")

    said = []
    correct_mode.reset_run_record()
    geog = geography(tmp_path / "geog", *albedo_place.DATASETS, *albedo_place.DRAG_DATASETS)
    path = start(tmp_path / "init.nc", centred=mode == "exact")
    _, record = albedo_place.with_places([path], mode, (), tmp_path / "s", log=said.append, builder="rw_mpas_static",
                                         tables=tmp_path, geog=geog, run=run)
    assert ("--keep-drag" in argv) is not moves
    assert (record["drag"] is not None) is moves and any(line.startswith("DRAG") for line in said) is moves


def test_a_machine_without_the_terrain_says_that_the_drag_statistics_stay(tmp_path, monkeypatch):
    monkeypatch.setattr(albedo_place, "_speaks", lambda exe: True)

    def run(words, **_):
        receipt, out = (Path(words[words.index(name) + 1]) for name in ("--receipt", "--out"))
        out.write_bytes(b"side")
        shift = dict(changed=7, shift_rms_percent=0.1, shift_max_percent=1.0)
        receipt.write_text(json.dumps(dict(held="native", fields=dict(albedo12m=shift, snoalb=shift), drag=None,
                                           background_changed=7, forms_from="geography", output_path=str(out))))
        return subprocess.CompletedProcess(words, 0, "", "")

    said = []
    correct_mode.reset_run_record()
    geog = geography(tmp_path / "geog", *albedo_place.DATASETS)
    _, record = albedo_place.with_places([start(tmp_path / "init.nc")], "correct", (), tmp_path / "s", log=said.append,
                                         builder="rw_mpas_static", tables=tmp_path, geog=geog, run=run)
    assert "topo_gmted2010_30s and landuse_30s" in record["drag_kept"]
    assert said[-1].startswith("DRAG") and "keep the start's boxes" in said[-1]


def test_the_published_forms_leave_no_land_cell_nearly_black():
    """THE BREAKAGE THIS PREVENTS: MPAS-A counts a water sample as 0.08 % of albedo, so a land cell on a coast was too
    dark: the darkest July land albedo of the published 60 km mesh was 5.0 %, with the water left out it is 7.7."""
    for path in albedo_place.TABLES.glob("*.bin"):
        raw = path.read_bytes()
        size = int.from_bytes(raw[8:12], "little")
        cells = json.loads(raw[12:12 + size])["land_cells"]
        planes = np.frombuffer(raw, np.uint8, offset=12 + size).reshape(15, 2, cells).astype(np.uint16)
        words = planes[:, 0] | planes[:, 1] << 8
        july = words[0] * 1.3e-3
        shift = np.cumsum(words[3:].astype(np.int16), axis=0, dtype=np.int16)[6] * 1.0e-3
        assert (july + shift).min() > july.min() + 1.0, path.name
        # Without the water rule the largest change is that of the place alone, under 1.3 % at 60 km and coarser.
        assert shift.max() > 5.0, path.name


def test_a_run_that_cannot_make_the_file_goes_on_and_names_the_gap(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(albedo_place, "_speaks", lambda exe: True)
    path = start(tmp_path / "init.nc")
    correct_mode.reset_run_record()
    monkeypatch.setattr("woof.hex.mesh_point.resolve_geog", lambda explicit: tmp_path / "none")
    with pytest.warns(Warning):
        sources, record = albedo_place.with_places([path], "correct", (), tmp_path / "s", builder="rw_mpas_static",
                                                   tables=tmp_path)
    assert sources == [path] and "albedo_modis" in record["gap"]
    receipt = correct_mode.run_record("correct")
    assert receipt["applied"] == [] and [row["finding"] for row in receipt["gaps"]] == ["AL1"]
    text = capsys.readouterr().err
    assert "AL1 NOT APPLIED" in text and "woof fetch-geog --datasets albedo_modis,maxsnowalb_modis" in text


def test_the_packed_table_is_found_by_its_grid_and_no_other(tmp_path):
    path = start(tmp_path / "init.nc")
    assert albedo_place.table_for(path, tmp_path) is None
    table(tmp_path / "a.bin", grid="cd" * 32)
    assert albedo_place.table_for(path, tmp_path) is None
    assert albedo_place.table_for(path, table(tmp_path / "b.bin").parent) == tmp_path / "b.bin"


def test_the_packed_table_follows_the_land_that_the_start_was_given(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: albedo_place.table_with_land. The published 30 km globe has 19 land cells more than its
    file says (published_static), and the builder takes a table for one land mask only."""
    from woof.hex import published_static
    # A machine that holds the geography makes the new cell's months from it and needs the whole mesh for that.
    monkeypatch.setenv("GPUWM_WPS_GEOG", str(tmp_path))
    path, packed, out = start(tmp_path / "init.nc"), table(tmp_path / "a.bin"), tmp_path / "wide.bin"
    assert albedo_place.table_with_land(packed, path, out) == packed and not out.exists()
    wet = int(np.flatnonzero(~LAND)[0])
    with netCDF4.Dataset(path, "r+") as data:
        data["landmask"][wet] = 1
    assert albedo_place.table_with_land(packed, path, out) == packed  # no row explains this land: the builder refuses it
    row = {"cells": [{"cell": wet, "fields": {"landmask": 1}}]}
    monkeypatch.setattr(published_static, "table", lambda *a: {"mesh": row})
    assert albedo_place.table_with_land(packed, path, out) == out

    def read(file):
        raw = file.read_bytes()
        size = int.from_bytes(raw[8:12], "little")
        return json.loads(raw[12:12 + size]), np.frombuffer(raw, np.uint8, offset=12 + size).reshape(30, -1)
    (before, old), (after, new) = read(packed), read(out)
    place = int(LAND[:wet].sum())
    assert after["land_cells"] == before["land_cells"] + 1 == new.shape[1] and not new[:, place].any()
    assert (np.delete(new, place, axis=1) == old).all()
    exe = builder()  # what follows needs the built program: it takes the wider table and leaves the new cell alone
    record = albedo_place.place(path, "centred", tmp_path / "side.nc", builder=exe, geog=tmp_path, tables=tmp_path)
    if "grid has no" in record.get("gap", ""):
        pytest.skip("the program of 0.8 reads a whole mesh, and this made-up start is none")
    assert "gap" not in record and record["forms_from"] == "table"
    with netCDF4.Dataset(record["file"]) as side, netCDF4.Dataset(path) as given:
        assert side["albedo12m"][wet].tolist() == given["albedo12m"][wet].tolist()
        assert side["albedo12m"][:][LAND].tolist() != given["albedo12m"][:][LAND].tolist()


def test_the_published_meshes_have_their_tables():
    """The four meshes with a ready static run without the geography, so the package must hold both their forms."""
    rows = json.loads((albedo_place.TABLES.parent / "global-runs.v1.json").read_text(encoding="utf-8"))["meshes"]
    ready = {row["grid_sha256"] for row in rows.values() if (row.get("static") or {}).get("url")}
    held = set()
    for path in albedo_place.TABLES.glob("*.bin"):
        raw = path.read_bytes()
        size = int.from_bytes(raw[8:12], "little")
        header = json.loads(raw[12:12 + size])
        assert raw[:8] == albedo_place.TABLE_MAGIC and len(raw) == 12 + size + 30 * header["land_cells"]
        held.add(header["grid_sha256"])
    assert ready == held and len(held) == 4


def test_the_two_forms_never_share_a_stored_static(tmp_path):
    """THE BREAKAGE THIS PREVENTS: a store or cache filled by 0.7.14 goes on serving its statics to plain runs, or an
    exact run is handed a centred one."""
    grid = tmp_path / "grid.nc"
    grid.write_bytes(b"g")
    geog = tmp_path / "geog"
    for slot, names in prep_store.GEOG_DATASETS:
        (geog / names[0]).mkdir(parents=True)
        (geog / names[0] / "index").write_text(slot)
    exe = tmp_path / "rw_mpas_static"
    exe.write_bytes(b"x")
    base = [str(exe), "--grid", str(grid), "--geog", str(geog), "--out", str(tmp_path / "s.nc")]
    plain = prep_store.static_request(base, {})
    exact = prep_store.static_request([*base, "--native-subpixels"], {})
    assert plain[0] != exact[0]
    assert plain[1]["options"]["subpixels"] == "centred, with albedo and drag boxes, repaired at 180 degrees"
    assert "subpixels" not in exact[1]["options"]  # the key an older static was stored under: it is that file
    terrain = prep_store.static_request([*base, "--terrain-only"], {})
    assert "subpixels" not in terrain[1]["options"]
    assert static_cache._options(["--native-subpixels"]) != static_cache._options([])


def test_the_region_door_makes_mpas_a_s_static_for_an_exact_run():
    assert albedo_place.builder_words(["--physics-mode", "exact"]) == ["--native-subpixels"]
    assert albedo_place.builder_words(["--physics-mode=exact"]) == ["--native-subpixels"]
    assert albedo_place.builder_words([]) == albedo_place.builder_words(None) == []
