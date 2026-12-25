"""The statics corridor: sealed child-resolution statics for prepared
moving nests (woof.static.corridor).

THE ESSENTIAL TEST here is crop-vs-direct bit-identity: a footprint
cropped out of the parent-extent corridor must equal, byte for byte, the
statics built directly for that footprint from the same geography --
the same ``identical source + identical cells = identical bytes``
invariant the relocation machinery asserts at every move.  It runs
against a fully synthetic WPS_GEOG tree that exercises the build's
distinct code paths (grid-cell accumulation on a fine source, the
categorical pixel-count path, the interpolation sequences on a coarse
global source, and the halo'd terrain smoother), and the instrument is
validated by planting a single-ULP perturbation and watching it caught.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from woof.static.build import _DEFAULT_GEOG_DIRS
import pytest

import woof.static.corridor as corridor_module
from woof.static.build import GeogSelection, build_static
from woof.native_wrf_contract import NATIVE_STATIC_REQUIRED
from woof.static.corridor import (
    CORRIDOR_BYTES_PER_CELL,
    CORRIDOR_PLANES_PER_CELL,
    CORRIDOR_REBUILT_STATICS,
    ChildStaticsCorridor,
    CorridorRefusal,
    STATICS_CORRIDOR_BUILD_CONTRACT,
    STATICS_CORRIDOR_RECEIPT,
    build_child_statics_corridor,
    corridor_cost,
    corridor_footprint_statics_builder,
    corridor_geometry,
    corridor_grid,
    grid_identity_probes,
    load_child_statics_corridor,
    write_statics_corridor_set,
)
from woof.static.lambert import LambertGrid


# ---------------------------------------------------------------------------
# Synthetic WPS_GEOG: every default dataset the build resolves, tiny
# ---------------------------------------------------------------------------

def _write_index(dirpath: Path, **kv) -> dict:
    lines = [f"{key} = {value}" for key, value in kv.items()
             if value is not None]
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / "index").write_text("\n".join(lines) + "\n",
                                   encoding="utf-8")
    return kv


def _write_tiles(dirpath: Path, data: np.ndarray, kv: dict) -> None:
    nz, nyg, nxg = data.shape
    tx, ty = int(kv["tile_x"]), int(kv["tile_y"])
    signed = str(kv.get("signed", "no")).lower() in ("yes", "true")
    ws = int(kv["wordsize"])
    base = {1: "i1", 2: "i2", 4: "i4"}[ws]
    if not signed:
        base = "u" + base[1:]
    dt = np.dtype(">" + base) if ws > 1 else np.dtype(base)
    for ys in range(1, nyg + 1, ty):
        for xs in range(1, nxg + 1, tx):
            tile = data[:, ys - 1:ys - 1 + ty, xs - 1:xs - 1 + tx]
            name = (f"{xs:05d}-{xs + tx - 1:05d}."
                    f"{ys:05d}-{ys + ty - 1:05d}")
            tile.astype(dt).tofile(dirpath / name)


def _fine_regional(kv_extra=None):
    """445 m pixels centered on the test domain (gcell-eligible)."""
    kv = dict(projection="regular_ll", dx=0.004, dy=0.004,
              known_x=1.0, known_y=1.0, known_lat=33.5, known_lon=-98.5,
              tile_x=250, tile_y=250)
    kv.update(kv_extra or {})
    return kv, 750, 750


def _coarse_global(nz=1, kv_extra=None):
    """1-degree global pixels (interpolation-sequence paths)."""
    kv = dict(projection="regular_ll", dx=1.0, dy=1.0,
              known_x=1.0, known_y=1.0, known_lat=-89.5, known_lon=-179.5,
              tile_x=60, tile_y=60)
    if nz > 1:
        kv["tile_z"] = nz
    kv.update(kv_extra or {})
    return kv, 360, 180


def _synthetic_wps_geog(root: Path, *, regional_size=750) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    yy_ = lambda nyg, nxg, nz: np.meshgrid(  # noqa: E731
        np.arange(nz), np.arange(1, nyg + 1), np.arange(1, nxg + 1),
        indexing="ij")

    # terrain: fine, continuous, signed int16 metres
    kv, nxg, nyg = _fine_regional(dict(
        type="continuous", signed="yes", wordsize=2, tile_z=1,
        units='"meters MSL"'))
    nxg = nyg = regional_size
    kv = _write_index(root / "topo_gmted2010_30s", **kv)
    z, y, x = yy_(nyg, nxg, 1)
    _write_tiles(root / "topo_gmted2010_30s",
                 (37 * x + 91 * y) % 1500 + 3 * ((x * y) % 7), kv)

    # landuse: fine, categorical 1..21 with water blocks (category 17)
    kv, nxg, nyg = _fine_regional(dict(
        type="categorical", category_min=1, category_max=21,
        wordsize=1, tile_z=1,
        mminlu='"MODIFIED_IGBP_MODIS_NOAH"', iswater=17, islake=21,
        isice=15, isurban=13))
    nxg = nyg = regional_size
    kv = _write_index(root / "modis_landuse_20class_30s_with_lakes", **kv)
    z, y, x = yy_(nyg, nxg, 1)
    landuse = 1 + (3 * x + 5 * y) % 21
    water = ((x // 40) + (y // 40)) % 5 == 0
    landuse = np.where(water, 17, landuse)
    _write_tiles(root / "modis_landuse_20class_30s_with_lakes", landuse, kv)

    # soils: coarse global categorical 1..16
    for name in (_DEFAULT_GEOG_DIRS["soil_top"], _DEFAULT_GEOG_DIRS["soil_bottom"]):
        kv, nxg, nyg = _coarse_global(kv_extra=dict(
            type="categorical", category_min=1, category_max=16,
            wordsize=1, tile_z=1))
        kv = _write_index(root / name, **kv)
        z, y, x = yy_(nyg, nxg, 1)
        _write_tiles(root / name, 1 + (2 * x + y) % 16, kv)

    # monthly continuous climatologies, coarse global
    monthly = (
        ("greenfrac_fpar_modis", 12, 0.01, 100),
        ("lai_modis_10m", 12, 0.1, 60),
        ("albedo_modis", 12, 1.0, 30),
        ("maxsnowalb_modis", 1, 1.0, 80),
        (_DEFAULT_GEOG_DIRS["soil_temperature"], 1, 1.0, 300),
    )
    for name, nz, scale, span in monthly:
        kv, nxg, nyg = _coarse_global(nz=nz, kv_extra=dict(
            type="continuous", signed="yes", wordsize=2,
            scale_factor=scale))
        kv = _write_index(root / name, **kv)
        z, y, x = yy_(nyg, nxg, nz)
        _write_tiles(root / name, (x + 2 * y + 5 * z) % span + 1, kv)
    return root


def _parent_grid() -> LambertGrid:
    return LambertGrid(
        ref_lat=35.0, ref_lon=-97.0, truelat1=30.0, truelat2=60.0,
        stand_lon=-97.0, dx=6000.0, dy=6000.0, e_we=11, e_sn=11)


_REF_I = _REF_J = 4
_RATIO = 3
_CHILD_EWE = 10  # nx = 9 child cells


def _child_dc(i_parent_start=_REF_I, j_parent_start=_REF_J):
    return SimpleNamespace(
        grid_id=2, parent_id=1, parent_grid_ratio=_RATIO,
        i_parent_start=i_parent_start, j_parent_start=j_parent_start,
        run=SimpleNamespace(nx=_CHILD_EWE - 1, ny=_CHILD_EWE - 1))


def _parent_run():
    return SimpleNamespace(nx=10, ny=10)


def _reference_grid():
    return _parent_grid().nest(_REF_I, _REF_J, _RATIO,
                               _CHILD_EWE, _CHILD_EWE)


def _catalog(root: Path, tmp_path: Path):
    namelist = tmp_path / "namelist.wps"
    if not namelist.exists():
        namelist.write_text(
            "&share\n max_dom = 2,\n/\n&geogrid\n/\n", encoding="utf-8")
    files = [SimpleNamespace(path=namelist, role="wps_namelist")]
    files.extend(
        SimpleNamespace(path=root / name / "index", role="geog_index")
        for name in ("topo_gmted2010_30s",
                     "modis_landuse_20class_30s_with_lakes"))
    return SimpleNamespace(files=tuple(files))


@pytest.fixture(scope="module")
def geog_root(tmp_path_factory) -> Path:
    return _synthetic_wps_geog(tmp_path_factory.mktemp("wps-geog"))


@pytest.fixture(scope="module")
def corridor_build(geog_root, tmp_path_factory):
    catalog = _catalog(geog_root, tmp_path_factory.mktemp("catalog"))
    return build_child_statics_corridor(
        child_dc=_child_dc(), parent_run=_parent_run(),
        reference_grid=_reference_grid(), static_catalog=catalog)


def test_dust_corridor_crop_equals_direct_rust_sampling(tmp_path):
    """A moved dust process consumes sealed fine-grid source bytes."""
    from woof.chem_table import catalog as chem_catalog
    from woof.core.chem_statics import static_specs
    from woof.static.extra_fields import build_extra_fields

    root = _synthetic_wps_geog(tmp_path / "dust-geog")
    for name, nz in (("erod", 3), ("clayfrac_5m", 1), ("sandfrac_5m", 1)):
        kv, nxg, nyg = _coarse_global(nz=nz, kv_extra=dict(
            type="continuous", signed="yes", wordsize=2, scale_factor=0.01))
        kv = _write_index(root / name, **kv)
        z, y, x = np.meshgrid(np.arange(nz), np.arange(nyg),
                              np.arange(nxg), indexing="ij")
        _write_tiles(root / name, 1 + (x + 2 * y + 5 * z) % 50, kv)
    child = _child_dc()
    child.run.chem_sets = "dust"
    build = build_child_statics_corridor(
        child_dc=child, parent_run=_parent_run(),
        reference_grid=_reference_grid(), static_catalog=_catalog(root, tmp_path))
    directory = tmp_path / "sealed-dust"
    receipt = write_statics_corridor_set(directory, [build])
    corridor = load_child_statics_corridor(
        directory, expected_set_receipt=receipt, grid_id=2, child_dc=child,
        parent_run=_parent_run(), reference_grid=_reference_grid())
    cost = corridor_cost(child, _parent_run())
    assert cost["host_bytes"] == build.entry["host_bytes"]
    assert cost["planes_per_cell"] == CORRIDOR_PLANES_PER_CELL + 5
    selection = GeogSelection.fallback(root)
    specs = static_specs(chem_catalog(), selection)
    for ip, jp in ((_REF_I, _REF_J), (1, 1), (8, 8), (2, 6), (7, 3)):
        grid = _reference_grid().translated(
            (ip - _REF_I) * _RATIO, (jp - _REF_J) * _RATIO)
        direct = build_extra_fields(grid, root, specs)
        cropped = corridor.crop(ip, jp)
        for name in ("EROD", "CLAYFRAC", "SANDFRAC"):
            assert cropped[name].dtype == direct[name].dtype
            assert cropped[name].shape == direct[name].shape
            assert cropped[name].tobytes() == direct[name].tobytes(), (
                name, ip, jp)


@pytest.mark.parametrize("missing", ["EROD", "CLAYFRAC", "SANDFRAC"])
def test_dust_corridor_refuses_partial_static_inventory(corridor_build, missing):
    fields = dict(corridor_build.fields)
    ny = int(corridor_build.entry["corridor_ny"])
    nx = int(corridor_build.entry["corridor_nx"])
    fields.update(EROD=np.zeros((3, ny, nx)),
                  CLAYFRAC=np.zeros((ny, nx)), SANDFRAC=np.zeros((ny, nx)))
    del fields[missing]
    with pytest.raises(CorridorRefusal, match="chemistry fields are incomplete"):
        corridor_module._validate_corridor_fields(fields, corridor_build.entry)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def test_corridor_geometry_covers_the_whole_parent():
    geometry = corridor_geometry(_child_dc(), _parent_run())
    assert geometry["corridor_nx"] == 30 and geometry["corridor_ny"] == 30
    assert geometry["origin_translation_child_cells"] == [-9, -9]
    # Every placement that keeps the child inside the parent crops
    # inside the corridor: (ip-1)*ratio + nx <= corridor_nx.
    assert (8 - 1) * 3 + 9 == geometry["corridor_nx"] - 3 + 3


def test_the_quoted_price_equals_what_the_build_actually_costs(
        corridor_build):
    """``corridor_cost`` prices a corridor nobody has built yet.

    ``woof run-plan --estimate`` shows that figure to a caller BEFORE
    the preparation runs, so it has to be the same number the sealed
    receipt reports afterwards -- not close to it.  One side is
    arithmetic on the geometry and the field inventory; the other is
    measured off the built arrays.  They are held equal here against a
    real build rather than against each other.
    """
    quoted = corridor_cost(_child_dc(), _parent_run())
    entry = corridor_build.entry

    assert quoted["cells"] == entry["cells"]
    assert quoted["host_bytes"] == entry["host_bytes"]
    assert quoted["corridor_nx"] == entry["corridor_nx"]
    assert quoted["corridor_ny"] == entry["corridor_ny"]
    # And the per-cell figure is the whole contract, not a subset that
    # happens to sum correctly for this fixture's field list.
    assert set(entry["fields"]) == set(NATIVE_STATIC_REQUIRED)
    assert (quoted["host_bytes"]
            == quoted["cells"] * CORRIDOR_BYTES_PER_CELL)


def test_a_field_added_to_the_contract_reprices_the_corridor(monkeypatch):
    """The price is counted off the contract, never restated.

    A static field added to ``NATIVE_STATIC_REQUIRED`` enlarges every
    corridor.  If the bytes-per-cell figure were a literal, the
    estimate would keep quoting the old size and a caller would size a
    disk for a corridor that no longer fits it.
    """
    import woof.static.corridor as corridor_module

    grown = tuple(NATIVE_STATIC_REQUIRED) + ("SOME_NEW_STATIC",)
    monkeypatch.setattr(corridor_module, "NATIVE_STATIC_REQUIRED", grown)
    assert (corridor_module._planes_per_cell()
            == CORRIDOR_PLANES_PER_CELL + 1)


def test_corridor_grid_is_the_reference_lattice():
    reference = _reference_grid()
    geometry = corridor_geometry(_child_dc(), _parent_run())
    grid = corridor_grid(reference, geometry)
    assert grid.e_we == 31 and grid.e_sn == 31
    # Corridor cell (10, 10) IS reference cell (1, 1): same bytes.
    lat_c, lon_c = grid.ij_to_latlon(10.0, 10.0)
    lat_r, lon_r = reference.ij_to_latlon(1.0, 1.0)
    assert float(lat_c) == float(lat_r) and float(lon_c) == float(lon_r)
    # And the corridor's first cell sits on the parent's first cell --
    # physically: the parent transform is a DIFFERENT float path, so
    # this is an alignment check, not a byte contract (the byte contract
    # is with the child lattice above, which is what statics build on).
    lat_p, lon_p = _parent_grid().ij_to_latlon(0.5 + 0.5 / 3, 0.5 + 0.5 / 3)
    lat_1, lon_1 = grid.ij_to_latlon(1.0, 1.0)
    assert abs(float(lat_1) - float(lat_p)) < 1e-10
    assert abs(float(lon_1) - float(lon_p)) < 1e-10


def test_translated_extent_override_defaults_stay_byte_inert():
    reference = _reference_grid()
    plain = reference.translated(6, 3)
    assert plain.e_we == reference.e_we and plain.e_sn == reference.e_sn
    lat_a, lon_a = plain.ij_to_latlon(2.0, 2.0)
    lat_b, lon_b = reference.ij_to_latlon(8.0, 5.0)
    assert float(lat_a) == float(lat_b) and float(lon_a) == float(lon_b)
    with pytest.raises(ValueError, match="at least one cell"):
        reference.translated(0, 0, e_we=1)


# ---------------------------------------------------------------------------
# THE ESSENTIAL TEST: crop == direct build, bitwise; instrument armed
# ---------------------------------------------------------------------------

def test_crop_equals_direct_footprint_build_bitwise(
        geog_root, corridor_build, tmp_path):
    receipt = write_statics_corridor_set(
        tmp_path / "statics-corridor", [corridor_build])
    corridor = load_child_statics_corridor(
        tmp_path / "statics-corridor", expected_set_receipt=receipt,
        grid_id=2, child_dc=_child_dc(), parent_run=_parent_run(),
        reference_grid=_reference_grid())

    reference = _reference_grid()
    selection = GeogSelection.fallback(geog_root)
    checked_fields = 0
    for ip, jp in ((_REF_I, _REF_J), (1, 1), (8, 8), (2, 6), (7, 3)):
        shift_i = (ip - _REF_I) * _RATIO
        shift_j = (jp - _REF_J) * _RATIO
        direct = build_static(reference.translated(shift_i, shift_j),
                              geog_root, selection=selection)
        crop = corridor.crop(ip, jp)
        assert sorted(crop) == sorted(direct)
        for name in sorted(direct):
            a = np.asarray(crop[name])
            b = np.asarray(direct[name])
            assert a.dtype == b.dtype and a.shape == b.shape, name
            assert a.tobytes() == b.tobytes(), (
                f"{name} differs at placement ({ip}, {jp})")
            checked_fields += 1
    assert checked_fields == 5 * 14

    # VALIDATE THE INSTRUMENT: one flipped ULP in the corridor must be
    # caught by exactly the comparison above.
    fields = dict(corridor.fields)
    tampered = np.array(fields["HGT_M"], copy=True)
    tampered[12, 17] = np.nextafter(tampered[12, 17], np.inf)
    fields["HGT_M"] = tampered
    perturbed = ChildStaticsCorridor(
        geometry=corridor.geometry, fields=fields,
        cache_sha256=corridor.cache_sha256)
    bad = perturbed.crop(_REF_I, _REF_J)  # covers corridor cell (12, 17)
    good = build_static(reference, geog_root, selection=selection)
    assert bad["HGT_M"].tobytes() != good["HGT_M"].tobytes()
    mismatches = np.flatnonzero(
        bad["HGT_M"].view(np.uint64) != good["HGT_M"].view(np.uint64))
    assert mismatches.size == 1


def test_corridor_emission_is_deterministic(corridor_build, geog_root,
                                            tmp_path):
    first = write_statics_corridor_set(tmp_path / "one", [corridor_build])
    second = write_statics_corridor_set(tmp_path / "two", [corridor_build])
    assert first == second
    assert (first["domains"]["d02"]["cache"]["sha256"]
            == second["domains"]["d02"]["cache"]["sha256"])
    assert ((tmp_path / "one" / "d02.npz").read_bytes()
            == (tmp_path / "two" / "d02.npz").read_bytes())
    assert ((tmp_path / "one" / STATICS_CORRIDOR_RECEIPT).read_bytes()
            == (tmp_path / "two" / STATICS_CORRIDOR_RECEIPT).read_bytes())


# ---------------------------------------------------------------------------
# Refusals: tamper, receipt drift, wrong tree, off-corridor crops
# ---------------------------------------------------------------------------

def _sealed(corridor_build, tmp_path):
    directory = tmp_path / "statics-corridor"
    receipt = write_statics_corridor_set(directory, [corridor_build])
    return directory, receipt


def _load(directory, receipt, **overrides):
    kwargs = dict(
        expected_set_receipt=receipt, grid_id=2, child_dc=_child_dc(),
        parent_run=_parent_run(), reference_grid=_reference_grid())
    kwargs.update(overrides)
    return load_child_statics_corridor(directory, **kwargs)


def test_load_refuses_a_tampered_cache(corridor_build, tmp_path):
    directory, receipt = _sealed(corridor_build, tmp_path)
    cache = directory / "d02.npz"
    blob = bytearray(cache.read_bytes())
    blob[-1] ^= 0x01
    cache.write_bytes(bytes(blob))
    with pytest.raises(CorridorRefusal, match="digest mismatch"):
        _load(directory, receipt)


def test_load_refuses_a_mutated_on_disk_receipt(corridor_build, tmp_path):
    directory, receipt = _sealed(corridor_build, tmp_path)
    on_disk = json.loads(
        (directory / STATICS_CORRIDOR_RECEIPT).read_text(encoding="utf-8"))
    on_disk["domains"]["d02"]["cells"] += 1
    (directory / STATICS_CORRIDOR_RECEIPT).write_text(
        json.dumps(on_disk), encoding="utf-8")
    with pytest.raises(CorridorRefusal, match="differs from the copy"):
        _load(directory, receipt)


def test_load_refuses_a_corridor_from_a_different_tree(corridor_build,
                                                       tmp_path):
    directory, receipt = _sealed(corridor_build, tmp_path)
    with pytest.raises(CorridorRefusal, match="reference_i_parent_start"):
        _load(directory, receipt, child_dc=_child_dc(i_parent_start=5))


def test_load_reverifies_a_corridor_without_a_build_contract(
        corridor_build, tmp_path):
    """The missing marker alone says nothing about these field bytes."""
    directory, receipt = _sealed(corridor_build, tmp_path)
    stale = json.loads(json.dumps(receipt))
    del stale["domains"]["d02"]["build_contract"]
    (directory / STATICS_CORRIDOR_RECEIPT).write_text(
        json.dumps(stale, indent=2, sort_keys=True), encoding="utf-8")
    sealed_child = {
        name: field[..., 9:18, 9:18].copy()
        for name, field in corridor_build.fields.items()}
    loaded = _load(directory, stale, sealed_child_statics=sealed_child)
    for name, field in corridor_build.fields.items():
        assert loaded.fields[name].tobytes() == field.tobytes()


def test_sealed_corridor_records_its_build_contract(corridor_build, tmp_path):
    _, receipt = _sealed(corridor_build, tmp_path)
    assert (receipt["domains"]["d02"]["build_contract"]
            == STATICS_CORRIDOR_BUILD_CONTRACT)


def test_load_refuses_an_uncovered_grid_id(corridor_build, tmp_path):
    directory, receipt = _sealed(corridor_build, tmp_path)
    with pytest.raises(CorridorRefusal, match="names d03"):
        _load(directory, receipt, grid_id=3)


def test_crop_refuses_off_corridor_placements(corridor_build, tmp_path):
    directory, receipt = _sealed(corridor_build, tmp_path)
    corridor = _load(directory, receipt)
    for ip, jp in ((0, 4), (4, 0), (9, 4), (4, 9)):
        with pytest.raises(CorridorRefusal, match="outside the statics"):
            corridor.crop(ip, jp)


def test_footprint_statics_builder_contract(corridor_build, tmp_path):
    directory, receipt = _sealed(corridor_build, tmp_path)
    corridor = _load(directory, receipt)
    builder = corridor_footprint_statics_builder(corridor)
    assert builder.static_provenance == CORRIDOR_REBUILT_STATICS
    assert builder.highres_applied is False
    assert corridor.cache_sha256[:12] in builder.source_label
    fields = builder(object(), _child_dc(i_parent_start=6,
                                         j_parent_start=2))
    reference = corridor.crop(6, 2)
    assert sorted(fields) == sorted(reference)
    for name in fields:
        assert fields[name].tobytes() == reference[name].tobytes()
        assert not fields[name].flags.writeable


def test_initializer_seam_requires_exactly_one_statics_source():
    from woof.ingest.relocation_init import real_relocation_initializer

    with pytest.raises(TypeError, match="exactly one statics source"):
        real_relocation_initializer(
            vertical=object(), child_config=_child_dc(),
            reference_grid=_reference_grid(),
            reference_i_parent_start=_REF_I,
            reference_j_parent_start=_REF_J)
    with pytest.raises(TypeError, match="exactly one statics source"):
        real_relocation_initializer(
            catalog=object(), statics_builder=lambda *a: {},
            vertical=object(), child_config=_child_dc(),
            reference_grid=_reference_grid(),
            reference_i_parent_start=_REF_I,
            reference_j_parent_start=_REF_J)


def test_corridor_selection_validation():
    from woof.static.corridor import validated_corridor_selection

    exp = SimpleNamespace(domains=(
        SimpleNamespace(grid_id=1, parent_id=0),
        SimpleNamespace(grid_id=2, parent_id=1),
        SimpleNamespace(grid_id=3, parent_id=2),
    ))
    assert validated_corridor_selection(exp, None) == ()
    assert validated_corridor_selection(exp, "all") == (2, 3)
    assert validated_corridor_selection(exp, (3,)) == (3,)
    with pytest.raises(ValueError, match="not child domains"):
        validated_corridor_selection(exp, (1,))
    with pytest.raises(ValueError, match="'all' or child grid ids"):
        validated_corridor_selection(exp, "some")
    single = SimpleNamespace(domains=(
        SimpleNamespace(grid_id=1, parent_id=0),))
    with pytest.raises(ValueError, match="no child domain"):
        validated_corridor_selection(single, "all")


# ---------------------------------------------------------------------------
# Bundle-gated: the same bit-identity against the REAL 30s GEOG tree
# ---------------------------------------------------------------------------

def _real_geog_root():
    root = os.environ.get("GPUWM_CASE_DATA_ROOT")
    if not root or not Path(root).is_dir():
        return None
    direct = Path(root) / "WPS_GEOG"
    if direct.is_dir():
        return direct
    staged = sorted(Path(root).glob("*/static/WPS_GEOG"))
    return staged[0] if staged else None


@pytest.mark.skipif(_real_geog_root() is None,
                    reason="GPUWM_CASE_DATA_ROOT/WPS_GEOG not present")
def test_crop_equals_direct_build_on_the_real_static_source(tmp_path):
    root = _real_geog_root()
    parent = LambertGrid(
        ref_lat=31.2, ref_lon=-89.9, truelat1=21.9, truelat2=41.9,
        stand_lon=-88.8, dx=6000.0, dy=6000.0, e_we=9, e_sn=9)
    child_dc = SimpleNamespace(
        grid_id=2, parent_id=1, parent_grid_ratio=3, i_parent_start=3,
        j_parent_start=3, run=SimpleNamespace(nx=9, ny=9))
    parent_run = SimpleNamespace(nx=8, ny=8)
    reference = parent.nest(3, 3, 3, 10, 10)
    selection = GeogSelection.fallback(root)
    geometry = corridor_geometry(child_dc, parent_run)
    fields = build_static(corridor_grid(reference, geometry), root,
                          selection=selection)
    corridor = ChildStaticsCorridor(
        geometry=geometry, fields=fields, cache_sha256="0" * 64)
    for ip, jp in ((3, 3), (1, 1), (5, 2)):
        direct = build_static(
            reference.translated((ip - 3) * 3, (jp - 3) * 3), root,
            selection=selection)
        crop = corridor.crop(ip, jp)
        for name in sorted(direct):
            assert (np.asarray(crop[name]).tobytes()
                    == np.asarray(direct[name]).tobytes()), (
                f"{name} differs at ({ip}, {jp})")


# ---------------------------------------------------------------------------
# The reach window: a corridor built over only the ground a nest can reach
# is the whole-frame corridor's own cells there, bit for bit
# ---------------------------------------------------------------------------

#: A window of the 30x30-cell frame: child cells 6..23 x 3..23.  The
#: placements whose footprint lies inside it are ip 3..6, jp 2..6.
_WINDOW = (6, 3, 18, 21)


@pytest.fixture(scope="module")
def window_build(geog_root, tmp_path_factory):
    catalog = _catalog(geog_root, tmp_path_factory.mktemp("catalog-window"))
    return build_child_statics_corridor(
        child_dc=_child_dc(), parent_run=_parent_run(),
        reference_grid=_reference_grid(), static_catalog=catalog,
        window=_WINDOW, reach={"window_child_cells": list(_WINDOW)})


def test_a_window_corridor_is_the_whole_corridor_there_bitwise(
        corridor_build, window_build):
    """The byte contract of the reach window.

    Every field of the window build equals the whole-frame build's cells
    inside the window, to the bit, so a run that crops from either reads
    the same statics wherever its nest can go.  The instrument is armed
    the same way the crop test's is: one ULP planted in the whole build
    is caught by exactly this comparison.
    """
    x0, y0, nx, ny = _WINDOW
    assert sorted(window_build.fields) == sorted(corridor_build.fields)
    for name, whole in sorted(corridor_build.fields.items()):
        part = np.asarray(window_build.fields[name])
        cut = np.ascontiguousarray(
            np.asarray(whole)[..., y0:y0 + ny, x0:x0 + nx])
        assert part.shape == cut.shape and part.dtype == cut.dtype, name
        assert part.tobytes() == cut.tobytes(), f"{name} differs"
    tampered = np.array(corridor_build.fields["HGT_M"], copy=True)
    tampered[y0 + 4, x0 + 5] = np.nextafter(tampered[y0 + 4, x0 + 5], np.inf)
    cut = tampered[y0:y0 + ny, x0:x0 + nx]
    part = np.asarray(window_build.fields["HGT_M"])
    assert np.flatnonzero(cut.view(np.uint64)
                          != part.view(np.uint64)).size == 1


def test_the_window_entry_says_where_it_sits_and_what_it_costs(
        window_build):
    entry = window_build.entry
    assert entry["window_origin_child_cells"] == [6, 3]
    assert (entry["corridor_nx"], entry["corridor_ny"]) == (18, 21)
    assert entry["cells"] == 18 * 21
    assert entry["reach"] == {"window_child_cells": list(_WINDOW)}
    # Priced before it is built by the same arithmetic.
    quoted = corridor_cost(_child_dc(), _parent_run(), window=_WINDOW)
    assert quoted["host_bytes"] == entry["host_bytes"]
    # A whole-frame corridor carries no window key: its receipt is what
    # it was before windows existed.
    assert "window_origin_child_cells" not in corridor_geometry(
        _child_dc(), _parent_run())


def test_crops_from_a_window_equal_crops_from_the_whole_frame(
        corridor_build, window_build, tmp_path):
    whole = _load(*_sealed(corridor_build, tmp_path / "whole"))
    directory = tmp_path / "window" / "statics-corridor"
    receipt = write_statics_corridor_set(directory, [window_build])
    part = _load(directory, receipt, required_window=_WINDOW)
    for ip, jp in ((3, 2), (6, 6), (4, 5), (_REF_I, _REF_J)):
        a, b = part.crop(ip, jp), whole.crop(ip, jp)
        for name in sorted(b):
            assert a[name].tobytes() == b[name].tobytes(), (name, ip, jp)
    # Outside the window there are no statics, and the crop says where
    # the corridor is.
    for ip, jp in ((2, 4), (7, 4), (4, 1), (4, 7)):
        with pytest.raises(CorridorRefusal, match="covers child cells 6..23"):
            part.crop(ip, jp)


def test_a_corridor_that_does_not_cover_the_reach_is_refused_at_load(
        window_build, tmp_path):
    directory = tmp_path / "statics-corridor"
    receipt = write_statics_corridor_set(directory, [window_build])
    # Asking for more than was sealed (here the whole frame, which is
    # also what a loader asks for when handed no window) refuses with
    # both windows named, before any move needs the ground.
    with pytest.raises(CorridorRefusal,
                       match=r"covers child cells 6\.\.23 x 3\.\.23.*"
                             r"can reach 0\.\.29 x 0\.\.29"):
        _load(directory, receipt)
    with pytest.raises(CorridorRefusal, match="can reach 5..22"):
        _load(directory, receipt, required_window=(5, 3, 18, 21))
    # A smaller reach inside the sealed window is served.
    _load(directory, receipt, required_window=(9, 6, 12, 12))


def test_a_whole_frame_corridor_serves_any_reach(corridor_build, tmp_path):
    """A corridor sealed before reach windows existed covers every reach,
    so a bundle prepared by an earlier release still runs."""
    directory, receipt = _sealed(corridor_build, tmp_path)
    corridor = _load(directory, receipt, required_window=_WINDOW)
    assert corridor.crop(4, 4)["HGT_M"].shape == (9, 9)


def test_a_window_the_frame_cannot_hold_is_refused():
    with pytest.raises(ValueError, match="does not lie inside"):
        corridor_geometry(_child_dc(), _parent_run(), window=(20, 0, 18, 9))


def test_without_highres_the_corridor_bounds_its_slope_and_births_the_child(
        geog_root, corridor_build, tmp_path, monkeypatch):
    """Plan call 5 (2.9.0): the slope bound runs at corridor scale with or
    without ``[static.highres]``.  Before it a corridor built without the
    overlay was never bounded while the child's footprint build was, so over
    steep ground the first move's overlap rule refused, and a nest that did
    move ran corridor terrain no bound had checked.  This fixture's ground
    sits inside the measured limit, so the limit is set just under the
    corridor's own steepest face to make it steep."""
    import woof.static.terrain_autosmooth as autosmooth
    from woof.acoustic_adaptation import steepest_slope
    from woof.static.corridor import corridor_birth_statics
    from woof.static.terrain_autosmooth import receipt_of, verify_receipt

    reference = _reference_grid()
    grid = corridor_grid(reference, corridor_geometry(_child_dc(), _parent_run()))
    raw = np.asarray(corridor_build.fields["HGT_M"])
    steepest = steepest_slope(raw, grid.dx, grid.dy, msfu=grid.mapfac_u(),
                              msfv=grid.mapfac_v(), label="d02").slope
    measured = autosmooth.measured_slope_limit
    monkeypatch.setattr(autosmooth, "measured_slope_limit",
                        lambda grid, run=None: (0.9 * steepest, measured(grid, run)[1]))
    built = build_child_statics_corridor(
        child_dc=_child_dc(), parent_run=_parent_run(), reference_grid=reference,
        static_catalog=_catalog(geog_root, tmp_path))
    directory = tmp_path / "statics-corridor"
    receipt = write_statics_corridor_set(directory, [built])
    entry = receipt["domains"]["d02"]
    assert entry["terrain_autosmooth"]["smooth_passes"] >= 1
    assert entry["terrain_autosmooth"]["slope_after"] < 0.9 * steepest
    assert np.asarray(built.fields["HGT_M"]).tobytes() != raw.tobytes()

    births = corridor_birth_statics(directory, receipt,
                                    SimpleNamespace(domains=[_child_dc()]))
    baseline = build_static(reference, geog_root,
                            selection=GeogSelection.fallback(geog_root))
    born = births[2].footprint_statics(baseline, reference)
    corridor = load_child_statics_corridor(
        directory, expected_set_receipt=receipt, grid_id=2,
        child_dc=_child_dc(), parent_run=_parent_run(), reference_grid=reference)
    declared = corridor.crop(_REF_I, _REF_J)
    for name in baseline:
        assert born[name].tobytes() == declared[name].tobytes(), name
    assert born["HGT_M"].tobytes() != baseline["HGT_M"].tobytes()
    verify_receipt(receipt_of(born), born["HGT_M"], domain_id=2)


def test_a_corridor_carries_the_drag_statistics_its_nest_reads(corridor_build):
    """A storm nest with the suite's GSL drag stopped its preparation:
    the corridor built the sub-grid orography statistics and its own check
    then refused them as an unexpected inventory (a 3 km GFS run with one
    storm slot, 21 Dec 2026)."""
    from woof.static.orographic import GSL_LS_FIELDS, GSL_SS_FIELDS

    ny = int(corridor_build.entry["corridor_ny"])
    nx = int(corridor_build.entry["corridor_nx"])
    fields = dict(corridor_build.fields)
    fields.update({name: np.zeros((ny, nx)) for name in GSL_LS_FIELDS + GSL_SS_FIELDS})
    corridor_module._validate_corridor_fields(fields, corridor_build.entry)
    fields["NOT_A_STATIC"] = np.zeros((ny, nx))
    with pytest.raises(CorridorRefusal, match="unexpected"):
        corridor_module._validate_corridor_fields(fields, corridor_build.entry)
    child = _child_dc()
    drag = SimpleNamespace(**{**vars(child), "run": SimpleNamespace(**{**vars(child.run), "gwd_opt": 3})})
    plain, priced = corridor_cost(child, _parent_run()), corridor_cost(drag, _parent_run())
    assert priced["planes_per_cell"] == plain["planes_per_cell"] + len(GSL_LS_FIELDS + GSL_SS_FIELDS)
