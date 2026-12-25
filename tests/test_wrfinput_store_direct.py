"""A WRF-input domain too big for the card is read straight into host memory."""
from dataclasses import make_dataclass, replace
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from woof import wrfinput_forecast as door


def _exp(domains=1, *, perturbation=None, nudging=None, **run):
    from woof.config import RunConfig
    cfg = replace(RunConfig(nx=24, ny=20, nz=6, dx=3000., dy=3000., ztop=12000.,
                            dt=15., run_seconds=60., moist=True, specified=True,
                            spec_zone=1, relax_zone=4, spec_bdy_width=5), **run)
    column = tuple(SimpleNamespace(run=cfg, grid_id=i + 1, tiles=None)
                   for i in range(domains))
    tree = make_dataclass("Tree", ["root", "domains", "tiles", "perturbation", "nudging"])
    return tree(column[0], column, None, perturbation, nudging)


def test_one_domain_from_a_wrf_input_file_loads_straight_to_host_memory():
    from woof.prepared_domain_tree_forecast import _loads_store_direct
    assert door.WrfInitialization.loads_store_direct(_exp())
    # The runner asks the class before the preparation and the object after it.
    assert _loads_store_direct(door.WrfInitialization, _exp())
    assert _loads_store_direct(object.__new__(door.WrfInitialization), _exp())
    assert not _loads_store_direct(None, _exp())


@pytest.mark.parametrize("case", [
    dict(domains=2), dict(dfi_opt=3), dict(sst_update=1), dict(aercu_opt=1),
    dict(madwrf_opt=1), dict(ifire=2), dict(wind_farm_scheme="fitch"),
    dict(perturbation=object()), dict(nudging=object())])
def test_what_starts_from_the_whole_domain_keeps_its_restore(case):
    assert not door.WrfInitialization.loads_store_direct(_exp(**case))


def test_a_wrf_restart_and_an_analysis_keep_the_whole_domain():
    from woof.da.analysis_door import AnalysisInitialization
    assert not door.WrfRestartInitialization.loads_store_direct(_exp())
    wrapped = object.__new__(AnalysisInitialization)
    wrapped.__dict__["_base"] = object.__new__(door.WrfInitialization)
    assert not wrapped.loads_store_direct(_exp())


def test_a_domain_the_card_refuses_gives_the_tiles_all_of_its_memory(capsys):
    """Beside a restored copy they had only what that copy left."""
    from woof import prepared_domain_tree_forecast as tree
    gib = 2**30
    refusal = SimpleNamespace(free_bytes=10 * gib, need_bytes=40 * gib,
                              terms={"model state": 9 * gib, "physics": 4 * gib})
    exp = _exp()
    beside = tree._external_door_streams(exp, object(), refusal)
    assert beside is None, "the restored copy alone fills this card"
    direct = tree._external_door_streams(
        exp, object(), refusal,
        store_direct=tree._loads_store_direct(door.WrfInitialization, exp))
    assert direct.tiles.mode == "auto" and direct.tiles.vram_budget_bytes is None


def _restored(ny=9, nx=5, nz=3):
    from woof.ingest.wrfinput import RestoredDomain
    rng = np.random.default_rng(3)
    raw = dict(
        MU=rng.random((ny, nx)), U=rng.random((nz, ny, nx + 1)),
        V=rng.random((nz, ny + 1, nx)), TSLB=rng.random((4, ny, nx)),
        ZNU=rng.random(nz), P_TOP=np.float32(5000.), CF1=rng.random(1))
    return RestoredDomain(path="wrfinput_d01", raw=MappingProxyType(raw), dimensions={},
                          global_attributes={"CEN_LAT": 40.}, mapped_variables=(),
                          auxiliary_variables=())


def test_a_slab_takes_its_own_rows_and_the_profiles_whole():
    whole = _restored()
    slab = door.restored_rows(whole, 3, 4)
    np.testing.assert_array_equal(slab.raw["MU"], whole.raw["MU"][3:7])
    np.testing.assert_array_equal(slab.raw["U"], whole.raw["U"][:, 3:7])
    # The y faces: one more row than the cells they bound.
    np.testing.assert_array_equal(slab.raw["V"], whole.raw["V"][:, 3:8])
    np.testing.assert_array_equal(slab.raw["TSLB"], whole.raw["TSLB"][:, 3:7])
    assert slab.raw["ZNU"] is whole.raw["ZNU"] and slab.raw["CF1"] is whole.raw["CF1"]
    assert slab.global_attributes is whole.global_attributes


def test_the_land_use_start_is_cut_with_the_file():
    from woof.core.landuse import initialize_landuse
    ny, nx = 9, 5
    lu = np.full((ny, nx), 10); lu[2:4] = 17
    from datetime import datetime
    land = initialize_landuse(
        lu, soil_type=np.full((ny, nx), 6), landmask=(lu != 17).astype(float),
        snow=np.zeros((ny, nx)), xice=np.zeros((ny, nx)),
        valid_time=datetime(2024, 7, 1), cen_lat=40., mminlu="MODIFIED_IGBP_MODIS_NOAH",
        iswater=17, islake=21, isice=15, isoilwater=14)
    slab = door.landuse_rows(land, 1, 4, ny)
    assert slab.season == land.season
    np.testing.assert_array_equal(slab.znt, land.znt[1:5])
    np.testing.assert_array_equal(slab.ivgtyp, land.ivgtyp[1:5])


def test_run_and_the_worker_take_tiles_on_a_wrf_folder(monkeypatch):
    from woof import capabilities, cli, provenance_gate
    monkeypatch.setattr(capabilities, "require_for_command", lambda *a: None)
    monkeypatch.setattr(provenance_gate, "announce", lambda *a: None)
    calls = []
    monkeypatch.setattr(door, "run_wrf_forecast", lambda *a, **kw: calls.append(kw) or 0)
    base = ["--wrfinput", "inputs", "--outdir", "out"]
    assert cli.main(["run", *base]) == 0
    assert "tiles" not in calls[-1]
    assert cli.main(["run", *base, "--tiles", "on", "--tiles-vram-gib", "6"]) == 0
    assert calls[-1]["tiles"] == "on" and calls[-1]["tiles_vram_gib"] == 6.
    assert door.main([*base, "--tiles", "auto"]) == 0
    assert calls[-1]["tiles"] == "auto"
    with pytest.raises(SystemExit):
        cli.main(["run", "case.toml", "--tiles", "on"])


def test_go_takes_tiles_on_a_wrf_folder():
    from woof import cli, wrfinput_go
    args = cli.build_parser().parse_args(["go", "--wrfinput", "inputs", "--tiles", "on"])
    wrfinput_go.validate_controls(args)
    assert wrfinput_go._tiles(args) == {"tiles": "on"}


# --------------------------------------------------------------------------
# The same words as a whole-domain restore
# --------------------------------------------------------------------------

def _case(ny=29, nx=23, nz=12):
    """A real.exe-shaped start over sloped terrain with land, water and frost."""
    from test_wrfinput_cold_start import _terrain_input
    from woof.config import RunConfig
    from woof.ingest.wrfinput import RestoredDomain
    cfg = RunConfig(nx=nx, ny=ny, nz=nz, ztop=12000., dx=3000., dy=3000., dt=15.,
                    run_seconds=60., moist=True, mp_physics=6, specified=True, terrain_opt=1,
                    spec_zone=1, relax_zone=4, spec_bdy_width=5,
                    sf_surface_physics=2, sf_sfclay_physics=1, bl_pbl_physics=1)
    raw = dict(_terrain_input(cfg, file_w=0.).raw)
    rng = np.random.default_rng(11)
    shape, soil = (ny, nx), (4, ny, nx)
    land = np.ones(shape, np.float32); land[2:5, 1:4] = 0.
    f32 = np.float32
    raw.update(
        T=rng.uniform(-8., 25., (nz, ny, nx)).astype(f32),
        MU=rng.uniform(-300., 300., shape).astype(f32),
        QVAPOR=rng.uniform(1e-4, 1.2e-2, (nz, ny, nx)).astype(f32),
        LANDMASK=land, XLAND=np.where(land > .5, 1., 2.).astype(f32),
        TSK=rng.uniform(268., 300., shape).astype(f32),
        TSLB=rng.uniform(268., 295., soil).astype(f32),
        SMOIS=rng.uniform(.1, .4, soil).astype(f32), SH2O=np.zeros(soil, f32),
        LU_INDEX=np.where(land > .5, 10, 17).astype(np.int32),
        ISLTYP=np.where(land > .5, 6, 14).astype(np.int32),
        VEGFRA=rng.uniform(5., 90., shape).astype(f32), TMN=np.full(shape, 287., f32),
        XICE=np.zeros(shape, f32), SNOW=np.zeros(shape, f32), SNOWH=np.zeros(shape, f32),
        ALBBCK=np.full(shape, .2, f32), LAI=np.full(shape, 2., f32),
        XLAT=np.broadcast_to(np.linspace(38., 39., ny, dtype=f32)[:, None], shape).copy(),
        XLONG=np.broadcast_to(np.linspace(-100., -99., nx, dtype=f32), shape).copy())
    for name in ("QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP"):
        raw[name] = np.zeros((nz, ny, nx), f32)
    coord = _terrain_input(cfg, file_w=0.).global_attributes
    return cfg, RestoredDomain(
        path="wrfinput_d01", raw=MappingProxyType(raw), dimensions={},
        global_attributes={**coord, "CEN_LAT": 38.5, "MMINLU": "MODIFIED_IGBP_MODIS_NOAH",
                           "USE_THETA_M": 0},
        mapped_variables=(), auxiliary_variables=())


@pytest.mark.gpu
def test_the_slabs_hold_the_words_of_a_whole_domain_restore():
    pytest.importorskip("cupy")
    from datetime import datetime
    from woof.core.landuse import initialize_landuse
    from woof.core.streaming import prime_lazy_carriers, streamed_store_inventory
    from woof.ingest.prepared_store import _as_host, store_from_slab_states
    from woof.ingest.wrfinput import (initialize_wrfinput_physics, restore_domain_state,
                                       wrf_coordinate_and_base)
    from tilestream.driver import geography_inventory

    cfg, restored = _case()
    raw = restored.raw
    landuse = initialize_landuse(
        raw["LU_INDEX"], soil_type=raw["ISLTYP"], landmask=raw["LANDMASK"], snow=raw["SNOW"],
        xice=raw["XICE"], valid_time=datetime(2024, 7, 1), cen_lat=38.5,
        mminlu="MODIFIED_IGBP_MODIS_NOAH", iswater=17, islake=21, isice=15, isoilwater=14)

    def build(first, rows):
        part = door.restored_rows(restored, first, rows)
        slab = replace(cfg, ny=rows)
        state = restore_domain_state(part, slab)
        initialize_wrfinput_physics(state, part, slab,
                                    landuse=door.landuse_rows(landuse, first, rows, cfg.ny),
                                    constant_glw_wm2=300.)
        return state

    whole = build(0, cfg.ny)
    prime_lazy_carriers(whole, cfg)
    coord, base = wrf_coordinate_and_base(restored)
    loaded = store_from_slab_states(
        cfg, coord=coord, base=base, boundaries=None, slab_state=build,
        halo_rows=door.WrfInitialization.STORE_HALO_ROWS, rows_per_slab=11)
    assert loaded.receipt["slabs"] > 2 and not loaded.missing

    def compare(kind, expected, got):
        assert set(expected) == set(got), kind
        wrong = [name for name, value in expected.items()
                 if np.ascontiguousarray(_as_host(value)).tobytes()
                 != np.ascontiguousarray(got[name]).tobytes()]
        assert not wrong, f"{kind}: {wrong}"
    compare("carrier", streamed_store_inventory()(whole, None), loaded.store)
    compare("geography", geography_inventory(whole), loaded.geography)
    # The start-up vertical velocity reads its neighbours: without the rows
    # around each slab the seams hold another word.
    bare = store_from_slab_states(
        cfg, coord=coord, base=base, boundaries=None, slab_state=build,
        halo_rows=0, rows_per_slab=7)
    w = next(name for name in loaded.store if name.rsplit("/", 1)[-1] == "w")
    assert not np.array_equal(bare.store[w], loaded.store[w])
