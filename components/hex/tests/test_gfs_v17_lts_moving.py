"""gfs_v17 under local time stepping and in a moving region (woof.hex.gfs_v17_lts, woof.hex.moving_gfs_v17). CPU."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

from woof.hex import gfs_v17_lts, moving_gfs_v17 as mg


# ------------------------------------------------------------------------------------- local time stepping
def _host(tmp_path, n=6, order=None, regional=False):
    init = tmp_path / "init.nc"
    init.write_bytes(b"")
    (tmp_path / "init.nc.gfs_v17.nc").write_bytes(b"")
    arrays = {} if order is None else {"cell_order_original": np.asarray(order)}
    mesh = SimpleNamespace(dimensions={"nCells": n}, arrays=arrays,
                           attrs={"regional_garbage_donor_cell": n - 1} if regional else {})
    return {"surface_init_path": str(init), "prepared": SimpleNamespace(mesh=mesh)}


def test_a_class_reads_its_own_cells_of_the_start_in_the_start_files_order(tmp_path):
    host = _host(tmp_path, order=[5, 4, 3, 2, 1, 0])
    layout = SimpleNamespace(cell_l2g=np.array([1, 3, 4]))
    cells, total = gfs_v17_lts.class_cells(host, layout, 3)
    assert cells.tolist() == [4, 2, 1] and total == 6


def test_a_limited_area_class_reads_its_garbage_column_from_the_donor_cell(tmp_path):
    host = _host(tmp_path, regional=True)
    layout = SimpleNamespace(cell_l2g=np.array([2, 5, 0]))
    cells, _ = gfs_v17_lts.class_cells(host, layout, 4)
    assert cells.tolist() == [2, 5, 0, 5]


def test_register_class_registers_the_start_with_the_class_cells(tmp_path, monkeypatch):
    from woof.core import gfs_v17_host
    seen = {}
    monkeypatch.setattr(gfs_v17_host, "register_start_file", lambda path, **k: seen.update(path=path, **k))
    host = _host(tmp_path)
    local = {"constructor_values": {"n_columns": 2}}
    assert gfs_v17_lts.register_class(host, local, SimpleNamespace(cell_l2g=np.array([3, 1])))
    assert Path(seen["path"]).name == "init.nc.gfs_v17.nc" and seen["cells"].tolist() == [3, 1] and seen["nmesh"] == 6


def test_another_suite_registers_nothing(tmp_path):
    init = tmp_path / "init.nc"
    init.write_bytes(b"")
    assert gfs_v17_lts.register_class({"surface_init_path": str(init)}, {}, None) is False


def test_the_lts_driver_wires_both_executors():
    source = (Path(gfs_v17_lts.__file__).parent / "drivers" / "fullstep_lts_forecast_v841.py").read_text()
    assert source.count("gfs_v17_lts.register_class(") == 2
    assert source.count("gfs_v17_lts.register_whole_mesh(") == 2


# --------------------------------------------------------------------------------------------- moving region
class _Weights:
    """A 4-cell old mesh onto a 3-cell new mesh: new 0 = old 0, new 1 = 0.25 old 1 + 0.75 old 2, new 2 = old 3."""

    def __init__(self):
        dense = np.array([[1.0, 0, 0, 0], [0, 0.25, 0.75, 0], [0, 0, 0, 1.0]])
        self.dense = dense
        self.overlap = sp.csr_matrix(dense)
        self.source_area = np.ones(4)
        self.target_area = np.ones(3)

    def intensive(self, values):
        return np.asarray(values, dtype=np.float64) @ self.dense.T

    def layer_intensive(self, values):
        return self.intensive(values) + 1000.0      # marks the height-interpolated route

    def interface_intensive(self, values):
        return self.intensive(values) + 2000.0


def _export(ncol, nlev, fill, *, cols=None):
    cols = np.arange(ncol) if cols is None else np.asarray(cols)
    base = fill + cols.astype(float)
    return {
        "schema": "gpuwm.gfs_v17_host/v1", "ncol": ncol, "nlev": nlev, "dt": 300.0, "kdt": 7,
        "radiation_ran": True, "olr": base.copy(), "views": ["specific_humidity"],
        "scalars": {"horizontal_dimension": ncol, "timestep_for_physics": 300.0, "julian_day": 337.5},
        "arrays": {
            "latitude": base.copy(),                                        # geography
            "soil_temperature": np.stack([base, base + 0.5]),              # surface (Noah-MP)
            "reference_sea_surface_temperature": base.copy(),             # surface (NSST)
            "tracer_concentration": np.stack([np.stack([base] * nlev)] * 2),   # atmosphere (ozone, TKE)
            "vertical_turbulent_kinetic_energy_at_interface": np.stack([base] * (nlev + 1)),
            "vertical_index_at_cloud_top": cols.astype(np.int32) + int(fill),   # category
            "surface_friction_velocity": base.copy(),                     # area mean
            "sigma_pressure_hybrid_coordinate_a_coefficient": np.arange(nlev + 1, dtype=float),   # shared
        },
    }


def test_each_row_carries_by_its_own_rule():
    nlev = 3
    w = _Weights()
    layouts = [SimpleNamespace(cell_l2g=np.array([0, 1]), n_owned_cells=2),
               SimpleNamespace(cell_l2g=np.array([2, 3]), n_owned_cells=2)]
    sources = [_export(2, nlev, 0.0, cols=[0, 1]), _export(2, nlev, 0.0, cols=[2, 3])]
    sources[1]["scalars"]["timestep_for_physics"] = 600.0
    sources[1]["scalars"]["horizontal_dimension"] = 2
    fresh = _export(3, nlev, 100.0)
    fresh["scalars"]["timestep_for_physics"] = 150.0
    layout = SimpleNamespace(cell_l2g=np.array([0, 1, 2]), n_owned_cells=3)
    donors = np.array([0, 2, 3])                 # land_state_donors' role-matched donor per new cell
    state, receipt = mg.carry(sources, fresh, payload_layouts=layouts, weights=w, layout=layout, donors=donors,
                              step=12)
    a = state["arrays"]
    assert a["latitude"].tolist() == [100.0, 101.0, 102.0]                       # the member's own start
    assert a["soil_temperature"][0].tolist() == [0.0, 2.0, 3.0]                  # one donor column, never mixed
    assert a["reference_sea_surface_temperature"].tolist() == [0.0, 2.0, 3.0]
    assert a["vertical_index_at_cloud_top"].tolist() == [0, 2, 3]                # largest overlap
    assert a["surface_friction_velocity"].tolist() == [0.0, 1.75, 3.0]           # area mean
    assert a["tracer_concentration"][1, 2].tolist() == [1000.0, 1001.75, 1003.0]   # height route, every tracer
    assert a["vertical_turbulent_kinetic_energy_at_interface"][0].tolist() == [2000.0, 2001.75, 2003.0]
    assert a["sigma_pressure_hybrid_coordinate_a_coefficient"].tolist() == list(range(nlev + 1))
    assert state["ncol"] == 3 and state["kdt"] == 12
    assert state["scalars"]["horizontal_dimension"] == 3 and state["scalars"]["timestep_for_physics"] == 150.0
    assert state["scalars"]["julian_day"] == 337.5                                # the run's clock
    assert state["olr"].tolist() == [0.0, 1.75, 3.0]
    assert receipt["rows"]["geography"] == 1 and receipt["rows"]["surface"] == 2
    assert receipt["rows"]["atmosphere"] == 2 and receipt["rows"]["shared"] == 1


def test_a_limited_area_class_garbage_column_copies_its_donor():
    nlev = 2
    w = _Weights()
    layouts = [SimpleNamespace(cell_l2g=np.arange(4), n_owned_cells=4)]
    sources = [_export(4, nlev, 0.0)]
    fresh = _export(4, nlev, 100.0)              # 3 cells + the garbage column
    layout = SimpleNamespace(cell_l2g=np.array([0, 1, 2]), n_owned_cells=3)
    state, _ = mg.carry(sources, fresh, payload_layouts=layouts, weights=w, layout=layout,
                        donors=np.array([0, 2, 3]), step=1, garbage_donor=2)
    assert state["arrays"]["soil_temperature"][0].tolist() == [0.0, 2.0, 3.0, 3.0]
    assert state["arrays"]["surface_friction_velocity"].tolist() == [0.0, 1.75, 3.0, 3.0]


def test_different_hosts_are_refused():
    w = _Weights()
    fresh = _export(3, 2, 0.0)
    old = _export(4, 2, 0.0)
    old["schema"] = "gpuwm.gfs_v17_host_f32/v1"
    with pytest.raises(ValueError, match="different GFS hosts"):
        mg.carry([old], fresh, payload_layouts=[SimpleNamespace(cell_l2g=np.arange(4), n_owned_cells=4)],
                 weights=w, layout=SimpleNamespace(cell_l2g=np.arange(3), n_owned_cells=3),
                 donors=np.array([0, 1, 3]), step=0)


def test_every_column_array_of_the_real_host_has_a_row():
    from woof.core import gfs_v17_host as h
    t = h._template()
    rows = {}
    for name, (dims, dtype) in t["arrays"].items():
        if "col" not in dims or name in h._SKIP:
            continue
        shape = tuple(3 if d == "col" else (4 if d == "lev" else 5 if d == "levi" else 2) for d in dims)
        rows.setdefault(mg.row_of(name, np.zeros(shape, dtype=dtype), 4), []).append(name)
    assert {"soil_temperature", "reference_sea_surface_temperature", "canopy_water_amount",
            "temperature_in_surface_snow", "sea_ice_thickness"} <= set(rows["surface"])
    assert {"tracer_concentration", "vertical_turbulent_kinetic_energy_at_interface"} <= set(rows["atmosphere"])
    assert {"statistical_measures_of_subgrid_orography_collection_array", "latitude", "soil_type_classification",
            "lower_latitude_index_of_ozone_forcing_for_interpolation"} <= set(rows["geography"])
    # every surface-state name exists in the real host (no row names a field the host does not have)
    assert mg.SURFACE <= set(t["arrays"]), sorted(mg.SURFACE - set(t["arrays"]))


def test_a_moving_member_init_names_its_own_analysis_and_grid(tmp_path):
    from woof.hex import gfs_v17_start
    from woof.hex.moving_members import write_member_sources
    pgrb = tmp_path / "gfs.t00z.pgrb2.0p25.f000"
    sfcanl = tmp_path / "gfs.t00z.sfcanl.nc"
    pgrb.write_bytes(b"x")
    sfcanl.write_bytes(b"x")
    stage = {"source": "gfs", "cycle": "2026-12-03_00:00:00",
             "products": [{"role": "primary", "file": str(pgrb), "url": "u", "index_url": "i"},
                          {"role": "cold-soil-donor", "file": str(sfcanl)}]}
    (tmp_path / "init-source-receipt.json").write_text('{"products": []}')   # another init's receipt in the folder
    for name in ("m000", "m001"):
        init = tmp_path / f"{name}.init.nc"
        init.write_bytes(b"")
        write_member_sources(init, stage, tmp_path / f"{name}.grid.nc")
        found = gfs_v17_start.analysis_sources(init)
        assert found["pgrb"] == pgrb and found["sfcanl"] == sfcanl and found["pgrb_index_url"] == "i"
        assert found["grid"] == tmp_path / f"{name}.grid.nc"


def test_an_ordinary_init_still_reads_the_init_doors_receipt(tmp_path):
    import json
    from woof.hex import gfs_v17_start
    pgrb = tmp_path / "gfs.t00z.pgrb2.0p25.f000"
    sfcanl = tmp_path / "gfs.t00z.sfcanl.nc"
    pgrb.write_bytes(b"x")
    sfcanl.write_bytes(b"x")
    (tmp_path / "init-source-receipt.json").write_text(json.dumps(
        {"cycle": "c", "products": [{"file": str(pgrb)}, {"file": str(sfcanl)}],
         "init_argv": ["init", "--grid", "g.grid.nc"]}))
    found = gfs_v17_start.analysis_sources(tmp_path / "init.nc")
    assert found["pgrb"] == pgrb and found["grid"] == Path("g.grid.nc")


def test_whole_number_level_arrays_take_the_largest_donor_and_unset_slots_the_surface_donor():
    nlev = 5          # no level count equal to a column count in this small case
    w = _Weights()
    layouts = [SimpleNamespace(cell_l2g=np.arange(4), n_owned_cells=4)]
    src = _export(4, nlev, 0.0)
    src["arrays"]["level_flags"] = np.stack([np.arange(4, dtype=np.int32)] * nlev)
    src["arrays"]["surface_friction_velocity"] = np.array([0.0, np.nan, 2.0, 3.0])
    fresh = _export(3, nlev, 100.0)
    fresh["arrays"]["level_flags"] = np.zeros((nlev, 3), dtype=np.int32)
    fresh["arrays"]["surface_friction_velocity"] = np.zeros(3)
    state, receipt = mg.carry([src], fresh, payload_layouts=layouts, weights=w,
                              layout=SimpleNamespace(cell_l2g=np.arange(3), n_owned_cells=3),
                              donors=np.array([0, 2, 3]), step=1)
    assert state["arrays"]["level_flags"][1].tolist() == [0, 2, 3]
    assert state["arrays"]["surface_friction_velocity"].tolist() == [0.0, 2.0, 3.0]
    assert receipt["surface_donor_for_unset_slots"] == ["surface_friction_velocity"]


FILL = 9.969209968386869e36      # the netCDF fill a GFS surface-type field keeps where its type is absent


def test_a_fill_value_is_never_averaged():
    """4 Dec 2026, 15 km moving region: a coastal cell overlapping a land and a water cell took half of the fill as
    its friction velocity over land, and its column gave NaN eight steps later."""
    nlev = 5
    w = _Weights()
    layouts = [SimpleNamespace(cell_l2g=np.arange(4), n_owned_cells=4)]
    src = _export(4, nlev, 0.0)
    src["arrays"]["reciprocal_of_obukhov_length"] = np.array([0.1, 0.2, 9.990000098173686e20, 0.4])
    src["arrays"]["kinematic_surface_upward_latent_heat_flux_over_land"] = np.array([1.0, 2.0, FILL, FILL])
    fresh = _export(3, nlev, 100.0)
    fresh["arrays"]["reciprocal_of_obukhov_length"] = np.zeros(3)
    fresh["arrays"]["kinematic_surface_upward_latent_heat_flux_over_land"] = np.zeros(3)
    state, receipt = mg.carry([src], fresh, payload_layouts=layouts, weights=w,
                              layout=SimpleNamespace(cell_l2g=np.arange(3), n_owned_cells=3),
                              donors=np.array([0, 1, 3]), step=1)
    a = state["arrays"]
    assert a["reciprocal_of_obukhov_length"].tolist() == [0.1, 0.2, 0.4]                  # the donor's column
    assert a["kinematic_surface_upward_latent_heat_flux_over_land"].tolist() == [1.0, 2.0, FILL]
    assert mg.row_of("surface_drag_coefficient_for_momentum_for_noahmp", np.zeros(3), nlev) == "surface"
    assert mg.row_of("surface_friction_velocity_over_ice", np.zeros(3), nlev) == "surface"
    assert receipt["surface_donor_for_unset_slots"] == ["reciprocal_of_obukhov_length"]
    for value in a.values():
        assert np.all(np.abs(value[np.isfinite(value)]) < 1e15) or FILL in np.asarray(value)


def test_the_surface_donor_holds_the_new_cells_gfs_surface_type():
    nlev = 5
    w = _Weights()          # new 1 overlaps old 1 (0.25) and old 2 (0.75)
    layouts = [SimpleNamespace(cell_l2g=np.arange(4), n_owned_cells=4)]
    src = _export(4, nlev, 0.0)
    src["arrays"]["sea_land_ice_mask"] = np.array([1.0, 1.0, 0.0, 2.0])
    fresh = _export(3, nlev, 100.0)
    fresh["arrays"]["sea_land_ice_mask"] = np.array([1.0, 1.0, 1.0])
    state, receipt = mg.carry([src], fresh, payload_layouts=layouts, weights=w,
                              layout=SimpleNamespace(cell_l2g=np.arange(3), n_owned_cells=3),
                              donors=np.array([0, 2, 3]), step=1)
    # new 1 is land: its MPAS-role donor (old 2) is open water, so the land cell it overlaps (old 1) gives the column;
    # new 2 is land and overlaps only sea ice: it is the member's own.
    assert state["arrays"]["soil_temperature"][0].tolist() == [0.0, 1.0, 102.0]
    assert receipt["surface_type_donors"] == {"checked": 3, "replaced": 1, "nearest": 0,
                                              "nearest_distance_max_km": 0.0, "unmatched": 1,
                                                  "columns_from_the_start": 1}


# --------------------------------------------------------------------------------------------- refusals by name
def test_a_new_land_cell_never_takes_its_soil_from_open_water():
    """Recorded run (18 Dec 2026, gfs_v17 moving region, GFS 3 Dec 00Z): 112 new cells overlapped no old cell of their
    own GFS surface type; a new land cell took Noah-MP soil at 0 K from an open-water donor and the dynamics refused
    300 s after the move with 657,580 non-finite densities. Such a cell stands on the member's own start."""
    nlev = 5
    w = _Weights()          # new 1 overlaps old 1 (0.25) and old 2 (0.75), both open water; old 3 is land
    layouts = [SimpleNamespace(cell_l2g=np.arange(4), n_owned_cells=4)]
    src = _export(4, nlev, 0.0)
    src["arrays"]["sea_land_ice_mask"] = np.array([1.0, 0.0, 0.0, 1.0])
    src["arrays"]["soil_temperature"][:, 1:3] = 0.0              # open water holds no soil
    fresh = _export(3, nlev, 100.0)
    fresh["arrays"]["sea_land_ice_mask"] = np.array([1.0, 1.0, 1.0])
    # Old cells 0..3 along the equator at 0, 10, 20, 30 degrees; new 1 at 26 degrees: old 3 (land) is nearest.
    def mesh(degrees):
        r = np.radians(np.asarray(degrees, dtype=float))
        return SimpleNamespace(attrs={"sphere_radius": 6371229.0},
                               arrays={"xCell": np.cos(r), "yCell": np.sin(r), "zCell": np.zeros_like(r)})
    args = dict(payload_layouts=layouts, weights=w, layout=SimpleNamespace(cell_l2g=np.arange(3), n_owned_cells=3),
                donors=np.array([0, 2, 3]), step=1)
    state, receipt = mg.carry([src], fresh, source_mesh=mesh([0, 10, 20, 30]), target_mesh=mesh([0, 26, 30]),
                              **args)
    assert receipt["surface_type_donors"]["nearest"] == 1 and receipt["surface_type_donors"]["unmatched"] == 0
    assert state["arrays"]["soil_temperature"][0].tolist() == [0.0, 101.0, 3.0]
    assert 400 < receipt["surface_type_donors"]["nearest_distance_max_km"] < 500
    # With no mesh to measure distance the donor's type is wrong, and the start still gives the soil.
    state, receipt = mg.carry([src], fresh, **args)
    assert receipt["surface_type_donors"]["unmatched"] == 1
    assert state["arrays"]["soil_temperature"][0].tolist() == [0.0, 101.0, 3.0]


@pytest.mark.parametrize("kind", [1.0, 2.0])
def test_new_land_or_ice_with_nothing_of_its_kind_under_it_is_the_members_own(kind):
    """It took the soil, snow and ice of the nearest old column of its type, wherever that was."""
    nlev = 5
    w = _Weights()                          # new 1 lies over old 1 and 2 (open water); new 2 over old 3 (its kind)
    layouts = [SimpleNamespace(cell_l2g=np.arange(4), n_owned_cells=4)]
    src, fresh = _export(4, nlev, 0.0), _export(3, nlev, 100.0)
    src["arrays"]["sea_land_ice_mask"] = np.array([1.0, 0.0, 0.0, kind])
    fresh["arrays"]["sea_land_ice_mask"] = np.array([1.0, kind, kind])
    src["arrays"]["sea_ice_thickness"] = np.array([0.0, 0.0, 0.0, 3.0])
    fresh["arrays"]["sea_ice_thickness"] = np.array([0.0, 0.4, 0.5])
    r = np.radians([0.0, 10.0, 20.0, 30.0])
    mesh = lambda at: SimpleNamespace(attrs={"sphere_radius": 6371229.0},
                                      arrays={"xCell": np.cos(at), "yCell": np.sin(at), "zCell": np.zeros_like(at)})
    state, receipt = mg.carry([src], fresh, source_mesh=mesh(r), target_mesh=mesh(np.radians([0.0, 26.0, 30.0])),
                              payload_layouts=layouts, weights=w, step=1, donors=np.array([0, 2, 3]),
                              layout=SimpleNamespace(cell_l2g=np.arange(3), n_owned_cells=3))
    assert state["arrays"]["sea_ice_thickness"].tolist() == [0.0, 0.4, 3.0]
    assert state["arrays"]["soil_temperature"][0].tolist() == [0.0, 101.0, 3.0]
    assert state["arrays"]["surface_friction_velocity"].tolist() == [0.0, 1.75, 3.0]     # not a surface column's own word
    assert receipt["surface_type_donors"]["columns_from_the_start"] == 1


def test_a_new_soil_column_never_takes_a_land_ice_donor():
    """Recorded run (18 Dec 2026, gfs_v17 moving region, GFS 3 Dec 00Z): MPAS's static called 13 ice-edge cells land
    ice where the GFS start had tundra or forest on soil; their role-matched donors were GFS land-ice columns (soil
    water 1.0, all frozen) and Noah-MP's soil branch gave non-finite soil water at the first step after the move.
    Land ice (land of the land-ice vegetation type) is a surface type of its own for the donor."""
    nlev = 5
    w = _Weights()          # new 1 overlaps old 1 (0.25, tundra) and old 2 (0.75, land ice)
    layouts = [SimpleNamespace(cell_l2g=np.arange(4), n_owned_cells=4)]
    src = _export(4, nlev, 0.0)
    src["arrays"]["sea_land_ice_mask"] = np.ones(4)
    src["arrays"]["vegetation_type_classification"] = np.array([18.0, 18.0, 15.0, 15.0])
    src["arrays"]["soil_temperature"][:, 2:] = 263.0
    fresh = _export(3, nlev, 100.0)
    fresh["arrays"]["sea_land_ice_mask"] = np.ones(3)
    fresh["arrays"]["vegetation_type_classification"] = np.array([18.0, 18.0, 15.0])
    state, receipt = mg.carry([src], fresh, payload_layouts=layouts, weights=w,
                              layout=SimpleNamespace(cell_l2g=np.arange(3), n_owned_cells=3),
                              donors=np.array([0, 2, 3]), step=1)
    assert state["arrays"]["soil_temperature"][0].tolist() == [0.0, 1.0, 263.0]
    assert receipt["surface_type_donors"]["replaced"] == 1 and receipt["surface_type_donors"]["unmatched"] == 0
    assert mg.surface_type(src).tolist() == [1, 1, mg.LAND_ICE, mg.LAND_ICE]


def _lts(mode):
    return SimpleNamespace(fullstep_local_timestep=True, fullstep_lts_mode=mode)


def test_local_time_stepping_with_gfs_v17_runs_and_is_called_experimental():
    """0.7.14 and earlier: refused, with a switch as the only way to run it."""
    note = gfs_v17_lts.active_lts_note("gfs_v17", _lts("active"))
    assert "gfs_v17 with local time stepping is experimental" in note and "fixed step" in note
    assert not hasattr(gfs_v17_lts, "active_lts_refusal")


def test_the_note_is_for_that_pair_only():
    assert gfs_v17_lts.active_lts_note("gfs_v17", _lts("shadow")) is None
    assert gfs_v17_lts.active_lts_note("mesoscale_reference", _lts("active")) is None
    assert gfs_v17_lts.active_lts_note(
        "gfs_v17", SimpleNamespace(fullstep_local_timestep=False, fullstep_lts_mode=None)) is None


def test_a_moving_case_naming_gfs_v17_runs_and_is_called_experimental(tmp_path, capsys):
    """0.7.14 and earlier: the case file was refused unless a switch no page of the moving door named was set."""
    from woof.hex import moving_case
    moving_case._SAID.clear()
    case = {"start_time": "2025-05-19_18:00:00", "dt_seconds": 75.0, "n_levels": 55, "vertical_spec": "tc55-v1.json",
            "storm": {"initial_center_deg": [37.0, -102.0]},
            "mesh": {"background_km": 96.0, "fine_km": 15.0, "fine_radius_km": 700.0, "fine_transition_km": 800.0,
                     "rings": []},
            "physics_args": ["--physics-suite=gfs_v17"]}
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case))
    assert gfs_v17_lts.names_gfs_v17(moving_case.load_case(path)["physics_args"])
    assert "gfs_v17 in a moving region is experimental" in capsys.readouterr().err
    for args in (["--physics-suite=mesoscale_reference"], []):
        assert gfs_v17_lts.moving_note(args) is None


def test_the_pair_is_priced_at_what_its_run_held():
    """Priced as its fixed step before 0.7.15: 14,276 MiB for a run that held 23,740."""
    from woof.hex import card_fit, forecast_door, mesh_point

    where = dict(card=mesh_point.resolve_card("24gb"), levels=55, dt_seconds=18.0, hours=6.0, suite="gfs_v17", route="arwen")
    fixed = card_fit.predict(40418, **where)
    active = card_fit.predict(40418, fullstep_lts="active", **where)
    assert active["required_free_mib"] >= 0.9 * 23740.0
    assert active["required_free_mib"] == pytest.approx(fixed["required_free_mib"] * 23740.0 / 14304.0, abs=0.01)
    assert card_fit.active_lts_share("convection_permitting", "active") == 1.0
    assert card_fit.active_lts_share("gfs_v17", "shadow") == card_fit.active_lts_share("gfs_v17", None) == 1.0
    ask = dict(mesh="m", cells=40418, free_bytes=20 << 30, total_bytes=32 << 30, headroom_bytes=None, registry={},
               suite="gfs_v17")
    plain, own = (forecast_door.admission_verdict(run_mode=mode, **ask).required_bytes for mode in ("fixed", "active"))
    assert own == pytest.approx(plain * 23740.0 / 14304.0, rel=1e-6)
    assert forecast_door.door_run_mode(_lts("active")) == "active" and forecast_door.door_run_mode(_lts(None)) == "shadow"


def test_the_admission_line_of_the_rate_classes_adds_up(capsys):
    """0.7.15 printed the fixed step's margin beside the rate classes' predicted use: 15,511 + 3,203 MiB for a run that
    is asked for 20,827, so with 20,824 free it read as if it fitted and said REFUSED."""
    import re
    from types import SimpleNamespace
    from woof.hex import forecast_door

    ask = dict(mesh="m", cells=37810, total_bytes=32 << 30, headroom_bytes=None, registry={}, suite="gfs_v17",
               run_mode="active")
    required = forecast_door.admission_verdict(free_bytes=32 << 30, **ask).required_bytes
    for free, word in ((required - (3 << 20), "REFUSED"), (required, "admitted")):
        verdict = forecast_door.admission_verdict(free_bytes=free, **ask)
        assert verdict.predicted_bytes + verdict.headroom_bytes == verdict.required_bytes == required
        forecast_door._print_admission(SimpleNamespace(mesh="m", cells=37810, invariant_selection="v", invariant=None), verdict)
        line = capsys.readouterr().out.splitlines()[0]
        parts = {key: float(value.replace(",", "")) for key, value in re.findall(r"(\w+)=([\d,.]+) MiB", line)}
        assert line.endswith(word) and (parts["predicted"] + parts["margin"] <= parts["free"] + 0.11) is (word == "admitted")
    with pytest.raises(forecast_door.ForecastDoorRefusal) as said:
        forecast_door.require_admitted(forecast_door.admission_verdict(free_bytes=required - (3 << 20), **ask))
    assert forecast_door._mib(required) in str(said.value) and "rate classes" in str(said.value)


def test_the_notes_are_wired_into_the_door_and_the_case_reader():
    src = Path(__file__).resolve().parents[1] / ".." / ".." / "woof" / "hex"
    door = (src / "forecast_door.py").read_text()
    assert "active_lts_note(getattr(physics, \"suite\", None), arguments)" in door
    assert "moving_note(case[\"physics_args\"])" in (src / "moving_case.py").read_text()
