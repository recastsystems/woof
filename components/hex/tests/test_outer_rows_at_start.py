"""A region whose start and edges come from different runs: the two outermost rows start on the edge run's air.

THE BREAKAGE THESE PREVENT (woof hex 0.7.15): the model sets temperature, wind and vapour of rows 6 and 7 from the edge
files at every step and moves their density by the edge files' rate alone, so with a start of HRRR 12 UTC and edges of HRRR
06 UTC the rows kept the weight of the start run's air for the whole forecast: 0.65 hPa off along the rim, 1.6 at worst.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.driver import load_mpas_initial_state
from woof.hex.lbc import LBC_REQUIRED_VARIABLES, outer_rows_at_start

netCDF4 = pytest.importorskip("netCDF4")

NZ = 4
MASK = np.array([0, 1, 2, 3, 4, 5, 6, 7, 6, 0], dtype=np.int32)
N = MASK.size
START = datetime(2026, 12, 22, 12)
F = "%Y-%m-%d_%H:%M:%S"


def _stamp(dataset, when):
    dataset.createDimension("StrLen", 64)
    dataset.createVariable("xtime", "S1", ("Time", "StrLen"))[0] = np.frombuffer(
        when.strftime(F).ljust(64).encode(), dtype="S1")


def _air(seed):
    """Density, temperature and vapour of a run at (cells, levels), a fraction of a per cent from another run's."""
    draw = np.random.default_rng(seed)
    height = np.arange(NZ, dtype=np.float32)
    return {"rho": (1.1 - 0.1 * height + 0.004 * draw.standard_normal((N, NZ))).astype("f4"),
            "theta": (295 + 4 * height + 0.8 * draw.standard_normal((N, NZ))).astype("f4"),
            "qv": (0.012 - 0.002 * height + 0.001 * draw.standard_normal((N, NZ))).astype("f4")}


def _edges(folder, when, air):
    folder.mkdir(exist_ok=True)
    path = folder / f"lbc.{when:%Y-%m-%d_%H.%M.%S}.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_DATA") as d:
        for name, size in (("nVertLevels", NZ), ("nVertLevelsP1", NZ + 1), ("nCells", N), ("nEdges", N), ("Time", None)):
            d.createDimension(name, size)
        for name, dims in LBC_REQUIRED_VARIABLES.items():
            d.createVariable(name, "f4", dims)[0] = air.get(name[4:], np.zeros([d.dimensions[k].size for k in dims[1:]], "f4"))
        _stamp(d, when)
    return path


def _start(path, air):
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_DATA") as d:
        for name, size in (("nVertLevels", NZ), ("nVertLevelsP1", NZ + 1), ("nCells", N), ("nEdges", N), ("Time", None)):
            d.createDimension(name, size)
        cell = ("Time", "nCells", "nVertLevels")
        base = {"rho_base": 1.1 - 0.1 * np.arange(NZ), "theta_base": 295 + 4.0 * np.arange(NZ)}
        for name, value in {**air, **{k: np.broadcast_to(v.astype("f4"), (N, NZ)) for k, v in base.items()}}.items():
            d.createVariable(name, "f4", cell)[0] = value
        d.createVariable("u", "f4", ("Time", "nEdges", "nVertLevels"))[0] = 5.0
        d.createVariable("w", "f4", ("Time", "nCells", "nVertLevelsP1"))[0] = 0.0
        _stamp(d, START)
    return path


def _load(path, **words):
    ones = np.ones((NZ, N), dtype="f4")
    grid = SimpleNamespace(zz=ones * np.float32(0.98), fzm=np.full(NZ, 0.5, "f4"), fzp=np.full(NZ, 0.5, "f4"),
                           zxu=np.zeros((NZ, N), "f4"), n_vert_levels=NZ)
    cells = np.stack([np.arange(N), np.arange(1, N + 1)], axis=1)
    cells[-1, 1] = -1
    mesh = SimpleNamespace(arrays={"cellsOnEdge": cells, "areaCell": np.ones(N), "dcEdge": np.ones(N)})
    return load_mpas_initial_state(path, mesh, grid, cold_start=True, return_saved_diagnostics=True,
                                   allow_regional_sentinels=True, **words)


def _words(loaded):
    state, _reference, saved = loaded
    return {**{name: np.asarray(getattr(state, name)) for name in ("rho", "rho_theta", "rho_u", "rho_w")},
            **{name: np.asarray(getattr(saved, name)) for name in ("theta_m", "pressure_perturbation", "exner",
                                                                   "density_perturbation", "rho_theta_perturbation")}}


@pytest.mark.parametrize("reader", ["classic", "bridge"])
def test_the_outer_rows_take_the_edge_run_s_air_and_every_other_cell_keeps_the_start(tmp_path, monkeypatch, reader):
    if reader == "bridge":
        monkeypatch.setenv("WOOF_HEX_CLASSIC_READ", "off")
    own, edge = _air(1), _air(2)
    rows = outer_rows_at_start([_edges(tmp_path / "lbc", START, edge),
                                _edges(tmp_path / "lbc", START + timedelta(hours=1), _air(3))], START, MASK)
    assert rows["cells"].tolist() == [6, 7, 8]
    start = _start(tmp_path / "init.nc", own)
    mixed = {name: np.where((MASK >= 6)[:, None], edge[name], own[name]) for name in own}
    got, want, plain = (_words(_load(start, outer_rows=rows)), _words(_load(_start(tmp_path / "mixed.nc", mixed))),
                        _words(_load(start)))
    for name in want:       # rho, temperature, pressure, Exner and the coupled wind all belong to the same air
        assert got[name].tobytes() == want[name].tobytes(), name
    inner = np.flatnonzero(MASK < 6)
    for name in ("rho", "theta_m", "pressure_perturbation"):
        assert got[name][:, inner].tobytes() == plain[name][:, inner].tobytes(), name
        assert not np.array_equal(got[name][:, rows["cells"]], plain[name][:, rows["cells"]])


def test_the_vapour_the_forecast_carries_is_the_one_its_outer_rows_temperature_was_made_with(tmp_path):
    """THE BREAKAGE THIS PREVENTS (found before a release): density and theta_m of the rows came from the edge files and the
    vapour the forecast carries stayed the start's, so the first map's outer rows were too warm or too cold by the
    difference of the two vapours (theta = theta_m / (1 + 1.61 qv))."""
    from woof.hex.mpasphys.runtime_v842 import _finish_regional_inputs
    own, edge = _air(1), _air(2)
    start = _start(tmp_path / "init.nc", own)
    want = np.where((MASK >= 6)[:, None], edge["qv"], own["qv"]).T
    rows = outer_rows_at_start([_edges(tmp_path / "lbc", START, edge)], START, MASK)
    loaded = _load(start, outer_rows=rows, scalar_names=("qv",))
    state = loaded[0]
    assert rows["taken"] and np.asarray(state.scalars)[0].tobytes() == np.ascontiguousarray(want).tobytes()
    theta = np.asarray(state.rho_theta) / np.asarray(state.rho) / (1 + 461.6 / 287 * np.asarray(state.scalars)[0])
    np.testing.assert_allclose(theta[:, MASK >= 6], edge["theta"].T[:, MASK >= 6], rtol=5e-7)
    # The route of the MPAS and hrrrv5 suites takes the block of all scalars from the pool.
    block = np.zeros((3, NZ, N), "f4"); block[1] = own["qv"].T
    finish = lambda words, given: _finish_regional_inputs(SimpleNamespace(arrays={}, n_cells=N), None, None,
        SimpleNamespace(), None, None, ("qc", "qv", "qr"), words.copy(), {k: np.zeros((6, N + 1), "f4") for k in (
            "defc_a", "defc_b")}, True, given)[3].scalars
    got = finish(block, rows)
    assert got[1].tobytes() == np.ascontiguousarray(want).tobytes() and not got[[0, 2]].any()
    # One run: neither block is touched.
    one = outer_rows_at_start([_edges(tmp_path / "one", START, {**edge, "rho": own["rho"]})], START, MASK)
    state = _load(start, outer_rows=one, scalar_names=("qv",))[0]
    assert one["taken"] is False and np.array_equal(np.asarray(state.scalars)[0], own["qv"].T)
    assert finish(block, one).tobytes() == block.tobytes() == finish(block, None).tobytes()


def test_the_density_of_the_outer_rows_is_the_edge_run_s_after_hours_of_the_model_s_own_steps(tmp_path):
    from woof.hex.regional_v841 import adjust_dynamics_speczone_tend
    own, series = _air(1), [_air(seed) for seed in (2, 3, 4)]
    paths = [_edges(tmp_path / "lbc", START + timedelta(hours=k), air) for k, air in enumerate(series)]
    start, spec = _start(tmp_path / "init.nc", own), (MASK >= 6).astype("f4")
    masks = SimpleNamespace(bdy_mask_cell=MASK, bdy_mask_edge=MASK, spec_zone_mask_cell=spec, spec_zone_mask_edge=spec,
                            spec_cells=np.flatnonzero(spec), spec_edges=np.flatnonzero(spec))

    def after_two_hours(state):
        rho, zz = np.asarray(state.rho).astype("f8"), 0.98
        for hour in range(2):
            rate = ((series[hour + 1]["rho"] - series[hour]["rho"]).T / zz / 3600).astype("f4")
            for _ in range(180):
                tend = {name: np.zeros((NZ, N), "f4") for name in ("tend_ru", "tend_rho", "tend_rt")}
                adjust_dynamics_speczone_tend(masks=masks, tend_rw=np.zeros((NZ + 1, N), "f4"), **tend, ru_driving_tend=rate,
                                              rt_driving_tend=rate, rho_driving_tend=rate)
                rho += 20.0 * tend["tend_rho"]
        return np.abs(rho * zz - series[2]["rho"].T)[:, MASK >= 6].max()

    kept = after_two_hours(_load(start)[0])
    mended = after_two_hours(_load(start, outer_rows=outer_rows_at_start(paths, START, MASK))[0])
    assert kept > 3e-3 and mended < 2e-6


def test_a_start_from_the_same_run_is_bit_for_bit_the_start_file(tmp_path):
    """The two programs that write a start and its first edge file round the last figure of the density differently, and
    the start's own temperature differs a little in cloud: neither makes it another run's air."""
    own = _air(1)
    edge = {**own, "rho": np.nextafter(own["rho"], np.float32(9)), "theta": own["theta"] + np.float32(0.2)}
    rows = outer_rows_at_start([_edges(tmp_path / "lbc", START, edge)], START, MASK)
    start = _start(tmp_path / "init.nc", own)
    got, plain = _words(_load(start, outer_rows=rows)), _words(_load(start))
    assert all(got[name].tobytes() == plain[name].tobytes() for name in plain)


def test_a_start_between_two_edge_hours_takes_the_air_between_them(tmp_path):
    a, b = _air(2), _air(3)
    paths = [_edges(tmp_path / "lbc", START, a), _edges(tmp_path / "lbc", START + timedelta(hours=1), b)]
    rows = outer_rows_at_start(paths, START + timedelta(minutes=15), MASK)
    for name in ("rho", "theta", "qv"):
        np.testing.assert_allclose(rows[name], (0.75 * a[name] + 0.25 * b[name])[MASK >= 6].T, rtol=3e-7)


def test_the_suite_route_asks_for_the_edge_run_s_rows_but_not_in_exact_mode_or_on_a_warm_start(tmp_path):
    from woof.hex.mpasphys.runtime_v842 import edge_rows_at_start
    _edges(tmp_path / "lbc", START, _air(2))
    layout = SimpleNamespace(configs={"config_start_time": START.strftime(F)})
    mesh = SimpleNamespace(arrays={"bdyMaskCell": MASK})
    given = SimpleNamespace(lbc_dir=tmp_path / "lbc", physics_mode=None)
    assert edge_rows_at_start(given, layout, mesh, True)["cells"].tolist() == [6, 7, 8]
    assert edge_rows_at_start(given, layout, mesh, False) is None
    given._edges_own_outer_rows = False
    assert edge_rows_at_start(given, layout, mesh, True) is None
    assert edge_rows_at_start(SimpleNamespace(lbc_dir=tmp_path / "lbc", physics_mode="exact"), layout, mesh, True) is None
    assert edge_rows_at_start(SimpleNamespace(lbc_dir=None), layout, mesh, True) is None
