"""The edges drive the aerosol pair at the start's values where the boundary series has none.

THE BREAKAGE (Louisiana, 28 Dec 2024 18Z, 3 km region, HRRR start and edges, aerosol-aware Thompson): ``rw_mpas_lbc``
writes no lbc_nwfa or lbc_nifa, so the pair was not driven at the edges, and the air that came in over them carried no
aerosol: the water-friendly aerosol in the outer 100 km fell from 2.2e9 to 1.8e7 per kg in two hours.  The microphysics
then made cloud of a few large droplets that rained at once, north-south bands of 20 to 40 dBZ drawn out from the
southern edge over the Gulf, where radar and HRRR had none.  Native init_atmosphere writes the pair from the start's
monthly climatology; the edges now hold the start's own values, read from the initial-conditions file.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.lbc import (HELD_START_SCALARS, LBC_OPTIONAL_SCALAR_VARIABLES, LBC_REQUIRED_VARIABLES, LbcFileError,
                         LbcInventory, LbcPool, start_values_for_edges)
from woof.hex.partition_regional_v841 import read_lbc_rows

netCDF4 = pytest.importorskip("netCDF4")
pytest.importorskip("woof.netcdf_bridge")

N_CELLS, N_EDGES, NZ = 37, 101, 5
MODEL = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "nc", "nwfa", "nifa")
LEADING = tuple(f"lbc_{name}" for name in MODEL[:9])
CARRIED = LEADING[1:]


def write_lbc(path: Path, xtime: str, seed: int, extra=CARRIED) -> Path:
    rng = np.random.default_rng(seed)
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_DATA") as d:
        d.createDimension("nVertLevels", NZ)
        d.createDimension("nCells", N_CELLS)
        d.createDimension("Time", None)
        d.createDimension("nEdges", N_EDGES)
        d.createDimension("nVertLevelsP1", NZ + 1)
        d.createDimension("StrLen", 64)
        schema = {**LBC_REQUIRED_VARIABLES, **{n: LBC_OPTIONAL_SCALAR_VARIABLES[n] for n in extra}}
        for name, dims in schema.items():
            v = d.createVariable(name, "f4", dims)
            v[0] = np.abs(rng.standard_normal(tuple(d.dimensions[n].size for n in dims[1:]))).astype(np.float32)
        xt = d.createVariable("xtime", "S1", ("Time", "StrLen"))
        xt[0] = np.frombuffer(xtime.ljust(64).encode("ascii"), dtype="S1")
    return path


def write_init(path: Path) -> tuple[Path, dict[str, np.ndarray]]:
    rng = np.random.default_rng(11)
    values = {"nwfa": (2.0e9 + 1.0e9 * rng.random((N_CELLS, NZ))).astype(np.float32),
              "nifa": (6.0e5 + 3.0e5 * rng.random((N_CELLS, NZ))).astype(np.float32)}
    with netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_DATA") as d:
        d.createDimension("Time", None)
        d.createDimension("nCells", N_CELLS)
        d.createDimension("nVertLevels", NZ)
        for name, value in values.items():
            d.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))[0] = value
    return path, values


def series(tmp_path: Path, extra=CARRIED) -> list[Path]:
    return [write_lbc(tmp_path / f"lbc.2024-12-28_{hour}.00.00.nc", f"2024-12-28_{hour}:00:00", int(hour), extra)
            for hour in ("18", "19", "20")]


def test_the_edges_hold_the_start_aerosol_where_the_series_has_none(tmp_path):
    from woof.hex.drivers.run_cuda_v841_forecast import held_start_scalars

    files = series(tmp_path)
    held = held_start_scalars(files[0], MODEL, LEADING)
    assert held == ("lbc_nwfa", "lbc_nifa") and set(held) <= set(HELD_START_SCALARS)
    init, values = write_init(tmp_path / "init.nc")
    start = start_values_for_edges(init, held)
    pool = LbcPool(LbcInventory(files), scalar_names=(*LEADING, *held), compute_tendencies=False)
    pool.hold(start)
    first = pool.start(datetime(2024, 12, 28, 18))
    later = [pool.advance(), pool.advance()]
    for admitted in (first, *later):
        for name in held:
            # The start's own words on every boundary time: the air coming in carries the start's aerosol, not none.
            assert admitted.fields[name].tobytes() == values[name[4:]].tobytes(), (admitted.valid_time, name)
        assert admitted.fields["lbc_qv"].shape == (N_CELLS, NZ)


def test_a_series_that_carries_the_pair_drives_it_from_its_files(tmp_path):
    from woof.hex.drivers.run_cuda_v841_forecast import held_start_scalars

    files = series(tmp_path, extra=(*CARRIED, "lbc_nwfa", "lbc_nifa"))
    assert held_start_scalars(files[0], MODEL, LEADING) == ()


def test_the_pair_is_held_only_right_after_the_driven_rows(tmp_path):
    """The driven rows stay a leading block of the model species: with a gap before the pair, nothing is held."""
    from woof.hex.drivers.run_cuda_v841_forecast import held_start_scalars

    files = series(tmp_path)
    assert held_start_scalars(files[0], MODEL, LEADING[:5]) == ()


def test_a_rank_takes_its_own_rows_of_the_held_values(tmp_path):
    files = series(tmp_path)
    init, values = write_init(tmp_path / "init.nc")
    cut = SimpleNamespace(cell_l2g=np.array([4, 0, 36, 17, 18, 19, 2]), edge_l2g=np.array([100, 0, 50, 51, 7, 3]),
                          _global_cells=N_CELLS, _global_edges=N_EDGES)
    pool = LbcPool(LbcInventory(files), scalar_names=(*LEADING, "lbc_nwfa", "lbc_nifa"), compute_tendencies=False,
                   reader=lambda path, extra_scalars=(): read_lbc_rows(path, extra_scalars, cut))
    pool._held_layout = cut  # what PartitionLbcPoolV841 sets on the pool it reads through
    pool.hold(start_values_for_edges(init, ("lbc_nwfa", "lbc_nifa")))
    admitted = pool.start(datetime(2024, 12, 28, 18))
    for name in ("nwfa", "nifa"):
        assert admitted.fields[f"lbc_{name}"].tobytes() == values[name][cut.cell_l2g].tobytes()


def test_values_for_another_mesh_are_refused(tmp_path):
    files = series(tmp_path)
    pool = LbcPool(LbcInventory(files), scalar_names=(*LEADING, "lbc_nwfa"), compute_tendencies=False)
    pool.hold({"lbc_nwfa": np.ones((N_CELLS + 1, NZ), np.float32)})
    with pytest.raises(LbcFileError, match="held lbc_nwfa"):
        pool.start(datetime(2024, 12, 28, 18))
