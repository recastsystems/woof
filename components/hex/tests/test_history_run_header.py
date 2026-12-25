"""A default global run's files say what ran: the program, its versions, the suite, its schemes and the time step.

THE BREAKAGE (0.7.13, the default ``gfs_v17`` global run): the header held task numbers, a fixed engine commit and notes
on Grell-Freitas, which that suite does not run, and no suite, version or time step.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

CELLS, EDGES, LEVELS = 7, 21, 3


@pytest.fixture()
def driver(monkeypatch):
    from woof.hex.drivers import run_cuda_v841_full_physics_x4 as proof
    for name, value in (("N_CELLS", CELLS), ("N_EDGES", EDGES), ("N_LEVELS", LEVELS), ("N_INTERFACES", LEVELS + 1),
                        ("N_SOIL_LEVELS", 0), ("DT_SECONDS", 300.0)):
        monkeypatch.setattr(proof, name, value)
    return proof


def _write(proof, path, host):
    mesh = SimpleNamespace(indexToCellID=np.arange(1, CELLS + 1), indexToEdgeID=np.arange(1, EDGES + 1),
                           latEdge=np.zeros(EDGES), lonEdge=np.zeros(EDGES), latCell=np.zeros(CELLS),
                           lonCell=np.zeros(CELLS))
    host = {"prepared": SimpleNamespace(mesh=mesh), "constructor_values": {"terrain_height_m": np.zeros(CELLS)}, **host}
    static = proof._static_output_fields(host)
    arrays = {"theta": np.full((LEVELS, CELLS), 300.0, np.float32)}
    proof.write_snapshot_netcdf(path, {"arrays": arrays, "receipt": {"step": 1}, "valid_time": "2026-12-16_13:00:00",
                                       "start_time": "2026-12-16_12:00:00"}, static)
    with netCDF4.Dataset(path) as data:
        return {name: data.getncattr(name) for name in data.ncattrs()}


def test_a_gfs_v17_file_names_its_suite_schemes_versions_and_step(tmp_path, driver):
    import woof.hex
    from woof.hex.physics_suites import resolve_physics
    physics = resolve_physics("gfs_v17")
    header = _write(driver, tmp_path / "gfs.nc", {"physics": physics, "convection": {"scheme": "gfs-sas"}})
    assert header["config_physics_suite"] == "gfs_v17"
    for name, scheme in physics.selectors.items():
        assert header[name] == scheme
    assert header["gpuwm_hex_version"] == woof.hex.__version__ and header["gpuwm_hex_version"] in header["source"]
    assert header["gpuwm_version"] and header["numerics"] in ("fast", "strict")
    assert float(header["config_dt"]) == 300.0
    assert header["config_start_time"] == "2026-12-16_12:00:00"
    text = " ".join(f"{k} {v}" for k, v in header.items()).lower()
    assert "task-" not in text and "freitas" not in text and "arwen_commit" not in text and "gf_" not in header


def test_a_rule_is_written_as_the_scheme_it_chose(tmp_path, driver):
    from woof.hex.physics_suites import resolve_physics
    physics = resolve_physics("arwen_mpas_column")
    assert physics.selectors["config_convection_scheme"] == "auto"
    header = _write(driver, tmp_path / "gf.nc", {"physics": physics, "convection": {"scheme": "cu_grell_freitas"}})
    assert header["config_convection_scheme"] == "cu_grell_freitas"
    assert "Grell-Freitas" in header["config_convection_scheme_note"]
