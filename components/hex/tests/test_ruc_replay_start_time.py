"""The RUC soil replay takes its own source init's start time, not the shared capsule's.

THE BREAKAGE THIS PREVENTS (60 km, rrfs_v2_tempo_candidate, 1 Dec 2026; LONG-STEP-FIX.md): every init on a mesh
restamps the shared vertical capsule's config_start_time; rw_mpas_init copies the capsule's attributes and stamps no
clock, so a RUC replay run after another cycle was initialised on the same mesh carried that cycle's clock and the
forecast refused "--start-time '2024-05-21_00:00:00' disagrees with the init's config_start_time
'2024-05-22_00:00:00'". Host-only: rw_mpas_init is replaced by a stand-in that copies the capsule's clock as it does."""
from __future__ import annotations

import hashlib
import json
import subprocess
from argparse import Namespace
from pathlib import Path

from netCDF4 import Dataset

from woof.hex import init_door, init_physics, physics_suites

SOURCE_CLOCK = "2024-05-21_00:00:00"
OTHER_CYCLE = "2024-05-22_00:00:00"


def _nc(path: Path, *, clock: str, soil: int) -> None:
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("nCells", 4)
        ds.createDimension("nSoilLevels", soil)
        ds.setncattr("config_start_time", clock)
        ds.createVariable("qv", "f4", ("nCells",))[:] = 0.0


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_ruc_replay_carries_its_source_init_clock_not_the_capsules(tmp_path, monkeypatch):
    init = tmp_path / "init.nc"
    _nc(init, clock=SOURCE_CLOCK, soil=4)
    capsule = tmp_path / "vertical-artifact.nc"
    _nc(capsule, clock=OTHER_CYCLE, soil=4)   # another cycle's init restamped the shared capsule
    met, static, reference = (tmp_path / n for n in ("met.bin", "static.nc", "reference.nc"))
    for path in (met, static, reference):
        path.write_bytes(b"x")
    argv = ["rw_mpas_init", "--met", str(met), "--static", str(static), "--capsule", str(capsule),
            "--reference", str(reference), "--out", str(init)]
    for key in ("nfglevels", "nfgsoillevels", "extrap-airtemp", "use-spechumd", "theta-adv-order", "coef-3rd-order",
                "virtual-factor", "deep-soil-moisture", "landuse-table", "frac-seaice", "tsk-seaice-threshold",
                "oned-underflow", "model-name", "core-name", "model-version", "git-version"):
        argv += ["--" + key, "1"]
    (tmp_path / "init.nc.provenance.json").write_text(json.dumps({
        "engine_argv": argv,
        "inputs": {"met": {"path": str(met), "sha256": _sha(met)}, "capsule": None, "reference": None},
        "output": {"sha256": _sha(init)}}))

    def fake_rw_mpas_init(command, **kwargs):
        # rw_mpas_init: global attributes copied from the capsule; --start-time is not stamped.
        out = Path(command[command.index("--out") + 1])
        with Dataset(command[command.index("--capsule") + 1]) as cap:
            clock = str(cap.getncattr("config_start_time"))
        _nc(out, clock=clock, soil=9)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(physics_suites, "load_table", lambda: {"options": {
        "config_lsm_scheme": {"sf_ruc": {"carried": {"n_soil_levels": 9, "land_surface_scheme": "ruc"}}},
        "config_microp_scheme": {"mp_test": {"carried": {"requires_aerosol_climatology": False}}}}})
    monkeypatch.setattr(init_physics, "_forecast_row", lambda p, s: Namespace(names=lambda: ("qv",), mp_physics=8))
    monkeypatch.setattr(init_physics, "aerosol_status", lambda engine, path: {"analysis_pair": True,
                                                                              "soil_category_mismatches": 0})
    monkeypatch.setattr(init_door, "resolve_engine", lambda value: "rw_mpas_init")
    monkeypatch.setattr(init_physics.subprocess, "run", fake_rw_mpas_init)
    monkeypatch.setattr(init_physics, "initialize_species", lambda engine, target, selection, arguments: {})
    monkeypatch.setattr(init_physics, "source_absent_fill", lambda *a, **k: {})

    physics = {"selectors": {"config_lsm_scheme": "sf_ruc", "config_microp_scheme": "mp_test"}}
    out, receipt = init_physics._prepare_ordinary_init(init, tmp_path / "physics-init.nc", physics, SOURCE_CLOCK)
    with Dataset(out) as ds:
        assert len(ds.dimensions["nSoilLevels"]) == 9
        assert str(ds.getncattr("config_start_time")) == SOURCE_CLOCK
    assert receipt["soil_levels"] == 9
