"""The RUC soil replay takes its own source init's start time, not the shared capsule's.

THE BREAKAGE THIS PREVENTS (60 km, rrfs_v2_tempo_candidate, 1 Dec 2026; LONG-STEP-FIX.md): every init on a mesh
restamps the shared vertical capsule's config_start_time; rw_mpas_init copies the capsule's attributes and stamps no
clock, so a RUC replay run after another cycle was initialised on the same mesh carried that cycle's clock and the
forecast refused "--start-time '2024-05-21_00:00:00' disagrees with the init's config_start_time
'2024-05-22_00:00:00'". Host-only: the start door, which the replay runs, is replaced by a stand-in that reads the static
as the door does and copies the capsule's clock as rw_mpas_init does."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from argparse import Namespace
from pathlib import Path

from netCDF4 import Dataset

from woof.hex import init_door, init_physics, physics_suites, published_static, start_again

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


def _replayed(tmp_path, monkeypatch, *, static=None, record=None, seen=None):
    """A Noah start of four soil levels, replayed for RUC. ``static`` and ``record`` are the start's static file and what its
    provenance says beside the command; ``seen`` gets the static the engine was given, while it was there."""
    init = tmp_path / "init.nc"
    _nc(init, clock=SOURCE_CLOCK, soil=4)
    capsule = tmp_path / "vertical-artifact.nc"
    _nc(capsule, clock=OTHER_CYCLE, soil=4)   # another cycle's init restamped the shared capsule
    met, reference = tmp_path / "met.bin", tmp_path / "reference.nc"
    for path in (met, reference):
        path.write_bytes(b"x")
    if static is None:
        static = tmp_path / "static.nc"
        static.write_bytes(b"x")
    argv = ["rw_mpas_init", "--met", str(met), "--static", str(static), "--capsule", str(capsule),
            "--reference", str(reference), "--out", str(init)]
    argv += ["--start-time", SOURCE_CLOCK]
    for key in ("nfglevels", "nfgsoillevels", "extrap-airtemp", "use-spechumd", "theta-adv-order", "coef-3rd-order",
                "virtual-factor", "deep-soil-moisture", "landuse-table", "frac-seaice", "tsk-seaice-threshold",
                "oned-underflow", "model-name", "core-name", "model-version", "git-version"):
        argv += ["--" + key, "1"]
    (tmp_path / "init.nc.provenance.json").write_text(json.dumps({
        "engine_argv": argv,
        "inputs": {"met": {"path": str(met), "sha256": _sha(met)}, "capsule": None, "reference": None,
                   "static": {"path": str(static), "sha256": _sha(static)}},
        "output": {"sha256": _sha(init)}, **(record or {})}))

    def start_door(command, *, env, **kwargs):
        # `woof hex init`: the static read through published_static, global attributes copied from the capsule by
        # rw_mpas_init; --start-time is not stamped over a clock the capsule carries.
        assert command[1:4] == ["-m", "woof.hex.cli", "init"]
        said = dict(zip(command[4::2], command[5::2]))
        out = Path(said["--out"])
        with Dataset(said["--capsule"]) as cap:
            clock = str(cap.getncattr("config_start_time"))
        with monkeypatch.context() as inside:
            inside.setitem(os.environ, published_static.ENV, env[published_static.ENV])
            with published_static.as_read(said["--static"], out.parent) as (read, form):
                _nc(out, clock=clock, soil=9)
                if seen is not None:
                    seen(read, out)
        published_static.complete_start(out, form)
        Path(f"{out}.provenance.json").write_text(json.dumps({
            "engine_argv": ["rw_mpas_init", *command[4:]], "published_static": form}))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(physics_suites, "load_table", lambda: {"options": {
        "config_lsm_scheme": {"sf_ruc": {"carried": {"n_soil_levels": 9, "land_surface_scheme": "ruc"}}},
        "config_microp_scheme": {"mp_test": {"carried": {"requires_aerosol_climatology": False}}}}})
    monkeypatch.setattr(init_physics, "_forecast_row", lambda p, s: Namespace(names=lambda: ("qv",), mp_physics=8))
    monkeypatch.setattr(init_physics, "aerosol_status", lambda engine, path: {"analysis_pair": True,
                                                                              "soil_category_mismatches": 0})
    monkeypatch.setattr(init_door, "resolve_engine", lambda value: "rw_mpas_init")
    monkeypatch.setattr(start_again.subprocess, "run", start_door)
    monkeypatch.setattr(init_physics, "initialize_species", lambda engine, target, selection, arguments: {})
    monkeypatch.setattr(init_physics, "source_absent_fill", lambda *a, **k: {})

    physics = {"selectors": {"config_lsm_scheme": "sf_ruc", "config_microp_scheme": "mp_test"}}
    return init_physics._prepare_ordinary_init(init, tmp_path / "physics-init.nc", physics, SOURCE_CLOCK)


def test_the_ruc_replay_carries_its_source_init_clock_not_the_capsules(tmp_path, monkeypatch):
    out, receipt = _replayed(tmp_path, monkeypatch)
    with Dataset(out) as ds:
        assert len(ds.dimensions["nSoilLevels"]) == 9
        assert str(ds.getncattr("config_start_time")) == SOURCE_CLOCK
    assert receipt["soil_levels"] == 9
