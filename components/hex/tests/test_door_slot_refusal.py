# SPDX-License-Identifier: Apache-2.0
"""A convection choice with no GPU route stops at the regional and global doors before anything is built or fetched.

THE BREAKAGE THIS PREVENTS (0.6.2, 21 Nov 2026): `woof hex regional --point 38.5,-93.0 --radius-km 800 --fine-dx-m 10000
--background-km 80 --source hrrr --cycle 2024-05-21T15 --hours 1 --forecast-arg=--physics-suite=hrrrv5
--forecast-arg=--physics=config_convection_scheme=cu_tiedtke`, from a fresh install, built the mesh, fetched HRRR and built
the start and the boundaries (17 GB, 282 s) before the forecast door refused cu_tiedtke, which has no GPU slot beside
hrrrv5's other schemes. The forecast door's own refusal is now read in the door's plan, before the mesh.
cu_tiedtke and the classic MM5 surface layer have run on the GPU with hrrrv5 since 21 Dec 2026; the choice with no GPU slot
used here is CAM's longwave radiation.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from woof.hex.cli import build_parser  # noqa: E402
from woof.hex.mpasphys.forecast_v842 import forecast_args_slot_refusal  # noqa: E402

HRRRV5 = ["--physics-suite", "hrrrv5"]
CPU_ONLY = ["--physics", "config_radt_lw_scheme=cam_lw"]


def _no_native_library(monkeypatch):
    """No native MPAS library is installed or named, as on every install of a release (none ships one)."""
    from woof.hex.mpasphys import resources_build

    def refuse(*_a, **_k):
        raise resources_build.PhysicsResourceError("not installed")

    monkeypatch.setattr(resources_build, "resolve_resource", refuse)
    monkeypatch.delenv("MPAS_NATIVE_LIBRARY", raising=False)


def test_a_cpu_slot_is_read_from_the_flags(monkeypatch) -> None:
    _no_native_library(monkeypatch)
    refusal = forecast_args_slot_refusal([*HRRRV5, *CPU_ONLY])
    assert refusal is not None and "radiation_lw=cam_lw " in refusal
    assert "--physics config_radt_lw_scheme=rrtmg_lw" in refusal


@pytest.mark.parametrize("flags", [
    [],
    HRRRV5,
    [*HRRRV5, "--physics", "config_convection_scheme=cu_grell_freitas"],
    ["--physics-suite", "convection_permitting"],
    [*HRRRV5, "--physics", "config_convection_scheme=cu_tiedtke"],
    [*HRRRV5, *CPU_ONLY, "--native-physics-library", "/site/libmpas.so"],
])
def test_choices_the_forecast_door_runs_pass(monkeypatch, flags) -> None:
    _no_native_library(monkeypatch)
    assert forecast_args_slot_refusal(flags) is None


@pytest.mark.parametrize("flags,names", [
    (["--physics-suite", "no-such-suite"], "no-such-suite"),
    ([*HRRRV5, "--physics", "config_pbl_scheme=bl_none_such"], "bl_none_such"),
    (["--physics-suite", "rrfs_v2_dev", "--physics", "mp_physics=999"], "999"),
    (["--physics-suite", "gfs_v17", "--physics", "config_convection_scheme=off", "--physics", "shalconv=0"], "shalconv"),
    (["--physics", "config_pbl_scheme=bl_mynn", "--physics", "config_radt_cld_scheme=cld_fraction"], "MYNN"),
    (["--physics-suite", "gfs_v17", "--physics", "bl_pbl_physics=77"], "no pbl option '77'"),
    (["--physics", "config_pbl_scheme=bl_ysu", "--physics", "config_sfclayer_scheme=sf_mynn"], "sf_sfclay_physics"),
    (["--physics-namelist", "/no/such/namelist.atmosphere"], "/no/such/namelist.atmosphere"),
    (["--acoustic-substeps", "four"], "--acoustic-substeps"),
    (["--wind-farms", "uswtdb"], "require MYNN"),
    (["--physics-suite", "gfs_v17", "--wind-farms", "uswtdb"], "require MYNN"),
    (["--physics-suite", "convection_permitting", "--wind-farms", "/no/such/table.txt"], "no such turbine table"),
])
def test_a_choice_the_forecast_door_refuses_is_named_at_plan_time(monkeypatch, flags, names) -> None:
    """0.7.13 answered None to each of these: the mesh was built and the start downloaded before the refusal."""
    _no_native_library(monkeypatch)
    refusal = forecast_args_slot_refusal(flags)
    assert refusal is not None and names in refusal


def test_turbines_run_with_mynn_on_a_globe_and_are_named_for_a_region(monkeypatch) -> None:
    _no_native_library(monkeypatch)
    flags = ["--physics-suite", "convection_permitting", "--wind-farms", "uswtdb"]
    assert forecast_args_slot_refusal(flags) is None
    assert "complete Voronoi globe" in forecast_args_slot_refusal(flags, limited_area=True)


def _regional(*words: str):
    from woof.hex import regional_door

    arguments = build_parser().parse_args(["regional", "--point", "38.5,-93.0", "--radius-km", "800", "--fine-dx-m",
                                           "10000", "--background-km", "80", "--source", "hrrr", "--cycle",
                                           "2024-05-21T15", "--hours", "1", "--work-dir", "/nonexistent/door-plan-only",
                                           *words])
    return regional_door, arguments


def test_the_regional_door_refuses_before_the_mesh(monkeypatch) -> None:
    _no_native_library(monkeypatch)
    regional_door, arguments = _regional("--forecast-arg=--physics-suite=hrrrv5",
                                         "--forecast-arg=--physics=config_radt_lw_scheme=cam_lw")
    started = []
    monkeypatch.setattr(regional_door, "_start_source_prefetch", lambda *a, **k: started.append(a))
    with pytest.raises(regional_door.RegionalRefusal, match="cam_lw runs only on the CPU here"):
        regional_door.plan(arguments)
    assert not started


def test_the_regional_door_plans_grell_freitas_with_hrrrv5(monkeypatch) -> None:
    _no_native_library(monkeypatch)
    regional_door, arguments = _regional("--forecast-arg=--physics-suite=hrrrv5",
                                         "--forecast-arg=--physics=config_convection_scheme=cu_grell_freitas")
    assert regional_door.plan(arguments)["source"]["id"] == "hrrr"


def test_the_global_door_refuses_before_the_mesh(monkeypatch) -> None:
    _no_native_library(monkeypatch)
    from woof.hex import global_door

    arguments = build_parser().parse_args(["global", "--row", "global-120km", "--cycle", "2026-11-20T00",
                                           "--forecast-arg=--physics-suite=hrrrv5",
                                           "--forecast-arg=--physics=config_radt_lw_scheme=cam_lw",
                                           "--work-dir", "/nonexistent/door-plan-only"])
    with pytest.raises(global_door.GlobalDoorError, match="cam_lw runs only on the CPU here"):
        global_door.plan(arguments)
