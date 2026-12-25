"""Every forecast flag on the MPAS suite route is run, refused by name, or named as idle (review of 20 Dec 2026).

The route returns before resolve_request, so a flag only resolve_request reads was accepted and did nothing:
--horiz-mixing, --preset, --max-wind and --stop-on-refusal, and the hrrrv5 deck's damping could not be turned off.
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np
import pytest

from woof.hex import forecast_door, start_step_check
from woof.hex.mpasphys.forecast_v842 import namelist_option, native_route

SRC = Path(forecast_door.__file__).resolve().parent


def _parse(*argv):
    parser = argparse.ArgumentParser()
    forecast_door.add_forecast_arguments(parser)
    return parser.parse_args(list(argv))


def _bound(*argv):
    arguments = _parse(*argv)
    config, text = native_route(arguments, default_mode="correct")
    assert forecast_door.native_unread_flags(arguments) is None
    return arguments, config, forecast_door.bind_native_dynamics(arguments, text)


@pytest.mark.parametrize("suite", ["convection_permitting", "hrrrv5"])
def test_horizontal_mixing_reaches_the_run(suite):
    _, _, text = _bound("--physics-suite", suite, "--horiz-mixing", "off")
    assert str(namelist_option(text, "nhyd_model", "config_horiz_mixing")).strip("'") == "off"
    _, _, text = _bound("--physics-suite", suite, "--horiz-mixing", "2d_fixed")
    assert str(namelist_option(text, "nhyd_model", "config_horiz_mixing")).strip("'") == "2d_fixed"


@pytest.mark.parametrize("mixing", ["off", "2d_fixed"])
def test_both_dycores_take_the_mixing_choice(mixing):
    from woof.hex.mpasphys.config_v842 import NativeMpasDycoreConfigV842
    from woof.hex.config_rrfs import RRFSDryDycoreConfig
    NativeMpasDycoreConfigV842(config_dt=90.0, config_horiz_mixing=mixing).validate()
    RRFSDryDycoreConfig(config_dt=20.0, config_horiz_mixing=mixing, config_mpas_cam_coef=2.0).validate()


def test_no_flag_leaves_the_suite_alone():
    _, _, bare = _bound("--physics-suite", "convection_permitting")
    assert namelist_option(bare, "nhyd_model", "config_horiz_mixing") is None
    assert namelist_option(bare, "damping", "config_mpas_cam_coef") is None
    _, _, deck = _bound("--physics-suite", "hrrrv5")
    assert float(namelist_option(deck, "damping", "config_mpas_cam_coef")) == 2.0
    assert namelist_option(deck, "damping", "config_rayleigh_damp_u") is True


def test_the_hrrrv5_damping_can_be_turned_off_and_changed():
    _, _, text = _bound("--physics-suite", "hrrrv5", "--cam-coefficient", "0", "--no-rayleigh-u",
                        "--damping-start-m", "22000", "--cam-damping-levels", "4", "--dynamics", "config_xnutr=0")
    assert float(namelist_option(text, "damping", "config_mpas_cam_coef")) == 0.0
    assert namelist_option(text, "damping", "config_rayleigh_damp_u") is False
    assert float(namelist_option(text, "damping", "config_zd")) == 22000.0
    assert int(namelist_option(text, "damping", "config_number_cam_damping_levels")) == 4
    assert float(namelist_option(text, "damping", "config_xnutr")) == 0.0


def test_the_users_own_namelist_still_conflicts(tmp_path):
    namelist = tmp_path / "namelist.atmosphere"
    namelist.write_text("&nhyd_model\n config_dt = 20.0\n/\n&damping\n config_zd = 18000.0\n/\n"
                        "&physics\n config_physics_suite = 'hrrrv5'\n num_soil_layers = 9\n/\n")
    arguments = _parse("--physics-namelist", str(namelist), "--damping-start-m", "22000")
    _, text = native_route(arguments, default_mode="correct")
    with pytest.raises(ValueError, match="two values for one run"):
        forecast_door.bind_native_dynamics(arguments, text)


@pytest.mark.parametrize("argv, word", [
    (("--preset", "fast"), "config_pbl_interval"),
    (("--fingerprint-every", "5"), "--fingerprint-every"),
    (("--invariant", "x.nc"), "--stream-input invariant=x.nc"),
])
def test_a_flag_the_route_does_not_run_is_refused(argv, word):
    refusal = forecast_door.native_unread_flags(_parse("--physics-suite", "convection_permitting", *argv))
    assert refusal is not None and word in refusal


@pytest.mark.parametrize("suite, holds", [("convection_permitting", True), ("mesoscale_reference", True),
                                          ("hrrrv5", False)])
def test_the_preset_refusal_names_only_what_the_suite_takes(suite, holds):
    """hrrrv5 was sent to config_pbl_interval and then refused it."""
    arguments = _parse("--physics-suite", suite, "--preset", "fast")
    config, _ = native_route(arguments, default_mode="correct")
    refusal = forecast_door.native_unread_flags(arguments, config)
    assert suite in refusal and ("config_pbl_interval" in refusal) == holds
    assert ("leave --preset out" in refusal) != holds


def test_the_arwen_route_still_gets_its_defaults():
    arguments = _parse()
    assert arguments.horiz_mixing is None and arguments.cam_coefficient is None and arguments.rayleigh_u is None
    forecast_door.fill_flag_defaults(arguments)
    assert (arguments.horiz_mixing, arguments.cam_coefficient, arguments.cam_damping_levels, arguments.rayleigh_u,
            arguments.damping_start_m) == ("2d_smagorinsky", 0.0, 4, False, 22000.0)


def _names_read(tree):
    """Every attribute name read off an arguments-like object, and every name handed to a loop over flag tables."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and isinstance(node.ctx, ast.Load):
            names.add(node.attr)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.add(node.value)
    return names


def test_every_flag_is_read_refused_or_named_idle():
    """The parser against the code: a flag added to the parser and read on the other route only fails here."""
    door = ast.parse((SRC / "forecast_door.py").read_text(encoding="utf-8"))
    # What only the engine-column route reaches: resolve_request and everything handed its result.
    other = {"resolve_request", "add_forecast_arguments", "add_forecast_parser", "build_driver_argv", "build_receipt",
             "_cycling_argv", "resolve_door_physics", "resolve_schedule", "resolve_dynamics_overrides",
             "resolve_invariant", "_run_preflight", "_bind", "_print_admission", "render_command", "products_command",
             "_command_line_overrides", "namelist_dycore_problems", "_carried_overrides", "fill_flag_defaults",
             "resolve_physics_backend", "_preset_receipt", "_correct_mode_record", "native_unread_flags"}
    body = [node for node in door.body if not (isinstance(node, (ast.FunctionDef, ast.ClassDef))
                                               and (node.name in other or node.name == "ForecastRequest"))]
    for node in body:
        if isinstance(node, ast.FunctionDef) and node.name == "_run_forecast":
            node.body = node.body[:next(i for i, item in enumerate(node.body)
                                        if "resolve_request(" in ast.unparse(item))]
    body = [node for node in body if not (isinstance(node, ast.Assign) and any(
        getattr(target, "id", "").startswith(("NATIVE_REFUSED", "NATIVE_IDLE", "ARWEN_FLAG")) for target in node.targets))]
    read = _names_read(ast.Module(body=body, type_ignores=[]))
    for path in [*(SRC / "mpasphys").rglob("*.py"), *(SRC / f"{name}.py" for name in (
            "analysis_door", "wave_options", "ocean_pwp", "ocean_coupled", "multi_member", "multihost", "licence_gate",
            "training_smooth", "products_door", "store_history", "nudging", "drivers/samehost_forecast_v841"))]:
        read |= _names_read(ast.parse(path.read_text(encoding="utf-8")))
    parser = argparse.ArgumentParser()
    forecast_door.add_forecast_arguments(parser)
    settled = {row[0] for row in forecast_door.NATIVE_REFUSED_FLAGS} | set(forecast_door.NATIVE_IDLE_FLAGS)
    # Read as a group by the module that owns them: the coupled ocean's by prefix (ocean_coupled), the output formats by
    # woof.output_formats around both routes (run_forecast).
    grouped = ("coupled_ocean_", "output_", "icechunk_store")
    missing = sorted(action.dest for action in parser._actions
                     if action.dest != "help" and action.dest not in read and action.dest not in settled
                     and not action.dest.startswith(grouped))
    assert not missing, " ".join(missing)


# ---- the step against the mesh and the start (woof.hex.start_step_check)

def _start(path, *, wind, edges=600, spacing=115_000.0):
    from netCDF4 import Dataset
    with Dataset(path, "w") as dataset:
        dataset.createDimension("Time", 1)
        dataset.createDimension("nEdges", edges)
        dataset.createDimension("nVertLevels", 4)
        dataset.createDimension("nCells", edges // 3)
        dataset.createDimension("TWO", 2)
        dataset.createVariable("dcEdge", "f8", ("nEdges",))[:] = np.full(edges, spacing)
        dataset.createVariable("cellsOnEdge", "i4", ("nEdges", "TWO"))[:] = 1
        speed = np.full((1, edges, 4), 10.0, dtype=np.float32)
        speed[0, 17, 3] = wind
        dataset.createVariable("u", "f4", ("Time", "nEdges", "nVertLevels"))[:] = speed
    return path


def _refusal(tmp_path, *argv, wind=90.0, suite="convection_permitting", dt=None):
    start = _start(tmp_path / "init.nc", wind=wind)
    arguments = _parse("--physics-suite", suite, "--init", str(start), *argv)
    config, text = native_route(arguments, default_mode="correct")
    text = forecast_door.bind_native_dynamics(arguments, forecast_door.bind_native_step(arguments, text))
    return forecast_door.native_step_refusal(arguments, config, text)


def test_a_step_the_start_wind_cannot_take_is_refused(tmp_path):
    refusal = _refusal(tmp_path, "--dt", "2000")
    assert "--dt 2000 s is too long" in refusal and "90 m/s on level 4" in refusal and "leave --dt out" in refusal


def test_the_meshs_own_step_runs(tmp_path):
    assert _refusal(tmp_path) is None
    assert _refusal(tmp_path, "--dt", "600") is None


def test_a_calm_start_takes_a_longer_step(tmp_path):
    assert _refusal(tmp_path, "--dt", "1200", wind=40.0) is None


def test_the_wind_bound_is_read(tmp_path):
    assert _refusal(tmp_path, "--dt", "2000", "--max-wind", "60") is None
    assert "--max-wind" in _refusal(tmp_path, "--dt", "900", "--max-wind", "200")


def test_the_sound_speed_limit_refuses_any_step(tmp_path):
    assert "acoustic Courant" in _refusal(tmp_path, "--dt", "3600", "--acoustic-substeps", "2")


def test_a_namelists_step_is_checked(tmp_path):
    namelist = tmp_path / "namelist.atmosphere"
    namelist.write_text("&nhyd_model\n config_dt = 720.0\n/\n&physics\n config_physics_suite = "
                        "'convection_permitting'\n/\n")
    start = _start(tmp_path / "init.nc", wind=40.0, spacing=3000.0)
    arguments = _parse("--physics-namelist", str(namelist), "--init", str(start))
    config, text = native_route(arguments, default_mode="correct")
    text = forecast_door.bind_native_dynamics(arguments, forecast_door.bind_native_step(arguments, text))
    assert "unstable mesh/timestep combination" in forecast_door.native_step_refusal(arguments, config, text)


def test_the_fork_registry_answers_for_its_own_suite():
    _, config, _ = _bound("--physics-suite", "hrrrv5")
    assert start_step_check.registry_defaults(config, {"config_number_of_sub_steps": int}) == {
        "config_number_of_sub_steps": 2}
    _, config, _ = _bound("--physics-suite", "convection_permitting")
    assert start_step_check.registry_defaults(config, {"config_number_of_sub_steps": int,
                                                       "config_split_dynamics_transport": bool}) == {
        "config_number_of_sub_steps": 4, "config_split_dynamics_transport": True}


@pytest.mark.parametrize("suite, scheme, runs", [
    ("convection_permitting", "sf_monin_obukhov", "sf_mynn"), ("hrrrv5", "sf_monin_obukhov", "sf_mynnsfclay")])
def test_a_surface_layer_the_boundary_layer_replaces_is_refused(suite, scheme, runs):
    from woof.hex.mpasphys.forecast_v842 import forecast_args_slot_refusal
    said = forecast_args_slot_refusal([f"--physics-suite={suite}", f"--physics=config_sfclayer_scheme={scheme}"],
                                      nominal_dx_m=3000.0)
    assert f"config_sfclayer_scheme={scheme} would not run" in said and runs in said


def test_schemes_that_go_together_are_taken():
    from woof.hex.mpasphys.forecast_v842 import forecast_args_slot_refusal
    assert forecast_args_slot_refusal(
        ["--physics-suite=convection_permitting", "--physics=config_pbl_scheme=bl_ysu",
         "--physics=config_sfclayer_scheme=sf_monin_obukhov"], nominal_dx_m=3000.0) is None
