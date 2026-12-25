"""``woof hex physics``: the list a person reads, the nearest suite, and the namelist check's verdict.

THE BREAKAGES THIS PREVENTS (woof hex 0.7.13): ``physics list`` printed 1,049 lines of JSON with no description for the
default suite or ``hrrrv5``; ``--physics-suite hrrr`` was refused without naming ``hrrrv5``; and ``physics import``
refused MPAS-A 8.4.2's own namelists, which the forecast runs.
"""
from __future__ import annotations

import argparse
import json

import pytest

from woof.hex import physics_guide
from woof.hex.cli import main

STOCK = """\
&nhyd_model
    config_time_integration_order = 2
    config_dt = 720.0
    config_start_time = '2010-10-23_00:00:00'
    config_run_duration = '5_00:00:00'
    config_split_dynamics_transport = true
    config_number_of_sub_steps = 2
    config_dynamics_split_steps = 3
    config_horiz_mixing = '2d_smagorinsky'
    config_visc4_2dsmag = 0.05
    config_w_adv_order = 3
    config_theta_adv_order = 3
    config_scalar_adv_order = 3
    config_u_vadv_order = 3
    config_w_vadv_order = 3
    config_theta_vadv_order = 3
    config_scalar_vadv_order = 3
    config_scalar_advection = true
    config_positive_definite = false
    config_monotonic = true
    config_coef_3rd_order = 0.25
    config_epssm = 0.1
    config_smdiv = 0.1
/
&damping
    config_mpas_cam_coef = 0.0
    config_rayleigh_damp_u = false
    config_zd = 22000.0
    config_xnutr = 0.2
/
&limited_area
    config_apply_lbcs = false
/
&io
    config_pio_num_iotasks = 0
    config_pio_stride = 1
/
&decomposition
    config_block_decomp_file_prefix = 'x1.40962.graph.info.part.'
/
&restart
    config_do_restart = false
/
&printout
    config_print_global_minmax_vel = true
    config_print_detailed_minmax_vel = false
/
&IAU
    config_IAU_option = 'off'
    config_IAU_window_length_s = 21600.
/
&physics
    config_sst_update = false
    config_sstdiurn_update = false
    config_deepsoiltemp_update = false
    config_radtlw_interval = '00:30:00'
    config_radtsw_interval = '00:30:00'
    config_bucket_update = 'none'
    config_physics_suite = '{suite}'
/
&soundings
    config_sounding_interval = 'none'
/
"""


def _full_physics(suite):
    """Every &physics option of the 8.4.2 Registry at its default, with ``suite`` named."""
    from woof.hex.physics_suites import load_table

    lines = []
    for option, row in load_table()["mpasphys_v842"]["registry_defaults"].items():
        value = suite if option == "config_physics_suite" else row["value"]
        if row["type"] == "real":
            value = float(value)
        if isinstance(value, bool):
            text = "true" if value else "false"
        elif isinstance(value, str):
            text = f"'{value}'"
        else:
            text = repr(value)
        lines.append(f"    {option} = {text}")
    return "&physics\n" + "\n".join(lines) + "\n/\n"


@pytest.mark.parametrize("suite", ["mesoscale_reference", "convection_permitting"])
@pytest.mark.parametrize("kind", ["stock", "every option"])
def test_the_check_takes_mpas_own_namelists_as_the_forecast_does(tmp_path, capsys, suite, kind):
    path = tmp_path / "namelist.atmosphere"
    path.write_text(STOCK.format(suite=suite) if kind == "stock" else _full_physics(suite))
    assert main(["physics", "import", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["admitted"] is True and report["refusals"] == [] and report["suite"] == suite
    from woof.hex.forecast_door import PHYSICS_MODE_DEFAULT
    from woof.hex.mpasphys.forecast_v842 import native_route

    request = argparse.Namespace(physics_namelist=path, physics_suite=None, physics=None, physics_mode=None,
                                 physics_correct_skip=None, physics_default_backend=None)
    config, _ = native_route(request, default_mode=PHYSICS_MODE_DEFAULT)
    assert report["physics"]["selectors"] == dict(config.selectors)
    assert {row["status"] for row in report["dispositions"]} <= {"admitted", "dycore", "outside", "ignored", "not read"}


def test_the_check_refuses_what_the_forecast_refuses(tmp_path, capsys):
    path = tmp_path / "namelist.atmosphere"
    path.write_text("&physics\n config_physics_suite='mesoscale_reference'\n config_microp_scheme='mp_none'\n/\n")
    assert main(["physics", "import", str(path)]) == 3
    report = json.loads(capsys.readouterr().out)
    assert report["admitted"] is False and "mp_none" in report["refusals"][0]["reason"]


def test_the_list_describes_every_suite_a_forecast_can_name(capsys):
    from woof.hex.physics_suites import recordable_suite_names

    assert {item["name"] for item in physics_guide.rows()} >= set(recordable_suite_names())
    assert main(["physics", "list"]) == 0
    text = capsys.readouterr().out
    assert len(text.splitlines()) < 90 and not text.lstrip().startswith("{")
    assert text.index("convection_permitting   [default: regional") < text.index("rrfs_v2_dev")
    assert "NOAA RRFS v2" in text.split("\nhrrrv5\n", 1)[1].split("\ngfs_v17", 1)[0]
    assert "rrfs_v2_dev   [use hrrrv5 instead]" in text and "no description" not in text


def test_one_suites_rows_do_not_refuse_the_next(capsys):
    """THE BREAKAGE THIS PREVENTS (0.7.15, 21 Dec 2026): two TEMPO suites derive ``mp_tempo@900`` with and without cloud
    droplet number, and the list said that gfs_v17, the default globe's suite, does not run here."""
    from woof.hex import species_row

    before = dict(species_row._ENGINE_ROWS)
    assert main(["physics", "list", "--json"]) == 0
    stopped = [row["name"] + ": " + str(row.get("refusals")) for row in json.loads(capsys.readouterr().out)["suites"]
               if "rows are not replaceable" in str(row.get("refusals"))]
    assert not stopped and species_row._ENGINE_ROWS == before


def test_the_defaults_the_list_names_are_the_defaults():
    from woof.hex.physics_default import default_suite

    for finest in (3000.0, 60000.0):
        assert physics_guide.row(default_suite(finest))["default"]


@pytest.mark.parametrize("typed, meant", [("hrrr", "hrrrv5"), ("HRRR-v5", "hrrrv5"), ("rrfs", "hrrrv5"),
                                          ("gfs", "gfs_v17"), ("gfsv17", "gfs_v17"), ("convection-permiting",
                                          "convection_permitting"), ("arwen", "arwen_mpas_column")])
def test_an_unknown_name_is_answered_with_the_nearest_suite(typed, meant):
    from woof.hex.physics_suites import PhysicsSelectionRefusal, resolve_physics

    assert physics_guide.nearest(typed) == meant
    with pytest.raises(PhysicsSelectionRefusal, match=f"Did you mean {meant}"):
        resolve_physics(typed)


def test_a_region_answers_it_before_anything_is_built():
    from woof.hex.mpasphys.forecast_v842 import forecast_args_slot_refusal

    assert "Did you mean hrrrv5" in forecast_args_slot_refusal(["--physics-suite=hrrr"], limited_area=True)


def test_the_stand_in_points_to_noaas_own_suite():
    assert "--physics-suite hrrrv5 runs NOAA's own" in physics_guide.stand_in_note("rrfs_v2_dev")
    assert physics_guide.stand_in_note("hrrrv5") is None


def test_the_mpas_page_names_the_defaults_the_table_gives():
    """docs/mpas-compatibility.md called arwen_mpas_column the default for months after MPAS-A's suite became it."""
    import re
    from pathlib import Path

    from woof.hex.physics_default import default_suite

    page = (Path(__file__).resolve().parents[1] / "docs" / "mpas-compatibility.md").read_text(encoding="utf-8")
    rows = {spacing.strip(): suite for suite, spacing in
            re.findall(r"^\| `forecast`, `regional`[^|]*\| `(\w+)` \|([^|]*)\|$", page, re.M)}
    assert rows == {"under 10 km": default_suite(9999.0), "10 km and coarser": default_suite(10000.0)}
    assert "the default WOOF-ArWen" not in page and "`arwen_mpas_column`, default" not in page


def test_a_suite_the_door_does_not_run_is_not_called_unknown():
    """A suite of NOAA's fork asked of the global door is named as one it does not run, never "Did you mean" itself
    (0.7.15 freeze recordings)."""
    from woof.hex.global_door import GlobalDoorError, forecast_physics_arm

    with pytest.raises(GlobalDoorError) as refused:
        forecast_physics_arm({}, {"suite": "rrfs_convection_permitting"}, None)
    text = str(refused.value)
    assert "there is no physics suite called" not in text and "Did you mean" not in text
    assert "rrfs_convection_permitting (convection_permitting as NOAA's RRFS v2 fork of MPAS-A runs it) is not a " \
           "suite this command runs; it is for comparisons with NOAA's fork" in text
    from woof.hex.physics_guide import unknown_suite
    assert unknown_suite("hrrv5").startswith("there is no physics suite called 'hrrv5'. Did you mean hrrrv5")
