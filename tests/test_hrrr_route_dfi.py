"""The HRRR route's namelists carry the digital filter the TOML asks for.

The breakage this prevents: the HRRR route of ``woof go`` prepares from WRF
namelists written from the TOML, and no ``&dfi_control`` was written, so
every ``dfi_opt`` start on it was refused ("the emitted HRRR namelists do not
reproduce the emitted config ... d01 dfi_opt: config 1 vs namelist 0").  The
real importer reads the real bytes back here, as the route does at emission.

Red on e-prep 5aaa04b94b: the DFI cases raise HrrrRouteInputError.
CPU only.
"""

import copy

import pytest

from woof.experiment import build_experiment
from woof.experiment_document import render_experiment_document
from woof.hrrr_prepared_bundle import render_wps_namelist
from woof.hrrr_route_inputs import render_namelist_input, verify_round_trip

from test_hrrr_configured_physics import _native_tables


def _round_trip(tmp_path, changes):
    raw, _target = _native_tables()
    raw["shared"].update(changes)
    exp = build_experiment(copy.deepcopy(raw), source="configured native control")
    (tmp_path / "experiment.toml").write_text(render_experiment_document(raw), encoding="utf-8")
    namelist = tmp_path / "namelist.input"
    text = render_namelist_input(exp)
    namelist.write_text(text, encoding="utf-8")
    wps = tmp_path / "namelist.wps"
    wps.write_text(render_wps_namelist(exp), encoding="utf-8")
    verify_round_trip(exp, wps, namelist)
    return exp, text


@pytest.mark.parametrize("changes", [
    {"dfi_opt": 1, "dfi_fwdstop_seconds": 600},
    {"dfi_opt": 3, "dfi_bckstop_seconds": -1200, "dfi_fwdstop_seconds": 600,
     "dfi_nfilter": 8, "dfi_cutoff_seconds": 1800, "time_step_dfi": 20,
     "dfi_write_filtered_input": False, "dfi_constant_bc": True},
    {"dfi_opt": 2, "dfi_bckstop_seconds": -600, "dfi_fwdstop_seconds": 600,
     "dfi_savehydmeteors": 1},
    {"dfi_opt": 1, "dfi_bckstop_seconds": -600, "dfi_fwdstop_seconds": 600,
     "dfi_savehydmeteors": 1, "moist_adv_dfi_opt": 1},
])
def test_the_route_namelists_carry_the_filter(tmp_path, changes):
    exp, text = _round_trip(tmp_path, changes)
    assert "&dfi_control" in text
    assert f" dfi_opt                             = {changes['dfi_opt']}," in text


def test_without_the_filter_the_namelists_carry_no_dfi_rows(tmp_path):
    _exp, text = _round_trip(tmp_path, {})
    assert "dfi" not in text and "constant_bc" not in text
