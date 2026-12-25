# SPDX-License-Identifier: Apache-2.0
"""The compatibility page lists the MPAS schemes no MPAS suite runs, and the refusal names what runs instead."""
from pathlib import Path

import pytest

from woof.hex.mpasphys.forecast_v842 import forecast_args_slot_refusal

PAGE = Path(__file__).resolve().parents[1] / "docs" / "mpas-compatibility.md"
GAPS = {"config_lsm_scheme": "sf_noahmp", "config_radt_lw_scheme": "cam_lw", "config_radt_sw_scheme": "cam_sw"}


@pytest.fixture(autouse=True)
def _no_site_built_library(monkeypatch):
    """A named native library runs what the wheel's own routes do not, so these refusals are of a run that names none."""
    monkeypatch.delenv("MPAS_NATIVE_LIBRARY", raising=False)


@pytest.mark.parametrize("suite", ["convection_permitting", "mesoscale_reference", "hrrrv5"])
@pytest.mark.parametrize("option", sorted(GAPS))
def test_a_scheme_no_mpas_suite_runs_is_refused_and_on_the_page(suite, option):
    said = forecast_args_slot_refusal([f"--physics-suite={suite}", f"--physics={option}={GAPS[option]}"],
                                      nominal_dx_m=3000.0)
    assert said and GAPS[option] in said and f"--physics {option}=" in said
    if PAGE.is_file():
        assert f"`{option}={GAPS[option]}`" in PAGE.read_text(encoding="utf-8")


def test_the_refusal_of_noah_mp_names_the_suites_that_run_it():
    said = forecast_args_slot_refusal(["--physics-suite=convection_permitting", "--physics=config_lsm_scheme=sf_noahmp"],
                                      nominal_dx_m=3000.0)
    assert "gfs_v17" in said and "arwen_mpas_column" in said and "config_lsm_scheme=sf_noah" in said
