# SPDX-License-Identifier: Apache-2.0
"""The live tape admits tempo_edmf (hr4) AND gfs_v17 (SM_GFS_V17 generated units satmedmf_gfsv17_tempo_column_tl/_ad),
while still refusing uncovered suites and unknown SA-TKE-EDMF option sets before anything runs."""
from __future__ import annotations

import pytest

from woof.hex.ad.livetape import capture as cap
from woof.hex.ad.livetape.generate import FORWARD_UNIT_ALSO


@pytest.mark.parametrize("argv", [
    ["forecast", "--physics-suite=arwen_mpas_column"],
    ["forecast", "--physics-suite", "rrfs_v2_tempo_candidate"],
    ["global", "--forecast-arg=--physics-suite=arwen_mpas_column"],
])
def test_another_suite_is_refused(argv):
    with pytest.raises(RuntimeError, match=r"live tape differentiates SA-TKE-EDMF of tempo_edmf, gfs_v17 only"):
        cap.refuse_other_suite(argv)


def test_unknown_satmedmf_option_set_is_refused():
    with pytest.raises(RuntimeError, match=r"supported options \(hr4, gfs_v17\)"):
        cap.refuse_other_suite(["global", "--forecast-arg=--physics=satmedmf_options=unknown_opt"])


@pytest.mark.parametrize("argv", [
    ["forecast", "--physics-suite=tempo_edmf"],
    ["global", "--forecast-arg=--physics-suite=tempo_edmf", "--forecast-arg=--dt=150"],
    ["forecast", "--physics-suite=tempo_edmf", "--physics", "satmedmf_options=hr4"],
    ["forecast", "--physics-suite=gfs_v17"],
    ["forecast", "--physics-suite", "gfs_v17"],
    ["global", "--forecast-arg=--physics-suite=gfs_v17"],
    ["global", "--forecast-arg=--physics=satmedmf_options=gfs_v17"],
])
def test_supported_suites_and_options_pass(argv):
    cap.refuse_other_suite(argv)


def test_the_pbl_branch_forward_unit_pairs_with_the_committed_kernels():
    assert "857841eeb2f9161126d7c59913d9369c02569551fe9bd2c992fc99c4c5790430" in FORWARD_UNIT_ALSO


def test_capture_selects_gfs_v17_unit_not_hr4():
    assert cap.satmedmf_unit_for_argv(["forecast", "--physics-suite=gfs_v17"]) == "satmedmf_gfsv17_tempo"
    assert cap.satmedmf_unit_for_argv(["forecast", "--physics-suite", "gfs_v17"]) == "satmedmf_gfsv17_tempo"
    assert cap.satmedmf_unit_for_argv(["forecast", "--forecast-arg=--satmedmf_options=gfs_v17"]) == "satmedmf_gfsv17_tempo"
    assert cap.satmedmf_unit_for_argv(["forecast", "--physics-suite=tempo_edmf"]) == "satmedmf_hr4"
