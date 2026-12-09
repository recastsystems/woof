import json
from pathlib import Path

import pytest
from woof.hex import physics_training_smooth as smooth, training_cloud_onset, training_trace_snow
from woof.hex.mpasphys.rrfs import tempo_v303


@pytest.mark.parametrize("onset", (False, True))
def test_preserves_snow_mass_and_changes_only_fall_speed_donors(onset):
    source = smooth.tempo_source(tempo_v303.warp_source("// maths\n", max_levels=59, numerics="strict"))
    if onset:
        source = training_cloud_onset.kernel(source)
    result = training_trace_snow.kernel(source)
    assert "int replay, float mass, float cutoff" in result
    assert "bool live = mass > cutoff;" in result
    assert "&& !was_donor && live && mass <= 1.e-9f" in result
    assert "return live && !suppress;" in result
    assert "training_snow_donor(C.snow_donors[k-1], C.replay, rs[k], PS(r1))" in result
    assert "if (!(rows[(k-1)/32] & (1u << ((k-1)%32)))) vt[k] = vt[tempo_next_active" in result
    assert "sedimentation(P, C, nz, W.rs, W.vtrs, dz1d, W.rho, W.qsten," in result
    assert "ctx.snow_donors = decisions + ((long long)(steps+sub)*columns+c)*nz;" in result


def test_refuses_trace_snow_tape_in_live_snow_mode(tmp_path):
    metadata = dict(schema="hex.training-decisions/v1", sites=smooth.SITES, events=[], hold_trace_snow_donor=True)
    (tmp_path / "physics-decisions.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="trace-snow donor modes differ"):
        smooth.Decisions("replay", tmp_path)
    assert smooth.Decisions("replay", tmp_path, hold_trace_snow_donor=True).hold_trace_snow_donor
