"""The experimental tempo_edmf suite: what it selects, what it refuses, and that it moves no other row."""
import json

import pytest

from woof.hex import physics_suites as ps
from woof.hex.physics_suites import PhysicsSelectionRefusal, resolve_physics


def _engine_admits_tempo_edmf():
    try:
        resolve_physics("tempo_edmf", mesh="x1.40962")
    except Exception:
        return False
    return True


@pytest.fixture
def admitting_engine():
    """THE BREAKAGE THIS PREVENTS: a CPU-only process cannot import the engine's column seam, and an engine older than
    gpuwm 3.0.8 refuses SA-TKE-EDMF at the seam's positive cadence, so the four tests that read the resolved row failed
    on the public CPU job and on any development install over an older engine. The refusal itself is tested where it
    is made (test_physics_cadence_resolve.py)."""
    if not _engine_admits_tempo_edmf():
        pytest.skip("the installed engine refuses SA-TKE-EDMF at the seam's cadence, or its column seam cannot be "
                    "imported here")


def test_the_row_resolves_to_the_engine_seam_with_the_schemes_it_names(admitting_engine):
    result = resolve_physics("tempo_edmf", mesh="x1.40962")
    assert result.seam == "engine"
    assert dict(result.engine_physics) == {
        "mp_physics": 900,            # TEMPO
        "bl_pbl_physics": 901,        # SA-TKE-EDMF
        "sf_sfclay_physics": 1,       # revised MM5 surface layer
        "sf_surface_physics": 4,      # Noah-MP
        "gwd_opt": 3,                 # GSL orographic drag
        "ra_lw_physics": 4, "ra_sw_physics": 4, "ra_rrtmg_variant": "rte-rrtmgp",
        "icloud": 1,
        "tempo_surface_emission_before": True,
        "tempo_version": "v3.2.5",
        "shcu_physics": 4,            # NSCV
        "shalconv": 0,                # GFS SAS's own shallow branch off
    }
    assert result.column_profile["physics"]["bl_pbl_physics"] == 901
    assert result.overrides == {}, "the suite's own settings are not the caller's overrides"
    assert dict(result.settings) == {"tempo_version": "v3.2.5", "shcu_physics": 4, "shalconv": 0}


def test_the_cumulus_is_gfs_sas_and_is_not_decided_by_the_mesh_rule(admitting_engine):
    result = resolve_physics("tempo_edmf", mesh="x1.40962", nominal_dx_m=120000.0)
    assert result.convection == "gfs-sas"
    assert result.selectors["config_convection_scheme"] == "cu_gfs_sas"


def test_the_gfs_surface_layer_under_sa_tke_edmf_is_refused_by_name():
    # THE BREAKAGE: SA-TKE-EDMF divides by fm/fh, which the GFS layer never writes; the
    # outside driver this suite replaces invented them (max(gz1oz0 - psim, 0.5)).
    with pytest.raises(PhysicsSelectionRefusal) as caught:
        resolve_physics("tempo_edmf", {"config_sfclayer_scheme": "gfs"}, mesh="x1.40962")
    text = str(caught.value)
    assert "fm and fh" in text and "config_sfclayer_scheme" in text


def test_a_registry_id_is_respelled_and_held_to_the_same_pairing():
    with pytest.raises(PhysicsSelectionRefusal):
        resolve_physics("arwen_mpas_column",
                        {"config_pbl_scheme": "ccpp-tke-edmf", "config_sfclayer_scheme": "sf_mynn"})
    if not _engine_admits_tempo_edmf():
        pytest.skip("the installed engine refuses SA-TKE-EDMF at the seam's cadence, or its column seam cannot be "
                    "imported here")
    result = resolve_physics("arwen_mpas_column", {"config_pbl_scheme": "ccpp-tke-edmf"})
    assert result.selectors["config_pbl_scheme"] == "bl_satmedmf"


def test_a_callers_override_of_a_suite_setting_wins_and_is_recorded_as_theirs(admitting_engine):
    result = resolve_physics("tempo_edmf", {"shcu_physics": 0}, mesh="x1.40962")
    assert result.engine_physics["shcu_physics"] == 0
    assert result.overrides == {"shcu_physics": 0}
    assert result.settings["shalconv"] == 0


def test_a_suite_cannot_name_a_selector_under_settings():
    table = json.loads(json.dumps(ps._thaw(ps.load_table())))
    row = next(row for row in table["suites"] if row["name"] == "tempo_edmf")
    row["settings"]["config_pbl_scheme"] = "bl_ysu"
    with pytest.raises(ps.PhysicsTableError, match="under settings"):
        ps.validate_table(table)


def test_the_row_is_experimental_and_off_by_default():
    row = ps.suite_row("tempo_edmf")
    assert row.get("experimental") is True and not row.get("default")
    assert ps.DEFAULT_SUITE == "arwen_mpas_column"
    default = resolve_physics(None)
    assert default.is_default() and default.backend_row == "wsm6_column"


_LOAD_TABLE = ps.load_table


def _table_without_the_new_rows():
    table = json.loads(json.dumps(ps._thaw(_LOAD_TABLE())))
    del table["options"]["config_pbl_scheme"]["bl_satmedmf"]
    del table["options"]["config_convection_scheme"]["cu_gfs_sas"]
    table["pairings"] = [p for p in table["pairings"] if "bl_satmedmf" not in json.dumps(p)]
    # gfs_v17 (tests/test_gfs_v17_row.py) is built on the same rows, so it leaves with them.
    table["suites"] = [row for row in table["suites"] if row["name"] not in ("tempo_edmf", "gfs_v17")]
    return ps.validate_table(table)


@pytest.mark.parametrize("suite", ["arwen_mpas_column", "arwen_thompson_column", "rrfs_v2_dev",
                                   "rrfs_v2_tempo_candidate", "hrrrv5"])
def test_no_other_suite_resolves_differently_because_of_the_new_rows(suite, monkeypatch):
    with_rows = resolve_physics(suite, mesh="conus12km").receipt()
    monkeypatch.setattr(ps, "load_table", _table_without_the_new_rows)
    without_rows = resolve_physics(suite, mesh="conus12km").receipt()
    assert with_rows == without_rows
