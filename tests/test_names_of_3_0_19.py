# SPDX-License-Identifier: Apache-2.0
"""Names and arguments of 3.0.19 that a program written against it uses, answered by today's code."""
import argparse
import tomllib
from fractions import Fraction

import numpy as np
import pytest


def test_the_time_step_functions_take_the_latitude_first_as_before():
    from woof import domain_wizard as wizard
    today = wizard.root_time_step_s(3000.0)
    assert today == wizard.root_time_step_s(40.0, 3000.0) == wizard.root_time_step_s(ref_lat=5.0, root_dx_m=3000.0) == 15
    assert wizard.seconds_per_km(10.0) == Fraction(5) and wizard.TROPICAL_ROOT_TIME_STEP_S == 30
    schedule = dict(run_seconds=3600, ratios=(), history_interval_s=900)
    assert wizard.derived_time_step_s(40.0, 3000.0, **schedule) == wizard.derived_time_step_s(3000.0, **schedule)
    from woof.downscale import adaptive_parent_child_step
    step = dict(child_dx=1000.0, child_dy=1000.0, clocks=(3600.0, 900.0))
    assert adaptive_parent_child_step(centre_lat=40.0, **step) == adaptive_parent_child_step(**step)


def test_a_radius_in_cells_still_takes_the_grid_spacing():
    from woof.da.enprod import EnsembleRefusal, radius_in_cells
    assert radius_in_cells(30.0, 3000.0) == radius_in_cells(30.0, spacing_m=3000.0) == 10.0
    with pytest.raises(EnsembleRefusal, match="no usable DX"):
        radius_in_cells(30.0, None)


def test_the_gust_transcription_takes_the_columns_of_3_0_19():
    from woof.ensemble.gust import reference
    height, wind = np.array([[10.0], [500.0], [1500.0]]), np.array([[5.0], [15.0], [25.0]])
    # The wind at the first level above the 400 m boundary layer, damped by 400 / 2000.
    assert reference(height, wind, np.array([400.0]), np.array([4.0]))[0] == pytest.approx(4.0 + (15.0 - 4.0) * 0.8)
    assert reference(height_agl=height, wspd=wind, pblh=[400.0], wspd10=[4.0])[0] == pytest.approx(12.8)


def test_refusals_that_ended_refuse_nothing():
    from woof.ad.regional import session, suite
    from woof.config import soil_ingest_precondition
    from woof.core.gfs_v17_lid import refuse_on_fast_float
    from woof.core.gfs_v17_ocean_coupler import refuse_resume
    from woof.ingest.ruc_soil import has_soil_ingest
    for value in (suite.refuse_held_radiation([True, False]), suite.note_held_radiation([True, False]), refuse_resume({}),
                  refuse_on_fast_float(), soil_ingest_precondition(object())):
        assert value is None
    assert session.refuse_held_radiation is suite.refuse_held_radiation
    assert all(has_soil_ingest(scheme) for scheme in (0, 1, 2, 3, 4, 7))


def test_the_snow_words_reach_todays_choice():
    from woof.mapped_direct import under_snow_convention

    class Series:
        def with_snow_choices(self, choices):
            self.choices = choices
            return self

        def snow_binding(self):
            return {"gfs_snow_convention": self.choices.water}

    assert under_snow_convention(Series(), "raw")[1] == {"gfs_snow_convention": "raw"}
    assert under_snow_convention(("a snapshot",), "raw") == (("a snapshot",), {})


def test_the_first_hour_score_gives_a_dry_hour_no_score():
    """3.0.19 called it a perfect 1; fss.pooled_fss adds nothing for it."""
    from woof.verify.obs import fss, nowcast
    assert nowcast.DEFAULT_LEAD_MINUTES == (15, 30, 45, 60)
    dry = fss.FssResult(fss=None, threshold_model=30.0, threshold_obs=30.0, half_width=1, observed_base_rate=0.0,
                        model_base_rate=0.0, fss_useful=0.5, scored_cells=9, frequency_matched=False, numerator=0.0,
                        reference=0.0)
    storm = fss.FssResult(fss=0.5, threshold_model=30.0, threshold_obs=30.0, half_width=1, observed_base_rate=0.1,
                          model_base_rate=0.1, fss_useful=0.55, scored_cells=9, frequency_matched=False, numerator=1.0,
                          reference=2.0)
    assert fss.mean_fss([dry, storm]) == fss.pooled_fss([dry, storm]) == 0.5
    row = nowcast.lead_summary({"leads": [{"lead_minutes": 15, "valid_time": "t", "status": nowcast.SCORED,
                                           "primary_fss": None, "persistence": {"primary_fss": None}}]})[0]
    assert row["primary_fss"] is None and row["difference_primary"] is None


def test_the_river_demo_starts_as_a_module_with_its_old_options(monkeypatch, tmp_path):
    import os
    from woof import cli, hydro_demo
    lines = []
    monkeypatch.setattr(cli, "main", lambda argv: lines.append(argv) or 0)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    assert hydro_demo.main(["lower-colorado-tx", "--seconds", "5400", "--device", "1", "--strict-numerics",
                            "--data-dir", str(tmp_path), "--outdir", str(tmp_path / "out")]) == 0
    assert lines[0][lines[0].index("--hours") + 1] == "2" and lines[1][0] == "go"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1" and os.environ["GPUWM_NUMERICS"] == "strict"
    with pytest.raises(argparse.ArgumentTypeError):
        hydro_demo.positive_seconds("0")
    text = hydro_demo.settings_toml({"dt": 5, "stages": [{"site": "a", "m": 1.5}], "grid": {"nx": 3}})
    assert tomllib.loads(text) == {"hydro": {"dt": 5, "stages": [{"site": "a", "m": 1.5}], "grid": {"nx": 3}}}


@pytest.mark.parametrize("name", [
    "woof.ad.regional.gates.HELD_RADIATION_SCOPE", "woof.bridges.PACKAGED_BRIDGE_SUBDIR",
    "woof.config.RUC_OPTION_IDENTITY_EVIDENCE", "woof.core.physics.RUC_OPTION_IDENTITY", "woof.core.arwen_plus.SUITE",
    "woof.da.analysis_door.NAMED_GAP_MODES", "woof.doctor.GEOG_HINT", "woof.doctor.REINSTALL_HINT",
    "woof.domain_interactive.DEFAULT_PHYSICS_PROFILE_BY_SOURCE", "woof.ensemble.batch_products.EXPERIMENTAL_THRESHOLDS",
    "woof.ensemble.config.MAX_MEMBERS", "woof.ensemble.gust.frame_columns", "woof.ensemble.prepared_execution.member_seed",
    "woof.ensemble.production.pool_holds_gust", "woof.ensemble.production.products_experimental",
    "woof.hydro.acquire.repo_root", "woof.ingest.snow_by_height.HEIGHT_APART_M",
    "woof.ingest.snow_placement.snow_convention_from_config", "woof.ingest.vert.GROUND_FLOOR_CPU_REFUSAL",
    "woof.io.restart.DT_RESTART_NOTICE", "woof.live_columns.ColumnStoreIncomplete", "woof.live_columns.require_complete",
    "woof.mapped_direct.mapping_boundary_species", "woof.nwpsuite.planner.ROOT", "woof.ocean.surge.driver.Parameters",
    "woof.remote_artifacts.MAX_FRAME", "woof.static.build.unstaged_recipe_line", "woof.static.build.without_held_datasets",
    "woof.tempo_assets.fetch_guard", "woof.thompson_density_tables.fetch_guard", "woof.verify.obs.nowcast.score_nowcast",
    "woof.verify.obs.nowcast.make_nowcast_registration", "tools.build_cli_options_doc.NO_HELP"])
def test_the_name_answers(name):
    import importlib
    module, _, attribute = name.rpartition(".")
    if module.startswith("woof.core.") or "production" in module or "prepared_execution" in module:
        pytest.importorskip("cupy")
    assert getattr(importlib.import_module(module), attribute) is not None
