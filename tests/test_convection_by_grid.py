"""Each grid of a plain run convects by its own spacing, and a 3 km source gets a 3 km grid.

2026-12-20: ``woof domain --source hrrr`` wrote a 12 km grid with
``cu_physics = 0``, and ``--ladder 12-3`` wrote the same 0 on the 12 km
parent, because the suite's cumulus was chosen for the finest grid.
"""
import json

import pytest

from woof.cli import main as cli_main
from woof.domain_wizard import (ROOT_DX_M, _domain_tables, _ladder_dx_km,
                                 cumulus_by_domain, cumulus_by_grid_words,
                                 default_root_dx_m, experiment_from_text,
                                 root_cumulus)
from woof.physics_menu import (COARSE_GRID_PROFILE_ID, WIZARD_PHYSICS_PROFILES,
                                coarse_grid_cumulus, default_basis,
                                default_profile_for, spacing_default_menu_rows)

HRRR = "thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1"
MORRISON = "morrison-mp10-ysu-mm5-noah-kf-rte-rrtmgp-v1"


def _draft(tmp_path, *flags, source="hrrr", card="24gb"):
    out = tmp_path / "draft.toml"
    # ERA5 is a past analysis: the store holds no day this recent.
    cycle = "2011-04-27T12" if source == "era5" else "2026-12-20T12"
    rc = cli_main(["domain", "--point=39.0,-96.0", "--card", card, "--source", source,
                   "--cycle", cycle, "--out", str(out), *flags])
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    return text, experiment_from_text(text, source=str(out))


def _sized(tmp_path, *flags, gib):
    out = tmp_path / "sized.toml"
    rc = cli_main(["domain", "--point=39.0,-98.0", "--vram-gib", str(gib), "--source", "gfs",
                   "--cycle", "2026-07-29T18", "--hours", "6", "--out", str(out), *flags])
    if rc:
        return rc, None
    text = out.read_text(encoding="utf-8")
    return rc, experiment_from_text(text, source=str(out))


def _columns(exp):
    return exp.root.run.nx * exp.root.run.ny


def test_convection_does_not_cost_a_small_card_its_area(tmp_path):
    """The 12 km default is priced at the convection scratch it takes on the card:
    a quarter of what is free there, not the 4 GiB it can take on a large one."""
    from woof.core.preflight import estimate_phases

    rc, default = _sized(tmp_path, "--ladder", "12", gib="10")
    assert rc == 0 and default.root.run.cu_physics == 3
    free = int(9.25 * 2**30)
    priced = estimate_phases(default, source="gfs", vram_gib=10.0, card_free_bytes=free).forecast
    most = estimate_phases(default, source="gfs", vram_gib=10.0).forecast
    assert priced.column_workspace_bytes < most.column_workspace_bytes
    assert priced.column_workspace_bytes < free / 4
    rc, dry = _sized(tmp_path, "--ladder", "12", "--physics-profile", HRRR, gib="10")
    assert rc == 0 and dry.root.run.cu_physics == 0
    assert _columns(default) > 0.4 * _columns(dry)


@pytest.mark.parametrize("ladder", ["12", "12-3"])
def test_the_fit_uses_the_room_a_narrower_radiation_call_leaves(tmp_path, ladder):
    """The estimate widened the radiation call into the last of the budget, the fit
    refused that price, and the search went smaller than what fits."""
    from woof.domain_wizard import sizing_budget_bytes
    from woof.core.preflight import estimate_phases

    rc, exp = _sized(tmp_path, "--ladder", ladder, gib="10")
    assert rc == 0
    free = int(9.25 * 2**30)
    budget = sizing_budget_bytes(exp, free_bytes=free, vram_gib=10.0, forcing_interval_seconds=3600.0)
    narrowest = estimate_phases(exp, source="gfs", vram_gib=10.0, card_free_bytes=free,
                                headroom_bytes=budget).peak_envelope_bytes
    assert budget - narrowest < 0.1 * budget


def test_a_card_too_small_for_the_coarse_suite_still_gets_its_forecast(tmp_path, capsys):
    """4.6 GiB fits Morrison and Kain-Fritsch at 12 km and not the HRRR suite with
    Grell-Freitas.  A plain run there was refused; it takes the lighter one."""
    rc, exp = _sized(tmp_path, "--ladder", "12", gib="4.6")
    said = capsys.readouterr().out
    assert rc == 0, said
    assert (exp.root.run.mp_physics, exp.root.run.cu_physics) == (10, 1)
    assert "does not fit this card" in said and "the lighter suite, which fits this card" in said
    # A suite somebody named is never replaced.
    rc, _ = _sized(tmp_path, "--ladder", "12", "--physics-profile", COARSE_GRID_PROFILE_ID, gib="4.6")
    assert rc == 2


def _grids(exp):
    return [(dc.run.dx / 1000.0, dc.run.cu_physics) for dc in exp.domains]


def test_a_plain_hrrr_start_is_one_3_km_grid_without_a_scheme(tmp_path, capsys):
    text, exp = _draft(tmp_path)
    assert _grids(exp) == [(3.0, 0)]
    assert f"# PHYSICS: {HRRR}" in text
    said = capsys.readouterr().out
    assert "--ladder 12 for 12 km" in said


@pytest.mark.parametrize("source", ["hrrr", "gfs", "era5"])
def test_a_12_km_grid_convects_from_every_source(tmp_path, source):
    text, exp = _draft(tmp_path, "--ladder", "12", source=source)
    [(dx, cu)] = _grids(exp)
    assert dx == 12.0 and cu == coarse_grid_cumulus()["cu_physics"] != 0
    assert f"# PHYSICS: {COARSE_GRID_PROFILE_ID}" in text


@pytest.mark.parametrize("source", ["hrrr", "gfs", "era5"])
def test_the_12_km_parent_of_a_3_km_nest_convects_and_the_nest_does_not(tmp_path, capsys, source):
    text, exp = _draft(tmp_path, "--ladder", "12-3", source=source)
    assert _grids(exp) == [(12.0, 3), (3.0, 0)]
    # Everything but the cumulus is one suite on both grids.
    root, nest = (dc.run for dc in exp.domains)
    for key in ("mp_physics", "bl_pbl_physics", "sf_surface_physics", "ra_lw_physics"):
        assert getattr(root, key) == getattr(nest, key)
    said = capsys.readouterr().out
    for surface in (text, said):
        assert "Grell-Freitas cumulus on d01 (12 km), none on d02 (3 km)" in surface
    assert "EXCEPT the root's cumulus" in text and "CONVECTION BY GRID" in text


def test_a_9_km_nest_convects_like_its_27_km_parent(tmp_path):
    _, exp = _draft(tmp_path, "--root-dx", "27", "--chain", "3,3", source="gfs")
    assert _grids(exp) == [(27.0, 3), (9.0, 3), (3.0, 0)]
    _, exp = _draft(tmp_path, "--root-dx", "27", "--chain", "3,3",
                    "--physics-profile", MORRISON, source="gfs")
    assert _grids(exp) == [(27.0, 1), (9.0, 1), (3.0, 0)]
    root, middle, _ = (dc.run for dc in exp.domains)
    assert middle.cudt_minutes == root.cudt_minutes == 5.0


def test_the_coarse_grids_of_a_tree_take_the_suites_closure(tmp_path, monkeypatch):
    """The 12 km root of a default 12-3 km tree took Grell-Freitas without the
    coarse suite's closure, and a 9 km middle grid without the root's."""
    import woof.physics_source_defaults as defaults

    real = defaults.suite_physics_defaults
    monkeypatch.setattr(defaults, "suite_physics_defaults", lambda profile: (
        {**real(profile), "clos_choice": 10} if profile == COARSE_GRID_PROFILE_ID else real(profile)))
    assert coarse_grid_cumulus()["clos_choice"] == 10
    _, exp = _draft(tmp_path, "--ladder", "12-3", source="gfs")
    assert [(dc.run.cu_physics, dc.run.clos_choice) for dc in exp.domains] == [(3, 10), (0, 0)]
    _, exp = _draft(tmp_path, "--root-dx", "27", "--chain", "3,3", source="gfs")
    assert [dc.run.clos_choice for dc in exp.domains][:2] == [10, 10]


def test_a_named_suite_is_written_as_it_stands_and_a_bare_coarse_grid_is_said(tmp_path, capsys):
    text, exp = _draft(tmp_path, "--ladder", "12", "--physics-profile", HRRR)
    assert _grids(exp) == [(12.0, 0)]
    said = capsys.readouterr().out
    for surface in (text, said):
        assert "NO CONVECTION AT 12 KM" in surface and "--cumulus grid" in surface
    _, exp = _draft(tmp_path, "--ladder", "12", "--physics-profile", HRRR, "--cumulus", "grid")
    assert _grids(exp) == [(12.0, 3)]
    assert "NO CONVECTION" not in capsys.readouterr().out


def test_the_rule_moves_one_switch_each_way_and_never_a_requested_one():
    off, kf = {"cu_physics": 0, "cudt_minutes": 0.0}, {"cu_physics": 1, "cudt_minutes": 5.0}
    assert root_cumulus(off, 12.0, cumulus_requested=False) == coarse_grid_cumulus()
    assert root_cumulus(off, 4.0, cumulus_requested=False) == coarse_grid_cumulus()
    assert root_cumulus(off, 3.0, cumulus_requested=False) == off
    assert root_cumulus(kf, 3.0, cumulus_requested=False) == off
    assert root_cumulus(kf, 12.0, cumulus_requested=False) == kf
    for dx in (3.0, 12.0):
        assert root_cumulus(off, dx, cumulus_requested=True) == off
        assert root_cumulus(kf, dx, cumulus_requested=True) == kf


def test_a_nest_that_runs_no_scheme_keeps_its_table_as_it_was():
    tables = _domain_tables([(200, 200), (240, 240)], (4,), profile=MORRISON)
    assert tables[1]["cu_physics"] == 0 and "cudt_minutes" not in tables[1]
    chain = _ladder_dx_km((4,), ROOT_DX_M)
    schemes = cumulus_by_domain([(200, 200), (240, 240)], (4,), profile=MORRISON)
    assert cumulus_by_grid_words(chain, schemes) == "Kain-Fritsch cumulus on d01 (12 km), none on d02 (3 km)"
    assert cumulus_by_grid_words([12.0], [1]) is None


@pytest.mark.parametrize("source, km", [
    ("hrrr", 3), ("hrrr-ak", 3), ("rrfs", 3), ("rrfs-ens-hi", 3), ("gem-hrdps", 3), ("icon-d2", 3),
    ("gfs", 12), ("era5", 12), ("icon-eu", 12), ("rap13", 12), ("nam", 12), ("ecmwf-open-data", 12)])
def test_the_default_grid_follows_the_sources_own_spacing(source, km):
    assert default_root_dx_m(source) == km * 1000.0


def test_a_named_grid_always_wins_over_the_sources_own(tmp_path):
    for flags, dx in ((("--ladder", "12"), 12.0), (("--root-dx", "6"), 6.0)):
        _, exp = _draft(tmp_path, *flags)
        assert exp.root.run.dx / 1000.0 == dx


# ------------------------------------------------------------------ the coarse suite

def test_the_coarse_default_is_the_hrrr_suite_with_grell_freitas():
    from woof.physics_compat import single_domain_runtime_switches

    coarse, fine = (single_domain_runtime_switches(p) for p in (COARSE_GRID_PROFILE_ID, HRRR))
    assert (coarse["cu_physics"], fine["cu_physics"]) == (3, 0)
    moved = {k for k in set(coarse) | set(fine) if coarse.get(k) != fine.get(k)}
    # The sixth-order filter follows the spacing too; the radiation interval, the damping of the vertical wind and the
    # off-centring are those of NOAA's own 13 km model (RAP).
    assert moved <= {"cu_physics", "cudt_minutes", "clos_choice", "ishallow", "diff_6th_factor", "radt", "w_damping", "epssm"}, moved
    assert (coarse["radt"], coarse["w_damping"], coarse["epssm"]) == (20.0, 1, 0.1)


@pytest.mark.parametrize("source", ["gfs", "era5", "hrrr", "rrfs", "ecmwf-open-data", "gefs"])
def test_plain_runs_bind_by_finest_grid(source):
    assert default_profile_for(source, 12000.0) == COARSE_GRID_PROFILE_ID
    assert default_profile_for(source, 4000.0) == COARSE_GRID_PROFILE_ID
    assert default_profile_for(source, 3999.0) == default_profile_for(source, 3000.0) == HRRR
    assert "4 km and coarser" in default_basis(source, 12000.0)


def test_the_previous_default_stays_selectable_and_a_mm5_surface_door_keeps_it():
    assert {MORRISON, COARSE_GRID_PROFILE_ID} <= set(WIZARD_PHYSICS_PROFILES)
    assert default_profile_for("gfs") == MORRISON
    assert default_profile_for("gfs", 12000.0, storm_scale=False) == MORRISON


def test_every_reader_of_the_spacing_rows_answers_the_same():
    from woof.gui.assistant.plan import grid_default_profile

    rows = spacing_default_menu_rows("gfs")
    json.dumps(rows, allow_nan=False)
    menu = {"spacing_defaults": rows, "default_profile": MORRISON}
    for dx in (500.0, 3000.0, 4000.0, 12000.0, 60000.0):
        assert grid_default_profile(menu, dx, 1) == default_profile_for("gfs", dx)


# ------------------------------------------------------------------ the other doors

def test_the_prompt_session_and_the_plan_read_the_same_grid():
    from woof.domain_interactive import default_grid_argv, default_physics_profile
    from woof.gui.api import draft_finest_dx_m
    from woof.runplan import _intent_check_grid

    assert default_grid_argv("hrrr") == ["--root-dx", "3"]
    assert default_grid_argv("gfs") == ["--ladder", "12"]
    assert default_physics_profile("hrrr") == HRRR
    assert default_physics_profile("gfs") == COARSE_GRID_PROFILE_ID
    assert _intent_check_grid({"source": "hrrr"}) == {"dx_km": 3.0}
    assert _intent_check_grid({"source": "gfs"}) == {"dx_km": 12.0}
    assert _intent_check_grid({"source": "hrrr", "ladder": "12"}) == {"dx_km": 12.0}
    assert draft_finest_dx_m({"source": "hrrr"}) == 3000.0
    assert draft_finest_dx_m({"source": "gfs"}) == 12000.0


def test_the_physics_check_says_a_coarse_root_convects():
    from woof import physics_catalog as pc

    tree = pc.check({"source": "gfs", "dx_km": 12, "finest_dx_km": 3, "domains": 2})
    assert tree["valid"] and tree["resolved"]["cumulus"] == "grell-freitas"
    assert tree["cumulus_retired"] is None and "CONVECTION BY GRID" in tree["cumulus_added"]
    assert "too coarse to resolve storms" in tree["words"]
    fine = pc.check({"source": "gfs", "dx_km": 3})
    assert fine["cumulus_added"] is None and fine["resolved"]["cumulus"] == "off"


def test_a_mix_that_leaves_cumulus_alone_leaves_every_grid_as_written(tmp_path):
    from woof import physics_catalog as pc

    text, exp = _draft(tmp_path, "--ladder", "12-3", source="gfs")
    mixed = experiment_from_text(pc.apply_to_experiment(text, {"choices": {"microphysics": "thompson-mp8"}}), source="mix")
    assert _grids(mixed) == _grids(exp) == [(12.0, 3), (3.0, 0)]
