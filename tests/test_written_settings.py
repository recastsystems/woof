"""What a file's settings mean together (woof.written_settings)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from woof.config import effective_radt_minutes, load_config
from woof.experiment import load_experiment

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "configs" / "starters" / "regional-gfs-rrtmgp.toml"
NEST = """
[[domain]]
grid_id = 2
parent_id = 1
i_parent_start = 30
j_parent_start = 30
parent_grid_ratio = 3
parent_time_step_ratio = 3
nx = 60
ny = 60
history_interval_s = 3600.0
specified = false
nested = true
"""


def _file(tmp_path, *, drop=(), shared="", root="", nest=None):
    """The shipped starter with keys taken out and lines put into its tables."""
    lines = [line for line in STARTER.read_text(encoding="utf-8").splitlines()
             if re.split(r"\s*=", line)[0] not in drop]
    text = "\n".join(lines) + "\n"
    text = text.replace("[shared]\n", "[shared]\n" + shared, 1)
    text = text.replace("[[domain]]\n", "[[domain]]\n" + root, 1)
    if nest is not None:
        text = text.rstrip() + "\n" + NEST + nest
    path = tmp_path / "forecast.toml"
    path.write_text(text, encoding="utf-8")
    return path


RADT = ("radt", "radt_minutes")


@pytest.mark.parametrize("shared,minutes", (
    ("", 12.0), ("radt = 0\n", 0.0), ("radt_minutes = 0.0\n", 0.0),
    ("radt = 6.0\n", 6.0), ("radt_minutes = 6.0\n", 6.0),
    # A file that wrote both, as this program's own writers have.
    ("radt = 0.0\nradt_minutes = 9.0\n", 9.0)))
def test_radt_zero_is_every_step_and_unwritten_is_twelve_minutes(
        tmp_path, shared, minutes):
    exp = load_experiment(_file(tmp_path, drop=RADT, shared=shared))
    assert effective_radt_minutes(exp.root.run) == minutes


@pytest.mark.parametrize("shared,nest,minutes", (
    ("radt = 12.0\n", "radt_minutes = 3.0\n", 3.0),
    ("radt_minutes = 12.0\n", "radt = 3.0\n", 3.0),
    ("radt = 12.0\n", "radt = 0\n", 0.0),
    ("radt = 12.0\n", "", 12.0)))
def test_the_nests_own_radiation_interval_wins_under_either_name(
        tmp_path, shared, nest, minutes):
    exp = load_experiment(_file(tmp_path, drop=RADT, shared=shared, nest=nest))
    assert effective_radt_minutes(exp.domains[0].run) == 12.0
    assert effective_radt_minutes(exp.domains[1].run) == minutes


CUMULUS = ("cu_physics", "cudt_minutes", "bl_pbl_physics", "sf_sfclay_physics")


@pytest.mark.parametrize("scheme,minutes", ((1, 5.0), (3, 0.0), (5, 0.0), (6, 0.0), (16, 0.0)))
def test_a_cumulus_scheme_without_an_interval_gets_the_one_it_runs_at(
        tmp_path, scheme, minutes):
    """New Tiedtke, Grell-Freitas and others were refused over our own 5 minutes."""
    path = _file(tmp_path, drop=CUMULUS, shared=(
        f"cu_physics = {scheme}\nbl_pbl_physics = 1\nsf_sfclay_physics = 1\n"))
    assert load_experiment(path).root.run.cudt_minutes == minutes


def test_a_written_cumulus_interval_the_scheme_cannot_hold_is_still_refused(tmp_path):
    path = _file(tmp_path, drop=CUMULUS, shared=(
        "cu_physics = 16\ncudt_minutes = 5.0\nbl_pbl_physics = 1\nsf_sfclay_physics = 1\n"))
    with pytest.raises(ValueError, match="cudt_minutes"):
        load_experiment(path)


@pytest.mark.parametrize("lw,sw,variant,label", (
    (1, 1, "rte-rrtmgp", "none"), (4, 4, "legacy-rrtmg", "wrf-rrtmg-4-4-legacy-v1"),
    (4, 4, "rte-rrtmgp", "wrf-rrtmg-4-4-to-rte-rrtmgp-v2")))
def test_changing_the_starters_radiation_takes_its_label_along(
        tmp_path, capsys, lw, sw, variant, label):
    from woof.config import RRTMG_VARIANT_LEGACY
    variant = RRTMG_VARIANT_LEGACY if variant == "legacy-rrtmg" else variant
    text = STARTER.read_text(encoding="utf-8")
    assert 'wrf_rrtmg_compatibility = "wrf-rrtmg-4-4-to-rte-rrtmgp-v2"' in text
    text = text.replace("ra_lw_physics = 4", f"ra_lw_physics = {lw}")
    text = text.replace("ra_sw_physics = 4", f"ra_sw_physics = {sw}")
    text = text.replace('ra_rrtmg_variant = "rte-rrtmgp"', f'ra_rrtmg_variant = "{variant}"')
    path = tmp_path / "forecast.toml"
    path.write_text(text, encoding="utf-8")
    assert load_experiment(path).root.run.wrf_rrtmg_compatibility == label
    said = capsys.readouterr().err.count("wrf_rrtmg_compatibility")
    assert said == (0 if label.endswith("rrtmgp-v2") else 1)


def test_settings_nothing_reads_are_named_in_one_line(tmp_path, capsys):
    path = _file(tmp_path, drop=("wsm6_hail_opt",), shared=(
        "dust_opt = 1\nseas_opt = 2\ndveg = 5\nwsm6_hail_opt = 1\naer_aod550_val = 0.3\n"))
    load_experiment(path)
    (line,) = [row for row in capsys.readouterr().err.splitlines()
               if "not used by this run" in row]
    assert "forecast.toml" in line
    for words in ("dust_opt, seas_opt (are read only by smoke, dust and air quality",
                  "dveg (is read only by Noah-MP", "wsm6_hail_opt (is read only by WSM6",
                  "aer_aod550_val (is read only by aer_opt = 2)"):
        assert words in line


def test_a_setting_its_scheme_reads_is_not_named(tmp_path, capsys):
    path = _file(tmp_path, drop=("mp_physics", "wsm6_hail_opt"),
                 shared="mp_physics = 6\nwsm6_hail_opt = 1\n")
    load_experiment(path)
    load_experiment(STARTER)
    assert "not used by this run" not in capsys.readouterr().err


def test_every_reader_row_names_a_real_option_and_holds_when_its_scheme_is_on():
    from types import SimpleNamespace
    from woof.config import RunConfig
    from woof.wrf_reference import WRF_REFERENCES, reference_generations
    from woof.written_settings import GENERATION_PINS, _readers

    rows = _readers()
    assert set(rows) <= set(RunConfig.__dataclass_fields__)
    assert GENERATION_PINS == {name for reference in WRF_REFERENCES
                               for name in reference_generations(reference)}
    off = SimpleNamespace(chem_sets="", fire_smoke=False, ifire=0)
    assert not any(reads(off) for reads, _ in rows.values())


def test_smoke_runs_under_the_default_cumulus_scheme(tmp_path, capsys):
    """A 12 km run with smoke stopped until chem_conv_tr = 0 was typed; now its storms lift it."""
    shared = 'chem_sets = "smoke"\nchem_sources = "rave-3km"\ncu_physics = 1\n'
    run = load_experiment(_file(tmp_path, drop=("cu_physics",), shared=shared)).root.run
    assert (run.cu_physics, run.chem_conv_tr) == (1, 1)
    assert "chem_conv_tr" not in capsys.readouterr().err
    with pytest.raises(ValueError, match="conv_tr_wetscav=2"):
        load_experiment(_file(tmp_path, drop=("cu_physics",),
                              shared=shared + "conv_tr_wetscav = 2\n"))


HAND_WRITTEN = """
[experiment]
name = "hand"
start_time = 2026-09-05T00:00:00
run_seconds = 21600.0
restart_interval_s = 0.0
[projection]
map_proj = "lambert"
ref_lat = 40.0
ref_lon = -100.0
truelat1 = 30.0
truelat2 = 50.0
stand_lon = -100.0
[shared]
nz = 49
ztop = 20000.0
p_top = 5000.0
{shared}
[[domain]]
grid_id = 1
parent_id = 0
i_parent_start = 1
j_parent_start = 1
parent_grid_ratio = 1
parent_time_step_ratio = 1
nx = 80
ny = 64
time_step = {step}
dx = {dx}
specified = true
nested = false
history_interval_s = 3600.0
{tail}
"""
FETCH = """
[fetch]
source = "gfs"
cycle = "2026-09-05T00"
hours = 6
out = "data/forecast"
cadence = 3
"""


def _hand(tmp_path, *, shared="", dx=12000.0, step=60, tail=FETCH):
    path = tmp_path / "hand.toml"
    path.write_text(HAND_WRITTEN.format(shared=shared, dx=dx, step=step, tail=tail),
                    encoding="utf-8")
    return path


def test_a_real_data_file_with_no_physics_runs_the_suite_gpuwm_domain_writes(
        tmp_path, capsys):
    from woof.domain_wizard import profile_switches, shared_physics
    from woof.physics_compat import identify_single_domain_profile
    from woof.physics_menu import COARSE_GRID_PROFILE_ID

    run = load_experiment(_hand(tmp_path)).root.run
    suite = profile_switches(COARSE_GRID_PROFILE_ID)
    assert {key: getattr(run, key) for key in suite} == suite
    assert identify_single_domain_profile(run) == COARSE_GRID_PROFILE_ID
    dynamics = shared_physics(COARSE_GRID_PROFILE_ID)
    assert (run.damp_opt, run.km_opt, run.w_damping) == tuple(
        dynamics[key] for key in ("damp_opt", "km_opt", "w_damping"))
    (line,) = [row for row in capsys.readouterr().err.splitlines()
               if "names no physics" in row]
    assert COARSE_GRID_PROFILE_ID in line and "cu_physics = 3" in line


def test_a_storm_scale_nest_leaves_convection_on_the_coarse_grid_around_it(tmp_path):
    from woof.physics_menu import coarse_grid_cumulus

    path = _hand(tmp_path, tail=FETCH)
    text = path.read_text(encoding="utf-8")
    ratio = NEST.replace("parent_grid_ratio = 3", "parent_grid_ratio = 4").replace(
        "parent_time_step_ratio = 3", "parent_time_step_ratio = 4")
    path.write_text(text.replace("[projection]", ratio + "\n[projection]", 1), encoding="utf-8")
    parent, nest = (node.run for node in load_experiment(path).domains)
    assert (parent.dx, nest.dx) == (12000.0, 3000.0)
    assert {key: getattr(parent, key) for key in coarse_grid_cumulus()} == coarse_grid_cumulus()
    assert nest.cu_physics == 0 and parent.bl_pbl_physics == nest.bl_pbl_physics == 5


def test_a_storm_scale_file_gets_the_storm_scale_suite(tmp_path):
    run = load_experiment(_hand(tmp_path, dx=3000.0, step=15)).root.run
    assert run.cu_physics == 0
    assert (run.mp_physics, run.bl_pbl_physics, run.ra_lw_physics) == (28, 5, 4)


def test_only_the_schemes_a_file_leaves_out_are_filled(tmp_path, capsys):
    run = load_experiment(_hand(
        tmp_path, shared="mp_physics = 8\nbl_pbl_physics = 5\ncu_physics = 0\n")).root.run
    assert (run.mp_physics, run.bl_pbl_physics, run.cu_physics) == (8, 5, 0)
    assert (run.sf_sfclay_physics, run.sf_surface_physics) == (5, 3)
    assert (run.ra_lw_physics, run.ra_sw_physics) == (4, 4)
    # Dynamics are the file's own business once it has chosen physics.
    assert run.damp_opt == 0
    err = capsys.readouterr().err
    assert "names no radiation, surface layer, land surface" in err


@pytest.mark.parametrize("shared,tail", (("", ""), (
    "moist = false\nmp_physics = 0\nra_physics = 0\nsf_sfclay_physics = 0\n"
    "sf_surface_physics = 0\nbl_pbl_physics = 0\ncu_physics = 0\n", FETCH)))
def test_an_idealised_file_and_a_written_zero_are_left_alone(
        tmp_path, capsys, shared, tail):
    run = load_experiment(_hand(tmp_path, shared=shared, tail=tail)).root.run
    assert (run.moist, run.mp_physics, run.bl_pbl_physics, run.ra_physics) == (False, 0, 0, 0)
    assert "names no" not in capsys.readouterr().err


def test_every_shipped_forecast_file_names_its_own_physics(capsys):
    import tomllib
    from woof.written_settings import fill_omitted_physics

    for path in sorted((ROOT / "configs").rglob("*.toml")):
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        if "experiment" in raw and ("fetch" in raw or "case_data" in raw):
            assert fill_omitted_physics(raw, source=None, where=path.name) == {}, path


def test_the_single_table_loader_settles_the_same_way(tmp_path):
    base = """
[grid]
nx = 40
ny = 40
nz = 20
dx = 12000.0
dy = 12000.0
ztop = 16000.0
[dynamics]
dt = 60.0
[run]
run_seconds = 3600.0
moist = true
mp_physics = 8
bl_pbl_physics = 1
sf_sfclay_physics = 1
sf_surface_physics = 2
cu_physics = 16
"""
    path = tmp_path / "child.toml"
    path.write_text(base + "radt = 0\n", encoding="utf-8")
    cfg = load_config(path)
    assert (cfg.cudt_minutes, effective_radt_minutes(cfg)) == (0.0, 0.0)
