"""Configuration requests choose the fork; data-source choices do not."""
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import pytest

from woof.experiment import load_experiment
from woof.namelist_import import (OPERATIONAL_FORK_THOMPSON_DEFAULTS,
    import_namelists, operational_fork_thompson_defaults, parse_namelist)

ROOT = Path(__file__).resolve().parents[1]
FORK = ROOT / "tests/data/hrrr_wrf_v4_1_21.nl"
RECIPE = ROOT / "configs/recipes/hrrr_configuration_cut.toml"


def test_untouched_operational_namelist_requests_both_fork_selectors():
    assert hashlib.sha256(FORK.read_bytes()).hexdigest() == (
        "50ac01dbeaca863dfc313eae7dd53865458b2bffdfcc1e402d350d860bef5694")
    assert operational_fork_thompson_defaults(parse_namelist(FORK)) == {
        "thompson_version": "wrf_39_noaa",
        "thompson_fork_snow_fall": "wrf_39_noaa"}


def test_fork_signature_with_another_microphysics_scheme_adds_no_selectors():
    assert operational_fork_thompson_defaults({
        "physics": {"mp_physics": [8], "alb_sol": [1]}}) == {}


def test_importer_emits_the_fork_selectors_for_a_supported_fork_configuration(tmp_path):
    from test_namelist_import import INPUT_TEXT, _pair
    inp = INPUT_TEXT.replace(" mp_physics = 10, 10,",
                             " mp_physics = 28, 28,\n bl_mynn_tkebudget = 0,")
    text, _ = import_namelists(*_pair(tmp_path, inp=inp), name="fork")
    path = tmp_path / "fork.toml"
    path.write_text(text)
    exp = load_experiment(path)
    for domain in exp.domains:
        assert {key: getattr(domain.run, key)
                for key in OPERATIONAL_FORK_THOMPSON_DEFAULTS} == (
                    OPERATIONAL_FORK_THOMPSON_DEFAULTS)


def test_nonzero_fork_budget_still_names_the_missing_output_package(tmp_path):
    from test_namelist_import import INPUT_TEXT, _pair
    inp = INPUT_TEXT.replace(" mp_physics = 10, 10,",
                             " mp_physics = 28, 28,\n bl_mynn_tkebudget = 1,")
    with pytest.raises(ValueError, match="writes no TKE budget terms"):
        import_namelists(*_pair(tmp_path, inp=inp), name="fork")


def test_non_fork_import_is_byte_identical_to_the_previous_importer(tmp_path):
    from test_namelist_import import _pair
    control = os.environ.get("WOOF_CONFIGURATION_DOOR_BASE")
    if not control:
        # d191b05b3, development branch: preserve the pre-ruling importer
        # as exact LF bytes. The 7df301d1b gate bundle predates this commit,
        # so the control must travel with the tests rather than require Git.
        path = ROOT / "tests/fixtures/thompson/namelist_import_d191b05b3.py"
    else:
        path = Path(control) / "woof/namelist_import.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        '1ec66eacf247b0c735335ba58238bf69d08e232900f80d9fba5d1769edc9192c')
    spec = importlib.util.spec_from_file_location("before_configuration_doors", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    paths = _pair(tmp_path)
    # The control wrote RTE+RRTMGP for radiation 4 on its own; today that
    # scheme is asked for (an import that says nothing keeps RRTMG).
    actual, report = import_namelists(*paths, name="same",
                                      rrtmg_variant="rte-rrtmgp")
    expected, old_report = module.import_namelists(*paths, name="same")
    from wrf_clock_lines import (WRF_CLOCK_BLOCK, without_wrf_clock_lines,
                                 without_wrf_clock_report)
    # The pinned-clock block and its report lines are 2.8.9's D8 ruling.
    assert WRF_CLOCK_BLOCK in actual
    # The pair omits &dynamics top_lid.  The previous importer asks the named
    # suite for it, with a report line saying so, and this one reads WRF's open
    # top; the suites have the open top too since 3.0.20, so one TOML line
    # serves both and only that report line is the previous importer's own.
    assert actual.count("\ntop_lid = false\n") == expected.count("\ntop_lid = false\n") == 1
    # And the eclipse and HAILCAST lines every import states since
    # d4ce97c6bbc and 97e9a3ca061 (after this control), once each.
    from test_audit_parent_generic_bytes import without_import_capability_lines
    actual = without_import_capability_lines(actual)
    assert without_wrf_clock_lines(actual).encode() == expected.encode()
    old_lines = old_report.format().splitlines()
    lid_rows = [line for line in old_lines
                if line.startswith("  top_lid = False: ")]
    assert len(lid_rows) == 1
    old_lines.remove(lid_rows[0])
    # The report rows later lanes added or reworded, each once: the
    # theta-m notice (bfc7f4d09d), the eclipse decision (d4ce97c6bb) and the
    # scalar transport wording (6ff85c287e).
    new_lines = without_wrf_clock_report(report.format()).splitlines()
    added = ["Scheme-generation notices:",
             "  Thermal prognostic: use_theta_m=0 (explicit namelist value); "
             "dry potential temperature."]
    at = new_lines.index(added[0])
    assert new_lines[at:at + 2] == added
    del new_lines[at:at + 2]
    eclipse = [line for line in new_lines
               if line.startswith("  &physics ra_sw_eclipse = 1, 1 [fixed: [1, 1]]: no eclipse ")]
    assert len(eclipse) == 1
    new_lines.remove(eclipse[0])
    # The gases a namelist without ghg_input runs are said (22 Dec 2026).
    gases = [line for line in new_lines if line.startswith("  ghg_input = 0: ")]
    assert len(gases) == 1
    new_lines.remove(gases[0])
    # The soil layer count the pair leaves out is now said, in its section.
    soil = [line for line in new_lines
            if "num_soil_layers" in line and "land scheme" in line]
    assert len(soil) == 1
    at = new_lines.index(soil[0])
    assert new_lines[at - 1].startswith("Namelist defaults")
    del new_lines[at - 1:at + 1]
    scalar_new = ("  &dynamics scalar_adv_opt = 1, 1 [fixed: 1]: validated equal to "
                  "the supported positive-definite path")
    scalar_old = ("  &dynamics scalar_adv_opt = 1, 1 [fixed: 1]: validated equal to "
                  "the supported moist_adv_opt=1 path")
    assert new_lines.count(scalar_new) == 1 and old_lines.count(scalar_old) == 1
    new_lines[new_lines.index(scalar_new)] = scalar_old
    # 08240824a6 (3.0.20): the sea-ice line the import now states is
    # reported once, with its reason.
    sea_ice = ("  seaice_prognostic = False: WRF has no such model; the setup "
               "runs as WRF does")
    assert new_lines.count(sea_ice) == 1
    new_lines.remove(sea_ice)
    # Each domain's own acoustic count (22 Dec 2026): the same counts, said per domain.
    for lines in (new_lines, old_lines):
        counts = [line for line in lines if line.startswith("  time_step_sound = 4: ")]
        assert len(counts) == 1
        lines.remove(counts[0])
    assert new_lines == old_lines


@pytest.mark.parametrize("name", ["hrrr_configuration_cut.toml",
                                 "conus_hrrr_configuration.toml"])
def test_recipe_resolves_the_requested_fork_values(name):
    exp = load_experiment(RECIPE.parent / name)
    assert exp.root.run.mp_physics == 28
    assert {key: getattr(exp.root.run, key)
            for key in OPERATIONAL_FORK_THOMPSON_DEFAULTS} == (
                OPERATIONAL_FORK_THOMPSON_DEFAULTS)


def test_existing_hrrr_data_demos_keep_the_previous_generation():
    for name in ("hrrr_native_quick_demo", "hrrr_native_3km_demo",
                 "hrrr_prs_demo", "hrrr_prs_3km_demo"):
        cfg = load_experiment(ROOT / "configs" / (name + ".toml")).root.run
        assert cfg.thompson_version == "wrf_461"
        assert cfg.thompson_fork_snow_fall == "blend"


def test_recipe_is_consumed_by_the_real_go_planner(tmp_path):
    from _staged_geog import staged_case_data_env

    # The dry run asks the default geography, as the launch does.
    env = staged_case_data_env(tmp_path / "case-data", base=dict(
        os.environ, CUDA_VISIBLE_DEVICES="-1", GPUWM_NO_LOCAL_GPU="1"))
    result = subprocess.run([sys.executable, "-m", "woof.cli", "go",
                             str(RECIPE), "--dry-run"], cwd=ROOT,
                            capture_output=True, text=True, timeout=90,
                            env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "rap-native" in result.stdout
