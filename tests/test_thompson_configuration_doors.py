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
    actual, report = import_namelists(*paths, name="same")
    expected, old_report = module.import_namelists(*paths, name="same")
    from wrf_clock_lines import (WRF_CLOCK_BLOCK, without_wrf_clock_lines,
                                 without_wrf_clock_report)
    # The pinned-clock block and its report lines are 2.8.9's D8 ruling.
    assert WRF_CLOCK_BLOCK in actual
    # One more deliberate difference since 2026-10-12: the pair omits
    # &dynamics top_lid, which the previous importer resolved to the rigid
    # lid (with a report line saying so) and this one reads as WRF's open
    # top.  Exactly that TOML line and that report line, once each.
    open_top, rigid = "\ntop_lid = false\n", "\ntop_lid = true\n"
    assert actual.count(open_top) == 1 and expected.count(rigid) == 1
    # And the eclipse and HAILCAST lines every import states since
    # d4ce97c6bbc and 97e9a3ca061 (after this control), once each.
    from test_audit_parent_generic_bytes import without_import_capability_lines
    actual = without_import_capability_lines(actual)
    assert without_wrf_clock_lines(actual).replace(
        open_top, rigid).encode() == expected.encode()
    old_lines = old_report.format().splitlines()
    lid_rows = [line for line in old_lines
                if line.startswith("  top_lid = True: ")]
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
    scalar_new = ("  &dynamics scalar_adv_opt = 1, 1 [fixed: 1]: validated equal to "
                  "the supported positive-definite path")
    scalar_old = ("  &dynamics scalar_adv_opt = 1, 1 [fixed: 1]: validated equal to "
                  "the supported moist_adv_opt=1 path")
    assert new_lines.count(scalar_new) == 1 and old_lines.count(scalar_old) == 1
    new_lines[new_lines.index(scalar_new)] = scalar_old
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
