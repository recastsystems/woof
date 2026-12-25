"""A per-domain list shorter than max_dom runs what wrf.exe runs.

A Fortran namelist read assigns the elements the file names; the others
keep the Registry default (Registry.EM_COMMON, max_domains keys).  The
import used to repeat the last value: ``radt = 9,`` on two domains ran the
nest's radiation every 9 minutes where wrf.exe runs it every step, and
``diff_6th_opt = 2,`` filtered a nest wrf.exe leaves unfiltered.
"""

import tomllib

import pytest

from woof.experiment import build_experiment
from woof.namelist_import import import_namelists
from woof.wrf_namelist_registry import wrf_namelist_keys
from woof.namelist_contract import _registry_value

from test_namelist_import import INPUT_TEXT, _pair


def _run(tmp_path, section, line, drop=()):
    kept = [row for row in INPUT_TEXT.splitlines()
            if row.split("=")[0].strip() not in (
                {line.split("=")[0].strip()} | set(drop))]
    at = next(n for n, row in enumerate(kept)
              if row.strip().lower() == f"&{section}")
    kept.insert(at + 1, f" {line}")
    text, report = import_namelists(*_pair(tmp_path, inp="\n".join(kept) + "\n"))
    experiment = build_experiment(tomllib.loads(text), source="test")
    return [domain.run for domain in experiment.domains], report


@pytest.mark.parametrize("section, key, given, field", [
    ("dynamics", "diff_6th_opt", 2, "diff_6th_opt"),
    ("dynamics", "diff_6th_factor", 0.2, "diff_6th_factor"),
    ("dynamics", "diff_6th_thresh", 0.25, "diff_6th_thresh"),
    ("dynamics", "zdamp", 7000.0, "zdamp"),
    ("dynamics", "dampcoef", 0.1, "dampcoef"),
    ("dynamics", "smdiv", 0.2, "smdiv"),
    ("dynamics", "emdiv", 0.02, "emdiv"),
    ("dynamics", "c_s", 0.18, "c_s"),
    ("dynamics", "moist_adv_opt", 2, "moist_adv_opt"),
    ("dynamics", "scalar_adv_opt", 4, "scalar_adv_opt"),
    ("dynamics", "h_sca_adv_order", 3, "h_sca_adv_order"),
])
def test_unnamed_nest_runs_the_registry_default(tmp_path, section, key, given,
                                                field):
    runs, report = _run(tmp_path, section, f"{key} = {given},")
    default = _registry_value(wrf_namelist_keys()[(section, key)])
    assert default != given
    assert [getattr(run, field) for run in runs] == [given, default]
    said = [w for w in report.warnings if f"&{section} {key} = " in w]
    assert len(said) == 1 and "as in wrf.exe" in said[0]


def test_radiation_interval_of_an_unnamed_nest_is_every_step(tmp_path):
    runs, report = _run(tmp_path, "physics", "radt = 9,")
    assert runs[0].radt == 9.0
    assert runs[1].radt == 0.0 and runs[1].radt_minutes == 0.0
    assert any("&physics radt = 9" in w for w in report.warnings)


def test_a_full_list_is_carried_and_says_nothing(tmp_path):
    runs, report = _run(tmp_path, "dynamics", "diff_6th_opt = 2, 0,")
    assert [run.diff_6th_opt for run in runs] == [2, 0]
    assert not any("shorter than max_dom" in w for w in report.warnings)


def test_bldt_is_rounded_on_each_domain_own_step(tmp_path):
    """STEPBL = MAX(NINT(BLDT*60/DT),1) per grid (module_physics_init.F)."""
    runs, _ = _run(tmp_path, "physics", "bldt = 1, 1,")
    for run in runs:
        steps = max(int(60.0 / run.dt + 0.5), 1)
        assert run.bldt * 60.0 == pytest.approx(steps * run.dt, rel=1e-6)


def test_urban_model_follows_the_innermost_domain(tmp_path):
    """module_check_a_mundo.F:1063-1077; the unnamed nest is 0, so 0 runs."""
    runs, report = _run(tmp_path, "physics", "sf_urban_physics = 1,")
    assert [run.sf_urban_physics for run in runs] == [0, 0]
    assert any("sf_urban_physics" in w and "innermost" in w
               for w in report.warnings)


def test_a_setting_held_for_the_tree_says_so(tmp_path):
    _, report = _run(tmp_path, "physics", "haildt = 30.0,")
    assert any("runs its last value" in w and "haildt" in w
               for w in report.warnings)


@pytest.mark.parametrize("line", [
    "shinhong_nonlocal_flux = .true., .false.,",
    "sf_mynn_sfcflux_water = 1, 0,", "tofd_factor = 0.003, 0.005,"])
def test_a_nest_value_of_a_tree_setting_is_never_dropped(tmp_path, line):
    with pytest.raises(ValueError, match="per-domain values must be identical"):
        _run(tmp_path, "physics", line)


def test_input_from_file_tail_says_how_the_nest_starts(tmp_path):
    _, report = _run(tmp_path, "time_control", "input_from_file = .true.,")
    assert any("input_from_file does not name d02" in w and ".false." in w
               for w in report.warnings)


@pytest.mark.parametrize("extra", ["", "relax_zone = 4,", "spec_zone = 2,"])
def test_the_relaxation_zone_fills_the_boundary_zone(tmp_path, extra):
    """module_check_a_mundo.F:246-251: spec_zone 1, relax_zone width - 1."""
    line = "spec_bdy_width = 10," + (f"\n {extra}" if extra else "")
    runs, report = _run(tmp_path, "bdy_control", line,
                        drop=("spec_zone", "relax_zone"))
    assert [(r.spec_bdy_width, r.spec_zone, r.relax_zone) for r in runs] == [
        (10, 1, 9)] * 2
    if extra:
        key = extra.split(" =")[0]
        assert any(f.key == key for f in report.fixed)


def test_an_experiment_file_width_alone_relaxes_the_whole_zone(tmp_path):
    text, _ = import_namelists(*_pair(tmp_path))
    raw = tomllib.loads(text)
    raw["experiment"]["spec_bdy_width"] = 8
    raw["shared"].pop("relax_zone")
    runs = [d.run for d in build_experiment(raw, source="test").domains]
    assert {(r.spec_bdy_width, r.relax_zone) for r in runs} == {(8, 7)}


@pytest.mark.parametrize("extra, version, mixaerosols, pblmix", [
    ("", "4", 1, 0),
    ("bl_mynn_mixaerosols = 0, 0,", "4", 0, 0),
    ("bl_mynn_mixaerosols = 1, 1,\n scalar_pblmix = 1, 1,", "4", 1, 0),
    ("scalar_pblmix = 1, 1,", "4", 0, 1),
    ("bldt = 1, 1,", "4", 0, 0),
])
def test_mynn_mixes_the_thompson_aerosol_numbers_by_default(
        tmp_path, extra, version, mixaerosols, pblmix):
    """Registry.EM_COMMON:2504 (bl_mynn_mixaerosols 1) and
    module_check_a_mundo.F:2517-2528 (then scalar_pblmix 0)."""
    line = "mp_physics = 28, 28,\n bl_pbl_physics = 5, 5,\n"             " sf_sfclay_physics = 5, 5," + (f"\n {extra}" if extra else "")
    drop = ["bl_pbl_physics", "sf_sfclay_physics", *(
        row.split(" =")[0].strip() for row in extra.splitlines())]
    runs, report = _run(tmp_path, "physics", line, drop=drop)
    assert {(r.bl_mynn_mixaerosols, r.scalar_pblmix) for r in runs} == {
        (mixaerosols, pblmix)}
    if not extra:
        assert any(row.key == "bl_mynn_mixaerosols"
                   for row in report.defaults_applied)


def test_the_multiscale_kain_fritsch_runs_with_icloud_1(tmp_path):
    """module_check_a_mundo.F:1388-1398; its clouds need no cu_rad_feedback."""
    from woof.core.cloud_fraction import icloud_cu

    runs, report = _run(tmp_path, "physics", "cu_physics = 11, 0,\n icloud = 0,",
                        drop=("cu_rad_feedback", "icloud"))
    assert [r.icloud for r in runs] == [1, 1]
    assert any(row.key == "icloud" for row in report.defaults_applied)
    assert icloud_cu(runs[0]) == 2
