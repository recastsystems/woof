"""Fifth-order WENO everywhere: momentum_adv_opt 3 with the WENO transports, through every door.

One set of values, written three ways (Python, the experiment TOML, a WRF
namelist), is taken as it is and reaches the run; what cannot run says which
setting to change.  woof.config.transport_options is the one reading of
which arrays a run carries.
"""
import re
import tomllib
from dataclasses import replace

import pytest

from woof.config import (RunConfig, scalar_order_zero_refusal, transport_options,
                          validate_run_config)

EVERYWHERE = dict(momentum_adv_opt=3, moist_adv_opt=4, scalar_adv_opt=4,
                  h_mom_adv_order=5, v_mom_adv_order=5, h_sca_adv_order=5, v_sca_adv_order=5)


def _cfg(**changes):
    values = dict(nx=24, ny=16, nz=12, dx=3000., dy=3000., ztop=12000., dt=20.,
                  run_seconds=60., moist=True, mp_physics=8)
    return RunConfig(**(values | changes))


def _kept(run):
    return {name: getattr(run, name) for name in EVERYWHERE}


@pytest.mark.parametrize("mp_physics", [8, 10, 18])
def test_python_takes_weno_everywhere(mp_physics):
    assert _kept(validate_run_config(_cfg(mp_physics=mp_physics, **EVERYWHERE))) == EVERYWHERE


def test_a_wrf_namelist_and_its_toml_keep_every_value(tmp_path):
    from test_namelist_import import INPUT_TEXT, _pair
    from woof.experiment import build_experiment
    from woof.namelist_import import import_namelists
    rows = [row for row in INPUT_TEXT.splitlines()
            if row.split("=")[0].strip() not in EVERYWHERE]
    at = next(n for n, row in enumerate(rows) if row.strip().lower() == "&dynamics")
    rows[at + 1:at + 1] = [f" {key} = {value}, {value}," for key, value in EVERYWHERE.items()]
    text, report = import_namelists(*_pair(tmp_path, inp="\n".join(rows) + "\n"))
    runs = [domain.run for domain in build_experiment(tomllib.loads(text), source="t").domains]
    assert [_kept(run) for run in runs] == [EVERYWHERE, EVERYWHERE]
    assert not [row for row in (*report.dropped, *report.fixed) if row.key in EVERYWHERE]


def test_a_domain_table_states_its_own_scalar_transport(tmp_path):
    from test_namelist_import import _pair
    from woof.experiment import build_experiment
    from woof.namelist_import import import_namelists
    text, _ = import_namelists(*_pair(tmp_path))
    raw = tomllib.loads(text)
    raw["domain"][1].update(moist_adv_opt=4, scalar_adv_opt=4)
    runs = [domain.run for domain in build_experiment(raw, source="t").domains]
    assert [run.scalar_adv_opt for run in runs] == [1, 4]


def test_only_the_arrays_a_run_carries_are_read():
    assert transport_options(_cfg()) == {"moist_adv_opt": 1, "scalar_adv_opt": 1}
    assert transport_options(_cfg(km_opt=2, tke_adv_opt=4, tracer_opt=2, tracer_adv_opt=3)) == {
        "moist_adv_opt": 1, "scalar_adv_opt": 1, "tracer_adv_opt": 3, "tke_adv_opt": 4}


@pytest.mark.parametrize("options, named", [
    (dict(moist_adv_opt=4, scalar_adv_opt=4), None),
    (dict(moist_adv_opt=3, scalar_adv_opt=0), None),
    (dict(moist_adv_opt=0, scalar_adv_opt=0), None),
    (dict(moist_adv_opt=1, scalar_adv_opt=4), "moist_adv_opt = 1: "),
    (dict(moist_adv_opt=4, scalar_adv_opt=4, km_opt=2), "tke_adv_opt = 1: "),
    (dict(moist_adv_opt=4, scalar_adv_opt=4, km_opt=2, tke_adv_opt=3), None),
])
def test_horizontal_order_zero_runs_where_wrf_runs_it(options, named):
    """WRF's limited transports stop on order 0; the ordinary one takes it and WENO fixes its own order."""
    why = scalar_order_zero_refusal(_cfg(h_sca_adv_order=0, **options))
    assert (why is None) if named is None else (named in why and "h_sca_adv_order = 5" in why)


@pytest.mark.parametrize("option", [0, 2, True, 5])
def test_a_tke_transport_that_does_not_exist_names_the_way_out(option):
    with pytest.raises(ValueError, match="tke_adv_opt = .*Set tke_adv_opt = 1, or 4 for WENO"):
        validate_run_config(_cfg(tke_adv_opt=option))


def test_four_for_momentum_says_where_it_belongs():
    with pytest.raises(ValueError, match="momentum_adv_opt = 4: .*moist_adv_opt and scalar_adv_opt"):
        validate_run_config(_cfg(momentum_adv_opt=4))


@pytest.mark.parametrize("changes,warmed", [
    ({}, ()), (dict(moist_adv_opt=4, scalar_adv_opt=4), ((1, 4),)), (dict(moist_adv_opt=3), ((1, 3),)),
    (dict(km_opt=2, tke_adv_opt=4), ()),
])
def test_the_packed_unit_is_warmed_with_the_forms_its_scalars_take(monkeypatch, changes, warmed):
    """Moisture, scalars and tracers move in packed launches; TKE and chemistry never do."""
    from types import SimpleNamespace
    from woof import kernel_prewarm
    monkeypatch.setattr(kernel_prewarm, "static_modules", lambda experiment: ("scalar_pack_unit",))
    experiment = SimpleNamespace(domains=[SimpleNamespace(run=_cfg(**changes), id="d01")])
    rows = [arguments for name, _, arguments in kernel_prewarm.static_jobs(experiment) if name == "scalar_pack_unit"]
    assert rows == [("scalar_pack_unit", *warmed)]


def test_the_digital_filter_names_its_own_setting(tmp_path):
    """The filter's moisture transport has no WENO form; the forecast's own setting stays free."""
    from woof.experiment import load_experiment
    from test_dfi_selector_doors import _config
    case = _config(tmp_path, 1, 4)
    with pytest.raises(ValueError, match="moist_adv_dfi_opt = 4: .*moist_adv_opt is a separate setting"):
        load_experiment(case)
    case = _config(tmp_path, 1)
    text, found = re.subn(r'(?m)^"?moist_adv_opt"? = .*$', "moist_adv_opt = 4", case.read_text(encoding="utf-8"))
    assert found
    case.write_text(text, encoding="utf-8")
    assert load_experiment(case).root.run.moist_adv_opt == 4


def test_the_namelist_review_knows_every_transport_key():
    """An unlisted &dynamics key is refused at review as one nobody classified."""
    from woof.namelist_compat import _RUNTIME_OUTPUT_KEYS
    assert {*EVERYWHERE, "chem_adv_opt", "tracer_adv_opt", "tke_adv_opt"} <= _RUNTIME_OUTPUT_KEYS["dynamics"]


def test_the_limited_tke_transport_plans_its_buffers_and_the_plain_one_does_not():
    from woof.core.preflight import scratch_slot_registry
    assert "pd_fxl" in scratch_slot_registry(_cfg(moist_adv_opt=3, scalar_adv_opt=1))
    base = dict(moist_adv_opt=3, scalar_adv_opt=3, km_opt=2)
    slots = {option: set(scratch_slot_registry(_cfg(tke_adv_opt=option, **base))) for option in (1, 3, 4)}
    assert "pd_fxl" in slots[1] and "pd_fxl" in slots[4] and "pd_fxl" not in slots[3]


def test_the_registry_offers_what_the_run_takes():
    from woof.physics_registry import physics_registry
    parameters = physics_registry()["parameters"]
    assert parameters["moist_adv_opt"]["enum"] == parameters["scalar_adv_opt"]["enum"] == [0, 1, 2, 3, 4]
    assert parameters["tracer_adv_opt"]["enum"] == [0, 1, 3, 4]
    assert parameters["tke_adv_opt"]["enum"] == [1, 3, 4]
    assert parameters["scalar_adv_opt"]["per_domain"] is True
    for name, option in (("moist_adv_opt", 4), ("scalar_adv_opt", 4), ("tke_adv_opt", 4)):
        for value in parameters[name]["enum"]:
            if value != 2:
                validate_run_config(replace(_cfg(km_opt=2), **{name: value}))


def test_output_files_and_the_report_name_the_transport_a_run_used():
    """A wrfout of a WENO run said nothing of it; WRF writes these globals (share/output_wrf.F:727-729)."""
    from types import SimpleNamespace
    from woof.config import transport_report
    from woof.io.wrfout import transport_attrs
    usual, weno = _cfg(km_opt=2), _cfg(km_opt=2, tke_adv_opt=4, **EVERYWHERE)
    assert transport_attrs(usual) == {} and transport_attrs(_cfg(km_opt=4)) == {}
    assert {name: int(value) for name, value in transport_attrs(weno).items()} == {
        "MOMENTUM_ADV_OPT": 3, "MOIST_ADV_OPT": 4, "SCALAR_ADV_OPT": 4, "TKE_ADV_OPT": 4}
    assert "TKE_ADV_OPT" not in transport_attrs(_cfg(km_opt=4, **EVERYWHERE))
    parent, nest = SimpleNamespace(grid_id=1, run=usual), SimpleNamespace(grid_id=2, run=weno)
    assert transport_report([parent]) == {}
    assert transport_report([parent, nest]) == {"transport": {"d02": {
        "momentum_adv_opt": 3, "moist_adv_opt": 4, "scalar_adv_opt": 4, "tke_adv_opt": 4}}}


def test_an_echo_names_the_transport_only_when_it_is_not_the_usual_one():
    """A resumed run compares this record: a changed transport has to show, the default has to stay out."""
    from woof.io.restart import _require_config_match, configuration_echo
    usual, weno = _cfg(km_opt=2), _cfg(km_opt=2, tke_adv_opt=4, **EVERYWHERE)
    assert not {"scalar_adv_opt", "momentum_adv_opt", "tke_adv_opt"} & set(configuration_echo(usual))
    record = configuration_echo(weno)
    assert {name: record.get(name) for name in ("moist_adv_opt", "scalar_adv_opt", "momentum_adv_opt",
                                                "tke_adv_opt")} == {
        "moist_adv_opt": 4, "scalar_adv_opt": 4, "momentum_adv_opt": 3, "tke_adv_opt": 4}
    _require_config_match(record, weno, "a")
    for name in ("moist_adv_opt", "scalar_adv_opt", "momentum_adv_opt", "tke_adv_opt"):
        with pytest.raises(Exception, match=name):
            _require_config_match(record, replace(weno, **{name: 1}), "a")
