"""WOOF-ArWen+ (``ARWEN_PLUS=1`` or ``--arwen-plus``, woof/core/arwen_plus.py, docs/arwen-plus.md): off by default.

THE BREAKAGES THESE PREVENT
* A plain forecast that is not the base's: an edited path that composes another kernel text, compiles with other
  options, keys its module otherwise or loads the fused family with the switch unset.
* A domain taking a fused kernel that holds no term of its configuration: each domain takes the parts its own
  values allow and the ordinary kernels for the rest, and the run prints one line a domain saying which.
* A forecast no part holds running fused anyway, or stopping midway: tiles, several cards, moist theta, chemistry, a
  digital-filter start, strict numerics, an ensemble, a switch that replaces the same kernels.  Asked for by name, each
  is refused by name at the door, before anything is fetched.
* A switch that changes forecast values without the history saying so.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.core import arwen_plus, regional_speed

REPO = Path(__file__).resolve().parents[1]

#: The HRRR family's physics on one specified 1 km domain (the measured shape of docs/arwen-plus.md, smaller).
CASE = """
[experiment]
name = "arwen_plus_case"
start_time = 2026-05-26T16:00:00
run_seconds = 3600.0
feedback = 0
smooth_option = 0
blend_width = 5
spec_bdy_width = 5
restart_interval_s = 0.0

[projection]
map_proj = "lambert"
ref_lat = 31.3200
ref_lon = -101.1500
truelat1 = 28.82
truelat2 = 33.82
stand_lon = -101.1500

[shared]
nz = 49
ztop = 20000.0
p_top = 5000.0
eta_levels = [
    1.0, 0.9978, 0.99519, 0.99212, 0.98849,
    0.98422, 0.97918, 0.97325, 0.96627, 0.95808,
    0.94846, 0.93719, 0.92402, 0.90866, 0.89079,
    0.87006, 0.84612, 0.81857, 0.78706, 0.75124,
    0.7108, 0.66556, 0.61547, 0.56067, 0.50519,
    0.45474, 0.40886, 0.36713, 0.32918, 0.29466,
    0.26328, 0.23473, 0.20877, 0.18516, 0.16369,
    0.14417, 0.12641, 0.11026, 0.09557, 0.08222,
    0.07007, 0.05902, 0.04898, 0.03984, 0.03153,
    0.02398, 0.0171, 0.01085, 0.00517, 0.0,
]
hybrid_opt = 2
etac = 0.2
base_temp = 290.0
time_step_sound = 4
emdiv = 0.01
hypsometric_opt = 2
h_sca_adv_order = 5
smdiv = 0.1
moist_adv_opt = 1
w_damping = 1
damp_opt = 3
zdamp = 5000.0
dampcoef = 0.2
khdif = 0.0
kvdif = 0.0
spec_zone = 1
relax_zone = 4
bldt = 0.0
nwp_diagnostics = 1
uh_layers = 1
aer_init_opt = 1
bl_mynn_gsd41_unsquared_qtke = false
bl_mynn_mixlength = 2
bl_mynn_version = "gsd_41"
bl_pbl_physics = 5
diff_6th_opt = 2
diff_6th_slopeopt = 1
epssm = 0.5
km_opt = 4
moist = true
moist_cq = true
morr_rimed_ice = 1
mosaic_lu = 0
mosaic_soil = 0
mp_physics = 900
tempo_version = "v3.2.5"
mynn_sfclay_variant = "gsl_wrf39"
num_soil_layers = 9
ra_lw_physics = 4
ra_physics = 0
ra_rrtmg_variant = "rrtmg_legacy"
ra_sw_physics = 4
scalar_pblmix = 1
sf_sfclay_physics = 5
sf_surface_physics = 3
sf_urban_physics = 0
terrain_opt = 1
thompson_fork_snow_fall = "blend"
thompson_version = "wrf_461"
top_lid = true
wif_input_opt = 1
wrf_rrtmg_compatibility = "wrf-rrtmg-4-4-legacy-v1"
wsm6_hail_opt = 0
terrain_clock = "pinned"
diff_6th_form = "noaa_wrf39"
diff_6th_factor2 = 0.04
mp_zero_out = 2
mp_zero_out_thresh = 1e-12
mp_zero_out_all = 1
upper_wind_limiter_form = "noaa_wrf39"
alb_sol = 1
mix_full_fields = false
rdlai2d = true
usemonalb = true
map_proj = 1

[[domain]]
grid_id = 1
parent_id = 0
i_parent_start = 1
j_parent_start = 1
parent_grid_ratio = 1
parent_time_step_ratio = 1
nx = 64
ny = 64
time_step = 6
dx = 1000.0
specified = true
nested = false
history_interval_s = 1800.0
radt = 10.0
cu_physics = 0
cudt_minutes = 0.0
diff_6th_factor = 0.08
v_sca_adv_order = 5
v_mom_adv_order = 5
"""

NEST = """
[[domain]]
grid_id = 2
parent_id = 1
i_parent_start = 20
j_parent_start = 20
parent_grid_ratio = 3
parent_time_step_ratio = 3
nx = 30
ny = 30
time_step = 2
dx = 333.3333
specified = false
nested = true
history_interval_s = 1800.0
radt = 10.0
cu_physics = 0
cudt_minutes = 0.0
diff_6th_factor = 0.08
v_sca_adv_order = 5
v_mom_adv_order = 5
"""


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    from woof import numerics
    for name in (arwen_plus.ENV, *arwen_plus.PARTS, *arwen_plus.CONFLICTS, "WOOF_FWD_SPEED_ALL",
                 "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(arwen_plus, "_SAID", set())
    monkeypatch.setattr(arwen_plus, "_DOMAINS", [])
    monkeypatch.setattr(arwen_plus, "_RUN_OFF", set())


def _experiment(tmp_path, text=CASE, **shared):
    from woof.experiment import load_experiment
    import re
    for key, value in shared.items():
        line = f"{key} = {value!r}".replace("'", '"').replace("True", "true").replace("False", "false")
        text, n = re.subn(rf"(?m)^{key} = .*$", line, text, count=1)
        if not n:
            head = text.index("\n", text.index("[shared]")) + 1
            text = text[:head] + line + "\n" + text[head:]
    path = tmp_path / "case.toml"
    path.write_text(text, encoding="utf-8")
    return load_experiment(path)


# --- off by default -----------------------------------------------------------------------------------------

def test_unset_turns_nothing_on_and_prices_nothing(tmp_path):
    cfg = _experiment(tmp_path).domains[0].run
    assert not arwen_plus.requested()
    assert not any(arwen_plus.on(part) for part in arwen_plus.PARTS)
    assert arwen_plus.plan_words() == []
    assert arwen_plus.scratch_slots(cfg) == {}
    assert arwen_plus.tempo_work_bytes(cfg) == 0
    arwen_plus.activate()
    assert "WOOF_FWD_SPEED_ALL" not in os.environ
    assert regional_speed.switches_set() == {}


def test_a_part_alone_turns_nothing_on(monkeypatch):
    for part in arwen_plus.PARTS:
        monkeypatch.setenv(part, "1")
    assert not any(arwen_plus.on(part) for part in arwen_plus.PARTS)


def test_a_word_that_is_not_on_or_off_is_refused(monkeypatch):
    monkeypatch.setenv(arwen_plus.ENV, "maybe")
    with pytest.raises(ValueError, match="ARWEN_PLUS takes 1 or 0"):
        arwen_plus.requested()


_OFF_PROBE = r"""
import hashlib, json, os, sys
os.environ["GPUWM_NUMERICS"] = "fast"
for name in [n for n in os.environ if n.startswith("ARWEN_PLUS")]:
    del os.environ[name]
import cupy as cp
from woof.core import hail, kernels, mynn_pbl_gpu, regional_speed, rrtmg_lw, ruc_tier
seen = {}
# MYNN: the fast-libm text and the defines of the gsd_41 kernels.
text = kernels.module_source("mynn_pbl")
seen["mynn_fast_text"] = hashlib.sha256(regional_speed.rewrite_mynn_pbl_fast_libm(text).encode()).hexdigest()
captured = []
mynn_pbl_gpu.get_kernel_int_defines = lambda unit, func, defines, shape=(): captured.append(defines)
mynn_pbl_gpu.get_kernel = lambda unit, func, shape=(): captured.append(())
regional_speed.fast_libm_enabled = lambda mode=None: True
for func in ("mynn_turbulence_columns", "mynn_dmp_mf_columns", "mynn_tendencies_columns"):
    mynn_pbl_gpu.mynn_pbl_kernel(func, "gsd_41")
seen["mynn_defines"] = sorted({name for defines in captured for name, _ in defines})
# The longwave's text goes through untouched (the same object).
seen["longwave_same_object"] = rrtmg_lw._float_math(text) is text
# HAILCAST takes the loader's kernels.
asked = []
kernels.get_kernel = lambda unit, name, shape=(): asked.append(unit) or (lambda *a, **k: None)
hail._kernel("hail_prepare")
seen["hail_units"] = asked
# RUC's fused land unit: the base's options and key.
made = []
class Module:
    def __init__(self, code, options, name_expressions=None):
        made.append(list(options))
    def get_function(self, name):
        return name
    def compile(self):
        pass
cp.RawModule = Module
cp.cuda.Device = lambda *a: type("Card", (), {"id": 0})()
for owner in (ruc_tier, kernels):
    owner._compile_observed = lambda module, key: made.append(key)
    owner.record_module = lambda key, **kw: None
ruc_tier.ruc_fused_source = lambda *a, **k: "source"
ruc_tier.ruc_fused_kernel("ruc_fused_land", 9)
seen["ruc"] = made
seen["family_loaded"] = sorted(n for n in sys.modules if n.startswith("woof.core.arwen_plus_"))
print(json.dumps(seen))
"""


def test_the_switch_off_composes_and_compiles_every_edited_kernel_as_the_base_does():
    """In a fresh process with nothing set: no define, option, key or text of WOOF-ArWen+'s, and none of its modules
    loaded.  (A run's own bytes against the base's: docs/arwen-plus.md.)"""
    import json
    from conftest import CUPY_INSTALLED
    if not CUPY_INSTALLED:
        pytest.skip("no CuPy in this install")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ARWEN_PLUS", "GPUWM_", "WOOF_"))}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), env.get("PYTHONPATH", "")])
    out = subprocess.run([sys.executable, "-c", _OFF_PROBE], env=env, capture_output=True, text=True,
                         timeout=300, cwd=REPO)
    assert out.returncode == 0, out.stderr[-3000:]
    seen = json.loads(out.stdout.strip().splitlines()[-1])
    assert not any("ARWEN" in name for name in seen["mynn_defines"]), seen["mynn_defines"]
    assert seen["longwave_same_object"]
    assert seen["hail_units"] == ["hail"]
    assert seen["ruc"][0] == ["-std=c++17"] and not str(seen["ruc"][1]).endswith(":arwen_plus")
    assert seen["family_loaded"] == []


def test_the_switch_off_leaves_the_mynn_fast_text_as_it_was(monkeypatch):
    """The same text with the switch unset and with the switch on but its boundary-layer part off."""
    from woof.core.kernels import module_source
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, "0")      # the ordinary text, before the fast rewrite
    text = module_source("mynn_pbl")
    off = regional_speed.rewrite_mynn_pbl_fast_libm(text)
    monkeypatch.setenv(arwen_plus.ENV, "1")
    monkeypatch.setenv("ARWEN_PLUS_MYNN", "0")
    assert regional_speed.rewrite_mynn_pbl_fast_libm(text) == off
    assert "ARWEN_PLUS" not in off


def test_the_fused_kernels_are_not_in_the_engines_kernel_folder():
    """woof/core/kernels/ is the sealed loader's folder; its census and first-run images name its units."""
    kernels = REPO / "woof" / "core" / "kernels"
    assert not [p.name for p in kernels.rglob("*") if "arwen" in p.name.lower()]


# --- refused by name, at the door ----------------------------------------------------------------------------

def test_the_measured_shape_runs(tmp_path, monkeypatch):
    monkeypatch.setenv(arwen_plus.ENV, "1")
    exp = _experiment(tmp_path)
    assert arwen_plus.unsupported(exp) == []
    arwen_plus.validate_experiment(exp)


def _with(exp, **change):
    """``exp`` with its domain's values changed as given, without the loader's own checks (a configuration the
    loader refuses never reaches this door)."""
    import copy
    from dataclasses import replace
    run = copy.copy(exp.domains[0].run)
    for key, value in change.items():
        object.__setattr__(run, key, value)
    return replace(exp, domains=(replace(exp.domains[0], run=run),))


DYNAMICS = set(arwen_plus.DYNAMICS)


@pytest.mark.parametrize("change, lost", [
    ({"mp_physics": 8}, {"ARWEN_PLUS_TEMPO"}),
    ({"bl_pbl_physics": 1, "sf_sfclay_physics": 1}, {"ARWEN_PLUS_MYNN"}),
    ({"bl_pbl_physics": 0}, {"ARWEN_PLUS_MYNN", "ARWEN_PLUS_MIXING"}),
    ({"bl_mynn_version": "wrf_461"}, {"ARWEN_PLUS_MYNN"}),
    ({"bl_mynn_tkeadvect": True}, {"ARWEN_PLUS_MYNN"}),
    ({"sf_surface_physics": 2}, {"ARWEN_PLUS_LAND"}),
    ({"ra_rrtmg_variant": "rte-rrtmgp"}, {"ARWEN_PLUS_RADIATION"}),
    ({"km_opt": 2}, {"ARWEN_PLUS_MIXING"}),
    ({"h_mom_adv_order": 3}, {"ARWEN_PLUS_ADVECTION"}),
    ({"h_sca_adv_order": 3}, {"ARWEN_PLUS_ADVECTION", "ARWEN_PLUS_RK3_SLOW", "ARWEN_PLUS_SCALARS"}),
    ({"moist_adv_opt": 2}, {"ARWEN_PLUS_SCALARS"}),
    ({"cu_physics": 1}, set()),
    ({"tempo_version": "v3.0.3"}, {"ARWEN_PLUS_TEMPO"}),
    ({"tempo_precision": "mixed"}, {"ARWEN_PLUS_TEMPO"}),
])
def test_a_domain_takes_the_parts_its_configuration_allows(change, lost, tmp_path, monkeypatch, capsys):
    exp = _with(_experiment(tmp_path), **change)
    monkeypatch.setenv(arwen_plus.ENV, "1")
    assert arwen_plus.unsupported(exp) == []
    arwen_plus.validate_experiment(exp)
    run = exp.domains[0].run
    assert {part for part in arwen_plus.PARTS if not arwen_plus.on(part, run)} == lost
    assert "WOOF-ArWen+ on d01, 1 km: " in capsys.readouterr().err


@pytest.mark.parametrize("change, named", [
    ({"use_theta_m": 1}, "use_theta_m = 1"),
    ({"chem_sets": "smoke"}, "chem_sets = 'smoke'"),
    ({"dfi_opt": 3}, "dfi_opt"),
    ({"specified": False}, "boundaries other than specified or nested ones"),
])
def test_a_run_no_part_holds_is_refused_by_name_and_only_when_asked_for(change, named, tmp_path, monkeypatch, capsys):
    exp = _with(_experiment(tmp_path), **change)
    monkeypatch.setenv(arwen_plus.ENV, "1")
    with pytest.raises(ValueError, match="ARWEN_PLUS=1 does not run this forecast") as err:
        arwen_plus.validate_experiment(exp)
    assert named in str(err.value)
    monkeypatch.delenv(arwen_plus.ENV)
    with arwen_plus.environment_scope():
        arwen_plus.validate_experiment(exp)
        assert not arwen_plus.requested()
    assert named in capsys.readouterr().err


def test_each_nest_takes_its_own_parts_and_says_so(tmp_path, monkeypatch, capsys):
    from dataclasses import replace
    exp = _experiment(tmp_path, text=CASE + NEST)
    monkeypatch.setenv(arwen_plus.ENV, "1")
    root = _with(exp, bl_pbl_physics=1, sf_surface_physics=2, mp_physics=10, cu_physics=1).domains[0]
    exp = replace(exp, domains=(root, exp.domains[1]))
    arwen_plus.validate_experiment(exp)
    said = [line for line in capsys.readouterr().err.splitlines() if "WOOF-ArWen+ on d0" in line]
    assert len(said) == 2
    for words in ("d01, 1 km: advection, mixing, slow tendencies, acoustic step", "microphysics (mp_physics = 10)",
                  "cumulus (cu_physics = 1)", "boundary layer (bl_pbl_physics = 1)", "land (sf_surface_physics = 2)"):
        assert words in said[0], (words, said[0])
    assert "TEMPO, MYNN, longwave, RUC land" in said[1] and "ordinary" not in said[1]
    d01, d02 = (dc.run for dc in exp.domains)
    assert all(arwen_plus.on(part, run) for part in arwen_plus.DYNAMICS for run in (d01, d02))
    assert not arwen_plus.on("ARWEN_PLUS_LAND", d01) and arwen_plus.on("ARWEN_PLUS_LAND", d02)
    assert arwen_plus.default_record()["domains"] == [line.split("note: ")[1].split(" (docs")[0] for line in said]


def test_the_boundary_layers_shared_work_planes_are_one_form_for_the_run(tmp_path, monkeypatch):
    """The fused MYNN's plumes hold one word of shared scratch; a nest running the ordinary plumes on it would write
    past it."""
    from dataclasses import replace
    exp = _experiment(tmp_path, text=CASE + NEST)
    monkeypatch.setenv(arwen_plus.ENV, "1")
    root = _with(exp, bl_mynn_tkeadvect=True).domains[0]
    exp = replace(exp, domains=(root, exp.domains[1]))
    arwen_plus.validate_experiment(exp)
    assert not arwen_plus.on("ARWEN_PLUS_MYNN") and not arwen_plus.on("ARWEN_PLUS_MYNN", exp.domains[1].run)
    arwen_plus.validate_experiment(_experiment(tmp_path))
    assert arwen_plus.on("ARWEN_PLUS_MYNN")


def test_a_tree_is_priced_before_it_runs(tmp_path, monkeypatch):
    """Every work plane of a tree has a lifetime row (binary32 Thompson's had none: KeyError in the estimate)."""
    from woof.core import preflight
    monkeypatch.setenv(arwen_plus.ENV, "1")
    monkeypatch.setenv("WOOF_THOMPSON_F32", "1")
    text = (CASE + NEST).replace("mp_physics = 900\ntempo_version = \"v3.2.5\"", "mp_physics = 28")
    exp = _experiment(tmp_path, text=text, thompson_cloud_surface_booking=True)
    shapes = preflight.shared_scratch_arena_shapes(exp.domains)
    assert {"mp_cloud_before_fast", "arwen_plus_fix_ru", "arwen_plus_phiw"} <= set(shapes)
    assert not any(slot.startswith("arwen_plus_pblmix_") for slot in shapes)


def test_several_cards_and_tiles_take_it(tmp_path):
    """Each slab and tile steps a window with a whole step's halo (tests/test_arwen_plus_windows_gpu.py)."""
    import copy
    one = _experiment(tmp_path)
    for table in ("devices", "tiles"):
        changed = copy.copy(one)
        object.__setattr__(changed, table, SimpleNamespace(enabled=True))
        assert arwen_plus.unsupported(changed) == []


def test_go_refuses_before_anything_is_fetched(tmp_path, monkeypatch):
    """At go's door, for every source's chain (an HRRR start does not plan through plan_from_config)."""
    from woof import go_cli
    from woof.cli import build_parser
    path = tmp_path / "moist_theta.toml"
    path.write_text(CASE.replace("[shared]\n", "[shared]\nuse_theta_m = 1\n") + f'''
[fetch]
source = "hrrr"
cycle = "2026-05-26T16"
hours = 2
out = "{(tmp_path / 'inputs').as_posix()}"
''', encoding="utf-8")
    with pytest.raises(go_cli.GoRefusal, match="ARWEN_PLUS=1 does not run this forecast: use_theta_m = 1"):
        monkeypatch.setenv(arwen_plus.ENV, "1")
        go_cli._refuse_arwen_plus(SimpleNamespace(config=path), None)
    monkeypatch.delenv(arwen_plus.ENV)
    # go's own body, as main() reaches it once the card check has passed.
    args = build_parser(go_only=True).parse_args(["go", str(path), "--arwen-plus", "--outdir",
                                                  str(tmp_path / "run")])
    with arwen_plus.environment_scope():
        arwen_plus.take_argument(args)
        with pytest.raises(go_cli.GoRefusal, match="ARWEN_PLUS=1 does not run this forecast: use_theta_m = 1"):
            go_cli.go_main(args)
    assert not (tmp_path / "run").exists() and not (tmp_path / "inputs").exists()
    assert arwen_plus.ENV not in os.environ, "the option is the one command's"


def test_strict_numerics_refuses_it_by_name(monkeypatch):
    assert regional_speed.refused_under_strict({"ARWEN_PLUS": "1"}) == ["ARWEN_PLUS=1"]
    assert regional_speed.refused_under_strict({"ARWEN_PLUS_MYNN": "1"}) == ["ARWEN_PLUS_MYNN=1"]
    with pytest.raises(ValueError, match="ARWEN_PLUS=1 is refused under strict numerics"):
        regional_speed.door({"ARWEN_PLUS": "1", "GPUWM_NUMERICS": "strict"})


@pytest.mark.parametrize("other", sorted(arwen_plus.CONFLICTS))
def test_a_switch_that_replaces_the_same_kernels_is_refused_by_name(other):
    with pytest.raises(ValueError, match=f"ARWEN_PLUS=1 does not run with {other}=1"):
        arwen_plus.refuse_conflicts({"ARWEN_PLUS": "1", other: "1"})
    arwen_plus.refuse_conflicts({other: "1"})


@pytest.fixture
def member_session():
    from woof.ensemble import runtime_context
    token = runtime_context._SESSION.set(object())
    yield
    runtime_context._SESSION.reset(token)


def test_an_ensembles_members_take_one_decision_between_them(tmp_path, monkeypatch, capsys, member_session):
    """THE BREAKAGE THIS PREVENTS: members run in threads of one process and the switch is the process's.  A member
    whose configuration the parts do not hold would turn them off in the middle of another member's step."""
    held, moist = _experiment(tmp_path), _with(_experiment(tmp_path), use_theta_m=1)

    @arwen_plus.hosts_members
    def run(experiments, packed=False):
        arwen_plus.settle_members(experiments, packed=packed)
        decided = os.environ.get(arwen_plus.ENV)
        for exp in experiments:
            arwen_plus.validate_experiment(exp)
            with arwen_plus.priced_for(exp):
                assert os.environ.get(arwen_plus.ENV) == decided
            assert os.environ.get(arwen_plus.ENV) == decided
        return decided

    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda *a: True)
    monkeypatch.setattr(arwen_plus, "_SAID", set())
    assert run([held, held]) == arwen_plus.DEFAULT_WORD
    assert "WOOF-ArWen+ on d01" in capsys.readouterr().err
    assert run([held, moist]) is None
    assert "use_theta_m = 1" in capsys.readouterr().err
    assert run([held, held], packed=True) is None
    assert "share packed launches" in capsys.readouterr().err
    assert arwen_plus.ENV not in os.environ and not arwen_plus._MEMBERS, "the decision ends with the ensemble"
    monkeypatch.setenv(arwen_plus.ENV, "1")
    assert run([held, held]) == "1"
    with pytest.raises(ValueError, match="does not run this ensemble: use_theta_m = 1"):
        run([held, moist])


def test_one_members_boundary_layer_form_turns_the_part_off_for_all(tmp_path, monkeypatch, member_session):
    held, other = _experiment(tmp_path), _with(_experiment(tmp_path), bl_mynn_tkeadvect=True)
    monkeypatch.setenv(arwen_plus.ENV, "1")

    @arwen_plus.hosts_members
    def run():
        arwen_plus.settle_members([held, other], packed=False)
        arwen_plus.validate_experiment(held)
        return arwen_plus.on("ARWEN_PLUS_MYNN"), arwen_plus.on("ARWEN_PLUS_LAND")

    assert run() == (False, True)
    assert arwen_plus.on("ARWEN_PLUS_MYNN")


def test_the_packed_step_is_not_taken_with_it():
    from woof.ensemble import prepared_batch
    import inspect
    assert "arwen_plus.requested()" in inspect.getsource(prepared_batch.native_prepared_eligibility)


def test_the_adjoint_is_refused(tmp_path, monkeypatch):
    exp = _experiment(tmp_path)
    monkeypatch.setenv(arwen_plus.ENV, "1")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    with pytest.raises(ValueError, match="has no adjoint"):
        arwen_plus.validate_experiment(exp)
    assert not arwen_plus.on("ARWEN_PLUS_MYNN"), "a taped launch takes the ordinary kernels"


# --- the option, the record and the page ------------------------------------------------------------------------

def test_the_option_is_on_each_forecast_command():
    import argparse
    from woof.cli import build_parser
    parser = build_parser()
    sub = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    for command in ("go", "run", "sim"):
        assert arwen_plus.OPTION in sub.choices[command]._option_string_actions, command
    args = parser.parse_args(["go", "case.toml", "--arwen-plus"])
    with arwen_plus.environment_scope():
        arwen_plus.take_argument(args)
        assert arwen_plus.requested()
        arwen_plus.activate()
        assert os.environ["WOOF_FWD_SPEED_ALL"] == "1"
    assert not arwen_plus.requested() and "WOOF_FWD_SPEED_ALL" not in os.environ


def test_go_hands_the_option_to_the_forecast_and_the_forecast_reads_it(monkeypatch):
    from woof import go_cli
    from woof.prepared_single_domain_forecast import build_parser
    assert go_cli._arwen_plus_flags() == []
    monkeypatch.setenv(arwen_plus.ENV, "1")
    assert go_cli._arwen_plus_flags() == ["--arwen-plus"]
    assert any("--arwen-plus" in action.option_strings for action in build_parser()._actions)


def test_a_run_with_it_on_says_so_in_its_history(monkeypatch):
    monkeypatch.setenv(arwen_plus.ENV, "1")
    monkeypatch.setenv("ARWEN_PLUS_TEMPO", "0")
    assert regional_speed.switches_set() == {"ARWEN_PLUS": "1", "ARWEN_PLUS_TEMPO": "0"}
    assert arwen_plus.plan_words() == ["ARWEN_PLUS=1", "ARWEN_PLUS_TEMPO=0"]


def test_the_page_names_every_part_and_what_is_refused():
    page = (REPO / "docs" / "arwen-plus.md").read_text(encoding="utf-8")
    for name in (arwen_plus.ENV, arwen_plus.OPTION, *arwen_plus.PARTS, *arwen_plus.CONFLICTS):
        assert f"`{name}" in page, name
    for word in ("nest", "[tiles]", "[devices]", "strict", "ensemble"):
        assert word in page, word
