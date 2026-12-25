"""Thompson melts by the vapour density of the air, and a thin fog keeps its water (woof.correct_mode WB14, WB15).

THE BREAKAGE THIS PREVENTS (3.0.20): WRF weighs the heat a melting flake's vapour takes by the difference of two mixing ratios
where a vapour density belongs, so at 3 C and 500 hPa ice stayed dry in air 0.63 times as dry as the balance allows and at
1000 hPa it melted in air 1.25 times as dry.  And cloud water falls in one pass: in one step of 300 s two 10 m layers of fog
made 0.001 mm of water out of 0.029.  Every form of Thompson a plain run compiles is asked, through its own driver."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from test_thompson_real_column_host_parity import _run_tool

ROOT = Path(__file__).resolve().parents[1]
FORMS = ("mp8", "mp8 wrf_44", "mp28", "mp28 wrf_39", "mp29", "mp38")


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return _run_tool(tmp_path_factory.mktemp("melt_fog"), "melt_fog_check.py")


def _row(result, form):
    if result[form]["now"] is None:
        pytest.skip(f"the tables of {form} are not on this machine")
    return result[form]


@pytest.mark.parametrize("form", FORMS)
def test_ice_begins_to_melt_where_the_heat_balances(result, form):
    row = _row(result, form)
    assert all(ratio == pytest.approx(1.0, abs=0.012) for ratio in row["now"]["melt"].values()), row["now"]
    was = row["before"]["melt"]                      # the fault, still there with the repair's words undone
    for species in ("qs", "qg"):
        assert was[f"{species} 1000 hPa"] > 1.2 and was[f"{species} 500 hPa"] < 0.7, was


@pytest.mark.parametrize("form", FORMS)
def test_a_thin_fog_makes_no_water_in_a_long_step(result, form):
    row = _row(result, form)
    now, was = row["now"]["fog"], row["before"]["fog"]
    assert now["fog_mm"] > 5e-4 and abs(now["made"]) < 2e-6, now
    assert was["made"] > 0.02 * was["fog_mm"], was


def _process(code, **env):
    keep = {k: v for k, v in os.environ.items() if not k.startswith(("GPUWM_NUMERICS", "GPUWM_WRF_EXACT", "WOOF_FAST_DEFAULTS",
                                                                     "WOOF_THOMPSON_CLOSED", "GPUWM_FWD_SPEED"))}
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**keep, **env}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.splitlines()[-1])


TEXTS = r'''
import json, re
from woof.core import kernels as K, thompson_closed as C
from woof.core.kernels import module_source
said = {n: module_source(n) for n in ("thompson", "thompson_aerosol_warm", "thompson_aerosol_sed", "rcon", "thompson_column")}
print(json.dumps({n: [len(re.findall(r"// as vapour density|(?m)^#define \w+_MELTS_BY_VAPOUR_DENSITY 1$", t)),
                      len(re.findall(r"// at most what the layer holds|(?m)^#define \w+_CLOUD_FALL_HELD 1$", t))] for n, t in said.items()}))
'''.replace(r"(?m)^", r"(?<=\n)").replace("_DENSITY 1$", r"_DENSITY 1\n").replace("_HELD 1$", r"_HELD 1\n").replace(
    'said = {n: module_source(n)', 'said = {n: "\\n" + module_source(n)')


def test_a_plain_run_compiles_the_repair_and_a_strict_one_wrfs_words():
    plain = _process(TEXTS, GPUWM_NUMERICS="fast", WOOF_FAST_DEFAULTS="1")
    assert plain == {"thompson": [3, 3], "thompson_aerosol_warm": [3, 0], "thompson_aerosol_sed": [1, 4], "rcon": [1, 1],
                     "thompson_column": [1, 1]}, plain
    strict = _process(TEXTS, GPUWM_WRF_EXACT="1", WOOF_FAST_DEFAULTS="1")
    assert not any(sum(counts) for counts in strict.values()), strict


def test_strict_files_hold_wrfs_statements():
    """The repairs are diffs and defines beside WRF's text: the ordinary files, and the two only a strict run compiles, keep it."""
    kernels = ROOT / "woof/core/kernels"
    for name in ("thompson.cu", "thompson_classic.cu", "thompson_fork.cu", "thompson_aerosol_warm.cu",
                 "thompson_aerosol_sed.cu", "thompson_aerosol_common.cuh"):
        text = (kernels / name).read_text(encoding="utf-8")
        assert "// as vapour density" not in text and "// at most what the layer holds" not in text, name


RECEIPT = r'''
import json
from woof import correct_mode as M
from woof.config import RunConfig
base = dict(nx=8, ny=8, nz=49, dx=3000., dy=3000., ztop=20000., dt=12., run_seconds=120., moist=True, sf_sfclay_physics=1)
out = {}
for name, more in dict(mp8=dict(mp_physics=8), mp28=dict(mp_physics=28), rcon=dict(mp_physics=29), wsm6=dict(mp_physics=6),
                       mynn480=dict(mp_physics=6, bl_pbl_physics=5, bl_mynn_version="wrf_480"),
                       mynn461=dict(mp_physics=6, bl_pbl_physics=5)).items():
    block = M.run_receipt({1: RunConfig(**base, **more)})["domains"]["1"]
    out[name] = [f for f in block["in_effect"]["findings"] if f in ("WB14", "WB15", "MY7", "MY8")]
aerosol = dict(bl_pbl_physics=5, bl_mynn_version="wrf_480", bl_mynn_mixaerosols=1)
out["mixed"] = M.text_corrections(aerosol)
print(json.dumps(out))
'''


@pytest.mark.parametrize("env,thompson,others", [
    (dict(GPUWM_NUMERICS="fast", WOOF_FAST_DEFAULTS="1"), True, True),
    (dict(GPUWM_NUMERICS="fast", WOOF_FAST_DEFAULTS="1", WOOF_THOMPSON_CLOSED="0"), False, True),
    (dict(GPUWM_WRF_EXACT="1", WOOF_FAST_DEFAULTS="1"), False, False)])
def test_the_run_receipt_names_the_repairs_that_reached_the_run(env, thompson, others):
    got = _process(RECEIPT, **env)
    both = ["WB14", "WB15"]
    assert got == {"mp8": both * thompson, "mp28": both * thompson, "rcon": both * others, "wsm6": [],
                   "mynn480": ["MY7"] * others, "mynn461": [], "mixed": ["MY7", "MY8"] * others}, got


def test_a_repair_without_a_key_is_not_skipped_by_name():
    from woof import correct_mode
    with pytest.raises(ValueError, match="WB14.*WOOF_THOMPSON_CLOSED=0"):
        correct_mode.resolve("correct" if not correct_mode.STRICT else "exact", ["WB14"])
    assert not {c.finding for c, *_ in correct_mode.TEXT_CORRECTIONS} & set(correct_mode.CORRECTIONS_BY_FINDING)


def test_the_generators_write_these_statements():
    """The two generated columns were given the repair by the generators' own function: made again, they come out as committed."""
    sys.path.insert(0, str(ROOT))
    from tools.rcon_wrf471_oracle import translate as rcon
    for made, melt, held in (("rcon_generated.cuh", rcon.MELT, rcon.HELD),
                             ("thompson_column_generated.cuh", rcon.t.MELT_44, rcon.t.HELD_44)):
        text = (ROOT / "woof/core/kernels" / made).read_text(encoding="utf-8")
        assert text.count(f"#ifdef {melt}\n") == 1 and text.count(f"#ifdef {held}\n") == (3 if made.startswith("rcon") else 2)
        plain = []
        skip = keep = False
        for line in text.splitlines(keepends=True):       # WRF's side of each repair
            if line in (f"#ifdef {melt}\n", f"#ifdef {held}\n"):
                skip = True
            elif skip and line == "#else\n":
                skip, keep = False, True
            elif (skip or keep) and line == "#endif\n":
                skip = keep = False
            elif not skip:
                plain.append(line)
        plain = "".join(plain)
        again = (rcon.melt_and_cloud_fall(plain) if made.startswith("rcon") else
                 rcon.t.melt_and_cloud_fall(plain, 1837, {3348: "vtck", 3350: "vtnck"}, (melt, held)))
        assert hashlib.sha256(again.encode()).hexdigest() == hashlib.sha256(text.encode()).hexdigest(), made
