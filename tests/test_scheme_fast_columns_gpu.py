"""Schemes whose fast form is chosen by the numerics mode or by a switch of their own, against the form it replaces, on
the built columns of tests/fast_form_columns.py through the forecast's driver.

THE BREAKAGE THIS PREVENTS (3.0.20): a second copy of a scheme that leaves part of it out.  Strict numerics runs the form
that was held to native WRF; a plain forecast runs the other.  Each form runs in a process of its own, as in a forecast."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from fast_form_columns import _reduced, corrections, faults
from test_suite_physics_fast_columns_gpu import SIZE, floors, others, suites

pytestmark = [requires_gpu, pytest.mark.gpu]

HERE = Path(__file__).resolve().parent
STRICT = {"GPUWM_NUMERICS": "strict", "WOOF_FAST_DEFAULTS": "0", "ARWEN_PLUS": "0", **corrections("0")}
PLAIN = {"GPUWM_NUMERICS": "fast", "WOOF_FAST_DEFAULTS": "1", "ARWEN_PLUS": "1", **corrections("0")}
#: WRF word for word: the process that also takes the exact units the default leaves aside (kernels._DEFAULT_SOURCE_MODULES).
EXACT = {**STRICT, "GPUWM_WRF_EXACT": "1", "DECLARED": json.dumps({
    # the bound on YSU's explicit entrainment (woof.ysu_generations, declared_corrections), which only this process lacks
    "ysu_480": [["#ifndef GPUWM_WRF_EXACT", "#if 1"]]})}
#: Both forms stand under one sun: a run that is not strict takes the almanac's, 1361 W/m2 for WRF's 1370, by choice.
ONE_SUN = {"solar_generation": "wrf_480"}
#: WRF's four-byte ends of CAM's water vapour table give humidity from 120 % up the entry for 100 %; a plain run takes the last
#: entry (cam3_fast._last_table_cell).  The strict text gets the same weights here, and the rest must be rounding.
CAM_ENDS = {"cam3_emissivity": [[f"w{axis} = dvar - cam_floor__(&dvar);", f"w{axis} = dvar - (i{axis} - 1);"]
                                for axis in ("tp", "te", "rh", "u", "uc")]}
#: Our sea ice model is off: open water at 271.35 K freezes or not by the last bit of that number, so its 32- and 64-bit
#: words part whatever scheme is judged here.  The engine keeps its 64-bit words (tests of woof.fp32 hold that).
YSU = {"bl_pbl_physics": 1, "sf_sfclay_physics": 91, "sf_surface_physics": 2, "mp_physics": 6, "seaice_prognostic": False}
#: CAM's radiation and QNSE hold 17 to 20 kB of stack a thread: 5 to 7 GB of a card with many threads, whatever the domain.
CASES = {
    "CAM radiation": ({**YSU, "ra_lw_physics": 3, "ra_sw_physics": 3, "with_radiation": True},
                      {**STRICT, "DECLARED_UNITS": json.dumps(CAM_ENDS)}, PLAIN),
    "GSFC shortwave": ({**YSU, "ra_lw_physics": 1, "ra_sw_physics": 2, "with_radiation": True}, STRICT, PLAIN),
    "GBM boundary layer": ({**YSU, "bl_pbl_physics": 12}, STRICT, PLAIN),
    "QNSE": ({**YSU, "bl_pbl_physics": 4, "sf_sfclay_physics": 4}, STRICT, PLAIN),
    "New Tiedtke": ({**YSU, "cu_physics": 16}, STRICT, PLAIN),
    "FARMS": ({**YSU, "ra_lw_physics": 4, "ra_sw_physics": 4, "swint_opt": 2, "with_radiation": True}, STRICT, PLAIN),
    "KIAPS SAS": ({**YSU, "cu_physics": 14}, STRICT, PLAIN),
    # WOOF_BINARY32=0: a plain run narrows the ordinary column by itself, and the two would be judged against each other
    "GFS SAS in binary32": ({**YSU, "cu_physics": 94}, {**PLAIN, "WOOF_BINARY32": "0", "WOOF_SAS_FAST_FLOAT": "0"},
                            {**PLAIN, "WOOF_SAS_FAST_FLOAT": "1"}),
    "TKE-EDMF in binary32": ({**YSU, "bl_pbl_physics": 901}, {**PLAIN, "WOOF_BINARY32": "0", "WOOF_SATMEDMF_FAST_FLOAT": "0"},
                             {**PLAIN, "WOOF_SATMEDMF_FAST_FLOAT": "1"}),
}
#: Schemes no ready-made suite has, that compile another text in a plain run than in a strict one.
#: KF-CuP (cumulus 10) is not judged: these columns are warmer than its 250 by 220 table and it refuses them in every mode.
MORE = {"cumulus 3": {"cu_physics": 3}, "cumulus 11": {"cu_physics": 11},
        "Deng": {"shcu_physics": 5, "bl_pbl_physics": 2, "sf_sfclay_physics": 2, "icloud_bl": 0},          # it asks for these
        "slab": {"sf_surface_physics": 1, "num_soil_layers": 5}, "Dudhia and RRTM": {"ra_lw_physics": 1, "ra_sw_physics": 1, "with_radiation": True},
        "Fu-Liou-Gu": {"ra_lw_physics": 7, "ra_sw_physics": 7, "with_radiation": True},
        "GFDL radiation": {"ra_lw_physics": 99, "ra_sw_physics": 99, "with_radiation": True},
        "Goddard radiation": {"ra_lw_physics": 5, "ra_sw_physics": 5, "with_radiation": True},
        "BouLac": {"bl_pbl_physics": 8}, "k-epsilon": {"bl_pbl_physics": 17, "sf_sfclay_physics": 1}, "UW": {"bl_pbl_physics": 9, "sf_sfclay_physics": 1},
        "GFS boundary layer": {"bl_pbl_physics": 3, "sf_sfclay_physics": 3}, "QNSE": {"bl_pbl_physics": 4, "sf_sfclay_physics": 4},
        "cumulus 7": {"cu_physics": 7, "bl_pbl_physics": 9, "sf_sfclay_physics": 1}}
_CHILD = """
import json, os, sys
sys.path[:0] = [sys.argv[1] + "/tests", sys.argv[1]]
if os.environ.get("WOOF_BRANCHES_ROOT"):
    import fast_form_branches                 # counts the branches of this process's kernels
from woof.core import kernels
asked, compose = set(), kernels.module_source
declared = json.loads(os.environ.get("DECLARED", "{}"))
def module_source(name, **how):
    asked.add(name)
    text = compose(name, **how)
    for old, new in declared.get(name, ()):
        assert text.count(old) == 1, (name, old)
        text = text.replace(old, new)
    return text
kernels.module_source = module_source
units, whole = json.loads(os.environ.get("DECLARED_UNITS", "{}")), kernels._unit_text
def unit_text(name, *args, **how):
    text = whole(name, *args, **how)
    for old, new in units.get(name, ()):
        assert old in text, (name, old)
        text = text.replace(old, new)
    return text
kernels._unit_text = unit_text
import numpy as np
from fast_form_columns import one_text
from test_suite_physics_fast_columns_gpu import run
one_text()
np.savez(sys.argv[4], **run(json.loads(sys.argv[2]), json.loads(sys.argv[3])))
if os.environ.get("FAST_FORM_UNITS"):
    open(os.environ["FAST_FORM_UNITS"], "a").write(json.dumps([sys.argv[2], sorted(asked)]) + "\\n")
"""


def process(tmp_path, options, switches, seed=None):
    """The suites' driver run of ``options`` in a process that knows no other form."""
    out = tmp_path / f"{len(list(tmp_path.iterdir()))}.npz"
    env = {k: v for k, v in os.environ.items() if not k.startswith("ARWEN_PLUS")}
    done = subprocess.run([sys.executable, "-c", _CHILD, str(HERE.parent), json.dumps({**ONE_SUN, **options}), json.dumps(seed), str(out)],
                          env={**env, "WOOF_COLLECT_SUITES": "0", **switches}, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stderr[-1500:]
    return dict(np.load(out))


#: Forms further from the one they replace than a nudge explains.  No default run and no named suite takes one of them.  By field:
#: the largest root mean square the difference may have, half as much again as was measured (NVRTC 13.4, compute capability 12.0).
APART = {
    "CAM radiation": ("asked for (ra_lw_physics = ra_sw_physics = 3): the strict form works in binary64, the plain one in binary32: "
                      "0.004 of 600 W/m2 of sunlight at the ground, 0.0002 of longwave",
                      {"glw": 0.0003, "swdown": 0.006, "rate rtheta": 0.015}),
    "GFS SAS in binary32": ("asked for (gfs_sas_precision = 'single'): the default runs the binary64 column",
                            {"rate rtheta": 0.15, "rate rqv": 8.3e-5, "hfx": 0.0045}),
    "TKE-EDMF in binary32": ("asked for (satmedmf_precision = 'single'): 0.005 K a day low; the default runs the binary64 column",
                             {"rate rtheta": 0.2, "rate rqv": 7.7e-6}),
}


def apart_as_stated(why, most, ordinary, fast, said):
    """A difference whose cause is known: no failure as long as it is no larger than it was when it was traced."""
    for name, limit in most.items():
        a, b = ordinary[name].astype(np.float64), fast[name].astype(np.float64)
        both = np.isfinite(a) & np.isfinite(b)
        apart = _reduced(np.where(both, b - a, 0.0), both)[2]
        assert apart <= limit, f"{name}: {apart:.3g} apart, {limit:.3g} allowed"
    pytest.xfail(f"{why}: " + "; ".join(said))


@pytest.mark.parametrize("case", CASES)
def test_the_plain_form_is_the_form_it_replaces(tmp_path, case):
    options, before, after = CASES[case]
    ordinary, nudged = process(tmp_path, options, before), process(tmp_path, options, before, seed=11)
    fast = process(tmp_path, options, after)
    assert any((fast[name] != ordinary[name]).any() for name in ordinary if name in fast), "both runs were one form"
    said = faults(ordinary, fast, nudged)
    if said and case in APART:
        apart_as_stated(*APART[case], ordinary, fast, said)
    assert not said, f"{len(said)} fields: " + "; ".join(said)


WHOLE = {**suites(), **others(), **{name: {**YSU, **options} for name, options in MORE.items()}}


#: Where the exact process is another scheme by declaration, so a plain run cannot be held against it.
EXACT_BY_DECLARATION = {
    "wsm6-ysu-mm5-noah-osas-rrtmg-legacy-v1": "old SAS draws its random cloud top by column and step, WRF once a call (cu_osas.cu): 38 K a day apart",
    "wsm6-ysu-mm5-ssib-rrtm-dudhia-v1": "WRF's SSiB gives a negative friction velocity where a forest stands above the lowest "
                                        "level, and the run stops (ssib.FIX_CANOPY_LEVEL)",
    **dict.fromkeys(("slab", "Pleim-Xiu", "tempo-mynn-mynn-ruc-rte-rrtmgp-v1", "morrison-mp10-ysu-mm5-slab-kf-rte-rrtmgp-v1"),
                    "RTE+RRTMGP keeps the upstream 32-bit solver, whose thick clouds absorb sunlight they cannot absorb "
                    "(rrtmgp_rte_default.cu, rte_sw_pifm): 2.5 W/m2 less at the ground on average, 0.002 in clear sky")}
#: Where the exact process is apart by more than a nudge explains: the cause, and how far (rms) it may be.
EXACT_APART = {
    "Fu-Liou-Gu": ("outside the exact process the scheme takes the card's own exp, log and pow and fused operators "
                   "(kernels._flg_fast_math_aliases): on the same inputs 0.004 W/m2 of 375 on average", {"swdown": 0.012}),
    "k-epsilon": ("the order of the vertical solve: a plain run solves for the departure from the lowest layer, 0.009 K a day from the "
                  "scheme in binary64; WRF's order is 0.087 from it", {"rate rtheta": 0.08}),
    "thompson-mp28-mynn-gsd41-mynn-ruc-grell-freitas-rrtmg-legacy-v1": (
        "a rounding decides in Grell-Freitas whether a column rains: 48 of 3072 columns move, 29 to 36 by one flipped bit of the start",
        {"rate rqc": 1.0e-5, "surface_raincv": 1.0e-5})}


def words_of_wrf():
    """The settings under which both forms run WRF's statements: the corrections with a key of their own are off."""
    from woof.correct_mode import CORRECTION_KEYS
    return {**{key: False for key in CORRECTION_KEYS}, "noahmp_snow_tinit": 1}


@pytest.mark.parametrize("before", ("strict", "exact"))
@pytest.mark.parametrize("suite", WHOLE)
def test_a_plain_run_is_the_strict_one(tmp_path, suite, before):
    """Everything the numerics mode chooses at once: the loader's second texts (kernels._unit_text, _extra_header_text,
    module_options), the libraries, contraction and the fused passes.  Some units keep their ordinary text for the exact
    process alone, so both are held against the plain one."""
    if before == "exact" and suite in EXACT_BY_DECLARATION:
        pytest.skip(EXACT_BY_DECLARATION[suite])
    options = WHOLE[suite] if before == "strict" else {**WHOLE[suite], **words_of_wrf()}
    ordinary, nudged = (process(tmp_path, options, STRICT if before == "strict" else EXACT, seed) for seed in (None, 11))
    fast = process(tmp_path, options, PLAIN)
    if before == "exact":            # that process also keeps WRF's own copies of the rates (rublten and so on) for its history
        ordinary = {name: values for name, values in ordinary.items() if name in fast or name.startswith("rate ")}
        if WHOLE[suite].get("sf_surface_physics") == 3:         # it leaves RUC's sums at zero, as WRF does (physics.py)
            fast = {name: values for name, values in fast.items() if name not in ("achfx", "aclhf", "acgrdflx")}
            ordinary = {name: values for name, values in ordinary.items() if name in fast}
    said = faults(ordinary, fast, nudged, size=SIZE.get(suite, 2e-6), absolute=floors(suite))
    for seed in (12, 13, 14) if before == "exact" else ():
        if not said:
            break       # one nudge may miss the cell at a threshold that another one moves: a field is apart if it is so from all four
        more = {line.split(" by ")[0] for line in faults(ordinary, fast, process(tmp_path, options, EXACT, seed),
                                                      size=SIZE.get(suite, 2e-6), absolute=floors(suite))}
        said = [line for line in said if line.split(" by ")[0] in more]
    if said and before == "exact" and suite in EXACT_APART:
        apart_as_stated(*EXACT_APART[suite], ordinary, fast, said)
    assert not said, f"{suite}: {len(said)} fields: " + "; ".join(said)
