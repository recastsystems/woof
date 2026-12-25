"""Correct-mode WB11: Thompson limits graupel before rain at 0 C and warmer, so no limit counts a gain that is cut later.

THE BREAKAGE THIS PREVENTS: with WB8 every cut takes a whole collection, but at 0 C and warmer rain's limit still counted
the graupel it sweeps up and melts before graupel's own limit cut it.  In dry air, where graupel sublimes too, rain ended
below zero and the floor behind the limits made water of it, at steps of 90 s and more (coarse meshes).

The loop of the limits is cut from the kernel's own text (every form the slot compiles) and run on the CPU through
cuda_on_host.h: the smallest mix that broke it, then the random levels of test_tempo_limit_order, steps of 20 to 600 s.
"""
import ctypes as ct
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from woof.hex.mpasphys import resources_build as resources, thompson_v842 as core
from test_tempo_limit_order import _mixes, _smallest

RAIN = "+prr_wau+prr_rcw+prr_sml+prr_gml+prr_rcs+prr_rcg-prg_rfz-pri_rfz-prr_rci"
SPECIES = {"rc": "-prr_wau-pri_wfz-prr_rcw-prs_scw-prg_scw-prg_gcw", "rr": RAIN,
           "ri": "+pri_inu+pri_iha+pri_ihm+pri_wfz+pri_rfz+pri_ide-prs_iau-prs_sci-pri_rci",
           "rs": "+prs_iau+prs_sde+prs_sci+prs_scw+prs_rcs+prs_ide-prs_ihm-prr_sml",
           "rg": "+prg_scw+prg_rfz+prg_gde+prg_rcg+prg_gcw+prg_rci+prg_rcs-prg_ihm-prr_gml",
           "qv": "-pri_inu-pri_iha-pri_ide-prs_ide-prs_sde-prg_gde"}
AT = "// MPAS module_mp_thompson.F:"


def _loop(text):
    """The body of the loop over the levels that holds the limits (module_mp_thompson.F:2572-2667), marks included."""
    start = text.index("{", text.index(f"{AT}2572\n")) + 1
    body = text[start:text.index(f"{AT}2666\n", start)]
    assert body.count(f"{AT}2620\n") == 1
    return body + "}\n"          # the brace of the last if (temp > t_0) stands behind mark 2666


def _limits(support, body, real, level, rates, dt, work):
    """The rates (and the species, unchanged) behind the loop ``body``, compiled behind the ``support`` functions."""
    compiler = shutil.which("c++") or pytest.skip("host C++ compiler unavailable")
    levelled = set(re.findall(r"\b(\w+)\[0\+tc_sub\(k,\(kts\)\)\*\(1\)\]", body))
    names = {n: f"{n}[0]" for n in sorted(levelled) if not n.startswith("l_q")}
    names |= {n: f"tc_cell_{n}" for n in sorted(set(re.findall(r"\btc_cell_(\w+)\b", body)))}
    get = "".join(f"{real} {n if at.startswith('tc_cell_') else n}{'' if at.startswith('tc_cell_') else '[1]'}"
                  f"={'' if at.startswith('tc_cell_') else '{'}({real})v[{i}*n+c]{'' if at.startswith('tc_cell_') else '}'}; "
                  .replace(f"{real} {n}=", f"{real} tc_cell_{n}=") for i, (n, at) in enumerate(names.items()))
    get += "".join(f"bool {n}[1]={{r{n[3:]}[0]>1.e-12}}; " for n in sorted(levelled) if n.startswith("l_q"))
    put = "".join(f"v[{i}*n+c]={at}; " for i, at in enumerate(names.values()))
    code = (support + '\nextern "C" void limits(int n,const float* step,double* v) { for(int c=0;c<n;c++) { const int kts=1,kte=1; '
            f"int k=1; const float dt=step[c], odts=1.f/dt, eps=1.e-15f, t_0=273.15f; {real} sump,rate_max,ratio; {get}{{\n{body}\n}}\n{put}}} }}\n")
    source, library = work / "limits.cu", work / f"limits{len(list(work.iterdir()))}.so"
    source.write_text(code)
    subprocess.run([compiler, "-std=c++17", "-O0", "-fPIC", "-shared", "-w", "-include",
                    str(Path(__file__).with_name("cuda_on_host.h")), "-x", "c++", str(source), "-o", str(library)], check=True)
    shape = level["rho"].shape
    value = lambda n: np.broadcast_to(np.asarray(level.get(n, rates.get(n, 0.0)), np.float64), shape).ravel()
    v = np.ascontiguousarray(np.stack([value(n) for n in names]))
    step = np.ascontiguousarray(np.broadcast_to(dt[:, None], shape).ravel(), np.float32)
    p = lambda a: a.ctypes.data_as(ct.c_void_p)
    ct.CDLL(str(library)).limits(ct.c_int(v.shape[1]), p(step), p(v))
    return {n: v[i].reshape(shape) for i, n in enumerate(names)}


def _below(level, before, after, dt):
    """(what each species is left below zero, the water the limits made), kg/kg."""
    rate = lambda n: after[n] if n in after else before.get(n, 0.0)
    gain = {s: sum((1 if t[0] == "+" else -1) * rate(t[1:]) for t in re.findall(r"[+-]\w+", terms))
            for s, terms in SPECIES.items()}
    step = dt[:, None] / level["rho"]
    low = np.max([-(level[s] / level["rho"] + gain[s] * step) for s in SPECIES if s != "qv"], axis=0)
    return low, np.abs(sum(gain.values())) * step


@pytest.mark.parametrize("numerics", ["strict", "fast"])
def test_graupel_is_limited_before_rain_where_it_melts_into_rain(numerics, tmp_path):
    kept = {"device_math_source": resources.thompson_maths(resources._vendored_maths()), "max_levels": 55, "numerics": numerics}
    support, real = core.cuda_source(**kept, workspace=False, corrections=()), "float" if numerics == "fast" else "double"
    for workspace in (False, True):                                     # per-thread arrays, and the slot's own form
        for corrections in (("WB8",), ("WB11", "WB8")):
            body = _loop(core.cuda_source(**kept, workspace=workspace, corrections=corrections))
            for name, ((level, dt), rates) in (("smallest", _smallest()), ("mixes", _mixes(False))):
                if name == "smallest":              # the warm half: below 0 C rain is limited first, as MPAS has it
                    level, rates = {k: v[:, ::2] for k, v in level.items()}, {k: v[:, ::2] for k, v in rates.items()}
                low, water = _below(level, rates, _limits(support, body, real, level, rates, dt, tmp_path), dt)
                print("LIMITS", numerics, "workspace" if workspace else "threads", corrections, name, "below zero by more than "
                      "1e-6 kg/kg: %d of %d, worst %.2e; water %.1e" % ((low > 1e-6).sum(), low.size, low.max(), water.max()))
                if "WB11" in corrections:
                    assert low.max() < 2e-8, low.max()
                    assert water.max() < 2e-8, water.max()
                elif name == "smallest":
                    assert (low > 2e-4).all(), low


def test_exact_mode_keeps_mpas_order():
    text = core.cuda_source(device_math_source="// maths", numerics="strict", corrections=())
    assert "WB11" not in text and f"{AT}2648\nif(((sump<rate_max)&&l_qg" in text
