# SPDX-License-Identifier: Apache-2.0
"""The front door of the EXPERIMENTAL compiled parameter gradients: ``woof hex param-grad --reverse compiled``.

What it covers, and only that: the gradient of stated physical scalars of ONE call of each of four physics schemes
(MYNN surface layer, GSL orographic drag, GFS SAS convection, UGWP non-orographic drag) to the scheme constants of
``woof.hex.ad.compiled.param_ad.PARAM_SPECS``, through the compiled tangent and reverse evaluators of that module, on
one card. The scheme inputs are built from a real grid.nc and init.nc, with the inputs an init does not hold stated
(the same stated inputs as the fold check that checked the evaluators: boundary-layer height 800 m and the rest, in
the receipt). It is not the gradient of a forecast: no step of the model runs; each scheme is called once on the
start's columns.

The door calls the same Python evaluators a user calls (``MynnSurfaceParamAD`` ... ``UgwpNgwParamAD``); on a 120 km
start (RTX 4090, 3 Dec 2026) the door's gradients were equal to theirs to the float. Everything else asked of it is refused by name before any card
is taken (``refuse``).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

#: the families of the door, their knobs (the order of PARAM_SPECS) and their two stated scalars
FAMILIES = ("mynn", "oro", "sas", "ngw")
FAMILY_KNOBS = {
    "mynn": ("mynn_sfc_psim_stable_c", "mynn_sfc_psih_stable_c", "mynn_sfc_charnock_base"),
    "oro": ("tofd_beljaars_a1", "ugwp_alpha_fd", "mesoscale_gwd_xlinv", "flow_blocking_cd"),
    "sas": ("sas_c0_autoconv", "sas_c1_downdraft"),
    "ngw": ("ngw_amp",),
}
#: the knobs the door offers: every PARAM_SPECS knob but sas_pgcon (asked for, one line: REFUSED_KNOBS)
KNOBS = tuple(k for f in FAMILIES for k in FAMILY_KNOBS[f])
#: THE BREAKAGE THIS PREVENTS: no output of the released SAS depends on sas_pgcon (the released kernel returns no
#: momentum tendency; its tangent read 0.0 on every output, fold check C, 27 Nov 2026), so a gradient reported for it
#: would read 0 as if the constant did not matter.
REFUSED_KNOBS = {"sas_pgcon": "no output of the released SAS convection depends on it (the released kernel returns no "
                              "momentum tendency; its tangent is 0.0 on every output), so its gradient is not reported"}
OBJECTIVES = {
    "mynn": {"J_energy": "sum over the region's columns of the surface energy flux hfx + Lv*qfx (W m-2, Lv 2.5e6)",
             "J_ust": "sum over the region's columns of the friction velocity ust (m s-1)"},
    "oro": {"J_KE": "sum over the region's columns of the drag's column kinetic-energy tendency, "
                    "sum_k (u dtaux + v dtauy) dp/g",
            "J_stress": "sum over the region's columns of u1 dusfcg + v1 dvsfcg (lowest-level wind times surface stress)"},
    "sas": {"J_rain": "sum over the region's columns of the convective rain of the call, raincv",
            "J_heat": "sum over the region's columns of the column heating, sum_k rthcuten dp"},
    "ngw": {"J_KE": "sum over the region's columns of the drag's column kinetic-energy tendency, "
                    "sum_k (u dudt + v dvdt) dp/g",
            "J_heat": "sum over the region's columns of the column heating, sum_k cp dtdt dp/g"},
}
STATED_INPUTS = {
    "mynn": "init + stated inputs: boundary-layer height 800 m; moisture availability 1 over water, 0.5 over land; "
            "roughness 1e-4 m over water, 0.1 m over land; hfx = qfx = 0 before one warm-up call of the released "
            "kernel, whose fluxes, roughness, qsfc and ust the evaluated call takes",
    "oro": "init + stated inputs: boundary-layer height 800 m, bulk Richardson 0.25, kpbl 8, the cell winds east and "
           "north (sina 0, cosa 1), the small-scale orography variance half the large-scale one",
    "sas": "init + the released kernel's own tables; stepcu 1, shallow convection on",
    "ngw": "init + a flat source table (0.0025 over 37 latitudes x 12 months), day 329.5, zero rain",
}
#: moisture species the schemes read that an init may not hold (MPAS init_atmosphere writes qv, qc and qr): taken as
#: zero, as the forecast starts them, and named in the receipt
ABSENT_AS_ZERO = ("qc", "qi")
DOT_BARS = {"f64": 1e-11, "f32": 1e-4}
#: the bar of the per-knob tangent against the reverse (both exact derivatives of the same call: only rounding parts
#: them). THE BREAKAGE IT CATCHES: a parameter rule that is not the transpose of its tangent.
KNOB_BARS = {"f64": 1e-9, "f32": 1e-3}


class ParamDoorRefusal(Exception):
    """A configuration the compiled parameter door does not cover, refused by name before any card is taken."""


#: the words the compiled param-grad reads; any other word set away from its default is refused by name
READS = {"command", "handler", "reverse", "grid", "init", "out", "card", "cards", "dt", "reverse_precision", "knobs",
         "check", "seed", "box", "circle", "columns"}
WHY = {
    "plan": "a plan package records a whole forecast; the compiled parameter route calls each scheme once on a start",
    "row": "an operator row is a recorded whole-forecast plan; the compiled parameter route calls each scheme once on "
           "a start",
    "mesh": "a made row records a whole forecast; the compiled parameter route calls each scheme once on a start",
    "params": "the compiled route's knobs are the scheme constants of woof.hex.ad.compiled.param_ad (--knobs), not a "
              "row's parameter table",
    "metric": "the compiled route reports its stated scalars of each scheme's outputs (the receipt names them), not a "
              "forecast metric",
    "levels": "the compiled route's scalars sum every level of the column",
    "steps": "no model step runs on the compiled parameter route: each scheme is called once",
}


def add_args(parser: argparse.ArgumentParser) -> None:
    from .door import REVERSE_CHOICES, REVERSE_DEFAULT, PRECISION_CHOICES
    g = parser.add_argument_group("the compiled parameter gradients (EXPERIMENTAL: one call of four physics schemes "
                                  "on a real start, one card)")
    g.add_argument("--reverse", choices=REVERSE_CHOICES, default=REVERSE_DEFAULT,
                   help="EXPERIMENTAL: how the gradient runs. window (default): the row's recorded window, unchanged. "
                        "compiled: the gradients of stated scalars of ONE call of the MYNN surface layer, the GSL "
                        "orographic drag, the GFS SAS convection and the UGWP non-orographic drag on the start's "
                        "columns to their scheme constants (" + ", ".join(KNOBS) + "), through the compiled "
                        "evaluators of woof.hex.ad.compiled.param_ad; it needs --grid G --init I. Not a forecast "
                        "gradient: no model step runs. sas_pgcon is refused by name")
    g.add_argument("--knobs", default=None, metavar="NAMES",
                   help="with --reverse compiled: comma list of the constants to differentiate, or a family name "
                        "(mynn, oro, sas, ngw); default: all " + str(len(KNOBS)) + " (" + ", ".join(REFUSED_KNOBS) + " is "
                        "refused by name: no output of the released SAS depends on it)")
    g.add_argument("--reverse-precision", choices=PRECISION_CHOICES, default=None,
                   help="with --reverse compiled: the type of the derivatives (f64, the default; or f32). The scheme's "
                        "own forward stays the released float arithmetic")
    g.add_argument("--columns", type=int, default=None, metavar="N",
                   help="with --reverse compiled: N columns evenly spaced over the region's columns (default: every "
                        "column; the non-orographic drag's reverse takes about 6 ms a column on a 24 GB card)")


def knobs_of(args: argparse.Namespace) -> tuple[str, ...]:
    raw = getattr(args, "knobs", None)
    if not raw:   # every constant the door offers
        return KNOBS
    out: list[str] = []
    for word in (w.strip() for w in str(raw).split(",") if w.strip()):
        if word in REFUSED_KNOBS:   # 0.7.4: one line, not a refusal; the other constants run
            print(f"woof hex: param-grad --reverse compiled: --knobs {word}: {REFUSED_KNOBS[word]}", flush=True)
            continue
        if word in FAMILY_KNOBS:
            out += [k for k in FAMILY_KNOBS[word] if k not in out]
        elif word in KNOBS:
            if word not in out:
                out.append(word)
        else:
            raise ParamDoorRefusal(f"param-grad --reverse compiled: --knobs {word}: not a constant of this route "
                                   f"(offered: {', '.join(KNOBS)}, or a family: {', '.join(FAMILIES)}). Nothing ran")
    if not out:   # only sas_pgcon was asked for: there is no gradient to compute
        raise ParamDoorRefusal(f"param-grad --reverse compiled: --knobs {raw}: no constant with a gradient to report is "
                               "left (sas_pgcon's is 0 on every output). Nothing ran")
    return tuple(k for k in KNOBS if k in out)


def families_of(knobs) -> tuple[str, ...]:
    return tuple(f for f in FAMILIES if any(k in knobs for k in FAMILY_KNOBS[f]))


def precision_of(args: argparse.Namespace) -> str:
    return getattr(args, "reverse_precision", None) or "f64"


def refuse(args: argparse.Namespace) -> None:
    """Every configuration the compiled parameter door does not cover, refused by name. Nothing ran when this raises."""
    from .door import _defaults, refuse_limited_area
    defaults = _defaults("param-grad")
    for name, value in sorted(vars(args).items()):
        if name in READS or name not in defaults or value == defaults[name]:
            continue
        flag = "--" + name.replace("_", "-")
        why = WHY.get(name, "a word of the window route, which the compiled parameter route does not read")
        raise ParamDoorRefusal(f"param-grad --reverse compiled: {flag} is refused: {why}. Nothing ran")
    cards = [c for c in str(getattr(args, "cards", None) or "").split(",") if c.strip()]
    if len(cards) > 1:
        raise ParamDoorRefusal(f"param-grad --reverse compiled: --cards {args.cards}: the parameter evaluators run "
                               "one card. Nothing ran")
    knobs = knobs_of(args)
    for word in ("grid", "init"):
        path = getattr(args, word, None)
        if path is None:
            raise ParamDoorRefusal(f"param-grad --reverse compiled needs --{word}: the scheme inputs are built from a "
                                   "real grid.nc and init.nc. Nothing ran")
        if not Path(path).is_file():
            raise ParamDoorRefusal(f"param-grad --reverse compiled: --{word} {path}: no such file. Nothing ran")
    cols = getattr(args, "columns", None)
    if cols is not None and int(cols) < 1:
        raise ParamDoorRefusal(f"param-grad --reverse compiled: --columns {cols}: at least one column. Nothing ran")
    from ...numerics import is_strict
    fams = families_of(knobs)
    strict = [f for f in fams if f in ("mynn", "sas")]
    if strict and is_strict():
        raise ParamDoorRefusal(f"param-grad --reverse compiled: {' and '.join(strict)} are refused under strict "
                               "numerics: their evaluators reproduce the released kernels under the default numerics "
                               "only. Ask for --knobs oro,ngw, or run with the default numerics. Nothing ran")
    if "oro" in fams:
        from ... import ad_doors as d
        from .param_ad import ORO_ARCHS_CHECKED, ORO_STRICT_ARCHS_CHECKED, oro_archs_checked
        card = cards[0] if cards else d.card_of(args)
        cc = d.compute_capability(card)   # nvidia-smi only: no card is taken
        if cc not in oro_archs_checked():   # 0.7.4: one line, not a refusal (param_ad.refuse_architecture)
            sm = f"sm_{cc.replace('.', '')}" if cc else "an architecture that could not be read"
            sms = lambda cs: ", ".join("sm_" + c.replace(".", "") for c in cs)
            print(f"woof hex: param-grad --reverse compiled: the orographic drag evaluator's primal was checked "
                  f"equal to the released scheme on {sms(ORO_ARCHS_CHECKED)} (and under strict numerics on "
                  f"{sms(ORO_STRICT_ARCHS_CHECKED)}); {sm} (card {card}) is not among them in "
                  f"{'strict' if is_strict() else 'the default'} numerics"
                  + (" (measured on sm_89 in the default numerics: 52,614 of 145,491,696 B differ in the last "
                     "bits; 0 B under strict numerics)" if cc == "8.9" and not is_strict() else "")
                  + "; --check reports its primal against the released scheme", flush=True)
    refuse_limited_area("param-grad", args)


# ------------------------------------------------------------------------------------------------------------------
# the start: the init as it is; derived thermodynamics from the MPAS equation of state
# ------------------------------------------------------------------------------------------------------------------
def load_start(init) -> dict:
    """The start's columns, level-major [levels, cells], read from the init without change."""
    import numpy as np
    import netCDF4
    c: dict[str, Any] = {}
    with netCDF4.Dataset(str(init)) as d:
        lm = lambda k: np.ascontiguousarray(np.asarray(d.variables[k][0], dtype=np.float32).T)
        for k in ("theta", "rho", "qv", "w"):
            c[k] = lm(k)
        # THE BREAKAGE THIS PREVENTS: an init written by MPAS init_atmosphere from a GFS analysis holds qv, qc and qr
        # and no qi, so every family stopped in KeyError: 'qi' before any gradient (the 60 km x1.163842 start of
        # 2024-05-21 00Z, 8 Dec 2026). The forecast starts a moisture species the init does not hold at zero; the
        # door does the same and names it in the receipt (ABSENT_AS_ZERO).
        c["absent_as_zero"] = []
        for k in ABSENT_AS_ZERO:
            if k in d.variables:
                c[k] = lm(k)
            else:
                c[k] = np.zeros_like(c["qv"])
                c["absent_as_zero"].append(k)
        c["zgrid"] = np.ascontiguousarray(np.asarray(d.variables["zgrid"][:], dtype=np.float32).T)
        c["dzu"] = np.asarray(d.variables["dzu"][:], dtype=np.float32)
        c["rdzw"] = np.asarray(d.variables["rdzw"][:], dtype=np.float32)
        ue = np.asarray(d.variables["u"][0], dtype=np.float32).T   # [levels, edges]
        for k in ("skintemp", "surface_pressure", "xland", "snowh", "q2"):
            c[k] = np.asarray(d.variables[k][0], dtype=np.float32)
        for k in ("latCell", "lonCell", "areaCell", "var2d", "con", "oa1", "oa2", "oa3", "oa4",
                  "ol1", "ol2", "ol3", "ol4"):
            c[k] = np.asarray(d.variables[k][:], dtype=np.float32)
        eoc = np.asarray(d.variables["edgesOnCell"][:], dtype=np.int64) - 1
        neoc = np.asarray(d.variables["nEdgesOnCell"][:], dtype=np.int64)
        cr = np.asarray(d.variables["coeffs_reconstruct"][:], dtype=np.float64)
        tp = np.asarray(d.variables["cellTangentPlane"][:], dtype=np.float64)
    nz, nc = c["theta"].shape
    # cell-centre zonal and meridional wind from the edge normal wind (MPAS reconstruction coefficients, then the east
    # and north unit vectors of the cell's tangent plane)
    m = np.arange(eoc.shape[1])[None, :] < neoc[:, None]
    ce = np.einsum("nmk,nk->nm", cr * m[:, :, None], tp[:, 0, :])
    cn = np.einsum("nmk,nk->nm", cr * m[:, :, None], tp[:, 1, :])
    uc = np.zeros((nz, nc))
    vc = np.zeros((nz, nc))
    for j in range(eoc.shape[1]):
        e = np.maximum(eoc[:, j], 0)
        uc += ue[:, e] * ce[None, :, j]
        vc += ue[:, e] * cn[None, :, j]
    c["u"] = uc.astype(np.float32)
    c["v"] = vc.astype(np.float32)
    rd, cpd, rv, p0 = 287.0, 1004.5, 461.6, 1.0e5
    cv = cpd - rd
    thm = c["theta"].astype(np.float64) * (1.0 + rv / rd * c["qv"].astype(np.float64))
    p = p0 * (rd * c["rho"].astype(np.float64) * thm / p0) ** (cpd / cv)
    ex = (p / p0) ** (rd / cpd)
    c["p"] = p.astype(np.float32)
    c["exner"] = ex.astype(np.float32)
    c["t"] = (c["theta"] * ex).astype(np.float32)
    c["dz"] = np.diff(c["zgrid"], axis=0).astype(np.float32)
    c["zmid"] = (0.5 * (c["zgrid"][:-1] + c["zgrid"][1:])).astype(np.float32)
    pi = np.empty((nz + 1, nc), dtype=np.float32)
    pi[0] = c["surface_pressure"]
    pi[1:nz] = 0.5 * (c["p"][:-1] + c["p"][1:])
    pi[nz] = np.maximum(0.5 * c["p"][-1], 1.0)
    c["pi"] = pi
    c["dp"] = np.maximum(pi[:-1] - pi[1:], 1.0).astype(np.float64)
    c["dxm"] = float(np.sqrt(np.mean(c["areaCell"])))
    c["nz"], c["nc"] = int(nz), int(nc)
    return c


def subset(c: dict, idx) -> dict:
    """The start restricted to the columns idx (every per-column array cut; level tables kept)."""
    import numpy as np
    nc = c["nc"]
    out = {}
    for k, v in c.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[-1] == nc and k not in ("dzu", "rdzw"):
            out[k] = np.ascontiguousarray(v[..., idx])
        else:
            out[k] = v
    out["nc"] = int(len(idx))
    out["dxm"] = c["dxm"]   # the mesh's own spacing, not the subset's
    return out


def default_dt(c: dict) -> float:
    """The scheme step when --dt is not given: 6 s per km of the mean cell spacing, down to a multiple of 60 s (600 s
    at 120 km, 300 s at 60 km)."""
    return float(max(60, int(6.0 * c["dxm"] / 1000.0) // 60 * 60))


# ------------------------------------------------------------------------------------------------------------------
# the four families: inputs, the reverse of each stated scalar, the per-knob tangent, the joint dot
# ------------------------------------------------------------------------------------------------------------------
def _h64(a):
    import cupy as cp
    import numpy as np
    return cp.asnumpy(a).astype(np.float64)


class _Family:
    name = ""

    def objectives(self) -> tuple[str, ...]:
        return tuple(OBJECTIVES[self.name])


class Mynn(_Family):
    name = "mynn"
    LV = 2.5e6

    def __init__(self, c: dict, dt: float) -> None:
        import cupy as cp
        import numpy as np
        import woof.core.mynn_sfclay as msf
        from .param_ad import MynnSurfaceParamAD
        nc, dxm = c["nc"], c["dxm"]
        u1, v1, xl = c["u"][0], c["v"][0], c["xland"]
        znt = np.where(xl > 1.5, 1e-4, 0.1).astype(np.float32)
        wspd = np.sqrt(u1 * u1 + v1 * v1 + np.float32(0.1)).astype(np.float32)
        ust = np.maximum(np.float32(0.05) * wspd, np.float32(0.1)).astype(np.float32)
        src = {"u1": u1, "v1": v1, "t1": c["t"][0], "qv1": c["qv"][0], "p1": c["p"][0], "rho1": c["rho"][0],
               "dz1": c["dz"][0], "u2": c["u"][1], "v2": c["v"][1], "dz2": c["dz"][1], "psfc": c["surface_pressure"],
               "tsk": c["skintemp"], "pblh": np.full(nc, 800.0, np.float32),
               "mavail": np.where(xl > 1.5, 1.0, 0.5).astype(np.float32), "hfx": np.zeros(nc, np.float32),
               "qfx": np.zeros(nc, np.float32), "znt": znt, "qsfc": c["q2"], "ust": ust, "xland": xl,
               "snowh": c["snowh"]}
        ins = {k: cp.asarray(src[k], dtype=cp.float32) for k in msf.MYNN_SURFACE_INPUTS}
        mol = cp.zeros(nc, cp.float32)
        ustm = cp.asarray(ust)
        w = msf.MynnSurfaceResult(**{k: cp.zeros(nc, cp.float32) for k in msf.MYNN_SURFACE_OUTPUTS})
        msf.launch_mynn_surface_layer(ins, mol, ustm, w, dx=dxm, itimestep=1, isfflx=1, isftcflx=0)   # warm-up
        for k in ("hfx", "qfx", "znt", "qsfc", "ust"):
            ins[k] = getattr(w, k).copy()
        mol, ustm = w.mol.copy(), w.ustm.copy()
        cp.cuda.Stream.null.synchronize()
        self.msf, self.ins, self.mol, self.ustm, self.dxm, self.nc = msf, ins, mol, ustm, dxm, nc
        self.ad = MynnSurfaceParamAD()
        self.X = [ins[k] for k in msf.MYNN_SURFACE_INPUTS] + [mol, ustm]
        self.out_names = list(msf.MYNN_SURFACE_OUTPUTS)
        self.cot = {"J_energy": {self.out_names.index("hfx"): 1.0, self.out_names.index("qfx"): self.LV},
                    "J_ust": {self.out_names.index("ust"): 1.0}}

    def _call(self, ctx, dX=None):
        return self.ad.run_tl(self.X, dX, self.dxm, 2, 1, 0, ctx)

    def reverse(self, obj, ctx, weights):
        import cupy as cp
        cl = [cp.asarray(weights * self.cot[obj][i]) if i in self.cot[obj] else None
              for i in range(len(self.out_names))]
        return self.ad.run_ad(self.X, cl, self.dxm, 2, 1, 0, ctx)[1]

    def tangent(self, obj, ctx, weights):
        _, dY = self._call(ctx)
        return float(sum(wt * float((weights * _h64(dY[i])).sum()) for i, wt in self.cot[obj].items()))

    def primal_equal(self, ctx):
        """Bytes of the evaluator's primal that differ from the released kernel on the same call."""
        import cupy as cp
        rel = self.msf.MynnSurfaceResult(**{k: cp.zeros(self.nc, cp.float32) for k in self.msf.MYNN_SURFACE_OUTPUTS})
        self.msf.launch_mynn_surface_layer(self.ins, self.mol.copy(), self.ustm.copy(), rel, dx=self.dxm,
                                           itimestep=2, isfflx=1, isftcflx=0)
        vo, _ = self._call(ctx)
        diff = sum(_bytes_differ(getattr(rel, n), vo[i]) for i, n in enumerate(self.out_names))
        return diff, int(sum(getattr(rel, n).nbytes for n in self.out_names))

    def dot(self, prec, rng, ptan, ctx_cls):
        import cupy as cp
        import numpy as np
        dt_ = cp.float64 if prec == "f64" else cp.float32
        sd = [float(cp.std(x).item()) or 1.0 for x in self.X]
        dX = [rng.standard_normal(self.nc) * s * 1e-2 for s in sd]
        W = [rng.standard_normal(self.nc) for _ in self.out_names]
        _, dY = self.ad.run_tl(self.X, [cp.asarray(a, dt_) for a in dX], self.dxm, 2, 1, 0,
                               ctx_cls(tangents=ptan, precision=prec))
        gX, gp = self.ad.run_ad(self.X, [cp.asarray(a, dt_) for a in W], self.dxm, 2, 1, 0, ctx_cls(precision=prec))
        tp = ctx_cls(tangents=ptan, precision=prec)
        lhs = sum(float(np.dot(W[i], _h64(dY[i]))) for i in range(len(self.out_names)))
        rs = sum(float(np.dot(_h64(gX[i]), _h64(cp.asarray(dX[i], dt_)))) for i in range(len(self.X)))
        rp = sum(gp[k] * tp.tan(k) for k in self.ad.PARAM_NAMES)
        return lhs, rs, rp


class Oro(_Family):
    name = "oro"

    def __init__(self, c: dict, dt: float) -> None:
        import cupy as cp
        import numpy as np
        from ...mpasphys import ugwp_oro_v842 as uoro
        from .param_ad import UgwpOroParamAD
        nz, nc = c["nz"], c["nc"]
        z0 = c["zgrid"][0:1]
        col = {"uproj": c["u"], "vproj": c["v"], "t1": c["t"], "q1": c["qv"], "prsl": c["p"], "prslk": c["exner"],
               "zl": c["zmid"] - z0, "dz": c["dz"], "rublten": np.zeros((nz, nc), np.float32),
               "rvblten": np.zeros((nz, nc), np.float32),
               "sina": np.zeros(nc, np.float32), "cosa": np.ones(nc, np.float32),
               "hpbl": np.full(nc, 800.0, np.float32), "br1": np.full(nc, 0.25, np.float32), "xland1": c["xland"],
               "dxmeter": np.full(nc, c["dxm"], np.float32), "var": c["var2d"], "oc1": c["con"],
               "oa2d1": c["oa1"], "oa2d2": c["oa2"], "oa2d3": c["oa3"], "oa2d4": c["oa4"], "ol2d1": c["ol1"],
               "ol2d2": c["ol2"], "ol2d3": c["ol3"], "ol2d4": c["ol4"], "varss": c["var2d"] * np.float32(0.5),
               "oc1ss": c["con"], "oa2d1ss": c["oa1"], "oa2d2ss": c["oa2"], "oa2d3ss": c["oa3"], "oa2d4ss": c["oa4"],
               "ol2d1ss": c["ol1"], "ol2d2ss": c["ol2"], "ol2d3ss": c["ol3"], "ol2d4ss": c["ol4"]}
        self.L = cp.asarray(np.stack([np.asarray(col[k], np.float32) for k in uoro.LAYER_INPUTS]))
        self.Pi = cp.asarray(c["pi"])
        self.Sf = cp.asarray(np.stack([np.asarray(col[k], np.float32) for k in uoro.SURFACE_INPUTS]))
        self.kpbl = cp.full(nc, 8, cp.int32)
        self.K = {"g": 9.80665, "cp": 1004.5, "rd": 287.0, "rv": 461.6, "fv": 461.6 / 287.0 - 1.0, "pi": math.pi}
        self.dt, self.nz, self.nc, self.uoro = float(dt), nz, nc, uoro
        self.ad = UgwpOroParamAD(nz)
        self.u, self.v = c["u"].astype(np.float64), c["v"].astype(np.float64)
        self.mw = c["dp"] / 9.80665

    def _seeds(self, obj, weights):
        import cupy as cp
        go = cp.zeros((4, self.nz, self.nc))
        gs = cp.zeros((2, self.nc))
        if obj == "J_KE":
            go[2] = cp.asarray(self.u * self.mw * weights)
            go[3] = cp.asarray(self.v * self.mw * weights)
        else:
            gs[0] = cp.asarray(self.u[0] * weights)
            gs[1] = cp.asarray(self.v[0] * weights)
        return go, gs

    def reverse(self, obj, ctx, weights):
        go, gs = self._seeds(obj, weights)
        return self.ad.run_ad(self.L, self.Pi, self.Sf, self.kpbl, self.K, self.dt, 0, go, gs, ctx)[1]

    def tangent(self, obj, ctx, weights):
        _, dO, _, dSo = self.ad.run_tl(self.L, self.Pi, self.Sf, self.kpbl, self.K, self.dt, 0, ctx)
        go, gs = self._seeds(obj, weights)
        return float((_h64(go) * _h64(dO)).sum() + (_h64(gs) * _h64(dSo)).sum())

    def primal_equal(self, ctx):
        import cupy as cp
        import numpy as np
        out = cp.empty((12, self.nz, self.nc), cp.float32)
        sout = cp.empty((10, self.nc), cp.float32)
        st = cp.zeros(1, cp.int32)
        fn = self.uoro._module(int(cp.cuda.Device().id), self.nz, 12.0).get_function("ugwp_oro_run")
        fn(((self.nc + 63) // 64,), (64,), (self.L, self.Pi, self.Sf, self.kpbl, out, sout, st,
                                            *(np.float32(self.K[k]) for k in ("g", "cp", "rd", "rv", "fv", "pi")),
                                            np.float32(self.dt), np.int32(self.nz), np.int32(self.nc), np.int32(0)))
        vo, _, vso, _ = self.ad.run_tl(self.L, self.Pi, self.Sf, self.kpbl, self.K, self.dt, 0, ctx)
        diff = sum(_bytes_differ(out[i], vo[i]) for i in range(4)) + sum(_bytes_differ(sout[i], vso[i])
                                                                          for i in range(2))
        return diff, int(out[:4].nbytes + sout[:2].nbytes)

    def dot(self, prec, rng, ptan, ctx_cls):
        import cupy as cp
        import numpy as np
        dt_ = cp.float64 if prec == "f64" else cp.float32
        a = cp.asarray(rng.standard_normal(self.L.shape) * 1e-3, dt_)
        b = cp.asarray(rng.standard_normal(self.Pi.shape) * 1e-3, dt_)
        cc = cp.asarray(rng.standard_normal(self.Sf.shape) * 1e-3, dt_)
        Wo = rng.standard_normal((4, self.nz, self.nc))
        Ws = rng.standard_normal((2, self.nc))
        _, dO, _, dSo = self.ad.run_tl(self.L, self.Pi, self.Sf, self.kpbl, self.K, self.dt, 0,
                                       ctx_cls(tangents=ptan, precision=prec), d_layers=a, d_prsi0=b, d_surface=cc)
        g, gp = self.ad.run_ad(self.L, self.Pi, self.Sf, self.kpbl, self.K, self.dt, 0, cp.asarray(Wo, dt_),
                               cp.asarray(Ws, dt_), ctx_cls(precision=prec))
        tp = ctx_cls(tangents=ptan, precision=prec)
        lhs = float(np.sum(Wo * _h64(dO)) + np.sum(Ws * _h64(dSo)))
        rs = float(np.sum(_h64(g["layers"]) * _h64(a)) + np.sum(_h64(g["prsi0"]) * _h64(b))
                   + np.sum(_h64(g["surface"]) * _h64(cc)))
        rp = sum(gp[k] * tp.tan(k) for k in self.ad.PARAM_NAMES)
        return lhs, rs, rp


class Sas(_Family):
    name = "sas"

    def __init__(self, c: dict, dt: float) -> None:
        import cupy as cp
        import numpy as np
        import woof.core.sas as gsas
        from .param_ad import GfsSasParamAD
        g = lambda k: cp.asarray(np.ascontiguousarray(c[k]), dtype=cp.float32)
        self.X = {"t3d": g("t"), "qv3d": g("qv"), "qc3d": g("qc"), "qi3d": g("qi"), "u3d": g("u"), "v3d": g("v"),
                  "w3d": g("w"), "pcps": g("p"), "pi3d": g("exner"), "rho3d": g("rho"), "dz8w": g("dz"),
                  "p8w": g("pi")}
        self.xl = cp.asarray(c["xland"], dtype=cp.float32)
        self.tb = gsas.tables()
        self.gsas, self.dt, self.nc, self.dp = gsas, float(dt), c["nc"], c["dp"]
        self.ad = GfsSasParamAD()
        self._shapes = None

    def _out_shapes(self, ctx):
        if self._shapes is None:
            vo, _ = self.ad.run_tl(self.tb, self.X, self.xl, self.dt, ctx, stepcu=1, shalconv=1)
            self._shapes = {k: vo[k].shape for k in self.ad.OUT_NAMES}
        return self._shapes

    def _seed(self, obj, weights, ctx):
        import cupy as cp
        cm = {k: cp.zeros(s) for k, s in self._out_shapes(ctx).items()}
        if obj == "J_rain":
            cm["raincv"] = cp.asarray(weights, dtype=cp.float64)
        else:
            cm["rthcuten"] = cp.asarray(self.dp * weights)
        return cm

    def reverse(self, obj, ctx, weights):
        from .param_ad import ParamTLContext
        cm = self._seed(obj, weights, ParamTLContext(precision=ctx.precision))
        return self.ad.run_ad(self.tb, self.X, self.xl, self.dt, cm, ctx, stepcu=1, shalconv=1)[1]

    def tangent(self, obj, ctx, weights):
        from .param_ad import ParamTLContext
        _, dY = self.ad.run_tl(self.tb, self.X, self.xl, self.dt, ctx, stepcu=1, shalconv=1)
        cm = self._seed(obj, weights, ParamTLContext(precision=ctx.precision))
        return float(sum((_h64(cm[k]) * _h64(dY[k])).sum() for k in self.ad.OUT_NAMES))

    def primal_equal(self, ctx):
        X = self.X
        rel = self.gsas.run_columns(t3d=X["t3d"], qv=X["qv3d"], qc=X["qc3d"], qi=X["qi3d"], u=X["u3d"], v=X["v3d"],
                                    w=X["w3d"], pcps=X["pcps"], pi=X["pi3d"], rho=X["rho3d"], dz8w=X["dz8w"],
                                    p8w=X["p8w"], xland=self.xl, dt=self.dt, stepcu=1, pgcon=0.55, has_qc=True,
                                    has_qi=True, shalconv=1)
        rel = rel[0] if isinstance(rel, tuple) else rel
        vo, _ = self.ad.run_tl(self.tb, self.X, self.xl, self.dt, ctx, stepcu=1, shalconv=1)
        diff = sum(_bytes_differ(rel[k], vo[k]) for k in self.ad.OUT_NAMES)
        return diff, int(sum(rel[k].nbytes for k in self.ad.OUT_NAMES))

    def dot(self, prec, rng, ptan, ctx_cls):
        import cupy as cp
        import numpy as np
        dt_ = cp.float64 if prec == "f64" else cp.float32
        shapes = self._out_shapes(ctx_cls(precision=prec))
        dX = {k: cp.asarray(rng.standard_normal(self.X[k].shape) * (float(cp.std(self.X[k]).item()) or 1.0) * 1e-3,
                            dt_) for k in self.ad.IN_NAMES}
        W = {k: rng.standard_normal(shapes[k]) for k in self.ad.OUT_NAMES}
        ptan = {k: v for k, v in ptan.items() if k != "sas_pgcon"}
        _, dY = self.ad.run_tl(self.tb, self.X, self.xl, self.dt, ctx_cls(tangents=ptan, precision=prec), dx_map=dX,
                               stepcu=1, shalconv=1)
        gX, gp = self.ad.run_ad(self.tb, self.X, self.xl, self.dt, {k: cp.asarray(a, dt_) for k, a in W.items()},
                                ctx_cls(precision=prec), stepcu=1, shalconv=1)
        tp = ctx_cls(tangents=ptan, precision=prec)
        lhs = sum(float(np.sum(W[k] * _h64(dY[k]))) for k in self.ad.OUT_NAMES)
        rs = sum(float(np.sum(_h64(gX[k]) * _h64(dX[k]))) for k in self.ad.IN_NAMES)
        rp = sum(gp[k] * tp.tan(k) for k in self.ad.PARAM_NAMES if k != "sas_pgcon")
        return lhs, rs, rp


class Ngw(_Family):
    name = "ngw"
    TILE_TL, TILE_AD = 4096, 256

    def __init__(self, c: dict, dt: float) -> None:
        import cupy as cp
        import numpy as np
        from .param_ad import UgwpNgwParamAD
        nz, nc = c["nz"], c["nc"]
        z0 = c["zgrid"][0:1]
        gg = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=cp.float32))
        zl = lambda: cp.zeros((nz, nc), cp.float32)
        self.IN = [gg(c["u"]), gg(c["v"]), gg(c["t"]), gg(c["qv"]), gg(c["p"]), gg(c["exner"]), gg(c["pi"]),
                   gg(c["zmid"] - z0), gg(c["zgrid"] - z0), cp.zeros(nc, cp.float32), cp.zeros(nc, cp.float32)]
        self.IO = [zl(), zl(), zl()]
        taulat = cp.linspace(-90.0, 90.0, 37, dtype=cp.float32)
        days = cp.linspace(15.0, 345.0, 12, dtype=cp.float32)
        tau = cp.full((12, 37), 0.0025, cp.float32)
        lat = gg(c["latCell"])
        self.ST = (nc, 37, 12, float(dt), 329.5, gg(c["rdzw"]), gg(c["dzu"]), lat, taulat, days, tau,
                   cp.empty(4 * 58 + 2 * (nz + 1), cp.float32), cp.empty((2, nc), cp.int32),
                   cp.empty((2, nc), cp.float32))
        self.nz, self.nc = nz, nc
        self.ad = UgwpNgwParamAD(nz)
        self.u, self.v = c["u"].astype(np.float64), c["v"].astype(np.float64)
        self.mw = c["dp"] / 9.80665
        self.inputs_for_released = (c, float(dt))

    def _seeds(self, obj, weights):
        import cupy as cp
        go = [cp.zeros((self.nz, self.nc)) for _ in range(4)] + [cp.zeros(self.nc)]
        if obj == "J_KE":
            go[0] = cp.asarray(self.u * self.mw * weights)
            go[1] = cp.asarray(self.v * self.mw * weights)
        else:
            go[2] = cp.asarray(1004.5 * self.mw * weights)
        return go

    def reverse(self, obj, ctx, weights):
        return self.ad.run_ad(self.IN, self.IO, self.ST, [None, None, None], self._seeds(obj, weights), ctx,
                              tile_cols=self.TILE_AD)[2]

    def tangent(self, obj, ctx, weights):
        _, _, _, do = self.ad.run_tl(self.IN, self.IO, self.ST, ctx, tile_cols=self.TILE_TL)
        go = self._seeds(obj, weights)
        return float(sum((_h64(go[i]) * _h64(do[i])).sum() for i in range(5)))

    def primal_equal(self, ctx):
        import cupy as cp
        from ...mpasphys import ugwp_ngw_v842 as ungw
        c, dt = self.inputs_for_released
        nz, nc = self.nz, self.nc
        IN, ST = self.IN, self.ST
        zl = lambda: cp.zeros((nz, nc), cp.float32)
        rel = ungw.run({"um": IN[0], "vm": IN[1], "tm": IN[2], "qm": IN[3], "prsl": IN[4], "prslk": IN[5],
                        "prsi": IN[6], "zmet": IN[7], "zmeti": IN[8], "lat_r": ST[7], "raincv": IN[9],
                        "rainncv": IN[10], "rublten": zl(), "rvblten": zl(), "rthblten": zl()},
                       {"rdzw": ST[5], "dzu": ST[6], "LATS": ST[8], "DAYS": ST[9], "ABSMF": ST[10]},
                       dtp=dt, amplitude=1.0, day=329.5)
        iov, _, ov, _ = self.ad.run_tl(IN, [zl(), zl(), zl()], ST, ctx, tile_cols=self.TILE_TL)
        names = ["rublten", "rvblten", "rthblten", "dudt_ngw", "dvdt_ngw", "dtdt_ngw", "dked", "zngw"]
        got = iov + ov
        diff = sum(_bytes_differ(getattr(rel, n), got[i]) for i, n in enumerate(names))
        return diff, int(sum(getattr(rel, n).nbytes for n in names))

    def dot(self, prec, rng, ptan, ctx_cls):
        import cupy as cp
        import numpy as np
        dt_ = cp.float64 if prec == "f64" else cp.float32
        a = [cp.asarray(rng.standard_normal(x.shape) * 1e-4, dt_) for x in self.IN]
        b = [cp.asarray(rng.standard_normal(x.shape) * 1e-4, dt_) for x in self.IO]
        Wio = [rng.standard_normal(x.shape) for x in self.IO]
        Wo = [rng.standard_normal((self.nz, self.nc)) for _ in range(4)] + [rng.standard_normal(self.nc)]
        _, dio, _, do = self.ad.run_tl(self.IN, self.IO, self.ST, ctx_cls(tangents=ptan, precision=prec), din_list=a,
                                       dio_list=b, tile_cols=self.TILE_TL)
        gi, gio, gp = self.ad.run_ad(self.IN, self.IO, self.ST, [cp.asarray(x, dt_) for x in Wio],
                                     [cp.asarray(x, dt_) for x in Wo], ctx_cls(precision=prec),
                                     tile_cols=self.TILE_AD)
        tp = ctx_cls(tangents=ptan, precision=prec)
        lhs = (sum(float(np.sum(Wio[i] * _h64(dio[i]))) for i in range(3))
               + sum(float(np.sum(Wo[i] * _h64(do[i]))) for i in range(5)))
        rs = sum(float(np.sum(_h64(gi[i]) * _h64(a[i]))) for i in range(len(self.IN)) if gi[i] is not None)
        rs += sum(float(np.sum(_h64(gio[i]) * _h64(b[i]))) for i in range(3))
        return lhs, rs, gp["ngw_amp"] * tp.tan("ngw_amp")


FAMILY_CLASSES = {"mynn": Mynn, "oro": Oro, "sas": Sas, "ngw": Ngw}


def _bytes_differ(a, b) -> int:
    import cupy as cp
    import numpy as np
    a = np.ascontiguousarray(cp.asnumpy(a))
    b = np.ascontiguousarray(cp.asnumpy(b))
    if a.shape != b.shape or a.dtype != b.dtype:
        return int(a.nbytes)
    return int(np.count_nonzero(a.view(np.uint8) != b.view(np.uint8)))


def gradients(start: dict, dt: float, knobs, precision: str = "f64") -> dict:
    """{family: {objective: {knob: dJ/dp}}}: the reverse of each stated scalar, one reverse a scalar, every knob of
    the family at once. The Python call the door makes; a user calls it the same way."""
    from .param_ad import ParamTLContext
    import numpy as np
    out: dict[str, dict[str, dict[str, float]]] = {}
    weights = np.ones(start["nc"])
    for fam in families_of(knobs):
        f = FAMILY_CLASSES[fam](start, dt)
        out[fam] = {}
        for obj in f.objectives():
            gp = f.reverse(obj, ParamTLContext(precision=precision), weights)
            out[fam][obj] = {k: float(gp[k]) for k in FAMILY_KNOBS[fam] if k in knobs}
        del f
    return out


def run(args: argparse.Namespace) -> int:
    """param-grad --reverse compiled: the gradients, and with --check the evaluators' own tests."""
    import cupy as cp
    import numpy as np
    from ... import ad_doors as d
    from .param_ad import ParamTLContext, PARAM_SPECS
    t0 = time.monotonic()
    out = Path(args.out)
    cards = [c for c in str(getattr(args, "cards", None) or "").split(",") if c.strip()]
    card = int(cards[0]) if cards else (int(args.card) if getattr(args, "card", None) is not None else 0)
    cp.cuda.Device(card).use()
    knobs = knobs_of(args)
    prec = precision_of(args)
    print(f"woof hex param-grad --reverse compiled (EXPERIMENTAL): {len(knobs)} scheme constant(s) of "
          f"{', '.join(families_of(knobs))}, one call of each scheme on the start's columns (not a forecast "
          f"gradient); card {card}", flush=True)
    full = load_start(args.init)
    if full["absent_as_zero"]:
        print(f"woof hex param-grad --reverse compiled: the init holds no {', '.join(full['absent_as_zero'])}; taken "
              "as zero, as the forecast starts it (named in the receipt)", flush=True)
    geometry = {"latCell": np.degrees(full["latCell"].astype(np.float64)),
                "lonCell": ((np.degrees(full["lonCell"].astype(np.float64)) + 180.0) % 360.0) - 180.0}
    cells, where = d.select_cells(geometry, getattr(args, "box", None), getattr(args, "circle", None))
    ncol = getattr(args, "columns", None)
    if ncol is not None and int(ncol) < cells.size:
        cells = cells[np.unique(np.linspace(0, cells.size - 1, int(ncol), dtype=np.int64))]
        where += f", {cells.size:,} columns evenly spaced"
    start = full if cells.size == full["nc"] else subset(full, cells)
    del full
    dt = float(args.dt) if getattr(args, "dt", None) else default_dt(start)
    grads = gradients(start, dt, knobs, prec)
    rec: dict[str, Any] = {
        "door": "param-grad", "reverse": "compiled", "experimental": True,
        "covers": "the gradient of stated scalars of ONE call of each scheme on the start's columns to its scheme "
                  "constants (woof.hex.ad.compiled.param_ad); not a forecast gradient",
        "grid": str(args.grid), "init": str(args.init), "region": where, "columns": int(start["nc"]),
        "levels": int(start["nz"]), "scheme_dt_s": dt, "card": card, "precision": prec, "knobs": list(knobs),
        "refused_knobs": REFUSED_KNOBS, "objectives": {f: OBJECTIVES[f] for f in grads},
        "inputs": {f: STATED_INPUTS[f] for f in grads},
        "inputs_absent_from_init_taken_as_zero": list(start.get("absent_as_zero", [])), "gradients": grads,
        "defaults": {k: float(PARAM_SPECS[k].default) for k in knobs},
    }
    passed = all(math.isfinite(v) for fam in grads.values() for obj in fam.values() for v in obj.values())
    if getattr(args, "check", False):
        seed = int(args.seed) if getattr(args, "seed", None) is not None else 1
        rng = np.random.default_rng(20261203 + seed)
        checks: dict[str, Any] = {}
        weights = np.ones(start["nc"])
        for fam in grads:
            f = FAMILY_CLASSES[fam](start, dt)
            row: dict[str, Any] = {}
            diff, total = f.primal_equal(ParamTLContext(precision=prec))
            row["primal_bytes_differ"] = diff
            row["primal_bytes"] = total
            ptan = {k: float(rng.standard_normal() * abs(PARAM_SPECS[k].default) * 1e-2) for k in f.ad.PARAM_NAMES}
            lhs, rs, rp = f.dot(prec, rng, ptan, ParamTLContext)
            rhs = rs + rp
            rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)
            row["joint_dot"] = {"lhs": lhs, "rhs_state": rs, "rhs_param": rp, "rhs": rhs, "rel": rel,
                                "bar": DOT_BARS[prec], "pass": rel <= DOT_BARS[prec]}
            row["knob_tangent_vs_reverse"] = {}
            for obj, gk in grads[fam].items():
                for k, g in gk.items():
                    tl = f.tangent(obj, ParamTLContext(tangents={k: 1.0}, precision=prec), weights)
                    r = abs(tl - g) / max(abs(tl), abs(g), 1e-300)
                    row["knob_tangent_vs_reverse"][f"{obj}/{k}"] = {"tangent": tl, "reverse": g, "rel": r,
                                                                    "pass": r <= KNOB_BARS[prec]}
            g1 = f.reverse(f.objectives()[0], ParamTLContext(precision=prec), weights)
            g2 = f.reverse(f.objectives()[0], ParamTLContext(precision=prec), weights)
            gz = f.reverse(f.objectives()[0], ParamTLContext(precision=prec), np.zeros(start["nc"]))
            row["repeat_differ"] = int(sum(g1[k] != g2[k] for k in g1))
            row["zero_in_max"] = max(abs(v) for v in gz.values())
            row["pass"] = bool(row["primal_bytes_differ"] == 0 and row["joint_dot"]["pass"]
                               and all(v["pass"] for v in row["knob_tangent_vs_reverse"].values())
                               and row["repeat_differ"] == 0 and row["zero_in_max"] == 0.0)
            checks[fam] = row
            print(f"  check {fam}: primal {diff} of {total:,} B differ from the released kernel; joint dot "
                  f"{lhs:.12e} vs {rhs:.12e} rel {rel:.3e} (bar {DOT_BARS[prec]:g}); per-knob tangent vs reverse "
                  f"worst rel {max(v['rel'] for v in row['knob_tangent_vs_reverse'].values()):.3e}; repeat "
                  f"{row['repeat_differ']}; zero {row['zero_in_max']} -> {'PASS' if row['pass'] else 'FAIL'}",
                  flush=True)
            del f
        rec["check"] = checks
        passed = passed and all(r["pass"] for r in checks.values())
    for fam, objs in grads.items():
        for obj, gk in objs.items():
            for k, g in gk.items():
                print(f"  d{obj}/d{k} = {g:+.10e}   ({fam}: {OBJECTIVES[fam][obj]}; {k} = "
                      f"{PARAM_SPECS[k].default:g})", flush=True)
    rec["passed"] = passed
    rec["verdict"] = "PASS" if passed else "FAIL"
    rec["wall_s"] = round(time.monotonic() - t0, 2)
    rec["pool_gib"] = round(cp.get_default_memory_pool().total_bytes() / 2**30, 3)
    out.mkdir(parents=True, exist_ok=True)
    (out / "receipt.json").write_text(json.dumps(rec, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"woof hex param-grad --reverse compiled: {rec['verdict']} ({len(knobs)} constant(s), {start['nc']:,} "
          f"columns, {start['nz']} levels, scheme dt {dt:g} s, {prec}{', checked' if getattr(args, 'check', False) else ''}) "
          f"-> {out / 'receipt.json'}", flush=True)
    return 0 if passed else 1
