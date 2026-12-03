# SPDX-License-Identifier: Apache-2.0
"""Gates of the gfs_v17 radiation step's twin on real columns, binary64 strict.

The forward is GfsV17Host._radiation as the forecast runs it (woof.ad.gfs_v17.radiation.step.run_forward) on a
reference-harness pool (CCPP names, (lev, col)): tangent-linear against centred finite differences per input, the
dot test, both by woof.ad.gfs_v17.check.slot_gates; then the carried heating: the radiation step followed by
dcyc2t3 at two later physics steps (the heating it left reused with each step's own zenith-angle scaling), TL
against FD and the dot test through all three.

The differences are taken on THE FORWARD THE TANGENT LINEARISES: the host's step with the McICA subcolumn masks of
the unperturbed step handed back to every perturbed run (woof.ad.gfs_v17.radiation.step.HeldSampling).  A forward
that samples again is a staircase in every input that moves the cloud fraction (temperature, pressure, vapour, the
condensates): on 2,048 real 60 km columns it left 915 of 916 daytime columns as switch columns of air temperature
-> surface shortwave, so the pair was judged on the one column left.  With the sampling held every cloudy column is
judged at every size.  The same gates on the forward that samples again are run too and written beside
(``slot_free_sampling``, with what they leave unjudged); ``--free-sampling-only`` gives the old receipt.

Air temperature is perturbed INSIDE each word's interval of the saturation vapour pressure table.  The table
(woof.core.gfs_radiation.fpvs_table, as GFS's fpvs) is piecewise linear with a knot every 0.02 K, and relative
humidity (so the aerosol optics and the cloud fraction) reads it: a direction of the temperature's own size (the
gates' default, 288 K) crosses a knot in every word at every size that binary64 differences resolve, which made
every daytime column a switch column of air temperature -> shortwave.  The direction's size at a word is its
room to the nearest knot (:func:`table_room`), so no size steps over one; the tangent is linear, so the Jacobian
it is tested on is the same.  ``--temperature-direction-of-its-size`` gives the default direction back.

THE TRACERS ONE AT A TIME (``tracer_rows``).  The slot gates take a column out of the word rule when any word of
the perturbed array is zero, and a tracer array has a zero somewhere in every column: by themselves they cannot
see a condensate's words.  For vapour, each condensate and ozone, two more rows are written.  IN CLOUD: only the
tracer's words that are not zero move, each by its own size (none crosses zero), with the tie excuse off for the
tracer array: the forward is smooth along the direction and the word rule judges every column.  HOLDS NONE: only
the zero words move; the step's rule (woof.ad.gfs_v17.radiation.step: a level that holds none of a condensate
is held at none) says the tangent is exactly zero for every output, and the row fails if one word is not; how
far the forward moves on the adding side is written beside it.  (For cloud water and cloud ice the row takes the
zero words of levels with no convective condensate either: where there is some, the level's path is not none and
the forward is smooth through the tracer's zero; those words are counted.)  A pair the word rule calls wrong is
then looked at once more (``steadiness``): the tangent at the word is formed again with the column's tracer
moved by 1e-4 of itself either way.  Where both moved tangents agree with the centred difference ten times better
than the tangent at the point does, the tangent is not steady at the point: the shortwave two-stream's
k mu0 = 1 point, where the reference solver divides by 1 - (k mu0)^2 and the derivative carries the rounding of
its own intermediate values.  The pair still fails; the row says which it is.  ``--no-tracer-rows`` skips them.

The size ladder is in half decades down to 1e-5: a pair whose tangent is weak beside its output (snow on sea ice
-> downwelling longwave, 2e-3 beside 400 W m-2) has less than a decade between the centred difference's
truncation and its rounding, and the gates' Richardson estimate needs two resolved sizes.

  python tools/ad_gfs_v17/check_radiation_step.py POOL.nc OUT.json [--carried] [--taylor] [--repeat]
      [--snow-on-ice MM] [--inputs A,B] [--no-free-sampling | --free-sampling-only]
      [--temperature-direction-of-its-size] [--sizes A,B] [--no-tracer-rows]

"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timedelta


ON_ZERO_SWITCH = {
    "surface_snow_thickness_water_equivalent_over_ice": "snow on sea ice: the snodi > 0 branch of setalb/setemis",
    "surface_snow_area_fraction_over_ice": "snow cover on sea ice: the sncovr_ice > 0 branch of setemis",
}


def field_seed(name: str) -> int:
    """The seed of a field's draw in the repeat check: the same in every process and on every machine. (Python's
    hash of a string is salted per process: two processes gave 457 and 408 for one field, so a repeat receipt could
    not be drawn again.)"""
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little") % 1000


def _start(pool):
    import cupy as cp
    a = cp.asnumpy(pool["date_and_time_at_model_initialization_in_iso_order"]).astype(int)
    return datetime(int(a[0]), int(a[1]), int(a[2]), int(a[4]) if a[3] == 0 else int(a[3]))


def prepare(path):
    """The pool, the radiation context, the TEMPO radii and the land albedo first guess the host starts from."""
    import cupy as cp
    from woof.ad.gfs_v17.columns import load_pool
    from woof.ad.gfs_v17.radiation import step as RS
    pool = load_pool(path)
    nlev, ncol = pool["air_temperature"].shape
    lat = pool["latitude"][None, :]
    k = cp.arange(nlev, dtype=cp.float64)[:, None]
    # radii as TEMPO hands them (microns), varied so no two columns tie
    for (_, n), base in zip(RS.RADII, (9.0, 30.0, 60.0)):
        pool[n] = base * (1.0 + 0.25 * cp.cos(3.0 * lat) * cp.sin(0.3 * k + 1.0))
    for n, v in (("surface_albedo_direct_visible_over_land", 0.2), ("surface_albedo_diffuse_visible_over_land", 0.2),
                 ("surface_albedo_direct_NIR_over_land", 0.3), ("surface_albedo_diffuse_NIR_over_land", 0.3)):
        a = pool[n]
        a[...] = cp.where(a == 0.0, v, a)
    start = _start(pool)
    valid, dt = RS.RadiationStep.context_from_pool(pool, start)
    pool["__radiation_context__"] = {"start_time": start, "valid": valid, "dt": dt, "cells": None, "nmesh": None,
                                     "radiation_data": None}
    return pool


#: the trajectory's McICA masks, handed to every run of :func:`binding` (None: every run samples again)
SAMPLING = {"hold": None}

#: air temperature perturbed inside each word's interval of the saturation vapour pressure table
ROOM = {"on": True}
#: evaluate sw_2stream direct-beam terms near |1 - k mu0| < 1/64 via the algebraically identical
#: factored form in gfs_rad_sw_beam.cuh during FD probing (removes ~eps/|1 - k mu0| cancellation
#: noise that otherwise leaves air_temperature -> shortwave heating below binary64 resolution)
BEAM = {"factored": True}

#: condensate rows of tracer_concentration as GfsV17Host._radiation hands them to the cloud optics
CONDENSATES = (("cloud water", 1), ("rain", 2), ("cloud ice", 3), ("snow", 4))
#: under this mixing ratio a 20 hPa layer's cloud optical depth is under the binary64 epsilon (the optics' guard)
TRACE = 1.0e-20


def binding(state, ctx):
    from woof.ad.gfs_v17.radiation import step as RS
    f = state.fields
    RS.run_forward(f, ctx=f["__radiation_context__"], radii={n: f[n] for _, n in RS.RADII},
                   sampling=SAMPLING["hold"], factored_sw_beam=BEAM["factored"])


def hold_sampling(pool):
    """Record the unperturbed step's McICA masks (on a copy of ``pool``) and hand them to every later run."""
    from woof.ad.gfs_v17.check import deep_copy
    from woof.ad.gfs_v17.radiation import step as RS
    hold = RS.HeldSampling()
    f = deep_copy(pool)
    RS.run_forward(f, ctx=f["__radiation_context__"], radii={n: f[n] for _, n in RS.RADII}, sampling=hold)
    SAMPLING["hold"] = hold
    return hold


def table_room(pool):
    """Kelvin from each air-temperature word to the nearest knot of the saturation vapour pressure table (the
    forward's own table and index: gfs_rrtmgp.cu fpvs_d, xj = c1xpvs + c2xpvs t clipped to the table)."""
    import cupy as cp
    from woof.core.gfs_radiation import fpvs_table
    _, c1, c2, nx = fpvs_table()
    xj = cp.clip(c1 + c2 * pool["air_temperature"], 1.0, float(nx))
    fr = xj - cp.floor(xj)
    return cp.minimum(fr, 1.0 - fr) / c2


#: a standard normal draw over a pool's words stays under this (2,048 x 55 words: about 4.6)
DRAW_BOUND = 6.0


#: the tracer rows: (name, row of tracer_concentration)
TRACERS = (("vapour", 0), ("cloud water", 1), ("rain", 2), ("cloud ice", 3), ("snow", 4), ("ozone", 9))


def tracer_rows(pool, sizes, classes=None, seed=5):
    """Each tracer by itself: its nonzero words nudged by their own size with the tie excuse off (IN CLOUD), and
    its zero words nudged (HOLDS NONE: the tangent must be exactly zero).  Returns {name: {...}}."""
    import cupy as cp
    import woof.ad.gfs_v17.check as CK
    from woof.ad.gfs_v17.check import deep_copy, slot_gates
    from woof.ad.gfs_v17.pool import DerivPool, pool_shapes, snapshot
    from woof.ad.gfs_v17.radiation import step as RS
    from woof.core import gfs_group as G
    from woof.core import gfs_v17_bind as B
    from woof.core.gfs_state import GfsState
    trc = "tracer_concentration"
    pre = deep_copy(pool)
    base = deep_copy(pool)
    binding(GfsState(fields=base), None)
    shapes = pool_shapes(base)
    rs = RS.RadiationStep()
    snap = snapshot(pre, rs.reads)
    outs = [o for o in RS.OUTPUTS if B.get(base, o) is not None]
    ctx = G.StepContext(dt=float(pool["timestep_for_physics"]), kdt=1, extra={})
    o_dir, o_ties = CK._dir, CK._ties
    rng = cp.random.default_rng(seed + 100)
    res = {}
    cnvw = B.get(pre, "convective_cloud_condensate_mixing_ratio")
    import re
    for name, j in TRACERS:
        x = pre[trc][j]
        row = {"words": int(x.size), "zero_words": int(cp.sum(x == 0.0))}
        none = x == 0.0
        if j in (1, 3) and cnvw is not None:
            # cloud water, cloud ice: the level's path also holds its share of the convective condensate
            none = none & (cnvw == 0.0)
            row["zero_words_with_convective_condensate"] = int(cp.sum((x == 0.0) & (cnvw != 0.0)))

        def _dir(a, j=j):
            d = o_dir(a)
            if getattr(a, "ndim", 0) == 3:
                af = cp.asarray(a, dtype=cp.float64)
                m = cp.zeros_like(d)
                m[j] = cp.where(af[j] != 0.0, cp.abs(af[j]), 0.0)
                return m
            return d

        def _ties(a):
            return cp.zeros(a.shape[-1], dtype=bool) if getattr(a, "ndim", 0) == 3 else o_ties(a)
        CK._dir, CK._ties = _dir, _ties
        try:
            tw = RS.RadiationStep()
            tw.inputs_for = lambda f: (trc,)
            r = slot_gates(binding, tw, pre, ctx, sizes=sizes, seed=seed, classes=classes)
        finally:
            CK._dir, CK._ties = o_dir, o_ties
        wrong = r.get("pairs_with_wrong_words", [])
        row["in_cloud"] = {"tl_vs_fd_worst_dev": r["tl_vs_fd_worst_dev"],
                           "pairs_with_wrong_words": len(wrong), "wrong": [str(w)[:600] for w in wrong[:6]],
                           "pairs_with_counted_wrong_words": len(r.get("pairs_with_counted_wrong_words", [])),
                           "unresolved_pairs_off_pointwise": len(r.get("unresolved_pairs_off_pointwise", [])),
                           "switch_columns": r["switch_columns"], "dot": r.get("dot", {}).get("rel")}
        row["in_cloud"]["holds"] = bool(r["tl_vs_fd_worst_dev"] <= 1e-6 and not wrong)
        if wrong:
            # is the tangent steady at the words called wrong?  the gate's own direction, the column's tracer moved
            xf = cp.asarray(pre[trc], dtype=cp.float64)
            m = cp.zeros_like(xf)
            m[j] = cp.where(xf[j] != 0.0, cp.abs(xf[j]), 0.0)
            vdir = cp.random.default_rng(seed).standard_normal(xf.shape) * cp.where(
                cp.isfinite(xf) & (cp.abs(xf) < 1.0e20), m, 0.0)
            notes = []
            for w in wrong[:4]:
                txt = str(w)
                mo = re.search(r"-> (\w+):", txt)
                mc = re.search(r"column (\d+), word (\d+): tangent ([-+0-9.e]+), centred differences ([-+0-9.e]+)", txt)
                if not (mo and mc) or mo.group(1) not in shapes or len(shapes[mo.group(1)]) != 1:
                    continue
                out, c, fdv = mo.group(1), int(mc.group(1)), float(mc.group(4))
                tans = []
                for shift in (0.0, 1e-4, -1e-4):
                    ps = deep_copy(pre)
                    ps[trc][j][:, c] *= (1.0 + shift)
                    d = DerivPool(shapes)
                    d(trc)[...] = vdir
                    rs.tl(snapshot(ps, rs.reads), d)
                    tans.append(float(d(out)[c]))
                gap0 = abs(tans[0] - fdv)
                unsteady = bool(max(abs(tans[1] - fdv), abs(tans[2] - fdv)) < 0.1 * gap0)
                notes.append({"output": out, "column": c, "centred_difference": fdv, "tangent_at_the_point": tans[0],
                              "tangent_with_the_column_moved_by_plus_and_minus_1e-4": tans[1:],
                              "the_tangent_is_not_steady_at_the_point": unsteady})
            row["in_cloud"]["steadiness"] = notes
        if int(cp.sum(none)):
            row["zero_words_held"] = int(cp.sum(none))
            v = cp.zeros_like(pre[trc])
            v[j] = cp.where(none, rng.standard_normal(x.shape) * o_dir(pre[trc])[j], 0.0)
            d = DerivPool(shapes)
            d(trc)[...] = v
            rs.tl(snap, d)
            tmax = max(float(cp.abs(d(o)).max()) for o in outs)
            # the adjoint's side of the rule: a seed on every output gives nothing back at those words
            a = DerivPool(shapes)
            for o in outs:
                a(o)[...] = rng.standard_normal(shapes[o])
            rs.ad(snap, a)
            amax = float(cp.abs(cp.where(none, a(trc)[j], 0.0)).max())
            h = 1e-4
            xp, xm = deep_copy(pre), deep_copy(pre)
            xp[trc][...] += h * v
            xm[trc][...] -= h * v
            binding(GfsState(fields=xp), None)
            binding(GfsState(fields=xm), None)
            up = sum(float(cp.sum(((B.get(xp, o) - B.get(base, o)) / h) ** 2)) for o in outs) ** 0.5
            dn = sum(float(cp.sum(((B.get(base, o) - B.get(xm, o)) / h) ** 2)) for o in outs) ** 0.5
            row["holds_none"] = {"tangent_max_abs": tmax, "adjoint_max_abs_at_those_words": amax,
                                 "holds": bool(tmax == 0.0 and amax == 0.0),
                                 "forward_one_sided_norms_at_1e-4": [up, dn]}
        res[name] = row
    return res


def condensate_words(pool):
    """Words of each condensate the cloud optics hold on a guard: exactly zero (no cloud optics there) and traces
    under :data:`TRACE` (the optics' epsilon branch).  The tangent there is the guard's branch; the gates count
    such columns as ties."""
    import cupy as cp
    tr = pool["tracer_concentration"]
    out = {}
    for name, j in CONDENSATES:
        x = tr[j]
        out[name] = {"words": int(x.size), "zero": int(cp.sum(x == 0.0)),
                     "trace_under_1e-20": int(cp.sum((x > 0.0) & (x < TRACE))),
                     "negative": int(cp.sum(x < 0.0)),
                     "columns_with_a_trace": int(cp.sum(cp.any((x > 0.0) & (x < TRACE), axis=0)))}
    return out


def carried(pool, sizes, seed=11):
    """Radiation step, then dcyc2t3 at the next two physics steps (clock advanced as GfsV17Host._clock does): the
    reused heating's TL against FD and the dot test through the chain."""
    import cupy as cp
    from woof.ad.gfs_v17.check import _dir, _dot_forms, deep_copy
    from woof.ad.gfs_v17.pool import DerivPool, pool_shapes, snapshot
    from woof.ad.gfs_v17.radiation import slots as S
    from woof.ad.gfs_v17.radiation import step as RS
    from woof.core import gfs_group as G
    from woof.core import gfs_v17_bind as B
    from woof.core.gfs_state import GfsState
    nlev, ncol = pool["air_temperature"].shape
    binder = B.GfsV17Bindings(ncol, nlev, numerics="strict")
    dcyc = binder.bindings()["dcyc2t3"]
    rs, dc = RS.RadiationStep(), S.Dcyc2t3()
    dt = float(pool["timestep_for_physics"])

    def advance(f, j):
        f["forecast_utc_hour"] = float(pool["forecast_utc_hour"]) + j * dt / 3600.0

    def forward(f, keep=None):
        ctx = G.StepContext(dt=dt, kdt=1, extra={"dtf": dt})
        binding(GfsState(fields=f), ctx)
        out = []
        for j in (1, 2):
            advance(f, j)
            if keep is not None:
                keep.append(snapshot(f, dc.reads))
            f["tendency_of_air_temperature"][...] = 0.0
            dcyc(GfsState(fields=f), ctx)
            out.append(f["tendency_of_air_temperature"].copy())
        return out

    pre = deep_copy(pool)
    snap0 = snapshot(pre, rs.reads)
    snap0["__radiation_context__"] = pre["__radiation_context__"]
    for _, n in RS.RADII:
        snap0[n] = pre[n].copy()
    base = deep_copy(pre)
    snaps = []
    forward(base, keep=snaps)
    shapes = pool_shapes(base)
    shapes.pop("__own__", None)
    shapes["__own__"] = frozenset()
    rng = cp.random.default_rng(seed)
    ins = ["air_temperature", "tracer_concentration", "surface_skin_temperature", "air_pressure"]
    v = DerivPool(shapes)
    for n in ins:
        v(n)[...] = rng.standard_normal(B.get(pre, n).shape) * _dir(B.get(pre, n)) * 0.1
    if ROOM["on"]:
        lim = 0.8 * table_room(pre) / max(sizes)
        v("air_temperature")[...] = cp.clip(v("air_temperature"), -lim, lim)

    def tl(d):
        rs.tl(snap0, d)
        for s in snaps:
            d("tendency_of_air_temperature")[...] = 0.0
            dc.tl(s, d)
            d.setdefault("__ten__", []).append(d("tendency_of_air_temperature").copy())
        return d

    def ad(a):
        for s in reversed(snaps):
            dc.ad(s, a)
            a("tendency_of_air_temperature")[...] = 0.0
        rs.ad(snap0, a)
        return a
    v0 = v.copy()
    d = tl(v.copy())
    tens = d.pop("__ten__")
    res = {"chain": ["GFS_radiation", "dcyc2t3 (step +1)", "dcyc2t3 (step +2)"], "inputs": ins, "by_step": []}
    import numpy as np
    eps = np.finfo(np.float64).eps
    fds = {}
    for h in sizes:
        xp, xm = deep_copy(pre), deep_copy(pre)
        for n, dv in v0.items():
            xp[n][...] += h * dv
            xm[n][...] -= h * dv
        fp, fm = forward(xp), forward(xm)
        fds[h] = [((a - b) / (2 * h), cp.maximum(cp.abs(a), cp.abs(b))) for a, b in zip(fp, fm)]
    for j, tt in enumerate(tens):
        # judged as the slot gates judge: points where FD and TL differ beyond 1e-6 of their size plus FD's own
        # rounding are on a switch (McICA masks, bins): counted by column, and the ratio is read off them
        row = {"step": j + 1, "by_size": []}
        tn2 = float(cp.sum(tt * tt))
        best = None
        for h in sizes:
            fd, ymag = fds[h][j]
            tol = 1e-6 * cp.maximum(cp.abs(fd), cp.abs(tt)) + 64 * eps * ymag / h + 1e-300
            badp = cp.abs(fd - tt) > tol
            good = ~badp
            tg, fg = tt * good, fd * good
            tgg = float(cp.sum(tg * tg))
            r_off = float(cp.sum(fg * tg)) / tgg if tgg > 0 else None
            noise = float(cp.sqrt(cp.sum(ymag * ymag))) * eps / h
            ent = {"h": h, "ratio": float(cp.sum(fd * tt)) / max(tn2, 1e-300), "ratio_off_switch": r_off,
                   "switch_columns": int(cp.sum(cp.any(badp, axis=0))), "resolved": bool(tn2 ** 0.5 > 1e6 * noise)}
            row["by_size"].append(ent)
            if ent["resolved"] and r_off is not None and (best is None or abs(r_off - 1) < best["dev"]):
                best = {"dev": abs(r_off - 1), "h": h, "switch_columns": ent["switch_columns"]}
        row["tl_norm"] = tn2 ** 0.5
        row["best"] = best
        res["by_step"].append(row)
    # dot: seed every output the chain leaves (the step's outputs, the two tendencies) through the chain
    w = DerivPool(shapes)
    for n in RS.OUTPUTS + ("tendency_of_air_temperature", "process_split_cumulative_tendency_of_air_temperature"):
        if n in shapes:
            w(n)[...] = rng.standard_normal(shapes[n])
    w0 = w.copy()

    def tl_full(x):
        y = tl(x)
        y.pop("__ten__", None)
        return y
    res["dot"] = _dot_forms(tl_full, ad, v0, w0)
    return res


def taylor(pool, hs=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7), seed=21, inputs=None):
    """Taylor remainder of the radiation step: E(h) = F(x + h v) - F(x) - h TL v over every output, one direction over
    every input.  Off the switch points (where FD at h = 1e-6 and TL differ beyond the gates' tolerance: McICA masks,
    bins, held branches; counted) E must fall 100-fold per 10-fold h (second order); also given on all points."""
    import cupy as cp
    import numpy as np
    from woof.ad.gfs_v17.check import _dir, deep_copy
    from woof.ad.gfs_v17.pool import DerivPool, pool_shapes, snapshot
    from woof.ad.gfs_v17.radiation import step as RS
    from woof.core import gfs_v17_bind as B
    from woof.core.gfs_state import GfsState
    eps = np.finfo(np.float64).eps
    rs = RS.RadiationStep()
    pre = deep_copy(pool)
    base = deep_copy(pool)
    binding(GfsState(fields=base), None)
    snap = snapshot(pre, rs.reads)
    shapes = pool_shapes(base)
    rng = cp.random.default_rng(seed)
    v = DerivPool(shapes)
    for n in (inputs or RS.INPUTS):
        x = B.get(pre, n)
        if x is None or n in ON_ZERO_SWITCH:
            continue
        v(n)[...] = cp.clip(rng.standard_normal(x.shape), -2.5, 2.5) * _dir(x) * 1e-2
    if ROOM["on"] and "air_temperature" in v:
        lim = 0.8 * table_room(pre) / max(hs)
        v("air_temperature")[...] = cp.clip(v("air_temperature"), -lim, lim)
    v0 = v.copy()
    d = v.copy()
    rs.tl(snap, d)
    outs = [o for o in RS.OUTPUTS if B.get(base, o) is not None]

    def run(h):
        xp = deep_copy(pre)
        for n, dv in v0.items():
            B.get(xp, n)[...] += h * dv
        binding(GfsState(fields=xp), None)
        return xp
    xp6, xm6 = run(1e-6), run(-1e-6)
    off = {}
    nsw = 0
    for o in outs:
        fd = (B.get(xp6, o) - B.get(xm6, o)) / 2e-6
        t = d(o)
        ymag = cp.maximum(cp.abs(B.get(xp6, o)), cp.abs(B.get(xm6, o)))
        bad = cp.abs(fd - t) > 1e-6 * cp.maximum(cp.abs(fd), cp.abs(t)) + 64 * eps * ymag / 1e-6 + 1e-300
        bad = bad.reshape(-1, bad.shape[-1]).any(axis=0)
        off[o] = ~bad
        nsw = max(nsw, int(cp.sum(bad)))
    rows = []
    for h in hs:
        xp = run(h)
        e_all = e_off = 0.0
        for o in outs:
            e = (B.get(xp, o) - B.get(base, o) - h * d(o))
            e2 = e.reshape(-1, e.shape[-1])
            e_all += float(cp.sum(e2 * e2))
            e_off += float(cp.sum((e2 * off[o]) ** 2))
        rows.append({"h": h, "E_all": e_all ** 0.5, "E_off_switch": e_off ** 0.5})
    for a, b in zip(rows, rows[1:]):
        b["fall_all"] = a["E_all"] / max(b["E_all"], 1e-300)
        b["fall_off_switch"] = a["E_off_switch"] / max(b["E_off_switch"], 1e-300)
    return {"rows": rows, "switch_columns_max_over_outputs": nsw}


def main(argv=None):
    import cupy as cp
    from woof.ad.gfs_v17.check import deep_copy, slot_gates
    from woof.ad.gfs_v17.radiation import step as RS
    from woof.core import gfs_group as G
    ap = argparse.ArgumentParser()
    ap.add_argument("pool")
    ap.add_argument("out")
    ap.add_argument("--carried", action="store_true")
    ap.add_argument("--taylor", action="store_true")
    ap.add_argument("--taylor-inputs", default=None, help="comma list: the Taylor direction over these inputs only")
    ap.add_argument("--repeat", action="store_true")
    ap.add_argument("--sizes", default="1e-2,3e-3,1e-3,3e-4,1e-4,3e-5,1e-5,1e-6,1e-7")
    ap.add_argument("--temperature-direction-of-its-size", action="store_true",
                    help="air temperature perturbed by its own size (crosses the saturation table's knots)")
    ap.add_argument("--snow-on-ice", type=float, default=None,
                    help="put this much snow (mm water) on every sea-ice column without any, to gate the snow branch")
    ap.add_argument("--inputs", default=None, help="comma list: gate only these inputs")
    ap.add_argument("--no-tracer-rows", action="store_true",
                    help="skip the tracers one at a time (in-cloud words, and the words that hold none)")
    ap.add_argument("--no-free-sampling", action="store_true",
                    help="skip the second run of the slot gates on the forward that samples McICA again")
    ap.add_argument("--raw-sw-beam", action="store_true",
                    help="use unfactored 1/(1-(k mu0)^2) direct-beam terms in FD probe (reproduces cancellation floor)")
    ap.add_argument("--free-sampling-only", action="store_true",
                    help="every forward samples McICA again (the receipt before the sampling was held)")
    a = ap.parse_args(argv)
    sizes = tuple(float(x) for x in a.sizes.split(","))
    pool = prepare(a.pool)
    ROOM["on"] = not a.temperature_direction_of_its_size
    BEAM["factored"] = not a.raw_sw_beam
    if a.snow_on_ice is not None:
        n = "surface_snow_thickness_water_equivalent_over_ice"
        icy = pool["sea_ice_area_fraction_of_sea_area_fraction"] >= 0.15
        pool[n][...] = cp.where(icy & (pool[n] == 0.0), a.snow_on_ice, pool[n])
    t0 = time.time()
    rep = {"pool": a.pool, "columns": int(pool["air_temperature"].shape[1]),
           "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "numerics": "strict binary64",
           "context": {k: str(v) for k, v in pool["__radiation_context__"].items()}}
    twin = RS.RadiationStep()
    if a.inputs:
        keep = tuple(a.inputs.split(","))
        twin.inputs_for = lambda f, keep=keep: keep
    rep["snow_on_ice_mm"] = a.snow_on_ice
    rep["condensate_words_on_a_guard"] = condensate_words(pool)
    if a.free_sampling_only:
        SAMPLING["hold"] = None
        rep["sampling"] = "every forward samples McICA again"
    else:
        hold = hold_sampling(pool)
        rep["sampling"] = ("McICA masks of the unperturbed step held in every perturbed forward "
                           f"({len(hold.masks)} mask launches)")
    if BEAM["factored"]:
        # Measure exact base value difference between raw binary64 forward and factored-beam FD forward
        _f_raw, _f_fac = deep_copy(pool), deep_copy(pool)
        RS.run_forward(_f_raw, ctx=_f_raw["__radiation_context__"], radii={n: _f_raw[n] for _, n in RS.RADII},
                       sampling=SAMPLING["hold"], factored_sw_beam=False)
        RS.run_forward(_f_fac, ctx=_f_fac["__radiation_context__"], radii={n: _f_fac[n] for _, n in RS.RADII},
                       sampling=SAMPLING["hold"], factored_sw_beam=True)
        _k_htr = "tendency_of_air_temperature_due_to_shortwave_heating_on_radiation_timestep"
        _k_dsw = "surface_downwelling_shortwave_flux_on_radiation_timestep"
        rep["sw_beam_fd"] = {
            "factored": True,
            "mode": "factored direct-beam (gfs_rad_sw_beam.cuh for |1 - k mu0| < 1/64)",
            "base_max_abs_diff_htrsw": float(cp.max(cp.abs(_f_fac[_k_htr] - _f_raw[_k_htr]))),
            "base_max_abs_diff_sfcdsw": float(cp.max(cp.abs(_f_fac[_k_dsw] - _f_raw[_k_dsw]))),
        }
    else:
        rep["sw_beam_fd"] = {
            "factored": False,
            "mode": "raw unfactored 1/(1-(k mu0)^2)",
        }
    ctx =G.StepContext(dt=float(pool["timestep_for_physics"]), kdt=1, extra={})
    pre = deep_copy(pool)
    # Snow on sea ice enters the albedo and emissivity through "snow > 0" branches; a column with none sits on that
    # switch (the linearisation holds the no-snow branch; FD steps into the other).  Those words are not perturbed
    # and their columns are COUNTED here, as switch columns of that input; every other word is gated.
    on_switch = {}
    masked = {}
    for n in ON_ZERO_SWITCH:
        x = pre.get(n)
        if x is not None:
            icy = pre["sea_ice_area_fraction_of_sea_area_fraction"] >= 0.15
            on_switch[n] = {"why": ON_ZERO_SWITCH[n], "columns": int(cp.sum(icy & (x == 0.0))),
                            "ice_columns": int(cp.sum(icy))}
            masked[id(x)] = x
    import woof.ad.gfs_v17.check as CK
    orig_dir = CK._dir

    room = table_room(pre) / (DRAW_BOUND * max(sizes)) if ROOM["on"] else None
    air_t = pre["air_temperature"]
    rep["air_temperature_direction"] = (
        "its own size" if room is None else
        "inside each word's interval of the saturation vapour pressure table: at most "
        f"{float(room.max()):.3e} K a unit of the draw, median {float(cp.median(room)):.3e} K; "
        f"{int(cp.sum(room == 0.0))} words on a knot are not perturbed")

    def _dir(x):
        d = orig_dir(x)
        if room is not None and x is air_t:
            return cp.minimum(d, room)
        return cp.where(x == 0.0, 0.0, d) if id(x) in masked else d
    CK._dir = _dir
    try:
        r = slot_gates(binding, twin, pre, ctx, sizes=sizes, seed=5,
                       classes=cp.asnumpy(pool["column_class"]) if "column_class" in pool else None)
    finally:
        CK._dir = orig_dir
    r["on_switch_inputs_counted"] = on_switch
    rep["slot"] = r
    if not (a.free_sampling_only or a.no_free_sampling):
        # the same gates with every forward sampling again: what that leaves unjudged, beside the verdict
        held = SAMPLING["hold"]
        SAMPLING["hold"] = None
        CK._dir = _dir
        try:
            rf = slot_gates(binding, twin, pre, ctx, sizes=sizes, seed=5,
                            classes=cp.asnumpy(pool["column_class"]) if "column_class" in pool else None)
        finally:
            CK._dir = orig_dir
            SAMPLING["hold"] = held
        rep["slot_free_sampling"] = rf

    if not a.no_tracer_rows:
        rep["tracer_rows"] = tracer_rows(pool, sizes,
                                         classes=cp.asnumpy(pool["column_class"]) if "column_class" in pool else None)

    def dump():
        rep["wall_s"] = time.time() - t0
        with open(a.out, "w") as fh:
            json.dump(rep, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    dump()
    if a.carried:
        rep["carried"] = carried(pool, sizes=(1e-3, 1e-4, 1e-5, 1e-6))
        dump()
    if a.taylor:
        rep["taylor"] = taylor(pool, inputs=tuple(a.taylor_inputs.split(",")) if a.taylor_inputs else None)
        dump()
        print("taylor", json.dumps(rep["taylor"]))
    if a.repeat:
        # repeatable: the tangent and the adjoint twice on the same record, word for word
        from woof.ad.gfs_v17.pool import DerivPool, pool_shapes, snapshot
        tw = RS.RadiationStep()
        snap = snapshot(pool, tw.reads)
        sh = pool_shapes(pool)
        outs = []
        seeds = {}
        for mode in ("tl", "ad", "tl", "ad"):
            p = DerivPool(sh)
            for n in (RS.INPUTS if mode == "tl" else RS.OUTPUTS):
                if n in sh:
                    seeds[n] = field_seed(n)
                    p(n)[...] = cp.random.default_rng(seeds[n]).standard_normal(sh[n])
            getattr(tw, mode)(snap, p)
            outs.append(p)
        same = all(bool(cp.array_equal(outs[0][k], outs[2][k])) for k in outs[0]) and \
            all(bool(cp.array_equal(outs[1][k], outs[3][k])) for k in outs[1])
        z = DerivPool(sh)
        tw.tl(snap, z)
        zero_tl = all(float(cp.abs(v).max()) == 0.0 for v in z.values())
        z = DerivPool(sh)
        tw.ad(snap, z)
        zero_ad = all(float(cp.abs(v).max()) == 0.0 for v in z.values())
        rep["repeat"] = {"tl_ad_twice_bitwise_equal": same, "zero_in_zero_out_tl": zero_tl,
                         "zero_in_zero_out_ad": zero_ad, "field_seeds": seeds}
        dump()
        print("repeat", rep["repeat"])
    for name, row in rep.get("tracer_rows", {}).items():
        ic, hn = row["in_cloud"], row.get("holds_none")
        print(f"tracer row {name}: in cloud worst {ic['tl_vs_fd_worst_dev']:.3e}, pairs with wrong words "
              f"{ic['pairs_with_wrong_words']}, counted {ic['pairs_with_counted_wrong_words']}, unresolved "
              f"{ic['unresolved_pairs_off_pointwise']}: {'HOLDS' if ic['holds'] else 'FAILS'}"
              + ("" if hn is None else
                 f"; holds none ({row['zero_words_held']} words"
                 + (f", {row['zero_words_with_convective_condensate']} more with convective condensate not in the row"
                    if row.get("zero_words_with_convective_condensate") else "")
                 + f"): tangent max {hn['tangent_max_abs']:.3e}, adjoint max "
                 f"{hn['adjoint_max_abs_at_those_words']:.3e}: {'HOLDS' if hn['holds'] else 'FAILS'} (the forward "
                 f"moves {hn['forward_one_sided_norms_at_1e-4'][0]:.3e} / {hn['forward_one_sided_norms_at_1e-4'][1]:.3e} "
                 "on its two sides)"))
        for w in ic["wrong"][:2]:
            print("    wrong:", w[:420])
        for n in ic.get("steadiness", []):
            print(f"    steadiness, {n['output']} column {n['column']}: tangent at the point "
                  f"{n['tangent_at_the_point']:.7e}, with the column's tracer moved by +1e-4 and -1e-4 "
                  f"{n['tangent_with_the_column_moved_by_plus_and_minus_1e-4'][0]:.7e} and "
                  f"{n['tangent_with_the_column_moved_by_plus_and_minus_1e-4'][1]:.7e}, centred difference "
                  f"{n['centred_difference']:.7e}: "
                  + ("the tangent is NOT STEADY at the point (the two-stream's k mu0 = 1 point)"
                     if n["the_tangent_is_not_steady_at_the_point"] else "the tangent is steady: a term of the twin"))
    worst = sorted(((p.get("best", {}).get("dev", float("nan")), p["input"], p["output"]) for p in r["pairs"]
                    if "best" in p and p["best"]["dev"] == p["best"]["dev"]), reverse=True)[:12]
    print("sampling:", rep["sampling"])
    print("air temperature direction:", rep["air_temperature_direction"])
    print("condensate words on a guard:", json.dumps(rep["condensate_words_on_a_guard"]))
    print("TL vs FD worst |ratio-1| off switch:", f"{r['tl_vs_fd_worst_dev']:.3e}", "switch columns",
          r["switch_columns"], "unresolved off-pointwise", len(r.get("unresolved_pairs_off_pointwise", [])),
          "pairs with wrong words", len(r.get("pairs_with_wrong_words", [])))
    if "slot_free_sampling" in rep:
        rf = rep["slot_free_sampling"]
        print("  beside it, every forward sampling again: worst", f"{rf['tl_vs_fd_worst_dev']:.3e}", "switch columns",
              rf["switch_columns"], "unresolved off-pointwise", len(rf.get("unresolved_pairs_off_pointwise", [])),
              "pairs with wrong words", len(rf.get("pairs_with_wrong_words", [])))
    for w in worst:
        print(f"  {w[0]:.3e}  {w[1]} -> {w[2]}")
    print("dot", json.dumps(r.get("dot", {}), default=str)[:400])
    print("on switch, counted:", json.dumps(on_switch))
    print("unresolved off-pointwise:", r.get("unresolved_pairs_off_pointwise", [])[:40])
    if "carried" in rep:
        for row in rep["carried"]["by_step"]:
            print("carried step", row["step"], "tl norm", row["tl_norm"], "best", row["best"],
                  [(e["h"], e["ratio_off_switch"], e["switch_columns"], e["resolved"]) for e in row["by_size"]])
        print("carried dot", json.dumps(rep["carried"]["dot"], default=str)[:300])
    print("wall", rep["wall_s"])


if __name__ == "__main__":
    sys.exit(main())
