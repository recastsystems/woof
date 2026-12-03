#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Gate of the gfs_v17 step after the microphysics in the coupled window: rain reaches the land, forward and derivative.

    python tools/ad/gfs_v17_mp_post_check.py --mesh x1.163842 --init CASE --out OUT [--steps 2] [--chunk-cols N]
                                             [--sizes 0.05,0.01] [--link-sizes 0.01,0.001] [--dump-pool]
                                             [--skip unit,link,atm,fd,nolink,dot]

Run in strict numerics (GPUWM_NUMERICS=strict WOOF_HEX_NUMERICS=strict), as the gfs_v17 doors run their window.

What it runs, on the door's own window (woof.hex.ad.gfs_v17_door.Run: the same mesh, start, dycore and physics):

1. FORWARD.  The recorded window.  Reported: how many columns TEMPO rained on in step 1, and what the host's step
   after the microphysics wrote for the next step's land surface (the precipitation amount, Noah-MP's rate).  With
   ``--dump-pool`` the GFS pool after every step is written (``pool-stepK.npz``, with the dycore state
   ``state-stepK.npz`` and the column state handed to the physics ``atm-stepK.npz``) for a comparison with a forecast
   (tools/ad/gfs_v17_forecast_pool_compare.py).
2. UNIT (real columns).  On the three column chunks with the most rain in step 1, the engine's twin
   (woof.ad.gfs_v17.after_microphysics.AfterMicrophysics) alone: the forward repeated gives the same bytes; the
   generated kernels' values are the forward's; the tangent against central differences of the host's own method
   (binary64 replica of its float32 hand-over); on the columns that sit on an exact tie of the step (the surface
   exactly at freezing; an hourly extreme equal to the current value) the tangent against the two one-sided
   differences instead, the columns counted; the transpose; zero in, zero out.
3. THE LINK ALONE, AGAINST THE REAL STEP.  TEMPO's surface amounts of step 1 changed by a relative pattern (the
   direction: each column's precipitation scaled), the tangent of that through the step after the microphysics
   and the next step's land surface, and central differences of the window's own forward with the amounts scaled
   the same way: compared on the GFS pool at the window's end, on the fields the land surface owns (soil moisture,
   canopy water, soil temperature, the surface fluxes), over the land columns it rained on.  Nothing of TEMPO's
   own response is in this comparison (the atmosphere of the forwards is the same up to that hand-over), so it
   reads the link and the land twins behind it, and no branch TEMPO takes can blur it.
4. RAIN TO LAND FROM THE ATMOSPHERE.  A relative moistening of the lowest levels, its tangent through the window,
   and central differences of the window's own forward from nudged starts, on the same pool fields.  TEMPO's free
   forward takes other branches from a nudged start in a share of the raining columns (its tangent is of the
   branch its trajectory took), so the nudged forwards run with TEMPO branch-held to the recorded trajectory (the
   house's switch treatment; the columns where the free result differs are counted), the free forward is shown
   beside it at the first size, and the columns are counted one by one: how many of those that respond agree
   within 5 %.  The same tangent with TEMPO's surface tangents withheld shows what the link carries (``nolink``).
   Since the land also answers a moistening directly (surface layer, Noah-MP), this reads the whole window, not
   the rain's path.
   THE RAIN PATH ALONE (``cut``, run before it).  The same moistening put on the vapour TEMPO reads in the link
   step (the recorded state after that step's dynamics): the tangent through TEMPO's surface amounts, the step
   after the microphysics and the next step's land, against central differences of the window's own forward given
   the surface amounts TEMPO makes from the nudged vapour (branch-held; free beside it at the first size).
   TEMPO's answer in the atmosphere is withheld on both sides.  The differences' forwards form the hand-over's
   arguments in binary64 (``--cut-handover``): the forecast rounds the step amounts to float32, which holds an
   amount to 6e-8 while such a nudge changes it by parts in 1e5 to 1e7; the rounding against the change is
   measured and printed.  Columns where TEMPO's held result leaves its domain are counted and left out.  Judged
   like the house's Taylor gate: every land field within the bar at two consecutive sizes.
5. TRANSPOSE.  One adjoint from a seed on those pool fields and on the state at the window's end, against both
   tangents: <seed, tangent> = <adjoint, direction>, for the atmosphere's direction and for the link's.

Writes OUT/mp-post-check.json and prints one verdict line.  Bars: the doors' own (woof.hex.ad.gfs_v17_door.bars).
A developer tool; nothing here ships in the wheel.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

LAND_FIELDS = (
    "volume_fraction_of_condensed_water_in_soil", "volume_fraction_of_unfrozen_water_in_soil",
    "canopy_water_amount", "soil_temperature", "normalized_soil_wetness", "surface_runoff_flux",
    "kinematic_surface_upward_latent_heat_flux_over_land", "kinematic_surface_upward_sensible_heat_flux_over_land",
    "surface_upward_specific_humidity_flux", "surface_upward_temperature_flux",
    "soil_upward_latent_heat_flux", "canopy_upward_latent_heat_flux", "transpiration_flux",
    "surface_skin_temperature_over_land",
)
LINK_KEYS = ("tprcp", "drainncprv", "srflag", "rain")


def say(text: str) -> None:
    print(f"mp-post-check: {text}", flush=True)


def gather(pools: dict, name: str, ncol: int, chunks: list) -> np.ndarray | None:
    """A pool field over the mesh from {chunk: host fields} (the last axis is the column axis)."""
    parts = []
    for c, sl in enumerate(chunks):
        a = pools[c].get(name) if pools.get(c) is not None else None
        if a is None:
            return None
        a = np.asarray(a, np.float64)
        if a.ndim == 0 or a.shape[-1] != sl.stop - sl.start:
            return None
        parts.append(a)
    return np.concatenate(parts, axis=-1)


def gather_deriv(pools: dict, name: str, like: np.ndarray, chunks: list) -> np.ndarray:
    """A derivative pool's field over the mesh from {chunk: (layout, host arrays)}; zeros where a chunk has none."""
    out = np.zeros(like.shape, np.float64)
    for c, sl in enumerate(chunks):
        saved = pools.get(c)
        if saved is None:
            continue
        a = saved[1].get(name)
        if a is not None:
            out[..., sl] = np.asarray(a, np.float64)
    return out


def stats(tl: np.ndarray, fd: np.ndarray, mask: np.ndarray) -> dict:
    """Tangent against a difference over the masked columns: the projection ratio and the relative error over all
    of them, and column by column (the largest word of each column): of the columns that respond (above 1e-3 of the
    MEDIAN response of the columns that respond at all, so a few columns that crossed a switch, whose difference is
    orders larger, do not hide the rest), how many agree within 5 % and within 1e-3, and the projection ratio over
    those that agree within 5 %."""
    tm, fm = tl[..., mask], fd[..., mask]
    t, f = tm.ravel(), fm.ravel()
    ff, tf = float(f @ f), float(t @ f)
    out = {"n": int(t.size), "fd_norm": float(np.sqrt(ff)), "tl_norm": float(np.sqrt(t @ t)),
           "ratio": (tf / ff) if ff > 0.0 else None,
           "rel_err": (float(np.linalg.norm(t - f)) / float(np.sqrt(ff))) if ff > 0.0 else None}
    if fm.size:
        ncol = fm.shape[-1]
        size = np.maximum(np.abs(tm), np.abs(fm)).reshape(-1, ncol).max(axis=0)
        err = np.abs(tm - fm).reshape(-1, ncol).max(axis=0)
        nonzero = size > 0.0
        typical = float(np.median(size[nonzero])) if bool(nonzero.any()) else 0.0
        responding = nonzero & (size > 1.0e-3 * typical)
        agree = responding & (err <= 0.05 * size)
        out["columns_responding"] = int(responding.sum())
        out["columns_within_5_percent"] = int(agree.sum())
        out["columns_within_1e-3"] = int((responding & (err <= 1.0e-3 * size)).sum())
        if bool(agree.any()):
            ta, fa = tm.reshape(-1, ncol)[:, agree].ravel(), fm.reshape(-1, ncol)[:, agree].ravel()
            den = float(fa @ fa)
            out["ratio_over_agreeing_columns"] = (float(ta @ fa) / den) if den > 0.0 else None
    return out


class Phase2Held:
    """This gate's wrapper of the window's TEMPO forward (woof.ad.tempo_gfs.phase2.TempoPhase2.forward): ``log``
    runs it keeping each step's branch logs; ``held`` runs it with those logs imposed (the house's branch-held
    forward), counts the columns where the free result differs, and gives the held result wherever it stays in its
    domain (the free one elsewhere, counted).  ``plain`` is the forward as the forecast runs it."""

    def __init__(self, phase2):
        self.orig = phase2.forward
        self.mode = "plain"
        self.logs: list = []
        self.k = 0
        self.crossed: list = []
        self.left: list = []

    def start(self, mode: str) -> None:
        self.mode, self.k, self.crossed, self.left = mode, 0, [], []
        if mode == "log":
            self.logs = []

    def __call__(self, theta, pressure, z, w, species, **kw):
        import cupy as cp
        if self.mode == "plain" or kw:
            return self.orig(theta, pressure, z, w, species, **kw)
        if self.mode == "log":
            rec = self.orig(theta, pressure, z, w, species, log_branches=True)
            self.logs.append(rec["logs"])
            return rec
        k = self.k
        self.k += 1
        free = self.orig(theta, pressure, z, w, species)
        held = self.orig(theta, pressure, z, w, species, held=self.logs[k])
        differ = cp.any(free["theta"].view(cp.uint32) != held["theta"].view(cp.uint32), axis=0)
        finite = cp.all(cp.isfinite(held["theta"]), axis=0)
        for name in free["species"]:
            a, hb = free["species"][name], held["species"][name]
            differ |= cp.any(a.view(cp.uint32) != hb.view(cp.uint32), axis=0)
            finite &= cp.all(cp.isfinite(hb), axis=0)
        for name in free["surface"]:
            finite &= cp.isfinite(held["surface"][name])
        self.crossed.append(int(cp.count_nonzero(differ)))
        self.left.append(int(cp.count_nonzero(~finite)))
        out = dict(free)
        out["theta"] = cp.where(finite[None, :], held["theta"], free["theta"])
        out["species"] = {name: cp.where(finite[None, :], held["species"][name], free["species"][name])
                          for name in free["species"]}
        out["surface"] = {name: cp.where(finite, held["surface"][name], free["surface"][name])
                          for name in free["surface"]}
        return out


# ----------------------------------------------------------------------------------------------------- unit gate
def unit_gate(cp, stash: list) -> dict:
    """The engine's twin alone on real column chunks (pool as phase one left it, TEMPO's surface amounts)."""
    from woof.ad.gfs_v17 import after_microphysics as AM
    from woof.ad.gfs_v17.pool import DerivPool
    from woof.core import gfs_mp_post as mp_post
    from woof.core import gfs_v17_bind as B
    n, nm = B.local_to_standard("GFS_MP_generic_post"), B.local_to_standard("maximum_hourly_diagnostics")
    outs = [n[k] for k in AM.OUT1 + mp_post.PRV + mp_post.ACC] + [n["cnvprcpb"], n["totprcpb"]]
    outs += [nm[k] for k in mp_post.MAX] + [std for std, _ in AM.LWE]
    ins = [n[k] for k in AM.POOL_IN] + [nm["pgr"], nm["q2m"], "tracer_concentration", "air_temperature",
                                        n["cnvprcpb"], n["totprcpb"]]
    ins += [n[k] for k in mp_post.ACC] + [nm[k] for k in mp_post.MAX]
    ins = list(dict.fromkeys(ins))
    card = lambda d: {k: (cp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    copy = lambda d: {k: (v.copy() if isinstance(v, cp.ndarray) else v) for k, v in d.items()}
    rows = []
    for wet, f_host, s_host, kdt, dt in stash:
        f, surface = card(f_host), card(s_host)
        twin = AM.AfterMicrophysics()
        g = copy(f)
        snap = twin.record(g, surface, kdt=kdt, dt=dt, keep=True)
        g2 = copy(f)
        twin.record(g2, surface, kdt=kdt, dt=dt, keep=False)
        repeat = sum(int(not bool(cp.array_equal(g[k], g2[k]))) for k in g if isinstance(g[k], cp.ndarray))
        ncol = snap["ncol"]
        # The exact ties the step has on real columns.  (1) The snow ratio's test ``tsfc >= 273.15`` on a surface
        # held exactly at freezing (melting ice and snow).  (2) An hourly extreme equal to the current value:
        # ``min(old, now)`` and ``max(old, now)`` with old == now, as two steps in a row at saturation give (the
        # relative humidity is clipped at exactly 1) and as a dry column's precipitation rate gives (0 and 0).
        # On a tie a nudge of either sign changes which side is taken, so a central difference reads the mean of
        # two derivatives; the tangent is of the side the forecast took.  Field by field these columns are counted,
        # left out of the central difference's bar, and checked instead against the one-sided differences: the
        # tangent must equal one of the two.
        # "On" a tie: closer to it than the smallest probe of the difference moves the column (the smallest size
        # 1e-6 times the direction's 1e-2 of the field): a melting surface sits at 273.15 K to a rounding, not to
        # the bit, and no size of the difference then stays on one side.
        near = 1.0e-8
        freezing = cp.abs(snap["in"]["tsfc"] - snap["con_t0c"]) <= near * snap["con_t0c"]
        # the generated kernels' own values against the forward's, word for word
        am = twin._amounts(snap)
        values, scalars = twin._post_values(snap, am)
        ko, _ = twin._dk().tangent(AM.K_POST, *twin._grid(ncol), values, {}, scalars)
        v2, s2 = twin._max_values(snap, ko["rain"])
        km, _ = twin._dk().tangent(AM.K_MAX, *twin._grid(ncol), v2, {}, s2)
        mine = {n[k]: ko[k] for k in AM.OUT1}
        mine.update({n[k]: ko["prv"][j] for j, k in enumerate(mp_post.PRV)})
        mine.update({n[k]: ko["acc"][j] for j, k in enumerate(mp_post.ACC)})
        mine.update({nm[k]: km["mx"][j] for j, k in enumerate(mp_post.MAX)})
        now = mp_post.maximum_hourly(dtp=snap["dt"], reset=True, u10m=snap["in"]["u10m"], v10m=snap["in"]["v10m"],
                                     pgr=snap["pgr"], gt0_lowest=snap["gt0_lowest"], t2m=snap["in"]["t2m"],
                                     q2m=snap["q2m"], rain=ko["rain"], maxima=None)
        tie = (cp.abs(snap["mx"] - now) <= near * cp.maximum(cp.abs(snap["mx"]), cp.abs(now))) & (not snap["reset"])
        tie[1], tie[2] = tie[0], tie[0]                      # the 10 m wind components follow the speed's test
        switch_of = {n["srflag"]: freezing}
        switch_of.update({nm[k]: tie[j] for j, k in enumerate(mp_post.MAX)})
        on_switch = {std: int(cp.count_nonzero(m)) for std, m in switch_of.items() if bool(cp.any(m))}
        words = {std: int(cp.count_nonzero(v != B.get(g, std))) for std, v in mine.items()}
        primal_fields = {std: c for std, c in words.items() if c}
        primal = sum(words.values())
        # a relative direction on every active input
        rng = np.random.default_rng(11)
        dpool = {std: B.get(f, std) * cp.asarray(rng.uniform(-1.0, 1.0, B.get(f, std).shape)) * 1.0e-2
                 for std in ins}
        dsfc = {k: surface[k] * cp.asarray(rng.uniform(-1.0, 1.0, surface[k].shape)) for k in AM.SURFACE}
        d = DerivPool(snap["shapes"])
        for std, v in dpool.items():
            d(std)[...] = v
        x = d.copy()
        twin.tl(snap, d, dsfc)
        best: dict = {}
        over: dict = {}
        over_raw: dict = {}
        unexplained: dict = {}

        def host64(sign_h):
            """The host's own method on a nudged copy, its arguments formed in binary64 (the replica of the float32
            hand-over that a difference needs)."""
            fp = copy(f)
            for std, v in dpool.items():
                B.get(fp, std)[...] += sign_h * v
            sv = {k: surface[k] + sign_h * dsfc[k] for k in AM.SURFACE}
            rain, ice, snow, graupel = (sv[k] for k in AM.SURFACE[:4])
            args = {"rain_m": (rain + ice + snow + graupel) * 1.0e-3, "snow_m": (snow + ice) * 1.0e-3,
                    "graupel_m": graupel * 1.0e-3, "frozen_fraction": sv["frozen_fraction"]}
            AM.AfterMicrophysics._host(fp, kdt, dt).after_microphysics(**args)
            return fp

        is_max = [k not in ("t02min", "rh02min") for k in mp_post.MAX]

        def branches(sign_h):
            """The side of every switch of the step that a nudged copy takes, from the forward's own tests: each
            hourly extreme's old-against-now test, the relative humidity's two clips, the snow ratio's freezing
            test."""
            if sign_h == 0.0:
                sp, rain_p = snap, ko["rain"]
            else:
                gp = copy(f)
                for std, v in dpool.items():
                    B.get(gp, std)[...] += sign_h * v
                sv = {k: surface[k] + sign_h * dsfc[k] for k in AM.SURFACE}
                sp = AM.AfterMicrophysics().record(gp, sv, kdt=kdt, dt=dt, keep=True)
                rain_p = B.get(gp, n["rain"])
            cur = mp_post.maximum_hourly(dtp=sp["dt"], reset=True, u10m=sp["in"]["u10m"], v10m=sp["in"]["v10m"],
                                         pgr=sp["pgr"], gt0_lowest=sp["gt0_lowest"], t2m=sp["in"]["t2m"],
                                         q2m=sp["q2m"], rain=rain_p, maxima=None)
            took = cp.stack([(cur[j] > sp["mx"][j]) if is_max[j] else (cur[j] < sp["mx"][j])
                             for j in range(len(mp_post.MAX))])
            if sp["reset"]:
                took[...] = True
            took[1], took[2] = took[0], took[0]              # the 10 m wind components follow the speed's test
            j_rh = mp_post.MAX.index("rh02max")
            clip = (cur[j_rh] >= 1.0).astype(cp.int8) - (cur[j_rh] <= 1.0e-6).astype(cp.int8)
            return took, clip, sp["in"]["tsfc"] >= sp["con_t0c"]

        base = host64(0.0)
        b0 = branches(0.0)
        moved_smallest: dict = {}
        for h in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            ends = [host64(h), host64(-h)]
            # The columns this size's nudges carry across a switch (either sign takes another side than the
            # forward took): no central difference of this size reads a derivative there, however close to the
            # tie the column sits.  They join the tie columns: left out of the central difference's bar at this
            # size and held to the one-sided differences instead.
            bp, bm = branches(h), branches(-h)
            moved = {n["srflag"]: (bp[2] != b0[2]) | (bm[2] != b0[2])}
            for j, k in enumerate(mp_post.MAX):
                m = (bp[0][j] != b0[0][j]) | (bm[0][j] != b0[0][j])
                if k in ("rh02max", "rh02min"):
                    m = m | (bp[1] != b0[1]) | (bm[1] != b0[1])
                moved[nm[k]] = m
            switch_h = {}
            for std, m in moved.items():
                s0 = switch_of.get(std)
                both = m if s0 is None else (m | s0)
                if bool(cp.any(both)):
                    switch_h[std] = both
                if h == 1e-6:
                    extra = int(cp.count_nonzero(m if s0 is None else (m & ~s0)))
                    if extra:
                        moved_smallest[std] = extra
            for std in outs:
                vp = B.get(ends[0], std).reshape(-1, ncol)
                vm = B.get(ends[1], std).reshape(-1, ncol)
                fd = (vp - vm) / (2.0 * h)
                tl = d(std).reshape(-1, ncol)
                sw = switch_h.get(std)
                clean = fd if sw is None else fd[:, ~sw]
                scale = float(cp.abs(clean).max()) if clean.size else 0.0
                e = cp.abs(tl - fd) / scale if scale > 0.0 else cp.abs(tl)
                raw = int(cp.count_nonzero(e.max(axis=0) > 1.0e-6))
                if sw is not None:
                    e[:, sw] = 0.0
                    # the tie columns: the tangent against the two one-sided differences
                    vb = B.get(base, std).reshape(-1, ncol)
                    one = cp.minimum(cp.abs(tl - (vp - vb) / h), cp.abs(tl - (vb - vm) / h)).max(axis=0)
                    ref = scale if scale > 0.0 else 1.0
                    left = int(cp.count_nonzero(sw & (one > 1.0e-4 * ref)))
                    unexplained[std] = min(unexplained.get(std, left), left)
                worst = float(e.max())
                if worst < best.get(std, np.inf):
                    best[std] = worst
                    over[std] = int(cp.count_nonzero(e.max(axis=0) > 1.0e-6))
                    over_raw[std] = raw
        # transpose
        rng = np.random.default_rng(23)
        w = DerivPool(snap["shapes"])
        for std in list(d):
            w(std)[...] = cp.asarray(rng.uniform(-1.0, 1.0, d[std].shape))
        lhs = sum(float(cp.sum(w[k] * d[k])) for k in d)
        terms = sum(float(cp.sum(cp.abs(w[k] * d[k]))) for k in d)
        a = w.copy()
        asfc = twin.ad(snap, a)
        rhs = sum(float(cp.sum(asfc[k] * dsfc[k])) for k in AM.SURFACE)
        rhs += sum(float(cp.sum(a[k] * x[k])) for k in a if k in x)
        z = DerivPool(snap["shapes"])
        twin.tl(snap, z, None)
        zero = sum(int(cp.count_nonzero(v)) for v in z.values())
        z = DerivPool(snap["shapes"])
        zs = twin.ad(snap, z)
        zero += sum(int(cp.count_nonzero(v)) for v in z.values()) + sum(int(cp.count_nonzero(v)) for v in zs.values())
        worst_out = max(best, key=best.get)
        rows.append({"columns": ncol, "wet_columns": int(wet), "repeat_differing_arrays": repeat,
                     "kernel_values_differing_words": primal, "kernel_values_differing_fields": primal_fields,
                     "columns_on_a_tie": on_switch,
                     "columns_off_a_tie_that_the_smallest_probe_moves_across_a_switch": moved_smallest,
                     "tie_columns_where_the_tangent_is_neither_one_sided_difference": {k: v for k, v in
                                                                                      unexplained.items() if v},
                     "tie_columns_unexplained": int(sum(unexplained.values())),
                     "tl_fd_columns_over_1e-6_with_switch_columns": {k: v for k, v in over_raw.items() if v},
                     "tl_fd_worst": best[worst_out], "tl_fd_worst_field": worst_out,
                     "tl_fd_outputs": len(best), "tl_fd_outputs_over_1e-6": sorted(k for k, v in best.items()
                                                                                    if not v <= 1.0e-6),
                     "tl_fd_columns_over_1e-6": {k: v for k, v in over.items() if v},
                     "dot_rel_of_terms": abs(lhs - rhs) / terms if terms > 0.0 else 0.0,
                     "dot_rel": abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300), "zero_nonzero_words": zero,
                     "tape_peak_nodes": twin.stats["peak_nodes"]})
        say(f"unit, chunk of {ncol} columns ({wet} wet): repeat {repeat} arrays differ; kernel values {primal} words "
            f"differ{' ' + str(primal_fields) if primal_fields else ''}; columns on a tie "
            f"{sum(on_switch.values())} over {len(on_switch)} fields ({int(cp.count_nonzero(freezing))} at freezing), "
            f"off a tie but carried across a switch by the smallest probe {sum(moved_smallest.values())}"
            f"{' ' + str(moved_smallest) if moved_smallest else ''}; "
            f"{int(sum(unexplained.values()))} of all those where the tangent is neither one-sided difference; tangent "
            f"vs central difference on the rest worst {best[worst_out]:.2e} ({worst_out}); dot "
            f"{rows[-1]['dot_rel_of_terms']:.2e} of the summed terms; zero {zero} words")
        del g, g2, d, x, w, a, base
        cp.get_default_memory_pool().free_all_blocks()
    return {"chunks": rows}


# ---------------------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--grid", default=None)
    ap.add_argument("--init", required=True)
    ap.add_argument("--gfs-start", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--chunk-cols", type=int, default=None)
    ap.add_argument("--card", default=None)
    ap.add_argument("--wait-card", type=float, default=0.0)
    ap.add_argument("--sizes", default="0.05,0.01", help="nudge sizes of the central differences (moistening)")
    ap.add_argument("--link-sizes", default="0.01,0.001", help="relative sizes of the scaled surface amounts")
    ap.add_argument("--atm-forward", choices=("both", "held", "free"), default="both",
                    help="the nudged forwards of the moistening: TEMPO branch-held to the recorded trajectory (every "
                         "size), the free forward (the first size), or both")
    ap.add_argument("--link-step", type=int, default=1,
                    help="the step whose surface amounts are scaled (1 = the first); the land of the next step is "
                         "read, so --steps must be greater")
    ap.add_argument("--levels", type=int, default=12, help="how many of the lowest levels the direction moistens")
    ap.add_argument("--cut-sizes", default="0.01,0.003,0.001",
                    help="relative sizes of the moistening at the microphysics' input (the rain path alone)")
    ap.add_argument("--cut-handover", choices=("binary64", "float32"), default="binary64",
                    help="the rain path alone: how its differences' forwards form the hand-over's arguments from "
                         "TEMPO's binary64 surface amounts: without the forecast's float32 rounding (a nudge "
                         "changes the amounts by less than float32 resolves well), or with it")
    ap.add_argument("--skip", default="", help="comma-separated: unit, link, cut (the rain path alone), atm (the "
                                               "moistening's tangent and everything of it), fd, nolink, dot")
    ap.add_argument("--dump-pool", action="store_true", help="write the GFS pool after every step (pool-stepK.npz)")
    args = ap.parse_args(argv)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    lk = int(args.link_step) - 1          # the link step, counted from 0 as the window counts
    if lk < 0 or int(args.steps) < lk + 2:
        say(f"--link-step {args.link_step} with --steps {args.steps}: the land of the step after it is read. "
            "Nothing ran")
        return 2
    if "atm" in skip:
        skip |= {"fd", "nolink"}
        if "link" in skip and "dot" not in skip:
            say("--skip atm,link leaves no tangent for the transpose; add dot (a forward-only run). Nothing ran")
            return 2
    for name in ("GPUWM_NUMERICS", "WOOF_HEX_NUMERICS"):
        if os.environ.get(name) != "strict":
            say(f"{name} is not strict: the window's GFS physics twins are of the strict forward. Nothing ran")
            return 2
    import cupy as cp
    from woof.ad.gfs_v17 import after_microphysics as AM
    from woof.core import gfs_v17_bind as B
    from woof.hex.ad import gfs_v17_door as DOOR
    from woof.hex.ad import gfs_v17_window as W

    t_start = time.monotonic()
    DOOR.refuse_uncovered("adjoint-test")
    r = DOOR.Run(args, "adjoint-test")
    r.build()
    win, op = r.window, r.physics
    out = Path(args.out)
    n = B.local_to_standard("GFS_MP_generic_post")
    doc: dict = {"schema": "gpuwm-hex.ad-gfs-v17-mp-post-check/v1", "mesh": r.mesh["mesh"], "cells": r.cells,
                 "levels": r.levels, "steps": r.steps, "dt": r.dt, "chunk_cols": r.chunk,
                 "start_time": r.case["start_time"].isoformat(), "precision": {"dynamics": "binary32",
                                                                                "physics": "binary64 strict"}}

    # ---- 1. forward, with the after-microphysics step's inputs of step 1 kept for the unit gate
    twin = op._after_mp()
    record = twin.record
    stash: list = []
    wet_steps: dict = {}
    pools_after: dict = {}

    def recording(f, surface, *, kdt, dt, keep=True):
        if keep:
            total = sum(cp.asarray(surface[k], cp.float64) for k in AM.SURFACE[:4])
            wet = int(cp.count_nonzero(total > 0.0))
            wet_steps[kdt] = wet_steps.get(kdt, 0) + wet
            if kdt == lk + 1 and "unit" not in skip and (len(stash) < 3 or wet > stash[-1][0]):
                stash.append((wet, W._to_host(f), W._to_host(surface), kdt, dt))
                stash.sort(key=lambda row: -row[0])
                del stash[3:]
        return record(f, surface, kdt=kdt, dt=dt, keep=keep)

    twin.record = recording
    surf0: dict = {}
    after0 = op.after_microphysics

    def capturing(k, surface, dt):
        if k == lk and op.keep:
            surf0.update({key: cp.asnumpy(cp.asarray(surface[key], cp.float64)) for key in AM.SURFACE})
        return after0(k, surface, dt)
    op.after_microphysics = capturing
    if args.dump_pool:
        after = op.after_microphysics

        from woof.hex.ad.compiled import engine as E
        states_after: dict = {}

        def dumping(k, surface, dt):
            after(k, surface, dt)
            if op.keep:
                pools_after[k] = {c: dict(v) for c, v in op.carried.items()}
                states_after[k] = {key: np.asarray(v) for key, v in E.snapshot_dycore_state(win.dycore).items()
                                   if not key.startswith("saved.")}
        op.after_microphysics = dumping
    r.forward()
    twin.record = record
    op.after_microphysics = after0
    ncol = r.cells
    chunks = W.column_chunks(ncol, op.chunk_cols)
    base = {c: dict(v) for c, v in op.carried.items()}
    rain0 = np.concatenate([np.asarray(op.ck_mp[lk][c]["args"]["rain_m"]) for c in range(len(chunks))])
    land = gather(base, n["lsmask"], ncol, chunks)
    wet_land = (rain0 > 0.0) & (np.rint(land) == 1.0)
    fwd = {"wet_columns_by_step": {str(k): v for k, v in sorted(wet_steps.items())},
           "link_step": lk + 1, "wet_land_columns_link_step": int(wet_land.sum()),
           "land_columns": int((np.rint(land) == 1.0).sum())}
    for key in LINK_KEYS:
        a = gather(base, n[key], ncol, chunks)
        if a is not None:
            fwd[f"end_pool_{key}"] = {"name": n[key], "max": float(a.max()), "nonzero_columns": int(np.count_nonzero(a))}
    doc["forward"] = fwd
    say(f"forward: TEMPO precipitation fell on {wet_steps} columns by step (of {ncol:,}); {fwd['wet_land_columns_link_step']:,} "
        f"land columns wet in step {lk + 1}; the pool at the window's end holds {n['tprcp']} max "
        f"{fwd.get('end_pool_tprcp', {}).get('max')} m and {n['drainncprv']} max "
        f"{fwd.get('end_pool_drainncprv', {}).get('max')}")
    if args.dump_pool:
        out.mkdir(parents=True, exist_ok=True)
        for k, pools in pools_after.items():
            fields = {}
            for name in sorted(set().union(*[set(p) for p in pools.values()])):
                a = gather(pools, name, ncol, chunks)
                if a is not None:
                    fields[name] = a
            np.savez(out / f"pool-step{k + 1}.npz", **fields)
            np.savez(out / f"state-step{k + 1}.npz", **states_after[k])
            # the column state the hand-over gave the physics at this step's start (the window's own checkpoint)
            np.savez(out / f"atm-step{k + 1}.npz", **{name: np.asarray(v) for name, v in op.ck_atm[k].items()},
                     **{"scalar_" + name: np.asarray(v) for name, v in op.ck_scal[k].items()})
            say(f"pool after step {k + 1}: {len(fields)} fields in {out / f'pool-step{k + 1}.npz'}; the dycore "
                f"state in state-step{k + 1}.npz")
        pools_after.clear()
        states_after.clear()

    # ---- 2. the twin alone on real columns
    if "unit" not in skip:
        doc["unit"] = unit_gate(cp, stash)
    stash.clear()

    names = [nm for nm in dict.fromkeys([n[k] for k in LINK_KEYS] + list(LAND_FIELDS))
             if gather(base, nm, ncol, chunks) is not None]
    like = {nm: gather(base, nm, ncol, chunks) for nm in names}
    x0 = {k: np.asarray(v) for k, v in r.x0.items()}
    everywhere = np.ones(ncol, bool)
    b = DOOR.bars()

    # ---- 3. the link alone: TEMPO's surface amounts of step 1 scaled, against the window's forward
    link_ok = None
    tl_link = tl_link_state = dsurf0 = link_pool = None
    if "link" not in skip and surf0:
        pattern = np.random.default_rng(3).uniform(0.5, 1.5, ncol)
        dsurf0 = {key: surf0[key] * pattern for key in AM.SURFACE[:4]}
        full_tl = op.after_microphysics_tl
        op.after_microphysics_tl = lambda k, dsurface, d_pool, dt: full_tl(k, dsurf0 if k == lk else dsurface,
                                                                              d_pool, dt)
        try:
            tl_link_state = r.tangent({k: np.zeros(v.shape, np.float64) for k, v in x0.items()})
        finally:
            op.after_microphysics_tl = full_tl
        link_pool = dict(win.tl_pool)
        tl_link = {nm: gather_deriv(link_pool, nm, like[nm], chunks) for nm in names}
        lrows: dict = {nm: {} for nm in names}
        full_fw = op.after_microphysics
        for h in [float(s) for s in args.link_sizes.split(",") if s.strip()]:
            ends = []
            for sign in (1.0, -1.0):
                t0 = time.monotonic()

                def scaled(k, surface, dt, _s=sign * h):
                    if k == lk:
                        surface = dict(surface)
                        for key in AM.SURFACE[:4]:
                            surface[key] = cp.asarray(surface[key], cp.float64) * (1.0 + _s * cp.asarray(pattern))
                    return full_fw(k, surface, dt)
                op.after_microphysics = scaled
                carried: dict = {}
                try:
                    win.forward_from(dict(win.x0), r.steps, carried_out=carried)
                finally:
                    op.after_microphysics = full_fw
                ends.append({nm: gather(carried, nm, ncol, chunks) for nm in names})
                say(f"forward with step {lk + 1}'s surface amounts scaled by 1{sign * h:+g} x pattern: "
                    f"{time.monotonic() - t0:.1f} s")
            for nm in names:
                fd = (ends[0][nm] - ends[1][nm]) / (2.0 * h)
                lrows[nm][f"{h:g}"] = {"wet_land": stats(tl_link[nm], fd, wet_land),
                                       "mesh": stats(tl_link[nm], fd, everywhere)}
        link_ok = True
        judged = 0
        for nm in names:
            errs = [abs(v["wet_land"]["ratio"] - 1.0) for v in lrows[nm].values() if v["wet_land"]["ratio"] is not None]
            best = min(errs) if errs else None
            lrows[nm] = {"central_difference": lrows[nm], "best_abs_ratio_minus_1_wet_land": best,
                         "judged": nm in LAND_FIELDS and best is not None}
            if nm in LAND_FIELDS and best is not None:
                judged += 1
                if best > b["taylor_best_err"]:
                    link_ok = False
            line = ", ".join(f"h={h}: ratio {v['wet_land']['ratio']:.6f} rel {v['wet_land']['rel_err']:.2e} columns "
                             f"{v['wet_land'].get('columns_within_5_percent')}/{v['wet_land'].get('columns_responding')}"
                             for h, v in lrows[nm]["central_difference"].items() if v["wet_land"]["ratio"] is not None)
            say(f"link alone, wet land, {nm}: {line or 'no response'}")
        if judged == 0:
            link_ok = False
        doc["link_alone"] = {"direction": f"TEMPO's four surface amounts of step {lk + 1}, each column scaled by a "
                             "pattern in [0.5, 1.5]", "fields": lrows, "land_fields_judged": judged,
                             "bar_best_abs_ratio_minus_1": b["taylor_best_err"], "pass": bool(link_ok)}

    # ---- 3b. the rain path alone: a moistening at the microphysics' input of the link step, through TEMPO's rain
    #          and the step after the microphysics, to the next step's land
    cut_ok = None
    if "cut" not in skip and surf0:
        from woof.hex.ad.compiled import engine as E
        iqv_c = list(win.scalar_names).index("qv")
        nlow_c = max(1, min(int(args.levels), r.levels))
        prof_c = (1.0 - np.arange(nlow_c) / float(nlow_c))[:, None]
        snap = win.mid_snaps[lk]
        tempo_forward = win.phase2.forward

        def tempo_surface(s, *, held=None, log=False):
            """TEMPO's phase two on the recorded post-dynamics state of the link step, the vapour of its lowest
            levels scaled by 1 + s x profile: (the surface amounts, the branch logs, columns where the free result
            leaves the held one, columns where the held one leaves its domain)."""
            E.restore_dycore_state(win.dycore, snap, rebuild_saved=True)
            sv = win.dycore.atmosphere.saved
            rebuilt = {key: getattr(sv, key).astype(cp.float64) for key in E.SAVED_KEYS
                       if f"saved.{key}" in snap and isinstance(getattr(sv, key, None), cp.ndarray)}
            if s != 0.0:
                sc = win.dycore.atmosphere.state.scalars
                sc[iqv_c, :nlow_c, :] = (sc[iqv_c, :nlow_c, :].astype(cp.float64)
                                         * (1.0 + s * cp.asarray(prof_c))).astype(sc.dtype)
                win.dycore.atmosphere.saved = win.dycore._rebuild_saved_diagnostics()
                sv = win.dycore.atmosphere.saved
            # the forward's own post-dynamics diagnostics, as the tangent pins them (values); what the nudge
            # changes in a rebuilt diagnostic stays on top
            for key, was in rebuilt.items():
                cur = getattr(sv, key)
                cur[...] = (cur.astype(cp.float64) - was + cp.asarray(snap[f"saved.{key}"], cp.float64)).astype(cur.dtype)
            prepared, species, _ = win._phase2_inputs(win.obs_cache)
            a = (prepared.th_p, prepared.pres_p, prepared.z_p, prepared.w_p, species)
            logs, crossed, left = None, 0, 0
            out_of_domain = cp.zeros(int(prepared.th_p.shape[-1]), dtype=bool)
            if log:
                rec = tempo_forward(*a, log_branches=True)
                logs = rec["logs"]
                surface = {name: cp.asarray(v).copy() for name, v in rec["surface"].items()}
            else:
                free = tempo_forward(*a)
                surface = {name: cp.asarray(v).copy() for name, v in free["surface"].items()}
                if held is not None:
                    hrec = tempo_forward(*a, held=held)
                    differ = cp.any(free["theta"].view(cp.uint32) != hrec["theta"].view(cp.uint32), axis=0)
                    finite = cp.all(cp.isfinite(hrec["theta"]), axis=0)
                    for name in free["species"]:
                        differ |= cp.any(free["species"][name].view(cp.uint32)
                                         != hrec["species"][name].view(cp.uint32), axis=0)
                        finite &= cp.all(cp.isfinite(hrec["species"][name]), axis=0)
                    for name in free["surface"]:
                        finite &= cp.isfinite(hrec["surface"][name])
                    crossed, left = int(cp.count_nonzero(differ)), int(cp.count_nonzero(~finite))
                    out_of_domain = ~finite
                    surface = {name: cp.where(finite, hrec["surface"][name], free["surface"][name])
                               for name in free["surface"]}
            win.phase2.release()
            return surface, logs, crossed, left, cp.asnumpy(out_of_domain)

        def arguments64(surface):
            """woof.ad.gfs_v17.after_microphysics.host_arguments without its float32 rounding of the step amounts
            (the binary64 replica of the hand-over that a difference needs, as the unit gate's): a nudge of size h
            here changes a column's amounts by parts in 1e5 to 1e7, and float32 holds an amount to 6e-8."""
            v = {key: cp.asarray(surface[key], dtype=cp.float64).reshape(-1) for key in AM.SURFACE}
            rain, ice, snow, graupel = (v[key] for key in AM.SURFACE[:4])
            return {"rain_m": (rain + ice + snow + graupel) * 1.0e-3, "snow_m": (snow + ice) * 1.0e-3,
                    "graupel_m": graupel * 1.0e-3, "frozen_fraction": v["frozen_fraction"]}

        t0 = time.monotonic()
        s_base, logs_c, _, _, _ = tempo_surface(0.0, log=True)
        base_differ = sum(int(np.count_nonzero(cp.asnumpy(cp.asarray(s_base[key], cp.float64)) != surf0[key]))
                          for key in AM.SURFACE if key in s_base)
        say(f"rain path, cut: TEMPO alone on the recorded state after step {lk + 1}'s dynamics gives the window's "
            f"own surface amounts in all but {base_differ} words ({time.monotonic() - t0:.1f} s)")
        # the tangent: the moistening enters at phase two of the link step; of TEMPO's answer only its surface
        # tangents go on (the atmosphere's and the lagged heating's are withheld, as in the differences below)
        d_surf_c: dict = {}
        tl_p2 = win._phase2_tl

        def cut_tl(k, dx):
            if k != lk:
                return tl_p2(k, dx)
            mine = {key: cp.zeros_like(v) for key, v in dx.items()}
            q = cp.asarray(snap["scalars"][iqv_c, :nlow_c, :], cp.float64) * cp.asarray(prof_c)
            mine["scalars"][iqv_c, :nlow_c, :] = q.astype(mine["scalars"].dtype)
            dx_new, d_rate = tl_p2(k, mine)
            d_surf_c.update({key: cp.asnumpy(cp.asarray(v, cp.float64)) for key, v in win._d_surface.items()})
            return ({key: cp.zeros_like(v) for key, v in dx_new.items()},
                    None if d_rate is None else cp.zeros_like(d_rate))
        win._phase2_tl = cut_tl
        try:
            r.tangent({k: np.zeros(v.shape, np.float64) for k, v in x0.items()})
        finally:
            del win._phase2_tl
        cut_pool = dict(win.tl_pool)
        tl_cut = {nm: gather_deriv(cut_pool, nm, like[nm], chunks) for nm in names}
        wet_any = rain0 > 0.0
        crows: dict = {nm: {} for nm in names}
        srows: dict = {key: {} for key in AM.SURFACE[:4] if key in d_surf_c}
        counts: dict = {}
        rounding: dict = {}
        full_fw_c = op.after_microphysics
        arguments32 = AM.host_arguments
        csizes = [float(s) for s in args.cut_sizes.split(",") if s.strip()]
        for ih, h in enumerate(csizes):
            for mode in (("held", "free") if ih == 0 and args.atm_forward == "both" else ("held",)):
                key_c = "central_difference_tempo_held" if mode == "held" else "central_difference"
                ends, surfs, crossed_c, left_c = [], [], [], []
                outside = np.zeros(ncol, bool)
                for sign in (1.0, -1.0):
                    t0 = time.monotonic()
                    new, _, crossed, left, out_of = tempo_surface(sign * h, held=logs_c if mode == "held" else None)
                    outside |= out_of
                    crossed_c.append(crossed)
                    left_c.append(left)
                    surfs.append({key: cp.asnumpy(cp.asarray(v, cp.float64)) for key, v in new.items()})

                    def swapped(k, surface, dt, _new=new):
                        if k == lk:
                            surface = dict(surface)
                            surface.update(_new)
                        return full_fw_c(k, surface, dt)
                    op.after_microphysics = swapped
                    if args.cut_handover == "binary64":
                        AM.host_arguments = arguments64
                    carried = {}
                    try:
                        win.forward_from(dict(win.x0), r.steps, carried_out=carried)
                    finally:
                        op.after_microphysics = full_fw_c
                        AM.host_arguments = arguments32
                    ends.append({nm: gather(carried, nm, ncol, chunks) for nm in names})
                    say(f"rain path, cut: forward with step {lk + 1}'s surface amounts from TEMPO on vapour scaled "
                        f"by 1{sign * h:+g} x profile ({'TEMPO branch-held' if mode == 'held' else 'free'}): "
                        f"{time.monotonic() - t0:.1f} s"
                        + (f"; columns where TEMPO's free result leaves the held one {crossed}, held out of its "
                           f"domain {left}" if mode == "held" else ""))
                # a column whose held result left its domain in either nudge took TEMPO's free result there: its
                # difference is of two functions, so it is counted and left out
                if mode == "held":
                    counts[f"{h:g}"] = {"plus": crossed_c[0], "minus": crossed_c[1],
                                        "left_the_held_domain": [left_c[0], left_c[1]],
                                        "wet_land_columns_left_out": int(np.count_nonzero(wet_land & outside))}
                    # what the hand-over's float32 rounding is against this nudge's change of a column's amounts
                    tot = [sum(surfs[i][key] for key in AM.SURFACE[:4]) for i in (0, 1)]
                    change = np.abs(tot[0] - tot[1])
                    rnd = sum(np.abs(t.astype(np.float32).astype(np.float64) - t) for t in tot)
                    sel = wet_land & ~outside & (change > 0.0)
                    if bool(sel.any()):
                        frac = rnd[sel] / change[sel]
                        rounding[f"{h:g}"] = {"columns": int(sel.sum()), "median": float(np.median(frac)),
                                              "largest": float(frac.max()),
                                              "columns_over_1e-3": int(np.count_nonzero(frac > 1.0e-3))}
                in_any, in_land = wet_any & ~outside, wet_land & ~outside
                for key in srows:
                    fd = (surfs[0][key] - surfs[1][key]) / (2.0 * h)
                    srows[key].setdefault(key_c, {})[f"{h:g}"] = {"wet": stats(d_surf_c[key], fd, in_any),
                                                                   "wet_land": stats(d_surf_c[key], fd, in_land)}
                for nm in names:
                    fd = (ends[0][nm] - ends[1][nm]) / (2.0 * h)
                    crows[nm].setdefault(key_c, {})[f"{h:g}"] = {"wet_land": stats(tl_cut[nm], fd, in_land),
                                                                  "mesh": stats(tl_cut[nm], fd, everywhere & ~outside)}
        E.restore_dycore_state(win.dycore, win.x0, rebuild_saved=True)
        for hk, row in rounding.items():
            say(f"rain path, cut: h={hk}: the hand-over's float32 rounding of a column's amounts against this "
                f"nudge's change of them: median {row['median']:.2e}, largest {row['largest']:.2e}, over 1e-3 in "
                f"{row['columns_over_1e-3']} of {row['columns']} wet land columns (the differences below form the "
                f"hand-over's arguments in {'binary64' if args.cut_handover == 'binary64' else 'float32, as the forecast does'})")
        for key, row in srows.items():
            line = "; ".join(
                f"{'held' if 'held' in kc else 'free'} " + ", ".join(
                    f"h={h}: ratio {v['wet']['ratio']:.5f} columns {v['wet'].get('columns_within_5_percent')}/"
                    f"{v['wet'].get('columns_responding')}" for h, v in cds.items() if v["wet"]["ratio"] is not None)
                for kc, cds in row.items())
            say(f"rain path, cut: TEMPO's surface tangent vs central difference, raining columns, {key}: "
                f"{line or 'no response'}")
        cut_ok = True
        judged = 0
        for nm in names:
            held_rows = crows[nm].get("central_difference_tempo_held", {})
            within = [v["wet_land"]["ratio"] is not None and abs(v["wet_land"]["ratio"] - 1.0) <= b["taylor_best_err"]
                      for v in held_rows.values()]
            answered = any(v["wet_land"]["ratio"] is not None for v in held_rows.values())
            two = any(within[i] and within[i + 1] for i in range(len(within) - 1))
            crows[nm]["judged"] = bool(nm in LAND_FIELDS and answered)
            crows[nm]["within_the_bar_at_two_consecutive_sizes"] = bool(two)
            if nm in LAND_FIELDS and answered:
                judged += 1
                if not two:
                    cut_ok = False
            for kc in ("central_difference_tempo_held", "central_difference"):
                cds = crows[nm].get(kc, {})
                line = ", ".join(f"h={h}: ratio {v['wet_land']['ratio']:.6f} rel {v['wet_land']['rel_err']:.2e} "
                                 f"columns {v['wet_land'].get('columns_within_5_percent')}/"
                                 f"{v['wet_land'].get('columns_responding')}"
                                 for h, v in cds.items() if v["wet_land"]["ratio"] is not None)
                if cds:
                    say(f"rain path, cut ({'TEMPO branch-held' if 'held' in kc else 'free TEMPO'}), wet land, {nm}: "
                        f"{line or 'no response'}")
        if judged == 0:
            cut_ok = False
        doc["rain_path_cut"] = {
            "direction": f"water vapour of the lowest {nlow_c} levels on the recorded state after step {lk + 1}'s "
                         "dynamics (what TEMPO reads), relative, 1 at the lowest level and linear to 0",
            "what_is_compared": "the tangent through TEMPO's surface amounts, the step after the microphysics and "
                                "the next step's land surface, against central differences of the window's own "
                                "forward given the surface amounts TEMPO makes from the nudged vapour; TEMPO's "
                                "answer in the atmosphere is withheld on both sides, so the direct response of the "
                                "surface to the moistening is not in it",
            "sizes": csizes, "tempo_alone_base_words_differing_from_the_window": base_differ,
            "hand_over_of_the_differences": ("binary64 (the replica of the forecast's float32 rounding of the step "
                                             "amounts that a difference needs)" if args.cut_handover == "binary64"
                                             else "float32, as the forecast rounds the step amounts"),
            "float32_rounding_of_the_amounts_against_the_nudges_change": rounding,
            "tempo_columns_crossing_a_switch": counts, "tempo_surface": srows, "fields": crows,
            "land_fields_judged": judged, "bar_abs_ratio_minus_1": b["taylor_best_err"],
            "rule": "every judged land field within the bar at two consecutive sizes, TEMPO branch-held",
            "pass": bool(cut_ok)}

    # ---- 4. rain to land from the atmosphere: tangent against central differences of the window's forward
    iqv =list(win.scalar_names).index("qv")
    d = {k: np.zeros(v.shape, np.float64) for k, v in x0.items()}
    nlow = max(1, min(int(args.levels), r.levels))
    prof = (1.0 - np.arange(nlow) / float(nlow))[:, None]
    d["scalars"][iqv, :nlow, :] = np.asarray(x0["scalars"][iqv, :nlow, :], np.float64) * prof
    doc["direction"] = {"field": "water vapour mixing ratio, relative", "levels": nlow,
                        "profile": "1 at the lowest level, linear to 0", "unit": "a nudge h moistens the lowest "
                        "level by the fraction h"}
    if "atm" in skip:
        # the link's direction alone: its tangent is the one the transpose is checked against
        tl_state, tl_pool, tl = tl_link_state, link_pool, tl_link
    else:
        tl_state = r.tangent(d)
        tl_pool = dict(win.tl_pool)
        tl = {nm: gather_deriv(tl_pool, nm, like[nm], chunks) for nm in names}
    rows = {} if tl is None else {nm: {"tl_norm_wet_land": float(np.linalg.norm(tl[nm][..., wet_land])),
                                       "tl_norm_mesh": float(np.linalg.norm(tl[nm]))} for nm in names}
    if "nolink" not in skip:
        full = op.after_microphysics_tl
        op.after_microphysics_tl = lambda k, dsurface, d_pool, dt: full(k, None, d_pool, dt)
        try:
            r.tangent(d)
        finally:
            op.after_microphysics_tl = full
        cut = dict(win.tl_pool)
        for nm in names:
            t0 = gather_deriv(cut, nm, like[nm], chunks)
            den = float(np.linalg.norm(tl[nm][..., wet_land]))
            rows[nm]["without_surface_tangents_wet_land"] = {
                "tl_norm": float(np.linalg.norm(t0[..., wet_land])),
                "share_of_tangent_carried_by_link": (float(np.linalg.norm((tl[nm] - t0)[..., wet_land])) / den
                                                    if den > 0.0 else None)}
        win.tl_pool = tl_pool
    fd_ok = None
    crossing: dict = {}
    judged_key = None
    if "fd" not in skip:
        sizes = [float(s) for s in args.sizes.split(",") if s.strip()]
        modes = {"both": ("held", "free"), "held": ("held",), "free": ("free",)}[args.atm_forward]
        sw = Phase2Held(win.phase2)
        win.phase2.forward = sw
        try:
            if "held" in modes:
                t0 = time.monotonic()
                sw.start("log")
                win.forward_from(dict(win.x0), r.steps)
                sw.mode = "plain"
                say(f"forward logging TEMPO's branches: {time.monotonic() - t0:.1f} s")
            for mode in modes:
                key = "central_difference_tempo_held" if mode == "held" else "central_difference"
                for h in (sizes if mode == modes[0] else sizes[:1]):
                    ends, crossed, left = [], [], []
                    for sign in (1.0, -1.0):
                        t0 = time.monotonic()
                        x = dict(win.x0)
                        x.update(DOOR.axpy(r.x0, sign * h, d))
                        carried: dict = {}
                        sw.start(mode if mode == "held" else "plain")
                        win.forward_from(x, r.steps, carried_out=carried)
                        crossed.append(list(sw.crossed))
                        left.append(list(sw.left))
                        sw.mode = "plain"
                        ends.append({nm: gather(carried, nm, ncol, chunks) for nm in names})
                        say(f"nudged forward h={sign * h:+g} ({'TEMPO branch-held' if mode == 'held' else 'free'}): "
                            f"{time.monotonic() - t0:.1f} s"
                            + (f"; columns where TEMPO's free result leaves the held one, by step: {crossed[-1]}"
                               if mode == "held" else ""))
                    if mode == "held":
                        crossing[f"{h:g}"] = {"plus_by_step": crossed[0], "minus_by_step": crossed[1],
                                              "left_the_held_domain_by_step": [left[0], left[1]]}
                    for nm in names:
                        fd = (ends[0][nm] - ends[1][nm]) / (2.0 * h)
                        rows[nm].setdefault(key, {})[f"{h:g}"] = {
                            "wet_land": stats(tl[nm], fd, wet_land), "mesh": stats(tl[nm], fd, everywhere)}
        finally:
            win.phase2.forward = sw.orig
        judged_key = "central_difference_tempo_held" if "held" in modes else "central_difference"
        fd_ok = True
        for nm in names:
            for key in ("central_difference_tempo_held", "central_difference"):
                cds = rows[nm].get(key, {})
                errs = [abs(v["wet_land"]["ratio"] - 1.0) for v in cds.values() if v["wet_land"]["ratio"] is not None]
                if key == judged_key:
                    rows[nm]["best_abs_ratio_minus_1_wet_land"] = min(errs) if errs else None
                    if nm in LAND_FIELDS and errs and min(errs) > b["taylor_best_err"]:
                        fd_ok = False
                if not cds:
                    continue
                line = ", ".join(f"h={h}: ratio {v['wet_land']['ratio']:.5f} rel {v['wet_land']['rel_err']:.2e} "
                                 f"columns {v['wet_land'].get('columns_within_5_percent')}/"
                                 f"{v['wet_land'].get('columns_responding')}"
                                 for h, v in cds.items() if v["wet_land"]["ratio"] is not None)
                say(f"tangent vs central difference ({'TEMPO branch-held' if 'held' in key else 'free forward'}), wet "
                    f"land, {nm}: {line or 'no response'}"
                    + (f"; the link carries "
                       f"{rows[nm]['without_surface_tangents_wet_land']['share_of_tangent_carried_by_link']:.3f} of the "
                       "tangent" if rows[nm].get("without_surface_tangents_wet_land", {}).get(
                           "share_of_tangent_carried_by_link") is not None else ""))
    doc["rain_to_land"] = {"fields": rows, "bar_best_abs_ratio_minus_1": b["taylor_best_err"], "pass": fd_ok,
                           "judged_on": f"the land fields, over the land columns it rained on in step {lk + 1}, "
                                        + ("against the forward with TEMPO branch-held to the recorded trajectory "
                                           "(a column whose held result leaves its domain takes the free one)"
                                           if judged_key == "central_difference_tempo_held" else
                                           "against the free forward"),
                           "tempo_columns_crossing_a_switch": crossing,
                           "note": "TEMPO's free forward takes other branches from a nudged start in a share of the "
                                   "raining columns, where no difference of it reads a derivative; its tangent is of "
                                   "the branch its trajectory took, so the path is judged with TEMPO branch-held and "
                                   "the free forward is shown beside it. The link's own gate is link_alone"}
    if "atm" in skip:
        doc.pop("rain_to_land")
        doc.pop("direction")

    # ---- 5. transpose: a seed on the pool fields and on the state at the window's end
    dot_ok = None
    if "dot" not in skip:
        rng = np.random.default_rng(5)
        seed_pool: dict = {}
        lhs_pool = terms = 0.0
        for c, sl in enumerate(chunks):
            arrays = {}
            for nm in names:
                t = tl[nm][..., sl]
                rms = float(np.sqrt(np.mean(tl[nm] ** 2)))
                if rms == 0.0:
                    continue
                w = rng.standard_normal(t.shape) / (rms * np.sqrt(tl[nm].size))
                arrays[nm] = w
                lhs_pool += float(np.sum(w * t))
                terms += float(np.sum(np.abs(w * t)))
            seed_pool[c] = (tl_pool[c][0], arrays)
        seed_x = {}
        lhs_x = 0.0
        for k, v in tl_state.items():
            v = np.asarray(v, np.float64)
            nrm = float(np.sqrt(np.sum(v * v)))
            w = rng.standard_normal(v.shape) / (nrm if nrm > 0.0 else 1.0)
            seed_x[k] = w
            lhs_x += float(np.sum(w * v))
            terms += float(np.sum(np.abs(w * v)))
        win.pool_seed = seed_pool
        a_surf0: dict = {}
        full_ad = op.after_microphysics_ad

        def catching(k, a_pool, dt):
            asurface, pools = full_ad(k, a_pool, dt)
            if k == lk and asurface is not None:
                a_surf0.update({key: cp.asnumpy(v) for key, v in asurface.items()})
            return asurface, pools
        op.after_microphysics_ad = catching
        try:
            g = r.adjoint(seed_x)
        finally:
            win.pool_seed = None
            op.after_microphysics_ad = full_ad
        if "atm" in skip:
            rhs = sum(float(np.sum(a_surf0[key] * dsurf0[key])) for key in dsurf0 if key in a_surf0)
        else:
            rhs = DOOR.vdot(d, g)
        lhs = lhs_pool + lhs_x
        rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)
        dot_ok = rel <= b["dot_rel"]
        doc["transpose"] = {"lhs_pool": lhs_pool, "lhs_state": lhs_x, "lhs": lhs, "rhs": rhs, "rel": rel,
                            "rel_of_summed_terms": abs(lhs - rhs) / terms if terms > 0.0 else None,
                            "bar": b["dot_rel"], "pool_fields": names, "pass": bool(dot_ok),
                            "direction": (f"TEMPO's surface amounts of step {lk + 1} scaled (the link's)"
                                          if "atm" in skip
                                          else "the moistening of the lowest levels")}
        say(f"transpose: <seed, tangent> pool {lhs_pool:.9e} + state {lhs_x:.9e} = {lhs:.9e}; <adjoint, direction> "
            f"{rhs:.9e}; rel {rel:.2e} (bar {b['dot_rel']:g})")
        if tl_link is not None and a_surf0 and "atm" not in skip:
            # the same adjoint against the link's direction: <seed, tangent of the scaled amounts> =
            # <the adjoint of TEMPO's surface amounts of step 1, the scaled amounts>
            l_pool = sum(float(np.sum(seed_pool[c][1][nm] * tl_link[nm][..., sl]))
                         for c, sl in enumerate(chunks) for nm in seed_pool[c][1])
            l_state = sum(float(np.sum(seed_x[k] * np.asarray(v, np.float64))) for k, v in tl_link_state.items())
            r_link = sum(float(np.sum(a_surf0[key] * dsurf0[key])) for key in dsurf0 if key in a_surf0)
            rel_link = abs(l_pool + l_state - r_link) / max(abs(l_pool + l_state), abs(r_link), 1e-300)
            doc["transpose"]["link"] = {"lhs_pool": l_pool, "lhs_state": l_state, "rhs": r_link, "rel": rel_link,
                                        "pass": bool(rel_link <= b["dot_rel"])}
            dot_ok = bool(dot_ok and rel_link <= b["dot_rel"])
            doc["transpose"]["pass"] = dot_ok
            say(f"transpose, the link's direction: <seed, tangent> pool {l_pool:.9e} + state {l_state:.9e}; <adjoint "
                f"of TEMPO's surface amounts, direction> {r_link:.9e}; rel {rel_link:.2e} (bar {b['dot_rel']:g})")

    unit_ok = None
    if "unit" in doc:
        unit_ok = all(row["repeat_differing_arrays"] == 0 and row["kernel_values_differing_words"] == 0
                      and row["tl_fd_worst"] <= 1.0e-6 and row["tie_columns_unexplained"] == 0
                      and row["dot_rel_of_terms"] <= 1.0e-12
                      and row["zero_nonzero_words"] == 0 for row in doc["unit"]["chunks"]) and bool(
                          doc["unit"]["chunks"])
        doc["unit"]["bars"] = {"tl_fd": 1.0e-6, "dot_rel_of_terms": 1.0e-12,
                               "tie_columns_tangent_vs_one_sided_difference": 1.0e-4}
        doc["unit"]["pass"] = bool(unit_ok)
    reaches = fwd.get("end_pool_tprcp", {}).get("nonzero_columns", 0) > 0
    verdicts = {"forward_reaches_land": reaches, "unit": unit_ok, "link_alone": link_ok,
                "rain_path_from_the_microphysics_input": cut_ok,
                "rain_to_land_from_the_atmosphere": fd_ok, "transpose": dot_ok}
    # the link's gates decide; the atmosphere's path through TEMPO's free forward is reported beside them
    ok = all(v for k, v in verdicts.items() if v is not None and k != "rain_to_land_from_the_atmosphere") and reaches
    doc["verdicts"] = verdicts
    doc["pass"] = bool(ok)
    doc["stages"] = r.stages
    doc["card_peak_mib"] = int(getattr(r, "card_peak_mib", 0))
    doc["wall_seconds"] = round(time.monotonic() - t_start, 1)
    try:
        from woof.hex import __version__ as hex_version
        import woof
        doc["versions"] = {"hexcore": hex_version, "woof": getattr(woof, "__version__", None)}
    except Exception:  # noqa: BLE001 - a record line, never a gate
        pass
    out.mkdir(parents=True, exist_ok=True)
    (out / "mp-post-check.json").write_text(json.dumps(doc, indent=1, default=float) + "\n", encoding="utf-8")
    say(("PASS" if ok else "FAIL") + ": " + ", ".join(f"{k} {'-' if v is None else ('ok' if v else 'FAIL')}"
                                                       for k, v in verdicts.items())
        + f"; card peak {doc['card_peak_mib']:,} MiB; {doc['wall_seconds']:.0f} s; {out / 'mp-post-check.json'}")
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
