# SPDX-License-Identifier: Apache-2.0
# Census of the columns where TEMPO's free forward (gfs_v17 column, binary64) leaves the branch-held forward under
# a perturbation far below any physical size: the columns whose result is decided by rounding.
#   GPUWM_WRF_EXACT=1 rounding_census.py COLS.npz OUT.json [--sizes 1e-12,1e-9,1e-6,1e-3] [--draws 4] [--semi N] [--dt 360] [--marks]
import json, sys
import numpy as np
cols_path, out_path = sys.argv[1:3]
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
SIZES = [float(x) for x in arg("--sizes", "1e-12,1e-9,1e-6,1e-3").split(",")]
DRAWS = int(arg("--draws", "4"))
DT = float(arg("--dt", "360"))
TILE = int(arg("--tile", "280"))
MARKS = "--marks" in sys.argv
NAMES = []
if MARKS:
    import re
    import woof.ad.tempo_gfs.generate as GEN
    _gen = GEN.generate

    def _marked(*a, **k):
        src, man = _gen(*a, **k)
        head, sep, tail = src.partition("namespace adt {")
        rx = re.compile(r"^__device__ __noinline__ void (\w+)\(")
        out, pending = [], None
        for l in tail.split(chr(10)):
            if pending is None:
                m = rx.match(l)
                if m:
                    pending = m.group(1)
            if pending is not None:
                if "{" in l:
                    i = l.index("{") + 1
                    if pending not in NAMES:
                        NAMES.append(pending)
                    l = l[:i] + f" ad_mark({NAMES.index(pending)});" + l[i:]
                    pending = None
                elif l.rstrip().endswith(";"):
                    pending = None
            out.append(l)
        mark = """
__device__ __noinline__ void ad_mark(int id) {
  if (!g_ad.log_br && !g_ad.ril) return;
  const int nb = ad_st[threadIdx.x].br;
  ad_int_slow((long long)(-1000 - id));
  ad_int_slow((long long)nb);
}
"""
        return head + mark + sep + chr(10).join(out), man

    GEN.generate = _marked
import cupy as cp
from collections import Counter
from woof.core import tempo_runtime as tr
from woof.tempo_assets import ensure_tempo_tables
from woof.ad.tempo_gfs.runtime import TempoGfsTwin, ctx_for, gfs_v17_config, IN_FIELDS, OUT_FIELDS, OUT_SURFACE

D = np.load(cols_path)
cats = np.asarray(D["category"]).astype(str) if "category" in D else np.asarray(["all"] * D["t"].shape[0])
ncol, nz = D["t"].shape
rt = tr.TempoRuntime(table_dir=ensure_tempo_tables(), hailaware=False, nz_max=nz, version="v3.2.5", host_constants="gfs")
tw = TempoGfsTwin(rt, nz)
ctx = ctx_for(rt, gfs_v17_config(None), DT, first_call=False)
if "--semi" in sys.argv:
    ctx["semi_sedi_flag"] = int(arg("--semi", "1"))
print("columns", ncol, "levels", nz, "dt", DT, "semi_sedi_flag", int(ctx["semi_sedi_flag"][0]), "rain_snow_closed_flag",
      int(ctx["rain_snow_closed_flag"][0]), flush=True)
NIN = len(IN_FIELDS) * nz
NF = len(OUT_FIELDS)
OS = {f: slice(m * nz, (m + 1) * nz) for m, f in enumerate(OUT_FIELDS)}
for m, f in enumerate(OUT_SURFACE):
    OS[f] = slice(NF * nz + m, NF * nz + m + 1)
F = {k: cp.asarray(np.ascontiguousarray(D[k].T)) for k in IN_FIELDS}
rng = np.random.default_rng(3)
WATCH = ("t", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "rain_precip", "snow_liquid_equiv_precip",
         "graupel_liquid_equiv_precip")
# per size: per column, the largest |free - held| / max|base field| over the draws, per watched field
worst = {e: {f: np.zeros(ncol) for f in WATCH} for e in SIZES}
differs = {e: np.zeros(ncol, dtype=bool) for e in SIZES}
stage_b = {e: Counter() for e in SIZES}
has_rain = np.zeros(ncol, dtype=bool)
has_graupel = np.zeros(ncol, dtype=bool)
sl_calls = np.zeros(ncol, dtype=int)
for c0 in range(0, ncol, TILE):
    c1 = min(ncol, c0 + TILE)
    n = c1 - c0
    cols = np.arange(c0, c1)
    base = tw.record(F, ctx, cols, log_branches=True)
    y0 = cp.asnumpy(base["yout"])
    il0 = cp.asnumpy(base["il"]); br0 = cp.asnumpy(base["br"])
    has_rain[c0:c1] = (D["qr"][c0:c1] > 1e-12).any(axis=1)
    has_graupel[c0:c1] = (D["qg"][c0:c1] > 1e-12).any(axis=1)
    rep = {"br": base["br"], "il": base["il"], "bcap": base["bcap"], "icap": base["icap"]}
    marks = []
    if MARKS:
        for q in range(n):
            col = il0[:, q]
            pos = np.nonzero(col <= -1000)[0]
            seen = Counter()
            lst = []
            for i in pos:
                name = NAMES[-1000 - int(col[i])]
                seen[name] += 1
                lst.append((int(col[i + 1]), f"{name}#{seen[name]}", name))
            marks.append(lst)
            sl_calls[c0 + q] = seen.get("semilagrangian_sedimentation", 0)
    scale = np.zeros((NIN, n))
    for j, f in enumerate(IN_FIELDS):
        scale[j * nz:(j + 1) * nz] = np.abs(D[f][c0:c1].T) if f != "w" else 0.0
    for e in SIZES:
        for _ in range(DRAWS):
            xp = cp.asarray(np.ascontiguousarray(rng.standard_normal((NIN, n)) * scale * e))
            yh = cp.asnumpy(tw.record(F, ctx, cols, xpert=xp, replay=rep, log_branches=True, keep=False)["yout"])
            if MARKS:
                fr = tw.record(F, ctx, cols, xpert=xp, log_branches=True, prune=False)
            else:
                fr = tw.record(F, ctx, cols, xpert=xp, keep=False)
            yf = cp.asnumpy(fr["yout"])
            neq = ~(yf.view(np.uint64) == yh.view(np.uint64)).all(axis=0)
            differs[e][c0:c1] |= neq
            for f in WATCH:
                ref = np.abs(y0[OS[f]]).max(axis=0)
                dy = np.abs(yf[OS[f]] - yh[OS[f]]).max(axis=0)
                rel = np.where(ref > 0, dy / np.where(ref > 0, ref, 1.0), 0.0)
                worst[e][f][c0:c1] = np.maximum(worst[e][f][c0:c1], np.nan_to_num(rel, nan=0.0, posinf=0.0))
            if MARKS:
                brf = cp.asnumpy(fr["br"])
                nB = min(brf.shape[0], br0.shape[0])
                x = brf[:nB] ^ br0[:nB]
                for q in np.nonzero(neq)[0]:
                    w = np.nonzero(x[:, q])[0]
                    if w.size == 0:
                        stage_b[e]["no branch differs"] += 1
                        continue
                    v = int(x[w[0], q])
                    b = int(w[0]) * 32 + (v & -v).bit_length() - 1
                    last = "before the first stage"
                    for nb, _, name in marks[q]:
                        if nb <= b:
                            last = name
                        else:
                            break
                    stage_b[e][last] += 1
            del fr
    del base
    print(f"columns {c0}..{c1 - 1} done", flush=True)
R = {"columns": int(ncol), "dt": DT, "draws": DRAWS, "semi_sedi_flag": int(ctx["semi_sedi_flag"][0]), "sizes": {}}
for e in SIZES:
    big = {f: worst[e][f] for f in WATCH}
    anyp = np.maximum.reduce([big[f] for f in ("qr", "nr", "qg", "rain_precip", "graupel_liquid_equiv_precip")])
    heat = np.maximum(big["t"], big["qv"])
    row = {"free_differs_from_held_in_any_word": int(differs[e].sum()),
           "rain_or_graupel_or_precip_moved_over": {str(b): int((anyp > b).sum()) for b in (1e-9, 1e-6, 1e-3, 1e-1)},
           "temperature_or_vapour_moved_over": {str(b): int((heat > b).sum()) for b in (1e-12, 1e-9, 1e-6, 1e-3)},
           "largest_by_field": {f: float(big[f].max()) for f in WATCH},
           "by_category_moved_over_1e-3": {c: [int(((anyp > 1e-3) & (cats == c)).sum()), int((cats == c).sum())]
                                           for c in sorted(set(cats))},
           "columns_with_rain_moved_over_1e-3": [int(((anyp > 1e-3) & has_rain).sum()), int(has_rain.sum())],
           "columns_with_graupel_moved_over_1e-3": [int(((anyp > 1e-3) & has_graupel).sum()), int(has_graupel.sum())],
           "worst_columns": [int(c) for c in np.argsort(-anyp)[:20]],
           "moved_columns": [int(c) for c in np.nonzero(anyp > 1e-3)[0]],
           "first_differing_branch_stage": dict(stage_b[e].most_common(12))}
    R["sizes"][f"{e:g}"] = row
    print(f"size {e:g}: free differs from held in {row['free_differs_from_held_in_any_word']} of {ncol} columns; rain, "
          f"graupel or surface precipitation moved by more than 1e-9/1e-6/1e-3/1e-1 of the column maximum in "
          f"{list(row['rain_or_graupel_or_precip_moved_over'].values())}; temperature or vapour by more than "
          f"1e-12/1e-9/1e-6/1e-3 in {list(row['temperature_or_vapour_moved_over'].values())}", flush=True)
    print("   largest by field:", {f: f"{v:.1e}" for f, v in row["largest_by_field"].items()}, flush=True)
    print("   by category (moved over 1e-3, of):", row["by_category_moved_over_1e-3"], "| with rain:",
          row["columns_with_rain_moved_over_1e-3"], "with graupel:", row["columns_with_graupel_moved_over_1e-3"], flush=True)
    if MARKS:
        print("   first differing branch falls in:", row["first_differing_branch_stage"], flush=True)
if MARKS:
    R["semilagrangian_calls_per_column"] = {"max": int(sl_calls.max()), "mean": float(sl_calls.mean())}
json.dump(R, open(out_path, "w"), indent=1)
print("wrote", out_path)
