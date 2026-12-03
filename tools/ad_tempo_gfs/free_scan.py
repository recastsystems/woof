# SPDX-License-Identifier: Apache-2.0
# One column of TEMPO (gfs_v17 column, binary64): the free forward against the branch-held forward along one input
# direction, N copies of the column at h in [-H, H].  Reports where the free forward leaves the held one, by how
# much per output field, and the first log entry (branch bit or integer) that differs.
#   GPUWM_WRF_EXACT=1 free_scan.py COLS.npz OUT.json --cases "73:qi,30:qr" [--n 401] [--H 1e-2,1e-4,1e-6] [--dir random|same]
import json, sys
import numpy as np
cols_path, out_path = sys.argv[1:3]
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
N = int(arg("--n", "401"))
HS = [float(x) for x in arg("--H", "1e-2,1e-4,1e-6").split(",")]
CASES = [c.split(":") for c in arg("--cases", "73:qi").split(",")]
DIR = arg("--dir", "random")
DT = float(arg("--dt", "360"))
import cupy as cp
from woof.core import tempo_runtime as tr
from woof.tempo_assets import ensure_tempo_tables
from woof.ad.tempo_gfs.runtime import TempoGfsTwin, ctx_for, gfs_v17_config, IN_FIELDS, OUT_FIELDS, OUT_SURFACE

MARKS = "--marks" in sys.argv
NAMES = []
if MARKS:
    # stage marks (this tool only): every void process function of the active copy logs (-1000 - id, branch bits so
    # far) into the integer log at its entry, so a log position can be named by the stage it falls in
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
D = np.load(cols_path)
cats = D["category"] if "category" in D else None
ncol, nz = D["t"].shape
rt = tr.TempoRuntime(table_dir=ensure_tempo_tables(), hailaware=False, nz_max=nz, version="v3.2.5", host_constants="gfs")
tw = TempoGfsTwin(rt, nz)
ctx = ctx_for(rt, gfs_v17_config(None), DT, first_call=False)
if "--semi" in sys.argv:
    ctx["semi_sedi_flag"] = int(arg("--semi", "1"))
if "--closed" in sys.argv:
    ctx["rain_snow_closed_flag"] = int(arg("--closed", "0"))
print("semi_sedi_flag", int(ctx["semi_sedi_flag"][0]), "rain_snow_closed_flag", int(ctx["rain_snow_closed_flag"][0]), flush=True)
NIN = len(IN_FIELDS) * nz
OS = {f: slice(m * nz, (m + 1) * nz) for m, f in enumerate(OUT_FIELDS)}
for m, f in enumerate(OUT_SURFACE):
    OS[f] = slice(len(OUT_FIELDS) * nz + m, len(OUT_FIELDS) * nz + m + 1)
R = []
for col, fin in CASES:
    col = int(col)
    rng = np.random.default_rng(7)
    F = {k: cp.asarray(np.ascontiguousarray(np.repeat(D[k][col:col + 1].T, N, axis=1))) for k in IN_FIELDS}
    d = np.zeros((NIN, 1))
    j = IN_FIELDS.index(fin)
    sc = {"t": 1.0, "w": 0.1}.get(fin)
    sc = np.abs(D[fin][col][:, None]) if sc is None else sc
    if DIR == "same":
        sc = {"t": np.abs(D["t"][col][:, None]) * 1e-3}.get(fin, sc)
        d[j * nz:(j + 1) * nz] = sc
    else:
        d[j * nz:(j + 1) * nz] = rng.standard_normal((nz, 1)) * sc
    base = tw.record(F, ctx, np.arange(0, 1), log_branches=True)
    tl = cp.asnumpy(tw.tl(base, cp.asarray(d)))[:, 0]
    y0 = cp.asnumpy(base["yout"])[:, 0]
    nb0, ni0 = int(base["counts"][0, 1]), int(base["counts"][0, 2])
    br0 = cp.asnumpy(base["br"])[:, 0]; il0 = cp.asnumpy(base["il"])[:, 0]
    rep = {"br": cp.repeat(base["br"][:, 0:1], N, axis=1), "il": cp.repeat(base["il"][:, 0:1], N, axis=1),
           "bcap": base["bcap"], "icap": base["icap"]}
    row = {"col": col, "cat": str(cats[col]) if cats is not None else "", "input": fin, "branches": nb0, "ints": ni0,
           "scans": []}
    marks = []
    if MARKS:
        seen = {}
        i = 0
        while i < ni0 - 1:
            if il0[i] <= -1000:
                name = NAMES[-1000 - int(il0[i])]
                seen[name] = seen.get(name, 0) + 1
                marks.append((i, int(il0[i + 1]), f"{name}#{seen[name]}"))
                i += 2
            else:
                i += 1
        row["stages_in_order"] = [m[2] for m in marks]
        print("   stages:", " ".join(f"{m[2]}@{m[1]}" for m in marks), flush=True)

    def stage_of_bit(b):
        last = "before the first stage"
        for _, nb, name in marks:
            if nb <= b:
                last = name
            else:
                break
        return last

    def stage_of_int(i):
        last = "before the first stage"
        for pos, _, name in marks:
            if pos <= i:
                last = name
            else:
                break
        return last
    print(f"== column {col} {row['cat']} input {fin} dir {DIR}: {nb0} branch bits, {ni0} integers logged", flush=True)
    for H in HS:
        h = np.linspace(-H, H, N)
        xp = cp.asarray(np.ascontiguousarray(d * h[None, :]))
        yh = cp.asnumpy(tw.record(F, ctx, np.arange(N), xpert=xp, replay=rep, log_branches=True, keep=False)["yout"])
        fr = tw.record(F, ctx, np.arange(N), xpert=xp, log_branches=True, prune=False)
        yf = cp.asnumpy(fr["yout"])
        cnt = fr["counts"]
        brf = cp.asnumpy(fr["br"]); ilf = cp.asnumpy(fr["il"])
        same = (yf.view(np.uint64) == yh.view(np.uint64)).all(axis=0)
        # log signature per sample: first differing integer and branch bit against the base
        nI = min(ilf.shape[0], il0.shape[0]); nB = min(brf.shape[0], br0.shape[0])
        di = ilf[:nI] != il0[:nI, None]
        first_i = np.where(di.any(axis=0), di.argmax(axis=0), -1)
        db = (brf[:nB] ^ br0[:nB, None]) != 0
        fw = np.where(db.any(axis=0), db.argmax(axis=0), -1)
        first_b = np.full(N, -1)
        for s in np.nonzero(fw >= 0)[0]:
            x = int(brf[fw[s], s] ^ br0[fw[s]])
            first_b[s] = fw[s] * 32 + (x & -x).bit_length() - 1
        n_idiff = di.sum(axis=0)
        # distinct trajectories among the samples (signature = first differing int, its value, first differing bit, counts)
        sig = [(int(first_i[s]), int(ilf[first_i[s], s]) if first_i[s] >= 0 else 0, int(first_b[s]), int(cnt[s, 1]),
                int(cnt[s, 2]), int(n_idiff[s])) for s in range(N)]
        kinds = {}
        for s, g in enumerate(sig):
            kinds.setdefault(g, []).append(s)
        scan = {"H": H, "samples_equal_to_held": int(same.sum()), "distinct_trajectories": len(kinds), "fields": {},
                "trajectories": []}
        for f in list(OUT_FIELDS) + list(OUT_SURFACE):
            dy = yf[OS[f]] - yh[OS[f]]
            t = tl[OS[f]]
            tt = float(t @ t)
            ref = float(np.abs(y0[OS[f]]).max())
            scan["fields"][f] = {
                "max_abs_free_minus_held_over_field_max": float(np.abs(dy).max() / ref) if ref > 0 else None,
                "max_proj_on_tl_in_tl_units": float(np.abs(t @ dy).max() / tt) if tt > 0 else None,
                "tl_norm_over_field_max": float(tt ** 0.5 / ref) if ref > 0 else None}
        for g, ss in sorted(kinds.items(), key=lambda kv: -len(kv[1]))[:8]:
            s = ss[0]
            ib = g[0]
            scan["trajectories"].append({
                "samples": len(ss), "h_first": float(h[ss[0]]), "h_last": float(h[ss[-1]]),
                "first_int_index": ib, "int_base": int(il0[ib]) if ib >= 0 else None, "int_here": g[1] if ib >= 0 else None,
                "first_branch_bit": g[2], "branch_bits": g[3], "ints": g[4], "ints_differing": g[5],
                "equal_to_held": bool(same[s]),
                "qr_change_over_qr_max": float(np.abs(yf[OS["qr"], s] - yh[OS["qr"], s]).max() / max(np.abs(y0[OS["qr"]]).max(), 1e-300))})
        if MARKS:
            from collections import Counter
            cb = Counter(stage_of_bit(int(first_b[q])) for q in range(N) if first_b[q] >= 0 and not same[q])
            ci = Counter(stage_of_int(int(first_i[q])) for q in range(N) if first_i[q] >= 0 and not same[q])
            scan["first_branch_stage"] = dict(cb.most_common(8))
            scan["first_int_stage"] = dict(ci.most_common(8))
            print("    first differing branch falls in:", dict(cb.most_common(6)), "| first differing integer in:",
                  dict(ci.most_common(6)), flush=True)
        row["scans"].append(scan)
        fl = " ".join(f"{f}:{v['max_abs_free_minus_held_over_field_max']:.1e}" for f, v in scan["fields"].items()
                      if v["max_abs_free_minus_held_over_field_max"])
        print(f" H={H:g}: {int(same.sum())}/{N} samples bit-equal to the held forward; {len(kinds)} trajectories; "
              f"max |free-held| / max|field|: {fl}", flush=True)
        for tr_ in scan["trajectories"][:int(arg("--show", "6"))]:
            print("   ", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in tr_.items()}, flush=True)
    R.append(row)
json.dump(R, open(out_path, "w"), indent=1)
print("wrote", out_path)
