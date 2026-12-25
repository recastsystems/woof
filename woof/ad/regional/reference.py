# SPDX-License-Identifier: Apache-2.0
"""The reference side of the regional gates: the engine with nothing attached.

Run as a script in its own process (``python -I reference.py MODE ...``), with
any installed woof: the released wheel, or this package with ``woof.ad``
never imported.  It builds the built-in case from ``cases.py`` (loaded by
path, so a woof without ``woof.ad`` can run it) and imports nothing of the
adjoint.

  forward CASE N OUT.npz           N steps from the window start; the fields and their hashes
  fd CASE N DIRS.npz GRADS.npz SIZES OUT.json
                                   J(x +- e dx) of the engine at each size e (and its share in
                                   each measured field), the linear term <g, applied step> along
                                   the step the float32 inputs really took, and the count of
                                   discrete switches that changed; on an engine with a launch
                                   observer (this tree; not the 3.0.6 wheel) also the faces where
                                   the monotonic 6th-order filter's limiter decided otherwise
                                   than in the unperturbed run ("diff6_limiter")
"""
from __future__ import annotations

import base64
import gc
import hashlib
import importlib.util
import json
import pathlib
import sys
import time

import numpy as np

ATMOSPHERE = ("u", "v", "w", "thp", "mup", "php", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
LAND = ("tslb", "smois", "sh2o", "tsk")
FIELDS = ATMOSPHERE + LAND
HYDROMETEORS = ("qc", "qr", "qi", "qs", "qg", "ni", "nr")
#: the large-eddy configuration's carrier (km_opt=2)
LES_FIELDS = ("tke",)


def _cases():
    path = pathlib.Path(__file__).with_name("cases.py")
    spec = importlib.util.spec_from_file_location("_gpuwm_ad_regional_cases", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def get_field(state, name):
    return getattr(state, name) if name in ATMOSPHERE or name in LES_FIELDS else state.physics.fields[name]


def state_fields(state) -> tuple:
    """The gated fields this state holds (a large-eddy state has no land fields, and tke when km_opt=2)."""
    out = []
    for f in FIELDS + LES_FIELDS:
        if f in ATMOSPHERE or f in LES_FIELDS:
            ok = getattr(state, f, None) is not None
        else:
            ok = (getattr(getattr(state, "physics", None), "fields", None) or {}).get(f) is not None
        if ok:
            out.append(f)
    return tuple(out)


def set_field(state, name, value):
    if name in LES_FIELDS:
        # written in place: the step's time-t copy and pointer tables keep the carrier's buffer, so a new
        # array set on the state would not be the one the step reads
        getattr(state, name)[...] = value
    elif name in ATMOSPHERE:
        setattr(state, name, value)
    else:
        state.physics.fields[name] = value


#: The limiter test of kernels/diff6.cu (mono == 2), per x and y face, as the kernel evaluates it in float32.
_LIMITER_SRC = r"""
#define PER(i, n) ((((i) % (n)) + (n)) % (n))
extern "C" __global__ void diff6_limiter_state(const float* f, unsigned char* mx, unsigned char* my,
                                               int nlev, int ny, int nys, int nx, int nxs)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    if (i >= nxs || j >= nys || k >= nlev) return;
    int ic = PER(i, nx), jc = PER(j, ny);
    size_t o = ((size_t)k * nys + j) * nxs + i;
#define FX(m) f[((size_t)k * nys + jc) * nxs + PER(ic + (m), nx)]
#define FY(m) f[((size_t)k * nys + PER(jc + (m), ny)) * nxs + ic]
    float dx0 = __fmul_rn(10.0f, (FX(0) - FX(-1))) - __fmul_rn(5.0f, (FX(1) - FX(-2))) + (FX(2) - FX(-3));
    float dy0 = __fmul_rn(10.0f, (FY(0) - FY(-1))) - __fmul_rn(5.0f, (FY(1) - FY(-2))) + (FY(2) - FY(-3));
    mx[o] = (dx0 * (FX(0) - FX(-1)) <= 0.0f) ? 1 : 0;
    my[o] = (dy0 * (FY(0) - FY(-1)) <= 0.0f) ? 1 : 0;
}
"""


class LimiterFlips:
    """Counts the faces where the monotonic 6th-order filter's limiter decides otherwise than in a base run.

    It watches the engine's ``diff6`` launches through ``woof.core.launch_observer`` (reads only), so it needs an
    engine that has the observer and must be attached before the first kernel is fetched.  ``available`` is False
    on an engine without it (the 3.0.6 wheel): the gates then count with this tree's engine, whose forward is the
    wheel's to the byte (G1)."""

    def __init__(self):
        try:
            from woof.core import launch_observer
        except ImportError:
            self.available = False
            return
        import cupy as cp
        self.available = True
        self._cp = cp
        self._lo = launch_observer
        self._fn = None
        self._run = None
        self.base = None
        launch_observer.OBSERVER = self._observe

    def _observe(self, phase, kernel, args, kwargs):
        if phase != "before" or self._run is None or kernel.name != "diff6":
            return
        a = args[2]
        if int(a[10]) != 2:
            return
        cp = self._cp
        if self._fn is None:
            from woof.certify.kernel_manifest import record_module
            mod = cp.RawModule(code=_LIMITER_SRC, options=("--fmad=false",))
            mod.compile()
            record_module("woof.ad.regional:diff6_limiter_state", source=_LIMITER_SRC, options=("--fmad=false",),
                          module=mod)
            self._fn = mod.get_function("diff6_limiter_state")
        nlev, ny, nys, nx, nxs = (int(a[i]) for i in (14, 15, 16, 17, 18))
        mx = cp.empty((nlev, nys, nxs), dtype=cp.uint8)
        my = cp.empty_like(mx)
        self._fn(((nxs + 31) // 32, (nys + 7) // 8, nlev), (32, 8, 1),
                 (a[0], mx, my, np.int32(nlev), np.int32(ny), np.int32(nys), np.int32(nx), np.int32(nxs)))
        self._run.append((mx, my))

    def start(self):
        if self.available:
            self._run = []

    def stop(self, as_base=False, columns=None):
        """End a run; the count of faces that differ from the base run (None for the base run itself).

        With ``columns=(ny, nx)`` (the state's mass grid) ``self.columns`` is also set: (ny, nx) bool, True on the
        two columns either side of every face that decided otherwise (any level, any diff6 launch of the run), or
        on every column when the runs launched diff6 a different number of times."""
        self.columns = None
        if not self.available:
            return None
        run, self._run = self._run, None
        if as_base:
            self.base = run
            return None
        cp = self._cp
        if self.base is None or len(run) != len(self.base):
            if columns is not None:
                self.columns = np.ones(columns, dtype=bool)
            return -1
        count = 0
        mask = cp.zeros(columns, dtype=bool) if columns is not None else None
        for (mx, my), (bx, by) in zip(run, self.base):
            fx, fy = mx != bx, my != by
            count += int(cp.count_nonzero(fx)) + int(cp.count_nonzero(fy))
            if mask is not None:
                flip_columns(fx, fy, mask, cp)
        if mask is not None:
            self.columns = mask.get()
        return count


def flip_columns(fx, fy, mask, xp=np):
    """Mark in ``mask`` ((ny, nx) bool, the mass grid) the two columns beside every flipped face.

    ``fx``, ``fy``: (levels, rows, columns) bool of the x and y faces (a diff6 launch's arrays, rows and columns
    possibly one longer on a staggered field); x face (j, i) lies between columns i - 1 and i of row j, y face
    (j, i) between rows j - 1 and j of column i, periodic."""
    ny, nx = mask.shape
    for flip, dj, di in ((fx.any(axis=0), 0, 1), (fy.any(axis=0), 1, 0)):
        jj, ii = xp.nonzero(flip)
        if jj.size == 0:
            continue
        mask[jj % ny, ii % nx] = True
        mask[(jj - dj) % ny, (ii - di) % nx] = True
    return mask


def record_check(dist="recast-woof") -> dict:
    """Installed files of ``dist`` against its RECORD hashes (a changed file is counted)."""
    import importlib.metadata as md
    try:
        d = md.distribution(dist)
    except md.PackageNotFoundError:
        # run from a source tree (PYTHONPATH): there is no RECORD to check against.  THE BREAKAGE THIS PREVENTS:
        # every reference process of ``woof adjoint-test`` stopped on PackageNotFoundError there
        return {"dist": dist, "version": None, "files_checked": 0, "files_changed": 0, "installed": False}
    checked = changed = 0
    for f in d.files or ():
        if f.hash is None:
            continue
        p = pathlib.Path(f.locate())
        h = base64.urlsafe_b64encode(hashlib.sha256(p.read_bytes()).digest()).rstrip(b"=").decode()
        checked += 1
        changed += h != f.hash.value
    return {"dist": dist, "version": d.version, "files_checked": checked, "files_changed": changed, "installed": True}


def info() -> dict:
    import cupy as cp
    import woof
    p = cp.cuda.runtime.getDeviceProperties(0)
    return {"woof": woof.__version__, "gpuwm_file": woof.__file__, "cupy": cp.__version__,
            "card": p["name"].decode(), "python": sys.executable,
            "adjoint_imported": any(m.startswith("woof.ad") for m in sys.modules)}


def fields(state) -> dict:
    return {f: get_field(state, f).get().copy() for f in state_fields(state)}


def hashes(arrays: dict) -> dict:
    return {f: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for f, a in arrays.items()}


def switches(base_state_end, state_end) -> dict:
    """Discrete things that differ between two end states: integer fields and hydrometeor presence."""
    out = {}
    base_fields = getattr(getattr(base_state_end, "physics", None), "fields", None) or {}
    end_fields = getattr(getattr(state_end, "physics", None), "fields", None) or {}
    for name, a in sorted(base_fields.items()):
        b = end_fields.get(name)
        if b is None or not hasattr(a, "dtype") or a.dtype.kind not in "iub" or a.shape != b.shape:
            continue
        n = int((a != b).sum())
        if n:
            out[name] = n
    for f in HYDROMETEORS:
        if getattr(base_state_end, f, None) is None:
            continue
        n = int(((get_field(base_state_end, f) > 0) != (get_field(state_end, f) > 0)).sum())
        if n:
            out[f"{f}>0"] = n
    return out


def _columns(a, ny: int, nx: int):
    """A device array of differences (bool) reduced to the (ny, nx) columns it touches, or None.

    The last two axes are rows and columns (a staggered axis, ny + 1 or nx + 1,
    marks both columns its face lies between); any leading axis (levels, soil
    layers) is reduced with ``any``.
    """
    if a.ndim < 2:
        return None
    y, x = a.shape[-2:]
    if y not in (ny, ny + 1) or x not in (nx, nx + 1):
        return None
    m = a.reshape((-1, y, x)).any(axis=0)
    if y == ny + 1:
        m = m[:-1] | m[1:]
    if x == nx + 1:
        m = m[:, :-1] | m[:, 1:]
    return m


def column_switches(base_state_end, state_end):
    """The census of :func:`switches`, per column: (ny, nx) bool, True where anything switched.

    A column switches when a hydrometeor's presence or any integer array of the
    state differs between the base run and the perturbed run (the definition
    the real-domain check used).  Integer arrays whose shape does not map to
    columns are counted in the second value (their names), not in the mask.
    """
    ny, nx = get_field(base_state_end, "qv").shape[-2:]
    import cupy as cp
    mask = cp.zeros((ny, nx), dtype=bool)
    unmapped = []
    base_fields = getattr(getattr(base_state_end, "physics", None), "fields", None) or {}
    end_fields = getattr(getattr(state_end, "physics", None), "fields", None) or {}
    for name, a in sorted(base_fields.items()):
        b = end_fields.get(name)
        if b is None or not hasattr(a, "dtype") or a.dtype.kind not in "iub" or a.shape != b.shape:
            continue
        d = cp.asarray(a) != cp.asarray(b)
        if not bool(d.any()):
            continue
        m = _columns(d, ny, nx)
        if m is None:
            unmapped.append(name)
        else:
            mask |= m
    for f in HYDROMETEORS:
        if getattr(base_state_end, f, None) is None:      # a large-eddy Kessler state has no ice
            continue
        mask |= _columns((get_field(base_state_end, f) > 0) != (get_field(state_end, f) > 0), ny, nx)
    return mask.get(), unmapped


def _collect():
    """Free a finished run's card memory now.

    A model state holds its card arrays in reference cycles, so ``del`` does
    not free them; Python's collector runs on object counts, not card bytes,
    and CuPy's out-of-memory retry frees only cached blocks.  Over the 666
    forward runs of a 37-direction one-step gate the unfreed states filled the
    card: the reference process ran out at 8.5 GB (16 GB card) and 11.3 GB
    (32 GB card) on the 48 x 48 x 49 ``storm48calm-real``.
    """
    gc.collect()
    import cupy as cp
    cp.get_default_memory_pool().free_all_blocks()


def _fd_job(cases, case, n, cfg, start, base, dirs_path, grads_path, sizes, out, masks_out=None, limiter=None):
    """J(x +- e dx) at each size for one direction file; the rows of an fd receipt.

    With ``limiter`` (a :class:`LimiterFlips` whose base is the unperturbed run) the faces where the monotonic
    6th-order filter's limiter decides otherwise are counted per run ("diff6_limiter"), and the columns beside
    them are written to the masks file as ``limiter_<sign>_<size>`` (``limiter_columns_<sign>`` counts them)."""
    import cupy as cp
    from woof.core import dycore
    dirs = np.load(dirs_path)
    grads = np.load(grads_path)
    names = tuple(k[3:] for k in dirs.files if k.startswith("dx_"))   # the case's own fields (LES: tke, no land)
    dx = {f: dirs["dx_" + f] for f in names}
    dy = {f: dirs["dy_" + f] for f in names}
    g = {f: grads["g_" + f] for f in names}
    x0 = fields(start)

    ny, nx = get_field(start, "qv").shape[-2:]

    def run(perturb):
        st = cases.snapshot(start)
        for f, xn in perturb.items():
            set_field(st, f, cp.asarray(xn))
        if limiter is not None:
            limiter.start()
        for _ in range(n):
            dycore.step(st, cfg)
        cp.cuda.Stream.null.synchronize()
        run.flips = limiter.stop(columns=(ny, nx)) if limiter is not None else None
        return st

    def J(st):
        return float(sum(np.sum(get_field(st, f).get().astype(np.float64) * dy[f]) for f in names))

    j0 = J(base)
    terms = np.concatenate([(get_field(base, f).get().astype(np.float64) * dy[f]).ravel() for f in names])
    base_dev = {f: get_field(base, f) for f in names}
    terms_sq = {f: (base_dev[f].get().astype(np.float64) * dy[f]) ** 2 for f in names}
    rows, masks = [], {}
    for k, e in enumerate(sizes):
        row = {"size": e}
        moved = {}
        for sgn, tag in ((1.0, "plus"), (-1.0, "minus")):
            pert, lin = {}, 0.0
            for f in names:
                if not np.any(dx[f]):
                    continue
                x = x0[f]
                xn = (x.astype(np.float64) + sgn * e * dx[f]).astype(x.dtype)
                lin += float(np.sum(g[f] * (xn.astype(np.float64) - x.astype(np.float64))))
                pert[f] = xn
            st = run(pert)
            row["J_" + tag] = J(st)
            row["lin_" + tag] = lin
            row["switches_" + tag] = switches(base, st)
            cols, unmapped = column_switches(base, st)
            if run.flips is not None:
                row["switches_" + tag]["diff6_limiter"] = run.flips
                row["limiter_columns_" + tag] = int(limiter.columns.sum())
                masks[f"limiter_{tag}_{k}"] = limiter.columns
            masks[f"{tag}_{k}"] = cols
            row["switching_columns_" + tag] = int(cols.sum())
            row["switches_unmapped_" + tag] = unmapped
            for f in names:
                d = get_field(st, f) != base_dev[f]
                moved[f] = d if f not in moved else (moved[f] | d)
            del st, d
            _collect()
        # the elements either signed run changed: only they can carry the float32 rounding of J+ - J-
        # (an element both runs leave bit for bit equal to the base adds exactly zero to the difference)
        mv = {f: moved[f].get() for f in names}
        row["moved_elements"] = {f: int(m.sum()) for f, m in mv.items() if m.any()}
        row["moved_terms_l2"] = float(np.sqrt(sum(float(np.sum(terms_sq[f][mv[f]])) for f in names)))
        rows.append(row)
    if masks_out:
        np.savez_compressed(masks_out, **masks)
    meta = dict(mode="fd", case=case, steps=n, J0=j0, limiter_flips_counted=limiter is not None,
                weighted_terms_l2=float(np.sqrt(np.sum(terms * terms))), rows=rows)
    return meta



def main(argv) -> int:
    mode = argv[1]
    cases = _cases()
    t0 = time.time()
    if mode == "fdmany":
        # fdmany MANIFEST.json: one case build and one base run for many direction files
        man = json.loads(pathlib.Path(argv[2]).read_text(encoding="utf-8"))
        import cupy as cp
        from woof.core import dycore
        case, n, sizes = man["case"], int(man["steps"]), [float(s) for s in man["sizes"]]
        # "limiter_columns": count the limiter's flips and the columns beside them (cases with diff_6th_opt=2)
        limiter = LimiterFlips() if man.get("limiter_columns") else None     # before the first kernel is fetched
        if limiter is not None and not limiter.available:
            limiter = None
        start, cfg = cases.build_case(case)
        start_hashes = hashes(fields(start))
        base = cases.snapshot(start)
        if limiter is not None:
            limiter.start()
        for _ in range(n):
            dycore.step(base, cfg)
        cp.cuda.Stream.null.synchronize()
        if limiter is not None:
            limiter.stop(as_base=True)
        common = dict(info(), start_hashes=start_hashes, record=record_check())
        for job in man["jobs"]:
            meta = _fd_job(cases, case, n, cfg, start, base, job["dirs"], job["grads"], sizes, job["out"],
                           job.get("masks"), limiter)
            meta.update(common, seconds=time.time() - t0)
            pathlib.Path(job["out"]).write_text(json.dumps(meta, indent=1), encoding="utf-8")
            print(json.dumps({"job": job["out"], "seconds": round(time.time() - t0, 1)}), flush=True)
        return 0
    if mode == "forward":
        case, n, out = argv[2], int(argv[3]), argv[4]
        import cupy as cp
        from woof.core import dycore
        state, cfg = cases.build_case(case)
        start = hashes(fields(state))
        for _ in range(n):
            dycore.step(state, cfg)
        cp.cuda.Stream.null.synchronize()
        end = fields(state)
        meta = dict(info(), mode="forward", case=case, steps=n, start_hashes=start, end_hashes=hashes(end),
                    record=record_check(), seconds=time.time() - t0)
        np.savez(out, __meta__=json.dumps(meta), **end)
        print(json.dumps({k: meta[k] for k in ("woof", "adjoint_imported", "record")}))
        return 0
    if mode == "fd":
        case, n, dirs_path, grads_path, sizes, out = argv[2], int(argv[3]), argv[4], argv[5], argv[6], argv[7]
        import cupy as cp
        from woof.core import dycore
        sizes = [float(s) for s in sizes.split(",")]
        dirs = np.load(dirs_path)
        grads = np.load(grads_path)
        names = tuple(k[3:] for k in dirs.files if k.startswith("dx_"))
        dx = {f: dirs["dx_" + f] for f in names}
        dy = {f: dirs["dy_" + f] for f in names}
        g = {f: grads["g_" + f] for f in names}
        limiter = LimiterFlips()             # before the first kernel is fetched
        start, cfg = cases.build_case(case)
        x0 = fields(start)
        start_hashes = hashes(x0)

        def run(perturb):
            st = cases.snapshot(start)
            if perturb is not None:
                for f, xn in perturb.items():
                    set_field(st, f, cp.asarray(xn))
            limiter.start()
            for _ in range(n):
                dycore.step(st, cfg)
            cp.cuda.Stream.null.synchronize()
            run.limiter_flips = limiter.stop(as_base=perturb is None)
            return st

        def J_fields(st):
            return {f: float(np.sum(get_field(st, f).get().astype(np.float64) * dy[f])) for f in names}

        def J(st):
            return float(sum(J_fields(st).values()))

        base = run(None)
        j0 = J(base)
        j0_fields = J_fields(base)
        terms = np.concatenate([(get_field(base, f).get().astype(np.float64) * dy[f]).ravel() for f in names])
        rows = []
        for e in sizes:
            row = {"size": e}
            for sgn, tag in ((1.0, "plus"), (-1.0, "minus")):
                pert, lin = {}, 0.0
                for f in names:
                    if not np.any(dx[f]):
                        continue
                    x = x0[f]
                    xn = (x.astype(np.float64) + sgn * e * dx[f]).astype(x.dtype)
                    lin += float(np.sum(g[f] * (xn.astype(np.float64) - x.astype(np.float64))))
                    pert[f] = xn
                st = run(pert)
                row["J_" + tag + "_fields"] = J_fields(st)
                row["J_" + tag] = float(sum(row["J_" + tag + "_fields"].values()))
                row["lin_" + tag] = lin
                row["switches_" + tag] = switches(base, st)
                if run.limiter_flips is not None:
                    row["switches_" + tag]["diff6_limiter"] = run.limiter_flips
                del st
                _collect()
            rows.append(row)
            print(json.dumps({"size": e, "J+": row["J_plus"], "J-": row["J_minus"],
                              "lin+": row["lin_plus"], "lin-": row["lin_minus"]}), flush=True)
        meta = dict(info(), mode="fd", case=case, steps=n, start_hashes=start_hashes, J0=j0, J0_fields=j0_fields,
                    limiter_flips_counted=limiter.available,
                    weighted_terms_l2=float(np.sqrt(np.sum(terms * terms))), rows=rows,
                    record=record_check(), seconds=time.time() - t0)
        pathlib.Path(out).write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return 0
    raise SystemExit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
