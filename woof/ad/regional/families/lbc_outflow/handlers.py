# SPDX-License-Identifier: Apache-2.0
# Adjoint and tangent-linear handlers of the outflow edge of a specified domain (kernels/lbc_outflow.cu).
# Lineage of the forward code: woof's own (Apache-2.0).
"""Family ``lbc_outflow``: the edges of a specified domain where the model's own air leaves.

``woof.ingest.lateral_outflow`` writes the boundary tables of one step from the forcing frames and the step's start
state, so what the boundary zone holds depends on the start.  The derivatives of its five column kernels are generated from
the engine's source (``tools/ad/regional/gen_lbc_outflow.py``); that of ``edge_outflow_corner``, a weighted mean of two
tables' words in the square two sides share, is written here.  The tables they write go on to the boundary kernels of
family ``diff_lbc``, whose adjoints already return the tables' cotangents.

The kernels run over the edges alone, so their derivative is computed in double precision whatever arithmetic is in
force (``woof.ad.regional.precision``) and converted at its edge.  Several threads read one word (the first free row, the
column mass); ``gather.cu`` adds their parts in one fixed order, so a launch repeats to the byte.

The forcing frames, the base state, the map factors and the vertical coordinate are constants.
"""
from __future__ import annotations

import json
import pathlib
from functools import lru_cache

import numpy as np

try:  # the handlers run on a card; the tables are read without one
    import cupy as cp
except ImportError:  # pragma: no cover - CPU-only installs
    cp = None

from woof.ad.regional.precision import W

_HERE = pathlib.Path(__file__).resolve().parent
GEN_DIR = _HERE / "generated"
HEADER_DIR = _HERE.parents[2] / "headers"

#: Forcing frames, base state, map factors and vertical coordinate, by argument name: no tangent, no gradient.
CONSTANT_NAMES = frozenset({
    "u_v", "u_t", "v_v", "v_t", "mu_v", "mu_t", "th_v", "th_t", "ph_v", "ph_t", "qv_v", "qv_t", "value", "tendency",
    "mub2d", "msfu", "msfv", "msf", "c1h", "c2h", "c1f", "c2f", "dnw", "thb"})
KERNELS = ("edge_outflow_weight", "edge_outflow_columns", "edge_wind_shape", "edge_outflow_wind", "edge_outflow_scalar")
OUT_INDICES: dict[str, set[int]] = {
    "edge_outflow_weight": {13}, "edge_outflow_columns": set(range(9, 17)), "edge_wind_shape": {14},
    "edge_outflow_wind": {6, 7}, "edge_outflow_scalar": {6, 7}}
#: The launch's thread count, from its own scalar arguments.
_THREADS = {
    "edge_outflow_weight": ("nz", "along"), "edge_outflow_columns": ("along", "width"),
    "edge_wind_shape": ("nz", "along"), "edge_outflow_wind": ("nz", "along", "width"),
    "edge_outflow_scalar": ("nz", "along", "width")}
_BLOCK = 128
#: Card memory one pass of the reverse sweep may take for its tapes, and the entries it may list (the key's 22 bits).
_TAPE_BYTES, _ENTRIES = 192 << 20, 1 << 22
_NODE_BYTES = 32 + 8


@lru_cache(maxsize=1)
def _meta() -> dict:
    meta = json.loads((GEN_DIR / "lbc_outflow_ad_meta.json").read_text(encoding="utf-8"))
    return {k["name"]: k["args"] for k in meta["kernels"]}


CONSTANT_ARGUMENTS: dict[str, set[int]] = {
    k: {i for i, a in enumerate(_meta()[k]) if a["name"] in CONSTANT_NAMES} for k in KERNELS}


def _adjoint_text() -> str:
    """The generated adjoint, its threads taken from a range of the launch (``_ad_first``, ``_ad_count``)."""
    text = (GEN_DIR / "lbc_outflow_ad.cu").read_text(encoding="utf-8")
    tid = "size_t tid = (size_t)blockIdx.x*blockDim.x + threadIdx.x;"
    end = "uint32_t* _ad_peak_nodes)"
    if text.count(tid) != len(KERNELS) or text.count(end) != len(KERNELS):
        raise RuntimeError("the generated outflow adjoint no longer has one flat thread index and one tape a kernel")
    text = text.replace(tid, "size_t tid = (size_t)blockIdx.x*blockDim.x + threadIdx.x; "
                             "if (tid >= _ad_count) return; tid += _ad_first;")
    text = text.replace(end, end[:-1] + ", size_t _ad_first, size_t _ad_count)")
    return text + "\n" + (_HERE / "gather.cu").read_text(encoding="utf-8")


@lru_cache(maxsize=2)
def _module(kind: str):
    from woof.ad.kernels import forward_options
    from woof.certify.kernel_manifest import record_module
    from woof.cuda_subnormals import MARKER, install
    install()
    text = _adjoint_text() if kind == "ad" else (GEN_DIR / "lbc_outflow_tl.cu").read_text(encoding="utf-8")
    source = MARKER + text
    options = tuple(o for o in forward_options("lbc_outflow") if o.lstrip("-").split("=", 1)[0] != "fmad")
    options += (f"-I{HEADER_DIR}", "-DAD_REAL=double", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1")
    module = cp.RawModule(code=source, options=options)
    module.compile()
    record_module(f"woof.ad.regional:lbc_outflow_{kind}", source=source, options=options, module=module)
    return module


def _scalar(spec: dict, value):
    return np.float64(float(value)) if spec["type"] in ("real", "float", "double") else np.int32(int(value))


def _number(kname: str, args, name: str) -> int:
    return int(args[next(i for i, a in enumerate(_meta()[kname]) if a["name"] == name)])


def _double(a):
    return cp.ascontiguousarray(a, dtype=cp.float64)


def _refuse_dry(kname: str, args) -> None:
    if kname == "edge_outflow_columns" and not _number(kname, args, "has_qv"):
        from woof.ad.regional.suite import RefusedOption
        raise RefusedOption("the outflow edge of a run without water vapour has no derivative")


def _make_jvp(kname: str):
    def jvp(meta_launch, pre_args, tangents_in):
        _refuse_dry(kname, pre_args)
        held, launch, out = CONSTANT_ARGUMENTS[kname], [], {}
        for i, (spec, a) in enumerate(zip(_meta()[kname], pre_args)):
            if spec["role"] == "in":
                t = None if i in held else tangents_in.get(i)
                launch += [_double(a), cp.zeros(a.shape) if t is None else _double(t)]
            elif spec["role"] == "out":
                out[i] = cp.zeros(a.shape)
                launch += [cp.zeros(a.shape), out[i]]
            else:
                launch.append(_scalar(spec, a))
        _module("tl").get_function(f"{kname}_tl")(meta_launch["grid"], meta_launch["block"], tuple(launch))
        return {i: d.astype(W.dtype, copy=False) for i, d in out.items()}
    return jvp


#: Tape nodes and listed entries a thread needed at most so far, by kernel and level count.
_ROOM: dict = {}


def _make_bwd(kname: str):
    def bwd(meta_launch, pre_args, cotangents_out, grads_in):
        specs = _meta()[kname]
        if all(cotangents_out.get(i) is None for i in OUT_INDICES[kname]):
            return
        _refuse_dry(kname, pre_args)
        base, inputs = [], []                                # inputs: the generated adjoint's own numbering
        for i, (spec, a) in enumerate(zip(specs, pre_args)):
            if spec["role"] == "in":
                base += [_double(a), np.uint64(0)]           # the sweep leaves its leaves on the tape
                inputs.append(i)
            elif spec["role"] == "out":
                c = cotangents_out.get(i)
                base += [cp.zeros(a.shape), cp.zeros(a.shape) if c is None else _double(c)]
            else:
                base.append(_scalar(spec, a))
        held = CONSTANT_ARGUMENTS[kname]
        mask = sum(1 << n for n, i in enumerate(inputs) if i not in held)
        total = int(np.prod([_number(kname, pre_args, n) for n in _THREADS[kname]]))
        module, key = _module("ad"), (kname, _number(kname, pre_args, "nz"))
        nodes, room = _ROOM.get(key, (512, 32))
        done = 0
        while done < total:
            count = min(total - done, max(1, _TAPE_BYTES // (_NODE_BYTES * nodes)), max(1, _ENTRIES // room))
            entries = _pass(module, kname, base, done, count, nodes, room, mask)
            if isinstance(entries, str):
                nodes, room = (2 * nodes, room) if entries == "tape" else (nodes, 2 * room)
                _ROOM[key] = (nodes, room)
                continue
            for n, word, part in entries:
                i = inputs[n]
                g = grads_in.get(i)
                if g is None:
                    g = grads_in[i] = cp.zeros(pre_args[i].shape, dtype=W.dtype)
                flat = g.reshape(-1)
                flat[word] = (flat[word].astype(cp.float64) + part).astype(flat.dtype)     # each word once
            done += count
    return bwd


def _pass(module, kname, base, first, count, max_nodes, room, mask):
    """One range of threads: [(input number, words, their cotangents)], or what was too small ("tape", "list")."""
    grid = ((count + _BLOCK - 1) // _BLOCK,)
    nodes = cp.empty(count * max_nodes * 32, dtype=cp.uint8)
    adj, counts = cp.empty(count * max_nodes), cp.zeros(count, dtype=cp.uint32)
    full, peak = cp.zeros(1, dtype=cp.int32), cp.zeros(1, dtype=cp.uint32)
    module.get_function(f"{kname}_ad")(grid, (_BLOCK,), (
        *base, nodes, adj, np.uint64(count), np.uint32(max_nodes), full, np.int32(2), counts, peak,
        np.uint64(first), np.uint64(count)))
    if int(full[0]):
        return "tape"
    keys, values = cp.full(count * room, ~np.uint64(0), dtype=cp.uint64), cp.empty(count * room)
    module.get_function("edge_leaves")(grid, (_BLOCK,), (
        nodes, adj, counts, np.uint32(max_nodes), np.int32(count), np.int32(room), np.uint32(mask), keys, values, full))
    if int(full[0]):
        return "list"
    keys = cp.sort(keys)
    used = int((keys != ~np.uint64(0)).sum())
    if not used:
        return []
    keys = keys[:used]
    word = keys >> np.uint64(22)
    new = cp.ones(used, dtype=bool)
    new[1:] = word[1:] != word[:-1]
    start = cp.flatnonzero(new).astype(cp.int32)
    runs = int(start.size)
    part = cp.empty(runs)
    module.get_function("edge_sum_runs")(((runs + _BLOCK - 1) // _BLOCK,), (_BLOCK,),
                                         (keys, values, start, np.int32(runs), np.int32(used), part))
    word = word[start]
    which = word >> np.uint64(36)
    out = []
    for n in range(32):
        if mask >> n & 1:
            at = cp.flatnonzero(which == n)
            if at.size:
                out.append((n, (word[at] & np.uint64((1 << 36) - 1)).astype(cp.int64), part[at]))
    return out


#: edge_outflow_corner's arrays, each read and written: (table crossed, its tendency, table along, its tendency) for u and v.
_CORNER = {False: (0, 1, 2, 3), True: (4, 5, 6, 7)}


@lru_cache(maxsize=16)
def _corner_words(is_v, east, north, donor, spec_zone, width, ny, nx):
    """The square's words of one level, (along, width) of the crossed side's table and of the other's, the crossed
    side's share, and whether each table's tendency is written there (kernels/lbc_outflow.cu edge_corner_meet)."""
    n, a = np.divmod(np.arange(width * width), width)
    keep = (n <= donor) & (a <= donor) & ~((n == donor) & (a == donor))
    n, a = n[keep], a[keep]
    ys, xs = (n, a) if is_v else (a, n)
    xl, yl = (ny + 1, nx) if is_v else (ny, nx + 1)
    on_x = (xl - 1 - ys if north else ys, xs)               # west and east tables: along y, then the distance
    on_y = (ys, yl - 1 - xs if east else xs)                # south and north tables: the distance, then along x
    out, inside = (donor - n).astype(np.float64), n * (donor - a) / donor
    crossed, along = (on_y, on_x) if is_v else (on_x, on_y)
    return tuple(tuple(cp.asarray(i) for i in at) for at in (crossed, along)) + (
        cp.asarray(out / (out + inside)), cp.asarray(n < spec_zone), cp.asarray(a < spec_zone))


def _corner_sides(args):
    dt, (east, north, donor, spec_zone, width, _, ny, nx) = float(args[8]), (int(v) for v in args[9:17])
    for is_v, arrays in _CORNER.items():
        crossed, along, share, wrote_c, wrote_a = _corner_words(is_v, east, north, donor, spec_zone, width, ny, nx)
        yield arrays, (slice(None), *crossed), (slice(None), *along), share, wrote_c / dt, wrote_a / dt


def jvp_edge_outflow_corner(meta_launch, pre_args, tangents_in):
    out = {i: cp.zeros(pre_args[i].shape) if tangents_in.get(i) is None else _double(tangents_in[i]).copy() for i in range(8)}
    for (cv, ct, av, at), c, a, share, per_c, per_a in _corner_sides(pre_args):
        vc, va = out[cv][c], out[av][a]
        met = share * vc + (1.0 - share) * va
        out[cv][c], out[av][a] = met, met
        out[ct][c] += (met - vc) * per_c
        out[at][a] += (met - va) * per_a
    return {i: d.astype(W.dtype, copy=False) for i, d in out.items()}


def bwd_edge_outflow_corner(meta_launch, pre_args, cotangents_out, grads_in):
    bar = {i: cp.zeros(pre_args[i].shape) if cotangents_out.get(i) is None else _double(cotangents_out[i]).copy()
           for i in range(8)}
    for (cv, ct, av, at), c, a, share, per_c, per_a in _corner_sides(pre_args):
        from_c, from_a = bar[ct][c] * per_c, bar[at][a] * per_a
        met = bar[cv][c] + bar[av][a] + from_c + from_a
        bar[cv][c] = share * met - from_c
        bar[av][a] = (1.0 - share) * met - from_a
    for i, g in bar.items():
        if grads_in.get(i) is None:
            grads_in[i] = cp.zeros(pre_args[i].shape, dtype=W.dtype)
        grads_in[i] += g.astype(W.dtype, copy=False)


HANDLERS = {**{k: _make_bwd(k) for k in KERNELS}, "edge_outflow_corner": bwd_edge_outflow_corner}
JVP_HANDLERS = {**{k: _make_jvp(k) for k in KERNELS}, "edge_outflow_corner": jvp_edge_outflow_corner}
