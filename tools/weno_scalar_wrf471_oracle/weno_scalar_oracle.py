"""WRF v4.7.1's advect_scalar_weno and advect_scalar_wenopd against the engine's transport.

The reference is :mod:`run_weno`, the unmodified Fortran compiled by ``build.sh``.  The inputs are the
real-data cases of ``tests/data/wrf471_advect`` and cases made from them here.  The engine's words come
from the launchers a forecast calls.

    python weno_scalar_oracle.py native BUILD_DIR REFERENCE_DIR            (processor: writes the native words)
    GPUWM_WRF_EXACT=1 python weno_scalar_oracle.py compare REFERENCE_DIR RECEIPT.json   (card)
    python weno_scalar_oracle.py compare REFERENCE_DIR RECEIPT.json        (card, the kernel file's fast form)
    WENO_BINARY32=1 python ... compare ...                                 (card, the binary32 text of a plain run)
    GPUWM_WRF_EXACT=1 python weno_scalar_oracle.py processor REFERENCE_DIR RECEIPT.json   (the strict text, no card)
    ... weno_scalar_oracle.py replay|replay-processor CAPTURE_DIR RECEIPT.json   (calls stored by a whole native run)
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

F32 = np.float32
UNWRITTEN = F32(-999999.0)
MODES = {"weno": 10, "wenopd": 11}
FLUXES = ("x", "y", "z", "x_correction", "y_correction", "z_correction",
          "x_limited", "y_limited", "z_limited")


def _changed(case, name, inputs, **metadata):
    return replace(case, name=name, inputs={**case.inputs, **inputs},
                   metadata={**case.metadata, **metadata}, reference={})


def cases():
    """The fixture cases, then the ones this proof adds."""
    from woof.verify.advect_oracle import load_advect_cases
    base = {case.name: case for case in load_advect_cases()}
    out = list(base.values())
    interior, west, steep, front = (base[k] for k in (
        "real_interior", "real_west_boundary", "real_steep_terrain", "limiter_moisture_front"))
    # The sharp edge at a step of 60 s: the limiter has to hold cells back.
    q = front.inputs["scalar_pd"]
    out.append(_changed(front, "front_long_step", {}, dt=60.0))
    # Stripes of moisture and of none across a specified edge.
    edge = np.where(np.arange(q.shape[2]) % 7 < 3, west.inputs["scalar_pd"], F32(0))
    old = np.where(np.arange(q.shape[2]) % 7 < 3, west.inputs["q0"], F32(0))
    out.append(_changed(west, "stripes_specified", {"scalar_pd": edge, "q0": old}, dt=60.0))
    # One pair of edges open, the other periodic.
    out.append(_changed(interior, "periodic_x_open_y", {}, open_y=True))
    out.append(_changed(interior, "open_x_periodic_y", {}, open_x=True))
    # A smooth field: one wave across the domain on a flat base.
    nz, ny, nx = q.shape
    wave = (1e-2 * (1 + 0.1 * np.sin(2 * np.pi * np.arange(nx) / nx)[None, None]
                    * np.cos(2 * np.pi * np.arange(ny) / ny)[None, :, None])
            * np.exp(-np.linspace(0, 6, nz))[:, None, None]).astype(F32)
    out.append(_changed(interior, "smooth_wave", {"scalar_pd": wave, "q0": wave.copy()}))
    # Patches of rain's and snow's size, 1e-14 to 1e-3, with nothing between: over steep terrain and at an open edge.
    rng = np.random.default_rng(20250315)
    patch = np.where(rng.random((nz, ny, nx)) < 0.2, 10.0 ** rng.uniform(-14, -3, (nz, ny, nx)), 0.0).astype(F32)
    out.append(_changed(steep, "steep_terrain_patches", {"scalar_pd": patch, "q0": patch.copy()}, dt=18.0))
    out.append(_changed(base["real_open_boundary"], "open_edge_patches", {"scalar_pd": patch, "q0": patch.copy()}, dt=18.0))
    return tuple(out)


def native_words(case, kind, field, program, *, step=1, orders=None, nested=False, taps=False):
    """The unmodified Fortran on one case: the tendency, and with ``taps`` its face fluxes."""
    from woof.verify.advect_oracle import _memory_shape, write_fortran_input
    if orders:
        case = _changed(case, case.name, {}, **orders)
    if step < 0:                       # the digital filter's backward pass: time_step and dt are both negative
        case = _changed(case, case.name, {}, dt=-case.metadata["dt"])
    if kind == "weno":
        # module_em.F passes the stage field as field_old too.
        case = _changed(case, case.name, {"scalar": case.inputs[field], "scalar_old": case.inputs[field],
                                          "tend_scalar": _start(case, field)})
        routine = "advect_scalar"
    else:
        routine = "advect_scalar_pd"
        case = _changed(case, case.name, {"tend_pd": _start(case, field)})
    with tempfile.TemporaryDirectory() as folder:
        given, got = Path(folder) / "in.bin", Path(folder) / "out.bin"
        write_fortran_input(case, routine, given)
        with given.open("r+b") as f:
            header = np.fromfile(f, dtype="<i4", count=27)
            header[1], header[20], header[26] = MODES[kind], step, 0
            if nested and header[25] & 4:
                header[25] = (header[25] & ~4) | 8
            f.seek(0)
            header.astype("<i4").tofile(f)
        subprocess.run([str(program), str(given), str(got)], check=True)
        words = np.fromfile(got, dtype="<f4")
    nzm, nym, nxm = _memory_shape(case)
    words = words.reshape((10 if taps else 1), nym, nzm, nxm).transpose(0, 2, 1, 3)
    nz, ny, nx = case.shape
    tendency = words[0][:nz, 4:4 + ny, 4:4 + nx].copy()
    outside = words[0].copy()
    outside[:nz, 4:4 + ny, 4:4 + nx] = UNWRITTEN
    if not np.all(outside == UNWRITTEN):
        raise ValueError(f"{case.name}: the native routine wrote outside the domain")
    if not taps:
        return tendency
    shapes = {"x": (nz, ny, nx + 1), "y": (nz, ny + 1, nx), "z": (nz + 1, ny, nx)}
    return tendency, {name: words[1 + n][tuple(slice(o, o + s) for o, s in zip((0, 4, 4), shapes[name[0]]))].copy()
                      for n, name in enumerate(FLUXES)}


def _start(case, field):
    """A tendency that is there already: WRF adds to it."""
    a = case.inputs
    given = a.get({"scalar_pd": "tend_pd", "scalar": "tend_scalar"}.get(field, "tend_" + field))
    return np.zeros(case.shape, F32) if given is None else given


def rows():
    """(case, kind, field, options): theta by advect_scalar_weno, moisture by both."""
    for case in cases():
        yield case, "weno", "scalar", {}
        yield case, "weno", "scalar_pd", {}
        yield case, "wenopd", "scalar_pd", {}


def write_native(build, directory):
    build, directory = Path(build), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    record = {"programs": {p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(build.glob("*/run_weno"))},
              "compiler": (build / "compiler.txt").read_text().splitlines(), "rows": {}}
    same = lambda a, b: np.array_equal(a.view(np.uint32), b.view(np.uint32))
    for case, kind, field, _ in rows():
        name = f"{case.name}-{kind}-{field}"
        reference = native_words(case, kind, field, build / "reference/run_weno")
        tapped, fluxes = native_words(case, kind, field, build / "taps/run_weno", taps=True)
        row = {
            "taps_return_the_pristine_tendency": same(reference, tapped),
            "strict_O2_same": same(reference, native_words(case, kind, field, build / "strict/run_weno")),
            "undefined_locals_do_not_reach_it": same(reference, native_words(case, kind, field, build / "snan/run_weno")),
            "nonfinite": int(np.count_nonzero(~np.isfinite(reference))),
        }
        # WRF fixes both stencils at five whatever the namelist's orders say.
        for h, v in ((5, 5), (3, 3), (2, 2), (6, 6), (4, 4), (0, 3)):
            row[f"orders_h{h}_v{v}_same"] = same(reference, native_words(
                case, kind, field, build / "reference/run_weno",
                orders={"h_sca_adv_order": h, "v_sca_adv_order": v}))
        if case.metadata["specified"]:
            row["nested_edge_same_as_specified"] = same(reference, native_words(
                case, kind, field, build / "reference/run_weno", nested=True))
        backward = native_words(case, kind, field, build / "reference/run_weno", step=-1)
        if kind == "wenopd":
            c = fluxes
            moved = {k: c[k + "_correction"].view(np.uint32) != c[k + "_limited"].view(np.uint32) for k in "xyz"}
            row["faces_the_limiter_cut"] = {k: int(np.count_nonzero(v)) for k, v in moved.items()}
        kept = {"tendency": reference, "backward": backward,
                **{f"flux_{k}": v for k, v in fluxes.items() if kind == "wenopd" or k in "xyz"}}
        row["sha256"] = {k: digest(case, k, v) for k, v in kept.items()}
        record["rows"][name] = row
        np.savez_compressed(directory / f"{name}.npz", **kept)
        print(name, json.dumps(row), flush=True)
    (directory / "native.json").write_text(json.dumps(record, indent=1) + "\n")


#: Faces the engine never takes a flux from: the boundary faces of an open or specified edge.
def owned_faces(case, name):
    nz, ny, nx = case.shape
    shape = {"x": (nz, ny, nx + 1), "y": (nz, ny + 1, nx), "z": (nz + 1, ny, nx)}[name[0]]
    mask = np.ones(shape, bool)
    if name[0] == "x" and case.metadata["open_x"]:
        mask[:, :, (0, -1)] = False
    if name[0] == "y" and case.metadata["open_y"]:
        mask[:, (0, -1), :] = False
    if name[0] == "z":
        mask[(0, -1), :, :] = False
    return mask


def digest(case, key, words):
    """SHA-256 of an array's binary32 words; faces no flux is taken from count as zero."""
    if key.startswith("flux_"):
        words = np.where(owned_faces(case, key[5:]), words, F32(0))
    return hashlib.sha256(np.ascontiguousarray(words, F32).tobytes()).hexdigest()


_FACES = r'''
extern "C" __global__ void weno_scalar_faces(
    const real* q, const real* ru, const real* rv, const real* rw, const real* fnm, const real* fnp,
    real* fx, real* fy, real* fz, int nz, int ny, int nx, int open_x, int open_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y, k = blockIdx.z;
    if (i > nx || j > ny || k > nz) return;
    if (j < ny && k < nz) fx[I3(k,j,i,ny,nx+1)] = open_x
        ? xface_cell_open(q, ru[I3(k,j,i,ny,nx+1)], k, j, i, nx, ny, nx)
        : xface_cell_per(q, ru[I3(k,j,i,ny,nx+1)], k, j, i, nx, ny, nx);
    if (i < nx && k < nz) fy[I3(k,j,i,ny+1,nx)] = open_y
        ? yface_cell_open(q, rv[I3(k,j,i,ny+1,nx)], k, j, i, ny, ny, nx)
        : yface_cell_per(q, rv[I3(k,j,i,ny+1,nx)], k, j, i, ny, ny, nx);
    if (i < nx && j < ny) fz[IDX3(k,j,i)] = zface_half(q, rw[IDX3(k,j,i)], k, j, i, nz, ny, nx, fnm, fnp, 5);
}
'''


def engine_words(case, kind, field, *, backward=False, plain32=False):
    """The engine's tendency and face fluxes for one row, by the launchers a forecast calls."""
    if backward:
        from woof.core.advection import time_direction
        with time_direction(-1):
            return engine_words(_changed(case, case.name, {}, dt=-case.metadata["dt"]), kind, field, plain32=plain32)
    import cupy as cp
    from woof.core import advection, moist
    from woof.core.advection import WENO_SCALAR_TIER, _with_time_sign, launch_flux_div_scalar
    m, (nz, ny, nx) = case.metadata, case.shape
    a = {k: cp.asarray(v) for k, v in case.inputs.items() if v.dtype == F32}
    coord = SimpleNamespace(**{k: a[k] for k in ("rdnw", "rdn", "fnm", "fnp", "c1h", "c2h")},
                            mub2d=a["mub"], mup0=a["mu_perturbation"])
    edges = dict(open_x=bool(m["open_x"]), open_y=bool(m["open_y"]))
    tend = cp.asarray(_start(case, field)).copy()
    q = a[field]
    fluxes = {}
    if kind == "weno":
        launch_flux_div_scalar(q, a["ru"], a["rv"], a["rw"], tend, coord, m["dx"], m["dy"],
                               msf=a["msftx"], has_msf=True, spec=bool(m["specified"]), weno=True, **edges)
        from woof.core.kernels import module_source_int_defines
        tier = _with_time_sign(WENO_SCALAR_TIER)
        source = module_source_int_defines("advection", tier) + _FACES
        if plain32:
            from woof import fp32_source
            source = fp32_source.rewrite(source, ("-std=c++17",))
        faces = [cp.zeros(s, cp.float32) for s in ((nz, ny, nx + 1), (nz, ny + 1, nx), (nz + 1, ny, nx))]
        cp.RawModule(code=source, options=("-std=c++17",)).get_function("weno_scalar_faces")(
            ((nx + 128) // 128, ny + 1, nz + 1), (128, 1, 1),
            (q, a["ru"], a["rv"], a["rw"], a["fnm"], a["fnp"], *faces,
             np.int32(nz), np.int32(ny), np.int32(nx), np.int32(edges["open_x"]), np.int32(edges["open_y"])))
        fluxes = dict(zip("xyz", map(cp.asnumpy, faces)))
    else:
        bufs = [cp.full(s, cp.nan, cp.float32) for s in
                ((nz, ny, nx + 1),) * 2 + ((nz, ny + 1, nx),) * 2 + ((nz + 1, ny, nx),) * 2]
        if not m["specified"] and (edges["open_x"] or edges["open_y"]):
            moist.add_open_pd_boundary_terms(q, a["q0"], a["ru"], a["rv"], tend, m["dx"], m["dy"], **edges)
        moist.launch_pd_fluxes(q, a["q0"], a["ru"], a["rv"], a["rw"], a["muts"], coord, m["dx"], m["dy"], m["dt"],
                               *bufs, msft=a["msftx"], has_msf=True, weno=True, **edges)
        moist.launch_pd_renorm_apply(a["q0"], a["mu_old"], *bufs, tend=tend, coord=coord, dx=m["dx"], dy=m["dy"],
                                     dt=m["dt"], msft=a["msftx"], has_msf=True, **edges)
        fluxes = dict(zip(("x", "x_correction", "y", "y_correction", "z", "z_correction"), map(cp.asnumpy, bufs)))
    return cp.asnumpy(tend), fluxes


def processor_library(name, *, backward=False):
    """The strict text of one unit for the host, or None without a compiler."""
    from on_processor import library
    from woof.core.kernels import module_source_int_defines, TIME_REVERSED_DEFINE
    tier = (("GPUWM_WENO_SCALAR", 1),) + (((TIME_REVERSED_DEFINE, 1),) if backward else ())
    if name == "weno_scalar":
        return library(module_source_int_defines("advection", tier) + _FACES, "flux_div_scalar", "weno_scalar_faces")
    return library(module_source_int_defines("pd_advection", tier), "pd_fluxes", "pd_renorm_apply")


def processor_words(case, kind, field, *, backward=False):
    """:func:`engine_words` from the strict text of the same kernels on the host, without a card."""
    from on_processor import run
    m, (nz, ny, nx), a = case.metadata, case.shape, case.inputs
    tend, q = np.array(_start(case, field), F32), np.ascontiguousarray(a[field])
    x, y, spec = int(m["open_x"]), int(m["open_y"]), int(m["specified"])
    dx_inv, dy_inv, dt = F32(1.0 / m["dx"]), F32(1.0 / m["dy"]), F32(-m["dt"] if backward else m["dt"])
    shapes = {"x": (nz, ny, nx + 1), "y": (nz, ny + 1, nx), "z": (nz + 1, ny, nx)}
    if kind == "weno":
        lib = processor_library("weno_scalar", backward=backward)
        run(lib, "flux_div_scalar", (nx, ny, nz), q, a["ru"], a["rv"], a["rw"], tend, a["rdnw"], a["fnm"], a["fnp"],
            a["msftx"], dx_inv, dy_inv, nz, ny, nx, x, y, 1, spec, 5)
        faces = {k: np.zeros(s, F32) for k, s in shapes.items()}
        run(lib, "weno_scalar_faces", (nx + 1, ny + 1, nz + 1), q, a["ru"], a["rv"], a["rw"], a["fnm"], a["fnp"],
            *faces.values(), nz, ny, nx, x, y)
        return tend, faces
    lib = processor_library("pd_advection", backward=backward)
    if not spec and (x or y):
        _open_edge_terms(q, a["q0"], a["ru"], a["rv"], tend, dx_inv, dy_inv, x, y)
    names = ("x", "x_correction", "y", "y_correction", "z", "z_correction")
    bufs = {k: np.full(shapes[k[0]], np.nan, F32) for k in names}
    run(lib, "pd_fluxes", (nx + 1, ny + 1, nz + 1), q, a["q0"], a["ru"], a["rv"], a["rw"], a["muts"], a["c1h"],
        a["c2h"], a["rdnw"], a["fnm"], a["fnp"], a["msftx"], F32(m["dx"]), F32(m["dy"]), dt, *bufs.values(),
        nz, ny, nx, 1, x, y, 5)
    run(lib, "pd_renorm_apply", (nx, ny, nz), a["q0"], a["mu_old"], *bufs.values(), a["c1h"], a["c2h"], a["rdnw"],
        a["msftx"], dx_inv, dy_inv, dt, tend, nz, ny, nx, 1, x, y, a["mub"], a["mu_perturbation"])
    return tend, bufs


def _open_edge_terms(q, q0, ru, rv, tend, dx_inv, dy_inv, open_x, open_y):
    """advect_scalar_wenopd's radiative-open edge terms, as moist.add_open_pd_boundary_terms writes them."""
    half, zero = F32(0.5), F32(0)
    if open_x:
        ub = np.minimum(half * (ru[..., 0] + ru[..., 1]), zero)
        tend[..., 0] = tend[..., 0] - dx_inv * (ub * (q0[..., 1] - q0[..., 0]) + q[..., 0] * (ru[..., 1] - ru[..., 0]))
        ub = np.maximum(half * (ru[..., -2] + ru[..., -1]), zero)
        tend[..., -1] = tend[..., -1] - dx_inv * (ub * (q0[..., -1] - q0[..., -2]) + q[..., -1] * (ru[..., -1] - ru[..., -2]))
    if open_y:
        vb = np.minimum(half * (rv[:, 0] + rv[:, 1]), zero)
        tend[:, 0] = tend[:, 0] - dy_inv * (vb * (q0[:, 1] - q0[:, 0]) + q[:, 0] * (rv[:, 1] - rv[:, 0]))
        vb = np.maximum(half * (rv[:, -2] + rv[:, -1]), zero)
        tend[:, -1] = tend[:, -1] - dy_inv * (vb * (q0[:, -1] - q0[:, -2]) + q[:, -1] * (rv[:, -1] - rv[:, -2]))


def compare(directory, receipt, *, plain32=False, processor=False):
    from woof.verify.advect_oracle import measure_words
    from woof.wrf_exact import ADVECTION_ENABLED
    directory = Path(directory)
    if processor:
        where = "the strict text on the processor"
    else:
        import cupy as cp
        where = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    result = {"where": where, "strict": processor or bool(ADVECTION_ENABLED), "binary32_text": plain32, "rows": {}}
    total = different = 0
    for case, kind, field, _ in rows():
        name = f"{case.name}-{kind}-{field}"
        with np.load(directory / f"{name}.npz") as f:
            native = {k: f[k] for k in f.files}
        got, fluxes = (processor_words(case, kind, field) if processor
                       else engine_words(case, kind, field, plain32=plain32))
        row = {"tendency": _measure(got, native["tendency"], np.ones(got.shape, bool), measure_words)}
        for key, value in fluxes.items():
            row[f"flux_{key}"] = _measure(value, native[f"flux_{key}"], owned_faces(case, key), measure_words)
        result["rows"][name] = row
        for part in row.values():
            total += part["words"]
            different += part["different_words"]
        if not plain32:
            back, _ = (processor_words if processor else engine_words)(case, kind, field, backward=True)
            row["backward_tendency"] = _measure(back, native["backward"], np.ones(back.shape, bool), measure_words)
            total += back.size
            different += row["backward_tendency"]["different_words"]
        print(name, {k: (v["different_words"], v["words"], v["max_ulp"], f'{v["relative_rms"]:.1e}') for k, v in row.items()}, flush=True)
    result.update(words=total, different_words=different)
    Path(receipt).write_text(json.dumps(result, indent=1) + "\n")
    print("words", total, "different", different)
    return result


def whole_run_calls(folder):
    """The calls a native run stored (capture_native.py), each joined from its ranks to the whole domain."""
    sys.path.insert(0, str(ROOT / "tools" / "port_dyn_options"))
    from replay_capture import assemble
    for first in sorted({p.name.rsplit("-", 2)[0] for p in Path(folder).glob("*.bin")}):
        paths = sorted(Path(folder).glob(first + "-*.bin"))
        one, a = assemble(paths)
        h = one["header"]
        flags = int(h[25])
        edges = bool(flags & 12)
        zero = np.zeros_like(a["mut"])
        case = SimpleNamespace(
            name=first, shape=(int(h[7] - h[6]), int(h[5] - h[4]), int(h[3] - h[2])),
            metadata={"dx": float(F32(1) / one["rdx"]), "dy": float(F32(1) / one["rdy"]), "dt": float(one["dt"]),
                      "specified": edges, "open_x": edges or bool(flags & 48), "open_y": edges or bool(flags & 192)},
            inputs={"field": a["q"], "q0": a["old"], "tend_field": a["tend"], "ru": a["ru"], "rv": a["rv"],
                    "rw": a["rw"], "muts": a["mut"], "mub": a.get("mub", zero), "mu_perturbation": a.get("mu_old", zero),
                    "mu_old": a["mub"] + a["mu_old"] if "mu_old" in a else zero, "msftx": a["msftx"], **{k: a[k] for k in ("c1h", "c2h", "fnm", "fnp", "rdnw", "rdn")}})
        yield case, {10: "weno", 11: "wenopd"}[int(h[1])], a["reference"]


def replay(folder, receipt, *, plain32=False, processor=False):
    """Every stored call of a native run through the engine's launchers (or the strict text on the host)."""
    from woof.verify.advect_oracle import measure_words
    result = {"rows": {}}
    for case, kind, native in whole_run_calls(folder):
        got, fluxes = (processor_words(case, kind, "field") if processor
                       else engine_words(case, kind, "field", plain32=plain32))
        row = _measure(got, native, np.ones(got.shape, bool), measure_words)
        q = case.inputs["field"]
        row.update(kind=kind, nonzero_input=int(np.count_nonzero(q)), largest_input=float(np.abs(q).max()))
        if kind == "wenopd":
            m, a = case.metadata, case.inputs
            c1, c2 = a["c1h"][: q.shape[0], None, None].astype(np.float64), a["c2h"][: q.shape[0], None, None].astype(np.float64)
            old = (c1 * (a["mub"] + a["mu_perturbation"]).astype(np.float64) + c2) * a["q0"]
            row["lowest_mass_after"] = {"native": float((old + m["dt"] * native).min()), "engine": float((old + m["dt"] * got).min())}
        result["rows"][f"{case.name}"] = row
        print(case.name, kind, "different", row["different_words"], "of", row["words"], f'rms {row["relative_rms"]:.2e}',
              "input", row["nonzero_input"], f'{row["largest_input"]:.3e}', row.get("lowest_mass_after", ""), flush=True)
    Path(receipt).write_text(json.dumps(result, indent=1) + "\n")


def _measure(got, reference, mask, measure_words):
    row = measure_words(got[mask], reference[mask])
    row.pop("got_sha256"), row.pop("undefined_words")
    difference = got[mask].astype(np.float64) - reference[mask].astype(np.float64)
    size = float(np.sqrt(np.mean(reference[mask].astype(np.float64) ** 2)))
    row["relative_rms"] = float(np.sqrt(np.mean(difference ** 2))) / size if size else float(np.abs(difference).max())
    if row["different_words"]:
        where = np.argwhere(mask)[[row["first_index"][0], row["worst_index"][0]]]
        row["first_index"], row["worst_index"] = where[0].tolist(), where[1].tolist()
        row["different_by_level"] = _spread(got, reference, mask, 0)
        row["different_by_row"] = _spread(got, reference, mask, 1)
        row["different_by_column"] = _spread(got, reference, mask, 2)
    return row


def _spread(got, reference, mask, axis):
    unequal = (got.view(np.uint32) != reference.view(np.uint32)) & mask
    others = tuple(n for n in range(3) if n != axis)
    return {int(n): int(c) for n, c in enumerate(unequal.sum(axis=others)) if c}


@contextmanager
def binary32_text():
    """Serve the launchers the binary32 text a plain run compiles (woof.fp32), not the file's text."""
    import cupy as cp
    from woof import fp32_source
    from woof.core import advection, kernels, moist
    cache = {}

    def load(name, func, defines=(), shape=()):
        if (name, defines) not in cache:
            source = kernels.module_source_int_defines(name, defines) if defines else kernels.module_source(name)
            cache[name, defines] = cp.RawModule(code=fp32_source.rewrite(source, ("-std=c++17",)), options=("-std=c++17",))
        return cache[name, defines].get_function(func)

    kept = [(module, key, getattr(module, key)) for module in (advection, moist)
            for key in ("get_kernel", "get_kernel_int_defines")]
    for module, key, _ in kept:
        setattr(module, key, load if key.endswith("defines") else lambda name, func, shape=(): load(name, func))
    try:
        yield
    finally:
        for module, key, value in kept:
            setattr(module, key, value)


if __name__ == "__main__":
    if sys.argv[1] == "native":
        write_native(sys.argv[2], sys.argv[3])
    else:
        plain = os.environ.get("WENO_BINARY32") == "1"
        with binary32_text() if plain else nullcontext():
            if sys.argv[1].startswith("replay"):
                replay(sys.argv[2], sys.argv[3], plain32=plain, processor=sys.argv[1] == "replay-processor")
            else:
                compare(sys.argv[2], sys.argv[3], plain32=plain, processor=sys.argv[1] == "processor")
