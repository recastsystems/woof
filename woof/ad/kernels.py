"""Load and launch generated tangent-linear and adjoint kernels.

A generated source (``<stem>_tl.cu`` / ``<stem>_ad.cu`` with its
``<stem>_ad_meta.json``, written by ``tools/ad/regen.py``) is compiled through
NVRTC by CuPy with the forward kernel's own compiler options plus the include
path of ``woof/ad/headers`` and ``-DAD_REAL=float|double``.  No compiler, no
shared library, no cargo on the user's machine.  woof's WRF-exact mode
(``GPUWM_WRF_EXACT=1``) is refused by name: see :func:`refuse_wrf_exact`.

Arrays are passed by argument name.  Scatter modes for the adjoint:

* ``"deterministic"`` (mode 2): every thread sweeps its own tape, then one
  thread per input array adds the leaf adjoints in ascending thread order:
  the same bytes every run.  Serial per array: a test-size tool.
* ``"atomic"`` (mode 1): leaf adjoints are added with atomics as each thread
  finishes.  Fast, not bit-repeatable.
* ``"direct"`` (mode 0): plain ``+=``.  Races wherever two threads add into
  the same input word (any stencil), so it is refused unless the kernel is
  declared column-local (each thread reads only the words it alone owns).

A tape overflow raises :class:`woof.ad.tape.TapeOverflow` naming the peak
node count, instead of returning a truncated gradient.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from woof.ad.tape import TapeOverflow

HEADER_DIR = Path(__file__).resolve().parent / "headers"
GENERATED_DIR = Path(__file__).resolve().parent / "kernels" / "generated"

SCATTER_MODES = {"direct": 0, "atomic": 1, "deterministic": 2}
_REAL = {"float32": "float", "float64": "double"}
#: Bytes reserved per workspace element: >= sizeof(ad::RevVar<double>) (24)
#: and sizeof(ad::Dual<double>) (16).
_WORKSPACE_ELEMENT_BYTES = 32
_NODE_BYTES = {"float32": 16, "float64": 24}

_INT_TYPES = {"int": np.int32, "unsigned": np.uint32, "uint32_t": np.uint32, "long": np.int64,
              "int64_t": np.int64, "size_t": np.uint64, "uint64_t": np.uint64, "bool": np.bool_,
              "short": np.int16, "char": np.int8}


class RefusedKernel(ValueError):
    """A derivative kernel or launch mode that would give a wrong gradient."""


def read_meta(stem: str, generated_dir: Path = GENERATED_DIR) -> dict:
    return json.loads((Path(generated_dir) / f"{stem}_ad_meta.json").read_text(encoding="utf-8"))


# -- the card architectures each shipped derivative kernel was proven on ----------------
#
# The same generated source has given right derivatives on one card architecture and wrong
# ones on another (25 Nov 2026: a restrict-qualified in-out view, read back after this
# thread stored to it, came back stale on sm_89 and right on sm_120).  So a kernel's checks
# hold for the architectures they ran on, and the shipped tables say which:
# MANIFEST.json (the self-test kernels, per entry) and kernels/reach/REACH.json (per kernel)
# carry "proven_on", e.g. ["sm_89", "sm_120"].

class UnprovenArchitecture(RefusedKernel):
    """A derivative kernel refused for a recorded breakage: a CUDA major its checks did not pass under on this
    card, or a kernel its record leaves out on this card's architecture.  (An architecture its checks never
    ran on is not refused since 3.0.10: ``require_proven`` warns once.)"""


def card_arch() -> str:
    """This card's architecture as the tables name it, e.g. ``"sm_89"``."""
    import cupy as cp
    return f"sm_{cp.cuda.Device().compute_capability}"


def manifest_proven_on(stem: str, kernel: str, generated_dir: Path = GENERATED_DIR):
    """The architectures ``stem:kernel`` of MANIFEST.json was proven on, or None if it is not listed."""
    path = Path(generated_dir) / "MANIFEST.json"
    if not path.exists():
        return None
    for e in json.loads(path.read_text(encoding="utf-8"))["entries"]:
        if e["stem"] == stem and kernel in e["kernels"]:
            return tuple(e.get("proven_on", ()))
    return None


def require_proven(name: str, proven_on, *, allow_unproven_arch: bool = False) -> str:
    """Run ``name`` on any card; say so once when this architecture is not among ``proven_on``.

    The architectures in the tables are where the checks were measured, not an
    admission list: no breakage is known elsewhere.  On another architecture one
    log line names the measured ones and the check that would measure this card
    (``woof adjoint-test``).  ``allow_unproven_arch`` is still accepted and changes
    nothing.  Returns this card's architecture (recorded in receipts)."""
    arch = card_arch()
    proven = tuple(proven_on or ())
    if arch not in proven:
        note_unmeasured_arch(name, arch, proven)
    return arch


_UNMEASURED_NOTED: set[tuple[str, str]] = set()


def note_unmeasured_arch(name: str, arch: str, proven) -> None:
    """One line per (kernel family, architecture) that is not among the measured ones."""
    key = (str(name).split(":")[0], str(arch))
    if key in _UNMEASURED_NOTED:
        return
    _UNMEASURED_NOTED.add(key)
    import sys
    measured = ", ".join(proven) if proven else "none recorded"
    print(f"woof.ad: {name}: card architecture {arch} is not among the measured ones "
          f"({measured}); `woof adjoint-test CASE` is this card's check", file=sys.stderr,
          flush=True)


class _DirectModule:
    """A module compiled at woof's direct NVRTC boundary, as the engine's strict-option kernels are."""

    def __init__(self, module, mapping):
        self._module, self._mapping = module, mapping or {}

    def get_function(self, name):
        return self._module.get_function(self._mapping.get(name, name))


@lru_cache(maxsize=None)
def _module(path: str, options: tuple, precision: str, with_scatter: bool, route: str):
    import cupy as cp
    code = Path(path).read_text(encoding="utf-8")
    real = _REAL[precision]
    opts = tuple(options) + (f"-I{HEADER_DIR}", f"-DAD_REAL={real}")
    names = (f"ad::ad_deterministic_scatter_kernel<{real}>",) if with_scatter else None
    from types import SimpleNamespace
    from woof.certify.kernel_manifest import record_module
    key = f"woof.ad:{Path(path).name}:{precision}"
    try:
        if route == "direct":
            # The engine compiles its units with explicit IEEE options at
            # woof.nvrtc_ptx_cache's direct boundary, not through RawModule;
            # the derivative kernels take the same compiler with the same options.
            from woof import nvrtc_ptx_cache
            image, mapping = nvrtc_ptx_cache.compile_using_nvrtc(
                code, opts, None, "gpuwm_ad.cu", name_expressions=names)
            module = cp.cuda.function.Module()
            module.load(image.encode() if isinstance(image, str) else image)
            kind = "ptx" if isinstance(image, str) or image.startswith(b"//") else "cubin"
            record_module(key, source=code, options=opts, module=SimpleNamespace(**{kind: image}))
            return _DirectModule(module, mapping)
        module = cp.RawModule(code=code, options=opts, name_expressions=names)
        module.compile()
        record_module(key, source=code, options=opts, module=module)
    except Exception as exc:  # NVRTC errors: name the refusal when it is one
        text = str(exc)
        if "deleted function" in text and ("operator double" in text or "operator float" in text):
            raise RefusedKernel(
                f"{Path(path).name}: the kernel casts an active value to another floating type; "
                "operator overloading would drop that derivative") from exc
        raise
    return module


#: A quiet NaN with a payload no arithmetic produces: marks in-out words the
#: adjoint kernel leaves unwritten.
_SENTINEL_BITS = {"float32": 0x7FC5A5A5, "float64": 0x7FF8A5A5A5A5A5A5}
_BITS = {"float32": np.uint32, "float64": np.uint64}


class DerivativeKernels:
    """The tangent-linear and adjoint kernels generated from one forward source.

    stem          generated file stem (``<stem>_tl.cu``)
    options       the forward kernel's NVRTC options (``woof.core.kernels.module_options``)
    precision     "float32" (the released kernels' precision: primal words match the
                  engine's) or "float64" (a diagnostic: the same source evaluated in double)
    column_local  kernel names whose threads each read only words no other thread
                  reads; only these may use scatter="direct"
    """

    def __init__(self, stem: str, *, options, precision: str = "float32",
                 generated_dir: Path = GENERATED_DIR, column_local=(), route: str | None = None):
        if precision not in _REAL:
            raise ValueError(f"precision must be float32 or float64, got {precision!r}")
        refuse_wrf_exact()
        self.stem = stem
        self.options = tuple(options)
        # woof's loader compiles plain ("-std=c++17",) units with CuPy's
        # RawModule and units with explicit IEEE options at its direct NVRTC
        # boundary; the derivative kernels follow the same route.
        self.route = route or ("rawmodule" if self.options == ("-std=c++17",) else "direct")
        self.precision = precision
        self.dtype = np.dtype(precision)
        self.generated_dir = Path(generated_dir)
        self.meta = read_meta(stem, self.generated_dir)
        self.column_local = frozenset(column_local)
        self._args = {k["name"]: k["args"] for k in self.meta["kernels"]}

    def args(self, kernel: str) -> list:
        try:
            return self._args[kernel]
        except KeyError:
            raise KeyError(f"{self.stem} has no generated kernel {kernel!r} "
                           f"(has {sorted(self._args)})") from None

    def _refuse_rounded_doubles(self, kernel: str) -> None:
        """A double array made active is carried at AD_REAL: in float32 it would be rounded
        to float, and the derivative would belong to a different function from the kernel's."""
        if self.precision != "float32":
            return
        rounded = [a["name"] for a in self.args(kernel)
                   if a["role"] in ("in", "out", "inout") and a["type"] == "double"]
        if rounded:
            raise RefusedKernel(
                f"{kernel}: active double array(s) {', '.join(rounded)} would be rounded to float in "
                "float32 derivative kernels; use precision='float64' for this kernel")

    def active_inputs(self, kernel: str) -> list:
        return [a["name"] for a in self.args(kernel) if a["role"] in ("in", "inout")]

    def active_outputs(self, kernel: str) -> list:
        return [a["name"] for a in self.args(kernel) if a["role"] in ("out", "inout")]

    # -- argument marshalling ------------------------------------------------
    def _scalar(self, a, value):
        if a["type"] in ("real", "float", "double") or a["type"] == self.meta.get("scalar_type"):
            return self.dtype.type(value)
        return _INT_TYPES.get(a["type"], np.int32)(value)

    def _active(self, array):
        import cupy as cp
        return cp.ascontiguousarray(cp.asarray(array, dtype=self.dtype))

    def _function(self, mode: str, kernel: str, scatter: bool = False):
        path = self.generated_dir / f"{self.stem}_{mode}.cu"
        module = _module(str(path), self.options, self.precision, scatter, self.route)
        return module, module.get_function(f"{kernel}_{mode}")

    def tangent(self, kernel: str, grid, block, values: dict, tangents: dict, scalars: dict):
        """Run the tangent-linear kernel.

        values    every pointer argument by name (outputs give the shape)
        tangents  directions of the active inputs (missing ones are zero)
        returns   (outputs, output_tangents), dicts of device arrays
        """
        import cupy as cp
        self._refuse_rounded_doubles(kernel)
        launch, outs, douts = [], {}, {}
        for a in self.args(kernel):
            name, role = a["name"], a["role"]
            if role == "in":
                v = self._active(values[name])
                d = self._active(tangents[name]) if name in tangents else cp.zeros_like(v)
                launch += [v, d]
            elif role == "out":
                v = cp.zeros(values[name].shape, self.dtype)
                d = cp.zeros_like(v)
                outs[name], douts[name] = v, d
                launch += [v, d]
            elif role == "inout":
                vin = self._active(values[name])
                din = self._active(tangents[name]) if name in tangents else cp.zeros_like(vin)
                # A word the kernel does not write keeps its value and its
                # tangent (derivative 1); the in-out view reads the word as it
                # is now, so it starts from the input value and input tangent.
                vout, dout = vin.copy(), din.copy()
                outs[name], douts[name] = vout, dout
                launch += [vin, din, vout, dout]
            elif role == "workspace":
                launch.append(cp.zeros(int(values[name].size) * _WORKSPACE_ELEMENT_BYTES, np.uint8))
            elif role == "passive_ptr":
                launch.append(values[name])
            else:
                launch.append(self._scalar(a, scalars[name]))
        _, fn = self._function("tl", kernel)
        fn(tuple(grid), tuple(block), tuple(launch))
        return outs, douts

    def adjoint(self, kernel: str, grid, block, values: dict, seeds: dict, scalars: dict, *,
                scatter: str = "deterministic", max_nodes: int = 4096):
        """Run the adjoint kernel.

        values  every pointer argument by name
        seeds   adjoints of the active outputs (missing ones are zero)
        returns (outputs, gradients, info): gradients of the active inputs by name;
                info has the peak tape nodes per thread
        """
        import cupy as cp
        if scatter not in SCATTER_MODES:
            raise ValueError(f"scatter must be one of {sorted(SCATTER_MODES)}")
        if scatter == "direct" and kernel not in self.column_local:
            raise RefusedKernel(
                f"{kernel}: scatter='direct' adds leaf adjoints with plain +=, which races when two "
                "threads read the same input word (a stencil); declare the kernel column-local "
                "only if each thread reads words no other thread reads, or use 'deterministic' "
                "or 'atomic'")
        self._refuse_rounded_doubles(kernel)
        launch, outs, grads, grad_order, passthrough = [], {}, {}, [], []
        for a in self.args(kernel):
            name, role = a["name"], a["role"]
            if role == "in":
                v = self._active(values[name])
                g = cp.zeros_like(v)
                grads[name] = g
                grad_order.append((a["array_id"], g))
                launch += [v, g]
            elif role == "out":
                v = cp.zeros(values[name].shape, self.dtype)
                gy = self._active(seeds[name]) if name in seeds else cp.zeros_like(v)
                outs[name] = v
                launch += [v, gy]
            elif role == "inout":
                vin = self._active(values[name])
                # The adjoint kernel only writes vout (its reads come from vin or
                # from the thread's own stores), so vout starts as a sentinel
                # that marks the words the kernel leaves alone.
                bits = _BITS[self.precision]
                vout = cp.full(vin.shape, _SENTINEL_BITS[self.precision], bits).view(self.dtype)
                gy = self._active(seeds[name]) if name in seeds else cp.zeros_like(vin)
                gx = cp.zeros_like(vin)
                outs[name], grads[name] = vout, gx
                passthrough.append((vin, vout, gy, gx))
                grad_order.append((a["array_id"], gx))
                launch += [vin, vout, gy, gx]
            elif role == "workspace":
                launch.append(cp.zeros(int(values[name].size) * _WORKSPACE_ELEMENT_BYTES, np.uint8))
            elif role == "passive_ptr":
                launch.append(values[name])
            else:
                launch.append(self._scalar(a, scalars[name]))
        threads = int(np.prod(grid)) * int(np.prod(block))
        nodes = cp.zeros(threads * max_nodes * _NODE_BYTES[self.precision], np.uint8)
        adj = cp.zeros(threads * max_nodes, self.dtype)
        overflow = cp.zeros(1, np.int32)
        peak = cp.zeros(1, np.uint32)
        thread_nodes = cp.zeros(threads, np.uint32) if scatter == "deterministic" else None
        launch += [nodes, adj, np.uint64(threads), np.uint32(max_nodes), overflow,
                   np.int32(SCATTER_MODES[scatter]),
                   thread_nodes if thread_nodes is not None else np.uint64(0), peak]
        module, fn = self._function("ad", kernel, scatter == "deterministic")
        fn(tuple(grid), tuple(block), tuple(launch))
        if int(overflow.get()[0]):
            raise TapeOverflow(
                f"{kernel}: a thread's tape passed {max_nodes:,} nodes (tape nodes plus one per output "
                f"word the thread stores; peak seen {int(peak.get()[0]):,}); no gradient was formed. "
                "Pass a larger max_nodes.")
        # In-out words the kernel does not write: the value is the input value and
        # the derivative is 1, so the seed passes through to the gradient.
        for vin, vout, gy, gx in passthrough:
            untouched = vout.view(_BITS[self.precision]) == _BITS[self.precision](_SENTINEL_BITS[self.precision])
            vout[untouched] = vin[untouched]
            gx += cp.where(untouched, gy, 0)
        if scatter == "deterministic" and grad_order:
            grad_order.sort(key=lambda t: t[0])
            n_arrays = grad_order[-1][0] + 1
            ptrs = np.zeros(n_arrays, np.uint64)
            for aid, g in grad_order:
                ptrs[aid] = g.data.ptr
            dptrs = cp.asarray(ptrs)
            scat = module.get_function(f"ad::ad_deterministic_scatter_kernel<{_REAL[self.precision]}>")
            scat(((n_arrays + 31) // 32,), (32,),
                 (nodes, adj, thread_nodes, np.uint32(max_nodes), np.uint64(threads), dptrs,
                  np.int32(n_arrays)))
        return outs, grads, {"peak_nodes": int(peak.get()[0]), "threads": threads,
                             "max_nodes": max_nodes, "scatter": scatter}


def forward_source(name: str) -> str:
    """The exact source text the engine compiles for module ``name``."""
    from woof.core.kernels import module_source
    return module_source(name)


def forward_options(name: str) -> tuple:
    """The NVRTC options the engine's loader compiles module ``name`` with.

    Under ``GPUWM_WRF_EXACT=1`` that is the loader's options passed through
    ``woof.wrf_exact.effective_options``, as the engine's compile boundary
    does; :func:`refuse_wrf_exact` keeps the derivative kernels out of that mode.
    """
    from woof import wrf_exact
    from woof.core import kernels
    if name in kernels._DIFFUSION_MODULES:
        # woof.core.kernels._load_diffusion_module's own choice.
        options = kernels.DIFFUSION_OPTIONS
        if not wrf_exact.DIFFUSION_ENABLED:
            options = tuple(o for o in options if "DGPUWM_WRF_EXACT_C_DIFFUSION" not in o)
    else:
        options = kernels.module_options(name)
    if wrf_exact.ENABLED:
        options = wrf_exact.effective_options(options)
    return tuple(options)


#: THE BREAKAGE (checked 3 Dec 2026, refusal audit): in WRF-exact mode the engine compiles other
#: branches of its forward kernels (dycore.cu among them), but the regional adjoint's hand-written
#: families dycore_core, acoustic_adv, elementwise_glue, pbl_sfclay_noah, rrtmgp_rad and thompson_mp
#: carry no GPUWM_WRF_EXACT branch, so a gradient there would be the derivative of a different forward:
#: a wrong answer.  Kept for that reason, not for want of a check.
WRF_EXACT_REFUSAL = (
    "GPUWM_WRF_EXACT=1 is set: in WRF-exact mode the engine compiles other branches of its forward "
    "kernels (dycore.cu and coriolis_map.cu among them), and the regional adjoint's derivative kernels "
    "for the dycore, acoustic, PBL/surface, radiation and Thompson families have no such branch, so "
    "the gradient would be the derivative of a different forward. Unset GPUWM_WRF_EXACT and its "
    "WOOF_WRF_EXACT_* controls to run the derivative.")


def refuse_wrf_exact() -> None:
    """Raise :class:`RefusedKernel` when this process runs woof's WRF-exact mode."""
    from woof import wrf_exact
    if wrf_exact.ENABLED:
        raise RefusedKernel(WRF_EXACT_REFUSAL)
