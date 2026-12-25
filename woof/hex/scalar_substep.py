"""Scalar transport sub-steps when the vertical or donor Courant bound exceeds 1 (on by default).

MPAS-A's split transport (``config_split_dynamics_transport``, the only schedule hex's v8.4.1 drivers run) moves every
scalar once per model step with the step's time-averaged mass fluxes: a three-stage Runge-Kutta over the whole step,
the last stage with the monotonic flux-corrected limiter. The dynamics take three sub-steps of a third of that step,
but the scalars ordinarily take the whole step at once, so their vertical Courant number is ``|ww| dt rdzw / rho_zz`` with the
FULL step. The low-order upwind flux at the base of the limiter can exhaust a donor even when the
vertical bound passes. It must also be able to supply the sum of the outgoing horizontal and vertical fluxes.
For example, exporting 75% through the top and 50% through a side makes the residual mass of an isolated tracer
negative before any antidiffusive flux is added. Inflow from a neighbor carrying no tracer cannot offset that loss.

THE BREAKAGE THIS PREVENTS (60 km, GFS 2024-05-21 00Z, ``--vertical-spec gfs-v17-l127``, 360 s): the 127-level grid has
layers of 75-130 m between 1 and 2 km and of 230-330 m in the upper troposphere, about half the 55-level grid's.
In the first hours of that run the scalar step's vertical Courant number passed 2 in single columns (2.36 at 9 km over
the East Pacific ITCZ at +1 h, w 2.09 m/s across a 318 m layer), and some 40-80 columns passed 1 in every hourly
frame. The run stopped at step 415 (+41.5 h) with a negative hydrometeor and non-finite density.

Use the larger count from the vertical and donor bounds, over every owned cell and layer. A count N above 1
moves the scalars in N sub-steps of dt/N with the same averaged fluxes, the density
taken linearly from the step's start to its end (the continuity the averaged fluxes satisfy), each sub-step the same
three stages and limiter. A step at or under 1 runs exactly as before: same launches, same words.

Scope: globes and regions, correct physics mode (the default), one card or cooperating same-host ranks. An exact-mode run (native MPAS-A, which takes
no sub-steps; :func:`follow_native_exact`), a run without rank agreement or with rate classes and a forward watched by a derivative recorder keep one
transport step, and so does a region on the reference step (``GPUWM_FWD_SPEED=0``).

THE BREAKAGE A REGION'S SUB-STEPS PREVENT (0.7.4 to 0.7.15, 2.25 km over Iowa, HRRR, 21 May 2024 12Z, 2 h at 20 s): storms pass a
Courant number of 1 at 12 to 20 s, and a region moved its scalars in one step whatever it was: where a cell gave more than it held and was
set back to zero, 0.47 % of the cloud ice and 0.02 % of the snow was water made from nothing, below 0.0001 % with the sub-steps. The specified zone (rings 6 and 7) never chooses the
count: its values come from the boundary file. Its rim is pulled for the length of each part, to the boundary of that part's time.
``WOOF_HEX_SCALAR_SUBSTEP=0`` turns it off. Strict numerics (``--numerics strict``, the proof mode against native
MPAS-A) leaves it off unless ``WOOF_HEX_SCALAR_SUBSTEP=1`` asks for it: native MPAS-A v8.4.2 always moves its
scalars in one transport step, so a strict run that sub-steps can never be native's words. THE BREAKAGE THIS
PREVENTS (60 km x1.163842, GFS 2024-05-21 00Z, mesoscale_reference, strict, exact physics, one card): with sub-steps
on, steps 1 to 5 moved their scalars in 2 sub-steps of 180 s and the 1 h history differed from unmodified CPU MPAS-A
v8.4.2 in 134,387,813 words over 45 variables; with them off it differed in none.

Where it acts. The default (binary64) step is ``CudaDryDycoreDriver._step_device_v841`` in ``cuda_driver.py``, whose
bytes are pinned (woof's gfs_v17 derivative pins, the full-step local-time-step shadow's audit, the x4 driver), so
that file is not edited: :func:`install` gives one driver a copy of that step method whose name
``advance_scalar_transport_cuda_v841`` points at a sub-stepping transport (the method the full-step shadow uses to
observe the same call). Its three stage calls are held and run at the third: at or under 1 as the same three calls
with the same arguments, past 1 as N rounds of three with the density window and dt/N. The fast step
(``GPUWM_FWD_SPEED=1``, ``cuda_driver_fast_v841.py``) calls :func:`plan` itself.
"""
from __future__ import annotations

import dataclasses
import math
import os
from typing import Any

from .regional_v841 import N_RELAX_ZONE

ENV = "WOOF_HEX_SCALAR_SUBSTEP"
COURANT_LIMIT = 1.0
MAX_SUBSTEPS = 8

_KERNEL: dict = {}
_COURANT_SRC = r"""
extern "C" __global__ void hex_scalar_vertical_courant_ceil(
    const float* __restrict__ ww, const float* __restrict__ rho0, const float* __restrict__ rho1,
    const double* __restrict__ rdzw, const double dt, const double limit, const int nlev, const long long ncells,
    const int cap, int* __restrict__ out)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)nlev * ncells;
    if (i >= n) return;
    int k = (int)(i / ncells);
    long long c = i - (long long)k * ncells;
    double fbot = fabs((double)ww[(long long)k * ncells + c]);
    double ftop = fabs((double)ww[(long long)(k + 1) * ncells + c]);
    double r = fmin((double)rho0[i], (double)rho1[i]);
    if (isnan(fbot) || isnan(ftop) || isnan(r)) { out[i] = cap; return; }   /* fmax/fmin would drop a NaN */
    int need = 1;
    if (r > 0.0) {
        double courant = dt * rdzw[k] * fmax(fbot, ftop) / r;
        if (!(courant <= limit)) {                 /* NaN or past the limit */
            double q = ceil(courant / limit);
            need = (q != q || q > (double)cap) ? cap : (int)q;
        }
    }
    out[i] = need;
}
"""
#: The count the plan reads: the same per-layer binary64 arithmetic as ``hex_scalar_vertical_courant_ceil`` above,
#: folded to its maximum on the card (a warp and block maximum, one ``atomicMax`` a block) instead of one int32 written
#: per (layer, cell) and a second pass that takes their maximum. The maximum of the same integers is the same integer,
#: so the count, and every forecast word after it, is unchanged; the (levels, cells) int32 array (36 MB at 60 km L55,
#: 83 MB at L127, allocated every transport step) and the second launch are gone.
_COURANT_MAX_SRC = r"""
extern "C" __global__ void hex_scalar_vertical_courant_max(
    const float* __restrict__ ww, const float* __restrict__ rho0, const float* __restrict__ rho1,
    const double* __restrict__ rdzw, const double dt, const double limit, const int nlev, const long long ncells,
    const long long owned, const int* __restrict__ ring, const int last_ring, const int cap,
    const int nedges, const int width, const float* uh, const int* counts, const int* edges,
    const float* signs, const float* dv, const float* area, int* __restrict__ out_max)
{
    __shared__ int warp_max[32];
    const long long n = (long long)nlev * ncells;
    const long long stride = (long long)gridDim.x * blockDim.x;
    int best = 1;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int k = (int)(i / ncells);
        long long c = i - (long long)k * ncells;
        if (c >= owned || (ring && ring[c] > last_ring)) continue;   // a region's specified zone is set from the edge file
        double fbot = fabs((double)ww[(long long)k * ncells + c]);
        double ftop = fabs((double)ww[(long long)(k + 1) * ncells + c]);
        double r = fmin((double)rho0[i], (double)rho1[i]);
        int need = 1;
        if (isnan(fbot) || isnan(ftop) || isnan(r)) {
            need = cap;
        } else if (r > 0.0) {
            double courant = dt * rdzw[k] * fmax(fbot, ftop) / r;
            if (!(courant <= limit)) {
                double q = ceil(courant / limit);
                need = (q != q || q > (double)cap) ? cap : (int)q;
            }
        }
        best = max(best, need);
        if (nedges && r > 0.0) {
            // A positive acoustic sign means outward. Only the donor side spends this cell's mass.
            double outward = rdzw[k] * (fmax(0., -(double)ww[i]) + fmax(0., (double)ww[i + ncells]));
            double horizontal = 0.;
            for (int s = 0; s < counts[c] && s < width; ++s) {
                const long long slot = c * width + s;
                const int e = edges[slot];
                if (e < 0 || e >= nedges) continue;
                const double flux = (double)signs[slot] * uh[(long long)k * nedges + e];
                horizontal += fmax(0., flux) * dv[e];
            }
            outward += horizontal / area[c];
            // Pass j starts at rho0 + j*(rho1-rho0)/N. The least starting density
            // occurs on the first or last pass. N * min(start) = rho0 + (N-1)*r.
            const double excess = dt * outward / limit - (double)rho0[i];
            if (excess > 0.) {
                double donor = 1. + ceil(excess / r);
                atomicMax(out_max + 1, donor > (double)cap ? cap : (int)donor);
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1)
        best = max(best, __shfl_down_sync(0xffffffffu, best, off));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_max[warp] = best;
    __syncthreads();
    if (warp == 0) {
        best = lane < (int)((blockDim.x + 31) >> 5) ? warp_max[lane] : 1;
        for (int off = 16; off > 0; off >>= 1)
            best = max(best, __shfl_down_sync(0xffffffffu, best, off));
        if (lane == 0 && best > 1) atomicMax(out_max, best);
    }
}
"""
_MAX_KERNEL: dict = {}


def _count_word(cp):
    """The precision the count is formed in: binary32 in a default run, binary64 under strict numerics and with the
    default held off (mpasphys.binary32_source.form)."""
    from .mpasphys.binary32_source import form
    return cp.float32 if form() == "fast" else cp.float64


def _count_source(word, source: str) -> str:
    from .mpasphys.binary32_source import binary32
    return binary32(source) if word().itemsize == 4 else source


def _compiled(cp, held: dict, source: str, entry: str):
    """(word, ``entry`` of ``source`` in this run's precision), compiled once per card and precision."""
    word = _count_word(cp)
    dev = (int(cp.cuda.runtime.getDevice()), word().itemsize)
    if dev not in held:
        held[dev] = cp.RawModule(code=_count_source(word, source)).get_function(entry)
    return word, held[dev]


def _max_kernel(cp):
    return _compiled(cp, _MAX_KERNEL, _COURANT_MAX_SRC, "hex_scalar_vertical_courant_max")


def _per_cell_kernel(cp):
    return _compiled(cp, _KERNEL, _COURANT_SRC, "hex_scalar_vertical_courant_ceil")


def follow_native_exact() -> bool:
    """Exact physics mode reproduces native MPAS-A v8.4.2, whose split transport moves every scalar once per model step
    whatever its vertical Courant number: an exact run takes one transport step per model step. Called by the forecast
    door once the run's physics mode is exact; it sets ``WOOF_HEX_SCALAR_SUBSTEP=0`` for this process and the processes
    it starts unless the user set the word. Returns whether it set it.

    THE BREAKAGE THIS PREVENTS (0.7.4 to 0.7.6): sub-steps were taken in exact mode too, so an exact run whose
    Courant number passed 1 moved its scalars in sub-steps native MPAS does not take (at 120 km and 600 s, on 100 or
    more of 144 steps of a 24 h convection_permitting run), and each such step paid a second transport pass: the
    120 km exact run's step was 7 % slower than 0.7.3's on the same card (2.20 against 2.05 s a forecast hour)."""
    if os.environ.get(ENV, "").strip():
        return False
    os.environ[ENV] = "0"
    return True


def enabled() -> bool:
    """On by default; off with ``WOOF_HEX_SCALAR_SUBSTEP=0``, and off under strict numerics unless set to 1."""
    raw = os.environ.get(ENV, "").strip().lower()
    if raw in ("1", "on", "true", "yes"):
        return True
    if raw in ("0", "off", "false", "no"):
        return False
    if raw == "":
        from . import numerics as _numerics
        return not _numerics.is_strict()
    raise ValueError(f"{ENV} must be 0 or 1, got {raw!r}")


@dataclasses.dataclass
class SubstepPlan:
    count: int = 1
    needed: int = 1
    reason: str = "at or under the limit"
    region: Any = None

    def window(self, index: int, rho_old: Any, rho_new: Any, schedule: Any):
        """(density at the sub-step's start, at its end, the schedule of a 1/count step); the step itself when 1.
        A region is told which part it is in: its rim is pulled for the part's length, to the boundary of the part's
        time (cuda_regional_forecast_v841.scalar_pull_times)."""
        if self.region is not None:
            self.region.scalar_part = (index, self.count)
        if self.count == 1:
            return rho_old, rho_new, schedule
        start, end = density_window(index, self.count, rho_old, rho_new)
        return start, end, scaled_schedule(schedule, self.count)

    def close(self) -> None:
        """The step's scalars have moved: a region's rim pull is a whole step's again."""
        if self.region is not None:
            self.region.scalar_part = (0, 1)


def density_window(index: int, n: int, rho_old: Any, rho_new: Any):
    """The density at the start and end of sub-step ``index`` of ``n``, linear across the step (the step's own arrays
    at its two ends)."""
    if n == 1:
        return rho_old, rho_new
    a, b = index / n, (index + 1) / n
    start = rho_old if index == 0 else rho_old + (rho_new - rho_old) * rho_old.dtype.type(a)
    end = rho_new if index == n - 1 else rho_old + (rho_new - rho_old) * rho_old.dtype.type(b)
    return start, end


def scaled_schedule(schedule: Any, n: int):
    stages = tuple(dataclasses.replace(s, large_timestep=s.large_timestep / n, acoustic_timestep=s.acoustic_timestep / n)
                   for s in schedule.stages)
    return dataclasses.replace(schedule, full_timestep=schedule.full_timestep / n, stages=stages)


def substeps_needed(cp: Any, ww: Any, rho_old: Any, rho_new: Any, rdzw: Any, dt: float, *,
                    limit: float = COURANT_LIMIT, cap: int = MAX_SUBSTEPS + 1,
                    owned_cells: int | None = None) -> int:
    """The whole number of sub-steps that keeps every layer's scalar vertical Courant number at or under ``limit``.

    One launch folds every (layer, cell)'s count to its maximum on the card; one integer is read back. No array is
    written (:data:`_COURANT_MAX_SRC`)."""
    return _transport_counts(cp, ww, rho_old, rho_new, rdzw, dt, limit=limit, cap=cap,
                             owned_cells=owned_cells)[0]


def _transport_counts(cp, ww, rho_old, rho_new, rdzw, dt, *, owned_cells, horizontal=None,
                      limit=COURANT_LIMIT, cap=MAX_SUBSTEPS + 1, rings=None):
    """Vertical and outgoing donor counts with one device read. The latter applies only to limited transport.

    ``rings``: a region's bdyMaskCell. Rings 6 and 7 are set from the boundary file after the transport, and their
    outer stencils reach outside the mesh: they never choose the count."""
    nlev, ncells = int(rho_old.shape[0]), int(rho_old.shape[-1])
    if tuple(ww.shape) != (nlev + 1, ncells) or tuple(rho_new.shape) != (nlev, ncells):
        raise ValueError(f"scalar sub-step: mass flux {tuple(ww.shape)} and density {tuple(rho_old.shape)} "
                         f"are not (levels + 1, cells) and (levels, cells)")
    for name, a in (("ww", ww), ("rho_old", rho_old), ("rho_new", rho_new)):
        if a.dtype != cp.float32 or not a.flags.c_contiguous:
            raise ValueError(f"scalar sub-step: {name} must be C-contiguous float32")
    # Owned cells form a prefix. Halo columns still determine the pitch, but their outer
    # stencils are incomplete and must never select the count for the entire globe.
    owned = ncells if owned_cells is None else int(owned_cells)
    if not 0 < owned <= ncells:
        raise ValueError(f"scalar sub-step: {owned} owned columns out of {ncells}")
    word, kern = _max_kernel(cp)
    rd = rdzw if (getattr(rdzw, "dtype", None) == word and isinstance(rdzw, cp.ndarray)
                  and rdzw.ndim == 1 and rdzw.flags.c_contiguous) else cp.asarray(rdzw, dtype=word).reshape(-1)
    if int(rd.size) != nlev:
        raise ValueError(f"scalar sub-step: rdzw has {int(rd.size)} levels, density {nlev}")
    if horizontal is None:
        geometry = (0,) * 8  # zero edges, so the six unused pointers are never dereferenced
    else:
        from .cuda_transport import _geometry
        mesh, uh = horizontal
        counts, edges, _, _, signs, dv, area, width = _geometry(mesh)
        if (uh.shape != (nlev, dv.size) or uh.dtype != cp.float32 or not uh.flags.c_contiguous
                or counts.size != ncells or area.size != ncells or edges.shape != (ncells, width)
                or signs.shape != edges.shape):
            raise ValueError("scalar sub-step: horizontal flux and mesh extents disagree")
        geometry = (int(dv.size), width, uh, counts, edges, signs, dv, area)
    if rings is not None and (rings.dtype != cp.int32 or int(rings.size) < min(owned, ncells) or not rings.flags.c_contiguous):
        raise ValueError(f"scalar sub-step: the ring table {tuple(rings.shape)} does not cover {owned} columns")
    zone = (0, 0) if rings is None else (rings, N_RELAX_ZONE)
    out = cp.ones((2,), dtype=cp.int32)  # per caller, including two callers on one card
    total = nlev * ncells
    blocks = max(1, min((total + 255) // 256, 4096))
    kern((blocks,), (256,),
         (ww, rho_old, rho_new, rd, word(dt), word(limit), int(nlev), int(ncells), owned, *zone, int(cap), *geometry, out))
    return tuple(map(int, out.get()))


def substeps_needed_per_cell(cp: Any, ww: Any, rho_old: Any, rho_new: Any, rdzw: Any, dt: float, *,
                             limit: float = COURANT_LIMIT, cap: int = MAX_SUBSTEPS + 1) -> Any:
    """Every (layer, cell)'s count as the 0.7.5 kernel wrote it: the reference :func:`substeps_needed` is held to."""
    nlev, ncells = int(rho_old.shape[0]), int(rho_old.shape[-1])
    word, kern = _per_cell_kernel(cp)
    rd = cp.asarray(rdzw, dtype=word).reshape(-1)
    if int(rd.size) != nlev:
        raise ValueError(f"scalar sub-step: rdzw has {int(rd.size)} levels, density {nlev}")
    out = cp.empty((nlev, ncells), dtype=cp.int32)
    total = nlev * ncells
    kern(((total + 255) // 256,), (256,),
         (ww, rho_old, rho_new, rd, word(dt), word(limit), int(nlev), int(ncells), int(cap), out))
    return out


def _cooperates(exchange):
    return (getattr(exchange, "scalar_comm", None) is not None
            and not exchange.skip_d1 and not exchange.skip_final_d)


def plan(driver: Any, ww: Any, rho_old: Any, rho_new: Any, schedule: Any, *, uh: Any = None) -> SubstepPlan:
    """The sub-step plan of one transport step on ``driver`` (a hex v8.4.1 CUDA driver)."""
    region = getattr(driver, "regional_v841", None)
    if not enabled():
        return SubstepPlan(reason=f"{ENV}=0")
    try:
        from woof.core import launch_observer as _lo
        observed = _lo.OBSERVER is not None
    except ImportError:
        observed = False
    if observed:
        # A derivative recorder watches this forward (woof.core.launch_observer): it is told about one transport
        # step per model step, as the forward it differentiates was run; the sub-steps are a forecast's own.
        return SubstepPlan(reason="a launch observer is attached: unchanged")
    exchange = getattr(driver, "halo_exchanger_v841", None)
    if exchange is not None and not _cooperates(exchange):
        if not getattr(driver, "_scalar_substep_multirank_said", False):
            print(f"hex scalar transport: sub-steps are not taken with rate classes, or with ranks that cannot agree "
                  f"on their count; one transport step per model step ({ENV})", flush=True)
            driver._scalar_substep_multirank_said = True
        return SubstepPlan(reason="several cards: unchanged")
    import cupy as cp
    rdzw = getattr(driver, "_scalar_substep_rdzw", None)
    if rdzw is None:
        rdzw = cp.asarray(driver.atmosphere.vertical.rdzw, dtype=_count_word(cp))
        driver._scalar_substep_rdzw = rdzw
    try:
        owned = (exchange.tables.n_owned_cells if exchange is not None else
                 None if region is None else int(region.n_cells_solve))
        limited = uh is not None and (driver.config.config_monotonic or driver.config.config_positive_definite)
        counts = _transport_counts(cp, ww, rho_old, rho_new, rdzw, float(schedule.full_timestep),
                                   owned_cells=owned, horizontal=(driver.atmosphere.mesh, uh) if limited else None,
                                   rings=None if region is None else region.bdy_mask_cell)
    except ValueError as error:
        if not getattr(driver, "_scalar_substep_layout_said", False):
            print(f"hex scalar transport: sub-steps not taken on this layout ({error}); one transport step per "
                  f"model step", flush=True)
            driver._scalar_substep_layout_said = True
        if exchange is None:
            return SubstepPlan(reason=f"layout: {error}")
        counts = None
    chosen = _choose(driver, exchange, counts, float(schedule.full_timestep))
    chosen.region = region
    return chosen


def _choose(driver, exchange, counts, dt):
    if exchange is not None:
        counts = exchange.agree_scalar_count(counts, MAX_SUBSTEPS)
    vertical, donor = counts or (1, 1)
    need = max(vertical, donor)
    if need <= 1:
        return SubstepPlan()
    count = min(need, MAX_SUBSTEPS)
    if donor > vertical:
        changed = int(getattr(driver, "_scalar_donor_steps", 0)) + 1
        driver._scalar_donor_steps = changed
        if changed <= 5 or changed % 100 == 0:
            print(f"hex scalar donor: vertical requires {vertical}, combined requires {donor} "
                  f"(steps raised so far {changed})", flush=True)
    _say(driver, need, count, dt)
    reason = "donor outflow past the limit" if donor > vertical else "vertical Courant number past the limit"
    return SubstepPlan(count=count, needed=need, reason=reason)


def _observed() -> bool:
    try:
        from woof.core import launch_observer as _lo
    except ImportError:
        return False
    return _lo.OBSERVER is not None


def _say(counter: Any, need: int, count: int, dt: float) -> None:
    seen = int(getattr(counter, "_scalar_substep_steps", 0)) + 1
    counter._scalar_substep_steps = seen
    counter._scalar_substep_max = max(int(getattr(counter, "_scalar_substep_max", 1)), need)
    if seen <= 5 or seen % 100 == 0:
        print(f"hex scalar transport: Courant number past {COURANT_LIMIT:g} at this step "
              f"(sub-steps needed {need}{', capped' if need > MAX_SUBSTEPS else ''}): scalars moved in {count} "
              f"sub-steps of {dt / count:g} s (steps so far {seen}, most needed {counter._scalar_substep_max})",
              flush=True)


class _Held:
    """What a held first or second stage call hands back: the driver reads only ``.scalars`` (it passes it to the
    next stage call, which is held too, and checks it is finite: it is the copy of the step's start scalars)."""
    __slots__ = ("scalars",)

    def __init__(self, scalars: Any):
        self.scalars = scalars


def substep_transport(native: Any, counter: Any, *, need_fn: Any = None, copy: Any = None) -> Any:
    """The sub-stepping stand-in for ``advance_scalar_transport_cuda_v841`` in one driver's default step.

    ``native`` is the real function; ``counter`` keeps the count of sub-stepped steps (the driver). On one card the stage 1 and 2
    calls of a global split transport are held; at stage 3 the number of sub-steps N is read (``need_fn(ww, rho_old,
    rho_new, rdzw, dt)``, the card count by default) and the three calls run N times. With N = 1 they run once with
    exactly the arguments the driver gave (the second call's input is the first call's output, as in the driver).
    With cooperating ranks, agree at stage 1 and advance the first pass in the driver so its halo exchanges
    see each stage's result. Repeat the same exchanges and calls here for any subsequent pass.
    A regional call (``config_apply_lbcs``), a call without rank agreement on a split mesh, a call under a derivative recorder or with
    the switch off goes straight to ``native``."""
    held: dict = {}

    def _count(ww, rho_old, rho_new, rdzw, dt, horizontal):
        import cupy as cp
        r = getattr(counter, "_scalar_substep_rdzw", None)
        if r is None:
            r = cp.asarray(rdzw, dtype=_count_word(cp))
            counter._scalar_substep_rdzw = r
        exchange = getattr(counter, "halo_exchanger_v841", None)
        owned = None if exchange is None else exchange.tables.n_owned_cells
        return _transport_counts(cp, ww, rho_old, rho_new, r, dt, owned_cells=owned, horizontal=horizontal)

    def _copy(a):
        import cupy as cp
        return cp.array(a, copy=True)

    copy_of = copy or _copy

    def count(a, k, dt, exchange):
        try:
            fields = (a[7], a[4], a[5], k.get("rdzw"), dt)
            limited = k.get("config_monotonic") or k.get("config_positive_definite")
            counts = ((int(need_fn(*fields)), 1) if need_fn is not None else
                      _count(*fields, (a[0], a[6]) if limited else None))
        except ValueError as error:
            if not getattr(counter, "_scalar_substep_layout_said", False):
                print(f"hex scalar transport: sub-steps not taken on this layout ({error})", flush=True)
                counter._scalar_substep_layout_said = True
            counts = None
        return _choose(counter, exchange, counts, dt).count

    def run(calls, n, exchange=None, result=None):
        start = calls[0][0][2]
        rho_old, rho_new = calls[0][0][4], calls[0][0][5]
        old = start
        first = 0
        if exchange is not None:
            # The driver already exchanged and advanced the first three stages in order.
            first, old = 1, result.scalars
        for i in range(first, n):
            if exchange is not None:
                exchange.round_transport(old)
            r0, r1 = density_window(i, n, rho_old, rho_new)
            stage = calls[0][0][3] if i == 0 else copy_of(old)
            for a, k in calls:
                if exchange is not None:
                    exchange.round_transport(stage)
                b = list(a)
                b[2], b[3], b[4], b[5] = old, stage, r0, r1
                if n > 1:
                    b[8] = a[8] / n
                result = native(*b, **k)
                stage = result.scalars
            old = stage
        return result

    def transport(*args, **kwargs):
        exchange = kwargs.get("halo_exchange")
        plain = (len(args) >= 9 and not kwargs.get("config_apply_lbcs")
                 and (exchange is None or _cooperates(exchange))
                 and bool(kwargs.get("config_split_dynamics_transport")) and enabled() and not _observed())
        rk = kwargs.get("rk_step")
        if not plain or rk not in (1, 2, 3):
            if held:
                raise RuntimeError("hex scalar sub-steps: a held transport stage was followed by a call that is not "
                                   f"its next stage (rk_step={rk}); {ENV}=0 runs the transport unheld")
            return native(*args, **kwargs)
        if rk == 1:
            held.clear()
            held["start"] = args[2]
            held["calls"] = []
            if exchange is not None:
                # D already ran for this stage. Deferring it would let the driver's D2/D3
                # publish copies of the unadvanced state, even in a one-pass step.
                held["count"] = count(args, kwargs, float(counter.config.config_dt), exchange)
                held["rho"] = density_window(0, held["count"], args[4], args[5])
        calls = held.get("calls")
        if calls is None or held.get("start") is not args[2] or len(calls) != rk - 1:
            held.clear()
            raise RuntimeError(f"hex scalar sub-steps: transport stage {rk} came without its earlier stages of the "
                               f"same step; {ENV}=0 runs the transport unheld")
        calls.append((args, kwargs))
        if exchange is None:
            if rk < 3:
                return _Held(args[3])
            held.clear()
            return run(calls, count(args, kwargs, float(args[8]), None))
        n = held["count"]
        if n > 1:
            args = (*args[:4], *held["rho"], *args[6:8], args[8] / n, *args[9:])
        result = native(*args, **kwargs)
        if rk < 3:
            return result
        held.clear()
        return run(calls, n, exchange, result) if n > 1 else result

    transport.native = native
    return transport


def install(driver: Any) -> str:
    """Give ``driver`` (a hex v8.4.1 CUDA driver) its sub-stepping default step; returns what was done, in words.

    Nothing is installed when the switch is off, on a regional driver, on a driver without rank agreement
    on several cards, or when the driver's step is not ``cuda_driver.py``'s own (the fast step plans its sub-steps itself)."""
    if not enabled():
        return f"{ENV}=0: not installed"
    if getattr(driver, "regional_v841", None) is not None:
        return "regional route: not installed (the fast step sub-steps a region; the reference step takes one)"
    exchange = getattr(driver, "halo_exchanger_v841", None)
    if exchange is not None and not _cooperates(exchange):
        print(f"hex scalar transport: sub-steps are not taken with rate classes, or with ranks that cannot agree "
              f"on their count; one transport step per model step ({ENV})", flush=True)
        return "several cards: not installed"
    import types
    from . import cuda_driver as _cd
    bound = getattr(driver, "_step_device_v841", None)
    func = getattr(bound, "__func__", None)
    if func is None or func.__code__ is not _cd.CudaDryDycoreDriver._step_device_v841.__code__:
        return "the driver's step is not cuda_driver's own: not installed"
    native = func.__globals__["advance_scalar_transport_cuda_v841"]
    if getattr(native, "native", None) is not None:
        return "already installed"
    private = dict(func.__globals__)
    private["advance_scalar_transport_cuda_v841"] = substep_transport(native, driver)
    stepped = types.FunctionType(func.__code__, private, func.__name__, func.__defaults__, func.__closure__)
    stepped.__kwdefaults__ = func.__kwdefaults__
    driver._step_device_v841 = types.MethodType(stepped, driver)
    return "installed"
