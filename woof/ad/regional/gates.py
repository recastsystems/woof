# SPDX-License-Identifier: Apache-2.0
"""The four gates on the regional adjoint, on a built-in case (``woof adjoint-test CASE``).

Every gate is the one definition in :mod:`woof.ad.gates`:

G1  The forward the adjoint records ends in the same bytes as the engine run
    with nothing attached, in a separate process (``reference.py``); and, with
    ``reference_python`` given, as that interpreter's woof (the released wheel).
G2  Per kernel: the tangent-linear handler against the adjoint handler on the
    inputs of the first launch of each kernel in a recorded model step.
G3  Finite differences of the engine with nothing attached (separate process)
    against <gradient, dx>, at fixed sizes over four decades.  Over one step
    (the release rule): per direction and per field, the columns where the
    engine switches branch are counted and set aside (``g3_clean``): a column
    that switched in any unmasked run, with a halo, is masked out of both the
    perturbation and the measure, the masked runs are repeated, and the ratio
    is judged on the columns left: pass at three sizes over a decade within
    2 %, fail on a steady wrong fraction, "not judged" when too few columns
    are clean or no size is resolved above single-precision noise.  Over
    several steps: the Taylor / first-order / not-judgeable / fail rule on the
    whole domain.  Directions: white noise on every field, white noise on the
    dynamics fields, a smooth pattern on the dynamics fields, and one field at
    a time (``fields``: white and smooth); each as listed in the receipt.
G4  Two adjoint runs give the same bytes; a zero seed gives exactly zero.
Checkpoints: the gradient through the checkpoint schedule equals the
recording of the whole window byte for byte.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np

from woof.ad import gates as G

__all__ = ["adjoint_test", "SIZES", "DIRECTIONS", "summary_lines", "work_folder", "judge_clean", "clean_table",
           "DEFAULT_DIRECTIONS"]

#: G3 sizes, fixed before any run: 1 down to 1e-4 in half decades (9 sizes, 4 decades).
SIZES = tuple(10.0 ** (-k / 2.0) for k in range(0, 9))

ATMOSPHERE = ("u", "v", "w", "thp", "mup", "php", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
LAND = ("tslb", "smois", "sh2o", "tsk")
FIELDS = ATMOSPHERE + LAND
DYNAMICS = ("u", "v", "w", "thp", "mup", "php")
HYDROMETEORS = ("qc", "qr", "qi", "qs", "qg", "ni", "nr")
SCALE = {"u": 0.5, "v": 0.5, "w": 0.05, "thp": 0.2, "mup": 5.0, "php": 5.0,
         "tslb": 0.1, "smois": 2e-3, "sh2o": 2e-3, "tsk": 0.2, "tke": 0.05}
#: the large-eddy configuration's carrier (km_opt=2), gated where the case has it
LES_FIELDS = ("tke",)

#: direction name -> (perturbed fields, measured fields, pattern)
DIRECTIONS = {
    "white-all": (FIELDS, FIELDS, "white"),
    "white-dyn": (DYNAMICS, DYNAMICS, "white"),
    "smooth-dyn": (DYNAMICS, DYNAMICS, "smooth"),
    "white-qv": (("qv",), DYNAMICS, "white"),
    "white-hyd": (HYDROMETEORS, DYNAMICS, "white"),
    "white-land": (LAND, DYNAMICS, "white"),
}


#: the directions ``woof adjoint-test`` runs when none are given
DEFAULT_DIRECTIONS = ("white-all", "white-dyn", "smooth-dyn", "fields")


def direction_spec(name: str):
    """(perturbed, measured, pattern) of a direction set: a DIRECTIONS row or ``field:<name>[:smooth]``.

    ``field:<f>`` perturbs one prognostic field with white noise and measures
    every field; ``field:<f>:smooth`` the same with the smooth pattern
    (``per-field`` on the command line expands to every white one,
    ``per-field-smooth`` to every smooth one, ``fields`` to both).
    """
    if name in DIRECTIONS:
        return DIRECTIONS[name]
    if name.startswith("field:"):
        f, _, pattern = name[6:].partition(":")
        pattern = pattern or "white"
        if f in FIELDS + LES_FIELDS and f != "sh2o" and pattern in ("white", "smooth"):
            # measured: FIELDS stands for every field the case holds (_directions), tke included
            return ((f, "sh2o") if f == "smois" else (f,)), FIELDS, pattern
    raise KeyError(f"unknown direction {name!r} (known: {', '.join(DIRECTIONS)}, field:<name>[:smooth], "
                   "per-field, per-field-smooth, fields)")


def expand_directions(names, fields=FIELDS) -> tuple:
    out = []
    for n in names:
        if n in ("per-field", "fields"):
            out += [f"field:{f}" for f in fields if f != "sh2o"]
        if n in ("per-field-smooth", "fields"):
            out += [f"field:{f}:smooth" for f in fields if f != "sh2o"]
        if n not in ("per-field", "per-field-smooth", "fields"):
            out.append(n)
    return tuple(dict.fromkeys(out))


def _adj(state, cfg, reg=None, allow_unproven_arch=False, precision=None):
    """The gates measure every window, and every field the large-eddy configuration refuses by default (the TKE
    carrier; cloud water with Thompson)."""
    from woof.ad.regional import session
    return session.Adjoint(state, cfg, regularisation=reg, tke="allow",
                           cloud_water="allow", rain_water="allow", allow_unproven_arch=allow_unproven_arch,
                           precision=precision)


def _scoped_out(n: int, pattern: str, cfg, reg=None) -> str | None:
    """Why a G3 result is reported but not part of the verdict, or None."""
    if reg is not None and reg.active:
        return ("derivative-only options on (" + ", ".join(f"{k}={v}" for k, v in reg.as_dict().items())
                + "): the gradient is that of a smoothed step or one with cloud fraction held, not the "
                "engine's, so finite differences of the engine are reported, not judged")
    if n > 1 and pattern == "white" and int(getattr(cfg, "diff_6th_opt", 0)) == 2:
        return ("several steps, grid-scale directions, monotonic 6th-order filter: the filter's limiter "
                "is linearised as it acts at the base state (docs/adjoint.md); scoped out by name")
    return None


def fields_not_moved(fd: dict, measured) -> list[str]:
    """Measured fields whose share of J the float32 engine did not change at any size, either sign.

    Breakage it prevents: reading such a direction's steady ratio as a wrong
    term.  A field the engine never moves has a finite difference of exactly
    zero while the derivative's share there is not: a trace of graupel adds
    less than one unit in the last place to the float32 total water the
    dynamics read, so a one-step graupel direction on a convective domain read
    a steady 2 to 4 % off with every non-graupel field exactly unmoved, and the
    graupel field itself agreeing to 0.05 % (docs/adjoint.md, "Real
    map-projected domains").  The receipt lists them beside the verdict.
    """
    j0 = fd.get("J0_fields")
    if not j0:
        return []
    out = []
    for f in measured:
        if f not in j0:
            continue
        if all(r.get("J_plus_fields", {}).get(f) == j0[f] and r.get("J_minus_fields", {}).get(f) == j0[f]
               for r in fd["rows"]):
            out.append(f)
    return out


def _directions(x0: dict, perturbed, measured, pattern, seed=20261124, spread=None):
    """dx and dy for a direction set (dx in field units, dy white noise over each field's spread; ``spread`` overrides
    the spread of a field, see :func:`total_spread`)."""
    rng = np.random.default_rng(seed)
    dx, dy = {}, {}
    fields = tuple(x0)
    if perturbed is FIELDS:
        perturbed = fields
    if measured is FIELDS:
        measured = fields
    for f in fields:
        x = x0[f].astype(np.float64)
        if pattern == "smooth":
            ax = [np.linspace(0.0, 1.0, n) for n in x.shape]
            g = np.meshgrid(*ax, indexing="ij")
            ph = rng.random(4) * 6.283
            r = (np.sin(3.1 * g[0] + ph[0]) * np.cos(2.3 * g[-1] + ph[1]) * np.sin(1.7 * g[-2] + ph[2])
                 if x.ndim >= 2 else np.sin(3.1 * g[0] + ph[0]))
        else:
            r = np.clip(rng.standard_normal(x.shape), -3, 3)
        dx[f] = 0.02 * x * r if (f in HYDROMETEORS or f == "qv" or f in LES_FIELDS) else SCALE[f] * r
        s = float(np.std(x)) or float(np.max(np.abs(x))) or 1.0
        if spread and f in spread:
            s = spread[f]
        dy[f] = rng.standard_normal(x.shape) / s
    if "sh2o" in dx and "smois" in dx:
        dx["sh2o"] = dx["smois"].copy()          # Noah ice = smois - sh2o held
    for f in fields:
        if f not in perturbed and not (f == "sh2o" and "smois" in perturbed):
            dx[f] = np.zeros_like(dx[f])
        if f not in measured:
            dy[f] = np.zeros_like(dy[f])
    return dx, dy


def _limiter_kink(res, switches):
    """A failed direction along which the monotonic 6th-order filter's limiter decides otherwise at every size is a
    kink of the forward, not a judgement of the derivative: reported not-judgeable, with the flip counts."""
    if res.outcome != "fail" or res.derivative == 0.0 or not switches:
        return res
    counts = [s["plus"].get("diff6_limiter", 0) + s["minus"].get("diff6_limiter", 0) for s in switches]
    if all(c > 0 for c in counts):
        res.outcome = "not-judgeable"
        res.reason = (f"the monotonic 6th-order filter's limiter decides otherwise on {min(counts)} to {max(counts)} "
                      f"faces at every size (a kink of the forward at the window start; docs/adjoint.md, 'The "
                      f"large-eddy configuration')")
    return res


#: Fields the engine stores as a perturbation of a base state and adds back to it in float32 inside the step.
BASE_OF = {"thp": "thb", "php": "phb", "mup": "mub2d"}


def total_spread(state, fields) -> dict:
    """The spread of ``thp``, ``php`` and ``mup`` as the step holds them (base state plus perturbation).

    J weights a response by one over its spread. On the 100 m storm the perturbation's own spread is tiny against the
    base (thp 0.083 K on thb near 300 K), so one float32 rounding of thb + thp inside the step weighed thousands of
    times the perturbation's spread and set the finite-difference floor: the whole-field TKE row read 1.012, 0.946,
    1.069 with every limiter decision pinned. Weighting by the stored total's spread puts that rounding back at its
    size. Used for the large-eddy configuration."""
    from woof.ad.regional import session
    out = {}
    for f, b in BASE_OF.items():
        base = getattr(state, b, None)
        if f not in fields or base is None:
            continue
        x = session.get_field(state, f).get().astype(np.float64)
        base = base.get().astype(np.float64) if hasattr(base, "get") else np.asarray(base, dtype=np.float64)
        while base.ndim < x.ndim:
            base = base[..., None]
        out[f] = float(np.std(base + x))
    return out


def work_folder(workdir=None) -> pathlib.Path:
    """The gate files' folder, made absolute against this process's working directory.

    The reference process runs in another working directory (the temporary
    folder), so a relative path would name a different folder there.
    """
    work = pathlib.Path(workdir).expanduser() if workdir else pathlib.Path(tempfile.mkdtemp(prefix="gpuwm-adjoint-test-"))
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    return work


def fixes_the_tape_keeps_off() -> tuple[str, ...]:
    """The defect fixes a plain run has on and a recorded one does not, by the variable that turns each off: the adjoint
    differentiates the text without them."""
    from woof import cold_saturation
    from woof.core import (ice_size, mynn_radiation, mynn_surface, noah_ice_snow, noah_precip_heat, noah_rain,
                            pbl_budget, ruc_tier, start_sizes)
    return (noah_rain.ENV, noah_precip_heat.ENV, noah_ice_snow.ENV, mynn_surface.ZOLRI_SOLVE_ENV,
            ruc_tier.CANOPY_DRIP_ENV, ruc_tier.GROUND_COVER_ENV, ruc_tier.SNOW_BOOKS_ENV, ruc_tier.SOIL_BOOKS_ENV,
            ruc_tier.DRAINAGE_ENV, ruc_tier.LEAF_TRANSPIRATION_ENV, ruc_tier.GROUND_VAPOUR_ENV, ruc_tier.LEVEL_HEAT_ENV,
            *pbl_budget.ENVS, ice_size.ENV, mynn_radiation.RESOLVED_CLOUD_ENV,
            start_sizes.ENV, cold_saturation.ENV)


def reference_environment(environ=None) -> dict:
    """The environment of the reference process: this one, with the fast numerics defaults off and the fixes the tape does
    not take (:func:`fixes_the_tape_keeps_off`) off by name unless they are set (``_reference``)."""
    from woof.core import regional_speed
    env = dict(os.environ if environ is None else environ)
    env[regional_speed.FAST_DEFAULTS_ENV] = "0"
    for name in fixes_the_tape_keeps_off():
        if not env.get(name, "").strip():
            env[name] = "0"
    return env


def _reference(python, args, log):
    """Run reference.py under ``python`` in a fresh process.

    With this interpreter, the import path is this process's (the same woof,
    with woof.ad never imported there).  With another interpreter (a released
    wheel's environment), PYTHONPATH is dropped so that environment's own woof
    is the one that runs.

    The reference process runs the arithmetic the adjoint differentiates: the
    fast numerics defaults of 3.0.13 (``regional_speed.FAST_DEFAULT_ENVS``) are
    turned off in it with ``WOOF_FAST_DEFAULTS=0``.  The recording process
    keeps the ordinary kernels without a word while the adjoint is attached
    (``regional_speed.fast_default_holds``); a reference that took the fast
    forms would differ from it in G1 by the fast forms' rounding (about 335,000
    bytes on storm32-radstep) and its finite differences in G3 would be of
    another forward than the gradient's.  A released wheel without the
    defaults (3.0.12 and before) reads nothing of the variable.

    The defect fixes on by default in fast numerics stay on in both processes:
    ``WOOF_FAST_DEFAULTS=0`` leaves them on, and the tape records them
    (Thompson's closed limiter, woof.core.thompson_closed, differentiated by
    its closed twin).  3.0.16's cut first kept WRF's limiter under the tape,
    and G1 failed for every Thompson case (354,737 bytes on storm32-radstep).

    A fix the tape does not take is turned off by name here (:func:`fixes_the_tape_keeps_off`).  3.0.20's limit on the
    rain that freezes on Noah's ground is one: with it in the reference process alone G1 failed by 330,670 bytes
    (storm32-radstep, one step).
    """
    try:   # the reference process needs the card memory this process's pool holds
        import gc
        gc.collect()        # finished adjoints and states hold card arrays in reference cycles
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except ImportError:  # pragma: no cover
        pass
    script = pathlib.Path(__file__).with_name("reference.py")
    env = reference_environment()
    if os.path.abspath(python) != os.path.abspath(sys.executable):
        env.pop("PYTHONPATH", None)
    cmd = [python, str(script), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=tempfile.gettempdir())
    if proc.returncode != 0:
        # CuPy prints "Exception ignored ... context is destroyed" for every event
        # left at interpreter exit; keep the lines that say what failed.
        noise = ("Exception ignored", "cudaErrorContextIsDestroyed", "Event.__del__", "eventDestroy",
                 "check_status", "stream.pyx", "runtime.pyx")
        lines = [ln for ln in proc.stderr.splitlines() if not any(n in ln for n in noise)]
        raise RuntimeError(f"reference run failed ({' '.join(args[:3])}, exit {proc.returncode}):\n"
                           + "\n".join(lines[-40:]))
    return proc


#: How many reference processes share one G3 stage's finite differences at once (unset: fd_processes chooses).
FD_PROCESSES_ENV = "WOOF_AD_FD_PROCESSES"
#: Card memory held aside for each concurrent fdmany process (its case, the base run, one job's perturbed states
#: and the engine's work arrays: a 48 x 48 x 49 real case peaks well under this on the RTX PRO 6000 and 5090).
FD_PROCESS_CARD_BYTES = 4 << 30
FD_PROCESSES_MAX = 4


def fd_processes(jobs: int, environ=None, *, free_card_bytes=None, cores=None) -> int:
    """How many fdmany reference processes run one stage's ``jobs`` at once.

    THE COST THIS REMOVES.  Each fdmany process is one launch-bound host thread
    with the card mostly idle: storm48-real's five stages took 510 of its 788 s
    warm on an RTX PRO 6000 (REL-BOX-F1, 8 Dec 2026), at 96 % of one core.
    The jobs are independent (every direction's rows come from the same start
    and base run, and the engine's forward is the same to the byte in any
    process: G1), so k processes on the same card give the same files.

    ``WOOF_AD_FD_PROCESSES`` sets k; otherwise k is the smallest of
    ``FD_PROCESSES_MAX``, the cores this process may use and the free card
    memory over ``FD_PROCESS_CARD_BYTES``, and never more than the jobs.
    """
    environ = os.environ if environ is None else environ
    raw = str(environ.get(FD_PROCESSES_ENV, "")).strip()
    if raw:
        k = int(raw)
        if k < 1:
            raise ValueError(f"{FD_PROCESSES_ENV}={raw}: takes a whole number of processes, 1 or more")
    else:
        if cores is None:
            cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        if free_card_bytes is None:
            try:
                import cupy as cp
                free_card_bytes = int(cp.cuda.runtime.memGetInfo()[0])
            except Exception:  # noqa: BLE001 - no card answer: one process, as before
                free_card_bytes = 0
        k = min(FD_PROCESSES_MAX, int(cores), int(free_card_bytes) // FD_PROCESS_CARD_BYTES)
    return max(1, min(int(k), int(jobs)))


def _fd_shards(man: pathlib.Path, jobs: list, k: int) -> list:
    """``man`` itself when one process runs the stage; else k manifests beside it (``*_part<i>.json``), the jobs
    dealt in turn, each otherwise the same as ``man`` (case, steps, sizes, limiter_columns)."""
    if k <= 1:
        return [man]
    whole = json.loads(man.read_text(encoding="utf-8"))
    parts = []
    for i in range(k):
        part = man.with_name(f"{man.stem}_part{i}.json")
        part.write_text(json.dumps({**whole, "jobs": jobs[i::k]}), encoding="utf-8")
        parts.append(part)
    return parts


def _reference_many(python, manifests, log):
    """``fdmany`` on each manifest, all at once, each in its own fresh process (as ``_reference`` runs one)."""
    if len(manifests) == 1:
        return [_reference(python, ["fdmany", str(manifests[0])], log)]
    try:
        import gc
        gc.collect()
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except ImportError:  # pragma: no cover
        pass
    script = pathlib.Path(__file__).with_name("reference.py")
    env = reference_environment()
    if os.path.abspath(python) != os.path.abspath(sys.executable):
        env.pop("PYTHONPATH", None)
    running = []
    for man in manifests:
        out, err = tempfile.TemporaryFile("w+"), tempfile.TemporaryFile("w+")
        proc = subprocess.Popen([python, str(script), "fdmany", str(man)], stdout=out, stderr=err, text=True,
                                env=env, cwd=tempfile.gettempdir())
        running.append((man, proc, out, err))
    failed = []
    done = []
    for man, proc, out, err in running:
        code = proc.wait()
        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(), err.read()
        out.close()
        err.close()
        done.append(subprocess.CompletedProcess(proc.args, code, stdout, stderr))
        if code != 0:
            noise = ("Exception ignored", "cudaErrorContextIsDestroyed", "Event.__del__", "eventDestroy",
                     "check_status", "stream.pyx", "runtime.pyx")
            lines = [ln for ln in stderr.splitlines() if not any(n in ln for n in noise)]
            failed.append(f"reference run failed (fdmany {man}, exit {code}):\n" + "\n".join(lines[-40:]))
    if failed:
        raise RuntimeError("\n".join(failed))
    return done


def _bytes_differing(a: dict, b: dict, fields=FIELDS) -> dict:
    return {f: int(np.count_nonzero(np.ascontiguousarray(a[f]).view(np.uint8)
                                    != np.ascontiguousarray(b[f]).view(np.uint8))) for f in fields}


#: The regional kernel dot test also holds when |tl - adj| <= G2_ROUNDINGS * eps * S (S = sum |terms|, both sides).
#: Set from the measured floor, the tangent against the adjoint side of every kernel of a recorded storm32 step
#: (26 Nov 2026): at most 0.56 eps * S on an RTX 4090 (sm_89; rrtmgp_gas_optics 0.17, the same words under
#: CUDA 12 and 13), at most 0.3 on sm_120 for the radiation kernels at four seeds, each side repeating bit for
#: bit.  4 is about seven times the largest measured; a wrong adjoint sits near 1e12 (the CUDA-12
#: rrtmgp_sw_2stream_pair miscompile: about 7e12) and still fails.
G2_ROUNDINGS = 4


#: The same test of a single-precision kernel (``precision="f32"``), in float32 roundings of its summed terms.
G2_ROUNDINGS_SINGLE = 4
#: And its gradient against the double-precision one at the same launch and the same cotangents: the L2 norm of the
#: difference over the norm of the double gradient, input by input.
SINGLE_AGREEMENT = 1e-3
#: An input over that is judged against how far single-precision inputs determine the derivative at all: the farthest
#: the double gradient moves, over this many draws, when every input is moved by G2_ROUNDINGS_SINGLE units in its
#: last place.  The boundary layer's moves by per cents on a 3 km storm's launch, where single and double differ by
#: tenths of one.  A kernel that takes thousands of single-precision steps rounds more often than its inputs do, so
#: twice that movement is allowed: over five cotangents on each of four cases the ratio reached 1.3.
RESOLUTION_DRAWS = 4
RESOLUTION_MARGIN = 2.0
#: an input's gradient (in its own spread) under this share of the launch's largest is compared against that share
SINGLE_FLOOR = 1e-6
#: And a whole window's single-precision gradient against the double one, field by field.
SINGLE_WINDOW_AGREEMENT = 1e-2
#: starts a few units in the last place away that the double gradient is taken from when a window is over that
SINGLE_WINDOW_STARTS = 5


def kernel_dot_test(tl_dot_w: float, dx_dot_adj: float, abs_terms: float, precision: str = "f64") -> dict:
    """G2 of one regional kernel: holds when the two inner products agree to 1e-12 relative (``woof.ad.gates``),
    or within G2_ROUNDINGS roundings of their summed terms (|tl - adj| <= G2_ROUNDINGS * eps * S, S = sum |terms|
    over both sides; the floor behind G2_ROUNDINGS is above).  Each row records S, the roundings and which test
    held.

    Breakage the second test prevents: a dot product that cancels (rrtmgp_gas_optics on storm32: S about 1.7e3
    times the sum) is refused by the relative rule for differences float64 summation alone makes (3.4 eps * S on
    an RTX 4090, the same words under CUDA 12 and 13), which names no defect.  The defects G2 is for stay
    failed: a wrong adjoint is about 1e12 eps * S or more (the CUDA-12 rrtmgp_sw_2stream_pair miscompile was
    7e12).  Each row records relative, S, the difference in roundings of S and which test held."""
    single = precision == "f32"
    row = G.dot_test(tl_dot_w, dx_dot_adj, "float32" if single else "float64")
    eps = float(np.finfo(np.float32 if single else np.float64).eps)
    limit = G2_ROUNDINGS_SINGLE if single else G2_ROUNDINGS
    diff = abs(float(tl_dot_w) - float(dx_dot_adj))
    roundings = diff / (eps * abs_terms) if abs_terms > 0 else math.inf
    by_rounding = bool(limit is not None and row["both_nonzero"] and roundings <= limit)
    held_by = "relative" if row["holds"] else ("rounding" if by_rounding else None)
    return {**row, "abs_terms": float(abs_terms), "roundings_of_abs_terms": roundings,
            "rounding_limit": limit, "held_by": held_by, "holds": held_by is not None}


def single_against_double(single: dict, double: dict, spread: dict | None = None, moved=()) -> dict:
    """The single-precision adjoint of one launch against the double one at the same cotangents: per input, the L2
    norm of the difference over the double gradient's, and whether every input is within SINGLE_AGREEMENT, or within
    RESOLUTION_MARGIN times what the double gradient itself moves by in ``moved`` (double gradients with the inputs a few units in the last
    place away, ``resolution`` in the row).

    What it catches that the dot test cannot: a tangent-linear and an adjoint that lose the same digits agree
    with each other while both are away from the derivative.

    ``spread`` is each input's own spread (1 where not given).  An input whose
    gradient times its spread is under SINGLE_FLOOR of the launch's largest is
    judged against that floor instead of its own norm: the mass argument of
    ``pd_fluxes`` at small Courant numbers has an exact derivative of zero, its
    double gradient is rounding (1e-16 of the others) and no two arithmetics
    agree on it.
    """
    spread = spread or {}

    def norm_and_distances(i):
        a, size = double[i], float(spread.get(i, 1.0)) or 1.0
        xp = np if isinstance(a, np.ndarray) else __import__("cupy")
        ok = xp.isfinite(a)                    # padding the kernel never reads can hold any bits
        a = xp.where(ok, a.astype(xp.float64), 0.0)
        away = [size * float(xp.sqrt(xp.sum((a - xp.where(ok, g[i].astype(xp.float64), 0.0)) ** 2)))
                for g in (single, *moved)]
        return size * float(xp.sqrt(xp.sum(a * a))), away

    norms = {int(i): norm_and_distances(i) for i in double if double[i] is not None and single.get(i) is not None}
    floor = SINGLE_FLOOR * max((n for n, _ in norms.values()), default=0.0)
    rows, resolution, worst, arg, holds = {}, {}, 0.0, None, True
    for i, (norm, away) in norms.items():
        base = max(norm, floor)
        rel, *moves = [d / base if base > 0.0 else (0.0 if d == 0.0 else math.inf) for d in away]
        rows[i] = rel
        if moves:
            resolution[i] = max(moves)
        holds &= bool(rel <= max(SINGLE_AGREEMENT, RESOLUTION_MARGIN * resolution.get(i, 0.0)))
        if not rel <= worst:                   # a NaN is the worst there is
            worst, arg = rel, i
    return {"by_input": rows, "worst": worst, "worst_input": arg, "limit": SINGLE_AGREEMENT,
            "resolution": resolution, "holds": holds}


def kernel_dot_tests(captures: dict, jvp_handlers: dict, *, constants=None, seed=7, precision: str = "f64") -> dict:
    """G2 per kernel on captured launches: <TL(dx), w> against <dx, AD(w)>, float64 handlers.

    With ``precision="f32"`` both handlers run in single precision (a kernel of
    ``precision.DOUBLE_ONLY`` in double, as in a window), the rule is
    ``kernel_dot_test``'s single one, and the single gradient is compared with
    the double one at the same cotangents (``single_against_double``).

    Every output the launch wrote gets a cotangent, as the recorder gives one in
    a run: a written output the tangent-linear handler does not return has its
    tangent replaced by zero (a write replaces what the array held).  A
    launched kernel with an adjoint handler and no tangent-linear handler fails,
    naming the kernel: there is nothing to check its adjoint against.
    """
    from woof.ad.regional import precision as _precision
    rng = np.random.default_rng(seed)
    out = {}
    for name in sorted(captures):
        with _precision.use("f64" if _precision.uses_double(name) else precision):
            out[name] = _kernel_dot_test_row(on_card(captures[name]), name, jvp_handlers, constants, rng,
                                             against_double=precision == "f32")
    return out


def on_card(cap: dict) -> dict:
    """A captured launch with its arguments on the card (``Recorder.capture_on_host`` keeps them in host memory)."""
    import cupy as cp
    return {**cap, "pre_args": tuple(
        cp.asarray(a, order="F" if a.flags.f_contiguous and not a.flags.c_contiguous else "C")
        if isinstance(a, np.ndarray) else a for a in cap["pre_args"])}


def _kernel_dot_test_row(cap: dict, name: str, jvp_handlers: dict, constants, rng, *, against_double: bool) -> dict:
    """One kernel's row of :func:`kernel_dot_tests`, in the arithmetic in force."""
    import cupy as cp
    from woof.ad.regional import precision as _precision
    from woof.ad.regional.recorder import gradient_map
    from woof.ad.regional.suite import no_handler_message
    real, dtype = _precision.W.name, _precision.W.dtype
    jvp = jvp_handlers.get(f"{cap.get('module')}::{name}") or jvp_handlers.get(name)
    if jvp is None:
        return {"holds": False, "reason": no_handler_message(cap.get("module", "?"), name, "tangent-linear")}
    pre = cap["pre_args"]
    outs = cap["outputs"]
    if not outs:
        return {"holds": None, "reason": "no output written at this launch"}
    held = (constants or {}).get(name, set())
    dx = {i: cp.asarray(d, dtype=dtype) for i, d in _launch_direction(cap, held, rng).items()}
    try:
        tl = jvp(cap["meta"], pre, {i: v.copy() for i, v in dx.items()})
    except Exception as exc:     # noqa: BLE001 - reported per kernel
        return {"holds": False, "reason": f"tangent-linear handler raised {type(exc).__name__}: {exc}"}
    w = {}
    lhs = 0.0
    s_tl = 0.0
    keys = cap.get("keys", {})
    returned = {keys.get(o) for o in outs if tl.get(o) is not None and keys.get(o) is not None}
    for o in outs:
        t = tl.get(o)
        if t is None:
            # written, and not returned: its tangent is zero.  An output that is the same
            # memory as one the tangent-linear returns is that output, not a second one.
            if keys.get(o) is not None and keys.get(o) in returned:
                continue
            if not isinstance(pre[o], cp.ndarray):
                continue
            w[o] = cp.asarray(rng.standard_normal(tuple(pre[o].shape)), dtype=dtype)
            continue
        w[o] = cp.asarray(rng.standard_normal(tuple(t.shape)), dtype=dtype)
        prod = cp.asarray(t, dtype=cp.float64) * w[o]
        lhs += float(cp.sum(prod))
        s_tl += float(cp.sum(cp.abs(prod)))

    def adjoint(real_type, at=pre):
        grads = {i: cp.zeros(pre[i].shape, dtype=real_type) for i in cap["floats"]}
        cap["handler"](cap["meta"], at, {o: v.astype(real_type) for o, v in w.items()},
                       gradient_map(cap["handler"], grads))          # the map a window hands it
        return grads

    try:
        grads = adjoint(dtype)
    except Exception as exc:     # noqa: BLE001
        return {"holds": False, "reason": f"adjoint handler raised {type(exc).__name__}: {exc}"}
    terms = [cp.where(dx[i] != 0, grads[i].astype(cp.float64) * dx[i], 0.0) for i in dx]
    rhs = float(sum(float(cp.sum(t)) for t in terms))
    s_ad = float(sum(float(cp.sum(cp.abs(t))) for t in terms))
    if lhs == 0.0 and rhs == 0.0:
        return {"holds": None, "tl_side": 0.0, "adjoint_side": 0.0,
                "reason": "both sides exactly zero: the outputs do not depend on the float inputs "
                          "(a mask, a constant or a zeroing kernel)"}
    row = {**kernel_dot_test(lhs, rhs, s_tl + s_ad, real), "constants_held": sorted(held)}
    if against_double:
        row["arithmetic"] = real
    if against_double and real == "f32":
        with _precision.use("f64"):
            grads64 = adjoint(cp.float64)
        both = ({i: grads[i] for i in dx}, {i: grads64[i] for i in dx},
                {i: float(cp.sqrt(cp.mean(dx[i].astype(cp.float64) ** 2))) for i in dx})
        row["against_double"] = single_against_double(*both)
        if not row["against_double"]["holds"]:
            draw, moved = np.random.default_rng(23), []
            for _ in range(RESOLUTION_DRAWS):
                at = list(pre)
                for i in dx:
                    up = cp.asarray(draw.random(pre[i].shape) < 0.5)
                    way, x = cp.where(up, cp.inf, -cp.inf).astype(pre[i].dtype), pre[i]
                    for _unit in range(G2_ROUNDINGS_SINGLE):
                        x = cp.nextafter(x, way)
                    at[i] = cp.where(cp.isfinite(pre[i]) & (pre[i] != 0), x, pre[i])
                with _precision.use("f64"):
                    moved.append(adjoint(cp.float64, tuple(at)))
            row["against_double"] = single_against_double(*both, moved)
        row["holds"] = bool(row["holds"] and row["against_double"]["holds"])
    return row


def _launch_direction(cap: dict, held, rng) -> dict:
    """White noise on every float input of a captured launch at each input's own spread (float64, NumPy)."""
    pre, dx = cap["pre_args"], {}
    for i in cap["floats"]:
        if i in held:
            continue
        with np.errstate(all="ignore"):
            a = pre[i].get().astype(np.float64)
            # padding a kernel never reads can hold any bits (NaN, or 1e300 from a reused pool block):
            # it gets no perturbation, and its gradient words are left out of the adjoint side
            fin = np.isfinite(a) & (np.abs(a) < 1e30)
            s = float(np.std(a[fin])) if fin.any() else 0.0
        s = s if (s > 0 and math.isfinite(s)) else (float(np.max(np.abs(a[fin]))) if fin.any() else 0.0) or 1.0
        d = rng.standard_normal(a.shape) * s
        d[~fin] = 0.0
        dx[i] = d
    return dx


def _single_window(g: dict, start, cfg, n: int, seeds: dict, double_adjoint) -> dict:
    """``window_against_double`` of the single gradient ``g`` of ``n`` steps from ``start``.  Over the limit, the
    double gradient is taken again from starts with every word of every state field moved by G2_ROUNDINGS_SINGLE units
    in its last place, SINGLE_WINDOW_STARTS of them: that is how far a single-precision start determines it.  A word of a field
    the window has no seed on moves a branch as well as a seeded one does (a ground temperature at the point where the
    surface layer turns stable: one cell carried a hundredth of the gradient)."""
    import os
    import cupy as cp
    from woof.ad.regional import les, session
    from woof.ad.regional.cases import snapshot

    def double(state):
        # the double radiation kernels' stack sized by this domain's layers: about half the card memory, and last
        # digits that do not matter to a comparison at 1e-2 (families/rrtmgp_rad, _rte_max_layers)
        cp.get_default_memory_pool().free_all_blocks()
        name = "WOOF_AD_REGIONAL_RTE_LAYERS_EXACT"
        kept = os.environ.get(name)
        os.environ[name] = "1"
        try:
            return {f: v.get() for f, v in double_adjoint(state, cfg).gradient(n, seeds).items()}
        finally:
            os.environ.pop(name) if kept is None else os.environ.update({name: kept})

    noted = ("qr",) if les.is_les(cfg) and int(getattr(cfg, "mp_physics", 0)) == 1 else ()
    ref = double(snapshot(start))
    row = window_against_double(g, ref, noted)
    if row["finite"] and not row["holds"]:
        moved = []
        for seed in range(29, 29 + SINGLE_WINDOW_STARTS):
            draw, state = np.random.default_rng(seed), snapshot(start)
            for f in session.state_fields(state):
                x = session.get_field(state, f)
                way = cp.where(cp.asarray(draw.random(x.shape) < 0.5), cp.inf, -cp.inf).astype(x.dtype)
                y = x
                for _unit in range(G2_ROUNDINGS_SINGLE):
                    y = cp.nextafter(y, way)
                x[...] = cp.where(x != 0, y, x)
            moved.append(double(state))
        row = window_against_double(g, ref, noted, tuple(moved))
    return row


def window_against_double(single: dict, double: dict, aside=(), moved=()) -> dict:
    """A window's single-precision gradient against the double one (NumPy fields): per field the L2 norm of the
    difference over the double gradient's, their cosine, and the largest of the first over the fields.  The fields
    of ``aside`` are measured and left out of that largest: the configuration itself names their double gradient as
    off the engine's differences (rain water with Kessler in the large-eddy configuration).  It holds when every
    other field is within SINGLE_WINDOW_AGREEMENT, or within RESOLUTION_MARGIN times how far the double gradient is from
    itself in ``moved`` (double gradients from starts a few units in the last place away): a distance that at least two
    of those starts reach, so that one odd start does not excuse a wrong gradient."""
    out, holds = {}, True
    for f, a in double.items():
        b = np.asarray(single[f], dtype=np.float64)
        a = np.asarray(a, dtype=np.float64)
        na, nb, nd = (float(np.sqrt(np.sum(v * v))) for v in (a, b, a - b))
        out[f] = {"relative_l2": nd / na if na > 0.0 else (0.0 if nd == 0.0 else math.inf),
                  "cosine": float(np.sum(a * b)) / (na * nb) if na > 0.0 and nb > 0.0 else math.nan,
                  "finite": bool(np.isfinite(b).all())}
        limit = SINGLE_WINDOW_AGREEMENT
        if len(moved):
            aways = sorted((float(np.sqrt(np.sum((np.asarray(m[f], dtype=np.float64) - a) ** 2))) for m in moved),
                           reverse=True)
            out[f]["moves"] = [v / na if na > 0.0 else 0.0 for v in aways]
            out[f]["resolution"] = out[f]["moves"][min(1, len(aways) - 1)]
            limit = max(limit, RESOLUTION_MARGIN * out[f]["resolution"])
        holds &= f in aside or bool(out[f]["relative_l2"] <= limit)
    return {"fields": out, "holds": holds, "worst": max((v["relative_l2"] for f, v in out.items() if f not in aside), default=0.0),
            "finite": all(v["finite"] for v in out.values()), "aside": sorted(set(aside) & set(out))}


#: sizes of the per-kernel finite differences, in each input's own spread
KERNEL_SIZES = tuple(10.0 ** (-k / 2.0) for k in range(2, 10))
#: a kernel's differences agree when the central ratio is within this of 1 at three consecutive sizes
KERNEL_BAND = 0.02


def _hail_duration_ties(pre):
    """The columns whose hail duration is the longest of two or more equal neighbours (``hail.cu`` hail_duration).

    Durations are whole steps, so neighbours tie; at a tie the longest has no derivative (a kink): a central
    difference along white noise reads the mean of the tied directions' largest and smallest, the tangent-linear
    one of them (at 192 x 192 x 50 the kernel read -0.445 at every size and was failed for it)."""
    import cupy as cp
    nx, ny = int(pre[4]), int(pre[5])
    d = pre[2].reshape(ny, nx)
    near = cp.stack([cp.roll(cp.roll(d, -dy, 0), -dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    top = near.max(0)
    return ((top > 0) & ((near == top).sum(0) > 1)).reshape(pre[3].shape)


#: kernels with a kink the white-noise direction meets at the start point: output words left out of the
#: differences, by a function of the launch's arguments (True where the output has no derivative)
KERNEL_KINKS = {"hail_duration": _hail_duration_ties}


def _rain_fallout_substeps(args):
    """Each column's substep count and top fallout level in ``thompson_rain_sediment_levels_64_with_presence``.

    The kernel splits the step into whole substeps, as many as the column's fastest fall over its level depth
    needs (``nstep = int(dt * vmax / dz + 1)``, the most over its levels), and falls rain from its highest level
    with a fall speed.  When a move of the start changes either number, the column's rain and number jump: a
    central difference across the jump reads it as slope, while the derivative holds both numbers, as the
    forecast does between jumps.  At 3 km (levels tens of metres deep at the ground, dt 15 s) the check failed
    the rain fallout at 0.95 to 0.98.  The kernel's own formula, in double."""
    import cupy as cp
    qr, nr, t, p, qv, carried, dz = (cp.asarray(a).astype(cp.float64) for a in args[:7])
    dt, nz, ny, nx = float(args[10]), int(args[11]), int(args[12]), int(args[13])
    qr, nr, t, p, qv, carried, dz = (a.reshape(nz, ny * nx) for a in (qr, nr, t, p, qv, carried, dz))
    rho = 0.622 * p / (287.04 * t * (cp.maximum(qv, 1.0e-10) + 0.622))
    density = cp.abs(carried)
    rr = cp.where(carried == 0.0, 1.0e-12, cp.where(carried < 0.0, cp.maximum(1.0e-12, qr * density), qr * density))
    defined = rr > 1.0e-12
    nn = cp.maximum(1.0e-6, nr * density)
    lam = cp.cbrt(cp.where(defined, (cp.pi * 1000.0 / 6.0) * 6.0 * nn / cp.where(defined, rr, 1.0), 1.0))
    rhof = cp.sqrt(101325.0 / (287.05 * 298.0) / rho)
    vm = rhof * 4854.0 * 24.0 / 6.0 * lam ** 4 * (lam + 195.0) ** -5.0
    vn = rhof * 4854.0 * 3.3233511 / 1.3293403 * lam ** 2.5 * (lam + 195.0) ** -3.5
    vmax = cp.where(defined, cp.maximum(vm, vn), 0.0)
    above = cp.zeros(ny * nx)                       # a level with no rain falls at the nearest rain level above's speed
    for k in range(nz - 1, -1, -1):
        vmax[k] = cp.where(defined[k], vmax[k], above)
        above = cp.where(defined[k], vmax[k], above)
    falls = vmax > 1.0e-3
    steps = cp.where(falls, cp.floor(dt * vmax / dz + 1.0), 0.0).max(0)
    top = cp.where(falls, cp.arange(nz)[:, None], 0).max(0)
    return cp.stack([cp.maximum(steps, 1.0), top.astype(cp.float64)])


#: kernels that choose a whole number from the start (a column's substeps): a function of the launch's arguments
#: giving the numbers per column; a column whose numbers differ between the start and a moved start is left out of
#: the difference at that size, with every level of it
KERNEL_SWITCHES = {"thompson_rain_sediment_levels_64_with_presence": _rain_fallout_substeps}


def _over_words(columns, shape):
    """A per-column mask over an output's words (level-major, as IDX3 lays them out)."""
    import cupy as cp
    n, per = int(np.prod(shape)), int(columns.size)
    return cp.broadcast_to(columns.reshape(1, per), (n // per, per)).reshape(shape)


def judge_kernel_differences(ratios) -> tuple[str, str]:
    """The outcome of one kernel's central differences over its derivative, by size (largest first).

    ``pass``: within KERNEL_BAND of 1 at three consecutive sizes.  ``fail``: at
    three consecutive sizes the ratios agree with each other to WRONG_STEADY and
    stay off 1 by more than the band (a wrong term).  Otherwise ``not judged``:
    white noise makes the kernel change branch at the large sizes, and float32
    rounding covers the small ones.

    A steady offset below two sizes that already read 1 (both within the band,
    and within WRONG_STEADY of each other) is that rounding: a wrong term does
    not come in as the size falls.  The scalar flux of the Smagorinsky mixing
    read 0.957, 0.9966, 0.9989 and then 0.970, 0.976, 0.968 on an RTX 4090; its
    terms cancel to 1/300 of their size."""
    best = None
    for k in range(len(ratios) - 2):
        three = ratios[k:k + 3]
        if not all(math.isfinite(r) for r in three):
            continue
        if all(abs(r - 1.0) <= KERNEL_BAND for r in three):
            return "pass", f"within {KERNEL_BAND:.0%} at three sizes from number {k + 1}"
        mean = sum(three) / 3.0
        if any(abs(a - 1.0) <= KERNEL_BAND and abs(b - 1.0) <= KERNEL_BAND and abs(a - b) < WRONG_STEADY
               for a, b in zip(ratios[:k], ratios[1:k])):
            continue
        if mean and (max(three) - min(three)) / abs(mean) < WRONG_STEADY and abs(mean - 1.0) > KERNEL_BAND:
            best = best or ("fail", f"steady {mean - 1.0:+.1%} at three sizes from number {k + 1}: a wrong term")
    return best or ("not judged", "no three consecutive sizes agree with the derivative or with each other")


def _laid_out(a, strides):
    """A copy of ``a`` on the byte strides the launch's own array had.

    A raw kernel reads its array by the strides it is passed: a column taken out of a wider array, or one
    climatological row standing for every column (stride 0), copied tightly was read at the wrong words, and past
    the end."""
    import cupy as cp
    if strides is None or tuple(strides) == tuple(a.strides) or a.size == 0:
        return a.copy(order="K")
    span = sum((n - 1) * st for n, st in zip(a.shape, strides)) // a.itemsize + 1
    out = cp.ndarray(a.shape, a.dtype, cp.zeros(span, dtype=a.dtype).data, strides=tuple(strides))
    once = tuple(slice(0, 1) if st == 0 else slice(None) for st in strides)
    out[once] = a[once]
    return out


def kernel_difference_tests(captures: dict, jvp_handlers: dict, *, constants=None, seed=11, precision: str = "f64",
                            sizes=KERNEL_SIZES) -> dict:
    """Central differences of the engine's own kernel against its tangent-linear, kernel by kernel.

    Each captured launch is run again, as the engine launched it, at
    ``x + e dx`` and ``x - e dx`` (float32 in and out), and J = <w, output> is
    differenced.  ``dx`` is white noise times each word's own size (its field's
    spread where that is smaller), so a pressure stays positive, a table index
    stays in its table, and a cell with no cloud in it gets none.  The
    tangent-linear runs in ``precision`` (double for a kernel of
    ``precision.DOUBLE_ONLY``).  An input it gives no derivative for (map
    factors, vertical coefficients, constants) is left alone and listed in
    ``no_derivative``: the window's own differences are what would show a term
    missing there.  :func:`judge_kernel_differences` gives each kernel's outcome.
    """
    import cupy as cp
    from woof.ad.regional import precision as _precision
    rng = np.random.default_rng(seed)
    out = {}
    for name in sorted(captures):
        cap = on_card(captures[name])
        kernel, jvp = cap.get("launch"), jvp_handlers.get(f"{cap.get('module')}::{name}") or jvp_handlers.get(name)
        outs, pre, keys = cap["outputs"], cap["pre_args"], cap.get("keys", {})
        if kernel is None or jvp is None or not outs:
            out[name] = {"outcome": "not judged", "reason": "no output written at this launch" if jvp else "no "
                         "tangent-linear"}
            continue
        held = (constants or {}).get(name, set())
        dx = {}
        for i, d in _launch_direction(cap, held, rng).items():
            size = cp.abs(pre[i].astype(cp.float64))
            dx[i] = cp.clip(cp.asarray(d), -3.0 * size, 3.0 * size)
            if cap["kind"] != "elementwise" and 0 in (strides := keys[i][2] if i in keys else ()):
                once = tuple(slice(0, 1) if st == 0 else slice(None) for st in strides)
                dx[i] = cp.broadcast_to(dx[i][once], dx[i].shape).copy()        # one row in memory, one perturbation
        for i in list(dx):              # one memory, one perturbation
            first = next(j for j in dx if keys.get(j, j) == keys.get(i, i))
            dx[i] = dx[first]
        real = "f64" if _precision.uses_double(name) else precision
        with _precision.use(real):
            def tangent(of):
                return jvp(cap["meta"], pre, {i: (v if i in of else cp.zeros_like(v)).astype(_precision.W.dtype)
                                              for i, v in dx.items()})
            fixed = set()
            for i in dx:
                alike = {j for j in dx if keys.get(j, j) == keys.get(i, i)}
                if not any(bool(cp.any(t != 0)) for t in tangent(alike).values() if t is not None):
                    fixed.add(i)
            tl = tangent(set(dx) - fixed)
        for i in fixed:
            dx.pop(i)
        w = {}
        for o in outs:
            if tl.get(o) is not None and isinstance(pre[o], cp.ndarray):
                spread = float(cp.sqrt(cp.mean(tl[o].astype(cp.float64) ** 2))) or 1.0
                w[o] = cp.asarray(rng.standard_normal(tuple(tl[o].shape))) / spread
        kinks = 0
        if name in KERNEL_KINKS:
            kinked = KERNEL_KINKS[name](pre)
            kinks = int(kinked.sum())
            w = {o: cp.where(kinked.reshape(v.shape), 0.0, v) for o, v in w.items()}
        linear = float(sum(float(cp.sum(tl[o].astype(cp.float64) * v)) for o, v in w.items()))

        def run(e):
            made, args = {}, []
            counts = None
            for i, a in enumerate(pre):
                if not isinstance(a, cp.ndarray):
                    args.append(a)
                    continue
                key = keys.get(i, ("argument", i))
                if key not in made:
                    made[key] = (a.copy(order="K") if cap["kind"] == "elementwise"
                                 else _laid_out(a, keys[i][2] if i in keys else None))
                    if i in dx and e != 0.0:
                        moved = (a.astype(cp.float64) + e * dx[i]).astype(a.dtype)
                        once = tuple(slice(0, 1) if st == 0 else slice(None) for st in made[key].strides)
                        made[key][once] = moved[once]
                args.append(made[key])
            if name in KERNEL_SWITCHES:
                counts = KERNEL_SWITCHES[name](args)
            if cap["kind"] == "elementwise":
                kernel(*args)
            else:
                kernel(cap["meta"]["grid"], cap["meta"]["block"], tuple(args),
                       shared_mem=int(cap["meta"].get("shared_mem", 0)))
            return {o: args[o].astype(cp.float64) for o in w}, counts

        rows, switched = [], []
        at_start = run(0.0)[1] if name in KERNEL_SWITCHES else None
        for e in sizes:
            (plus, up), (minus, down) = run(e), run(-e)
            v_e, linear_e = w, linear
            if at_start is not None:
                jumped = cp.any((up != at_start) | (down != at_start), axis=0)
                switched.append(int(jumped.sum()))
                v_e = {o: cp.where(_over_words(jumped, v.shape), 0.0, v) for o, v in w.items()}
                linear_e = float(sum(float(cp.sum(tl[o].astype(cp.float64) * v)) for o, v in v_e.items()))
            diff = float(sum(float(cp.sum(cp.where(cp.isfinite(plus[o] - minus[o]), plus[o] - minus[o], 0.0) * v))
                             for o, v in v_e.items()))
            rows.append(diff / (2.0 * e) / linear_e if linear_e else math.nan)
        outcome, reason = judge_kernel_differences(rows) if linear else (
            "not judged", "the derivative along the direction is exactly zero")
        out[name] = {"outcome": outcome, "reason": reason, "sizes": [float(e) for e in sizes], "ratios": rows,
                     "arithmetic": real, "no_derivative": sorted(fixed)}
        if name in KERNEL_KINKS:
            out[name]["kinks"] = kinks          # output words at a kink, left out
            out[name]["reason"] += f" ({kinks} output words at a kink left out)"
        if at_start is not None:
            out[name]["switched"] = switched    # columns left out at each size: their substeps changed
            out[name]["reason"] += (f" (columns whose substeps changed left out: {max(switched)} at most, "
                                    f"{switched[-1]} at the smallest size)")
    return out


# ---- G3 on the columns that never switch (one step: the release rule) -------------------------------

#: a column next to one that switched (within this many columns) is set aside too
HALO = 3
#: a size is resolved when no column within HALO of a measured column switches, |J(x+e dx) - J(x-e dx)|
#: and the linear term both exceed this many times the single-precision floor of J (8 float32 epsilons of
#: the weighted terms' L2 norm, over the elements either signed run moved at that size: an element both
#: runs leave bit for bit equal adds exactly zero to J+ - J-; on storm48calm-real a one-field qr
#: direction agreed to 0.4 % at 0.2 x the whole measure's floor, while a v direction, which moves
#: every field, is noise at 10 x it), and the two one-sided differences agree: |(J+ - J0) - (J0 - J-)| is at
#: most ONE_SIDED_AGREEMENT of |J+ - J-| (below the float32 noise floor they part; measured on storm32 and
#: storm48-real, where agreeing sizes read 0.00 to 0.05 and noise 0.2 to 300)
RESOLVED_FLOOR_MULTIPLE = 10.0
ONE_SIDED_AGREEMENT = 0.1
#: fewest clean, perturbed columns a direction needs to be judged (and at least this share of the columns)
MIN_CLEAN_COLUMNS = 25
MIN_CLEAN_SHARE = 0.02
CLEAN_BAND = 0.02          # the release rule: within 2 % ...
CLEAN_SIZES = 3            # ... at three consecutive resolved sizes ...
CLEAN_DECADES = 1.0        # ... spanning a decade
#: a wrong term: at three resolved sizes over a decade the ratios lie within this of each other and
#: their mean is more than CLEAN_BAND from 1 (graupel on storm200: 1.039 at four sizes, to 0.1 %); a
#: ratio that drifts by more with the size is the float32 floor approaching, not a term
WRONG_STEADY = 0.01
#: the size caps tried, largest first: at a cap, the columns that switched at any size up to it are set
#: aside and the sizes up to it are judged (the large sizes switch most columns and are least linear)
CLEAN_CAPS = (10.0 ** -1.0, 10.0 ** -1.5)
#: caps tried after CLEAN_CAPS, only for a direction none of them judged and that keeps clean perturbed
#: columns: sizes 1 and 0.316 of each field's scale (u, v 0.5 m/s, thp 0.2 K, w 0.05 m/s, a 2 % change of a
#: moisture field) are still small, and a one-field direction whose response is below the float32
#: resolution of J at 0.1 can be resolved there; columns that switch at those sizes are set aside like any
#: other, and a size where a column still switches is not resolved.  Tried last, so a direction judged at
#: CLEAN_CAPS keeps that verdict
WIDE_CAPS = (10.0 ** 0.0, 10.0 ** -0.5)
#: fields the adjoint refuses by name by default (suite / session): a fail there is reported in its row,
#: the gradient is never given out by default, and the verdict names it.  None now: graupel's steady
#: storm200 ratio was the float32 engine leaving the other fields unmoved (fields_not_moved), not a term
REFUSED_BY_NAME: dict = {}


def _dilate(mask: np.ndarray, halo: int) -> np.ndarray:
    m = mask.copy()
    for _ in range(int(halo)):
        p = np.pad(m, 1)
        m = (p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:] | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
             | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:])
    return m


def _on_grid(clean: np.ndarray, shape) -> np.ndarray:
    """The (ny, nx) clean-column mask broadcast to a field of ``shape`` (a face is clean when both its columns are)."""
    ny, nx = clean.shape
    c = clean
    if shape[-1] == nx + 1:
        e = np.empty((c.shape[0], nx + 1), dtype=bool)
        e[:, 1:-1] = c[:, :-1] & c[:, 1:]
        e[:, 0], e[:, -1] = c[:, 0], c[:, -1]
        c = e
    if shape[-2] == ny + 1:
        e = np.empty((ny + 1, c.shape[1]), dtype=bool)
        e[1:-1] = c[:-1] & c[1:]
        e[0], e[-1] = c[0], c[-1]
        c = e
    return np.broadcast_to(c, shape)


def judge_clean(fd: dict, *, clean_perturbed_columns: int, columns: int, refused: str | None = None,
                still_switching=None) -> dict:
    """The release rule on one direction's masked finite differences (the rows of a reference fd receipt).

    Returns ``outcome`` (pass / fail / not judged), the per-size ratios, which
    sizes are resolved (no column left switching, both differences above
    RESOLVED_FLOOR_MULTIPLE x the float32 floor of J) and the reason.
    """
    rows = fd["rows"]
    sizes = [float(r["size"]) for r in rows]
    eps8 = 8.0 * np.finfo(np.float32).eps
    floor = float(eps8 * fd["weighted_terms_l2"])
    # per size: the floor of the elements the engine moved at that size (a receipt without the count
    # uses the whole measure's floor, as before; the moved floor is never above it)
    floors = [float(eps8 * min(float(fd["weighted_terms_l2"]), float(r["moved_terms_l2"])))
              if "moved_terms_l2" in r else floor for r in rows]
    cen = [(r["J_plus"] - r["J_minus"]) / (2.0 * r["size"]) for r in rows]
    lin = [(r["lin_plus"] - r["lin_minus"]) / (2.0 * r["size"]) for r in rows]
    ratios = [c / d if d != 0.0 else math.nan for c, d in zip(cen, lin)]
    still = (list(still_switching) if still_switching is not None else
             [int(r.get("switching_columns_plus", 0)) + int(r.get("switching_columns_minus", 0)) for r in rows])
    j0 = float(fd["J0"])
    agree = [abs((r["J_plus"] - j0) - (j0 - r["J_minus"])) / abs(r["J_plus"] - r["J_minus"])
             if r["J_plus"] != r["J_minus"] else math.inf for r in rows]
    resolved = [s == 0 and abs(r["J_plus"] - r["J_minus"]) > RESOLVED_FLOOR_MULTIPLE * fl
                and abs(r["lin_plus"] - r["lin_minus"]) > RESOLVED_FLOOR_MULTIPLE * fl and math.isfinite(q)
                and a <= ONE_SIDED_AGREEMENT
                for s, r, q, a, fl in zip(still, rows, ratios, agree, floors)]
    out = {"sizes": sizes, "ratios": ratios, "resolved": resolved, "still_switching_columns": still,
           "one_sided_parting": agree, "floors": floors,
           "floor": floor, "clean_perturbed_columns": int(clean_perturbed_columns), "columns": int(columns)}
    need = max(MIN_CLEAN_COLUMNS, int(math.ceil(MIN_CLEAN_SHARE * columns)))
    if clean_perturbed_columns == 0:
        return {**out, "outcome": "not judged", "reason": "no increment on the clean columns"}
    if clean_perturbed_columns < need:
        return {**out, "outcome": "not judged",
                "reason": f"{clean_perturbed_columns} clean perturbed columns (fewer than {need})"}

    wins = []
    n = len(sizes)
    for i0 in range(n):
        for i1 in range(i0 + CLEAN_SIZES - 1, n):
            if not all(resolved[i0:i1 + 1]):
                break
            if math.log10(sizes[i0] / sizes[i1]) >= CLEAN_DECADES - 1e-9:
                wins.append((i0, i1))
    best_pass = best_wrong = None
    for i0, i1 in wins:
        rs = ratios[i0:i1 + 1]
        if all(abs(q - 1.0) <= CLEAN_BAND for q in rs):
            if best_pass is None or i1 - i0 > best_pass[1] - best_pass[0]:
                best_pass = (i0, i1)
        lo, hi = min(rs), max(rs)
        mean = sum(rs) / len(rs)
        if lo > 0 and hi / lo - 1.0 < WRONG_STEADY and abs(mean - 1.0) > CLEAN_BAND:
            if best_wrong is None or i1 - i0 > best_wrong[1] - best_wrong[0]:
                best_wrong = (i0, i1)
    if best_pass:
        i0, i1 = best_pass
        return {**out, "outcome": "pass", "window": [sizes[i0], sizes[i1]],
                "reason": f"within {CLEAN_BAND:.0%} at {i1 - i0 + 1} resolved sizes from {sizes[i0]:.3g} "
                          f"to {sizes[i1]:.3g}"}
    if best_wrong:
        i0, i1 = best_wrong
        rs = ratios[i0:i1 + 1]
        res = {**out, "outcome": "fail", "window": [sizes[i0], sizes[i1]],
               "reason": f"steady {sum(rs) / len(rs) - 1.0:+.1%} at {i1 - i0 + 1} resolved sizes with no column "
                         f"switching: a wrong term"}
        if refused:
            res["refused_by_name"] = refused
        return res
    nres = sum(resolved)
    if not wins:
        why = f"{nres} resolved size(s), not three consecutive over a decade (single-precision noise below them)"
    else:
        why = ("resolved sizes neither agree within 2 % nor hold a steady offset (the engine's nonlinearity "
               "at the large sizes, noise at the small)")
    return {**out, "outcome": "not judged", "reason": why}


def wide_cap_directions(out: dict) -> tuple:
    """The directions a wide cap runs: none of the caps so far judged them, and each kept clean perturbed columns.

    ``out`` is {direction: {"by_cap": {cap: judge_clean result}}}.  A direction
    with no increment on its clean columns at a smaller cap has none at a larger
    one (more columns are set aside), so it is not run again.
    """
    return tuple(d for d, v in out.items()
                 if not any(c["outcome"] in ("pass", "fail") for c in v["by_cap"].values())
                 and all(c["clean_perturbed_columns"] > 0 for c in v["by_cap"].values()))


def limiter_switches(cfg) -> bool:
    """Whether the one-step rule counts the monotonic 6th-order filter's limiter flips: on any configuration with
    that filter (``diff_6th_opt=2``), large-eddy or regional (``_g3_clean`` says why).

    Breakage it prevents: on storm48calm-real (3.0.8 packet, RTX PRO 6000) the white v direction read a steady
    -3.1 % (0.973, 0.964, 0.971 at sizes 0.316 to 0.0316) on columns where nothing the census counted switched, and
    the gate failed it as a wrong term.  The filter's own tangent-linear for v agrees with the engine's float32
    kernel to 1.5e-6 wherever the limiter decides as at the window start, but a white v perturbation of 1e-3 of v's
    spread changes the limiter's decision on 98,768 faces of that box's filter launch: a kink of the forward, as on
    the large-eddy cases, which the regional rule did not count."""
    return int(getattr(cfg, "diff_6th_opt", 0)) == 2


def clean_limiter_kink(res: dict, lim) -> dict:
    """The one-step rule's verdict on a direction of a case with the monotonic 6th-order filter, with the limiter's
    flips counted: a failed direction whose runs flipped the limiter beside a measured column at every resolved size
    (``lim``: such columns per size) is not judged, with the counts (a kink of the forward at the window start).
    A pass, or a fail with a resolved size free of flips, keeps its verdict."""
    resolved = [bool(r) for r in res.get("resolved", [])]
    on = [c for c, r in zip(lim, resolved) if r]
    if res.get("outcome") != "fail" or not on or not all(c > 0 for c in on):
        return res
    return {**res, "outcome": "not judged",
            "reason": (f"fails ({res.get('reason')}) with the monotonic 6th-order filter's limiter deciding otherwise "
                       f"beside {min(on)} to {max(on)} measured columns at every resolved size: a kink of the forward "
                       f"at the window start, not a judgement of the derivative (docs/adjoint.md, 'One step, "
                       f"switching columns set aside')")}


def _g3_clean(case, n, x0, start, cfg, dnames, sizes, work, py, log, grad_cache, caps=None, new_adjoint=None,
              spread=None):
    """G3 over one step with switching columns counted and set aside: {direction: result}.

    Stage 1 runs every direction on the whole domain and records, per run,
    which columns switched.  For each direction and each size cap (CLEAN_CAPS),
    the columns that switched in that direction's runs at the sizes up to the
    cap (both signs), with a HALO, are set aside: zeroed in the perturbation
    and in the measure.  Stage 2 repeats the direction at those sizes on the
    columns left, with the adjoint of the masked measure, and counts the
    columns that still switch.  The result at the first cap that judges the
    direction (pass or fail) is the direction's outcome; every cap is kept in
    ``by_cap``.  WIDE_CAPS run after CLEAN_CAPS for the directions those left
    not judged with clean perturbed columns.
    """
    from woof.ad.regional.cases import snapshot
    caps = tuple(CLEAN_CAPS + WIDE_CAPS if caps is None else caps)
    first_pass = tuple(c for c in caps if c not in WIDE_CAPS)
    fields = tuple(x0)                   # the case's own fields (a large-eddy case: no land, and tke)
    # Any configuration with the monotonic 6th-order filter (limiter_switches): the faces where its limiter decides
    # otherwise than in the unperturbed run are counted, and a direction that fails with such faces beside a
    # measured column at every resolved size is not judged (a kink of the forward), as the several-step rule does
    # (_limiter_kink).  Breakage it prevents: in the 100 m storm's horizontally uniform air, faces sit exactly on
    # the limiter's switch (both factors of its test zero), so any perturbation opens some of them at every size
    # and the central difference carries their flux while the adjoint (the filter as it acts at the window start)
    # does not: les48-smag-kessler's thp direction read a steady -5.5 % (sm_120) and -6.1 % (sm_89) on clean
    # columns, and passed (within 2 % at four sizes, sm_120) with the filter off in the window.  On a real 3 km box
    # a grid-scale perturbation's 6th-order flux outweighs the smooth state's at most faces even at small sizes, so
    # their decision follows the step's sign: storm48calm-real's white v read a steady -3.1 % that way (see
    # limiter_switches).  Setting the flipped faces' columns aside instead left no column on most directions.
    limiter_columns = limiter_switches(cfg)
    # what the large-eddy configuration refuses by name by default (the gates measure it, as REFUSED_BY_NAME rows are)
    from woof.ad.regional import les
    les_refused = {"qr": les.RAIN_WATER_REASON} if (les.is_les(cfg) and int(getattr(cfg, "mp_physics", 0)) == 1) else {}
    new_adjoint = new_adjoint or _adj
    specs = {d: direction_spec(d) for d in dnames}
    dirs = {d: _directions(x0, *specs[d], spread=spread) for d in dnames}
    groups: dict = {}
    for d, (_, meas, pattern) in specs.items():
        groups.setdefault((pattern, tuple(meas)), []).append(d)
    ny, nx = x0["qv"].shape[-2:]

    def gradient(dy, key):
        if key not in grad_cache:
            gd = new_adjoint(snapshot(start), cfg).gradient(n, {f: dy[f] for f in fields})
            grad_cache[key] = {f: v.get() for f, v in gd.items()}
        return grad_cache[key]

    def run_fd(stage, names, dxdy, grads_by_dir, stage_sizes):
        jobs = []
        for d in names:
            dx, dy = dxdy[d]
            tag = d.replace(":", "_")
            dp, gp = work / f"dirs_{stage}_{tag}_{n}.npz", work / f"grads_{stage}_{tag}_{n}.npz"
            np.savez(dp, **{"dx_" + f: np.ascontiguousarray(dx[f]) for f in fields},
                     **{"dy_" + f: np.ascontiguousarray(dy[f]) for f in fields})
            np.savez(gp, **{"g_" + f: grads_by_dir[d][f] for f in fields})
            jobs.append({"dirs": str(dp), "grads": str(gp), "out": str(work / f"fd_{stage}_{tag}_{n}.json"),
                         "masks": str(work / f"cols_{stage}_{tag}_{n}.npz")})
        man = work / f"fd_{stage}_{n}.json"
        man.write_text(json.dumps({"case": case, "steps": n, "sizes": [float(e) for e in stage_sizes],
                                   "jobs": jobs, "limiter_columns": limiter_columns}), encoding="utf-8")
        _reference_many(py, _fd_shards(man, jobs, fd_processes(len(jobs))), log)
        res = {}
        for d, j in zip(names, jobs):
            res[d] = (json.loads(pathlib.Path(j["out"]).read_text(encoding="utf-8")), dict(np.load(j["masks"])))
        if limiter_columns and not all(r[0].get("limiter_flips_counted") for r in res.values()):
            # the reference engine cannot watch the filter (no launch observer: the 3.0.6 wheel): the limiter's
            # columns come from this tree's engine, whose forward is the reference's to the byte (G1)
            lim_jobs = [{**j, "out": j["out"][:-5] + "_limiter.json", "masks": j["masks"][:-4] + "_limiter.npz"}
                        for j in jobs]
            lim_man = work / f"fd_{stage}_{n}_limiter.json"
            lim_man.write_text(json.dumps({"case": case, "steps": n, "sizes": [float(e) for e in stage_sizes],
                                           "jobs": lim_jobs, "limiter_columns": True}), encoding="utf-8")
            _reference_many(sys.executable, _fd_shards(lim_man, lim_jobs, fd_processes(len(lim_jobs))), log)
            for d, j in zip(names, lim_jobs):
                q = json.loads(pathlib.Path(j["out"]).read_text(encoding="utf-8"))
                zl = np.load(j["masks"])
                meta, z = res[d]
                for r, rq in zip(meta["rows"], q["rows"]):
                    for tag in ("plus", "minus"):
                        if "diff6_limiter" in rq["switches_" + tag]:
                            r["switches_" + tag]["diff6_limiter"] = rq["switches_" + tag]["diff6_limiter"]
                            r["limiter_columns_" + tag] = rq.get("limiter_columns_" + tag, 0)
                for k in zl.files:
                    if k.startswith("limiter_"):
                        z[k] = zl[k]
                meta["limiter_flips_counted"] = True
                pathlib.Path(j["out"]).unlink(missing_ok=True)
                pathlib.Path(j["masks"]).unlink(missing_ok=True)
        for j in jobs:
            for f in (j["dirs"], j["grads"]):
                pathlib.Path(f).unlink(missing_ok=True)
        return res

    # stage 1: every direction on the whole domain
    g1 = {}
    for key, ds in groups.items():
        g = gradient(dirs[ds[0]][1], ("all",) + key)
        for d in ds:
            g1[d] = g
    s1 = run_fd("all", dnames, dirs, g1, sizes)
    out = {d: {"by_cap": {}} for d in dnames}
    for cap in caps:
        cap_sizes = [float(e) for e in sizes if e <= cap * (1 + 1e-9)]
        names = dnames if cap in first_pass else wide_cap_directions(out)
        if not names:
            continue
        clean_of, masked, g2 = {}, {}, {}
        for d in names:
            z = s1[d][1]
            sw = np.zeros((ny, nx), dtype=bool)
            for k in z:
                if not k.startswith("limiter_") and sizes[int(k.split("_")[1])] <= cap * (1 + 1e-9):
                    sw |= z[k]
            clean = ~_dilate(sw, HALO)
            clean_of[d] = clean
            dx, dy = dirs[d]
            masked[d] = ({f: dx[f] * _on_grid(clean, dx[f].shape) for f in fields},
                         {f: dy[f] * _on_grid(clean, dy[f].shape) for f in fields})
            g2[d] = gradient(masked[d][1], ("clean", cap, d))
            grad_cache.pop(("clean", cap, d), None)      # one direction each: nothing to share
        s2 = run_fd(f"clean{cap:.3g}", names, masked, g2, cap_sizes)
        for d in names:
            pert = specs[d][0]
            fd2 = s2[d][0]
            clean = clean_of[d]
            dx_m = masked[d][0]
            perturbed_cols = np.zeros((ny, nx), dtype=bool)
            for f in fields:
                if np.any(dx_m[f]):
                    a = np.abs(dx_m[f]) > 0
                    perturbed_cols |= a.reshape((-1,) + a.shape[-2:]).any(axis=0)[:ny, :nx]
            field = pert[0] if d.startswith("field:") else None
            refused = (REFUSED_BY_NAME.get(field) or les_refused.get(field)) if field else None
            # a column that switches in the masked runs counts when it lies within HALO of a measured
            # (clean) column; one deep in the set-aside region reaches no measured column in a step
            reach = _dilate(clean, HALO)
            z2 = s2[d][1]
            still = [int(((z2[f"plus_{k}"] | z2[f"minus_{k}"]) & reach).sum()) for k in range(len(cap_sizes))]
            res = judge_clean(fd2, clean_perturbed_columns=int((perturbed_cols & clean).sum()),
                              columns=ny * nx, refused=refused, still_switching=still)
            if "limiter_plus_0" in z2:
                lim = [int(((z2[f"limiter_plus_{k}"] | z2[f"limiter_minus_{k}"]) & reach).sum())
                       for k in range(len(cap_sizes))]
                res = clean_limiter_kink({**res, "limiter_columns_within_reach": lim}, lim)
            out[d]["by_cap"][f"{cap:.3g}"] = {**res, "set_aside_columns": int((~clean).sum()),
                                              "clean_rows": fd2["rows"]}
        masked.clear()
        g2.clear()
    for d in dnames:
        pert, meas, pattern = specs[d]
        fd1 = s1[d][0]
        by = out[d]["by_cap"]
        pick = next((c for c in by if by[c]["outcome"] in ("pass", "fail")), next(iter(by)))
        d1 = [(r["J_plus"] - r["J_minus"]) / 2.0 / r["size"] for r in fd1["rows"]]
        l1 = [(r["lin_plus"] - r["lin_minus"]) / 2.0 / r["size"] for r in fd1["rows"]]
        out[d] = {**{k: v for k, v in by[pick].items() if k != "clean_rows"}, "cap": float(pick),
                  "by_cap": by, "perturbed": list(pert), "measured": list(meas), "pattern": pattern,
                  "all_sizes": [float(e) for e in sizes],
                  "switching_columns_by_size": [max(int(r["switching_columns_plus"]),
                                                    int(r["switching_columns_minus"])) for r in fd1["rows"]],
                  "whole_domain_ratios": [c / q if q else math.nan for c, q in zip(d1, l1)],
                  "whole_domain_rows": fd1["rows"],
                  "reference": {k: fd1[k] for k in ("woof", "gpuwm_file", "adjoint_imported", "record")}}
        log(f"  G3 clean {d}: {out[d]['outcome']} at cap {pick} ({out[d]['reason']}); "
            f"set aside {out[d]['set_aside_columns']}")
    return out


def adjoint_test(case: str = "storm32", steps=(1, 6), *, directions=DEFAULT_DIRECTIONS,
                 sizes=SIZES, slots=(3,), reference_python: str | None = None,
                 kernel_g2: bool = True, workdir=None, log=print, regularisation=None,
                 allow_unproven_arch: bool = False, precision: str | None = None) -> dict:
    """Run the gates on ``case``; returns the receipt (``passed`` is the verdict).

    ``precision`` is the derivative's arithmetic (``woof.ad.regional.precision``;
    None: ``WOOF_AD_GRAD_PREC``, then ``"f64"``).  In single precision every gate
    runs on the single-precision gradient by the same rules, each kernel's dot
    test is judged in float32 roundings, its gradient is compared with the
    double one, and each window's gradient is compared with the double window's
    (``single_window``).

    A case whose derivative families were not proven on this card's
    architecture (the large-eddy cases: the ``les`` family in
    ``woof/ad/regional/PROVEN.json``) is refused by name before it is built
    (``UnprovenArchitecture``), unless ``allow_unproven_arch=True``: its gates
    on this card are then this card's own proof.

    ``regularisation`` (a :class:`woof.ad.regional.Regularisation`; None is the
    exact derivative) runs every gate with those derivative-only options.  G1,
    G2, G4 and the checkpoints are judged as on the exact path; G3 is reported
    but not judged when an option is on, because the derivative of a smoothed
    step (or of one with cloud fraction held) is not the engine's.
    """
    from woof.ad.regional import options, session
    from woof.ad.regional.cases import CASES, case_config
    arch = None
    if case in CASES and CASES[case].les:
        arch = session.require_proven_families(case_config(CASES[case]), allow_unproven_arch=allow_unproven_arch)
    from woof.ad.regional import precision as _precision
    precision = _precision.resolve(precision)
    reg = regularisation or options.Regularisation()
    with options.use(reg):
        receipt = _adjoint_test(case, steps, directions, sizes, slots, reference_python, kernel_g2, workdir,
                                log, reg, allow_unproven_arch, precision)
    if arch is not None:
        receipt["card_arch"] = arch
        receipt["allow_unproven_arch"] = bool(allow_unproven_arch)
    return receipt


def _adjoint_test(case, steps, directions, sizes, slots, reference_python, kernel_g2, workdir, log, reg,
                  allow_unproven_arch=False, precision="f64"):
    from woof.ad.regional import session
    from woof.ad.regional.cases import build_case, case_note, snapshot
    rec = session.attach()

    def new_adjoint(st, cfg):
        return _adj(st, cfg, reg, allow_unproven_arch, precision)
    import cupy as cp
    import woof

    t0 = time.time()
    steps = [int(n) for n in steps]
    work = work_folder(workdir)
    props = cp.cuda.runtime.getDeviceProperties(0)
    receipt = {"case": case, "case_note": case_note(case), "steps": steps, "sizes": list(sizes),
               "woof": woof.__version__, "cupy": cp.__version__, "card": props["name"].decode(),
               "reference_python": reference_python, "regularisation": reg.as_dict(), "precision": precision,
               "windows": {}, "kernels": None}

    start, cfg = build_case(case)
    fields = session.state_fields(start)
    receipt["fields"] = list(fields)
    x0 = {f: session.get_field(start, f).get().copy() for f in fields}
    from woof.ad.regional import les
    spread = total_spread(start, fields) if les.is_les(cfg) else None
    receipt["response_spread"] = spread

    singles = []
    for n in steps:
        win = {}
        receipt["windows"][str(n)] = win
        log(f"[{case}] window of {n} step(s)")
        # ---- G1: recorded forward against the engine with nothing attached -------------------
        refs = {"same_wheel": sys.executable}
        if reference_python:
            refs["reference"] = reference_python
        ref_fields = {}
        for tag, py in refs.items():
            path = work / f"forward_{tag}_{n}.npz"
            _reference(py, ["forward", case, str(n), str(path)], log)
            z = np.load(path)
            ref_fields[tag] = {f: z[f] for f in fields}
            win.setdefault("g1_reference_meta", {})[tag] = json.loads(str(z["__meta__"]))
        g1 = {}
        dx_all, dy_all = _directions(x0, fields, fields, "white", spread=spread)
        st = snapshot(start)
        adj = new_adjoint(st, cfg)
        g = adj.gradient(n, {f: dy_all[f] for f in fields})
        win["ops"] = adj.info.get("ops")
        win["radiation_called"] = adj.info.get("radiation_called")
        win["held_radiation_steps"] = adj.info.get("held_radiation_steps")
        recorded_end = {f: session.get_field(adj.state, f).get() for f in fields}
        for tag, ref in ref_fields.items():
            d = _bytes_differing(ref, recorded_end, fields)
            g1[tag] = {"bytes_differing": sum(d.values()), "per_field": d}
        win["g1"] = g1
        g = {f: v.get() for f, v in g.items()}
        # ---- G4 ------------------------------------------------------------------------------------
        g_again = new_adjoint(snapshot(start), cfg).gradient(n, {f: dy_all[f] for f in fields})
        g_again = {f: v.get() for f, v in g_again.items()}
        g_zero = new_adjoint(snapshot(start), cfg).gradient(n, {f: np.zeros_like(dy_all[f]) for f in fields})
        win["g4"] = {"repeat": G.repeatable(np.concatenate([g[f].ravel() for f in fields]),
                                            np.concatenate([g_again[f].ravel() for f in fields])),
                     "zero_seed": G.zero_in_zero_out(*[v for v in g_zero.values()])}
        if precision == "f32":
            win["double_launches"] = adj.info.get("double_launches", {})
            singles.append((n, g, {f: dy_all[f] for f in fields}))
        # ---- checkpoints ---------------------------------------------------------------------------
        if n > 1:
            ck = {}
            for s in sorted(set(int(x) for x in slots) | {n}):
                a = new_adjoint(snapshot(start), cfg)
                gc = a.gradient(n, {f: dy_all[f] for f in fields}, slots=s)
                d = _bytes_differing(g, {f: v.get() for f, v in gc.items()}, tuple(g))
                ck[str(s)] = {"bytes_differing": sum(d.values()), "per_field": d, **a.info}
            win["checkpoints"] = ck
        # ---- G3 ------------------------------------------------------------------------------------
        g3 = {}
        if n == 1:
            py = reference_python or sys.executable
            win["g3_clean"] = _g3_clean(case, n, x0, start, cfg, expand_directions(directions, fields), sizes, work,
                                        py, log, {("all", "white", tuple(FIELDS)): g},
                                        new_adjoint=lambda st, c: _adj(st, c, None, allow_unproven_arch,
                                                                       precision),
                                        spread=spread)
            win["g3"] = {}
            continue
        # over several steps the one-field-at-a-time sets run only when named (per-field), not from "fields"
        for dname in expand_directions(tuple(d for d in directions if d != "fields"), fields):
            pert, meas, pattern = direction_spec(dname)
            dx, dy = _directions(x0, pert, meas, pattern, spread=spread)
            if dname == "white-all":
                gd = g
            else:
                gd = new_adjoint(snapshot(start), cfg).gradient(n, {f: dy[f] for f in fields})
                gd = {f: v.get() for f, v in gd.items()}
            dirs_path, grads_path, fd_path = (work / f"dirs_{dname}_{n}.npz", work / f"grads_{dname}_{n}.npz",
                                              work / f"fd_{dname}_{n}.json")
            np.savez(dirs_path, **{"dx_" + f: dx[f] for f in fields}, **{"dy_" + f: dy[f] for f in fields})
            np.savez(grads_path, **{"g_" + f: gd[f] for f in fields})
            py = reference_python or sys.executable
            _reference(py, ["fd", case, str(n), str(dirs_path), str(grads_path),
                            ",".join(repr(float(e)) for e in sizes), str(fd_path)], log)
            fd = json.loads(fd_path.read_text(encoding="utf-8"))
            rows = fd["rows"]
            if not fd.get("limiter_flips_counted") and int(getattr(cfg, "diff_6th_opt", 0)) == 2:
                # the reference engine cannot count the filter's limiter flips (no launch observer): count them
                # with this tree's engine, whose forward is the reference's to the byte (G1)
                flips_path = work / f"fd_{dname}_{n}_limiter.json"
                _reference(sys.executable, ["fd", case, str(n), str(dirs_path), str(grads_path),
                                            ",".join(repr(float(e)) for e in sizes), str(flips_path)], log)
                fl = json.loads(flips_path.read_text(encoding="utf-8"))
                for r, q in zip(rows, fl["rows"]):
                    for tag in ("plus", "minus"):
                        c = q["switches_" + tag].get("diff6_limiter")
                        if c is not None:
                            r["switches_" + tag]["diff6_limiter"] = c
            derivative = float(sum(np.sum(gd[f] * dx[f]) for f in fields))
            floor = float(8.0 * np.finfo(np.float32).eps * fd["weighted_terms_l2"])
            switches = [{"plus": r["switches_plus"], "minus": r["switches_minus"]} for r in rows]
            res = G.taylor_test(fd["J0"], [r["J_plus"] for r in rows], [r["J_minus"] for r in rows],
                                list(sizes), derivative, floor=floor, switches=switches,
                                plus_derivatives=[r["lin_plus"] / r["size"] for r in rows],
                                central_derivatives=[(r["lin_plus"] - r["lin_minus"]) / (2 * r["size"])
                                                     for r in rows])
            res = _limiter_kink(res, switches)
            g3[dname] = {**res.as_dict(), "perturbed": list(pert), "measured": list(meas), "pattern": pattern,
                         "scoped_out": _scoped_out(n, pattern, cfg, reg),
                         "fields_not_moved": fields_not_moved(fd, meas),
                         "reference": {k: fd[k] for k in ("woof", "gpuwm_file", "adjoint_imported", "record")}}
            log(f"  G3 {dname}: {res.outcome} ({res.reason})")
        win["g3"] = g3
    # ---- each window's single gradient against the double one.  After every difference process has run: the double
    # kernels' stack and tapes stay on the card, and on a 192 x 192 x 50 domain left those no room on a 32 GB one.
    adj = st = None
    for n, g, seeds in singles:
        receipt["windows"][str(n)]["single_window"] = _single_window(g, start, cfg, n, seeds,
                                                                     lambda st, c: _adj(st, c, reg, allow_unproven_arch,
                                                                                        "f64"))
    # ---- G2 per kernel, on one recorded step ----------------------------------------------------------
    if kernel_g2:
        cp.get_default_memory_pool().free_all_blocks()
        _, jvp, _ = session.load_handlers()
        rec.capture = rec.capture_on_host = True
        rec.captures = {}
        try:
            new_adjoint(snapshot(start), cfg).gradient(1, {"thp": np.zeros_like(x0["thp"])})
        finally:
            rec.capture = rec.capture_on_host = False
        receipt["kernels"] = kernel_dot_tests(rec.captures, jvp, constants=session.constant_arguments(),
                                              precision=precision)
        if precision == "f32":
            receipt["kernel_differences"] = kernel_difference_tests(rec.captures, jvp,
                                                                    constants=session.constant_arguments(),
                                                                    precision=precision)
        rec.captures = {}
    receipt["regularisation_active"] = reg.active
    receipt["seconds"] = time.time() - t0
    receipt["passed"] = _verdict(receipt)
    return receipt


def _verdict(r: dict) -> bool:
    ok = True
    for win in r["windows"].values():
        ok &= all(v["bytes_differing"] == 0 for v in win["g1"].values())
        ok &= win["g4"]["repeat"]["holds"] and win["g4"]["zero_seed"]["holds"]
        ok &= all(v["bytes_differing"] == 0 for v in win.get("checkpoints", {}).values())
        ok &= all(v["outcome"] != "fail" for v in win["g3"].values() if not v.get("scoped_out"))
        ok &= all(v["outcome"] != "fail" or v.get("refused_by_name") for v in win.get("g3_clean", {}).values())
        if "single_window" in win:
            ok &= win["single_window"]["finite"] and win["single_window"]["holds"]
    if r.get("kernels"):
        ok &= all(v.get("holds") is not False for v in r["kernels"].values())
    ok &= all(v["outcome"] != "fail" for v in r.get("kernel_differences", {}).values())
    return bool(ok)


def summary_lines(r: dict) -> list[str]:
    lines = [f"case {r['case']} ({r['case_note']}); woof {r['woof']}, {r['card']}"]
    if r.get("card_arch"):
        lines.append(f"card architecture {r['card_arch']}"
                     + (" (--allow-unproven-arch given: a case not proven on it runs anyway)"
                        if r.get("allow_unproven_arch") else ""))
    if r.get("regularisation_active"):
        lines.append("derivative-only options (experimental): "
                     + ", ".join(f"{k}={v}" for k, v in r["regularisation"].items()))
    if r.get("precision") == "f32":
        lines.append("derivative in single precision (experimental, --ad-grad-prec): every gate below runs on it")
    for n, win in r["windows"].items():
        g1 = ", ".join(f"{k} {v['bytes_differing']} B" for k, v in win["g1"].items())
        lines.append(f"{n} step(s): G1 recorded forward vs engine with nothing attached: {g1}")
        lines.append(f"  G4 repeat {win['g4']['repeat']['bytes_differing']} B; zero seed "
                     f"{win['g4']['zero_seed']['nonzero_words']} nonzero words")
        if "single_window" in win:
            sw = win["single_window"]
            judged = {f: v["relative_l2"] for f, v in sw["fields"].items() if f not in sw.get("aside", ())}
            lines.append(f"  single against double gradient: largest relative L2 difference {sw['worst']:.1e} "
                         f"({max(judged, key=judged.get)})"
                         + "".join(f"; {f}, which this configuration notes as approximate, "
                                   f"{sw['fields'][f]['relative_l2']:.1e}" for f in sw.get("aside", ()))
                         + "".join(f"; {f} over the {SINGLE_WINDOW_AGREEMENT:g} limit, where the double gradient "
                                   f"moves by {sw['fields'][f]['resolution']:.1e} from a start {G2_ROUNDINGS_SINGLE} "
                                   "units in the last place away" for f, v in judged.items()
                                   if v > SINGLE_WINDOW_AGREEMENT and "resolution" in sw["fields"][f])
                         + (f"; launches kept in double: {win['double_launches']}" if win.get("double_launches")
                            else ""))
        for s, v in win.get("checkpoints", {}).items():
            lines.append(f"  checkpoints, {s} slots: {v['bytes_differing']} B differing from the whole recording "
                         f"({v['advances']} forward steps)")
        for d, v in win["g3"].items():
            ratios = ", ".join("nan" if not math.isfinite(x) else f"{x:.4f}" for x in v["ratios"])
            scoped = ""
            if v.get("scoped_out"):
                if r.get("regularisation_active"):
                    scoped = " (reported, not judged: derivative-only options on)"
                else:
                    scoped = " (scoped out: 6th-order filter limiter, see docs/adjoint.md)"
            lines.append(f"  G3 {d}: {v['outcome']}{scoped} - central/derivative by size: {ratios}")
            if v.get("fields_not_moved"):
                lines.append(f"    the float32 engine did not move {', '.join(v['fields_not_moved'])} at any size: "
                             "their share of the derivative is not checked by this direction")
        if win.get("g3_clean"):
            lines += clean_table(win["g3_clean"])
    if r.get("kernels"):
        k = r["kernels"]
        held = [n for n, v in k.items() if v.get("holds")]
        failed = [n for n, v in k.items() if v.get("holds") is False]
        none = [n for n, v in k.items() if v.get("holds") is None]
        worst = max((v["relative"] for v in k.values() if v.get("holds")), default=0.0)
        lines.append(f"G2 per kernel: {len(held)} hold (worst {worst:.1e}), {len(failed)} fail {failed}, "
                     f"{len(none)} with nothing to compare (no output written, or both sides exactly zero)")
    if r.get("kernel_differences"):
        kd = r["kernel_differences"]
        by = {o: [n for n, v in kd.items() if v["outcome"] == o] for o in ("pass", "fail", "not judged")}
        agree = {n: v["against_double"]["worst"] for n, v in r["kernels"].items() if v.get("against_double")}
        far = max(agree, key=agree.get, default="none")
        lines.append(f"G2 single against double, per kernel: {len(agree)} kernels, largest relative L2 difference "
                     f"{agree.get(far, 0.0):.1e} ({far}; limit {SINGLE_AGREEMENT:g})")
        for n, v in r["kernels"].items():
            res = (v.get("against_double") or {}).get("resolution")
            if res:
                i, far_by = max(((i, d) for i, d in v["against_double"]["by_input"].items()
                                 if not d <= SINGLE_AGREEMENT), key=lambda x: x[1] / max(res[x[0]], 1e-300))
                lines.append(f"  {n}: over that limit, judged by how far the double gradient moves when its inputs do "
                             f"by {G2_ROUNDINGS_SINGLE} units in the last place: {far_by:.1e} against {res[i]:.1e} "
                             f"(argument {i})")
        lines.append(f"finite differences of the engine's kernels against their single-precision derivative: "
                     f"{len(by['pass'])} pass, {len(by['fail'])} fail {by['fail']}, {len(by['not judged'])} not judged")
    red = sorted({d for win in r["windows"].values() for d, v in win.get("g3_clean", {}).items()
                  if v["outcome"] == "fail"})
    named = f"; red, refused by name: {', '.join(red)}" if red and r["passed"] else (
        f"; red: {', '.join(red)}" if red else "")
    lines.append(f"verdict: {'PASS' if r['passed'] else 'FAIL'}{named} ({r['seconds']:.0f} s)")
    return lines


def clean_table(g3c: dict) -> list[str]:
    """The per-direction table of G3 over one step with switching columns set aside."""
    sizes = next(iter(g3c.values()))["all_sizes"]
    lines = [f"  G3, one step, switching columns counted and set aside (halo {HALO}, per direction, at the sizes "
             f"judged); finite difference of the engine with nothing attached / adjoint on the clean columns, at "
             f"the sizes up to the cap; sizes " + ", ".join(f"{e:.3g}" for e in sizes),
             f"  {'direction':<22} {'switching cols by size':<34} {'cap':>6} {'set aside':>9} {'clean':>6}  "
             f"{'ratio at the sizes up to the cap (- unresolved, s still switching)':<50} outcome"]
    for d, v in g3c.items():
        sw = ",".join(str(x) for x in v["switching_columns_by_size"])
        cells = []
        for q, ok, st in zip(v["ratios"], v["resolved"], v["still_switching_columns"]):
            cells.append("s" if st else (f"{q:.3f}" if ok else "-"))
        out = v["outcome"]
        if v.get("refused_by_name"):
            out += " (refused by name)"
        lines.append(f"  {d:<22} {sw:<34} {v['cap']:>6.3g} {v['set_aside_columns']:>9} "
                     f"{v['clean_perturbed_columns']:>6}  {' '.join(cells):<50} {out}: {v['reason']}")
    count = {o: sum(1 for v in g3c.values() if v["outcome"] == o) for o in ("pass", "fail", "not judged")}
    lines.append(f"  G3 one step: {count['pass']} pass, {count['fail']} fail, {count['not judged']} not judged "
                 f"(not judged is not a pass: too few clean columns, or no three resolved sizes over a decade)")
    return lines


# --- Names of 3.0.19, kept for programs that import them ---
HELD_RADIATION_SCOPE = ("radiation called and its heating held across later steps of the window: the adjoint "
                        "refuses such a window by default (docs/adjoint.md, 'Held radiation'); measured here "
                        "with held_radiation='allow', scoped out by name")
