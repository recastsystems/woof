# SPDX-License-Identifier: Apache-2.0
"""Record a window of the regional engine and run its adjoint.

    from woof.ad import regional
    regional.attach()                      # first, before any step in this process
    state, cfg = regional.build_case("storm32")
    adj = regional.Adjoint(state, cfg)
    grads = adj.gradient(steps=6, seeds={"thp": w})    # dJ/dx at the window start

The forward that is recorded is the engine's own (``dycore.step``); the
recorder only watches it.  :meth:`Adjoint.gradient` with ``slots`` set uses a
checkpoint schedule (``woof.ad.revolve``): it stores ``slots`` copies of the
whole model state, recomputes the rest, and records one step at a time.  Its
result equals the recording of the whole window byte for byte (the
release gates check this), because each step's adjoint is carried to the
previous one through every array the model state holds, not only the
prognostic fields.
"""
from __future__ import annotations

import importlib
import math
import os
import time

import numpy as np

from woof.ad.regional import options as _options
from woof.ad.regional import precision as _precision
from woof.ad.regional.cases import (StateCheckpointSlot, borrow_pinned_slab, return_pinned_slab,
                                     roots_by_path as _roots_by_path, snapshot)
from woof.ad.regional.suite import (CHECKPOINTS, HELD, HELD_PREFIXES, HELD_SWITCHES, RefusedOption,
                                      check_config, check_state, held_radiation_steps,
                                      refuse_held_limiter_alone)

__all__ = ["FAMILIES", "PROGNOSTIC", "attach", "detach", "attached", "load_handlers", "Adjoint",
           "RefusedOption", "Regularisation", "get_field", "set_field"]

Regularisation = _options.Regularisation

FAMILIES = ("elementwise_glue", "dycore_core", "acoustic_adv", "diff_lbc", "thompson_mp",
            "pbl_sfclay_noah", "rrtmgp_rad", "les", "lbc_outflow")

ATMOSPHERE = ("u", "v", "w", "thp", "mup", "php", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
LAND = ("tslb", "smois", "sh2o", "tsk")
#: The fields a gradient is reported for (and seeds may name).
PROGNOSTIC = ATMOSPHERE + LAND
#: The large-eddy configuration's carrier (km_opt=2), reported where the state has it.
LES_FIELDS = ("tke",)

_SESSION = {"recorder": None}


def get_field(state, name):
    return getattr(state, name) if name in ATMOSPHERE or name in LES_FIELDS else state.physics.fields[name]


def state_fields(state) -> tuple:
    """The reported fields this state holds (a large-eddy state has no land fields, and tke when km_opt=2)."""
    out = []
    for f in PROGNOSTIC + LES_FIELDS:
        if f in ATMOSPHERE or f in LES_FIELDS:
            ok = getattr(state, f, None) is not None
        else:
            fields = getattr(getattr(state, "physics", None), "fields", None) or {}
            ok = fields.get(f) is not None
        if ok:
            out.append(f)
    return tuple(out)


def set_field(state, name, value):
    if name in LES_FIELDS:
        getattr(state, name)[...] = value
    elif name in ATMOSPHERE:
        setattr(state, name, value)
    else:
        state.physics.fields[name] = value


def gradient_precision(choice: str | None = None, *, rate: int | None = None) -> str:
    """The derivative's arithmetic for ``choice``: None is ``WOOF_AD_GRAD_PREC``, then ``"auto"``.

    ``"auto"`` is single precision on a card whose double rate is 1/16 of its single rate or less (every
    GeForce and RTX PRO card) and double on any other.  THE BREAKAGE THIS PREVENTS: with double as the
    default, ``woof sensitivity`` took 45 s and 31 GB of the card on a 576 km storm domain at 3 km where
    single takes 15 s and 22 GB, for maps that cannot be told apart.
    """
    if choice is None and not os.environ.get(_precision.ENV, "").strip():
        choice = "auto"
    return _precision.resolve(choice, rate=rate)


def load_handlers():
    """(adjoint handlers, tangent-linear handlers, output indices) of every family."""
    handlers, jvp, out_indices = {}, {}, {}
    for fam in FAMILIES:
        mod = importlib.import_module(f"woof.ad.regional.families.{fam}.handlers")
        handlers.update(getattr(mod, "HANDLERS", {}))
        for k, fn in getattr(mod, "JVP_HANDLERS", {}).items():
            if fam == "acoustic_adv":
                jvp[k] = (lambda _meta, pa, ti, _f=fn: _f(pa, ti))
            else:
                jvp[k] = fn
        for k, idxs in getattr(mod, "OUT_INDICES", {}).items():
            out_indices[k] = set(idxs)
    return handlers, jvp, out_indices


def constant_arguments() -> dict:
    """kernel -> argument indices that are constants of the scheme (parameter tables).

    Their derivative is not computed by the adjoint; the per-kernel dot test
    (G2) leaves them unperturbed on both sides.
    """
    out = {}
    for fam in FAMILIES:
        mod = importlib.import_module(f"woof.ad.regional.families.{fam}.handlers")
        for k, idxs in getattr(mod, "CONSTANT_ARGUMENTS", {}).items():
            out[k] = set(idxs)
    return out


def _loaders_untouched() -> bool:
    from woof.core import kernels
    for loader in (kernels.load_module, kernels.load_module_int_defines, kernels.load_module_unflushed,
                   kernels.load_module_no_ftz, kernels.get_kernel, kernels.get_kernel_int_defines,
                   kernels.get_kernel_unflushed):
        info = getattr(loader, "cache_info", None)
        if callable(info) and info().currsize:
            return False
    return True


def attach(*, allow_unproven_arch: bool = False):
    """Attach the recorder to the engine's launch observer and seams (once per process).

    It must come before the first model step of the process: kernel handles an
    engine module fetched earlier and kept would not be watched, and their
    launches would have no derivative.  A process that has already loaded
    kernels is refused, and so is woof's WRF-exact mode (``GPUWM_WRF_EXACT=1``),
    by name, before anything runs.  A card whose architecture the derivative
    kernels were not measured on gets one log line (``woof.ad.regional.proven``)
    and runs; ``woof adjoint-test CASE`` is its check.  A later call returns the
    recorder already attached.

    Attaching enters WOOF-ArWen's door scope (``regional_speed.arwen_door_scope``), so the
    process runs the physics a plain forecast runs.  THE BREAKAGE THIS PREVENTS
    (3.0.16 cut, 15 Dec 2026): the PyTorch front and the Python API start in no
    ``woof`` command, so their process never had the mark; Thompson's closed limiter,
    on by default in every forecast, stayed off in them, they ran and differentiated
    WRF's limiter, and ``python -m woof.ad.torch.check`` failed G1 by 353,649 bytes.
    A ``WOOF_FAST_DEFAULTS`` already set is kept.
    """
    from woof import wrf_exact
    from woof.ad.kernels import WRF_EXACT_REFUSAL
    from woof.ad.regional.recorder import RefusedKernel
    if wrf_exact.ENABLED:
        raise RefusedKernel(WRF_EXACT_REFUSAL)
    if _SESSION["recorder"] is not None:
        return _SESSION["recorder"]
    from woof.ad.regional import proven
    proven.require([f for f in FAMILIES if f not in proven.SEPARATELY_PROVEN],
                   allow_unproven_arch=allow_unproven_arch)
    if not _loaders_untouched():
        raise RuntimeError("woof.ad.regional.attach() must run before the first model step in this "
                           "process: kernels are already loaded, and handles kept from before would not "
                           "be watched. Start a new process and attach first.")
    from woof import fp32
    from woof.core import regional_speed
    fp32.hold_binary64("the regional adjoint")    # its derivative kernels were checked against the binary64 text
    regional_speed.arwen_door_scope()    # no kernel is loaded yet: the whole process runs one arithmetic
    from woof.ad import observer
    from woof.core import ad_seams
    from woof.ad.regional import seams
    from woof.ad.regional.recorder import Recorder
    handlers, _jvp, out_indices = load_handlers()
    rec = Recorder(handlers, out_indices)
    seams.set_recorder(rec)
    observer.attach(rec)
    ad_seams.attach(seams.SeamDispatch())
    _SESSION["recorder"] = rec
    return rec


def detach():
    from woof.ad import observer
    from woof.core import ad_seams
    from woof.ad.regional import seams
    observer.detach()
    ad_seams.detach()
    seams.set_recorder(None)
    _SESSION["recorder"] = None


def attached():
    return _SESSION["recorder"]


# -- families proven for the configurations that use them ------------------------------------
#
# ``attach`` requires every family it loads to be proven on this card (``proven.require``),
# except the configuration-specific ones (``proven.SEPARATELY_PROVEN``: the large-eddy family),
# which only a configuration that runs them needs: an LES configuration is refused by name on an
# architecture ``PROVEN.json`` does not list for ``les``, and the regional suite is not.

def families_for(cfg) -> tuple[str, ...]:
    """The configuration-specific families a configuration rests on (the large-eddy family, or none)."""
    from woof.ad.regional import les
    return ("les",) if les.is_les(cfg) else ()


def require_proven_families(cfg, *, allow_unproven_arch: bool = False, families=None) -> str | None:
    """Note, once each, the configuration-specific families not measured on this card (or CUDA major).

    ``woof.ad.kernels.require_proven`` against ``proven.proven_on(family)``: one log
    line naming the measured architectures, then the run.  ``allow_unproven_arch`` is
    still accepted.  Returns this card's architecture, or None when no such family
    applies (no card is asked then).
    """
    from woof.ad.kernels import note_unmeasured_arch, require_proven
    from woof.ad.regional import proven
    arch = None
    for fam in (families_for(cfg) if families is None else families):
        what = ("the large-eddy (LES) configuration of the regional adjoint (family les)" if fam == "les"
                else f"the regional adjoint's {fam} derivative kernels (woof.ad.regional)")
        arch = require_proven(what, proven.proven_on(fam), allow_unproven_arch=allow_unproven_arch)
        # A kernel the record leaves out on this architecture carries the MEASURED reason (its own check
        # failed there, e.g. a dot test off by tens of roundings): that is a wrong gradient, so the
        # configurations that launch it stay refused, with the reason, unless asked for anyway.
        if fam == "les" and not allow_unproven_arch:
            from woof.ad.kernels import UnprovenArchitecture
            from woof.ad.regional import les
            left = proven.kernels_not_proven(fam, arch)
            used = [k for k in les.kernels_for(cfg) if k in left]
            if used:
                raise UnprovenArchitecture(
                    f"{what} with km_opt={int(getattr(cfg, 'km_opt', 0))} launches {', '.join(used)}, whose own "
                    f"check failed on {arch}: {left[used[0]]}. Configurations that do not launch it run there; "
                    f"pass --allow-unproven-arch (allow_unproven_arch=True) to run this one anyway.")
        # and the CUDA major its gates passed under on this architecture, as proven.require notes for every family
        majors = proven.proven_with(fam, arch)
        if majors is None or arch not in proven.proven_on(fam):
            continue  # an unmeasured architecture has had its one line
        major = proven.nvrtc_major()
        if major not in majors:
            note_unmeasured_arch(what, f"{arch} under CUDA {major}'s NVRTC",
                                 tuple(f"{arch} under CUDA {m}" for m in majors))
    return arch


class Adjoint:
    """The adjoint of ``steps`` engine steps from ``state`` (which the steps advance).

    A window in which radiation is called and its heating is then held across
    later steps runs like any other: the gradient is carried back through the
    held heating to the call that made it (docs/adjoint.md, "Held radiation").
    ``held_radiation`` is accepted as ``"allow"`` only, for scripts written
    before the refusal was removed.
    ``regularisation`` (a :class:`Regularisation`, default None = the exact
    derivative) sets the experimental derivative-only options of options.py;
    the recorded forward is the engine's own whatever it holds.

    Graupel (``qg``) is seeded and reported like every other field: the
    one-step graupel direction that read a steady 2 to 4 % off against finite
    differences of the float32 engine is the engine's rounding, not a term of
    the derivative (docs/adjoint.md, "Real map-projected domains").

    Held switches (experimental, opt-in; docs/adjoint.md, "Held switches"):
    ``pbl_top``, ``cloud_top_mixing``, ``limiters``, ``microphysics`` and
    ``radiation`` are each ``"exact"`` (the default) or ``"held"``.  A held
    switch holds that part of the scheme at its value along the recorded
    forward (``suite.HELD_SWITCHES`` says what each holds): the result is the
    exact adjoint of an approximate tangent-linear, not the derivative of the
    engine.  With every switch ``"exact"`` nothing changes.  With
    ``radiation="held"`` a window that holds radiation heating is not refused,
    since no derivative of radiation is taken.

    ``precision`` (``woof.ad.regional.precision``) is the arithmetic of the
    derivative: ``"f64"``, ``"f32"`` or ``"auto"`` (single on a card whose double
    rate is 1/16 of its single rate or less, double on any other).  None, the
    default, reads ``WOOF_AD_GRAD_PREC`` and then takes ``"auto"``
    (:func:`gradient_precision`).  The recorded forecast is the same bytes in
    each.  The gradients are returned as float64 arrays in each, and
    ``info["precision"]`` says which ran.

    ``checkpoints="host"`` keeps the checkpoint schedule's stored states
    (``slots``) in host memory the card reads directly, instead of on the card;
    the gradient is the same byte for byte.

    The large-eddy configuration (``km_opt`` 2 or 3; ``woof.ad.regional.les``,
    experimental): ``sgs_k``, ``eddy_viscosity``, ``filter6``, ``lowpass`` and
    ``damping`` are its stabilisers, each ``"exact"`` (off) by default and named
    in ``info["approximate"]`` when on; they compose with the held switches and
    ``regularisation``.  With Kessler (``mp_physics=1``) rain water is seeded and
    reported (``rain_water="allow"``, the default since 3.0.11) with one log line
    quoting what was measured (``les.RAIN_WATER_REASON``); ``"refuse"`` refuses it by
    name as seed and response.  ``tke`` and ``cloud_water`` are seeded and reported
    (``"allow"``, the default); ``"refuse"`` refuses that field as seed and
    leaves it out of the result (``info["refused_responses"]`` gives why).
    Its derivative kernels were proven on the architectures
    ``woof/ad/regional/PROVEN.json`` lists for the ``les`` family; on any
    other card it runs with one log line (``allow_unproven_arch`` is still accepted).
    """

    def __init__(self, state, cfg, *, held_radiation: str = "allow",
                 regularisation: "Regularisation | None" = None,
                 pbl_top: str = "exact", cloud_top_mixing: str = "exact", limiters: str = "exact",
                 microphysics: str = "exact", radiation: str = "exact", checkpoints: str = "card",
                 sgs_k="exact", eddy_viscosity="exact", filter6="exact", lowpass="exact", damping="exact",
                 tke: str = "allow", cloud_water: str = "allow", rain_water: str = "allow",
                 allow_unproven_arch: bool = False, precision: str | None = None):
        from woof.ad.regional import les
        self.precision = gradient_precision(precision)
        if held_radiation != "allow":
            raise ValueError(
                f"held_radiation={held_radiation!r}: the refusal of held-radiation windows was removed in 3.1 "
                "(storm32's php derivative read the same few per cent from the finite difference with radiation "
                "called every step as with its heating held; docs/adjoint.md, 'Held radiation'); "
                "every window runs, and the keyword takes only 'allow'")
        switches = {"pbl_top": pbl_top, "cloud_top_mixing": cloud_top_mixing, "limiters": limiters,
                    "microphysics": microphysics, "radiation": radiation}
        for name, val in switches.items():
            if val not in HELD:
                raise ValueError(f"{name} must be one of {HELD}, not {val!r}")
        if checkpoints not in CHECKPOINTS:
            raise ValueError(f"checkpoints must be one of {CHECKPOINTS}, not {checkpoints!r}")
        self.held = tuple(n for n in HELD_SWITCHES if switches[n] == "held")
        #: called in a window of three steps or more with the seconds the whole window takes at the pace so far: after the
        #: second step is recorded (its reverse taken to be as long, which is the least it is), and once a step's share of the
        #: tape is pulled back; with stored states, once the last step is recorded and pulled back
        self.on_pace = None
        self._recording_seconds = 0.0
        refuse_held_limiter_alone(self.held)
        self.checkpoints = checkpoints
        self._overrides = _held_handlers(self.held)
        self._held_prefixes = tuple(p for n in self.held for p in HELD_PREFIXES.get(n, ()))
        if tke not in les.TKE:
            raise ValueError(f"tke must be one of {les.TKE}, not {tke!r}")
        self.tke = tke
        if cloud_water not in les.CLOUD_WATER:
            raise ValueError(f"cloud_water must be one of {les.CLOUD_WATER}, not {cloud_water!r}")
        # only the large-eddy configuration with Thompson refuses cloud water
        self.cloud_water = cloud_water if (les.is_les(cfg) and int(getattr(cfg, "mp_physics", 0)) == 8) else "allow"
        if rain_water not in les.RAIN_WATER:
            raise ValueError(f"rain_water must be one of {les.RAIN_WATER}, not {rain_water!r}")
        # only the large-eddy configuration with Kessler refuses rain water
        self.rain_water = rain_water if (les.is_les(cfg) and int(getattr(cfg, "mp_physics", 0)) == 1) else "allow"
        self.stabilisers = les.Stabilisers.from_options(sgs_k=sgs_k, eddy_viscosity=eddy_viscosity,
                                                        filter6=filter6, lowpass=lowpass, damping=damping)
        if les.is_les(cfg):
            les.check_les_config(cfg)
        else:
            check_config(cfg)
        self.arch = require_proven_families(cfg, allow_unproven_arch=allow_unproven_arch)
        if self.precision == "f32":
            from woof.ad.regional import proven
            proven.require_single([f for f in FAMILIES if f not in proven.SEPARATELY_PROVEN] + list(families_for(cfg)))
        check_state(state)
        if self.stabilisers.lowpass > 0.0 and (getattr(cfg, "specified", False) or getattr(cfg, "nested", False)
                                               or getattr(cfg, "open_x", False) or getattr(cfg, "open_y", False)):
            raise RefusedOption("lowpass is a periodic spectral filter: on a domain with lateral boundaries it "
                                "would couple the domain's opposite edges; it is refused there")
        self.fields = state_fields(state)
        rec = attached()
        if rec is None:
            raise RuntimeError("call woof.ad.regional.attach() first, before the first model step")
        if regularisation is not None and not isinstance(regularisation, Regularisation):
            raise TypeError("regularisation must be a woof.ad.regional.Regularisation or None")
        self.state, self.cfg, self.rec = state, cfg, rec
        self.regularisation = regularisation or Regularisation()
        self.info = {}
        self._called: dict[int, bool] = {}

    def _step(self, state, k: int) -> None:
        """One engine step (window step ``k``), noting whether it called radiation."""
        from woof.core import dycore
        n0 = self.rec.radiation_launches
        dycore.step(state, self.cfg)
        if self.rec.active and self.stabilisers.step_filtered:
            self._record_step_filter(state)
        self._called[k] = self.rec.radiation_launches > n0

    def _arm(self, state):
        """Install this adjoint's handlers and held kernels on the recorder (undone by ``_disarm``).

        The table recorded with is the recorder's, with the held switches'
        handlers over it, and the large-eddy kernel stabilisers (``sgs_k``,
        ``eddy_viscosity``, ``filter6``) wrapping that: each composes with the
        others.  With every option off the recorder's own table is used.
        """
        rec = self.rec
        self._saved = (rec.handlers, rec.held_prefixes, rec.state_roots, rec.hold_radiation_calls)
        handlers = rec.handlers
        if self._overrides:
            handlers = {**handlers, **self._overrides}
        rec.handlers = self._stabilised(handlers)
        rec.held_prefixes = self._held_prefixes
        rec.state_roots = _state_roots(state) if self._held_prefixes else set()
        rec.hold_radiation_calls = "radiation" in self.held

    def _disarm(self):
        rec = self.rec
        rec.handlers, rec.held_prefixes, rec.state_roots, rec.hold_radiation_calls = self._saved
        rec.held_block = 0

    def _held_info(self) -> dict:
        if not self.held:
            return {}
        return {"held": {n: HELD_SWITCHES[n] for n in self.held},
                "held_launches": dict(self.rec.held_launches)}

    def _record_step_filter(self, state) -> None:
        """Record the step stabilisers (``lowpass``, ``damping``) on the cotangents of the step's end state.

        In the reverse sweep it runs before the step's own adjoint, on the
        cotangent the later steps (or the seed) left on each field.
        """
        import cupy as cp
        from woof.ad.regional import les
        rec, stab = self.rec, self.stabilisers
        ny, nx = state.p.shape[-2:]
        damp = math.exp(-float(self.cfg.dt) / stab.damping) if stab.damping > 0.0 else 1.0
        arrays = [a for a in (getattr(state, f, None) for f in les.STABILISER_FIELDS) if isinstance(a, cp.ndarray)]
        for a in arrays:
            rec.pin(a)

        def _bwd_step_filter():
            for a in arrays:
                g = rec.grad_view(a)
                if g is None:
                    continue
                v = les.apply_lowpass(g, stab.lowpass, ny=ny, nx=nx) if stab.lowpass > 0.0 else g
                if damp != 1.0:
                    v = v * damp
                g[...] = v
        rec.record_custom_op("les::step_filter", _bwd_step_filter)

    def _stabilised(self, handlers: dict) -> dict:
        """``handlers`` with the large-eddy kernel stabilisers wrapping a copy of it (itself when they are off)."""
        stab = self.stabilisers
        if not stab.kernel_wrapped:
            return handlers
        from woof.ad.regional.families.les import handlers as les_handlers
        bwd, _jvp = les_handlers.apply_options(handlers, {}, eddy_viscosity_scale=stab.eddy_viscosity,
                                               sgs_k_held=stab.sgs_k == "held", filter6_scale=stab.filter6)
        return bwd

    def _radiation_info(self) -> dict:
        called = [self._called[k] for k in sorted(self._called)]
        return {"radiation_called": called, "held_radiation_steps": held_radiation_steps(called)}

    # -- uncheckpointed: record the whole window ----------------------------------------------
    def _record(self, steps: int):
        import cupy as cp
        rec = self.rec
        rec.close()
        rec.kernel_counts = {}
        rec.register_state(self.state)
        rec.set_const_roots(_static_grid_roots(self.state))
        start = {f: get_field(self.state, f) for f in self.fields}
        self._called = {}
        rec.held_launches = {}
        self._arm(self.state)
        rec.active = True
        t_start = time.perf_counter()
        try:
            for k in range(int(steps)):
                timed = k == 1 and int(steps) > 2 and self.on_pace is not None
                if timed:                            # the second step: the first compiles and calls radiation
                    cp.cuda.Stream.null.synchronize()
                    t0 = time.perf_counter()
                self._step(self.state, k)
                if timed:
                    cp.cuda.Stream.null.synchronize()
                    self.on_pace(2.0 * int(steps) * (time.perf_counter() - t0))
        except RefusedOption:
            rec.active = False
            rec.close()
            raise
        finally:
            rec.active = False
            self._disarm()
        cp.cuda.Stream.null.synchronize()
        self._recording_seconds = time.perf_counter() - t_start
        rec.note_recorded()
        self.info = {"ops": rec.op_count, "kernels_seen": len(rec.kernel_counts),
                     "launches_seen": int(sum(rec.kernel_counts.values())), **self._radiation_info(),
                     **self._held_info()}
        return start

    def _refuse_checkpoint_memory(self, slots: int) -> None:
        """Refuse a checkpointed large-eddy window whose slots cannot fit, before it runs (``les.checkpoint_memory``)."""
        import cupy as cp
        from woof.ad.regional import les
        from woof.ad.regional.cases import _walk
        roots = {}

        def visit(path, arr):
            r = arr
            while isinstance(r.base, cp.ndarray):
                r = r.base
            roots[int(r.data.ptr)] = int(r.nbytes)
        _walk(self.state, "state", visit, set())
        on_card = self.checkpoints == "card" and os.environ.get("WOOF_AD_REGIONAL_SLOTS_ON_HOST", "1") == "0"
        dev = cp.cuda.Device()
        host = 0
        try:
            with open("/proc/meminfo", encoding="ascii") as fh:
                host = next(int(line.split()[1]) * 1024 for line in fh if line.startswith("MemAvailable"))
        except (OSError, StopIteration, ValueError):
            host = 0                     # no /proc/meminfo: the host check is skipped
        les.refuse_checkpoint_memory(int(self.cfg.nz) * int(self.cfg.ny) * int(self.cfg.nx), sum(roots.values()),
                                     slots, int(dev.attributes["MultiProcessorCount"]), on_card,
                                     int(dev.mem_info[1]), host or 2 ** 62)

    def gradient(self, steps: int, seeds: dict, *, slots: int | None = None) -> dict:
        """dJ/dx at the window start for J = sum over fields of <seeds[f], x_f(end)>.

        ``seeds`` maps prognostic field names to arrays (CuPy or NumPy) of the
        field's shape.  The state is advanced by ``steps`` steps.  ``slots``
        (an int) runs the checkpoint schedule with that many stored states.

        ``seeds`` may instead be a function: it is called with the state at the
        window's end and returns ``[(array, dJ/darray), ...]`` for any float
        arrays that state holds (``woof.ad.regional.measures``: the rain on the
        ground, the 2 m temperature, radar reflectivity).
        """
        from woof.ad.regional import les
        named = {} if callable(seeds) else seeds
        unknown = sorted(set(named) - set(self.fields))
        if unknown:
            raise ValueError(f"seeds name fields the adjoint does not report: {unknown}")
        les.refuse_les_seeds(named, tke=self.tke, cloud_water=self.cloud_water, rain_water=self.rain_water)
        if ("qr" in named and self.rain_water == "allow" and les.is_les(self.cfg)
                and int(getattr(self.cfg, "mp_physics", 0)) == 1):
            les.note_rain_water()
        if slots is not None and les.is_les(self.cfg):
            self._refuse_checkpoint_memory(int(slots))
        self.rec._reset_tape_counters()
        self.rec.close()                      # the registry is empty before its type is set
        self.rec.precision = self.precision
        self.rec.double_launches = {}
        self._unscale = 1.0
        with _options.use(self.regularisation), _precision.use(self.precision):
            if slots is not None:
                grads = self._gradient_checkpointed(int(steps), seeds, int(slots))
            else:
                grads = self._gradient_whole(int(steps), seeds)
        return self._responses(self._reported(grads, self._unscale))

    def _seed(self, state, seeds) -> None:
        """Put dJ/dx of the window's end state into the gradient buffers (``seeds``: a dict or a function)."""
        import cupy as cp
        pairs = seeds(state) if callable(seeds) else [(get_field(state, f), w) for f, w in seeds.items()]
        words, self._unscale = self._scaled_seeds([w for _, w in pairs])
        for (arr, _), w in zip(pairs, words):
            self.rec.add_grad(arr, cp.asarray(w, dtype=self.rec.grad_dtype))

    def _scaled_seeds(self, seeds: list) -> tuple[list, float]:
        """In single precision: the seeds times the power of two that brings their largest word to [1, 2),
        and the factor that undoes it (in double precision: the seeds themselves, and 1).

        THE BREAKAGE THIS PREVENTS: a measure over a 3 km domain has weights near 1e-7, and its gradient with
        respect to a number concentration is twelve orders smaller again: the products inside the radiation and
        microphysics adjoints then fell under 1.2e-38, where single precision has no normal numbers, and came out
        zero.  The adjoint is linear in its seed and a power of two is exact, so nothing is rounded.
        """
        if self.precision != "f32":
            return seeds, 1.0
        import cupy as cp
        big = 0.0
        for w in seeds:
            if getattr(w, "size", 0):
                big = max(big, float(abs(w).max()))
        if not (big > 0.0 and math.isfinite(big)):
            return seeds, 1.0
        exponent = math.frexp(big)[1] - 1
        scale = math.ldexp(1.0, -exponent)
        return [cp.asarray(w, dtype=cp.float64) * scale for w in seeds], math.ldexp(1.0, exponent)

    def _reported(self, grads: dict, unscale: float) -> dict:
        """The gradients as float64 arrays in the seeds' own units, with ``info`` naming the precision that ran."""
        import cupy as cp
        self.info["precision"] = self.precision
        if self.precision != "f32":
            return grads
        if self.rec.double_launches:
            self.info["double_launches"] = dict(self.rec.double_launches)
        return {f: g.astype(cp.float64) * unscale for f, g in grads.items()}

    def _gradient_whole(self, steps: int, seeds: dict) -> dict:
        start = self._record(steps)
        rec = self.rec
        self._seed(self.state, seeds)
        rec.reverse(self._pace_mark(steps))
        out = {f: rec.grad_view(start[f]).copy() for f in self.fields}
        rec.close()
        self.info.update(rec.tape_info())
        return out

    def _pace_mark(self, steps: int):
        """Where :meth:`Recorder.reverse` tells ``on_pace``: once a step's share of the recorded operations is pulled back."""
        if steps <= 2 or self.on_pace is None:
            return None
        import cupy as cp
        cp.cuda.Stream.null.synchronize()
        whole, share, t0 = self.rec.op_count, max(1, self.rec.op_count // steps), time.perf_counter()

        def pulled():
            cp.cuda.Stream.null.synchronize()
            self.on_pace(self._recording_seconds + whole / share * (time.perf_counter() - t0))
        return share, pulled

    def _responses(self, grads: dict) -> dict:
        """The gradients reported, and ``info`` naming what is approximate or refused.

        Only the large-eddy configuration leaves a field out (``les.les_responses``:
        the TKE carrier, and cloud water with Thompson, unless allowed); on every
        other configuration the gradients are returned as computed.
        """
        from woof.ad.regional import les
        approx = self.stabilisers.approximate()
        if approx:
            self.info["approximate"] = approx
        refused = les.les_responses(grads, tke=self.tke, cloud_water=self.cloud_water, rain_water=self.rain_water)
        if refused:
            self.info["refused_responses"] = refused
        if self.arch is not None:
            self.info["card_arch"] = self.arch
        return grads

    # -- checkpointed: one step recorded at a time ----------------------------------------------
    def _gradient_checkpointed(self, steps: int, seeds: dict, slots: int) -> dict:
        import gc
        import cupy as cp
        from woof.ad import revolve

        rec = self.rec
        self._called = {}
        stored_slots: dict[int, StateCheckpointSlot] = {}
        stored_fallback: dict[int, object] = {}
        carry_dev: dict[str, cp.ndarray] = {}
        carry_host_slab = None
        carry_host_meta: list[tuple[str, int, int, int]] = []
        carry_on_host = False
        stage_dev: list = [None]
        result: dict[str, cp.ndarray] = {}
        holder = [self.state]
        end = []        # the state at the window's end: itself (one step) or a slot restored into the state at the end
        counts = {"advances": 0, "reversals": 0, "stores": 0}

        host = self.checkpoints == "host"
        # stored states wait in page-locked host memory (with card checkpoints too, unless
        # WOOF_AD_REGIONAL_SLOTS_ON_HOST=0): a slot is read back only when the schedule restarts from it
        slots_on_host = host or os.environ.get("WOOF_AD_REGIONAL_SLOTS_ON_HOST", "1") != "0"
        rec.held_launches = {}

        def save(slot, step):
            sl = stored_slots.get(slot)
            if sl is None:
                sl = StateCheckpointSlot(host=slots_on_host)
                stored_slots[slot] = sl
            sl.save(holder[0])
            stored_fallback.pop(slot, None)
            counts["stores"] += 1

        def load(slot, step):
            fb = stored_fallback.get(slot)
            if fb is not None:
                holder[0] = None
                gc.collect()
                holder[0] = snapshot(fb)
                return
            sl = stored_slots[slot]
            if not sl.restore_into(holder[0]):
                raise RuntimeError(f"checkpointed adjoint: in-place restore failed for slot {slot} at step {step}")

        def advance(step):
            if end and holder[0] is end[0]:
                holder[0] = snapshot(holder[0])
            self._step(holder[0], step)
            counts["advances"] += 1

        def reverse(step):
            nonlocal carry_host_slab, carry_on_host
            st = holder[0]
            timed = step == steps - 1 and steps > 2 and self.on_pace is not None
            if timed:
                cp.cuda.Stream.null.synchronize()
                t0 = time.perf_counter()
            rec.close()
            rec.register_state(st)
            rec.set_const_roots(_static_grid_roots(st))
            before = _roots_by_path(st)
            start_fields = {f: get_field(st, f) for f in self.fields}
            self._arm(st)
            rec.active = True
            try:
                self._step(st, step)
            except RefusedOption:
                rec.active = False
                rec.close()
                raise
            finally:
                rec.active = False
                self._disarm()
            rec.note_recorded()
            if step == steps - 1:
                if steps > 1:
                    # later restores are in place, into this same state: the end state waits in a host slot
                    end_slot = StateCheckpointSlot(host=True)
                    end_slot.save(st)
                    end.append(end_slot)
                else:
                    end.append(st)
                self._seed(st, seeds)
            else:
                after = _roots_by_path(st)
                if carry_on_host:
                    base_ptr = carry_host_slab.ptr
                    stream_ptr = int(cp.cuda.get_current_stream().ptr)
                    for path, off, sz, nb in carry_host_meta:
                        root = after.get(path)
                        if root is None or root.size != sz:
                            raise RuntimeError(f"checkpointed adjoint: state array {path} is not carried "
                                               "the same way across a step")
                        buf = stage_dev[0]
                        if buf is None or buf.size < sz:
                            buf = cp.empty(sz, dtype=rec.grad_dtype)
                            stage_dev[0] = buf
                        cp.cuda.runtime.memcpyAsync(
                            int(buf.data.ptr), base_ptr + off, nb,
                            cp.cuda.runtime.memcpyHostToDevice, stream_ptr,
                        )
                        rec.grad_view(root).reshape(-1)[...] += buf[:sz]
                    carry_host_meta.clear()
                else:
                    for path, g in carry_dev.items():
                        root = after.get(path)
                        if root is None or root.size != g.size:
                            raise RuntimeError(f"checkpointed adjoint: state array {path} is not carried "
                                               "the same way across a step")
                        # the buffer itself is handed over when this step's root holds no gradient yet
                        if not rec.adopt_grad(root, g):
                            rec.grad_view(root).reshape(-1)[...] += g.reshape(-1)
                    carry_dev.clear()
            rec.reverse()
            if timed:
                cp.cuda.Stream.null.synchronize()
                self.on_pace(steps * (time.perf_counter() - t0))
            if step > 0:
                active = []
                total = 0
                for path, root in before.items():
                    g = rec.grad_flat(root)          # a root that holds no gradient holds zero
                    if g is None or g.nbytes == 0:
                        continue
                    nb = int(g.nbytes)
                    active.append((path, g, int(g.size), nb))
                    total += ((nb + 63) // 64) * 64
                use_host_carry = False
                if host and total > 0:
                    free_mem, _ = cp.cuda.runtime.memGetInfo()
                    pool_free = cp.get_default_memory_pool().free_bytes()
                    if (free_mem + pool_free) < (total * 3 + (2 << 30)):
                        use_host_carry = True
                if use_host_carry:
                    carry_dev.clear()
                    carry_host_meta.clear()
                    if carry_host_slab is None:
                        carry_host_slab = borrow_pinned_slab()
                    base_ptr = carry_host_slab.ensure(total)
                    stream_ptr = int(cp.cuda.get_current_stream().ptr)
                    off = 0
                    for path, g, sz, nb in active:
                        cp.cuda.runtime.memcpyAsync(
                            base_ptr + off, int(g.data.ptr), nb,
                            cp.cuda.runtime.memcpyDeviceToHost, stream_ptr,
                        )
                        carry_host_meta.append((path, off, sz, nb))
                        off += ((nb + 63) // 64) * 64
                    cp.cuda.Stream.null.synchronize()
                    carry_on_host = True
                else:
                    carry_host_meta.clear()
                    carry_dev.clear()
                    for path, g, _sz, _nb in active:
                        carry_dev[path] = g
                    carry_on_host = False
            if step == 0:
                for f in self.fields:
                    result[f] = rec.grad_view(start_fields[f]).copy()
            rec.close()
            counts["reversals"] += 1

        try:
            actions = revolve.schedule(steps, slots)
            revolve.run_schedule(actions, save=save, load=load, advance=advance, reverse=reverse)
            if end and isinstance(end[0], StateCheckpointSlot):
                if not end[0].restore_into(holder[0]):
                    raise RuntimeError("checkpointed adjoint: in-place restore of the window's end state failed")
                end[0] = holder[0]
        finally:
            for sl in stored_slots.values():
                sl.release()
            stored_slots.clear()
            for e_ in end:
                if isinstance(e_, StateCheckpointSlot):
                    e_.release()
            return_pinned_slab(carry_host_slab)
            carry_dev.clear()
            stage_dev[0] = None
        self.state = end[0] if end else holder[0]
        self.info = {"checkpoint_slots": slots, "checkpoints": self.checkpoints, **counts,
                     "forward_steps_optimal": revolve.optimal_advances(steps, slots), **self._radiation_info(),
                     **self._held_info(), **rec.tape_info()}
        return result

_STATIC_GRID_ATTRS = (
    "msft", "msfu", "msfv", "msfv_inv",
    "c1f", "c2f", "c3f", "c4f", "c1h", "c2h", "c3h", "c4h",
    "dc3f", "dc4f", "znw", "znu", "dnw", "rdnw", "dn", "rdn",
    "fnm", "fnp", "phb", "pb", "alb", "thb", "dphb_resid",
    "mub2d", "ht", "f", "e", "sina", "cosa",
)


def _static_grid_roots(state) -> set[int]:
    """Device addresses of immutable grid/metric/base-state arrays on ``state``."""
    import cupy as cp
    from woof.ad.regional.recorder import _root_array
    prog = _state_roots(state)
    out = set()
    for name in _STATIC_GRID_ATTRS:
        a = getattr(state, name, None)
        if isinstance(a, cp.ndarray):
            ptr = int(_root_array(a).data.ptr)
            if ptr not in prog:
                out.add(ptr)
    return out


def _state_roots(state) -> set[int]:
    """Device addresses of the root buffers of the model-state fields this state holds (``state_fields``)."""
    from woof.ad.regional.recorder import _root_array
    out = set()
    for f in state_fields(state):
        a = get_field(state, f)
        if a is not None:
            out.add(int(_root_array(a).data.ptr))
    return out


def _held_handlers(held: tuple[str, ...]) -> dict:
    """The adjoint handlers that replace the exact ones for the held switches in ``held``."""
    out = {}
    if "pbl_top" in held or "cloud_top_mixing" in held:
        from woof.ad.regional.families.pbl_sfclay_noah.handlers import held_handlers
        out.update(held_handlers(held)[0])
    if "limiters" in held:
        from woof.ad.regional.families.acoustic_adv.pd_advection_ad import held_handlers
        out.update(held_handlers()[0])
    return out


def held_jvp_handlers(held: tuple[str, ...]) -> dict:
    """The tangent-linear handlers matching ``_held_handlers`` (for the per-kernel dot test)."""
    out = {}
    if "pbl_top" in held or "cloud_top_mixing" in held:
        from woof.ad.regional.families.pbl_sfclay_noah.handlers import held_handlers
        out.update(held_handlers(held)[1])
    if "limiters" in held:
        from woof.ad.regional.families.acoustic_adv.pd_advection_ad import held_handlers
        out.update({k: (lambda _meta, pa, ti, _f=fn: _f(pa, ti)) for k, fn in held_handlers()[1].items()})
    return out


# --- Names of 3.0.19, kept for programs that import them ---
from woof.ad.regional.suite import HELD_RADIATION, note_held_radiation, refuse_held_radiation  # noqa: E402,F401
