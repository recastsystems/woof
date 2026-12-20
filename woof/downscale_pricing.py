"""One price and one ``[tiles]`` decision for a standalone offline child.

``woof downscale`` reviews a child before it runs and the child runner
integrates it.  Both used to answer the memory question on their own:
the plan review priced the configured envelope with the itemized
estimator and said ``fits: true``; the runner, minutes later and after it
had already filled the card with the interpolated initial state, the
boundary tables and the physics driver, asked the tile planner with no
estimate and no machine.  The planner then measured the card the process
had just spent on, charged the whole rung's fixed cost against what was
left and refused a child the review had admitted.  Measured on a 10 GiB
card: 7.32 GiB free at review, ``fits true`` at 2.90 GiB of envelope, then
"no tile fits in 3.49 GiB of VRAM" after preprocessing.

This module is the one function both doors call.  Given the child
RunConfig, its ``[tiles]`` options and a planning machine captured before
any device allocation, it builds the experiment, prices it once, stamps
the resident-admission context onto the options the way
:class:`woof.experiment.ExperimentConfig` does for its own tree, and asks
:func:`woof.core.streaming.decide` with that machine and that estimate.
The review writes the answer into the plan; the runner hands the same
answer to ``make_stepper``.  A refusal, when the card is genuinely too
small, is raised here with the measured figure and the way out, before
anything is interpolated or allocated on the device.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone

from woof.core import streaming
from woof.core.preflight import ExperimentMemoryEstimate

#: The memory model is start-time independent; the experiment wrapper needs
#: A datetime and the child's real clock comes from the parent frames.
PRICING_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)

#: The basis a plan or a receipt names for the card the decision was taken
#: on: a card this process measured, or a capacity somebody declared.
MEASURED_BASIS = "measured-local"
DECLARED_BASIS = "declared"

#: Stable phrase in ``woof downscale --help`` that says the streamed
#: child's tile price counts the whole-domain snapshot it keeps on the card.
#: A runner that used to shrink ``[tiles] vram_budget_bytes`` because the
#: price missed it looks for this phrase; keep it stable.
CHILD_SNAPSHOT_HELP_PHRASE = "priced with the whole-domain snapshot"

#: Stable phrase in ``woof downscale --help`` that says a host-store
#: streamed child gives the card back to its tile buffers once its store is
#: filled. A runner may look for it.
CHILD_STREAM_HELP_PHRASE = "frees the whole-domain snapshot before its tiles"

#: The estimator categories, at the WHOLE child grid, that the snapshot
#: holds on the card: see :func:`resident_snapshot_bytes`.
SNAPSHOT_CATEGORIES = ("state", "physics", "lbc", "nest", "diagnostic")

#: Scratch items the snapshot's physics driver allocates when it is built
#: (a microphysics scheme's own driver state), matched by name suffix.
SNAPSHOT_SCRATCH_SUFFIXES = ("_driver_state",)

#: Measured over the itemization.  2026-12-10, RTX 5070 Ti,
#: 735x696x49 child (NSSL 2-moment, Shin-Hong, Noah, RTE+RRTMGP): the
#: snapshot reachable from the stepper held 12,260,538,880 B of device
#: arrays; the itemized categories above came to 11,739 MB.  The rest is
#: the NSSL binding's arrays beyond its priced driver state (+0.31 GB) and
#: the boundary tables at the run's own interval count (+0.13 GB).
SNAPSHOT_RESIDUAL = 1.05


def resident_snapshot_bytes(exp, estimate) -> int:
    """Whole-grid bytes at initialization before copying into the tile store.

    The estimate includes the physics driver, retained boundary intervals
    and diagnostic arrays. The host store releases these before stepping.
    """
    from woof.core import preflight as pf

    if estimate is None:
        return 0
    dc = exp.domains[0]
    domain = pf.estimate_domain(
        dc, spec_bdy_width=exp.spec_bdy_width,
        n_lbc_intervals=int(getattr(estimate, "retained_forcing_intervals", 0) or 0),
        p_top=exp.vertical.p_top, column_chunk=exp.column_chunk)
    itemized = sum(item.nbytes for item in domain.items
                   if item.category in SNAPSHOT_CATEGORIES
                   or (item.category == "scratch"
                       and str(getattr(item, "name", "")).endswith(
                           SNAPSHOT_SCRATCH_SUFFIXES)))
    return int(itemized * SNAPSHOT_RESIDUAL)


@dataclass(frozen=True)
class ChildPricing:
    """The estimate, the decision and the budget it was judged on."""

    #: The decision ``make_stepper`` runs with; ``None`` only when the
    #: options needed a card and none could be planned against.
    decision: streaming.StreamingDecision | None
    #: The itemized estimate, ``None`` when the estimator refused this
    #: configuration (``pricing_error`` then says why).
    estimate: object | None
    #: The ``[tiles]`` options the decision was taken on, with the
    #: resident-admission context stamped so a later ``decide`` on them
    #: answers from the same envelope.
    options: streaming.StreamingOptions
    #: What the decision charged the envelope against, in bytes.
    budget_bytes: int | None
    #: The card figure the machine carried, and where it came from.
    machine_free_bytes: int | None
    machine_name: str | None
    basis: str
    pricing_error: str | None = None

    @property
    def peak_envelope_bytes(self) -> int | None:
        if self.estimate is None:
            return None
        return int(self.estimate.peak_envelope_bytes)

    @property
    def mode(self) -> str | None:
        if self.decision is None:
            return None
        return "streamed" if self.decision.stream else "resident"

    @property
    def admission_budget_bytes(self) -> int | None:
        """The whole-process budget the resident question was judged on.

        ``decide`` records it on the decision whenever the options went
        through the resident admission (mode ``auto`` with a card).  A
        streamed decision's own ``budget_bytes`` is the tile planner's,
        which reserves the radiation transient separately, so the plan's
        ``memory`` block asks for THIS one: ``fits`` is then answered on
        the same budget the mode was decided on, and the two blocks
        cannot disagree about one child.  ``None`` when no admission
        was taken (tiles off, a pinned tiling, no card).
        """
        if self.decision is None:
            return None
        detail = getattr(self.decision, "detail", None) or {}
        admission = detail.get("resident_admission")
        if admission is None:
            return None
        return int(admission["budget_bytes"])

    def plan_entry(self) -> dict:
        """The ``streaming`` block of the plan document and the receipt."""
        decision = self.decision
        if decision is None:
            why = ("[tiles] needs a card to plan against and this review "
                   "holds none; the run decides on the card it starts on"
                   if self.pricing_error is None else
                   f"not decided: {self.pricing_error}")
        else:
            why = decision.reason
        entry = {
            "mode": self.mode,
            "why": why,
            "basis": self.basis,
            "budget_bytes": self.budget_bytes,
            "peak_envelope_bytes": self.peak_envelope_bytes,
            "machine_free_bytes": self.machine_free_bytes,
            "machine": self.machine_name,
            "tile": None,
        }
        if decision is not None and decision.stream:
            entry["resident_snapshot_bytes"] = self.options.resident_snapshot_bytes
            entry["streamed_peak_bytes"] = decision.resident_bytes
            entry["tile"] = {
                "nx": decision.tile_nx, "ny": decision.tile_ny,
                "nbuffers": decision.nbuffers, "halo": decision.halo,
                "store": decision.store, "write_mode": decision.write_mode,
            }
        if self.pricing_error is not None:
            entry["pricing_error"] = self.pricing_error
        return entry


def needs_machine(options: streaming.StreamingOptions | None) -> bool:
    """Whether ``decide`` will consult a card for these options.

    Off asks nothing; a pinned tiling IS the decision.  Only ``auto`` and
    an unpinned ``on`` need the planner, and the planner needs a card.
    """
    options = streaming.OFF if options is None else options
    return bool(options.enabled and options.tile_nx is None)


@dataclass(frozen=True)
class ColdCard:
    """The card a run is priced and decided on, read before any allocation.

    ``machine`` is the planning machine :func:`price_child` judges
    ``[tiles]`` on and records in the plan entry; ``profile`` is the device
    profile the estimate is priced on, which is the machine's own whenever
    there is a machine.
    """

    machine: object | None
    profile: object | None


def cold_card(options: streaming.StreamingOptions | None, *, cfg=None) -> ColdCard:
    """Read the card NOW, before this process allocates anything on it,
    whatever ``[tiles]`` says.

    The runner calls this before ``interpolate_parent_initial_state``.
    ``Machine.detect`` reads free VRAM and the device profile through
    CuPy, which stands the CUDA context up; that is the same cost the
    prepared route pays in ``streaming.cold_planning_machine``, it is the
    last thing this process does on the card before the decision, and a
    run integrates on that card a moment later anyway.

    READ ON EVERY SETTING, NOT ONLY WHEN THE PLANNER NEEDS IT.  The card is
    not only what ``[tiles]`` is decided on, it is what the child is
    PRICED on: the estimator's context and kernel-local terms come from
    the device profile.  This used to return no machine when ``[tiles]``
    was off or pinned, so the runner priced the child on the 170-SM
    reference profile while the review priced the same child on the
    measured card.  Measured on a 552x552x49 child on a 15.47 GiB RTX 5070
    Ti: the run's report said 17,033,346,128 B, more than the card it then
    ran on, the review and a ``--tiles=auto`` run said 14,922,267,728 B,
    and the pool peaked at 12,428,445,696 B.

    A host RAM figure that cannot be read refuses only the options that
    decide on it (``auto`` and an unpinned ``on``).  Off and a pinned
    tiling never consult the host, so there the machine is left out and
    the price is still taken on this card's own profile.
    """
    options = streaming.OFF if options is None else options
    from tilestream.autoplan import CannotPlan, Machine

    try:
        machine = Machine.detect(host_bytes=options.host_budget_bytes)
    except CannotPlan as error:
        if error.resource != "host" or needs_machine(options):
            raise
        from woof.core.preflight import live_device_local_memory_profile
        return ColdCard(machine=None,
                        profile=live_device_local_memory_profile())
    profile = getattr(machine, "device_profile", None)
    # The live tile probe reads device properties alone. Match the compiler
    # probe used by the review before selecting a measured kernel frame.
    if (cfg is not None and cfg.mp_physics == 18 and profile is not None
            and profile.backend == "cuda" and profile.compile_platform is None):
        from woof.core.preflight import read_compile_platform

        profile = replace(profile, compile_platform=read_compile_platform())
        machine = replace(machine, device_profile=profile)
    return ColdCard(machine=machine, profile=profile)


def declared_machine(*, free_bytes: int | None, name: str,
                     device_profile=None):
    """A planning machine from a figure ALREADY READ, for the review.

    ``free_bytes`` is what the review knows the card presents: the sizing
    probe's measurement under ``--auto-vram``, or the free figure a
    declared capacity is assumed to present.  Built through
    :func:`woof.core.streaming.planner_machine` so the host budget comes
    from the same reader the run uses.  ``None`` when there is no card
    figure or the host RAM cannot be read.

    ONE MACHINE, BUILT ONCE.  The profile goes in through the constructor
    the shared builder already takes rather than being replaced onto a
    bare machine afterwards: a second object means a second thing to keep
    in step, and the field being replaced is the one
    :func:`woof.core.preflight.admission_estimate` prices the whole
    admission from.
    """
    if free_bytes is None:
        return None
    return streaming.planner_machine(vram_bytes=int(free_bytes), name=name,
                                     device_profile=device_profile)


def declared_card(card: ColdCard, vram_gib: float | None
                  ) -> tuple[ColdCard, str]:
    """The cold card bounded by a capacity the door was told, and its basis.

    ``woof downscale --vram-gib N`` (or ``--card``) declares the card the
    child is for.  The review prices and decides ``[tiles]`` on what such a
    card presents (:func:`woof.domain_wizard.card_assumed_free_gib`); the
    runner used to read the whole card in front of it instead, so a
    735x696x49 child declared at 16 GiB on an exclusive 48 GB L40S planned
    against a 43,482,674,626 B budget.  With a declaration the runner
    judges on the SAME figure the review did, bounded by the card itself
    when that is smaller: the plan, the admission and the refusal all name
    the declared budget.

    ``vram_gib`` ``None`` (nothing declared, or ``--auto-vram``) returns the
    card untouched with the measured basis, so a run that declares nothing
    is decided exactly as before.  A card that could not be read stays
    unread: there is no machine to bound.
    """
    if vram_gib is None or card.machine is None:
        return card, MEASURED_BASIS
    from woof.core.preflight import GIB
    from woof.domain_wizard import card_assumed_free_gib

    declared = int(card_assumed_free_gib(float(vram_gib)) * GIB)
    machine = card.machine
    if int(machine.vram_bytes) <= declared:
        # The card in front of the run is the tighter figure: it binds,
        # and the measured sentence is the true one.
        return card, MEASURED_BASIS
    bounded = replace(
        machine, vram_bytes=declared,
        name=f"declared {float(vram_gib):g} GiB card on {machine.name}")
    return ColdCard(machine=bounded, profile=card.profile), DECLARED_BASIS


# CUDA localSizeBytes on sm_89, NVRTC 13.2.51. The two-moment driver
# launches nssl2_sediment_all_parallel_64, never the 256-level entries
# (15,504 B) bundled with it. SW adds at most one above-model layer.
# Measured the paired solvers at every depth through 128. LW stays at
# or below 2,176 B. Use the SW maximum through 50 or 65 layers.
def _child_frames(nz):
    return {"nssl2": 112, "nssl2_driver_support": 112,
            "rrtmgp_rte": 2640 if nz <= 49 else 3408}


@dataclass(frozen=True, kw_only=True)
class _ResidentChildEstimate(ExperimentMemoryEstimate):
    """Resident pool with sequential radiation and Shin-Hong calls."""

    radiation_bytes: int
    pbl_bytes: int

    @property
    def alloc_estimate_bytes(self) -> int:
        from woof.core import preflight

        # The pool can keep BOTH blocks after the calls. Charge their sum
        # even when that is larger than the live phase plus either margin.
        # The retained block already supplies that much allocator slack.
        held = self.subtotal_bytes + self.column_workspace_bytes
        live = held - min(self.radiation_bytes, self.pbl_bytes)
        return max(held, live + preflight.ENVELOPE_UNMODELLED_BYTES,
                   preflight.forecast_pool_estimate_bytes(
                       live, held_exact_bytes=self.held_exact_bytes,
                       headroom=self.headroom))

    @property
    def peak_envelope_bytes(self) -> int:
        return self.alloc_estimate_bytes + self.non_pool_device_bytes

    @property
    def envelope_basis(self) -> str:
        return ("Offline child, shallow two-moment sedimentation and paired "
                "radiation on sm_89. Pool includes both retained workspaces "
                "and covers the larger live phase with allocator reserve.")

    def peak_envelope_terms(self) -> str:
        return (f"pool {self.alloc_estimate_bytes} + CUDA context and local "
                f"memory {self.non_pool_device_bytes} = {self.peak_envelope_bytes} bytes")


def estimate_child(exp, **kwargs):
    """Use the measured launch set only on its matching offline child path."""
    from woof.core import preflight as pf

    estimate = pf.estimate_experiment(exp, **kwargs)
    cfg = exp.domains[0].run
    profile = getattr(estimate, "local_memory_profile", None)
    if (cfg.mp_physics != 18 or cfg.nz > 64 or not cfg.moist
            or not cfg.specified or cfg.nested or cfg.cu_physics
            or cfg.bl_pbl_physics != 11 or cfg.shinhong_version != "wrf_480"
            or cfg.sf_surface_physics != 2 or cfg.sf_sfclay_physics != 1
            or cfg.sf_urban_physics or cfg.chem_sets or not cfg.icloud
            or pf.radiation_scheme_ids(cfg) != (4, 4)
            or profile is None or profile.backend != "cuda"
            or profile.compile_platform != ("89", "13.2.51")
            or estimate.envelope_family != "linux" or estimate.uses_legacy_radiation
            or estimate.hydro_memory or estimate.retained_forcing_intervals != 1):
        return estimate

    from woof.core import nssl2_contract, nssl2_shape, regional_speed, rrtmg_fast
    if (regional_speed._mode_now() != "fast" or rrtmg_fast.enabled(rrtmgp=True)
            or cfg.nssl_cccn != 0.5e9
            or nssl2_contract.resolve_nssl2_mode_for_config(cfg) != nssl2_contract.DEFAULT_MODE
            or nssl2_shape.resolved_shapes(cfg.nssl_alphah, cfg.nssl_alphahl,
                                          cfg.nssl_icdx, cfg.nssl_icdxhl)
            != nssl2_shape.DEFAULT_SHAPES):
        return estimate

    # A child streams one complete interval, including w and every
    # transported scalar. The root inventory normally carries only qv.
    domain, = estimate.domains
    dims = (pf._kind_dims(k, cfg.nz, cfg.ny, cfg.nx) for k in pf.nest_field_kinds(cfg))
    words = sum(4 * cfg.spec_bdy_width * levels * (ny + nx)
                for levels, ny, nx in dims)
    items = tuple(replace(item, shape=(max(words, item.shape[0]),))
                  if item.name == "lbc_forcing_tables" else item for item in domain.items)
    frames = pf.kernel_local_frame_bytes(exp, profile=profile)
    active = _child_frames(cfg.nz)
    widest = max(active.get(module, size) for module, size in frames.items())
    radiation = estimate.workspace_bytes + sum(
        i.nbytes for i in items if i.category == "transient" and i.name.startswith("columns/"))
    pbl = pf.shinhong_column_workspace_bytes(exp, profile=profile) + sum(
        i.nbytes for i in items if i.category == "transient" and i.name.startswith("shinhong_output/"))
    adjusted = replace(
        estimate, domains=(replace(domain, items=items),),
        non_pool_device_bytes=profile.cuda_context_bytes + profile.reservation_bytes(widest))
    return _ResidentChildEstimate(
        **vars(adjusted), radiation_bytes=radiation, pbl_bytes=pbl)


def price_child(cfg, options: streaming.StreamingOptions | None, *,
                machine, basis: str, vram_gib: float | None = None,
                profile=None, forcing_intervals: int | None = None,
                start_time: datetime | None = None,
                _search_smaller: bool = True) -> ChildPricing:
    """Price one standalone child and decide its ``[tiles]`` mode, once.

    ``machine`` is the planning machine both doors judge on: the
    :func:`cold_card` read in the runner, on every ``[tiles]`` setting,
    a :func:`declared_machine` in the review.  ``vram_gib`` and
    ``profile`` reach the estimator exactly as the fitted sizing route
    hands them: the measured card's own profile when the door measured
    one, the declared capacity otherwise, so a Noah-MP child is priced
    from the card's own reading when there is one.

    Raises :class:`tilestream.autoplan.CannotPlan` when the card is too
    small for the child even streamed, with the measured figure and the
    way out appended, so the sentence a reviewer reads at plan time is the
    sentence the runner would have raised before preprocessing.
    """
    from woof.experiment import experiment_from_run_config
    from tilestream import autoplan

    options = streaming.OFF if options is None else options
    if profile is None:
        profile = getattr(machine, "device_profile", None)
    exp = experiment_from_run_config(
        cfg, PRICING_EPOCH if start_time is None else start_time)
    estimate = None
    pricing_error = None
    try:
        estimate = estimate_child(
            exp, forcing_intervals=forcing_intervals, vram_gib=vram_gib,
            profile=profile)
    except Exception as error:  # noqa: BLE001 - a price is not a gate
        pricing_error = f"{type(error).__name__}: {error}"
    if (options.enabled and machine is not None and basis == DECLARED_BASIS
            and options.tile_nx is not None):
        # Pinned windows skip the automatic search. Check their build and
        # step costs against the review's card before allocating either.
        options = streaming.with_vram_budget(options, int(machine.vram_bytes))
    if estimate is None and options.enabled and options.vram_budget_bytes is not None:
        raise autoplan.CannotPlan(
            f"Cannot price this child against {options.vram_budget_bytes} bytes: "
            f"{pricing_error}", "vram", {"budget_bytes": options.vram_budget_bytes})
    if estimate is not None and options.enabled:
        # With a host store, filling it and stepping the buffers have
        # separate peaks. Other stores retain the original device state.
        options = replace(options, resident_snapshot_bytes=int(
            resident_snapshot_bytes(exp, estimate)),
            snapshot_released=(str(options.store) == "host"))
        # The same stamp ExperimentConfig puts on its own tree: the
        # configured, tiles-free experiment, so ``decide``'s admission path
        # answers resident when the configured envelope fits the budget
        # instead of falling through to the tile table.
        options = replace(
            options,
            resident_context=streaming.ResidentAdmissionContext(exp))
    free_bytes = (None if machine is None
                  else int(getattr(machine, "vram_bytes")))
    name = None if machine is None else str(getattr(machine, "name", ""))
    if needs_machine(options) and machine is None:
        return ChildPricing(
            decision=None, estimate=estimate, options=options,
            budget_bytes=None, machine_free_bytes=None, machine_name=None,
            basis=basis, pricing_error=pricing_error)
    try:
        decision = streaming.decide(
            cfg, options, machine=machine, resident_estimate=estimate)
    except autoplan.CannotPlan as error:
        if machine is None or error.resource != "vram":
            # A geometry refusal (the domain is too SMALL to tile) already
            # names its own way out; the card sentence belongs to a card
            # that is too small, and only there.
            raise
        gib = 1024 ** 3
        envelope = ("" if estimate is None else
                    f" The configured resident envelope is "
                    f"{estimate.peak_envelope_bytes / gib:.2f} GiB.")
        if basis == MEASURED_BASIS:
            card = (f"The card measured {free_bytes / gib:.2f} GiB free "
                    "when this decision was taken, before anything was "
                    "interpolated or allocated on the device")
            way_out = ("The way out is a smaller child (--child-size), "
                       "fewer levels (--child-levels), or freeing the card "
                       "before the run.")
        else:
            card = (f"The declared card is assumed to present "
                    f"{free_bytes / gib:.2f} GiB free")
            way_out = ("The way out is a smaller child (--child-size), "
                       "fewer levels (--child-levels), or pricing the real "
                       "card: --auto-vram measures the one in front of "
                       "you, --card or --vram-gib declares a larger one.")
        fits = None
        if _search_smaller:
            fits = _largest_child_that_fits(
                cfg, options, machine=machine, basis=basis, vram_gib=vram_gib,
                profile=profile, forcing_intervals=forcing_intervals,
                start_time=start_time)
        if fits is not None:
            way_out = (f"The largest child of this shape that fits this card "
                       f"is {fits[0]} x {fits[1]} (--child-size "
                       f"{fits[0]},{fits[1]}).  " + way_out)
        raise autoplan.CannotPlan(
            f"{error}  {card}.{envelope}  {way_out}",
            error.resource,
            dict(error.detail, machine_free_bytes=free_bytes,
                 basis=basis,
                 largest_child=(None if fits is None else list(fits)))) from error
    budget = (None if decision.budget_bytes is None
              else int(decision.budget_bytes))
    return ChildPricing(
        decision=decision, estimate=estimate, options=options,
        budget_bytes=budget, machine_free_bytes=free_bytes,
        machine_name=name, basis=basis, pricing_error=pricing_error)


def _largest_child_that_fits(cfg, options, *, machine, basis, vram_gib,
                             profile, forcing_intervals, start_time,
                             steps: int = 7):
    """The largest child of ``cfg``'s shape that this card can run, or None.

    The refusal's way out, priced by the same function: the child's extent
    scaled down (aspect kept) by bisection, each candidate priced and
    decided exactly as a real child of that size would be.  ``None`` when
    even a quarter of the extent does not fit.
    """
    from tilestream import autoplan

    def fits(scale):
        trial = replace(cfg, nx=max(8, int(cfg.nx * scale)),
                        ny=max(8, int(cfg.ny * scale)))
        try:
            price_child(trial, replace(options, resident_context=None,
                                       resident_snapshot_bytes=0),
                        machine=machine, basis=basis, vram_gib=vram_gib,
                        profile=profile, forcing_intervals=forcing_intervals,
                        start_time=start_time, _search_smaller=False)
        except autoplan.CannotPlan:
            return None
        return (int(trial.nx), int(trial.ny))

    lo, hi, best = 0.25, 1.0, None
    found = fits(lo)
    if found is None:
        return None
    best = found
    for _ in range(int(steps)):
        mid = (lo + hi) / 2
        found = fits(mid)
        if found is None:
            hi = mid
        else:
            lo, best = mid, found
    return best


__all__ = ["ChildPricing", "ColdCard", "DECLARED_BASIS", "MEASURED_BASIS",
           "PRICING_EPOCH", "cold_card", "declared_card",
           "declared_machine",
           "needs_machine", "price_child"]
