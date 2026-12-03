# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 physics step's tangent-linear and adjoint, slot by slot, with the forward's trajectory recorded.

THE BREAKAGE THIS PREVENTS: a whole-step adjoint that runs with a slot it has no derivative for (skipped, or taken as
identity) gives a gradient that passes its own dot test and is wrong.  :class:`GfsV17StepTwin` refuses, before
anything runs, every slot of the schedule with no twin, naming the slot and why it has none.

Order: the forward's own (:func:`woof.core.gfs_group.physics_schedule`: phys_ps with the surface loop twice, then
phys_ts), then, when asked, phase two's microphysics (:data:`woof.core.gfs_group.MICROPHYSICS`), as the column route
runs it after the dynamics.  The radiation group (on its cadence) and the dynamics are outside the physics group; the
door's coverage names them (:func:`coverage`).  Fused runs (:data:`woof.core.gfs_v17_bind.FUSED`) are one twin at
the run's first slot; the other slots of the run carry no work, in the derivative as in the forward, and only when
the head has a twin.

Recorded-trajectory design: :meth:`GfsV17StepTwin.record` runs the REAL bound forward (the forecast's own bindings)
slot by slot and stores, before each slot, the inputs that slot's twin declares (``reads``) and every host scalar.
:meth:`tl` replays the records forward, :meth:`ad` in reverse.  The derivative pool persists across steps as the
forward pool does, so a field the forward carries between steps (radiation's heating between calls) carries its
derivative the same way.
"""
from __future__ import annotations

import importlib

from woof.core import gfs_group as G
from woof.core import gfs_v17_bind as B

from . import pins as P
from .pool import OWN, DerivPool, forward_record, pool_shapes, snapshot

#: Modules whose ``TWINS`` ({slot: SlotTwin class}) are folded into the step.  A scheme's twin joins the step by
#: adding its module here, once its gates pass on real columns.
TWIN_MODULES = [
    "woof.ad.gfs_v17.generated.interstitials_gen",
    "woof.ad.gfs_v17.generated.handover_gen",
    "woof.hex.ad.gfs_v17_twins",
    "woof.hex.ad.gfs_v17_coupled",
    "woof.ad.gfsv17.surface_slots",
    "woof.ad.gfsv17_convection.slots",
    "woof.ad.gfsv17.noahmp_slots",
    "woof.ad.gfsv17_drag_photochem.slots",
    "woof.ad.gfs_v17.radiation.slots",
    "woof.ad.gfs_v17.radiation.step",
    "woof.ad.tempo_gfs.slots",
    "woof.ad.gfs_v17.after_microphysics",
]
#: Twin modules that live in another package (hex's live tape): absent when that package is not installed, and then
#: their slots are refused by name like any slot with no twin.
OPTIONAL_MODULES = frozenset({"woof.hex.ad.gfs_v17_twins", "woof.hex.ad.gfs_v17_coupled"})

#: Physical component group for every slot of the gfs_v17 step.
SLOT_COMPONENTS = {
    **{s: "suite bookkeeping" for s in ("get_prs_fv3", "get_phi_fv3", "GFS_suite_interstitial_1",
                                        "GFS_suite_interstitial_2", "GFS_suite_interstitial_3",
                                        "GFS_suite_interstitial_4", "GFS_PBL_generic_pre", "GFS_PBL_generic_post",
                                        "GFS_GWD_generic_pre", "GFS_GWD_generic_post", "GFS_photochemistry_post",
                                        "GFS_MP_generic_post", "maximum_hourly_diagnostics")},
    **{s: "surface layer" for s in ("GFS_surface_generic_pre", "GFS_surface_composites_pre",
                                    "GFS_surface_composites_inter", "sfc_diff", "GFS_surface_loop_control_part1",
                                    "GFS_surface_loop_control_part2", "GFS_surface_composites_post", "sfc_diag",
                                    "sfc_diag_post", "GFS_surface_generic_post", "sfc_sice", "sfc_nst_pre", "sfc_nst",
                                    "sfc_nst_post")},
    "noahmpdrv": "land surface", "sfc_land": "land surface",
    "satmedmfvdifq": "boundary layer",
    "ugwpv1_gsldrag": "gravity-wave drag and photochemistry",
    "ugwpv1_gsldrag_post": "gravity-wave drag and photochemistry",
    "GFS_photochemistry": "gravity-wave drag and photochemistry",
    **{s: "convection" for s in ("samfdeepcnv", "GFS_DCNV_generic_post", "samfshalcnv", "GFS_SCNV_generic_post",
                                 "cnvc90")},
    "dcyc2t3": "radiation", "GFS_radiation": "radiation",
    "mp_tempo": "microphysics", "mp_tempo_post": "microphysics",
    "dynamics": "dynamics coupling",
    "gfs_state_in": "state hand-over", "gfs_state_out": "state hand-over",
}

#: Pieces of a gfs_v17 step outside the physics group (named by the doors' coverage, not run here): the radiation
#: group on its cadence, the column route's hand-over into the GFS pool (woof.core.gfs_state.from_column_state: dry
#: mixing ratios to moist fractions, theta to T, heights above the ground) and back to the dycore's tendencies, and the
#: dynamics itself.
OUTSIDE_GROUP = ("GFS_radiation", "gfs_state_in", "gfs_state_out", "dynamics")


class GfsV17TwinMissing(RuntimeError):
    """A gfs_v17 derivative was asked for over slots that have no twin (or whose twin's forward pin is stale)."""


def step_schedule(microphysics: bool = False) -> tuple:
    calls = list(G.physics_schedule())
    if microphysics:
        calls += [(s, 0) for s in G.MICROPHYSICS]
    return tuple(calls)


def registered_twins(check_pins: bool = True) -> dict:
    """{slot: twin class} over :data:`TWIN_MODULES`; with ``check_pins`` a twin whose forward pin is stale is left
    out (the step then refuses its slot, naming the pin)."""
    out = {}
    for m in TWIN_MODULES:
        try:
            mod = importlib.import_module(m)
        except ImportError:
            if m in OPTIONAL_MODULES:
                continue
            raise
        for slot, cls in mod.TWINS.items():
            if slot in out:
                raise RuntimeError(f"two twins for {slot}: {out[slot].__module__} and {cls.__module__}")
            if check_pins and P.stale(cls):
                continue
            out[slot] = cls
    return out


def _covered(slot: str, twins: dict) -> bool:
    if slot in twins:
        return True
    head = B.FUSED.get(slot)
    return head is not None and head in twins


def coverage(microphysics: bool = True, outside: bool = True) -> dict:
    """Which slots of a gfs_v17 step have a derivative twin and what is missing for the rest."""
    twins = registered_twins(check_pins=False)
    slots = list(dict.fromkeys(s for s, _ in step_schedule(microphysics)))
    if outside:
        slots += list(OUTSIDE_GROUP)
    have, missing, stale = [], [], {}
    for s in slots:
        cls = twins.get(s) or twins.get(B.FUSED.get(s, ""))
        if cls is not None and P.stale(cls):
            stale[s] = P.stale(cls)
            missing.append(s)
        elif _covered(s, twins):
            have.append(s)
        else:
            missing.append(s)
    return {"have": have, "missing": missing, "stale": stale,
            "missing_reason": {s: (STALE if s in stale else NO_TWIN) for s in missing}}


#: The two reasons a slot is refused, as the doors print them.
NO_TWIN, STALE = "no derivative twin", "forward pin stale"


def refusal_text(cov: dict) -> str:
    """The missing slots as a user reads them: each slot by its scheme's CCPP name with its reason, ``SLOT (no
    derivative twin)`` or ``SLOT (forward pin stale)``, comma-separated.  Slot names and these two reasons only: no
    pinned file, no build or development label."""
    stale = cov.get("stale", {})
    return ", ".join(f"{s} ({STALE if s in stale else NO_TWIN})" for s in cov["missing"])


class GfsV17StepTwin:
    """Tangent-linear and adjoint of one gfs_v17 physics step over the forecast's own bindings."""

    def __init__(self, bindings: dict, microphysics: bool = False, slots=None):
        """``slots`` (gates only, never a door): run the sub-chain of the schedule made of these slots, to prove the
        record-and-replay machinery on the twins that exist; each named slot must have a twin."""
        self.bindings = bindings
        self.schedule = step_schedule(microphysics)
        twins = registered_twins(check_pins=True)
        cov = coverage(microphysics=microphysics, outside=False)
        if slots is not None:
            keep = set(slots)
            self.schedule = tuple((s, it) for s, it in self.schedule if s in keep)
            cov["missing"] = [s for s in cov["missing"] if s in keep]
        if cov["missing"]:
            raise GfsV17TwinMissing("the gfs_v17 step has no derivative for "
                                    f"{len(cov['missing'])} of {len(set(s for s, _ in self.schedule))} slots, refused "
                                    "by name (never skipped, never identity): " + refusal_text(cov))
        self.twins = {s: (twins[s]() if s in twins else None) for s, _ in self.schedule}
        self.records = []
        self.shapes = {}

    def record(self, state, ctx) -> None:
        """Run the real forward step and keep each slot's pre-state (the trajectory)."""
        f = state.fields
        self.records = []
        for slot, it in self.schedule:
            twin = self.twins[slot]
            snap = snapshot(f, twin.reads) if twin is not None else None
            if snap is not None:
                snap["__iteration__"] = it
            self._layout(f)
            ctx.iteration = it
            self.bindings[slot](state, ctx)
            if snap is not None:
                snap.update(forward_record(twin, self.bindings[slot]))
            self.records.append((slot, it, snap))
        ctx.iteration = 0
        self._layout(f)

    def _layout(self, f) -> None:
        lay = pool_shapes(f)
        own = set(self.shapes.get(OWN, ())) | set(lay.pop(OWN))
        self.shapes.update(lay)
        self.shapes[OWN] = frozenset(own)

    def pool(self) -> DerivPool:
        return DerivPool(self.shapes)

    def tl(self, d: DerivPool) -> DerivPool:
        for slot, it, snap in self.records:
            twin = self.twins[slot]
            if twin is not None:
                twin.tl(snap, d)
        return d

    def ad(self, a: DerivPool) -> DerivPool:
        for slot, it, snap in reversed(self.records):
            twin = self.twins[slot]
            if twin is not None:
                twin.ad(snap, a)
        return a
