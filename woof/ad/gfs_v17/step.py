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
import inspect
import linecache
import os

_TWINS_CACHE: tuple | None = None  # (stat_sig, dict)
_COV_CACHE: dict = {}
_PIN_FILES_CACHE: tuple | None = None  # (pins_stat, tuple[Path, ...])


def _is_analytical_fast() -> bool:
    return os.environ.get('WOOF_GFS_V17_ANALYTICAL_AD', '').strip().lower() in ('1', 'true', 'yes', 'on')


def _pins_stat_signature() -> tuple | None:
    """Fast stat + live-object signature covering ALL 6 pin formats in pins.py:
    `file:`, `hexfile:`, `py:<mod>:<qual>`, `gfs_state.<attr>`, `GfsV17Bindings.<attr>`,
    and module-level `gfs_v17_bind.<attr>` (~100 us; catches every disk edit AND in-memory patch)."""
    global _PIN_FILES_CACHE
    if (P.digest is not _ORIG_DIGEST or P.stale is not _ORIG_STALE
            or coverage is not _ORIG_COVERAGE or registered_twins is not _ORIG_REGISTERED_TWINS
            or step_schedule is not _ORIG_STEP_SCHEDULE):
        return None
    if not P.PINS.exists():
        return None
    import hashlib as _hashlib
    import importlib as _importlib
    import inspect as _inspect
    import sys as _sys
    from pathlib import Path as _Path

    pins_raw = P.PINS.read_bytes()
    pins_key = _hashlib.sha256(pins_raw).digest()
    if _PIN_FILES_CACHE is None or _PIN_FILES_CACHE[0] != pins_key:
        import json as _json
        doc = _json.loads(pins_raw.decode("utf-8"))
        items: set[str] = set()

        def _walk(node):
            if isinstance(node, dict):
                for kk, vv in node.items():
                    if isinstance(vv, dict):
                        _walk(vv)
                    elif isinstance(kk, str):
                        items.add(kk)

        _walk(doc)
        _PIN_FILES_CACHE = (pins_key, tuple(sorted(items)))

    from woof.core import gfs_v17_bind as _B
    from woof.core import gfs_state as _GS

    hex_root = None
    try:
        import woof.hex as _hexcore
        hex_root = _Path(_hexcore.__file__).resolve().parent
    except Exception:
        pass

    sig_parts = []
    seen_file_hashes: dict[str, bytes | None] = {}

    def _hash_path(fp: _Path) -> bytes | None:
        key = str(fp)
        if key not in seen_file_hashes:
            if fp.exists():
                seen_file_hashes[key] = _hashlib.sha256(fp.read_bytes()).digest()
            else:
                seen_file_hashes[key] = None
        return seen_file_hashes[key]

    def _obj_sig(obj) -> tuple:
        if obj is None:
            return ("none",)
        if hasattr(obj, "tobytes"):
            return ("bytes", _hashlib.sha256(obj.tobytes()).digest())
        try:
            src_file = _inspect.getsourcefile(obj)
            fhash = _hash_path(_Path(src_file)) if src_file else None
        except Exception:
            fhash = None
        code = getattr(obj, "__code__", None)
        return ("obj", id(obj), id(code), getattr(code, "co_firstlineno", -1), fhash)

    try:
        for item in _PIN_FILES_CACHE[1]:
            if item.startswith("file:"):
                sig_parts.append((item, _hash_path(P.PKG / item[5:])))
            elif item.startswith("hexfile:"):
                if hex_root is None:
                    sig_parts.append((item, "no_hex"))
                else:
                    sig_parts.append((item, _hash_path(hex_root / item[8:])))
            elif item.startswith("py:"):
                mod_name, qual = item[3:].split(":", 1)
                obj = _importlib.import_module(mod_name)
                for part in qual.split("."):
                    obj = getattr(obj, part)
                sig_parts.append((item, _obj_sig(obj)))
            elif item.startswith("gfs_state."):
                obj = getattr(_GS, item.split(".", 1)[1])
                sig_parts.append((item, _obj_sig(obj)))
            elif item.startswith("GfsV17Bindings."):
                obj = getattr(_B.GfsV17Bindings, item.split(".", 1)[1])
                sig_parts.append((item, _obj_sig(obj)))
            else:
                obj = getattr(_B, item)
                sig_parts.append((item, _obj_sig(obj)))
        # Also snapshot live TWIN_MODULES registries so in-memory TWINS replacements invalidate warm cache!
        twin_mods_sig = []
        for mname in TWIN_MODULES:
            mod = _sys.modules.get(mname)
            if mod is None:
                twin_mods_sig.append((mname, None))
            else:
                tmap = getattr(mod, "TWINS", None)
                if isinstance(tmap, dict):
                    twin_mods_sig.append((mname, id(mod), tuple((k, id(v)) for k, v in sorted(tmap.items()))))
                else:
                    twin_mods_sig.append((mname, id(mod), None))
    except Exception:
        return None
    return (pins_key, tuple(sig_parts), tuple(twin_mods_sig))


def clear_caches() -> None:
    """Clear process-level analytical twin & coverage caches (for tests or pin updates)."""
    global _TWINS_CACHE, _PIN_FILES_CACHE
    _TWINS_CACHE = None
    _PIN_FILES_CACHE = None
    _COV_CACHE.clear()


from woof.core import gfs_group as G
from woof.core import gfs_v17_bind as B

from . import pins as P
from .pool import OWN, DerivPool, forward_record, pool_shapes, snapshot
from .stabilize import HIGH_CANCELLATION_F64_FIELDS, AdStabilizationPolicy


def _instantiate_twin(cls, policy: AdStabilizationPolicy):
    """Instantiate a SlotTwin, forwarding ``stabilize_policy`` when accepted.

    Only signature inspection errors fall back to no-arg construction; errors raised by
    ``cls(...)`` itself are always propagated.
    """
    accepts_policy = False
    try:
        sig = inspect.signature(cls.__init__)
        accepts_policy = "stabilize_policy" in sig.parameters
    except (TypeError, ValueError):
        accepts_policy = False
    tw = cls(stabilize_policy=policy) if accepts_policy else cls()
    try:
        tw._stab_cache_key = policy.cache_key()
    except Exception:
        pass
    return tw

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
    global _TWINS_CACHE
    _sig_pre = _pins_stat_signature() if (check_pins and _is_analytical_fast()) else None
    if _sig_pre is not None and _TWINS_CACHE is not None and _TWINS_CACHE[0] == _sig_pre:
        return dict(_TWINS_CACHE[1])
    if check_pins:
        # Refresh linecache on cache miss so inspect.getsource() sees metadata-preserving disk edits.
        linecache.checkcache()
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
    if _sig_pre is not None:
        _sig_post = _pins_stat_signature()
        # Only publish when post-validation signature matches pre-validation signature (closes TOCTOU race).
        if _sig_post is not None and _sig_post == _sig_pre:
            _TWINS_CACHE = (_sig_post, dict(out))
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

    def __init__(
        self,
        bindings: dict,
        microphysics: bool = False,
        slots=None,
        shared_twins: dict | None = None,
        stabilize_policy: AdStabilizationPolicy | None = None,
    ):
        """``slots`` (gates only, never a door): run the sub-chain of the schedule made of these slots, to prove the
        record-and-replay machinery on the twins that exist; each named slot must have a twin."""
        self.bindings = bindings
        self.stabilize_policy = (
            AdStabilizationPolicy.from_env() if stabilize_policy is None else stabilize_policy
        )
        stab_key = self.stabilize_policy.cache_key()
        self.schedule = step_schedule(microphysics)
        twins = registered_twins(check_pins=True)
        _cov_sig = _pins_stat_signature() if _is_analytical_fast() else None
        if _cov_sig is not None:
            _ckey = (bool(microphysics), _cov_sig)
            _cached_cov = _COV_CACHE.get(_ckey)
            if _cached_cov is None:
                _cached_cov = coverage(microphysics=microphysics, outside=False)
                if len(_COV_CACHE) >= 8:
                    _COV_CACHE.clear()
                _COV_CACHE[_ckey] = _cached_cov
            cov = {
                "have": list(_cached_cov["have"]),
                "missing": list(_cached_cov["missing"]),
                "stale": dict(_cached_cov["stale"]),
                "missing_reason": dict(_cached_cov["missing_reason"]),
            }
        else:
            cov = coverage(microphysics=microphysics, outside=False)
        if slots is not None:
            keep = set(slots)
            self.schedule = tuple((s, it) for s, it in self.schedule if s in keep)
            orphan_tails = sorted({
                s for s, _ in self.schedule
                if s not in twins and B.FUSED.get(s) is not None and B.FUSED[s] not in keep
            })
            if orphan_tails:
                raise GfsV17TwinMissing(
                    "the gfs_v17 step refuses fused tail slot(s) without their fused head: "
                    + ", ".join(f"{s} (head {B.FUSED[s]})" for s in orphan_tails)
                )
            cov["missing"] = [s for s in cov["missing"] if s in keep]
        if cov["missing"]:
            raise GfsV17TwinMissing("the gfs_v17 step has no derivative for "
                                    f"{len(cov['missing'])} of {len(set(s for s, _ in self.schedule))} slots, refused "
                                    "by name (never skipped, never identity): " + refusal_text(cov))
        if shared_twins is not None:
            self.twins = {}
            for s, _ in self.schedule:
                if s in twins:
                    cls = twins[s]
                    cached = shared_twins.get(s)
                    if (
                        cached is None
                        or type(cached) is not cls
                        or getattr(cached, "_stab_cache_key", None) != stab_key
                    ):
                        shared_twins[s] = _instantiate_twin(cls, self.stabilize_policy)
                    self.twins[s] = shared_twins[s]
                else:
                    self.twins[s] = None
        else:
            self.twins = {
                s: (_instantiate_twin(twins[s], self.stabilize_policy) if s in twins else None)
                for s, _ in self.schedule
            }
        self.records = []
        self.shapes = {}
        self.slot_counts: dict[str, dict[str, int]] = {}
        self._has_trajectory = False

    def _bump(self, slot: str, key: str) -> None:
        c = self.slot_counts.get(slot)
        if c is None:
            c = {"forward": 0, "recorded": 0, "tl": 0, "ad": 0}
            self.slot_counts[slot] = c
        c[key] += 1

    def dispatch_receipt(self) -> dict[str, dict[str, int]]:
        """Per-slot call-count receipt (forward, recorded, tl, ad) for silent-skip verification."""
        return {s: dict(c) for s, c in self.slot_counts.items()}

    def assert_no_silent_skips(self, *, direction: str | None = None) -> None:
        """Raise RuntimeError if any active registered slot was recorded fewer times than forwarded,
        or (when ``direction`` is 'tl'/'ad') differentiated fewer times than recorded."""
        bad = []
        for slot, c in self.slot_counts.items():
            if self.twins.get(slot) is None:
                continue
            if c["recorded"] != c["forward"]:
                bad.append(f"{slot}: recorded={c['recorded']} != forward={c['forward']}")
            if direction in ("tl", "ad") and c[direction] != c["recorded"]:
                bad.append(f"{slot}: {direction}={c[direction]} != recorded={c['recorded']}")
        if bad:
            raise RuntimeError("GfsV17StepTwin silent dispatch skip detected: " + "; ".join(bad))

    def record(self, state, ctx, *, record_trajectory: bool = True) -> None:
        """Run the real forward step and keep each slot's pre-state (the trajectory).

        With ``record_trajectory=False`` (used by checkpointed initial forwards that replay
        from step checkpoints during TL/AD), runs the exact same bound forward slots in the
        same order without cloning per-slot trajectory snapshots.

        Note: NEVER skip snapshotting based on static ``len(twin.outputs) == 0``; dynamic
        ``outputs_for(f)`` slots (``samfdeepcnv``, ``GFS_suite_interstitial_2/3``,
        ``GFS_PBL_generic_post``, ``GFS_GWD_generic_post``) inherit ``SlotTwin.outputs = ()``
        and MUST be recorded on every step (both exact and ``WOOF_GFS_V17_ANALYTICAL_AD=1``).
        """
        f = state.fields
        self.records = []
        self.slot_counts = {}
        self._has_trajectory = False
        if not record_trajectory:
            try:
                for slot, it in self.schedule:
                    ctx.iteration = it
                    self.bindings[slot](state, ctx)
                    self._bump(slot, "forward")
            finally:
                ctx.iteration = 0
            return
        fast = _is_analytical_fast()
        recs = []
        self.shapes = {}
        try:
            for slot, it in self.schedule:
                twin = self.twins[slot]
                if twin is None:
                    snap = None
                elif fast:
                    outs = twin.outputs_for(f) if hasattr(twin, "outputs_for") else getattr(twin, "outputs", ())
                    ins = twin.inputs_for(f) if hasattr(twin, "inputs_for") else getattr(twin, "inputs", ())
                    snap = None if (len(outs) == 0 and len(ins) == 0) else snapshot(f, twin.reads)
                else:
                    snap = snapshot(f, twin.reads)
                if snap is not None:
                    snap["__iteration__"] = it
                    self._bump(slot, "recorded")
                self._layout(f)
                ctx.iteration = it
                self.bindings[slot](state, ctx)
                self._bump(slot, "forward")
                if snap is not None:
                    snap.update(forward_record(twin, self.bindings[slot]))
                recs.append((slot, it, snap))
            self._layout(f)
        finally:
            ctx.iteration = 0
        self.records = recs
        self._has_trajectory = True

    def _layout(self, f) -> None:
        lay = pool_shapes(f)
        own = set(self.shapes.get(OWN, ())) | set(lay.pop(OWN))
        self.shapes.update(lay)
        self.shapes[OWN] = frozenset(own)

    def pool(self) -> DerivPool:
        f64_fields = HIGH_CANCELLATION_F64_FIELDS if self.stabilize_policy.pool_f64_tracers else None
        return DerivPool(self.shapes, f64_fields=f64_fields)

    def tl(self, d: DerivPool) -> DerivPool:
        if not self._has_trajectory:
            raise RuntimeError("GfsV17StepTwin.tl() requires record(..., record_trajectory=True)")
        for c in self.slot_counts.values():
            c["tl"] = 0
        for slot, it, snap in self.records:
            twin = self.twins[slot]
            if twin is not None and snap is not None:
                twin.tl(snap, d)
                self._bump(slot, "tl")
        return d

    def ad(self, a: DerivPool) -> DerivPool:
        if not self._has_trajectory:
            raise RuntimeError("GfsV17StepTwin.ad() requires record(..., record_trajectory=True)")
        for c in self.slot_counts.values():
            c["ad"] = 0
        for slot, it, snap in reversed(self.records):
            twin = self.twins[slot]
            if twin is not None and snap is not None:
                twin.ad(snap, a)
                self._bump(slot, "ad")
        return a


_ORIG_COVERAGE = coverage
_ORIG_REGISTERED_TWINS = registered_twins
_ORIG_STEP_SCHEDULE = step_schedule
_ORIG_DIGEST = P.digest
_ORIG_STALE = P.stale
