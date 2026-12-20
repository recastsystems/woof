"""Whether a domain's layers are thin for its time step, and what to write then.

THE BREAKAGE THIS PREVENTS.  ``woof domain`` takes the time step from the
grid spacing alone (5 s per km), and ``--nz`` thins the layers without
touching it.  At 3 km with 118 levels the layers between 2 and 12 km are
about 250 m deep, so at 15 s an updraft over 17 m/s crosses a whole layer in
one step.  On 17 May 2025 at 02Z over Kentucky (HRRR start) the strongest
updraft grew past 35 m/s and the forecast stopped at step 47, in level 74 of
one column.  WRF 4.7.1 run from the same start stopped at step 50 in the same
column.  The 49-level file for the same place and hour ran to its end.

THE CURE is WRF's own for thin layers, ``zadvect_implicit = 1``
(:mod:`woof.core.ieva`): the part of the vertical motion that crosses layers
too fast is advected implicitly.  WRF recommends ``w_crit_cfl = 2.0`` with it,
so that ``w_damping`` stops braking the updraft the option now carries.

THE RULE reads three things: the depth of each layer up to 12 km; the
domain's own step; and the updraft a grid of that spacing resolves
(:func:`resolved_updraft_ms`), which reaches full speed 7 km up.  Where that
updraft crosses more than :data:`COURANT_LIMIT` layers in a step, the layers are thin
for the step.  Under the adaptive clock the step is the shortest that clock
may take, since it shortens its step for a fast updraft by itself.  The number of levels is not read, so
any ladder, spacing and nest gets its own answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: The strongest updraft (m/s) a 3 km grid is expected to carry: the measured
#: supercell value ``tools/build_stretched_eta_ladder.py`` prices ladders with.
UPDRAFT_AT_3KM_MS = 35.0
#: No grid is asked to carry more than this (m/s).
UPDRAFT_CEILING_MS = 75.0
#: An updraft speeds up with height, close to linearly, to its full speed
#: about here (m), and keeps it to about the second height.  Read off that
#: storm in WRF 4.7.1 with the implicit option, 11 to 15 minutes in: 0.5 of
#: the peak at 3.5 km, 0.9 at 6.5 km, 0.95 or more from 7.5 to 11.5 km.
UPDRAFT_FULL_SPEED_M = 7000.0
UPDRAFT_TOP_M = 12000.0
#: How many layers the updraft may cross in one step.  That storm on that 3 km
#: grid, 900 s each, explicit advection: 2.23 (118 levels, 15 s) and 1.78 (12 s)
#: stopped; 1.49 (10 s), 1.47 (80 levels, 15 s), 1.34 (9 s) and 1.21 (65 levels,
#: 15 s) finished.  The 49-level ladder reads 1.26 or less at every source's top.
COURANT_LIMIT = 1.3
#: What a file with thin layers carries in ``[shared]``.
IMPLICIT_SETTINGS = {"zadvect_implicit": 1, "w_crit_cfl": 2.0}
#: How the header line of such a file starts.
THIN_LAYERS = "THIN LAYERS: "


def resolved_updraft_ms(dx_m: float) -> float:
    """The updraft speed (m/s) a grid of this spacing is priced for.

    35 at 3 km.  A coarser grid spreads the same storm over a wider cell and
    carries proportionally less (about 9 at 12 km; 5 to 8.5 m/s was measured
    there).  A finer grid carries more, up to 75.
    """

    ratio = 3000.0 / float(dx_m)
    if ratio <= 1.0:
        return UPDRAFT_AT_3KM_MS * ratio
    return min(UPDRAFT_CEILING_MS, UPDRAFT_AT_3KM_MS * ratio ** 0.5)


@dataclass(frozen=True)
class LayerReading:
    """The layer of one domain that an updraft crosses fastest."""

    dx_m: float
    dt_s: float
    #: That layer's depth and the height of its middle (m).
    layer_m: float
    height_m: float
    #: The updraft there (m/s).
    updraft_ms: float

    @property
    def courant(self) -> float:
        return self.updraft_ms * self.dt_s / self.layer_m

    @property
    def thin(self) -> bool:
        return self.courant > COURANT_LIMIT

    @property
    def step_s(self) -> float:
        """The longest step these layers hold without the implicit option."""
        return COURANT_LIMIT * self.layer_m / self.updraft_ms

    def sentence(self) -> str:
        return (f"the layers are thin for a {self.dt_s:g} s step: about "
                f"{self.height_m / 1000.0:.0f} km up they are {self.layer_m:.0f} m deep, and "
                f"a {self.updraft_ms:.0f} m/s updraft crosses {self.courant:.1f} of them "
                "in one step")


def _get(settings, name, default=None):
    """One setting of a ``[shared]`` mapping, a RunConfig or a model state."""

    if hasattr(settings, "get"):
        return settings.get(name, default)
    return getattr(settings, name, default)


def shortest_step_s(settings, *, dx_m: float, dt_s: float) -> float:
    """The step this domain can be held to: its own, or the adaptive floor."""

    if not _get(settings, "use_adaptive_time_step", False):
        return float(dt_s)
    floor = int(_get(settings, "min_time_step", -1) or 0)
    if floor >= 0:
        floor = floor / max(1, int(_get(settings, "min_time_step_den", 0) or 1))
    else:
        from woof.core.adaptive_clock import wrf_default_clamps
        floor = wrf_default_clamps(float(dx_m), float(dx_m))[2]
    return min(float(dt_s), float(floor)) if floor > 0 else float(dt_s)


def reading(settings, column, *, dx_m: float, dt_s: float) -> LayerReading | None:
    """The reading for one domain, or None without a ladder to read.

    ``settings`` is its ``[shared]`` mapping or RunConfig.  ``column`` holds
    the ladder and the model top: that mapping, ``exp.vertical`` or a state.
    """

    from woof.core.grid import base_layer_depths

    eta, p_top = _get(column, "eta_levels"), _get(column, "p_top")
    if eta is None:
        eta = _get(column, "znw")
        eta = eta.get() if hasattr(eta, "get") else eta
    if eta is None or len(eta) < 2 or p_top is None or not dt_s or not dx_m:
        return None
    depth = base_layer_depths(
        np.asarray(eta, dtype=np.float64), int(_get(settings, "hybrid_opt", 0) or 0),
        float(_get(settings, "etac", 0.2)), float(p_top), float(_get(settings, "base_temp", 290.0)))
    middle = np.cumsum(depth) - 0.5 * depth
    updraft = resolved_updraft_ms(dx_m) * np.minimum(1.0, middle / UPDRAFT_FULL_SPEED_M)
    rate = np.where(middle <= UPDRAFT_TOP_M, updraft / depth, 0.0)
    k = int(np.argmax(rate))
    if not rate[k] > 0.0:
        return None
    return LayerReading(float(dx_m), shortest_step_s(settings, dx_m=dx_m, dt_s=dt_s),
                        float(depth[k]), float(middle[k]), float(updraft[k]))


def with_implicit_advection(shared: dict, *, root_dx_m: float, time_step,
                            ratios=()) -> str | None:
    """Write :data:`IMPLICIT_SETTINGS` into an emitted ``[shared]`` whose
    layers are thin for a domain's step; the file's header line, or None.

    A file whose layers hold its step, and one that already states the
    option, are left as they are.
    """

    if int(shared.get("zadvect_implicit", 0) or 0):
        return None
    dx, dt, worst = float(root_dx_m), float(time_step), None
    for ratio in (1, *ratios):
        dx, dt = dx / int(ratio), dt / int(ratio)
        found = reading(shared, shared, dx_m=dx, dt_s=dt)
        if found is not None and found.thin and (worst is None or found.courant > worst.courant):
            worst = found
    if worst is None:
        return None
    shared.update(IMPLICIT_SETTINGS)
    added = " and ".join(f"{k} = {v}" for k, v in IMPLICIT_SETTINGS.items())
    return (f"{THIN_LAYERS}{worst.sentence()}. {added} advect that motion implicitly, WRF's "
            "option for thin layers, so a strong storm does not stop the forecast.")


def written_note(text: str) -> str | None:
    """What ``woof domain`` says on screen about a file it gave the option."""

    for line in text.splitlines():
        if line.startswith("# " + THIN_LAYERS):
            return line[len("# " + THIN_LAYERS):]
    return None


def run_reading(run, column) -> LayerReading | None:
    """The reading of a RunConfig that advects explicitly, or None."""

    if int(getattr(run, "zadvect_implicit", 0) or 0):
        return None
    return reading(run, column, dx_m=getattr(run, "dx", 0.0), dt_s=getattr(run, "dt", 0.0))


def cure(run, found: LayerReading) -> str:
    """What to change in the case file of a run with thin layers."""

    step = f"a time_step that gives this domain at most {found.step_s:.2g} s"
    if getattr(run, "open_x", False) or getattr(run, "open_y", False):
        return f"use {step} (zadvect_implicit is not available with open boundaries)"
    lines = " and ".join(f"{k} = {v}" for k, v in IMPLICIT_SETTINGS.items())
    return f"add {lines} under [shared], or use {step}"


def thin_layer_advisories(exp) -> list[str]:
    """One line for ``woof check``: the domains whose layers are thin.

    It changes no exit code.  Many such runs finish, because the weather in
    them has no updraft this strong.
    """

    thin = [(d, r) for d in exp.domains
            if (r := run_reading(d.run, exp.vertical)) is not None and r.thin]
    if not thin:
        return []
    domain, worst = max(thin, key=lambda item: item[1].courant)
    others = [f"d{d.grid_id:02d}" for d, _ in thin if d is not domain]
    also = f" (also {', '.join(others)})" if others else ""
    return [f"d{domain.grid_id:02d}{also}: {worst.sentence()}. A strong storm can stop "
            f"this forecast. To prevent it, {cure(domain.run, worst)}."]


def stop_advice(run, column) -> str:
    """What a stopped forecast adds to its message when its layers are thin.

    ``column`` is the domain's state.  Whatever goes wrong here, the stop
    itself is what must be reported, so a failure adds nothing.
    """

    try:
        found = run_reading(run, column)
        if found is None or not found.thin:
            return ""
        return f". Here {found.sentence()}. To prevent it, {cure(run, found)}"
    except Exception:  # noqa: BLE001
        return ""
