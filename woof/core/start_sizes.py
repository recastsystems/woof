"""The particle sizes the first radiation call reads.

Radiation looks cloud water, ice and snow up by the effective radii the microphysics left (``state.effc``, ``effi`` and
``effs``, um), and radiation comes before microphysics in a step.  The first call of a run therefore reads whatever the
state was allocated with: WRF's background of 2.49, 4.99 and 9.99 um, which its wrappers take for a size.

THE BREAKAGE.  Every snowflake of the start radiates as if it were 10 um in radius, where Thompson's own sizes are 100
to 700 um.  Optical depth is mass over size, so the snow aloft is 20 to 50 times too opaque until the second radiation
call: an anvil or a warm-frontal shield sends 20 to 30 W/m2 too little heat to space and lets too little sun through for
the first radiation interval of every run that starts from an analysis with cloud in it.

:func:`fill` runs the scheme's own size routine on the start's fields before that call, for the schemes that have the
routine as a launch of its own.  The others that hand radiation sizes make them inside their step (WSM3, the WDM family,
WSM6R, P3, ISHMAEL, RCON, Morrison, Goddard's 4ICE): :func:`_own_step` runs that step once, keeps its sizes and puts
everything else back.  A state that brings sizes, from a checkpoint or a region that moved, keeps them: only fields
that still hold one value everywhere are filled.  Where the start gives a mass without the number the scheme sizes it by,
the background stays, which radiation knows as "not sized".

THE SWITCH.  ``WOOF_START_SIZES``: on by default in a fast run that entered one of WOOF-ArWen's doors; strict numerics,
``GPUWM_WRF_EXACT=1``, ``physics.mode = "exact"``, the adjoint's tape and ``WOOF_START_SIZES=0`` keep WRF's first call.
"""
from __future__ import annotations

ENV = "WOOF_START_SIZES"
RADII = ("effc", "effi", "effs")


def start_sizes_on(cfg) -> bool:
    from woof.core.pbl_budget import _on
    return _on(ENV, cfg)


def _thompson(state, cfg, air) -> None:
    from woof.core.thompson import launch_effective_radius
    from woof.core.thompson_f32 import route_launches
    route_launches()
    launch_effective_radius(air["temperature"], state.p, state.qv, state.qc, state.qi, state.ni, state.qs,
                            state.effc, state.effi, state.effs)


def _thompson_aerosol(state, cfg, air) -> None:
    from woof.core.thompson_aerosol_state import launch_aerosol_effective_radius
    launch_aerosol_effective_radius(air["temperature"], state.p, state.qv, state.qc, state.nc, state.qi, state.ni,
                                    state.qs, state.effc, state.effi, state.effs)


def _tempo(state, cfg, air) -> None:
    from woof.core.tempo import start_radii
    start_radii(state, cfg)


def _wsm(state, cfg, air) -> None:
    from woof.core.wsm6 import launch_wsm6r_effective_radii       # WSM5's, WSM6's and WSM7's effectRad are one text
    launch_wsm6r_effective_radii(air["theta"], air["exner"], state.qc, state.qi, state.qs, air["rho"],
                                 state.effc, state.effi, state.effs)


def _nssl(state, cfg, air) -> None:
    from woof.core.nssl2_radiation import update_effective_radii
    update_effective_radii(state, air_density=air["rho"], validate_values=False)


def _own_step(state, cfg, air) -> None:
    """The scheme's step on the start, its sizes kept and every field it writes put back from the host."""
    import cupy as cp
    from woof.core import microphysics as mp
    from woof.core.fed_numbers import number_unnumbered_mass
    from woof.core.physics_inventory import ring_guard_state_fields
    written = [getattr(state, name, None) for name in (*ring_guard_state_fields(), "h_diabatic") if name not in RADII]
    slots = mp._RING_SURFACE_SLOTS + mp._RING_VOLUME_SLOTS
    there = [slot for slot in slots if state.existing_scratch(slot) is not None]
    held = [(array, cp.asnumpy(array)) for array in (*written, *map(state.existing_scratch, there)) if array is not None]
    counters = {name: value for name, value in vars(state).items() if isinstance(value, (int, float))}
    names = set(vars(state))
    try:
        number_unnumbered_mass(state, cfg, cfg.dt)
        mp.renumber_transported_ice(state, cfg)
        mp._dispatch_scheme(state, cfg, cfg.dt, refl_10cm_due=False)
    finally:
        for array, words in held:
            array[...] = cp.asarray(words)
        for slot in slots:
            if slot not in there and state.existing_scratch(slot) is not None:
                state.existing_scratch(slot)[...] = 0
        for name in set(vars(state)) - names:                       # P3's step count opens the run at 1
            if isinstance(getattr(state, name), (int, float)):
                delattr(state, name)
        for name, value in counters.items():
            setattr(state, name, value)


#: ``mp_physics`` -> (the scheme's own size routine, the numbers of droplets, ice and snow it reads from the state).
ROWS = {8: (_thompson, None, "ni", None), 28: (_thompson_aerosol, "nc", "ni", None),
        38: (_thompson_aerosol, "nc", "ni", None), 900: (_tempo, "nc", "ni", None),
        4: (_wsm, None, None, None), 6: (_wsm, None, None, None), 24: (_wsm, None, None, None),
        18: (_nssl, "qndrop", "qni", "qns"),
        **dict.fromkeys((3, 7, 10, 14, 16, 26, 29, 40, 50, 51, 52, 53, 55, 106), (_own_step, None, None, None))}


def fill(state, cfg, atmosphere) -> bool:
    """Size the start's cloud before the first radiation call; True when the sizes were formed here."""
    row = ROWS.get(int(getattr(cfg, "mp_physics", 0) or 0))
    if row is None or not start_sizes_on(cfg):
        return False
    radii = [getattr(state, name, None) for name in RADII]
    if any(r is None or not r.size for r in radii[:2]):
        return False
    import cupy as cp
    if radii[2] is None:                                            # P3 and ISHMAEL have one kind of ice, no snow
        radii.pop()
    first = [r.reshape(-1)[0] for r in radii]
    if not bool(cp.all(cp.stack([cp.all(r == f) for r, f in zip(radii, first)]))):
        return False                                                # the run brings its own
    routine, *numbers = row
    background = [f.copy() for f in first]
    routine(state, cfg, atmosphere)
    for radius, unsized, name in zip(radii, background, numbers):
        number = getattr(state, name, None) if name else None
        if number is not None:
            radius[...] = cp.where(number > 0, radius, unsized)
    return True
