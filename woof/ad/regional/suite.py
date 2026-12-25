# SPDX-License-Identifier: Apache-2.0
"""The one physics suite the regional adjoint differentiates, and the refusals.

A configuration outside this table is refused before anything runs, naming
the option, because its kernels have no adjoint and a gradient through them
would be silently incomplete.  No CuPy import: the CPU tests read it.
"""
from __future__ import annotations

__all__ = ["SUITE", "NO_DERIVATIVE", "GFS_V17_WORDS", "GFS_V17_VALUES", "GFS_V17_COVERED_WORDS", "gfs_v17_covered_words", "refuse_gfs_v17_words", "RefusedOption", "check_config", "check_state", "option_value",
           "kernel_feature", "no_handler_message", "RADIATION_CALL_PREFIX",
           "held_radiation_steps", "refuse_held_limiter_alone"]


class RefusedOption(ValueError):
    """A namelist option or case the regional adjoint does not support."""


#: option -> (allowed values, what it is)
SUITE = {
    "mp_physics": ((8,), "Thompson microphysics"),
    "bl_pbl_physics": ((1,), "YSU boundary layer"),
    "sf_sfclay_physics": ((1,), "revised MM5 surface layer"),
    "sf_surface_physics": ((2,), "Noah land surface"),
    "ra_lw_physics": ((4,), "RTE+RRTMGP longwave"),
    "ra_sw_physics": ((4,), "RTE+RRTMGP shortwave"),
    "ra_rrtmg_variant": (("rte-rrtmgp",), "RTE+RRTMGP"),
    "cu_physics": ((0,), "no cumulus scheme"),
    "km_opt": ((4,), "2-D Smagorinsky horizontal diffusion"),
    "diff_opt": ((2,), "diffusion on coordinate surfaces"),
    "diff_6th_opt": ((0, 2), "6th-order filter off, or monotonic (the default)"),
    "specified": ((True,), "specified lateral boundaries"),
    "moist": ((True,), "moist run"),
    "moist_adv_opt": ((1,), "positive-definite moist advection"),
    "scalar_adv_opt": ((0, 1), "ordinary or positive-definite advection of the number scalars"),
    "momentum_adv_opt": ((1,), "standard momentum advection"),
    "rk_ord": ((3,), "third-order Runge-Kutta"),
}


#: (option, value) -> why a choice a forecast can make has no derivative here, printed after the plain refusal.  THE
#: BREAKAGE THIS PREVENTS: the GFS v17 port (1 Dec 2026) and the TEMPO long-step work changed these schemes' forward
#: (TEMPO may be called several times inside a longer step, tempo_inner_seconds, and may take semi-Lagrangian
#: sedimentation, tempo_sedi_semi; both are off unless set, woof.core.tempo_substep);
#: the refusal named the option and the supported value but not that no derivative of these forwards exists anywhere in
#: the engine, so the question came back as "is TEMPO's adjoint stale?".  A choice leaves this table when its family
#: joins SUITE.
NO_DERIVATIVE = {
    ("mp_physics", 900): ("the regional adjoint has no derivative of TEMPO in any form this door runs: one call a "
                          "step, the inner sub-steps (tempo_inner_seconds, off unless set) or semi-Lagrangian "
                          "sedimentation (tempo_sedi_semi, off unless set)"),
    ("bl_pbl_physics", 901): ("SA-TKE-EDMF has no whole-step adjoint in the engine (hex's live tape checks its kernels "
                              "only)"),
    ("cu_physics", 94): "the GFS SAS cumulus scheme has no adjoint in the engine",
}


#: Opt-in words of the GFS v17 port (1 Dec 2026) that switch in kernels with no adjoint here: word -> (its off value,
#: what it switches in).  Read with getattr, so an engine without the word passes.  THE BREAKAGE THIS PREVENTS: inside
#: the supported suite these words still run their own kernels, which have no handler: the door ran a whole forward
#: first and stopped on the first kernel with no handler (the case this module's refusals exist for).
GFS_V17_WORDS = {
    "gfs_surface": ("off", "the GFS v17 surface group (sfc_diff, sfc_ocean, sfc_sice, composites, two-pass loop)"),
    "oz_phys_2015": (False, "ozone 2015 photochemistry"),
    "h2o_phys": (False, "water-vapour photochemistry"),
    "physics_order": ("wrf", "the GFS v17 time-split physics order and the GFS physics group it binds (woof.core.gfs_group)"),
}

#: (word, value) -> what it switches in, for GFS v17 port choices that are one value of an existing word (1 Dec 2026).
#: THE BREAKAGE THIS PREVENTS: shcu_physics 6 (GFS v17 SAMF shallow, woof.core.samf_shallow, folded at int/308
#: 8bb702898f) runs inside the supported suite, whose table names no shallow-convection word, so the door ran a whole
#: forward and stopped on SAMF's first kernel with no handler.
GFS_V17_VALUES = {
    ("shcu_physics", 6): "the GFS v17 SAMF shallow convection (woof.core.samf_shallow)",
}


#: Mapping from GFS v17 port option word/value -> slot names in ``woof.ad.gfs_v17`` that cover it.
#: When every listed slot is registered (and pinned) in ``woof.ad.gfs_v17.step``, the refusal lifts for
#: ``allow_covered_gfs_v17=True`` and the regional WRF door names the ``gfs_v17`` adjoint door instead of
#: claiming no adjoint exists.
GFS_V17_COVERED_WORDS = {
    "gfs_surface": ("GFS_surface_generic_pre", "sfc_diff", "sfc_nst_pre", "sfc_sice", "noahmpdrv", "sfc_land", "GFS_surface_generic_post"),
    "oz_phys_2015": ("GFS_photochemistry", "GFS_photochemistry_post"),
    "h2o_phys": ("GFS_photochemistry", "GFS_photochemistry_post"),
    "physics_order": None,  # covered once every slot of step.coverage(microphysics=False, outside=False) has a twin
}
GFS_V17_COVERED_VALUES = {
    ("shcu_physics", 6): ("samfshalcnv",),
}


def gfs_v17_covered_words() -> set[str]:
    """Return GFS v17 option words whose generated twins are registered and pinned in ``woof.ad.gfs_v17``."""
    try:
        from woof.ad.gfs_v17 import step as _gfs_step
        twins = _gfs_step.registered_twins(check_pins=True)
        cov = _gfs_step.coverage(microphysics=False, outside=False)
    except Exception:
        return set()
    covered: set[str] = set()
    for word, slots in GFS_V17_COVERED_WORDS.items():
        if slots is None:
            if not cov["missing"]:
                covered.add(word)
        elif all(_gfs_step._covered(s, twins) for s in slots):
            covered.add(word)
    for (word, value), slots in GFS_V17_COVERED_VALUES.items():
        if all(_gfs_step._covered(s, twins) for s in slots):
            covered.add(f"{word}={value}")
    return covered


def refuse_gfs_v17_words(cfg, where="the regional adjoint", *, allow_covered_gfs_v17: bool = False) -> None:
    """Raise :class:`RefusedOption` for any GFS v17 port word or value set away from its off value.

    Schemes whose generated twins are already registered and pinned in ``woof.ad.gfs_v17`` are admitted
    when ``allow_covered_gfs_v17=True`` and named as covered on the ``gfs_v17`` adjoint door (rather than
    claiming no adjoint exists) when refused by the regional WRF door.  Still-uncovered schemes remain refused.
    """
    covered = gfs_v17_covered_words()
    for word, (off, what) in GFS_V17_WORDS.items():
        if getattr(cfg, word, off) != off:
            if word in covered:
                if allow_covered_gfs_v17:
                    continue
                raise RefusedOption(
                    f"{word}={getattr(cfg, word)!r} is not supported by {where} "
                    f"(supported: {off!r}); {what} is differentiated on the gfs_v17 adjoint door "
                    "(woof adjoint-test --suite gfs_v17)"
                )
            raise RefusedOption(f"{word}={getattr(cfg, word)!r} is not supported by {where}: {what} has "
                                f"no adjoint (supported: {off!r})")
    for (word, value), what in GFS_V17_VALUES.items():
        if getattr(cfg, word, None) == value:
            if f"{word}={value}" in covered:
                if allow_covered_gfs_v17:
                    continue
                raise RefusedOption(
                    f"{word}={value!r} is not supported by {where}; {what} is differentiated on "
                    "the gfs_v17 adjoint door (woof adjoint-test --suite gfs_v17)"
                )
            raise RefusedOption(f"{word}={value!r} is not supported by {where}: {what} has no adjoint")


def refuse_horizontal_orders(cfg, where="the regional adjoint") -> None:
    """Refuse a horizontal advection order other than 5 for momentum or for scalars, theta and w.

    THE BREAKAGE THIS PREVENTS: the forward compiles another order into its transport kernels under the same kernel
    names, and the transpose of those kernels is written for the fifth order only, so the gradient came back wrong with
    nothing said.  WENO transport (moist_adv_opt or scalar_adv_opt 3 and 4, momentum_adv_opt 3) is the same case and is
    refused by the tables.
    """
    from woof.core.advection import scalar_horizontal_order
    for option, value in (("h_mom_adv_order", int(getattr(cfg, "h_mom_adv_order", 5))),
                          ("h_sca_adv_order", scalar_horizontal_order(cfg))):
        if value != 5:
            raise RefusedOption(f"{option}={value} is not supported by {where} "
                                "(supported: 5: fifth-order horizontal advection)")


def check_config(cfg) -> None:
    """Raise :class:`RefusedOption` naming the first option outside :data:`SUITE`.

    The radiation streams are read as the engine reads them
    (``woof.config.radiation_scheme_ids``): ``ra_physics=4`` with the split
    pair left at -1 is RTE+RRTMGP on both streams, the spelling the
    WRF-input door gives a real case.
    """
    for option, (allowed, what) in SUITE.items():
        value = getattr(cfg, option, None)
        if option in ("ra_lw_physics", "ra_sw_physics"):
            from woof.config import radiation_scheme_ids
            value = radiation_scheme_ids(cfg)[0 if option == "ra_lw_physics" else 1]
        if value not in allowed:
            why = NO_DERIVATIVE.get((option, value))
            raise RefusedOption(
                f"{option}={value!r} is not supported by the regional adjoint "
                f"(supported: {', '.join(repr(a) for a in allowed)}: {what})" + (f": {why}" if why else ""))
    refuse_horizontal_orders(cfg)
    refuse_gfs_v17_words(cfg)
    if getattr(cfg, "cloud_shadow_3d", 0):
        raise RefusedOption(
            "cloud_shadow_3d=1 is not supported by the regional adjoint: its step would differentiate the "
            "column shortwave while the forecast's land saw the moved shadow. The shadow operator's own "
            "derivative is woof.ad.physics_options.shadow_adjoint (docs/physics-options.md)")
    if getattr(cfg, "open_x", False) or getattr(cfg, "open_y", False):
        raise RefusedOption("open lateral boundaries are not supported by the regional adjoint "
                            "(supported: specified boundaries)")


def check_state(state) -> None:
    """Refuse a state with sea ice: ``ice_step`` and ``ice_precipitation`` have no adjoint."""
    fields = getattr(getattr(state, "physics", None), "fields", None) or {}
    xice = fields.get("xice")
    if xice is not None and float(xice.max()) > 0.0:
        raise RefusedOption("sea ice is present (xice > 0): the sea-ice kernels ice_step and "
                            "ice_precipitation have no adjoint, so the regional adjoint refuses this case")


#: The engine launches kernels named so only on a step that calls radiation (RTE+RRTMGP).
RADIATION_CALL_PREFIX = "rrtmgp_"

#: ``Adjoint(<switch>=...)`` for each name in ``HELD_SWITCHES``: ``"exact"`` (the default) differentiates
#: the scheme as it runs; ``"held"`` holds it at its value along the recorded forward.  A held switch is an
#: approximation of the derivative, opt-in and experimental (docs/adjoint.md, "Held switches"); the forward
#: forecast is the same either way.
HELD = ("exact", "held")

#: What each held switch holds (also the text of ``Adjoint.info["held"]``).
HELD_SWITCHES = {
    "pbl_top": ("the YSU boundary-layer top and what is diagnosed from it: its height, the diffusivity "
                "profiles, the entrainment and countergradient terms and the convective drag factor; "
                "the implicit vertical diffusion and the surface fluxes stay exact"),
    "cloud_top_mixing": "the YSU top-down (cloud-top radiative) mixing terms",
    "limiters": ("the positive-definite advection limiter's renormalisation factor (pd_renorm_apply); the "
                 "6th-order filter stays exact"),
    "microphysics": ("Thompson microphysics: its change to the model fields over each call is held, so its "
                     "tangent is the identity on those fields, and every other output it writes is held at "
                     "its value"),
    "radiation": "RTE+RRTMGP: every output of a radiation call (the heating and fluxes) is held at its value",
}

#: ``Adjoint(checkpoints=...)``: where the checkpoint schedule's stored states live: ``"card"`` (the
#: default) or ``"host"`` (host memory the card reads directly, with the gradient carried between steps; the same gradient, byte for byte).
CHECKPOINTS = ("card", "host")

#: Kernel-name prefixes each held scheme covers (the kernels its call launches).
HELD_PREFIXES = {"microphysics": ("thompson_",), "radiation": ("rrtmgp_", "rls_")}

def refuse_held_limiter_alone(held) -> None:
    """Refuse ``limiters="held"`` unless ``microphysics="held"`` is asked for too.

    THE BREAKAGE THIS PREVENTS: in a cell the positive-definite limiter limits, its exact renormalisation factor is
    what makes the cell's own outflow leave nothing, whatever the start; held, it leaves the cell a tangent where the
    forward leaves no mass, and Thompson's exact derivative at a near-zero mass multiplies that tangent without
    bound.  Over 60 steps of ``storm32`` (double) the gradient reached 3.7e33 in ``qi`` and 3.0e26 in ``thp``, where
    the exact one is at most 6.5e2 and 1.1e-3; over 15 minutes of ``storm192`` (``--held pbl_top,limiters``) it had
    no finite value in single precision and reached 1e41 to 1e57 in double.  With microphysics held as well, the
    held limiter moves the largest value of each field by under 2 per cent (``qi`` 1.06e2 against 1.07e2, ``thp``
    0.811 against 0.812), so that pair runs; but held microphysics is no cure: over the same window the check read
    a gradient with microphysics held (limiter held or not) at 0.02 of the forecast's change, and the exact one at
    0.98.  So the message points to the exact limiter, never to holding microphysics.  The repair is in the held
    limiter itself (a cell the factor empties keeps a zero tangent), in the hash-pinned
    ``families/acoustic_adv/pd_advection_ad.py``.
    """
    held = tuple(held or ())
    if "limiters" in held and "microphysics" not in held:
        raise RefusedOption(
            "limiters='held' needs microphysics='held' as well: with the limiter held and Thompson exact, the "
            "tangent the held renormalisation factor leaves in cells the forward empties is multiplied by "
            "Thompson's derivative at near-zero mass and the gradient grows without bound (storm32 over 60 steps: "
            "3.7e33 in qi where the exact gradient is at most 6.5e2; docs/adjoint.md, 'Held switches'). Keep the "
            "limiter exact (the default): over that window the exact gradient held (the forecast's J moved 0.98 "
            "times what it predicted), and one with microphysics held read 0.02")


def held_radiation_steps(called) -> list[int]:
    """Window steps (from 0) that reuse heating from a radiation call made at an earlier step of the window.

    Reported in ``Adjoint.info["held_radiation_steps"]``; such a window runs like any other, its gradient carried
    back through the held heating to the call that made it (docs/adjoint.md, "Held radiation").
    ``called[i]`` says whether window step ``i`` called radiation.  A step
    before the window's first call holds heating from before the window, which
    is not this case.
    """
    out, seen = [], False
    for i, c in enumerate(called):
        if c:
            seen = True
        elif seen:
            out.append(i)
    return out


#: kernel -> the domain feature or option that makes the engine launch it (for the stop message)
_KERNEL_FEATURES = {
    "advance_mu_th_msf": "the domain has map factors other than 1 (a map-projected domain)",
    "advance_w_phi_msf": "the domain has map factors other than 1 (a map-projected domain)",
    "rrtmgp_prepare_sw_inputs_fp64": "the shortwave call's cosine of the solar zenith angle is float64 "
                                     "(a real-date radiation call)",
    "ice_step": "sea ice is present", "ice_precipitation": "sea ice is present",
}


def kernel_feature(func_name: str) -> str:
    """The domain feature or option that brings ``func_name`` into a run, as far as it is known."""
    feat = _KERNEL_FEATURES.get(func_name)
    if feat is None and func_name.endswith("_msf"):
        feat = "the domain has map factors other than 1 (a map-projected domain)"
    return feat or "an option, domain feature or code path outside the supported suite"


def no_handler_message(module: str, func_name: str, side: str = "adjoint") -> str:
    """The one line a stop prints: the kernel, and the feature that brought it in."""
    return (f"kernel {module}::{func_name} has no {side} handler in woof.ad.regional, so the "
            f"{side} stops here rather than run on without its derivative; the engine launched it "
            f"because {kernel_feature(func_name)}")


def option_value(cfg, option):
    """The value the run uses for ``option``.

    The radiation pair is read through the engine's own resolver, as
    :func:`check_config` reads it: ``-1/-1``
    (the spelling the WRF-input door writes) means "the ``ra_physics``
    aggregate on both streams", so a real-data run with ``ra_physics = 4``
    is RTE+RRTMGP although its split options read -1.
    """
    if option in ("ra_lw_physics", "ra_sw_physics"):
        try:
            from woof.config import radiation_scheme_ids
            lw, sw = radiation_scheme_ids(cfg)
            return lw if option == "ra_lw_physics" else sw
        except (ImportError, ValueError, AttributeError, TypeError):
            pass
    return getattr(cfg, option, None)


# --- Names of 3.0.19, kept for programs that import them ---
HELD_RADIATION = ("refuse", "allow")


def note_held_radiation(called) -> None:
    """Says nothing: a window that holds its heating runs like any other (docs/adjoint.md, 'Held radiation')."""


def refuse_held_radiation(called) -> None:
    """Refuses nothing: a window that holds its heating runs like any other (docs/adjoint.md, 'Held radiation')."""
