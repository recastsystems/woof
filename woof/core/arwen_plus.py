"""WOOF-ArWen+: fused fast paths for one regional domain on one card (``ARWEN_PLUS=1``).

EXPERIMENTAL, opt-in, off by default.  With the switch off no line of this family runs: every caller asks
:func:`on` first and takes its ordinary path, and no kernel source is composed differently.

WHAT IT TURNS ON.  ``ARWEN_PLUS=1`` (or ``--arwen-plus``) turns on the parts of :data:`PARTS` and, as
:func:`activate` does it at a forecast's door, ``WOOF_FWD_SPEED_ALL=1`` (docs/regional-fast.md).  A part is
turned off by name with ``=0``; set to ``1`` without ``ARWEN_PLUS`` it does nothing.

WHAT IT RUNS ON.  One specified domain on one card, with the HRRR family's physics (:data:`SUITE`).
:func:`validate_experiment` refuses everything else by name before anything is fetched or prepared, because
the fused kernels hold no other configuration's terms.

THE ENGINE'S FIXES.  Most kernels here are composed from the engine's own kernel text at load, so a fix made
there is in them.  The ones written out by hand (the GSD 4.1 boundary layer, woof.core.arwen_plus_mynn, and the
dynamics' fused sweeps) carry the corrections their ordinary twins have; tests/test_arwen_plus_gpu.py runs each beside
its ordinary twin on a card.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

ENV = "ARWEN_PLUS"
OPTION = "--arwen-plus"

#: The commands that take :data:`OPTION`.
COMMANDS = ("go", "run", "sim", "resume")

#: The parts ``ARWEN_PLUS=1`` turns on; each is turned off by its own name set to 0.
PARTS = {
    "ARWEN_PLUS_ADVECTION": "momentum and theta advection in two launches a stage",
    "ARWEN_PLUS_MIXING": "horizontal Smagorinsky mixing and the sixth-order filter in one pass",
    "ARWEN_PLUS_RK3_SLOW": "the slow tendencies, the held tendencies and the small-step finish, fused",
    "ARWEN_PLUS_ACOUSTIC": "the acoustic step without register spills, and its mean mass fluxes",
    "ARWEN_PLUS_TEMPO": "TEMPO v3.2.5 in binary32 with dry columns skipped",
    "ARWEN_PLUS_MYNN": "the GSD 4.1 MYNN boundary layer in binary32 with fused launches",
    "ARWEN_PLUS_RADIATION": "the legacy RRTMG longwave's and HAILCAST's math library in binary32",
    "ARWEN_PLUS_LAND": "RUC's fused land step compiled for a lower register count",
}

#: Other experimental switches a run cannot have beside this one, and what would break.
CONFLICTS = {
    "WOOF_RK3_GRAPH": "its replay reads the step length from a device buffer that the fused kernels do not read",
    "WOOF_MYNN_W30": "its boundary layer is another transport solve, which the fused MYNN would replace",
    "WOOF_MICRO_W30": "its TEMPO is another source, which the fused TEMPO would replace",
    "WOOF_STORM_SCALE_FAST": "the fused steps hold no term for physics kept between steps",
    "WOOF_MULTIRATE_PHYSICS": "the fused steps hold no term for physics kept between steps",
}

_TRUTHY = frozenset(("1", "true", "yes", "on"))
_FALSY = frozenset(("0", "false", "no", "off"))


def _word(name: str, environ=None) -> bool | None:
    raw = (os.environ if environ is None else environ).get(name, "").strip().lower()
    if not raw:
        return None
    if raw in _TRUTHY:
        return True
    if raw in _FALSY:
        return False
    raise ValueError(f"{name} takes 1 or 0, got {raw!r}")


def requested(environ=None) -> bool:
    """``ARWEN_PLUS`` is set on (reads the environment only)."""
    return _word(ENV, environ) is True


def on(part: str) -> bool:
    """Whether this launch takes ``part``'s fused path.

    False, with no word said, with the switch off, with the part set to 0, under strict numerics or WRF-exact,
    and while the regional adjoint's tape or seams are attached (the tape has no rules for these kernels).  A
    forecast asked to run strict with the switch on never gets here: its door refuses it
    (:func:`woof.core.regional_speed.door`).
    """
    if not os.environ.get(ENV):
        return False
    if not requested() or _word(part) is False:
        return False
    from woof.core import regional_speed
    return not (regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict"
                or regional_speed._adjoint_attached())


def activate() -> None:
    """At a forecast's door: ``ARWEN_PLUS=1`` brings ``WOOF_FWD_SPEED_ALL=1`` with it unless that is set."""
    if requested() and not os.environ.get("WOOF_FWD_SPEED_ALL", "").strip():
        os.environ["WOOF_FWD_SPEED_ALL"] = "1"


def add_argument(parser) -> None:
    """Register :data:`OPTION` on a forecast command."""
    parser.add_argument(
        OPTION, action="store_true", dest="arwen_plus",
        help="EXPERIMENTAL: WOOF-ArWen+, the fused fast paths for one domain on one card with the HRRR family's "
             "physics; other configurations are refused by name before anything is fetched "
             "(docs/arwen-plus.md). The same as ARWEN_PLUS=1. Off by default")


def take_argument(args) -> None:
    if getattr(args, "arwen_plus", False):
        os.environ[ENV] = "1"


@contextmanager
def environment_scope():
    """Give back what one command's option or :func:`activate` set, so the next command in this process is its
    own."""
    names = (ENV, "WOOF_FWD_SPEED_ALL")
    before = {name: os.environ.get(name) for name in names}
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def refuse_command(command: str) -> None:
    """``woof ensemble`` and ``woof branch`` run several members or cases in shared launches."""
    if requested() and command in ("ensemble", "branch"):
        raise ValueError(f"{ENV}=1 does not run with woof {command}: its members share launches that have no "
                         f"fused form; unset {ENV}")


def plan_words() -> list[str]:
    """The switch words a saved kernel plan is filed under; none with the switch off."""
    if not requested():
        return []
    return [f"{name}={value}" for name in (ENV, *PARTS)
            if (value := os.environ.get(name, "").strip())]


def refuse_conflicts(environ=None) -> None:
    """Refuse a switch of :data:`CONFLICTS` set beside this one, by name."""
    if not requested(environ):
        return
    env = os.environ if environ is None else environ
    for name, why in CONFLICTS.items():
        if env.get(name, "").strip().lower() in _TRUTHY:
            raise ValueError(f"{ENV}=1 does not run with {name}=1: {why}; unset one of them")


#: What the fused kernels hold: ``key: (accepted values, what reads it)``.  Every other value is refused by name.
SUITE = {
    "mp_physics": ((28, 900), "microphysics: Thompson aerosol-aware (28) or TEMPO (900)"),
    "bl_pbl_physics": ((5,), "boundary layer: MYNN (5)"),
    "bl_mynn_version": (("gsd_41",), "the MYNN of the HRRR recipes, GSD 4.1"),
    "sf_sfclay_physics": ((5,), "surface layer: MYNN (5)"),
    "sf_surface_physics": ((3,), "land: RUC (3)"),
    "cu_physics": ((0,), "no cumulus scheme"),
    "diff_opt": ((2,), "mixing on model surfaces, full form (2)"),
    "km_opt": ((4,), "two-dimensional Smagorinsky (4)"),
    "h_sca_adv_order": ((5,), "fifth-order horizontal advection"),
    "h_mom_adv_order": ((5,), "fifth-order horizontal advection"),
    "use_theta_m": ((0, False), "dry potential temperature"),
    "chem_sets": (("",), "no chemistry or smoke"),
    "bl_mynn_mixscalars": ((0,), "MYNN mixes no number concentrations itself"),
    "bl_mynn_tkeadvect": ((False, 0), "MYNN turbulence energy is not advected"),
}


def _run_of(domain):
    return getattr(domain, "run", domain)


def unsupported(exp) -> list[str]:
    """What ``exp`` asks for that WOOF-ArWen+ has no fused form of, one phrase each; ``[]`` when it runs."""
    domains = tuple(getattr(exp, "domains", ()))
    said = []
    if len(domains) != 1:
        said.append(f"{len(domains)} domains (one domain without nests)")
    if getattr(getattr(exp, "devices", None), "enabled", False):
        said.append("[devices] (one card)")
    if getattr(getattr(exp, "tiles", None), "enabled", False) or any(
            getattr(getattr(dc, "tiles", None), "enabled", False) for dc in domains):
        said.append("[tiles] (the whole domain on the card)")
    for dc in domains[:1]:
        run = _run_of(dc)
        if getattr(run, "nested", False) or not getattr(run, "specified", False):
            said.append("boundaries other than specified ones")
        if getattr(run, "dfi_opt", 0):
            said.append("dfi_opt (no digital-filter start)")
        for key, (values, what) in SUITE.items():
            value = getattr(run, key, values[0])
            if value not in values:
                said.append(f"{key} = {value!r} ({what})")
        if getattr(run, "mp_physics", None) == 900:
            if getattr(run, "tempo_version", "v3.2.5") != "v3.2.5":
                said.append(f"tempo_version = {run.tempo_version!r} (TEMPO v3.2.5)")
            if getattr(run, "tempo_precision", "auto") == "mixed":
                said.append("tempo_precision = 'mixed' (TEMPO in binary32)")
    return said


def scratch_slots(cfg) -> dict[str, tuple[int, ...]]:
    """The fused steps' work planes on one domain, for the memory estimate; ``{}`` with the switch off."""
    if not requested():
        return {}
    nz, ny, nx = int(cfg.nz), int(cfg.ny), int(cfg.nx)
    mass, u, v, w = (nz, ny, nx), (nz, ny, nx + 1), (nz, ny + 1, nx), (nz + 1, ny, nx)
    slots = {}
    if on("ARWEN_PLUS_RK3_SLOW"):
        slots.update(arwen_plus_fix_ru=u, arwen_plus_fix_rv=v, arwen_plus_fix_rw=w, arwen_plus_fix_rth=mass)
    if on("ARWEN_PLUS_MIXING") and cfg.diff_opt == 2 and cfg.km_opt == 4:
        slots.update(arwen_plus_phiw=w, arwen_plus_rho3d=mass, arwen_plus_m0=mass, arwen_plus_m1=mass,
                     arwen_plus_m2=mass, arwen_plus_t12=(nz, ny + 1, nx + 1), arwen_plus_cx=u,
                     arwen_plus_zfx=u, arwen_plus_cy=v, arwen_plus_zfy=v)
    if on("ARWEN_PLUS_MYNN") and getattr(cfg, "scalar_pblmix", 0) and cfg.mp_physics != 28:
        from woof.config import scalar_pblmix_species
        names = tuple(scalar_pblmix_species(cfg))
        if names:
            slots.update({f"arwen_plus_pblmix_{name}": mass for name in (*names, "tria", "trib", "tric", "rhs")})
    return slots


#: Bytes of column and work storage the fused TEMPO holds for one column, per level (measured on the card at 50
#: levels, tests/test_arwen_plus_gpu.py).
TEMPO_COLUMN_BYTES_PER_LEVEL = 719


def tempo_work_bytes(cfg) -> int:
    """What the fused TEMPO borrows of the transient block for ``cfg``'s domain; 0 where it does not run."""
    if getattr(cfg, "mp_physics", None) != 900 or not on("ARWEN_PLUS_TEMPO"):
        return 0
    # The runtime takes at most its work block (woof.core.arwen_plus_tempo._default_work_bytes: 5.5 GiB at most).
    return min((int(cfg.ny) * int(cfg.nx) + 64) * (int(cfg.nz) + 2) * TEMPO_COLUMN_BYTES_PER_LEVEL, 11 << 29)


def validate_experiment(exp) -> None:
    """The door's check with the configuration in hand: refuse by name what WOOF-ArWen+ does not hold."""
    if not requested():
        return
    refuse_conflicts()
    from woof.core import regional_speed
    if regional_speed._adjoint_attached():
        raise ValueError(f"{ENV}=1 has no adjoint: a run with the regional adjoint attached takes the ordinary "
                         f"kernels; unset {ENV}")
    from woof.ensemble.runtime_context import current_session
    if current_session() is not None:
        raise ValueError(f"{ENV}=1 does not run in an ensemble: its members share launches that have no fused "
                         f"form; unset {ENV}")
    said = unsupported(exp)
    if said:
        raise ValueError(f"{ENV}=1 does not run this forecast: {'; '.join(said)}. The words in brackets are what "
                         f"it runs (docs/arwen-plus.md); unset {ENV} to run it as configured")
