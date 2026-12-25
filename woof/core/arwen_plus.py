"""WOOF-ArWen+: fused fast paths for regional domains (``ARWEN_PLUS=1``, and the default of fast numerics).

EXPERIMENTAL, opt-in, off by default.  With the switch off no line of this family runs: every caller asks
:func:`on` first and takes its ordinary path, and no kernel source is composed differently.

WHAT IT TURNS ON.  ``ARWEN_PLUS=1`` (or ``--arwen-plus``) turns on the parts of :data:`PARTS` and, as
:func:`activate` does it at a forecast's door, ``WOOF_FWD_SPEED_ALL=1`` (docs/regional-fast.md).  A part is
turned off by name with ``=0``; set to ``1`` without ``ARWEN_PLUS`` it does nothing.

WHAT IT RUNS ON.  Each domain of a run, nests included, takes the parts its own configuration allows
(:data:`PART_SUITE`): the dynamics' parts whatever its physics, a physics part where the domain runs that scheme.
What a domain does not take runs the ordinary kernel, and the run prints one line a domain saying which.  A run that
no part holds (:func:`unsupported`) is ordinary throughout; asked for by name it is refused before anything is
fetched or prepared.  A card's slab under ``[devices]`` and a tile under ``[tiles]`` step a window that carries a whole
step's halo, so the fused step runs in the window as it runs on a domain; no fused kernel reads further than the
ordinary ones it replaces.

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
COMMANDS = ("go", "run", "sim", "resume", "branch", "ensemble")

#: The parts ``ARWEN_PLUS=1`` turns on; each is turned off by its own name set to 0.
PARTS = {
    "ARWEN_PLUS_ADVECTION": "momentum and theta advection in two launches a stage",
    "ARWEN_PLUS_MIXING": "horizontal Smagorinsky mixing and the sixth-order filter in one pass",
    "ARWEN_PLUS_RK3_SLOW": "the slow tendencies, the held tendencies and the small-step finish, fused",
    "ARWEN_PLUS_ACOUSTIC": "the acoustic step without register spills, and its mean mass fluxes",
    "ARWEN_PLUS_SCALARS": "moisture and the other scalars transported several to a launch",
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

#: What a door writes in ``ARWEN_PLUS`` when the run takes it because nothing was set.
DEFAULT_WORD = "default"

#: The most scalars whose lateral tendency the packed transport holds; a domain with more keeps the ordinary route.
SCALAR_FRAMES = 16

_SETTLED: list[str] = []
_DOMAINS: list[str] = []
_MEMBERS: list[bool] = []
_SAID: set[str] = set()

_TRUTHY = frozenset(("1", "true", "yes", "on"))
_FALSY = frozenset(("0", "false", "no", "off"))


def _word(name: str, environ=None) -> bool | None:
    raw = (os.environ if environ is None else environ).get(name, "").strip().lower()
    if not raw:
        return None
    if raw in _TRUTHY or (name == ENV and raw == DEFAULT_WORD):
        return True
    if raw in _FALSY:
        return False
    raise ValueError(f"{name} takes 1 or 0, got {raw!r}")


def asked(environ=None) -> bool:
    """``ARWEN_PLUS`` was set on by name (or by ``--arwen-plus``), not by a door's default."""
    return ((os.environ if environ is None else environ).get(ENV, "").strip().lower()) in _TRUTHY


def default_reasons(exp) -> list[str]:
    """Why a run with nothing set does not take WOOF-ArWen+; ``[]`` when it does."""
    said = [f"{name}=1 is set" for name in CONFLICTS if os.environ.get(name, "").strip().lower() in _TRUTHY]
    from woof.ensemble.runtime_context import current_session
    if current_session() is not None and not _MEMBERS:
        said.append("members that share packed launches")
    return said + unsupported(exp)


def _hosts_members() -> bool:
    """This process runs an ensemble's members and :func:`settle_members` has decided for them all."""
    return bool(_MEMBERS)


def settle_members(experiments, *, packed) -> None:
    """One decision for every member a process hosts, before any is priced or started.

    Members run in threads of one process and the switch is the process's, so a member that decided for itself could
    turn the parts off in the middle of another's step.  ``packed`` members (woof.ensemble.batch_moist_dycore) step
    in launches of their own and take none of these parts; it is a function where finding out reads every member's
    settings, called only when a decision needs it."""
    _MEMBERS.clear()
    _SETTLED.clear()
    from types import SimpleNamespace
    experiments = list(experiments)


    def reasons():
        if packed() if callable(packed) else packed:
            return ["members that share packed launches"]
        return list(dict.fromkeys(phrase for exp in experiments for phrase in unsupported(exp)))

    if asked():
        refuse_conflicts()
        said = reasons()
        if said:
            raise ValueError(f"{ENV}=1 does not run this ensemble: {'; '.join(said)}. The words in brackets are what "
                             f"it runs (docs/arwen-plus.md); unset {ENV} to run it as configured")
    elif _word(ENV) is False:
        return
    else:
        os.environ.pop(ENV, None)
        from woof.core import regional_speed
        if not regional_speed.fast_defaults_active() or regional_speed._adjoint_attached():
            return
        said = reasons() + [f"{name}=1 is set" for name in CONFLICTS if os.environ.get(name, "").strip().lower() in _TRUTHY]
        if said:
            _SETTLED[:] = said
            _MEMBERS.append(False)
            say_not_used("; ".join(said))
            return
        os.environ[ENV] = DEFAULT_WORD
    _MEMBERS.append(True)
    _settle_parts(SimpleNamespace(domains=[dc for exp in experiments for dc in getattr(exp, "domains", ())]))


def hosts_members(function):
    """Decorates the call that hosts an ensemble: what :func:`settle_members` decided in it ends with it."""
    import functools

    @functools.wraps(function)
    def hosted(*args, **kwargs):
        off = set(_RUN_OFF)
        with environment_scope():
            try:
                return function(*args, **kwargs)
            finally:
                _MEMBERS.clear()
                _RUN_OFF.clear()
                _RUN_OFF.update(off)
    return hosted


def settle_default(exp) -> None:
    """At a forecast's door, with ``ARWEN_PLUS`` unset: on where its kernels hold the configuration.

    Elsewhere the run takes the binary32 parts of docs/regional-fast.md, and one line says why; no run is refused
    for it.  The decision is the word ``default`` in ``ARWEN_PLUS``, so the processes this one starts inherit it,
    and each door decides again for its own configuration."""
    if _word(ENV) is False or asked():
        return
    if _hosts_members():
        if _MEMBERS[0]:
            say_domains(exp)
        return
    from woof.ensemble.runtime_context import current_session
    if current_session() is not None:
        # An ensemble's outer door, before its members' inputs exist: settle_members decides for them and says it.
        return
    os.environ.pop(ENV, None)
    from woof.core import regional_speed
    if not regional_speed.fast_defaults_active() or regional_speed._adjoint_attached():
        return
    said = default_reasons(exp)
    _SETTLED[:] = said
    if not said:
        os.environ[ENV] = DEFAULT_WORD
        _settle_parts(exp)
        say_domains(exp)
        return
    say_not_used("; ".join(said))


def say_not_used(why: str) -> None:
    if why in _SAID:
        return
    _SAID.add(why)
    import sys
    print(f"note: WOOF-ArWen+ is not used by this run: {why}. It takes the other binary32 fast parts "
          "(docs/arwen-plus.md)", file=sys.stderr, flush=True)


@contextmanager
def priced_for(exp):
    """The memory estimate of ``exp`` counts the work planes the run will hold, without saying the decision."""
    if _hosts_members():
        yield
        return
    before, off = os.environ.get(ENV), set(_RUN_OFF)
    if _word(ENV) is not False and not asked():
        from woof.core import regional_speed
        os.environ.pop(ENV, None)
        if regional_speed.fast_defaults_active() and not default_reasons(exp):
            os.environ[ENV] = DEFAULT_WORD
    if requested():
        _settle_parts(exp)
    try:
        yield
    finally:
        _RUN_OFF.clear()
        _RUN_OFF.update(off)
        os.environ.pop(ENV, None) if before is None else os.environ.__setitem__(ENV, before)


def default_record(environ=None) -> dict:
    """What a run's report says: WOOF-ArWen+ on, or why not."""
    if requested(environ):
        return {"on": True, "domains": list(_DOMAINS)} if _DOMAINS else {"on": True}
    return {"on": False, "why": list(_SETTLED)} if _SETTLED else {"on": False}


def requested(environ=None) -> bool:
    """``ARWEN_PLUS`` is set on (reads the environment only)."""
    return _word(ENV, environ) is True


def on(part: str, cfg=None) -> bool:
    """Whether this launch takes ``part``'s fused path: on the domain ``cfg`` configures when it is given (every
    launch of the dynamics gives it), for the run's modules and shared work planes when it is not.

    False, with no word said, with the switch off, with the part set to 0, under strict numerics or WRF-exact,
    and while the regional adjoint's tape or seams are attached (the tape has no rules for these kernels).  A
    forecast asked to run strict with the switch on never gets here: its door refuses it
    (:func:`woof.core.regional_speed.door`).
    """
    if not os.environ.get(ENV):
        return False
    if not requested() or _word(part) is False or part in _RUN_OFF:
        return False
    if cfg is not None and not holds(part, cfg):
        return False
    from woof.core import regional_speed
    return not (regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict"
                or regional_speed._adjoint_attached())


def activate() -> None:
    """At a forecast's door: ``ARWEN_PLUS=1`` brings ``WOOF_FWD_SPEED_ALL=1`` with it unless that is set."""
    if asked() and not os.environ.get("WOOF_FWD_SPEED_ALL", "").strip():
        os.environ["WOOF_FWD_SPEED_ALL"] = "1"


def add_argument(parser) -> None:
    """Register :data:`OPTION` on a forecast command."""
    parser.add_argument(
        OPTION, action="store_true", dest="arwen_plus",
        help="EXPERIMENTAL: WOOF-ArWen+, the fused fast paths, on every domain whose configuration they hold; a run "
             "they hold no part of is refused by name before anything is fetched "
             "(docs/arwen-plus.md). The same as ARWEN_PLUS=1")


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
    """No forecast command is refused: an ensemble decides for its members together (:func:`settle_members`), and
    ``woof branch`` is one trajectory.  Kept for its callers."""


def plan_words() -> list[str]:
    """The switch words a saved kernel plan is filed under; none with the switch off."""
    if not requested():
        return []
    return [f"{name}={value}" for name in (ENV, *PARTS)
            if (value := os.environ.get(name, "").strip())]


def refuse_conflicts(environ=None) -> None:
    """Refuse a switch of :data:`CONFLICTS` set beside this one, by name."""
    if not asked(environ):
        return
    env = os.environ if environ is None else environ
    for name, why in CONFLICTS.items():
        if env.get(name, "").strip().lower() in _TRUTHY:
            raise ValueError(f"{ENV}=1 does not run with {name}=1: {why}; unset one of them")


#: What every part needs of a run: ``key: (accepted values, what reads it)``.  Another value on any domain keeps the
#: whole run on the ordinary kernels.
RUN_SUITE = {
    "use_theta_m": ((0, False), "dry potential temperature"),
    "chem_sets": (("",), "no chemistry or smoke"),
}

#: The parts that step the dynamics: they read no physics scheme.
DYNAMICS = ("ARWEN_PLUS_ADVECTION", "ARWEN_PLUS_MIXING", "ARWEN_PLUS_RK3_SLOW", "ARWEN_PLUS_ACOUSTIC",
            "ARWEN_PLUS_SCALARS")

_FIFTH = ((5,), "fifth-order horizontal advection")


class _Other:
    """Every value but the ones named."""

    def __init__(self, *values):
        self.values = values

    def __contains__(self, value):
        return value not in self.values


#: What each part holds, in the words of :data:`RUN_SUITE`.  A domain with another value runs that part's ordinary
#: kernels.
PART_SUITE = {
    "ARWEN_PLUS_ADVECTION": {"h_sca_adv_order": _FIFTH, "h_mom_adv_order": _FIFTH},
    "ARWEN_PLUS_MIXING": {
        "diff_opt": ((2,), "mixing on model surfaces, full form (2)"),
        "km_opt": ((4,), "two-dimensional Smagorinsky (4)"),
        "bl_pbl_physics": (_Other(0), "a boundary-layer scheme"),
        "damp_opt": ((0, 3), "no diffusive upper damping layer (damp_opt 0 or 3)")},
    "ARWEN_PLUS_RK3_SLOW": {"h_sca_adv_order": _FIFTH},
    "ARWEN_PLUS_ACOUSTIC": {},
    "ARWEN_PLUS_SCALARS": {
        "h_sca_adv_order": _FIFTH,
        "v_sca_adv_order": ((3, 5), "third- or fifth-order vertical advection"),
        "moist_adv_opt": ((1, 3, 4), "positive-definite or WENO moisture transport (1, 3, 4)"),
        "zadvect_implicit_variant": (("wrf_471",), "WRF 4.7.1's implicit vertical advection, where it is on"),
        "cu_physics": (_Other(16), "no cumulus scheme that reads the limited moisture tendency")},
    "ARWEN_PLUS_TEMPO": {
        "mp_physics": ((900,), "TEMPO (900)"),
        "tempo_version": (("v3.2.5",), "TEMPO v3.2.5"),
        "tempo_precision": (_Other("mixed"), "TEMPO in binary32")},
    "ARWEN_PLUS_MYNN": {
        "bl_pbl_physics": ((5,), "MYNN (5)"),
        "bl_mynn_version": (("gsd_41",), "the MYNN of the HRRR recipes, GSD 4.1"),
        "bl_mynn_mixscalars": ((0,), "MYNN mixes no number concentrations itself"),
        "bl_mynn_tkeadvect": ((False, 0), "MYNN turbulence energy is not advected")},
    "ARWEN_PLUS_RADIATION": {
        "ra_lw_physics": ((4,), "RRTMG (4)"),
        "ra_rrtmg_variant": (("rrtmg_legacy",), "the legacy RRTMG")},
    "ARWEN_PLUS_LAND": {"sf_surface_physics": ((3,), "RUC (3)")},
}

#: How the one line a domain gets names each part, and the physics a part belongs to.
_SHORT = {
    "ARWEN_PLUS_ADVECTION": "advection", "ARWEN_PLUS_MIXING": "mixing", "ARWEN_PLUS_RK3_SLOW": "slow tendencies",
    "ARWEN_PLUS_ACOUSTIC": "acoustic step", "ARWEN_PLUS_SCALARS": "scalar transport", "ARWEN_PLUS_TEMPO": "TEMPO", "ARWEN_PLUS_MYNN": "MYNN",
    "ARWEN_PLUS_RADIATION": "longwave", "ARWEN_PLUS_LAND": "RUC land",
}
_PHYSICS = (("mp_physics", "microphysics", ("ARWEN_PLUS_TEMPO",)),
            ("cu_physics", "cumulus", ()),
            ("bl_pbl_physics", "boundary layer", ("ARWEN_PLUS_MYNN",)),
            ("sf_surface_physics", "land", ("ARWEN_PLUS_LAND",)),
            ("ra_lw_physics", "longwave", ("ARWEN_PLUS_RADIATION",)))

#: Parts whose modules and work planes are the run's, not a domain's: one domain that runs the scheme in a form the
#: part does not hold turns the part off for every domain (:func:`_settle_parts`).
_RUN_WIDE = {"ARWEN_PLUS_MYNN": ("bl_pbl_physics", "bl_mynn_version")}
_RUN_OFF: set[str] = set()


def _run_of(domain):
    return getattr(domain, "run", domain)


def _misses(rows, run) -> list[str]:
    """The values of ``run`` that ``rows`` do not accept, one phrase each."""
    said = []
    for key, (values, what) in rows.items():
        value = getattr(run, key, None)
        if value is not None and value not in values:
            said.append(f"{key} = {value!r} (it takes {what})")
    return said


def holds(part: str, cfg) -> bool:
    """Whether ``part`` has the terms of the domain ``cfg`` configures."""
    run = _run_of(cfg)
    for key, (values, _what) in PART_SUITE[part].items():
        value = getattr(run, key, None)
        if value is not None and value not in values:
            return False
    return True


def _settle_parts(exp) -> None:
    """Turn off for the whole run the parts one of its domains runs in a form they do not hold."""
    _RUN_OFF.clear()
    for part, scheme in _RUN_WIDE.items():
        rows = PART_SUITE[part]
        for dc in getattr(exp, "domains", ()):
            run = _run_of(dc)
            if all(getattr(run, key, None) in rows[key][0] for key in scheme) and not holds(part, run):
                _RUN_OFF.add(part)


def unsupported(exp) -> list[str]:
    """Why no part of WOOF-ArWen+ runs in ``exp``, one phrase each; ``[]`` when it runs."""
    domains = tuple(getattr(exp, "domains", ()))
    said = []
    for dc in domains:
        run = _run_of(dc)
        if not (getattr(run, "nested", False) or getattr(run, "specified", False)):
            said.append("boundaries other than specified or nested ones")
        if getattr(run, "dfi_opt", 0):
            said.append("dfi_opt (no digital-filter start)")
        said.extend(_misses(RUN_SUITE, run))
    if domains and not said and not any(holds(part, dc) and _word(part) is not False
                                        for dc in domains for part in DYNAMICS):
        said.extend(phrase for part in DYNAMICS for phrase in _misses(PART_SUITE[part], _run_of(domains[0])))
    return list(dict.fromkeys(said))


def domain_line(dc) -> str:
    """One domain's line: the parts it takes, and what runs the ordinary kernels and why."""
    run = _run_of(dc)
    taken = [part for part in PARTS if _word(part) is not False and part not in _RUN_OFF and holds(part, run)]
    other = [f"{_SHORT[part]} ({', '.join(_misses(PART_SUITE[part], run)) or 'turned off'})"
             for part in DYNAMICS if part not in taken]
    for key, name, parts in _PHYSICS:
        value = getattr(run, key, 0)
        if value and not any(part in taken for part in parts):
            # The scheme's own part, when there is one: the values it does not hold, or the domain that holds it off.
            why = [phrase for part in parts if value in PART_SUITE[part][key][0]
                   for phrase in _misses(PART_SUITE[part], run)
                   or (["another domain runs it in another form"] if part in _RUN_OFF else ["turned off"])]
            other.append(f"{name} ({', '.join([f'{key} = {value}', *why])})")
    where = f"d{int(getattr(run, 'grid_id', 1) or 1):02d}, {float(getattr(run, 'dx', 0.0)) / 1000.0:g} km"
    words = ", ".join(_SHORT[part] for part in taken) or "nothing"
    return f"WOOF-ArWen+ on {where}: {words}" + (f"; ordinary kernels: {'; '.join(other)}" if other else "")


def say_domains(exp) -> None:
    """Print each domain's line once in this process, and keep it for the run's report."""
    import sys
    lines = [domain_line(dc) for dc in getattr(exp, "domains", ())]
    _DOMAINS[:] = lines
    for line in lines:
        if line not in _SAID:
            _SAID.add(line)
            print(f"note: {line} (docs/arwen-plus.md)", file=sys.stderr, flush=True)


def tile_bytes_per_cell(cfg) -> float:
    """What the fused steps' work planes add to a tile buffer, per cell of its window (tilestream.autoplan)."""
    from math import prod
    cells = int(cfg.nx) * int(cfg.ny) * int(cfg.nz)
    return 4.0 * sum(prod(shape) for shape in scratch_slots(cfg).values()) / cells if cells else 0.0


def scratch_slots(cfg) -> dict[str, tuple[int, ...]]:
    """The fused steps' work planes on one domain, for the memory estimate; ``{}`` with the switch off."""
    if not requested():
        return {}
    nz, ny, nx = int(cfg.nz), int(cfg.ny), int(cfg.nx)
    mass, u, v, w = (nz, ny, nx), (nz, ny, nx + 1), (nz, ny + 1, nx), (nz + 1, ny, nx)
    slots = {}
    if on("ARWEN_PLUS_RK3_SLOW", cfg):
        slots.update(arwen_plus_fix_ru=u, arwen_plus_fix_rv=v, arwen_plus_fix_rw=w, arwen_plus_fix_rth=mass)
    if on("ARWEN_PLUS_SCALARS", cfg) and getattr(cfg, "moist", False):
        # woof.core.scalar_pack: the lateral tendencies of a step in a packed frame, a row a forced scalar.
        rings = min(max(int(cfg.spec_zone), int(cfg.relax_zone)), (min(ny, nx) + 1) // 2)
        frame = sum(2 * max(nx - 2 * d, 0) + 2 * max(ny - 2 * d - 2, 0) for d in range(rings))
        slots["arwen_plus_scalar_frame"] = (SCALAR_FRAMES, nz, frame)
        if 3 in (cfg.moist_adv_opt, cfg.scalar_adv_opt):
            # WENO without a limiter has no face arrays of its own; its launches keep their results in these.
            from woof.core.scalar_pack import _shape, work_slots
            slots.update({slot: _shape(slot, mass) for slot in work_slots({3})})
    if on("ARWEN_PLUS_MIXING", cfg):
        slots.update(arwen_plus_phiw=w, arwen_plus_rho3d=mass, arwen_plus_m0=mass, arwen_plus_m1=mass,
                     arwen_plus_m2=mass, arwen_plus_t12=(nz, ny + 1, nx + 1), arwen_plus_cx=u,
                     arwen_plus_zfx=u, arwen_plus_cy=v, arwen_plus_zfy=v)
    # MYNN mixes mp_physics = 28's own species in its columns; every other pair takes the one factored solve.
    if (on("ARWEN_PLUS_MYNN") and getattr(cfg, "scalar_pblmix", 0)
            and not (cfg.mp_physics == 28 and cfg.bl_pbl_physics == 5)):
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
    if not on("ARWEN_PLUS_TEMPO", cfg):
        return 0
    # The runtime takes at most its work block (woof.core.arwen_plus_tempo._default_work_bytes: 5.5 GiB at most).
    return min((int(cfg.ny) * int(cfg.nx) + 64) * (int(cfg.nz) + 2) * TEMPO_COLUMN_BYTES_PER_LEVEL, 11 << 29)


def validate_experiment(exp) -> None:
    """The door's check with the configuration in hand.  With nothing set, WOOF-ArWen+ is taken where it holds the
    configuration (:func:`settle_default`); asked for by name, what it does not hold is refused by name."""
    if not asked():
        settle_default(exp)
        return
    refuse_conflicts()
    from woof.core import regional_speed
    if regional_speed._adjoint_attached():
        raise ValueError(f"{ENV}=1 has no adjoint: a run with the regional adjoint attached takes the ordinary "
                         f"kernels; unset {ENV}")
    if _hosts_members():
        say_domains(exp)
        return
    said = default_reasons(exp)
    if said:
        raise ValueError(f"{ENV}=1 does not run this forecast: {'; '.join(said)}. The words in brackets are what "
                         f"it runs (docs/arwen-plus.md); unset {ENV} to run it as configured")
    _settle_parts(exp)
    say_domains(exp)


# --- Names of 3.0.19, kept for programs that import them ---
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
