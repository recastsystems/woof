# SPDX-License-Identifier: Apache-2.0
"""Built-in cases for the regional adjoint: a table, one row per case.

``storm32`` is a 32 x 32 x 35 box at 3 km and 15 s on the supported suite
(Thompson, YSU, revised MM5 surface layer, Noah, RTE+RRTMGP, no cumulus,
``km_opt=4``, ``diff_6th_opt=2``, specified boundaries): the Weisman-Klemp
(1982) sounding and hodograph, flat ground, a warm bubble, initial cloud,
rain, ice, snow and graupel, mid-latitude rotation, a land and a water strip.
The window starts after ``spinup`` steps of the engine, so the state the
adjoint linearises about is one the model made (partial cloud included), not
the hand-built start.  It is an idealised case: no observed data go in.

``storm32-msf`` is storm32 on a map projection: map factors from 1.01 to
about 1.05 (a smooth field shaped like a Lambert conformal map's), so the
engine runs the map-factor kernels a real projected domain runs (among them
``advance_mu_th_msf`` and ``advance_w_phi_msf``), which a map factor of 1
never launches.

The ``les-*`` rows are the large-eddy configuration (experimental): a 100 m
box of 128 x 128 x 50 (``les256-*``: 256 x 256 x 50; ``les48-*``: 48 x 48 x 50, used for the
per-kernel checks in docs/adjoint.md, "What the checks show (large-eddy)") at 0.5 s, periodic,
in the Weisman-Klemp (1982) supercell sounding and quarter-circle hodograph
(the engine's own ``woof.verify.cases.wk82`` profiles) up to 15 km, with a
3 K warm bubble 3 km wide and 1.5 km deep and small seeded low-level noise,
no boundary layer, surface layer, land or radiation scheme, constant surface
fluxes.  ``smag`` is the 3-D Smagorinsky closure (``km_opt=3``), ``tke`` the
1.5-order TKE closure (``km_opt=2``); ``kessler`` (``mp_physics=1``) or
``thompson`` (``mp_physics=8``).  The window starts after ``spinup`` steps
(200 s), inside the storm's turbulent updraft.  It is an idealised case: no
observed data go in.

A real domain is not a row: ``real_case(folder, spinup)`` names a WRF-style
real-data start folder (``wrfinput_d01``, ``wrfbdy_d01``, ``namelist.input``,
as ``woof run --wrfinput`` takes), and ``build_case`` restores it through the
WRF-input door with RTE+RRTMGP radiation, then runs ``spinup`` engine steps.
The name carries the folder, so the gates' reference process (which loads
this file by path) builds the same state.
"""
from __future__ import annotations

import copy
import dataclasses
import datetime

import numpy as np

__all__ = ["CASES", "Case", "build_case", "case_config", "snapshot", "roots_by_path",
           "REAL_PREFIX", "real_case", "parse_real_case", "case_note"]


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    nx: int
    ny: int
    nz: int
    dx: float
    dt: float
    spinup: int
    radt_minutes: float
    note: str
    overrides: tuple = ()
    map_factor: float = 0.0     # amplitude of the map-factor field; 0 is an unprojected box (msf = 1)
    wrf: str = ""               # a real case: the name of its WRF-input folder (see real_case_folder)
    les: bool = False           # the large-eddy configuration (_les_case_config, _les_state)


CASES = {
    "storm32": Case("storm32", 32, 32, 35, 3000.0, 15.0, 40, 5.0,
                    "32x32x35, 3 km, 15 s, radiation every 5 min, window after 40 engine steps"),
    "storm32-radstep": Case("storm32-radstep", 32, 32, 35, 3000.0, 15.0, 40, 0.0,
                            "storm32 with radiation every step"),
    "storm32-diff6off": Case("storm32-diff6off", 32, 32, 35, 3000.0, 15.0, 40, 5.0,
                             "storm32 with the 6th-order filter off (diff_6th_opt=0)",
                             (("diff_6th_opt", 0),)),
    "storm64": Case("storm64", 64, 64, 35, 3000.0, 15.0, 40, 5.0,
                    "64x64x35, 3 km, 15 s, radiation every 5 min, window after 40 engine steps"),
    "storm32-msf": Case("storm32-msf", 32, 32, 35, 3000.0, 15.0, 40, 5.0,
                        "storm32 on a map projection (map factors 1.01 to 1.05)", (), 0.04),
    "storm48-real": Case("storm48-real", 48, 48, 49, 3000.0, 15.0, 240, 5.0,
                         "real: 48x48x49 Lambert 3 km box cut from the HRRR 18Z 21 May 2024 Iowa storm case "
                         "(centre 42.19 N 94.96 W), through the WRF-input door, window after 1 h of the engine's "
                         "own spin-up (19Z)", (), 0.0, "storm48"),
    "storm48calm-real": Case("storm48calm-real", 48, 48, 49, 3000.0, 15.0, 240, 5.0,
                             "real: 48x48x49 Lambert 3 km box, the calmest 48x48 window of the same HRRR 18Z "
                             "21 May 2024 Iowa storm case (centre 39.48 N 92.17 W: thin cloud, |w| under 0.5 m/s "
                             "at 19Z), through the WRF-input door, window after 1 h of spin-up", (), 0.0,
                             "storm48calm"),
    # the calm box with the 6th-order filter off in the window only (the spin-up runs the folder's own
    # configuration, the filter on): one real step free of the filter limiter's kink (docs/adjoint.md)
    "storm48calm-real-diff6off": Case("storm48calm-real-diff6off", 48, 48, 49, 3000.0, 15.0, 240, 5.0,
                                      "storm48calm-real with the 6th-order filter off in the window (diff_6th_opt=0 "
                                      "after the 1 h spin-up, which runs with it)", (("diff_6th_opt", 0),), 0.0,
                                      "storm48calm"),
}

#: The large-eddy rows (100 m, 0.5 s, 200 s of spin-up): closure x microphysics, at two sizes.
for _size, _n in (("", 128), ("256", 256), ("48", 48)):
    for _clo, _km in (("smag", 3), ("tke", 2)):
        for _mp, _mpid in (("kessler", 1), ("thompson", 8)):
            _name = f"les{_size}-{_clo}-{_mp}"
            CASES[_name] = Case(_name, _n, _n, 50, 100.0, 0.5, 400, 0.0,
                                f"{_n}x{_n}x50, 100 m, 0.5 s, km_opt={_km}, mp_physics={_mpid}, periodic, "
                                "WK82 sounding, window after 400 engine steps (200 s)",
                                (("km_opt", _km), ("mp_physics", _mpid)), 0.0, les=True)
            if _size == "48":
                # the same storm with the 6th-order filter off (diff_6th_opt=0), spin-up included: one step is then
                # free of the limiter's kink, which the filtered rows' gate can only count (docs/adjoint.md)
                CASES[_name + "-diff6off"] = Case(
                    _name + "-diff6off", _n, _n, 50, 100.0, 0.5, 400, 0.0,
                    f"{_name} with the 6th-order filter off (diff_6th_opt=0)",
                    (("km_opt", _km), ("mp_physics", _mpid), ("diff_6th_opt", 0)), 0.0, les=True)
del _size, _n, _clo, _km, _mp, _mpid, _name


def _les_case_config(case: Case, **overrides):
    from woof.config import RunConfig, validate_run_config
    kw = dict(case.overrides)
    kw.update(overrides)
    km = int(kw.pop("km_opt"))
    cfg = RunConfig(
        nx=case.nx, ny=case.ny, nz=case.nz, dx=case.dx, dy=case.dx, ztop=15000.0, dt=case.dt,
        run_seconds=600.0, time_step_sound=4, rk_ord=3,
        diff_opt=2, km_opt=km, diff_6th_opt=2, diff_6th_factor=0.12,
        specified=False, open_x=False, open_y=False,
        moist=True, mp_physics=int(kw.pop("mp_physics")), moist_adv_opt=1,
        bl_pbl_physics=0, sf_sfclay_physics=0, sf_surface_physics=0, ra_physics=0, cu_physics=0,
        isfflx=0, tke_heat_flux=0.20, tke_drag_coefficient=0.0013,
        c_s=0.18 if km == 3 else 0.25, c_k=0.10 if km == 2 else 0.15,
        output_interval_s=600.0, case=f"adjoint_{case.name}",
    )
    if kw:
        cfg = dataclasses.replace(cfg, **kw)
    validate_run_config(cfg)
    return cfg


def _les_state(cfg, seed: int = 2026):
    """The large-eddy start: WK82 sounding and hodograph, a 3 K bubble, seeded low-level noise."""
    import cupy as cp
    from woof.core import dycore, grid as ggrid
    from woof.core.moist import init_moist_balanced
    from woof.verify.cases import wk82

    coord = ggrid.make_vertical_coord(cfg.nz)
    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    base = ggrid.make_base_state(coord, lambda z: wk82.wk82_sounding(z)[0], p_surf=cfg.p_surf, ztop=cfg.ztop)
    y = (np.arange(ny) + 0.5) * cfg.dy - 0.5 * ny * cfg.dy
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((nz, ny, nx))

    def thp_func(x_in, z_in):
        xr = x_in[None, None, :] / 1500.0
        yr = y[None, :, None] / 1500.0
        zr = (z_in[:, None, None] - 1500.0) / 1500.0
        rad = np.sqrt(xr ** 2 + yr ** 2 + zr ** 2)
        thp = np.where(rad <= 1.0, 3.0 * np.cos(0.5 * np.pi * rad) ** 2, 0.0)
        low = np.exp(-((z_in[:, None, None] - 500.0) / 1000.0) ** 2)
        return np.broadcast_to(thp + 0.2 * low * noise, (nz, ny, nx)).copy()

    state = init_moist_balanced(cfg, coord, base, lambda z: wk82.wk82_sounding(z)[1], thp_func)
    u_prof, v_prof = wk82.hodograph_uv(coord, cfg.ztop)
    # a storm-relative frame: the box moves with the 0-6 km mean wind, so the storm stays inside it
    u_prof = u_prof - float(np.mean(u_prof[: max(1, nz * 6 // 15)]))
    v_prof = v_prof - float(np.mean(v_prof[: max(1, nz * 6 // 15)]))
    u = np.empty((nz, ny, nx + 1), dtype=np.float32)
    u[...] = u_prof[:, None, None]
    v = np.empty((nz, ny + 1, nx), dtype=np.float32)
    v[...] = v_prof[:, None, None]
    state.u[...] = cp.asarray(u)
    state.v[...] = cp.asarray(v)
    if getattr(state, "tke", None) is not None:
        z_half = state.height_half()
        tke0 = 0.05 + 0.5 * np.exp(-(z_half / 1500.0) ** 2)
        state.tke[...] = cp.asarray(np.broadcast_to(tke0[:, None, None], (nz, ny, nx)), dtype=cp.float32)
    dycore.update_diagnostics(state, cfg.hypsometric_opt)
    return state


#: where the real cases' WRF-input folders are looked for, in order (the first holding the folder wins)
REAL_CASES_ENV = "WOOF_AD_REAL_CASES"


def real_case_cache():
    """Where a real case's folder made on first use goes: ``$XDG_CACHE_HOME/woof/ad-real-cases`` (or ``~/.cache``)."""
    import os
    import pathlib
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return pathlib.Path(base) / "woof" / "ad-real-cases"


def real_case_folder(name: str, *, make: bool = True):
    """The WRF-input folder (``wrfinput_d01``, ``wrfbdy_d01``, ``namelist.input``, each optionally .gz) of a real case.

    Looked for under ``$WOOF_AD_REAL_CASES/<name>``, then in a source tree's
    ``tests/data/ad_regional/<name>``, then in the user's cache
    (``woof.ad.regional.realcase.cache_root``).  Gzipped files are expanded into a
    temporary folder.  Found nowhere, the folder is made once through the
    engine's own front door (``realcase.make``: ``woof go CASE.toml
    --prepare-only``, which fetches the HRRR files from NOAA's public archive)
    under ``$WOOF_AD_REAL_CASES`` when it is set, in the cache otherwise; a
    preparation that fails raises ``FileNotFoundError`` naming what to run.
    THE BREAKAGE THIS PREVENTS: from a pip install the three real cases the
    commands list ended in a traceback, because their folders and the script
    that makes them were only in the source tree.
    """
    import gzip
    import os
    import pathlib
    import shutil
    import subprocess
    import sys
    import tempfile
    env_root = pathlib.Path(os.environ[REAL_CASES_ENV]) if os.environ.get(REAL_CASES_ENV) else None
    roots = [env_root] if env_root is not None else []
    roots.append(pathlib.Path(__file__).resolve().parents[3] / "tests" / "data" / "ad_regional")
    roots.append(real_case_cache())
    for root in roots:
        d = root / name
        if not d.is_dir():
            continue
        if all((d / f).exists() for f in ("wrfinput_d01", "wrfbdy_d01", "namelist.input")):
            return d
        out = pathlib.Path(tempfile.mkdtemp(prefix=f"gpuwm-ad-{name}-"))
        for f in ("wrfinput_d01", "wrfbdy_d01", "namelist.input"):
            if (d / f).exists():
                shutil.copyfile(d / f, out / f)
            elif (d / (f + ".gz")).exists():
                with gzip.open(d / (f + ".gz"), "rb") as src, open(out / f, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            else:
                raise FileNotFoundError(f"real case {name}: {d} has no {f} (or {f}.gz)")
        return out
    where = env_root if env_root is not None else real_case_cache()
    again = f"python -m woof.ad.regional.realcase {name} {where} [--geog-root WPS_GEOG]"
    try:    # imported only to make a folder: the reference process loads this file by path from any installed woof
        from woof.ad.regional import realcase
    except ImportError:
        realcase = None
    if not make or realcase is None or name not in realcase.EXPECTED:
        raise FileNotFoundError(
            f"real case {name}: no WRF-input folder under {' or '.join(str(r) for r in roots)}; make it with "
            f"`{again}`, or set {REAL_CASES_ENV} to a folder holding {name}/")
    print(f"woof adjoint: real case {name}: making its WRF-input folder once, in {where / name}, through "
          f"woof go --prepare-only (the HRRR files of 18Z 21 May 2024 from NOAA's public archive)",
          file=sys.stderr, flush=True)
    try:
        return realcase.make(name, where)            # the engine reads GPUWM_WPS_GEOG itself
    except (subprocess.CalledProcessError, OSError) as exc:
        raise FileNotFoundError(
            f"real case {name}: its WRF-input folder could not be made in {where} ({exc}); the preparation's own "
            f"message is above. Run `{again}` once it is fixed, or set {REAL_CASES_ENV} to a folder holding "
            f"{name}/") from exc


def _boundary_clock(state, cfg) -> None:
    """Give the state the boundary clock ``woof run`` gives its root.

    Without one its edge was WRF's zone while the forecast's passes the model's own air out where the wind
    leaves (``lbc_outflow``), and the derivative was that of another edge than the one forecast.
    """
    from woof.ingest import lateral_bc
    bind = getattr(lateral_bc, "bind_state_clock", None)      # an older engine the gates may run has none
    if bind is not None:
        bind(state, cfg)


def _build_real(case: Case):
    """(state, cfg) of a real case at its folder's start time, through the WRF-input door."""
    from woof.wrfinput_door import resolve_wrfinput_run
    from woof.wrfinput_forecast import WrfInitialization, prepare_wrf_run
    d = real_case_folder(case.wrf)
    run = resolve_wrfinput_run(d, rrtmg_variant="rte-rrtmgp")
    inputs = prepare_wrf_run(run, d)
    init = WrfInitialization(inputs)
    exp = inputs.experiment
    dom, bundle, grid = exp.domains[0], inputs.domains[0], inputs.grids[0]
    di = init.restore_domain(dom, grid, bundle, start_time=exp.start_time,
                             scratch_arena=None, dycore_state_workspace=None)
    di.initialize_physics()
    _boundary_clock(di.state, dom.run)
    return di.state, dom.run


#: A real domain's case name: ``wrfinput:<spinup steps>:<absolute folder>`` (see :func:`real_case`).
REAL_PREFIX = "wrfinput:"


def real_case(folder, spinup: int = 0) -> str:
    """The case name of a WRF-style real-data start folder, with ``spinup`` engine steps before the window."""
    import pathlib
    spinup = int(spinup)
    if spinup < 0:
        raise ValueError(f"spinup must be 0 or more steps, not {spinup}")
    return f"{REAL_PREFIX}{spinup}:{pathlib.Path(folder).resolve()}"


def parse_real_case(name: str):
    """(folder, spinup) of a :func:`real_case` name, or None for a built-in case."""
    import pathlib
    if not str(name).startswith(REAL_PREFIX):
        return None
    spinup, sep, folder = str(name)[len(REAL_PREFIX):].partition(":")
    if not sep or not folder or not spinup.isdigit():
        raise ValueError(f"cannot read the real case {name!r}: expected {REAL_PREFIX}<spinup steps>:<folder>")
    return pathlib.Path(folder), int(spinup)


def case_note(name: str) -> str:
    """One line saying what ``name`` is (a built-in row's note, or the real folder and its spin-up)."""
    real = parse_real_case(name)
    if real is None:
        return CASES[name].note
    folder, spinup = real
    return (f"real domain from the WRF-input folder {folder} (RTE+RRTMGP radiation), "
            f"window after {spinup} engine step(s) from the folder's start")


def _build_wrfinput(folder, spinup: int, cfg_overrides=None):
    """(state, cfg) of a real-data start folder through the WRF-input door, after ``spinup`` steps.

    The same calls ``woof run --wrfinput DIR --rrtmg-variant rte-rrtmgp``
    makes to restore the root domain and start its physics; the refusals the
    door owns (unsupported packages, a grid the files disagree about) fire in
    ``resolve_wrfinput_run`` before any state exists.
    """
    import cupy as cp
    from woof.core import dycore
    from woof.wrfinput_door import resolve_wrfinput_run
    from woof.wrfinput_forecast import WrfInitialization, prepare_wrf_run

    run = resolve_wrfinput_run(folder, rrtmg_variant="rte-rrtmgp")
    inputs = prepare_wrf_run(run, run.directory)
    exp = inputs.experiment
    dom, bundle, grid = exp.domains[0], inputs.domains[0], inputs.grids[0]
    init = WrfInitialization(inputs).restore_domain(dom, grid, bundle, start_time=exp.start_time,
                                                    scratch_arena=None, dycore_state_workspace=None)
    init.initialize_physics()
    state, cfg = init.state, dom.run
    if cfg_overrides:
        cfg = dataclasses.replace(cfg, **cfg_overrides)
    _boundary_clock(state, cfg)
    for _ in range(int(spinup)):
        dycore.step(state, cfg)
    cp.cuda.Stream.null.synchronize()
    return state, cfg


def case_config(case: Case, **overrides):
    """The RunConfig of ``case`` (``overrides`` are RunConfig fields, for checks only)."""
    if case.les:
        return _les_case_config(case, **overrides)
    from woof.config import RunConfig, validate_run_config
    cfg = RunConfig(
        nx=case.nx, ny=case.ny, nz=case.nz,
        dx=case.dx, dy=case.dx, ztop=20000.0, dt=case.dt,
        run_seconds=300.0, time_step_sound=4, rk_ord=3,
        damp_opt=3, zdamp=5000.0, dampcoef=0.2, emdiv=0.01, w_damping=1,
        diff_opt=2, km_opt=4, diff_6th_opt=2, diff_6th_factor=0.12,
        specified=True, spec_bdy_width=5, open_x=False, open_y=False,
        moist=True, mp_physics=8, moist_adv_opt=1,
        bl_pbl_physics=1, sf_sfclay_physics=1, sf_surface_physics=2,
        ra_lw_physics=4, ra_sw_physics=4, ra_rrtmg_variant="rte-rrtmgp",
        radt_minutes=float(case.radt_minutes), radt=float(case.radt_minutes), bldt=0.0,
        cu_physics=0, output_interval_s=300.0, case=f"adjoint_{case.name}",
    )
    if overrides:
        cfg = dataclasses.replace(cfg, **overrides)
    validate_run_config(cfg)
    return cfg


def map_factors(ny: int, nx: int, amplitude: float):
    """(msft, msfu, msfv) of a smooth projected map, as a Lambert conformal map's vary.

    m = 1 + amplitude * (0.25 + (y/Ly - 0.3)**2 + 0.3 * (x/Lx - 0.5)) at each
    staggering's own points: mass (ny, nx), u faces (ny, nx + 1), v faces
    (ny + 1, nx).  ``amplitude`` 0 gives exactly 1 everywhere.
    """
    def m(y, x):
        return 1.0 + amplitude * (0.25 + (y - 0.3) ** 2 + 0.3 * (x - 0.5))
    yc = (np.arange(ny) + 0.5) / ny
    xc = (np.arange(nx) + 0.5) / nx
    yf = np.arange(ny + 1) / ny
    xf = np.arange(nx + 1) / nx
    return (m(yc[:, None], xc[None, :]), m(yc[:, None], xf[None, :]), m(yf[:, None], xc[None, :]))


def _state(cfg, perturb_scale: float, map_factor: float = 0.0):
    import cupy as cp
    from woof.core import dycore, grid as ggrid
    from woof.core.moist import init_moist_balanced
    from woof.verify.cases import wk82

    coord = ggrid.make_vertical_coord(cfg.nz, stretch=1.5)
    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    y = (np.arange(ny) + 0.5) * cfg.dy - 0.5 * ny * cfg.dy
    x = (np.arange(nx) + 0.5) * cfg.dx - 0.5 * nx * cfg.dx
    rad2 = (x[None, :] / 15000.0) ** 2 + (y[:, None] / 15000.0) ** 2

    def sounding_fn(z):
        th, _ = wk82.wk82_sounding(z)
        return th

    base = ggrid.make_base_state(coord, sounding_fn, p_surf=cfg.p_surf, ztop=cfg.ztop)

    def thp_func(x_in, z_in):
        xrad = x_in[None, None, :] / 15000.0
        yrad = y[None, :, None] / 15000.0
        zrad = (z_in[:, None, None] - 2500.0) / 2500.0
        rad = np.sqrt(xrad ** 2 + yrad ** 2 + zrad ** 2)
        thp = np.where(rad <= 1.0, 3.0 * np.cos(0.5 * np.pi * rad) ** 2, 0.0)
        thp = thp + (0.4 + perturb_scale) * np.sin(2.0 * np.pi * x_in[None, None, :] / (nx * cfg.dx)) \
            * np.cos(2.0 * np.pi * y[None, :, None] / (ny * cfg.dy))
        return np.broadcast_to(thp, (nz, ny, nx)).copy()

    state = init_moist_balanced(cfg, coord, base, lambda z: wk82.wk82_sounding(z)[1], thp_func)
    u_prof, v_prof = wk82.hodograph_uv(coord, cfg.ztop)
    xx = np.linspace(0, 2 * np.pi, nx, endpoint=False)
    yy = np.linspace(0, 2 * np.pi, ny, endpoint=False)
    state.u[...] = cp.asarray(u_prof[:, None, None] + (1.0 + perturb_scale) * np.sin(yy)[None, :, None],
                              dtype=cp.float32)
    state.v[...] = cp.asarray(v_prof[:, None, None] + (0.8 + perturb_scale) * np.cos(xx)[None, None, :],
                              dtype=cp.float32)
    w_init = np.zeros((nz + 1, ny, nx), dtype=np.float32)
    z_w = np.linspace(0.0, 1.0, nz + 1)
    w_init[...] = 2.5 * np.sin(np.pi * z_w)[:, None, None] * np.exp(-2.0 * rad2)[None, :, :]
    w_init[0] = 0.0
    w_init[-1] = 0.0
    state.w[...] = cp.asarray(w_init)

    omega = 7.292115e-5
    lat = np.deg2rad(35.0)
    state.set_map_coriolis(f=np.full((ny, nx), 2.0 * omega * np.sin(lat)),
                           e=np.full((ny, nx), 2.0 * omega * np.cos(lat)))
    if map_factor:
        msft, msfu, msfv = map_factors(ny, nx, map_factor)
        state.set_map_coriolis(msft=msft, msfu=msfu, msfv=msfv)

    z_approx = np.linspace(200.0, cfg.ztop - 500.0, nz)
    horiz = np.exp(-1.5 * rad2)[None, :, :]

    def deck(peak, centre, width):
        a = (peak * np.exp(-((z_approx - centre) / width) ** 2)[:, None, None] * horiz).astype(np.float32)
        a[a < 1e-6] = 0.0
        return a

    qc, qr = deck(2.2e-3, 3500.0, 1800.0), deck(1.2e-3, 2000.0, 1600.0)
    qi, qs, qg = deck(4.0e-4, 8500.0, 2200.0), deck(1.0e-3, 6800.0, 2200.0), deck(1.5e-3, 5000.0, 2000.0)
    state.qc[...] = cp.asarray(qc)
    state.qr[...] = cp.asarray(qr)
    state.qi[...] = cp.asarray(qi)
    state.qs[...] = cp.asarray(qs)
    state.qg[...] = cp.asarray(qg)
    state.ni[...] = cp.asarray(np.where(qi > 0, 5.0e4 * (qi / 4.0e-4), 0.0).astype(np.float32))
    state.nr[...] = cp.asarray(np.where(qr > 0, 2.0e3 * (qr / 1.2e-3), 0.0).astype(np.float32))
    dycore.set_w_surface(state, cfg)
    dycore.update_diagnostics(state, cfg.hypsometric_opt)
    return state


def build_case(name: str, *, spinup: int | None = None, cfg_overrides: dict | None = None,
               xice_corner: float = 0.0):
    """(state, cfg) of case ``name`` after its spin-up steps, ready for ``dycore.step``.

    ``xice_corner`` puts sea ice of that fraction on a 4 x 4 water corner; the
    regional adjoint refuses such a case (it is there to test the refusal).
    A :func:`real_case` name restores that folder instead (``spinup``
    overrides the steps it names; ``xice_corner`` does not apply).
    """
    real = parse_real_case(name)
    if real is not None:
        folder, steps = real
        return _build_wrfinput(folder, steps if spinup is None else int(spinup), cfg_overrides)
    import cupy as cp
    from woof.core import dycore, physics as gphysics
    from woof.ingest.lateral_bc import attach_lateral_boundaries, build_state_lateral_boundaries

    # Breakage this prevents: on a fresh install the wheel carries no Thompson
    # tables (freezeH2O.dat, qr_acr_qg_V4.dat), so a built-in case's first
    # microphysics call ended in a FileNotFoundError traceback inside
    # site-packages; the --wrfinput door staged them on first use, the
    # built-in cases did not.  The same first-use staging as `woof run`.
    from woof.tables import _ensure_for_load as ensure_tables

    case = CASES[name]
    if case.les or case.wrf:
        if case.les:
            cfg = case_config(case, **(cfg_overrides or {}))
            ensure_tables(cfg)
            state = _les_state(cfg)
        else:
            state, cfg = _build_real(case)
            if cfg_overrides:
                cfg = dataclasses.replace(cfg, **cfg_overrides)
            ensure_tables(cfg)
        for _ in range(case.spinup if spinup is None else int(spinup)):
            dycore.step(state, cfg)
        cp.cuda.Stream.null.synchronize()
        if case.wrf and case.overrides:
            # a real case's own overrides act in the window only: the spin-up runs the folder's configuration
            cfg = dataclasses.replace(cfg, **dict(case.overrides))
        return state, cfg
    cfg = case_config(case, **{**dict(case.overrides), **(cfg_overrides or {})})
    ensure_tables(cfg)
    state = _state(cfg, 0.0, case.map_factor)
    state_end = _state(cfg, 0.25, case.map_factor)
    lbc = build_state_lateral_boundaries([state, state_end], [0.0, 3600.0],
                                         spec_bdy_width=cfg.spec_bdy_width)
    attach_lateral_boundaries(state, lbc, every_interval=True)
    _boundary_clock(state, cfg)
    del state_end
    ny, nx = cfg.ny, cfg.nx
    landmask = np.ones((ny, nx), dtype=np.float32)
    landmask[:, :nx // 4] = 0.0
    xice = np.zeros((ny, nx), dtype=np.float32)
    if xice_corner > 0.0:
        xice[:4, :4] = xice_corner
    tsk = np.where(landmask > 0.5, 304.0, 299.0).astype(np.float32)
    tsk[ny // 2:, nx // 2:] = 294.0
    gphysics.initialize_physics(
        state, cfg, landmask=landmask, tsk=tsk,
        soil_temperature=np.array([302.0, 298.0, 293.0, 289.0], dtype=np.float32),
        soil_moisture=np.array([0.28, 0.30, 0.32, 0.34], dtype=np.float32),
        ivgtyp=10, isltyp=6, vegfra=55.0, tmn=288.0, xice=xice,
        radiation_start_time=datetime.datetime(2024, 6, 21, 18, 0, 0),
        radiation_latitude=np.full((ny, nx), 35.0, dtype=np.float32),
        radiation_longitude=np.full((ny, nx), -97.0, dtype=np.float32),
    )
    for _ in range(case.spinup if spinup is None else int(spinup)):
        dycore.step(state, cfg)
    cp.cuda.Stream.null.synchronize()
    return state, cfg


def _root(a):
    import cupy as cp
    r = a
    while isinstance(r.base, cp.ndarray):
        r = r.base
    return r


def _walk(obj, path, visit, seen):
    import cupy as cp
    if isinstance(obj, cp.ndarray):
        visit(path, obj)
        return
    if obj is None or isinstance(obj, (str, bytes, int, float, bool, complex, np.ndarray, np.generic)):
        return
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, dict):
        # insertion order: a snapshot keeps it, so a state and its copy are walked alike
        # (keys that are object ids differ between the two, so their sorted order would not)
        for i, (k, v) in enumerate(list(obj.items())):
            _walk(v, f"{path}[{k!r}]" if not isinstance(k, int) or abs(k) < 1 << 20 else f"{path}[#{i}]",
                  visit, seen)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _walk(v, f"{path}[{i}]", visit, seen)
    elif hasattr(obj, "__dict__") and type(obj).__module__.startswith("woof"):
        for k, v in list(vars(obj).items()):
            _walk(v, f"{path}.{k}", visit, seen)


def roots_by_path(state) -> dict:
    """Each float device buffer the model state holds, under the first path that reaches it."""
    import cupy as cp
    out, owner = {}, {}

    def visit(path, arr):
        if arr.dtype not in (cp.float32, cp.float64):
            return
        root = _root(arr)
        ptr = int(root.data.ptr)
        if ptr not in owner:
            owner[ptr] = path
            out[path] = root

    _walk(state, "state", visit, set())
    return out


def _rebuild_view(nr, arr, off: int):
    """Rebuild ``arr`` on ``nr`` at byte offset ``off``, keeping ``.base`` reaching ``nr``.

    Constructing a view via ``cp.ndarray(..., memptr=nr.data + off)`` leaves
    ``.base = None``, so a smaller view aliasing a larger shared backing buffer
    (such as ``radiation_tendencies.{ru,rv,rqv,rqc}``) would appear as its own
    smaller root to :func:`_root` and ``Recorder.grad_view``.
    """
    import cupy as cp
    itemsize = int(arr.dtype.itemsize)
    raw = nr.view(cp.uint8).ravel()
    if arr.size == 0 or raw.size == 0:
        v = raw[off:off].view(arr.dtype)
        v._set_shape_and_strides(arr.shape, arr.strides, True, False)
        return v
    if arr.flags.c_contiguous:
        return raw[off:off + int(arr.nbytes)].view(arr.dtype).reshape(arr.shape)
    avail = ((int(raw.size) - off) // itemsize) * itemsize
    v = raw[off:off + avail].view(arr.dtype)
    v._set_shape_and_strides(arr.shape, arr.strides, True, False)
    return v


def snapshot(state, *, host: bool = False):
    """A copy of the whole model state that runs on word for word like the original.

    Every device buffer is copied once and views are rebuilt on the copies with
    the same offsets, strides and ``.base`` ownership chain, so arrays that
    alias in the original alias with the same root buffer in the copy.  The
    engine's own objects are copied attribute by attribute; containers are
    copied; numbers, strings, modules, functions and compiled kernels are
    shared (they are not model state).

    ``host=True`` puts the copied buffers in host memory the card reads directly
    (page-locked, mapped): the copy takes no card memory, and a snapshot of it
    (``snapshot(copy)``) is back on the card, the same word for word.
    """
    roots, views = {}, []

    def visit(path, arr):
        views.append(arr)
        root = _root(arr)
        ptr = int(root.data.ptr)
        prev = roots.get(ptr)
        if prev is None or int(root.nbytes) > int(prev.nbytes):
            roots[ptr] = root

    _walk(state, "state", visit, set())
    new_roots = {ptr: (_host_copy(r) if host else r.copy()) for ptr, r in roots.items()}
    memo = {}
    for ptr, r in roots.items():
        memo[id(r)] = new_roots[ptr]
    for arr in views:
        if id(arr) in memo:
            continue
        root = _root(arr)
        nr = new_roots[int(root.data.ptr)]
        off = int(arr.data.ptr) - int(root.data.ptr)
        memo[id(arr)] = _rebuild_view(nr, arr, off)
    prefilled = set(memo)
    new = _copy_graph(state, memo)
    # The engine keys some caches by id() of its own objects (boundary intervals,
    # device copies).  Ids of copied objects are moved to their copies.
    copied = {id(v) for k, v in memo.items() if k not in prefilled and v is not None}
    idmap = {k: id(v) for k, v in memo.items() if id(v) != k}
    return _remap_ids(new, idmap, copied, set())


def _host_copy(r):
    """A copy of root buffer ``r`` in page-locked, mapped host memory, as a CuPy array the card reads."""
    import cupy as cp
    n = int(r.nbytes)
    pm = cp.cuda.PinnedMemory(max(n, 1), cp.cuda.runtime.hostAllocMapped)
    mem = cp.cuda.UnownedMemory(int(pm.ptr), max(n, 1), pm)
    out = cp.ndarray(r.shape, dtype=r.dtype, memptr=cp.cuda.MemoryPointer(mem, 0),
                     strides=r.strides if r.flags.c_contiguous or r.flags.f_contiguous else None)
    if n:
        src = r if (r.flags.c_contiguous or r.flags.f_contiguous) else cp.ascontiguousarray(r)
        cp.cuda.runtime.memcpy(int(out.data.ptr), int(src.data.ptr), n, cp.cuda.runtime.memcpyDefault)
    return out


_SHARED = (str, bytes, int, float, bool, complex, type(None), type, range, slice, frozenset)
#: Objects of these libraries hold device or native handles (compiled modules,
#: kernels, streams, locks); copying one would make two owners of one handle.
#: They are not model state and are shared between a snapshot and its original.
_SHARED_MODULES = frozenset({"cupy", "cupy_backends", "cupyx", "ctypes", "_ctypes", "threading", "_thread",
                             "weakref", "_weakref", "io", "_io", "concurrent", "multiprocessing", "subprocess",
                             "socket", "logging", "gpuwm_kernels"})
#: What the last snapshots shared and deep-copied, by type (for the record).
COPY_REPORT: dict = {}


def _copy_graph(obj, memo):
    import types
    import cupy as cp
    oid = id(obj)
    if oid in memo:
        return memo[oid]
    if isinstance(obj, _SHARED) or isinstance(obj, np.generic):
        return obj
    if isinstance(obj, (types.ModuleType, types.FunctionType, types.BuiltinFunctionType,
                        types.MethodType, types.CodeType)):
        return obj
    if isinstance(obj, cp.ndarray):
        new = obj.copy()
        memo[oid] = new
        return new
    if isinstance(obj, np.ndarray):
        new = obj.copy()
        memo[oid] = new
        return new
    if isinstance(obj, types.MappingProxyType):
        new = types.MappingProxyType({k: _copy_graph(v, memo) for k, v in obj.items()})
        memo[oid] = new
        return new
    if isinstance(obj, dict):
        new = copy.copy(obj)
        memo[oid] = new
        for k, v in obj.items():
            new[k] = _copy_graph(v, memo)
        return new
    if isinstance(obj, list):
        new = []
        memo[oid] = new
        new.extend(_copy_graph(v, memo) for v in obj)
        return new
    if isinstance(obj, tuple):
        items = [_copy_graph(v, memo) for v in obj]
        new = type(obj)._make(items) if hasattr(type(obj), "_make") else type(obj)(items)
        memo[oid] = new
        return new
    if isinstance(obj, set):
        new = {_copy_graph(v, memo) for v in obj}
        memo[oid] = new
        return new
    cls = type(obj)
    if cls.__module__.startswith("woof") and (hasattr(obj, "__dict__") or hasattr(cls, "__slots__")):
        new = object.__new__(cls)
        memo[oid] = new
        if hasattr(obj, "__dict__"):
            for k, v in vars(obj).items():
                object.__setattr__(new, k, _copy_graph(v, memo))
        for klass in cls.__mro__:
            for slot in getattr(klass, "__slots__", ()):
                if slot in ("__dict__", "__weakref__") or not hasattr(obj, slot):
                    continue
                object.__setattr__(new, slot, _copy_graph(getattr(obj, slot), memo))
        return new
    mod = (cls.__module__ or "").split(".")[0]
    if mod in _SHARED_MODULES or not hasattr(obj, "__reduce_ex__"):
        COPY_REPORT.setdefault("shared", set()).add(f"{cls.__module__}.{cls.__qualname__}")
        memo[oid] = obj
        return obj
    try:
        new = copy.deepcopy(obj, memo)
        COPY_REPORT.setdefault("deep_copied", set()).add(f"{cls.__module__}.{cls.__qualname__}")
    except Exception:
        COPY_REPORT.setdefault("shared", set()).add(f"{cls.__module__}.{cls.__qualname__}")
        new = obj
    memo[oid] = new
    return new


def _remap_ids(obj, idmap, copied, seen):
    """``obj`` with every int that is the id() of a copied object replaced by its copy's id()."""
    import types
    if type(obj) is int:
        return idmap.get(obj, obj)
    if id(obj) not in copied or id(obj) in seen:
        return obj
    seen.add(id(obj))
    if isinstance(obj, types.MappingProxyType):
        return types.MappingProxyType({_remap_ids(k, idmap, copied, seen): _remap_ids(v, idmap, copied, seen)
                                       for k, v in obj.items()})
    if isinstance(obj, dict):
        items = [(_remap_ids(k, idmap, copied, seen), _remap_ids(v, idmap, copied, seen)) for k, v in obj.items()]
        obj.clear()
        obj.update(items)
        return obj
    if isinstance(obj, list):
        obj[:] = [_remap_ids(v, idmap, copied, seen) for v in obj]
        return obj
    if isinstance(obj, tuple):
        items = [_remap_ids(v, idmap, copied, seen) for v in obj]
        if all(a is b for a, b in zip(items, obj)):
            return obj
        return type(obj)._make(items) if hasattr(type(obj), "_make") else type(obj)(items)
    if isinstance(obj, set):
        items = {_remap_ids(v, idmap, copied, seen) for v in obj}
        obj.clear()
        obj.update(items)
        return obj
    if type(obj).__module__.startswith("woof"):
        if hasattr(obj, "__dict__"):
            for k, v in list(vars(obj).items()):
                nv = _remap_ids(v, idmap, copied, seen)
                if nv is not v:
                    object.__setattr__(obj, k, nv)
        for klass in type(obj).__mro__:
            for slot in getattr(klass, "__slots__", ()):
                if slot in ("__dict__", "__weakref__") or not hasattr(obj, slot):
                    continue
                v = getattr(obj, slot)
                nv = _remap_ids(v, idmap, copied, seen)
                if nv is not v:
                    object.__setattr__(obj, slot, nv)
    return obj


_SKIP_SCALAR = object()


class _PinnedSlab:
    """Single reusable page-locked host buffer (avoids repeated cudaHostAlloc syscalls)."""
    __slots__ = ("_pm", "capacity", "ptr")

    def __init__(self):
        self._pm = None
        self.capacity = 0
        self.ptr = 0

    def ensure(self, nbytes: int) -> int:
        import cupy as cp
        need = max(int(nbytes), 64)
        if self._pm is None or need > self.capacity:
            self._pm = cp.cuda.PinnedMemory(need, 0)
            self.capacity = need
            self.ptr = int(self._pm.ptr)
        return self.ptr


_PINNED_SLAB_POOL: list[_PinnedSlab] = []
_MAX_POOLED_SLABS = 32


def borrow_pinned_slab() -> _PinnedSlab:
    """Borrow a warm page-locked host slab from the pool (avoids cudaHostAlloc overhead)."""
    if _PINNED_SLAB_POOL:
        return _PINNED_SLAB_POOL.pop()
    return _PinnedSlab()


def return_pinned_slab(slab: _PinnedSlab | None) -> None:
    """Return a page-locked host slab to the pool for reuse across gradient calls."""
    if slab is None or slab._pm is None:
        return
    if len(_PINNED_SLAB_POOL) < _MAX_POOLED_SLABS:
        _PINNED_SLAB_POOL.append(slab)


_STATIC_CKPT_ATTRS = frozenset({
    "msft", "msfu", "msfv", "msftx", "msfty", "msfux", "msfuy", "msfvx", "msfvy",
    "f", "e", "sin_alpha", "cos_alpha", "xlat", "xlong", "ht",
    "znu", "znw", "dnu", "dnw", "rdn", "rdnw", "fnp", "fnm",
    "cf1", "cf2", "cf3", "c1h", "c2h", "c1f", "c2f",
    "phb", "pb", "mub", "thb", "alb", "rhob", "mutb",
})
# Land and surface fields (vegetation, albedo, deep soil temperature, masks) are not skipped: a real
# case's surface updates may change them inside a window.


def _walk_all_roots_and_scalars(state, *, skip_static: bool = True):
    """Collect every unique device root buffer (all dtypes) by canonical path,
    plus lightweight copies of all non-GPU mutable attributes on reachable objects.
    """
    import datetime
    import types
    import cupy as cp

    roots: dict[str, cp.ndarray] = {}
    owner: dict[int, str] = {}
    scalar_objs: list[tuple] = []
    seen: set[int] = set()

    _PLAIN_IMMUTABLE = (_SHARED, np.generic, datetime.datetime, datetime.date, datetime.timedelta)

    def _is_plain_value(v, depth=0):
        if isinstance(v, _PLAIN_IMMUTABLE):
            return True
        if isinstance(v, np.ndarray):
            return True
        if depth > 4:
            return False
        if isinstance(v, (list, tuple, set)):
            return all(_is_plain_value(x, depth + 1) for x in v)
        if isinstance(v, dict):
            return all(isinstance(k, _PLAIN_IMMUTABLE) and _is_plain_value(x, depth + 1) for k, x in v.items())
        return False

    def _has_gpu(v, depth=0):
        if isinstance(v, cp.ndarray):
            return True
        if depth > 5 or v is None or isinstance(v, _PLAIN_IMMUTABLE) or isinstance(v, np.ndarray):
            return False
        if isinstance(v, dict):
            return any(_has_gpu(x, depth + 1) for x in v.values())
        if isinstance(v, (list, tuple, set)):
            return any(_has_gpu(x, depth + 1) for x in v)
        if hasattr(v, "__dict__") and type(v).__module__.startswith("woof"):
            return any(_has_gpu(x, depth + 1) for x in vars(v).values())
        return False

    def _clone_scalar(v):
        if isinstance(v, _PLAIN_IMMUTABLE):
            return v
        if isinstance(v, np.ndarray):
            return v.copy()
        if _is_plain_value(v):
            return copy.deepcopy(v)
        if hasattr(v, "__dict__") and type(v).__module__.startswith("woof") and not _has_gpu(v):
            try:
                return copy.deepcopy(v)
            except Exception:
                return _SKIP_SCALAR
        return _SKIP_SCALAR

    def walk(obj, path):
        if isinstance(obj, cp.ndarray):
            r = _root(obj)
            ptr = int(r.data.ptr)
            prev_path = owner.get(ptr)
            if prev_path is None:
                owner[ptr] = path
                roots[path] = r
            elif int(r.nbytes) > int(roots[prev_path].nbytes):
                roots[prev_path] = r
            return
        if obj is None or isinstance(obj, (_SHARED, np.ndarray, np.generic)):
            return
        oid = id(obj)
        if oid in seen:
            return
        seen.add(oid)
        if isinstance(obj, dict):
            sc = {}
            for i, (k, v) in enumerate(list(obj.items())):
                if isinstance(v, cp.ndarray) or _has_gpu(v):
                    walk(v, f"{path}[{k!r}]" if not isinstance(k, int) or abs(k) < 1 << 20 else f"{path}[#{i}]")
                else:
                    cv = _clone_scalar(v)
                    if cv is not _SKIP_SCALAR:
                        sc[k] = cv
            if sc:
                scalar_objs.append(("dict", obj, sc))
        elif isinstance(obj, list):
            sc_idx = []
            for i, v in enumerate(obj):
                if isinstance(v, cp.ndarray) or _has_gpu(v):
                    walk(v, f"{path}[{i}]")
                else:
                    cv = _clone_scalar(v)
                    if cv is not _SKIP_SCALAR:
                        sc_idx.append((i, cv))
            if sc_idx:
                scalar_objs.append(("list", obj, sc_idx))
        elif isinstance(obj, tuple):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]")
        elif hasattr(obj, "__dict__") and type(obj).__module__.startswith("woof"):
            sc = {}
            is_top_state = (path == "state")
            for k, v in list(vars(obj).items()):
                if skip_static and ((is_top_state and k in _STATIC_CKPT_ATTRS) or k == "radiation_callable"):
                    continue
                if isinstance(v, cp.ndarray) or _has_gpu(v):
                    walk(v, f"{path}.{k}")
                else:
                    cv = _clone_scalar(v)
                    if cv is not _SKIP_SCALAR:
                        sc[k] = cv
            if sc:
                scalar_objs.append(("obj", obj, sc))

    walk(state, "state")
    return roots, scalar_objs


class StateCheckpointSlot:
    """Reusable in-place checkpoint slot backed by a single pinned host slab (or device copies).

    Avoids per-store cudaHostAlloc syscalls, Python object-graph deep copies, and gc.collect()
    during revolve checkpointing while preserving word-for-word identical state restoration.
    """
    def __init__(self, *, host: bool = True):
        self.host = bool(host)
        self._slab = borrow_pinned_slab() if host else None
        self._dev_bufs: dict[str, object] = {}
        self._layout: list[tuple[str, int, int]] = []
        self._scalars: list[tuple] = []
        self._fallback_snap = None

    def release(self) -> None:
        if self._slab is not None:
            return_pinned_slab(self._slab)
            self._slab = None
        self._dev_bufs.clear()
        self._layout.clear()
        self._scalars.clear()
        self._fallback_snap = None

    def save(self, state):
        import cupy as cp
        self._fallback_snap = None
        roots, scalars = _walk_all_roots_and_scalars(state)
        self._scalars = scalars
        self._layout = []
        if self.host:
            stream_ptr = int(cp.cuda.get_current_stream().ptr)
            total = 0
            entries = []
            for path, r in roots.items():
                nb = int(r.nbytes)
                if nb == 0:
                    continue
                entries.append((path, r, total, nb))
                total += ((nb + 63) // 64) * 64
            base_ptr = self._slab.ensure(total)
            temps = []
            for path, r, off, nb in entries:
                if r.flags.c_contiguous or r.flags.f_contiguous:
                    src = r
                else:
                    src = cp.ascontiguousarray(r)
                    temps.append(src)
                cp.cuda.runtime.memcpyAsync(
                    base_ptr + off, int(src.data.ptr), nb,
                    cp.cuda.runtime.memcpyDeviceToHost, stream_ptr,
                )
                self._layout.append((path, off, nb))
            if temps:
                cp.cuda.Stream.null.synchronize()
        else:
            stream_ptr = int(cp.cuda.get_current_stream().ptr)
            for path, r in roots.items():
                nb = int(r.nbytes)
                if nb == 0:
                    continue
                buf = self._dev_bufs.get(path)
                if buf is None or int(buf.nbytes) != nb:
                    buf = cp.empty(nb, dtype=cp.uint8)
                    self._dev_bufs[path] = buf
                src = r if (r.flags.c_contiguous or r.flags.f_contiguous) else cp.ascontiguousarray(r)
                cp.cuda.runtime.memcpyAsync(
                    int(buf.data.ptr), int(src.data.ptr), nb,
                    cp.cuda.runtime.memcpyDeviceToDevice, stream_ptr,
                )
                self._layout.append((path, 0, nb))

    def restore_into(self, state) -> bool:
        """Restore saved buffers and scalars in-place into ``state``. Returns True on success."""
        import cupy as cp
        roots, _ = _walk_all_roots_and_scalars(state)
        # Verify all saved root paths exist with matching byte sizes before mutating
        for path, _off, nb in self._layout:
            dst = roots.get(path)
            if dst is None or int(dst.nbytes) != nb:
                return False
        # Restore non-GPU scalars/numpy attributes
        for kind, obj, data in self._scalars:
            if kind == "obj":
                for k, v in data.items():
                    object.__setattr__(obj, k, v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v) if isinstance(v, (dict, list, set)) or (hasattr(v, "__dict__") and type(v).__module__.startswith("woof")) else v)
            elif kind == "dict":
                for k, v in data.items():
                    obj[k] = v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v) if isinstance(v, (dict, list, set)) or (hasattr(v, "__dict__") and type(v).__module__.startswith("woof")) else v
            elif kind == "list":
                for i, v in data:
                    if i < len(obj):
                        obj[i] = v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v) if isinstance(v, (dict, list, set)) else v
        stream_ptr = int(cp.cuda.get_current_stream().ptr)
        if self.host:
            base_ptr = self._slab.ptr
            for path, off, nb in self._layout:
                dst = roots[path]
                cp.cuda.runtime.memcpyAsync(
                    int(dst.data.ptr), base_ptr + off, nb,
                    cp.cuda.runtime.memcpyHostToDevice, stream_ptr,
                )
        else:
            for path, _off, nb in self._layout:
                dst = roots[path]
                buf = self._dev_bufs[path]
                cp.cuda.runtime.memcpyAsync(
                    int(dst.data.ptr), int(buf.data.ptr), nb,
                    cp.cuda.runtime.memcpyDeviceToDevice, stream_ptr,
                )
        return True
