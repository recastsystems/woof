"""GPU hail diameter diagnostics. WRF public-domain source is pinned beside
tools/hail_wrf461/translate.py. PSD products use the 0.0005 m^-3 integrated
tail criterion. PSD fields are metres, HAILCAST fields millimetres.
Window maxima reset only after durable history; RUNMAX fields never reset.
"""
from __future__ import annotations
import numpy as np

HISTORY = {
    "hail_maxk1": ("HAIL_MAXK1", "m", "PSD maximum diameter at lowest model level"),
    "hail_max2d": ("HAIL_MAX2D", "m", "PSD maximum diameter over model column"),
    "hail_maxk1_run": ("HAIL_MAXK1_RUN", "m", "Run maximum PSD surface diameter"),
    "hail_max2d_run": ("HAIL_MAX2D_RUN", "m", "Run maximum PSD column diameter"),
    "hailcast_diam_max": ("HAILCAST_DIAM_MAX", "mm", "HAILCAST maximum surviving ice diameter"),
    "hailcast_diam_mean": ("HAILCAST_DIAM_MEAN", "mm", "HAILCAST mean surviving ice diameter"),
    "hailcast_diam_std": ("HAILCAST_DIAM_STD", "mm", "HAILCAST sample diameter standard deviation"),
    "hailcast_runmax": ("HAILCAST_RUNMAX", "mm", "Run maximum HAILCAST surviving ice diameter"),
}
for _index in range(1, 6):
    HISTORY[f"hailcast_dhail{_index}"] = (
        f"HAILCAST_DHAIL{_index}", "mm", f"HAILCAST embryo {_index} diameter")
EMBRYOS = tuple(f"hailcast_dhail{i}" for i in range(1, 6))
PERSISTENT = (*HISTORY, "hailcast_wup_mask", "hailcast_wdur")
# hailcast_version -> column kernel (woof/core/kernels/hail.cu).  Both are
# closed translations of the stone integration (tools/hail_wrf461/translate.py);
# the eligibility mask, cadence and window accumulation are shared.
HAILCAST_KERNELS = {"wrf_39_noaa": "hailcast_columns_wrf39",
                    "wrf_461": "hailcast_columns"}
# The generation follows the RUN, not the resume: a restored state carries the
# one its checkpoint integrated (woof.io.restart.resume_hailcast_version), so
# one forecast never splices two stone models into HAILCAST_RUNMAX.
GENERATION_ATTR = "_hailcast_version"
#: The stone model's nz-level column arrays per thread
#: (``COLUMN_WORKSPACE_ARRAYS`` in both generated headers, checked by
#: tests/test_hail_diagnostic.py).  They live in the ``hail_column_workspace``
#: slot, not in the kernel's per-thread local frame: the CUDA driver backs a
#: local frame for the card's whole resident-thread capacity at the first
#: launch, and HAILCAST's 7,392 B frame cost 1.55 GiB on an RTX 5090 (170 SMs)
#: whether or not a single column integrated a stone.  That reservation is
#: what moved full CONUS HRRR off one 96 GB card when HAILCAST became the
#: default at dx <= 4 km.
HAILCAST_WORKSPACE_ARRAYS = 7
#: Threads one HAILCAST launch runs, each walking every
#: ``HAILCAST_WORKSPACE_THREADS``-th column with its own workspace slice.
#: Only columns whose updraft lasted 15 minutes integrate a stone, so a
#: fixed grid sized well past any card's resident HAILCAST threads keeps
#: the kernel's throughput and bounds the workspace (7 x nz x 32,768
#: floats: 43.75 MiB at 50 levels) independently of the domain.
HAILCAST_WORKSPACE_THREADS = 32768
HAILCAST_BLOCK = 32


def generation(state, cfg):
    """The stone model this run integrates: its checkpoint's, else cfg's."""
    return getattr(state, GENERATION_ATTR, None) or cfg.hailcast_version


def adopt_generation(states, version):
    """Bind a resumed run's generation on every state that steps it."""
    if version is None:
        return
    for state in states:
        if state is not None:
            setattr(state, GENERATION_ATTR, version)


WINDOW = ("hail_maxk1", "hail_max2d", "hailcast_diam_max",
          "hailcast_diam_mean", "hailcast_diam_std", *EMBRYOS)
# WRF diag_nwp's spherical PSD rows; column state supplies actual number and
# volume where transported. A missing moment never substitutes storm intensity.
PSD_ROWS = {
    2: {"density_g": 917., "intercept": 4.e4},
    6: {"density_g": ("wsm6_hail_opt", {0: 500., 1: 700.}),
        "intercept": ("wsm6_hail_opt", {0: 4.e6, 1: 4.e4})},
    # Goddard four-ice with hail: 0.04 and 0.01 cm^-4, 0.3 and 0.9 g cm^-3.
    7: {"density_g": 300., "intercept": 4.e6,
        "density_h": 900., "intercept_h": 1.e6},
    8: {"density_g": 500., "thompson": True},
    9: {"density_g": 400., "density_h": 900.},
    10: {"density_g": ("morr_rimed_ice", {0: 400., 1: 900.})},
    16: {"density_g": ("wdm6_hail_opt", {0: 500., 1: 700.}),
         "intercept": ("wdm6_hail_opt", {0: 4.e6, 1: 4.e4})},
    18: {"density_g": 500., "density_h": 900., "alpha_h": 1.,
         "number_g": "qng", "number_h": "qnh"},
    24: {"density_g": 500., "intercept": 4.e6,
         "density_h": 912., "intercept_h": 4.e4},
    # WDM7 and UDM keep WSM7's graupel and hail distributions.
    26: {"density_g": 500., "intercept": 4.e6,
         "density_h": 912., "intercept_h": 4.e4},
    27: {"density_g": 500., "intercept": 4.e6,
         "density_h": 912., "intercept_h": 4.e4},
    28: {"density_g": 500., "thompson": True},
    # Hail-aware Thompson carries the number (ng) and the volume (qvolg).
    38: {"density_g": 500., "thompson": True},
    40: {"density_g": ("morr_rimed_ice", {0: 400., 1: 900.})},
    97: {"density_g": ("gsfcgce_hail", {0: 400., 1: 917.}),
         "intercept": ("gsfcgce_hail", {0: 4.e6, 1: 2.e5})},
    106: {"density_g": 500., "intercept": 4.e6},
}
# Schemes whose own moments shape the distribution (kernel hail_psd_moments):
# the fields of the two categories, (mass, number, volume, shape) with None for
# what a scheme lacks.  NTU: graupel and hail with their second moments.  P3:
# one or two ice categories with their rime mass; ice that is at least half
# rime counts, at the size of the solid stone of its mass.
_P3_ICE = {"moments": 0, "density_g": 900., "density_h": 900.,
           "graupel": ("qi", "ni", None, "qir"), "hail": ("qi2", "ni2", None, "qir2")}
MOMENT_ROWS = {
    50: _P3_ICE, 51: _P3_ICE, 52: _P3_ICE, 53: _P3_ICE,
    56: {"moments": 1, "density_g": 400., "density_h": 900.,
         "graupel": ("qg", "ng", "vg", "ag"), "hail": ("qh", "nh", None, "ah")},
}
PSD_SLOTS = ("hail_maxk1", "hail_max2d", "hail_maxk1_run", "hail_max2d_run")

def psd_parameters(cfg):
    """Resolve table-selected constants; a new spherical PSD is one row."""
    row = PSD_ROWS.get(cfg.mp_physics)
    if row is None:
        return None
    return {key: value[1][getattr(cfg, value[0])] if isinstance(value, tuple)
            else value for key, value in row.items()}

def tempo_feeds_gsd_hail(cfg):
    """TEMPO under gsd_diagnostics writes HAIL_MAXK1/HAIL_MAX2D from its own
    hail PSD (woof/core/tempo.py), as the fork's Thompson does from its."""
    return bool(cfg.gsd_diagnostics) and int(cfg.mp_physics or 0) == 900

def gsd_owns_psd(cfg):
    """gsd_diagnostics fills HAIL_MAXK1/HAIL_MAX2D itself (fork Thompson table, TEMPO's PSD); every other
    scheme's row is filled here, under gsd_diagnostics as without it."""
    return bool(cfg.gsd_diagnostics) and int(cfg.mp_physics or 0) in (8, 28, 900)

def _native_owns_psd(state, cfg):
    """Whether WRF's ``nwp_diagnostics = 1`` package fills HAIL_MAXK1 and HAIL_MAX2D.

    It computes them for the schemes below (kernels/nwp_hail.cu) and leaves
    zeros for the rest, whose sizes this module adds; strict keeps the zeros.
    """
    from woof.numerics import strict_promised
    from woof.wrf_exact import ENABLED
    return bool(getattr(state, "_native_nwp_prepared", False)) and (
        ENABLED or strict_promised() or cfg.mp_physics in (2, 6, 8, 9, 10, 16, 28, 38, 40, 97))


def enabled(cfg):
    return bool(cfg.gsd_diagnostics) or integrates(cfg)

def integrates(cfg):
    """Whether this domain integrates HAILCAST's stone model."""
    return cfg.hailcast_opt == 1 or (cfg.hailcast_opt == -1 and
            cfg.dx <= 4000 and cfg.dy <= 4000 and cfg.mp_physics != 0)

def hailcast_threads(ncol):
    """Threads (and workspace slices) one HAILCAST launch runs over ``ncol`` columns."""
    blocks = -(-int(ncol) // HAILCAST_BLOCK)
    return min(HAILCAST_WORKSPACE_THREADS, blocks * HAILCAST_BLOCK)

def workspace_shape(nz, ncol):
    return (HAILCAST_WORKSPACE_ARRAYS, int(nz), hailcast_threads(ncol))

def launch_hailcast(version, profiles, ht, dur, outputs, nx, ny, nz, workspace, listing=None):
    """One launch of a generation's stone model over every column.

    ``profiles`` are the eleven (nz, ny, nx) inputs in kernel order, ``outputs``
    the nine planes (five embryos, max, mean, sd, run max), ``workspace`` a
    float32 array of :func:`workspace_shape` (or larger, C-contiguous).  With ``listing``, a float32 plane the
    step no longer reads, binary32 numerics run one stone a thread over the active columns (woof.core.hail_fast).
    """
    shape = workspace_shape(nz, int(nx) * int(ny))
    if (workspace.size < int(np.prod(shape)) or workspace.dtype != np.float32
            or not workspace.flags.c_contiguous):
        raise ValueError(f"HAILCAST workspace must hold C-contiguous float32 {shape}, "
                         f"got {workspace.dtype} {workspace.shape}: a short workspace "
                         "would let threads write past their column slices")
    threads = shape[2]
    if listing is not None:
        from woof.core import hail_fast
        if hail_fast.active():
            hail_fast.launch(version, profiles, ht, dur, outputs, listing, int(nx) * int(ny), int(nz), threads,
                             HAILCAST_BLOCK, workspace)
            return
    _kernel(HAILCAST_KERNELS[version])(
        (threads // HAILCAST_BLOCK,), (HAILCAST_BLOCK,),
        (*profiles, ht, dur, *outputs,
         np.int32(nx), np.int32(ny), np.int32(nz), workspace))

def scratch_shapes(cfg):
    """Exact persistent and rebuilt diagnostic allocations for memory planning."""
    if not enabled(cfg):
        return {}
    plane = (cfg.ny, cfg.nx)
    mass = (cfg.nz, cfg.ny, cfg.nx)
    shapes = {slot: plane for slot in PERSISTENT
              if slot not in PSD_SLOTS or cfg.mp_physics in PSD_ROWS
              or cfg.mp_physics in MOMENT_ROWS
              or tempo_feeds_gsd_hail(cfg)}
    shapes.update({slot: mass for slot in (
        "hail_zero", "hail_temperature", "hail_height", "hail_density")})
    shapes.update(hail_new_mask=plane, hail_new_duration=plane)
    if integrates(cfg):
        shapes["hail_column_workspace"] = workspace_shape(cfg.nz, cfg.ny * cfg.nx)
    return shapes


def initialize(state, cfg):
    if not enabled(cfg):
        return
    for slot, shape in scratch_shapes(cfg).items():
        state.scratch(shape, slot)

def _kernel(name):
    """A kernel of hail.cu; under ``ARWEN_PLUS`` (experimental, opt-in) its binary32 form."""
    from woof.core import arwen_plus
    if arwen_plus.on("ARWEN_PLUS_RADIATION"):
        from woof.core.arwen_plus_acoustic import get_hail_f32_kernel
        return get_hail_f32_kernel(name)
    from woof.core.kernels import get_kernel
    return get_kernel("hail", name)


def update(state, cfg):
    if not enabled(cfg):
        return
    nz,ny,nx=state.p.shape
    shape=(nz,ny,nx); plane=(ny,nx)
    i32=np.int32; f32=np.float32
    grid=((nx*ny+127)//128,);block=(128,)
    # Every slot is a literal at its call so the scratch completeness gate
    # (tests/test_preflight.py) checks each against the registry.
    zero=state.scratch(shape,"hail_zero")
    def species(name):
        value=getattr(state,name,None)
        return zero if value is None else value
    t=state.scratch(shape,"hail_temperature")
    z=state.scratch(shape,"hail_height")
    rho=state.scratch(shape,"hail_density")
    mask=state.scratch(plane,"hail_new_mask")
    _kernel("hail_prepare")(grid,block,
        (state.total_theta(),state.p,state.alt,species("qv"),
         state.phb,state.php,state.w,t,z,rho,mask,
         i32(nx),i32(ny),i32(nz),i32(state.phb.ndim==1)))
    dur=state.scratch(plane,"hail_new_duration")
    _kernel("hail_duration")(grid,block,
        (mask,state.scratch(plane,"hailcast_wup_mask"),state.scratch(plane,"hailcast_wdur"),dur,
         i32(nx),i32(ny),f32(cfg.dt),i32(not (cfg.open_x or cfg.specified or cfg.nested)),i32(not (cfg.open_y or cfg.specified or cfg.nested))))
    state.scratch(plane,"hailcast_wup_mask")[...] = mask
    state.scratch(plane,"hailcast_wdur")[...] = dur
    row=psd_parameters(cfg)
    if row is not None and not gsd_owns_psd(cfg) and not _native_owns_psd(state, cfg):
        ng=row.get("number_g", "ng");nh=row.get("number_h", "nh")
        vg="qvolg";vh="qvolh"
        _kernel("hail_psd")(grid,block,
            (rho,species("qg"),species(ng),species(vg),species("qh"),
             species(nh),species(vh),state.scratch(plane,"hail_maxk1"),state.scratch(plane,"hail_max2d"),
             state.scratch(plane,"hail_maxk1_run"),state.scratch(plane,"hail_max2d_run"),
             i32(nx),i32(ny),i32(nz),i32(getattr(state,ng,None) is not None),
             i32(getattr(state,vg,None) is not None),i32(getattr(state,nh,None) is not None),
             i32(getattr(state,vh,None) is not None),i32(row.get("thompson",False)),
             *(f32(row.get(key,default)) for key,default in (
                 ("density_g",500.),("density_h",900.),("alpha_g",0.),
                 ("alpha_h",0.),("intercept",0.),("intercept_h",0.)))))
    row=MOMENT_ROWS.get(cfg.mp_physics)
    if row is not None and not _native_owns_psd(state, cfg):
        fields=lambda names:tuple(zero if name is None else species(name) for name in names)
        graupel,(hail_mass,hail_number,_,hail_shape)=fields(row["graupel"]),fields(row["hail"])
        _kernel("hail_psd_moments")(grid,block,
            (rho,*graupel,hail_mass,hail_number,hail_shape,
             state.scratch(plane,"hail_maxk1"),state.scratch(plane,"hail_max2d"),
             state.scratch(plane,"hail_maxk1_run"),state.scratch(plane,"hail_max2d_run"),
             i32(nx),i32(ny),i32(nz),i32(row["moments"]),f32(row["density_g"]),f32(row["density_h"])))
    # WRF haildt is seconds. Cadence uses the clock, no GPU-host scalar copy.
    interval=cfg.haildt
    from woof.core.domain_step import domain_elapsed
    start=domain_elapsed(state);end=start+cfg.dt # WRF's curr_secs2
    if integrates(cfg) and (interval<=0 or start==0 or int(end/interval)>int(start/interval)):
        launch_hailcast(generation(state,cfg),
            (t,z,state.p,rho,species("qv"),species("qi"),species("qc"),
             species("qr"),species("qs"),species("qg"),state.w),state.ht,dur,
            (state.scratch(plane,"hailcast_dhail1"),state.scratch(plane,"hailcast_dhail2"),
             state.scratch(plane,"hailcast_dhail3"),state.scratch(plane,"hailcast_dhail4"),
             state.scratch(plane,"hailcast_dhail5"),state.scratch(plane,"hailcast_diam_max"),
             state.scratch(plane,"hailcast_diam_mean"),state.scratch(plane,"hailcast_diam_std"),
             state.scratch(plane,"hailcast_runmax")),nx,ny,nz,
            state.scratch(workspace_shape(nz,nx*ny),"hail_column_workspace"),
            listing=mask)          # already copied to hailcast_wup_mask
def reset_window(state):
    from woof.core.uh_diag import _zero_domain_slot, native_nwp_owns_windows
    existing = getattr(state, "existing_scratch", None)
    gsd_active = existing is not None and (existing("gsd_step_count") is not None
                                            or native_nwp_owns_windows(state))
    for slot in WINDOW:
        if slot in ("hail_maxk1", "hail_max2d") and gsd_active:
            continue
        _zero_domain_slot(state,slot)


def registry_rows(registry):
    """Append the diagnostic's metadata without changing physics selectors."""
    registry.setdefault("diagnostic_packages", {})["hailcast_opt"] = {
        "-1": {"label": "Automatic at grid spacing up to 4 km", "package": "hail_auto", "fields": list(HISTORY)},
        "0": {"label": "Off", "package": "hail_none", "fields": []},
        "1": {"label": "WRF HAILCAST and PSD hail diameter", "package": "hail", "fields": list(HISTORY)},
    }
    registry.setdefault("diagnostic_state", {})["hail"] = {
        slot: {"description": desc, "units": units, "history": True, "restart": True}
        for slot, (_, units, desc) in HISTORY.items()}
    registry["diagnostic_state"]["hail"].update({
        "hailcast_wup_mask": {"units": "1", "history": False, "restart": True},
        "hailcast_wdur": {"units": "s", "history": False, "restart": True}})
    registry["parameters"].update({
        "hailcast_opt": {"type": "integer", "default": -1, "enum": [-1, 0, 1], "per_domain": True, "consuming_read": "woof/core/hail.py"},
        "haildt": {"type": "number", "default": 60.0, "minimum": 0.0, "maximum": 60.0, "per_domain": True, "consuming_read": "woof/core/hail.py"},
        "hailcast_version": {"type": "string", "default": "wrf_39_noaa", "enum": list(HAILCAST_KERNELS), "per_domain": True, "consuming_read": "woof/core/hail.py"}})
