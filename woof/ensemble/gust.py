"""CUDA 10 m wind gust for ensemble members: the single-run map's gust, column by column.

The formula is rw-post's ``group_e::gust::plane`` (tools/rustwx), the one the map renderer, the GRIB2 export and the
column store use, the lower of two:

- the strongest boundary-layer wind that the turbulence below it can bring to the ground against the stability (Brasseur,
  Mon. Wea. Rev. 129 (2001) 5-25). The turbulence is the member's own (QKE, or TKE_PBL); a member whose scheme carries
  none, and every member at its first frame, gets the surface layer's from its friction velocity and buoyancy flux:
  3.75 u*^2 + (k z g wthv / thv)^(2/3) (Mailhot and Benoit, J. Atmos. Sci. 39 (1982) 2249-2266, without their part from
  the boundary-layer top);
- the 10 m wind and 7.71 times the surface layer's turbulent wind (:data:`C_UGN`), from the same two.

Never below the 10 m wind. THE BREAKAGE THE SECOND PREVENTS (24 Dec 2026): in a windy, well-mixed layer the first alone
brings down the wind of its top. On 10 December 2025 (3 km, Ohio valley) it drew 15 m/s at 336 of 433 airport reports
where 56 had it, 4.8 m/s too much; over fourteen woof cases the lower of the two is as near the airports as the nearer
one, within 0.02 m/s, or nearer (rw-post's gust.rs has the table, with two hex days).

The boundary-layer top is the bulk Richardson one (0.25, with the friction-velocity term of Vogelezang and Holtslag
1996). A parcel at height z with virtual potential temperature t comes down where mean TKE below z >=
g (t * integral(dz / thv) - z); that form of the buoyancy integral needs only running sums, so the column is walked once,
a level plane at a time.

Made for every ensemble member (HeadlineDiagnosticCollector(gust=False) leaves it out: nothing here is then compiled,
allocated or run).

A streamed member's host frame is uploaded a level plane at a time (never a 3-D volume) and the walk stops at the
level where every column has passed its boundary-layer top.
"""
from __future__ import annotations
import numpy as np
from woof.certify.kernel_manifest import record_module

#: rw-post's constants (group_e/column.rs), and wrf-core's g for the height of a history level.
GRAVITY, HEIGHT_GRAVITY = 9.81, 9.80665
RD, CP, RV, P0, LV, KARMAN = 287.0, 3.5 * 287.0, 461.6, 1.0e5, 2.501e6, 0.4
RI_CRIT, B_UST, DEN_FLOOR = 0.25, 100.0, 1.0e-10
#: Turbulence energy of the neutral surface layer over the friction velocity squared (rw-post's gust::E_SHEAR).
E_SHEAR = 3.75
#: The surface-layer similarity gust (10 m wind + 7.71 sigma_u, ECMWF IFS Part IV); alone it is the adjoint's measure.
C_UGN = 7.71
KERNEL_OPTIONS = ("--std=c++17", "--fmad=false")
FIELD = "gust"
#: The member frame rows the gust is made from; QFX or LH, and QKE or TKE_PBL, whichever the member carries.
SURFACE = ("HGT", "PSFC", "U10", "V10", "T2", "Q2", "UST")
VOLUMES = ("U", "V", "PH", "PHB", "T", "QVAPOR")
OPTIONAL = ("HFX", "QFX", "LH", "QKE", "TKE_PBL")
INPUTS = VOLUMES + SURFACE

SOURCE = r'''
#define G @G@
#define EPS (@RD@ / @RV@)
static __device__ __forceinline__ double moist(double th, double q) {
    double r = q > 0.0 ? q : 0.0;
    return th * (1.0 + r / EPS) / (1.0 + r);
}
// The six running planes of a column, by name; a pointer into ``run`` would have no binary32 form (gpuwm.fp32_source).
#define E_INT run[cell]
#define S_INT run[cell + cells]
#define Z_PREV run[cell + 2 * cells]
#define E_PREV run[cell + 3 * cells]
#define R_PREV run[cell + 4 * cells]
#define RI_PREV run[cell + 5 * cells]
// One mass level k of every column. status: 0 = still inside its boundary layer, 1 = decided.
extern "C" __global__ void member_gust_level(
    const float *u, const float *v, const float *ph_lo, const float *phb_lo, const float *ph_hi, const float *phb_hi,
    const float *t, const float *qv, const float *tke,
    const float *hgt, const float *psfc, const float *u10, const float *v10, const float *t2, const float *q2,
    const float *ust, const float *hfx, const float *flux, float *gust, int *status, unsigned int *remaining,
    double *run, float *base, int ny, int nx, int k, int nz, int use_tke, int fluxes, int flux_is_qfx) {
    long long cells = (long long)ny * nx, cell = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cells) return;
    const float missing = __int_as_float(0x7fc00000);
    if (k > 0 && status[cell]) return;
    long long j = cell / nx, i = cell - j * nx;
    float *thv0 = base, *u0 = base + cells, *v0 = base + 2 * cells, *z0 = base + 3 * cells;
    double a = u10[cell], b = v10[cell], wind10 = sqrt(a * a + b * b);
    double r2 = q2[cell] < 0.0f ? 0.0 : (double)q2[cell], ps = psfc[cell], us = ust[cell];
    double t_sh = t2[cell], th_sh = t_sh / exp((@RD@ / @CP@) * log(ps / @P0@));
    double thv_g = isnan(r2) ? th_sh : th_sh * (1.0 + r2 / EPS) / (1.0 + r2);
    double z = 0.5 * (((double)ph_lo[cell] + (double)phb_lo[cell]) + ((double)ph_hi[cell] + (double)phb_hi[cell]))
               / @HG@ - (double)hgt[cell];
    double um = 0.5 * ((double)u[j * (nx + 1) + i] + (double)u[j * (nx + 1) + i + 1]);
    double vm = 0.5 * ((double)v[j * nx + i] + (double)v[(j + 1) * nx + i]);
    double thv = (double)(float)moist((double)t[cell] + 300.0, (double)qv[cell]);
    double pbl = 0.0, wthv = 0.0;
    if (fluxes) {
        double rho = ps / (@RD@ * (t_sh * (1.0 + r2 / EPS) / (1.0 + r2))), wth = (double)hfx[cell] / (rho * @CP@);
        double wq = flux_is_qfx ? (double)flux[cell] / rho : (double)flux[cell] / (rho * @LV@), c61 = 1.0 / EPS - 1.0;
        wthv = wth * (1.0 + c61 * (r2 / (1.0 + r2))) + c61 * th_sh * wq;
    }
    if (k == 0) {
        status[cell] = 1; gust[cell] = missing;
        if (isnan(wind10) || isnan(us) || isnan(thv_g) || isnan(thv) || isnan(um) || isnan(vm) || isnan(z)) return;
        if (use_tke == 2 && (isnan(r2) || isnan((double)hfx[cell]) || isnan((double)flux[cell]) || isnan(ps))) return;
        status[cell] = 0; gust[cell] = (float)wind10;
        thv0[cell] = (float)thv; u0[cell] = (float)um; v0[cell] = (float)vm; z0[cell] = (float)z;
        E_INT = 0.0; S_INT = 0.0; Z_PREV = 0.0; RI_PREV = 0.0;
        R_PREV = 1.0 / thv_g;
    } else {
        double du = um - (double)u0[cell], dv = vm - (double)v0[cell], ts = thv0[cell], zs = z0[cell];
        if (isnan(thv) || isnan(z) || isnan(du) || isnan(dv)) { gust[cell] = missing; status[cell] = 1; return; }
        double den = du * du + dv * dv + @B@ * us * us;
        if (den < @DEN@) den = @DEN@;
        double ri = (G / ts) * (thv - ts) * (z - zs) / den;
        if (ri >= @RI@) {
            double zp = Z_PREV;
            pbl = zp + (@RI@ - RI_PREV) / (ri - RI_PREV) * (z - zp);
            status[cell] = 1;
        }
        RI_PREV = ri;
    }
    if (!(status[cell] && z > pbl)) {
        double e, dz = z - Z_PREV, inv = 1.0 / thv;
        if (use_tke == 1) e = tke[cell];
        else {
            double lift = wthv > 0.0 && z > 0.0 ? cbrt(@K@ * z * G * wthv / thv_g) : 0.0;
            e = @ES@ * us * us + lift * lift;
        }
        if (k == 0) E_PREV = e;                                          // the same down to the ground
        E_INT += 0.5 * (E_PREV + e) * dz;
        S_INT += 0.5 * (R_PREV + inv) * dz;
        E_PREV = e; R_PREV = inv;
        double speed = sqrt(um * um + vm * vm);
        if (z > 0.0 && E_INT / z >= G * (thv * S_INT - z) && speed > (double)gust[cell])
            gust[cell] = (float)speed;
    }
    Z_PREV = z;
    if (!status[cell]) {
        if (k + 1 == nz) { gust[cell] = missing; status[cell] = 1; }     // no boundary-layer top in the column
        else atomicAdd(remaining, 1u);
    } else if (fluxes && !isnan(wthv)) {                                 // the lower of the two gusts
        double sig = us > 0.0 ? us : 0.0;
        if (wthv > 0.0 && pbl > 0.0) sig = cbrt(sig * sig * sig + pbl * @K@ * G * wthv / (24.0 * thv_g));
        double similar = wind10 + @C@ * sig;
        if (similar < (double)gust[cell]) gust[cell] = (float)similar;
    }
}
'''
for _name, _value in (("G", GRAVITY), ("HG", HEIGHT_GRAVITY), ("RD", RD), ("CP", CP), ("RV", RV), ("P0", P0),
                      ("LV", LV), ("K", KARMAN), ("RI", RI_CRIT), ("B", B_UST), ("ES", E_SHEAR), ("C", C_UGN), ("DEN", DEN_FLOOR)):
    SOURCE = SOURCE.replace(f"@{_name}@", repr(float(_value)))
_KERNELS = {}


def memory_plan(shape):
    """The per-device, per-grid planes one member frame's gust needs (level planes, never a volume)."""
    from woof.ensemble.batch_storage import BatchArraySpec, BatchMemoryPlan
    ny, nx = (int(n) for n in shape)
    specs = [BatchArraySpec("gust:u", (ny, nx + 1), "shared"), BatchArraySpec("gust:v", (ny + 1, nx), "shared")]
    specs += [BatchArraySpec(f"gust:{name}", (ny, nx), "shared")
              for name in ("ph_0", "phb_0", "ph_1", "phb_1", "t", "qvapor", "tke", "tke_1", "hgt", "psfc", "u10", "v10",
                           "t2", "q2", "ust", "hfx", "flux", "out")]
    specs += [BatchArraySpec("gust:status", (ny, nx), "shared", "int32"),
              BatchArraySpec("gust:run", (6, ny, nx), "shared", "float64"),
              BatchArraySpec("gust:base", (4, ny, nx), "shared"),
              BatchArraySpec("gust:remaining", (1,), "shared", "uint32")]
    return BatchMemoryPlan(tuple(specs), reserved_bytes=0)


def _kernel(xp):
    device = int(xp.cuda.runtime.getDevice())
    if device not in _KERNELS:
        module = xp.RawModule(code=SOURCE, options=KERNEL_OPTIONS)
        _KERNELS[device] = module.get_function("member_gust_level")
        record_module("woof.ensemble.gust", source=SOURCE, options=KERNEL_OPTIONS, module=module)
    return _KERNELS[device]


def member_inputs(*, state, fields, streamed):
    """The frame rows the gust reads, by history name, or None when the member does not carry them all.

    A streamed member's frame holds every row. A resident member's U, V, PH, PHB, HGT, T and QVAPOR are its state's
    (as io.wrfout._device_state_frame writes them, a moving domain's winds made ground-relative), its turbulence the
    rows its own file gets (io.history_layout.turbulence_history_fields), and at its first frame UST, HFX, QFX and LH
    the ones that frame gets (core.start_surface); the rest are its physics output.
    """
    inputs = {name: fields.get(name) for name in INPUTS + OPTIONAL}
    shift = (0.0, 0.0)
    if not streamed:
        inputs.update(U=getattr(state, "u", None), V=getattr(state, "v", None), PH=getattr(state, "php", None),
                      PHB=getattr(state, "phb", None), HGT=getattr(state, "ht", None))
        if inputs["T"] is None and hasattr(state, "total_theta"):
            inputs["T"] = state.total_theta() - np.float32(300.0)
        if inputs["QVAPOR"] is None:
            inputs["QVAPOR"] = getattr(state, "qv", None)
        shift = tuple(getattr(state, "_moving_frame_velocity", None) or (0.0, 0.0))
        physics = getattr(state, "physics", None)
        # THE BREAKAGE THIS PREVENTS (23 Dec 2026): the driver's output table holds no turbulence energy, so a member on
        # the card got a surface-layer gust where its own map draws the turbulence gust (15 m/s over 10 % of the map for
        # 20 %).
        from woof.io.history_layout import turbulence_history_fields
        for name, value in turbulence_history_fields(physics).items():
            if inputs[name] is None:
                inputs[name] = value
        from woof.core import start_surface
        if (all(inputs[name] is not None for name in VOLUMES) and getattr(state, "p", None) is not None
                and start_surface.due(physics)):
            spacing = getattr(physics, "cell_spacing", None)
            cfg = start_surface.config(physics)
            inputs.update(start_surface.rows(inputs, physics.fields, cfg, pressure=state.p, shift=shift,
                                             spacing=spacing(cfg) if callable(spacing) else None))
    if any(inputs[name] is None for name in INPUTS):
        return None
    if turbulence(inputs)[0] is None and not _fluxes(inputs):
        return None
    return inputs, shift


def _fluxes(inputs):
    """Whether the member has the surface fluxes of the similarity gust (and of the surface layer's energy)."""
    return inputs.get("HFX") is not None and (inputs.get("QFX") is not None or inputs.get("LH") is not None)


def turbulence(inputs):
    """(volume, factor) of the turbulence the member really carries: QKE / 2, else TKE_PBL; (None, 0) for neither, which
    leaves the surface layer's (:func:`surface_energy`).

    MYNN evolves QKE and leaves the separate TKE_PBL carrier at zero, and every scheme's carrier holds one start value
    in every cell until its first call (Shin-Hong's TKE_PBL holds it for good), so a carrier without two different
    positive values is passed over (rw-post's ``gust::written``).
    """
    for name, factor in (("QKE", 0.5), ("TKE_PBL", 1.0)):
        value = inputs.get(name)
        if value is not None and _written(value):
            return value, factor
    return None, 0.0


def _written(volume):
    """Whether a turbulence volume holds two different positive values, read a level at a time from the ground."""
    first = None
    for level in volume:
        if isinstance(level, np.ndarray):
            xp = np
        else:
            import cupy as xp
        positive = level > 0
        high = float(xp.where(positive, level, 0.0).max())
        if high <= 0.0:
            continue
        low = float(xp.where(positive, level, np.inf).min())
        if low != high or (first is not None and low != first):
            return True
        first = low
    return False


def diagnose(inputs, *, workspace, array_module, shift=(0.0, 0.0)):
    """Fill ``workspace['gust:out']`` with the member's 10 m gust (m/s, float32; NaN where it cannot be said).

    ``inputs``: U (nz, ny, nx + 1), V (nz, ny + 1, nx), PH and PHB (nz + 1, ny, nx; PHB may be one value per level),
    T (perturbation potential temperature) and QVAPOR (nz, ny, nx), the :data:`SURFACE` rows and what the member has
    of :data:`OPTIONAL` (ny, nx; QKE and TKE_PBL by level); host or device arrays. ``shift``: a moving domain's
    (umove, vmove), added to U and V as the history writer adds them. Returns the output plane.
    """
    xp = array_module
    out = workspace["gust:out"]
    ny, nx = (int(n) for n in out.shape)
    u, v, ph, phb, t, qv = (inputs[name] for name in VOLUMES)
    nz = int(u.shape[0]) if getattr(u, "ndim", 0) == 3 else -1
    if (nz < 1 or tuple(u.shape) != (nz, ny, nx + 1) or tuple(v.shape) != (nz, ny + 1, nx)
            or tuple(ph.shape) != (nz + 1, ny, nx) or (tuple(phb.shape) not in ((nz + 1,), (nz + 1, ny, nx)))
            or tuple(t.shape) != (nz, ny, nx) or tuple(qv.shape) != (nz, ny, nx)):
        raise ValueError("member gust needs staggered U, V, PH and PHB, and T and QVAPOR, on the output grid")

    def load(target, value, add=0.0):
        if getattr(value, "ndim", 0) == 2 and tuple(value.shape) != tuple(target.shape):
            raise ValueError("member gust surface rows differ from the output grid")
        if isinstance(value, np.ndarray) or np.isscalar(value):
            plane = np.broadcast_to(np.asarray(value, dtype=np.float32), target.shape)
            target.set(np.ascontiguousarray(plane + np.float32(add) if add else plane))
        elif add:
            xp.add(xp.asarray(value, dtype=np.float32), np.float32(add), out=target)
        else:
            xp.copyto(target, value, casting="same_kind")
        return target

    surface = [load(workspace[f"gust:{name.lower()}"], inputs[name]) for name in SURFACE]
    tke, factor = turbulence(inputs)
    use_tke = tke is not None
    # TKE_PBL (factor 1) is on the full levels in the member's file: an engine frame that still has one value a layer
    # gets there the zero top face the writer adds (io.wrfout), and each layer the mean of its two faces.
    staggered = use_tke and factor == 1.0
    if use_tke and tuple(tke.shape) not in ((nz, ny, nx), (nz + 1, ny, nx)):
        raise ValueError("member gust: the turbulence energy is not on the output grid")
    hfx, flux, is_qfx = workspace["gust:hfx"], workspace["gust:flux"], inputs.get("QFX") is not None
    fluxes = _fluxes(inputs)
    if fluxes:
        load(hfx, inputs["HFX"])
        load(flux, inputs["QFX"] if is_qfx else inputs["LH"])
    status, remaining, energy = workspace["gust:status"], workspace["gust:remaining"], workspace["gust:tke"]
    kernel = _kernel(xp)
    cells = ny * nx
    lo, hi = ("ph_0", "phb_0"), ("ph_1", "phb_1")
    load(workspace["gust:" + lo[0]], ph[0])
    load(workspace["gust:" + lo[1]], phb[0])
    for k in range(nz):
        load(workspace["gust:" + hi[0]], ph[k + 1])
        load(workspace["gust:" + hi[1]], phb[k + 1])
        load(workspace["gust:u"], u[k], shift[0])
        load(workspace["gust:v"], v[k], shift[1])
        load(workspace["gust:t"], t[k])
        load(workspace["gust:qvapor"], qv[k])
        if use_tke:
            load(energy, tke[k])
            if staggered and k + 1 < int(tke.shape[0]):
                energy += load(workspace["gust:tke_1"], tke[k + 1])
            energy *= np.float32(factor * (0.5 if staggered else 1.0))
        remaining.fill(0)
        kernel(((cells + 255) // 256,), (256,),
               (workspace["gust:u"], workspace["gust:v"], workspace["gust:" + lo[0]], workspace["gust:" + lo[1]],
                workspace["gust:" + hi[0]], workspace["gust:" + hi[1]], workspace["gust:t"], workspace["gust:qvapor"],
                energy, *surface, hfx, flux, out, status, remaining, workspace["gust:run"], workspace["gust:base"],
                np.int32(ny), np.int32(nx), np.int32(k), np.int32(nz), np.int32(1 if use_tke else 2),
                np.int32(fluxes), np.int32(is_qfx)))
        if k + 1 < nz and int(remaining.get()[0]) == 0:
            break
        lo, hi = hi, lo
    return out


def _lift(f):
    """Upward buoyancy flux over the virtual potential temperature, times k g (m2 s-3), from binary64 history rows."""
    eps, r2 = RD / RV, np.where(f["Q2"] < 0, 0.0, f["Q2"])
    vf, c61, th_sh = (1 + r2 / eps) / (1 + r2), 1 / eps - 1, f["T2"] / (f["PSFC"] / P0) ** (RD / CP)
    rho = f["PSFC"] / (RD * f["T2"] * vf)
    wq = f["QFX"] / rho if f.get("QFX") is not None else f["LH"] / (rho * LV)
    wthv = f["HFX"] / (rho * CP) * (1 + c61 * r2 / (1 + r2)) + c61 * th_sh * wq
    return KARMAN * GRAVITY * np.maximum(wthv, 0.0) / (th_sh * vf)


def surface_energy(f, z):
    """The surface layer's turbulence energy (m2 s-2) at the heights ``z`` above ground, from binary64 history rows."""
    return E_SHEAR * f["UST"] ** 2 + np.cbrt(np.maximum(z, 0.0) * _lift(f)) ** 2


def _lower(f, gust, wind10, pbl):
    """``gust``, or the similarity gust where that is lower."""
    if not _fluxes(f):
        return gust
    similar = wind10 + C_UGN * np.cbrt(np.maximum(f["UST"], 0.0) ** 3 + np.maximum(pbl, 0.0) * _lift(f) / 24.0)
    return np.where(similar < gust, similar, gust)


def host_gust(rows):
    """The gust of one history frame on the host (NumPy, whole planes), or None when it lacks the rows.

    The kernel's walk, for a caller that scores saved history files (woof.verify.ensemble)."""
    found = member_inputs(state=None, fields=rows, streamed=True)
    if found is None:
        return None
    raw = found[0]
    tke, factor = turbulence(raw)
    f = {name: np.asarray(value, np.float64) for name, value in raw.items() if value is not None}
    eps = RD / RV
    stag = f["PH"] + (f["PHB"] if f["PHB"].ndim == 3 else f["PHB"][:, None, None])
    z = 0.5 * (stag[:-1] + stag[1:]) / HEIGHT_GRAVITY - f["HGT"]
    u, v = 0.5 * (f["U"][..., :-1] + f["U"][..., 1:]), 0.5 * (f["V"][:, :-1] + f["V"][:, 1:])
    qv = np.maximum(f["QVAPOR"], 0.0)
    thv = ((f["T"] + 300.0) * (1 + qv / eps) / (1 + qv)).astype(np.float32).astype(np.float64)
    r2, us, wind10 = np.where(f["Q2"] < 0, 0.0, f["Q2"]), f["UST"], np.sqrt(f["U10"] ** 2 + f["V10"] ** 2)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        th_sh = f["T2"] / (f["PSFC"] / P0) ** (RD / CP)
        thv_g = np.where(np.isnan(r2), th_sh, th_sh * (1 + r2 / eps) / (1 + r2))
        missing = np.isnan(wind10) | np.isnan(us) | np.isnan(thv_g) | np.isnan(thv[0] + u[0] + v[0] + z[0])
        if tke is not None:
            tke = np.asarray(tke, np.float64) * factor
            tke = 0.5 * (tke[:-1] + tke[1:]) if tke.shape[0] == z.shape[0] + 1 else tke
        else:
            tke = surface_energy(f, z)
            missing |= np.isnan(tke[0])
        gust, pbl = wind10.copy(), np.full(z.shape[1:], np.nan)
        inside = ~missing
        e_int, s_int, ri_prev, z_prev = (np.zeros(z.shape[1:]) for _ in range(4))
        e_prev, r_prev = tke[0], 1.0 / thv_g
        for k in range(z.shape[0]):
            taken = inside
            if k:
                du, dv = u[k] - u[0], v[k] - v[0]
                broken = inside & np.isnan(thv[k] + z[k] + du + dv)
                missing, inside = missing | broken, inside & ~broken
                den = np.maximum(du * du + dv * dv + B_UST * us * us, DEN_FLOOR)
                ri = (GRAVITY / thv[0]) * (thv[k] - thv[0]) * (z[k] - z[0]) / den
                over = inside & (ri >= RI_CRIT)
                pbl = np.where(over, z_prev + (RI_CRIT - ri_prev) / (ri - ri_prev) * (z[k] - z_prev), pbl)
                taken = inside & ~(over & (z[k] > pbl))
                inside, ri_prev = inside & ~over, ri
            dz, inverse = z[k] - z_prev, 1.0 / thv[k]
            e_int, s_int = e_int + 0.5 * (e_prev + tke[k]) * dz, s_int + 0.5 * (r_prev + inverse) * dz
            e_prev, r_prev, speed = tke[k], inverse, np.sqrt(u[k] ** 2 + v[k] ** 2)
            down = taken & (z[k] > 0) & (e_int / z[k] >= GRAVITY * (thv[k] * s_int - z[k])) & (speed > gust)
            gust = np.where(down, speed, gust)
            z_prev = z[k]
            if not inside.any():
                break
        gust = _lower(f, gust, wind10, pbl)
    # A column with no boundary-layer top has none, as in the kernel.
    return np.where(missing | inside, np.nan, gust).astype(np.float32)


def reference(frame=None, wspd=None, pblh=None, wspd10=None, *, height_agl=None):
    """NumPy transcription of rw-post's ``group_e::column::gust`` for tests, from a history frame's rows.

    With 3.0.19's arguments, ``(height_agl, wspd, pblh, wspd10)``, it computes 3.0.19's rule (:func:`frame_columns`).

    The buoyancy integral is summed over the layers for each level, as the Rust code writes it, so the kernel's
    running-sum form is checked against another arithmetic.
    """
    if wspd is not None:
        return _reference_3_0_19(frame if height_agl is None else height_agl, wspd, pblh, wspd10)
    f = {name: None if value is None else np.asarray(value, np.float64) for name, value in frame.items()}
    eps = RD / RV
    stag = f["PH"] + (f["PHB"] if f["PHB"].ndim == 3 else f["PHB"][:, None, None])
    z = 0.5 * (stag[:-1] + stag[1:]) / HEIGHT_GRAVITY - f["HGT"]
    u, v = 0.5 * (f["U"][..., :-1] + f["U"][..., 1:]), 0.5 * (f["V"][:, :-1] + f["V"][:, 1:])
    moist = lambda th, r: th * (1 + r / eps) / (1 + r)
    thv = moist(f["T"] + 300.0, np.maximum(f["QVAPOR"], 0)).astype(np.float32).astype(np.float64)
    tke, factor = turbulence({name: frame.get(name) for name in ("QKE", "TKE_PBL")})
    if tke is not None:
        tke = np.asarray(tke, np.float64) * factor
        tke = 0.5 * (tke[:-1] + tke[1:]) if tke.shape[0] == z.shape[0] + 1 else tke
    else:
        tke = surface_energy(f, z)
    r2 = np.maximum(f["Q2"], 0)
    th_sh = f["T2"] / (f["PSFC"] / P0) ** (RD / CP)
    wind10, out = np.hypot(f["U10"], f["V10"]), np.full(f["HGT"].shape, np.nan)
    nz = z.shape[0]
    for c in np.ndindex(out.shape):
        at, s, us = (slice(None), *c), wind10[c], f["UST"][c]
        zc, tc, uc, vc = z[at], thv[at], u[at], v[at]
        thg = moist(th_sh[c], r2[c])
        if np.isnan([s, us, thg]).any() or np.isnan([zc[0], tc[0], uc[0], vc[0]]).any():
            continue
        pbl, last, below = np.nan, 0.0, zc[0]
        for k in range(1, nz):
            den = max((uc[k] - uc[0]) ** 2 + (vc[k] - vc[0]) ** 2 + B_UST * us * us, DEN_FLOOR)
            ri = GRAVITY / tc[0] * (tc[k] - tc[0]) * (zc[k] - zc[0]) / den
            if np.isnan(ri):
                break
            if ri >= RI_CRIT:
                pbl = below + (RI_CRIT - last) / (ri - last) * (zc[k] - below)
                break
            last, below = ri, zc[k]
        if np.isnan(pbl):
            continue
        gust = s
        for kp in range(nz):
            if zc[kp] > pbl:
                break
            zs = np.concatenate(([0.0], zc[:kp + 1]))
            e = np.concatenate(([tke[(0, *c)]], tke[at][:kp + 1]))
            env = np.concatenate(([thg], tc[:kp + 1]))
            b = GRAVITY * (tc[kp] - env) / env
            area = lambda y: float((0.5 * (y[:-1] + y[1:]) * np.diff(zs)).sum())
            if zc[kp] > 0 and area(e) / zc[kp] >= area(b):
                gust = max(gust, np.hypot(uc[kp], vc[kp]))
        out[c] = _lower({name: None if value is None else value[c] for name, value in f.items() if name not in
                         ("U", "V", "PH", "PHB", "T", "QVAPOR", "QKE", "TKE_PBL")}, gust, s, pbl)
    return out.astype(np.float32)


# --- Names of 3.0.19, kept for programs that import them ---


def frame_columns(u, v, ph, phb, hgt, u10, v10):
    """wrf-core's height_agl, wspd and wspd10 (float64) from a history frame's rows, for :func:`reference`."""
    u, v, ph, phb = (np.asarray(a, np.float64) for a in (u, v, ph, phb))
    stag = ph + (phb if phb.ndim == 3 else phb[:, None, None])
    height_agl = (0.5 * (stag[:-1] + stag[1:])) / HEIGHT_GRAVITY - np.asarray(hgt, np.float64)
    ua, va = 0.5 * (u[..., :-1] + u[..., 1:]), 0.5 * (v[:, :-1] + v[:, 1:])
    wspd = np.sqrt(ua * ua + va * va)
    u10, v10 = np.asarray(u10, np.float64), np.asarray(v10, np.float64)
    return height_agl, wspd, np.sqrt(u10 * u10 + v10 * v10)


def _reference_3_0_19(height_agl, wspd, pblh, wspd10):
    """NumPy transcription of ``rustwx_calc::surface::gust_10m`` for tests: [nz][cells] float64 columns."""
    height_agl, wspd = np.asarray(height_agl, np.float64), np.asarray(wspd, np.float64)
    pblh, wspd10 = np.asarray(pblh, np.float64).ravel(), np.asarray(wspd10, np.float64).ravel()
    nz = height_agl.shape[0]
    height_agl, wspd = height_agl.reshape(nz, -1), wspd.reshape(nz, -1)
    values = np.full(pblh.size, np.nan, np.float32)
    for i in range(pblh.size):
        zpbl, wind10 = pblh[i], wspd10[i]
        if not (np.isfinite(zpbl) and np.isfinite(wind10)):
            continue
        k = 0
        while k + 1 < nz and height_agl[k, i] < zpbl:
            k += 1
        top = wspd[k, i]
        if not np.isfinite(top):
            continue
        damp = 1.0 - min(max(zpbl, 0.0) / 2000.0, 0.5)
        values[i] = np.float32(max(wind10 + (top - wind10) * damp, wind10))
    return values
