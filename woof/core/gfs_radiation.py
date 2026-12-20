"""GFS v17 radiation group on the GPU (suite gfs_v17, experimental, opt-in).

RTE+RRTMGP configured as ufs-weather-model f268a330's test control_p8_rrtmgp configures it (do_RRTMGP; LW g128 and
SW g112 k-distributions; McICA with GFS's host seeds, isubc 2; decorrelation-length overlap,
iovr 3 with Hogan's latitude-dependent length, idcor 1; LW cloud scattering by the Tang et al.
2018 rescaling, doGP_lwscat; GFS's LUT cloud optics with three ice-roughness classes; rain and
snow optics; convective cloud water smeared into the grid-mean clouds, doGP_smearclds; the
Thompson-branch Xu-Randall cloud fraction; CO2 from the GFS monthly 2-D maps, ico2 2; the
NOAA TIM-scale TSI table with the 11-year cycle, isol 2; CH4, N2O and O2 at GFS's values),
together with dcyc2t3, which rescales the hourly shortwave heating and surface fluxes by the
solar zenith angle and the surface longwave by the surface air temperature every step.

Not bitwise to anything in this repository before it; it is transcribed from ccpp-physics
8b1a008 (Apache-2.0) and rte-rrtmgp v1.9.3 (BSD-3-Clause), whose files and lines are named in
kernels/gfs_rrtmgp.cu. The release source checkout includes tests/test_gfs_radiation.py, which compares
radiation on real 60 km columns with archived output from the Fortran reference.

TEMPO (imp_physics 88): stock GFS_rrtmgp_cloud_mp.F90 has no branch for 88 (only 8 and 11),
so stock RRTMGP with TEMPO passes RRTMGP no clouds at all. Here 88 is routed through the
Thompson branch with TEMPO's own effective radii; the reference applies the same one-line
routing (ref patch GFS_rrtmgp_cloud_mp-tempo.patch).

Aerosols (iaer 1011, MERRA-2 climatology with GFS's own optics tables) enter as per-band
optical properties; this module takes them as inputs (zero by default), and for the gfs_v17
suite woof.core.gfs_radiation_inputs makes them from the MERRA-2 climatology.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np
from woof.io.netcdf_serialization import netcdf4_session

ACTIVE_GASES = ("h2o", "co2", "o3", "n2o", "ch4", "o2")
GAS_SRC_CODE = {"h2o": 0, "co2": 1, "o3": 2, "n2o": 3, "ch4": 4, "o2": 5}

# radiation_gases.F90 defaults
CO2VMR_DEF, N2OVMR_DEF, CH4VMR_DEF, O2VMR_DEF = 350.0e-6, 0.31e-6, 1.50e-6, 0.209
# physcons.F90
CON_G, CON_RD, CON_RV, CON_CP = 9.80665, 2.8705e2, 4.6150e2, 1.0046e3
CON_TTP, CON_T0C, CON_PI = 2.7316e2, 2.7315e2, 4.0 * math.atan(1.0)
CON_EPSQS, CON_EPSQ = 1.0e-10, 1.0e-12
CON_EPS = CON_RD / CON_RV
CON_EPSM1 = CON_RD / CON_RV - 1.0
CON_FVIRT = CON_RV / CON_RD - 1.0
CON_SBC = 5.670400e-8
CON_CVAP, CON_CLIQ, CON_CSOL = 1.8460e3, 4.1855e3, 2.1060e3
CON_HVAP, CON_HFUS, CON_PSAT = 2.5000e6, 3.3358e5, 6.1078e2


GFS_RADIATION_FILES = (
    "rrtmgp-data-lw-g128-210809.nc", "rrtmgp-data-sw-g112-210809.nc",
    "rrtmgp-cloud-optics-coeffs-lw.nc", "rrtmgp-cloud-optics-coeffs-sw.nc",
    "solarconstant_noaa_an.txt",
) + tuple(f"co2historicaldata_{y}.txt" for y in range(2020, 2026))


def _data_dir(explicit=None):
    """The folder a configuration reads: the one the bound forecast resolves
    (woof.core.gfs_radiation_fix.ensure_radiation_data_dir: an explicit ``data_dir``, WOOF_GFS_RADIATION_DATA or
    WOOF_GFS_FIX_DIR checked by size and sha256 and completed from the verified cache when partial, else NOAA's fix
    files fetched once into the cache and checked).  THE BREAKAGE THIS PREVENTS: the tables left the wheels for the
    fetched tier, and this still named the old packaged folder, so GfsRadiation(nlay) and its twin failed on the first
    table of a fresh install; and a configuration given ``data_dir`` read that folder unchecked, so a partial or
    NOAA-named folder failed on its first missing table."""
    from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
    return ensure_radiation_data_dir(explicit)


def _pinned(data_dir, name):
    """``name`` in ``data_dir`` under its runtime name or one of its NOAA names (the fix-file manifest's aliases),
    checked by size and sha256 against that manifest (woof.core.gfs_radiation_fix.resolve_fix_file)."""
    from woof.core.gfs_radiation_fix import resolve_fix_file
    return resolve_fix_file(data_dir, name)


def _strings(var):
    a = var[:]
    out = []
    for row in np.asarray(a):
        if isinstance(row, (bytes, np.bytes_)):
            s = row.decode()
        else:
            s = b"".join(x for x in row.tolist() if x).decode() if row.dtype.kind == "S" else "".join(row.tolist())
        out.append(s.strip().lower())
    return out


# --------------------------------------------------------------------------------------------
# k-distribution, reduced to the active gases as init_abs_coeffs reduces it
# --------------------------------------------------------------------------------------------
@netcdf4_session()
def load_gas_table(path, kind):
    import netCDF4
    nc = netCDF4.Dataset(path)
    nc.set_auto_mask(False)
    g = lambda n: np.asarray(nc.variables[n][:])
    gas_full = _strings(nc.variables["gas_names"])
    avail = set(ACTIVE_GASES)
    gas_red = [n for n in gas_full if n in avail]
    ngas = len(gas_red)
    key = g("key_species").astype(np.int64)           # [b][l][p] == Fortran (p,l,b)
    band_lims = g("bnd_limits_gpt").astype(np.int32)   # [b][2] 1-based
    band_wn = g("bnd_limits_wavenumber").astype(np.float64)
    nbnd = band_lims.shape[0]
    press_ref = g("press_ref").astype(np.float64)
    temp_ref = g("temp_ref").astype(np.float64)
    press_ref_trop = float(g("press_ref_trop"))
    vmr_ref = g("vmr_ref").astype(np.float64)          # [t][a][l]
    ntemp = temp_ref.size
    vred = np.empty((ntemp, ngas + 1, 2))
    vred[:, 0, :] = vmr_ref[:, 0, :]
    for i, n in enumerate(gas_red, start=1):
        idx = gas_full.index(n) + 1                    # 1-based position in the full list
        vred[:, i, :] = vmr_ref[:, idx, :]
    kmajor = np.ascontiguousarray(np.transpose(g("kmajor").astype(np.float64), (3, 1, 2, 0)))  # [g][p][e][t]
    ngpt, np1, neta, _ = kmajor.shape
    npres = np1 - 1
    gas_minor = _strings(nc.variables["gas_minor"])
    ident = _strings(nc.variables["identifier_minor"])

    def reduce_minor(atm):
        mg = _strings(nc.variables[f"minor_gases_{atm}"])
        lims = g(f"minor_limits_gpt_{atm}").astype(np.int64)
        dens = g(f"minor_scales_with_density_{atm}").astype(np.int64) != 0
        scal = _strings(nc.variables[f"scaling_gas_{atm}"])
        comp = g(f"scale_by_complement_{atm}").astype(np.int64) != 0
        kst = g(f"kminor_start_{atm}").astype(np.int64)
        kmin = g(f"kminor_{atm}").astype(np.float64)    # [t][e][c]
        present = [gas_minor[ident.index(m)] in avail for m in mg]
        tot = sum(int(lims[i, 1] - lims[i, 0] + 1) for i in range(len(mg)) if present[i])
        newk = np.empty((tot, kmin.shape[1], kmin.shape[0]))   # [c][e][t]
        L, D, C, I, S, K = [], [], [], [], [], []
        n_elim = 0
        for i, m in enumerate(mg):
            ng = int(lims[i, 1] - lims[i, 0] + 1)
            if present[i]:
                ks = int(kst[i]) - n_elim
                for j in range(ng):
                    newk[ks + j - 1] = kmin[:, :, int(kst[i]) + j - 1].T
                L.append(lims[i]); D.append(int(dens[i])); C.append(int(comp[i])); K.append(ks)
                gname = gas_minor[ident.index(m)]
                I.append(gas_red.index(gname) + 1)
                S.append(gas_red.index(scal[i]) + 1 if scal[i] in gas_red else -1)
            else:
                n_elim += ng
        return dict(lims=np.asarray(L, np.int32).reshape(-1, 2), dens=np.asarray(D, np.int32),
                    compl=np.asarray(C, np.int32), idx=np.asarray(I, np.int32), scal=np.asarray(S, np.int32),
                    kstart=np.asarray(K, np.int32), k=np.ascontiguousarray(newk))

    minors = [reduce_minor("lower"), reduce_minor("upper")]
    # key species reduced, flavors, g-point flavors
    kred = np.zeros_like(key)
    for b in range(key.shape[0]):
        for l in range(key.shape[1]):
            for p in range(key.shape[2]):
                v = int(key[b, l, p])
                kred[b, l, p] = (gas_red.index(gas_full[v - 1]) + 1) if v != 0 else 0

    def rewrite(pair):
        return (2, 2) if pair == (0, 0) else pair
    klist = [rewrite((int(kred[b, l, 0]), int(kred[b, l, 1]))) for b in range(nbnd) for l in range(2)]
    flavor = []
    for pr in klist:
        if pr not in flavor:
            flavor.append(pr)
    gpt_band = np.empty(ngpt, np.int32)
    for b in range(nbnd):
        gpt_band[band_lims[b, 0] - 1: band_lims[b, 1]] = b
    gpf = np.empty((ngpt, 2), np.int32)
    for gg in range(ngpt):
        for l in range(2):
            b = gpt_band[gg]
            gpf[gg, l] = flavor.index(rewrite((int(kred[b, l, 0]), int(kred[b, l, 1])))) + 1
    tmin, tmax = float(temp_ref[0]), float(temp_ref[-1])
    pmin, pmax = float(press_ref[-1]), float(press_ref[0])
    T = dict(kind=kind, gas_names=gas_red, ngas=ngas, ngpt=ngpt, nbnd=nbnd, ntemp=ntemp, neta=neta, npres=npres,
             nflav=len(flavor), idx_h2o=gas_red.index("h2o") + 1, band_lims=band_lims, band_wn=band_wn,
             gpt_band=gpt_band, gpoint_flavor=gpf, flavor=np.asarray(flavor, np.int32), kmajor=kmajor,
             vmr_ref=np.ascontiguousarray(vred), press_ref_log=np.array([math.log(x) for x in press_ref]),
             temp_ref=temp_ref, temp_ref_min=tmin, temp_ref_max=tmax, press_ref_min=pmin, press_ref_max=pmax,
             press_ref_log_delta=(math.log(pmin) - math.log(pmax)) / (press_ref.size - 1),
             temp_ref_delta=(tmax - tmin) / (ntemp - 1),
             press_ref_trop=math.exp(math.log(press_ref_trop)), minors=minors,
             gas_src=np.asarray([GAS_SRC_CODE[n] for n in gas_red], np.int32))
    if kind == "lw":
        T["pfrac"] = np.ascontiguousarray(np.transpose(g("plank_fraction").astype(np.float64), (3, 1, 2, 0)))
        T["totplnk"] = np.ascontiguousarray(g("totplnk").astype(np.float64))      # [b][T]
        T["nplanck"] = T["totplnk"].shape[1]
        T["totplnk_delta"] = (tmax - tmin) / (T["nplanck"] - 1)
        T["opt_angle_fit"] = np.ascontiguousarray(g("optimal_angle_fit").astype(np.float64))  # [b][2]
    else:
        T["krayl"] = np.ascontiguousarray(np.stack([np.transpose(g("rayl_lower").astype(np.float64), (2, 1, 0)),
                                                    np.transpose(g("rayl_upper").astype(np.float64), (2, 1, 0))]))
        q = g("solar_source_quiet").astype(np.float64)
        fa = g("solar_source_facular").astype(np.float64)
        ss = g("solar_source_sunspot").astype(np.float64)
        mg = float(np.float32(g("mg_default")))
        sb = float(np.float32(g("sb_default")))
        a_off, b_off = 0.1495954, 0.00066696
        T["solar_source"] = np.array([q[i] + (mg - a_off) * fa[i] + (sb - b_off) * ss[i] for i in range(ngpt)])
    nc.close()
    return T


@netcdf4_session()
def load_cloud_table(path, nrghice=3):
    import netCDF4
    nc = netCDF4.Dataset(path)
    nc.set_auto_mask(False)
    g = lambda n: np.asarray(nc.variables[n][:]).astype(np.float64)
    out = dict(radliq_lwr=float(g("radliq_lwr")), radliq_upr=float(g("radliq_upr")),
               radice_lwr=float(g("radice_lwr")), radice_upr=float(g("radice_upr")))
    for n in ("extliq", "ssaliq", "asyliq"):
        out[n] = np.ascontiguousarray(g("lut_" + n))                 # [b][s]
    for n in ("extice", "ssaice", "asyice"):
        out[n] = np.ascontiguousarray(g("lut_" + n)[nrghice - 1])    # [b][s], roughness class nrghice
    out["nbnd"], out["nliq"] = out["extliq"].shape
    out["nice"] = out["extice"].shape[1]
    out["liq_step"] = (out["radliq_upr"] - out["radliq_lwr"]) / float(out["nliq"] - 1)
    out["ice_step"] = (out["radice_upr"] - out["radice_lwr"]) / float(out["nice"] - 1)
    nc.close()
    return out


# --------------------------------------------------------------------------------------------
# funcphys gpvs table (fpvsx), radiation_astronomy sol_update, radiation_gases gas_update
# --------------------------------------------------------------------------------------------
def fpvs_table():
    nx = 7501
    xmin, xmax = 180.0, 330.0
    xinc = (xmax - xmin) / (nx - 1)
    c2 = 1.0 / xinc
    c1 = 1.0 - xmin * c2
    tliq, tice = CON_TTP, CON_TTP - 20.0
    dldtl = CON_CVAP - CON_CLIQ
    xponal = -dldtl / CON_RV
    xponbl = -dldtl / CON_RV + CON_HVAP / (CON_RV * CON_TTP)
    dldti = CON_CVAP - CON_CSOL
    heati = CON_HVAP + CON_HFUS
    xponai = -dldti / CON_RV
    xponbi = -dldti / CON_RV + heati / (CON_RV * CON_TTP)
    tb = np.empty(nx)
    for jx in range(1, nx + 1):
        t = xmin + (jx - 1) * xinc
        tr = CON_TTP / t
        if t >= tliq:
            v = CON_PSAT * (tr ** xponal) * math.exp(xponbl * (1.0 - tr))
        elif t < tice:
            v = CON_PSAT * (tr ** xponai) * math.exp(xponbi * (1.0 - tr))
        else:
            w = (t - tice) / (tliq - tice)
            pvl = CON_PSAT * (tr ** xponal) * math.exp(xponbl * (1.0 - tr))
            pvi = CON_PSAT * (tr ** xponai) * math.exp(xponbi * (1.0 - tr))
            v = w * pvl + (1.0 - w) * pvi
        tb[jx - 1] = v
    return tb, c1, c2, nx


def _ftrunc_div(a, b):
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def _jdn_f(iyear, month, iday):
    # Fliegel and Van Flandern (1968), Fortran integer division (truncating)
    t = _ftrunc_div(month - 14, 12)
    return (iday - 32075 + _ftrunc_div(1461 * (iyear + 4800 + t), 4)
            + _ftrunc_div(367 * (month - 2 - t * 12), 12)
            - _ftrunc_div(3 * _ftrunc_div(iyear + 4900 + t, 100), 4))


def solar_constant_noaa(path, year):
    """sol_update, isolflg 2: annual TSI table with the 11-year cycle wrap."""
    with open(path) as f:
        toks = f.readline().split()
        iyr1, iyr2, icy1, icy2 = (int(x) for x in toks[:4])
        smean = float(toks[4])
        rows = {}
        for line in f:
            p = line.split()
            if len(p) >= 2:
                try:
                    rows.setdefault(int(p[0]), float(p[1]))
                except ValueError:
                    break
    iyr = year
    if iyr < iyr1:
        icy = icy1 - iyr1 + 1
        while iyr < iyr1:
            iyr += icy
    elif iyr > iyr2:
        icy = iyr2 - icy2 + 1
        while iyr > iyr2:
            iyr -= icy
    return smean + rows[iyr]


def solar_position(jdate, con_pi=CON_PI):
    """sol_update's Julian day and solar(): returns r1, sindec, cosdec, sollag."""
    iyear, imon, iday, ihr, imin, isec = jdate[0], jdate[1], jdate[2], jdate[4], jdate[5], jdate[6]
    hrday, minday, secday = 1.0 / 24.0, 1.0 / 1440.0, 1.0 / 86400.0
    jd1 = _jdn_f(iyear, imon, iday)
    if ihr < 12:
        jd1 -= 1
        fjd1 = 0.5 + float(ihr) * hrday + float(imin) * minday + float(isec) * secday
    else:
        fjd1 = float(ihr - 12) * hrday + float(imin) * minday + float(isec) * secday
    fjd1 = fjd1 + jd1
    jd = int(fjd1)
    fjd = fjd1 - jd
    degrad = 180.0 / con_pi
    tpi = 2.0 * con_pi
    cyear, ccr, tpp, svt6, jdor = 365.25, 1.3e-6, 1.55, 78.035, 2415020
    t1 = float(jd - jdor) / 36525.0
    year = 0.25964134e0 + 0.304e-5 * t1
    tyear = 0.24219879e0 - 0.614e-5 * t1
    ec = 0.01675104e0 - (0.418e-4 + 0.126e-6 * t1) * t1
    angin = 23.452294e0 - (0.0130125e0 + 0.164e-5 * t1) * t1
    ador = float(jdor)
    jdoe = int(ador + (svt6 * cyear) / (year - tyear))
    deleqn = float(jdoe - jd) * (year - tyear) / cyear
    year = year + 365.0
    sni = math.sin(angin / degrad)
    tini = 1.0 / math.tan(angin / degrad)
    er = math.sqrt((1.0 + ec) / (1.0 - ec))
    qq = deleqn * tpi / year
    e1, cd, it = 1.0, 1.0, 0
    while cd > ccr:
        ep = e1 - (e1 - ec * math.sin(e1) - qq) / (1.0 - ec * math.cos(e1))
        cd = abs(e1 - ep)
        e1 = ep
        it += 1
        if it > 10:
            break
    eq = 2.0 * math.atan(er * math.tan(0.5 * e1))
    dat = float(jd - jdor) - tpp + fjd
    date = math.fmod(dat, year)
    em = tpi * date / year
    e1, cr, it = 1.0, 1.0, 0
    while cr > ccr:
        ep = e1 - (e1 - ec * math.sin(e1) - em) / (1.0 - ec * math.cos(e1))
        cr = abs(e1 - ep)
        e1 = ep
        it += 1
        if it > 10:
            break
    w1 = 2.0 * math.atan(er * math.tan(0.5 * e1))
    r1 = 1.0 - ec * math.cos(e1)
    sindec = sni * math.sin(w1 - eq)
    cosdec = math.sqrt(1.0 - sindec * sindec)
    dlt = math.asin(sindec)
    alp = math.asin(math.tan(dlt) * tini)
    tst = math.cos(w1 - eq)
    if tst < 0.0:
        alp = con_pi - alp
    if alp < 0.0:
        alp = alp + tpi
    sun = tpi * (date - deleqn) / year
    if sun < 0.0:
        sun = sun + tpi
    sollag = sun - alp - 0.03255e0
    return r1, sindec, cosdec, sollag


def co2_month(data_dir, year, month, minyear=1957):
    """gas_update, ico2 2, ictm 1 (data at the forecast time, extrapolated past the newest
    file): the month's 24x12 map and the value above 788 hPa."""
    from woof.core.gfs_radiation_fix import co2_history_file
    path = co2_history_file(data_dir, year, minyear=minyear)
    with open(path) as f:
        head = f.readline()
        iyr_file = int(head[0:4])
        co2g1 = float(head[98:105])
        vals = []
        for line in f:
            s = line.rstrip("\n")
            for c in range(24):
                fld = s[c * 7:(c + 1) * 7]
                if fld.strip():
                    vals.append(float(fld))
            if len(vals) >= 24 * 12 * 12:
                break
    arr = np.asarray(vals[:24 * 12 * 12]).reshape(12, 12, 24)   # [month][lat j][lon i]
    rate = 2.00 * (year - iyr_file)                              # lextpl (ictm 1)
    co2map = (arr[month - 1] + rate) * 1.0e-6
    return co2map, (co2g1 + rate) * 1.0e-6


def mcica_ipseed(sec, idate4, ipsdlim=100000000):
    """GFS_rrtmgp_setup_init ipsd0 and GFS_rad_time_vary (MPAS) ipseed."""
    ipsd0 = 17 * idate4[0] + 43 * idate4[1] + 37 * idate4[2] + 23 * idate4[3]
    v = 100.0 * math.sqrt(sec)
    n = int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(-v + 0.5))
    return (n % ipsdlim) + 1 + ipsd0, ipsd0


def toa_flux(solar_source, solcon):
    s = 0.0
    for x in solar_source:
        s = s + x
    return np.array([(x * solcon) / s for x in solar_source])


# --------------------------------------------------------------------------------------------
# Device side
# --------------------------------------------------------------------------------------------
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "gfs_rrtmgp.cu")
# one compiled module per (device, nlay, precision); RawModule compiles lazily on first use
_MODULES = {}


@dataclass
class GfsRadiation:
    """One radiation configuration on one device. precision 'double' is the strict path
    (no fused multiply-add), 'single' the fast path."""
    nlay: int
    precision: str = "double"
    data_dir: str | None = None
    chunk: int = 4096
    tables: dict = field(default_factory=dict)

    def __post_init__(self):
        import cupy as cp
        self.cp = cp
        d = _data_dir(self.data_dir)
        self.dir = d
        self.lw = load_gas_table(_pinned(d, "rrtmgp-data-lw-g128-210809.nc"), "lw")
        self.sw = load_gas_table(_pinned(d, "rrtmgp-data-sw-g112-210809.nc"), "sw")
        self.cl = load_cloud_table(_pinned(d, "rrtmgp-cloud-optics-coeffs-lw.nc"))
        self.cs = load_cloud_table(_pinned(d, "rrtmgp-cloud-optics-coeffs-sw.nc"))
        self.tbpvs, self.c1xpvs, self.c2xpvs, self.nxpvs = fpvs_table()
        self.dt = np.float64 if self.precision == "double" else np.float32
        opts = ["-std=c++14", f"-DMAXLAY={self.nlay}", f"-DNGPT_LW={self.lw['ngpt']}",
                f"-DNGPT_SW={self.sw['ngpt']}"]
        if self.precision == "double":
            opts += ["-DGFS_FP64", "--fmad=false"]
        with open(_SRC) as f:
            src = f.read()
        from woof.certify.kernel_manifest import record_module
        self.mod = cp.RawModule(code=src, options=tuple(opts), name_expressions=None)
        record_module('gfs_v17:gfs_radiation:__post_init__', source=src, options=tuple(opts), module=self.mod)
        self._dev = []          # keep device arrays alive
        self._build_structs()

    # -------- struct packing (ctypes-compatible layout through numpy structured bytes)
    def _arr(self, a, dt=None):
        cp = self.cp
        a = np.ascontiguousarray(a, dtype=dt if dt is not None else self.dt)
        d = cp.asarray(a)
        self._dev.append(d)
        return d

    def _build_structs(self):
        import ctypes
        cp = self.cp
        Rc = ctypes.c_double if self.dt == np.float64 else ctypes.c_float
        P = ctypes.c_void_p
        I = ctypes.c_int

        class GasTab(ctypes.Structure):
            _fields_ = [("ngpt", I), ("nbnd", I), ("ntemp", I), ("neta", I), ("npres", I), ("nflav", I),
                        ("ngas", I), ("idx_h2o", I), ("nminor", I * 2), ("nplanck", I),
                        ("band_lims", P), ("gpt_band", P), ("gpoint_flavor", P), ("flavor", P),
                        ("kmajor", P), ("vmr_ref", P), ("press_ref_log", P), ("temp_ref", P),
                        ("press_ref_log_delta", Rc), ("temp_ref_min", Rc), ("temp_ref_delta", Rc),
                        ("press_ref_trop", Rc),
                        ("minor_lims", P * 2), ("minor_dens", P * 2), ("minor_compl", P * 2),
                        ("minor_idx", P * 2), ("minor_scal", P * 2), ("minor_kstart", P * 2),
                        ("kminor", P * 2), ("ncontrib", I * 2), ("minor_gstart", P * 2), ("minor_glist", P * 2),
                        ("pfrac", P), ("totplnk", P), ("totplnk_delta", Rc), ("opt_angle_fit", P),
                        ("krayl", P), ("toa", P), ("band_wn", P)]

        class CldTab(ctypes.Structure):
            _fields_ = [("nbnd", I), ("nliq", I), ("nice", I), ("liq_off", Rc), ("liq_step", Rc),
                        ("ice_off", Rc), ("ice_step", Rc), ("extliq", P), ("ssaliq", P), ("asyliq", P),
                        ("extice", P), ("ssaice", P), ("asyice", P)]
        self._GasTab, self._CldTab, self._Rc = GasTab, CldTab, Rc
        ptr = lambda d: d.data.ptr

        def gas(T):
            s = GasTab()
            s.ngpt, s.nbnd, s.ntemp, s.neta, s.npres, s.nflav = T["ngpt"], T["nbnd"], T["ntemp"], T["neta"], T["npres"], T["nflav"]
            s.ngas, s.idx_h2o = T["ngas"], T["idx_h2o"]
            for a in range(2):
                m = T["minors"][a]
                s.nminor[a] = m["idx"].size
                s.minor_lims[a] = ptr(self._arr(m["lims"].reshape(-1) if m["lims"].size else np.zeros(2), np.int32))
                s.minor_dens[a] = ptr(self._arr(m["dens"] if m["dens"].size else np.zeros(1), np.int32))
                s.minor_compl[a] = ptr(self._arr(m["compl"] if m["compl"].size else np.zeros(1), np.int32))
                s.minor_idx[a] = ptr(self._arr(m["idx"] if m["idx"].size else np.zeros(1), np.int32))
                s.minor_scal[a] = ptr(self._arr(m["scal"] if m["scal"].size else np.zeros(1), np.int32))
                s.minor_kstart[a] = ptr(self._arr(m["kstart"] if m["kstart"].size else np.zeros(1), np.int32))
                s.kminor[a] = ptr(self._arr(m["k"] if m["k"].size else np.zeros(1)))
                s.ncontrib[a] = m["k"].shape[0]
                # per-g CSR of the minors covering each g-point, in list order
                lists = [[im for im in range(m["idx"].size) if m["lims"][im, 0] <= gg + 1 <= m["lims"][im, 1]]
                         for gg in range(T["ngpt"])]
                start = np.zeros(T["ngpt"] + 1, np.int32)
                start[1:] = np.cumsum([len(x) for x in lists])
                flat = np.asarray([im for x in lists for im in x] or [0], np.int32)
                s.minor_gstart[a] = ptr(self._arr(start, np.int32))
                s.minor_glist[a] = ptr(self._arr(flat, np.int32))
            s.band_lims = ptr(self._arr(T["band_lims"], np.int32))
            s.gpt_band = ptr(self._arr(T["gpt_band"], np.int32))
            s.gpoint_flavor = ptr(self._arr(T["gpoint_flavor"], np.int32))
            s.flavor = ptr(self._arr(T["flavor"], np.int32))
            s.kmajor = ptr(self._arr(T["kmajor"]))
            s.vmr_ref = ptr(self._arr(T["vmr_ref"]))
            s.press_ref_log = ptr(self._arr(T["press_ref_log"]))
            s.temp_ref = ptr(self._arr(T["temp_ref"]))
            s.press_ref_log_delta, s.temp_ref_min = T["press_ref_log_delta"], T["temp_ref_min"]
            s.temp_ref_delta, s.press_ref_trop = T["temp_ref_delta"], T["press_ref_trop"]
            s.band_wn = ptr(self._arr(T["band_wn"]))
            if T["kind"] == "lw":
                s.nplanck = T["nplanck"]
                s.pfrac = ptr(self._arr(T["pfrac"]))
                s.totplnk = ptr(self._arr(T["totplnk"]))
                s.totplnk_delta = T["totplnk_delta"]
                s.opt_angle_fit = ptr(self._arr(T["opt_angle_fit"]))
            else:
                s.krayl = ptr(self._arr(T["krayl"]))
                self._toa_dev = self._arr(np.zeros(T["ngpt"]))
                s.toa = ptr(self._toa_dev)
            return s

        def cld(C):
            s = CldTab()
            s.nbnd, s.nliq, s.nice = C["nbnd"], C["nliq"], C["nice"]
            s.liq_off, s.liq_step, s.ice_off, s.ice_step = C["radliq_lwr"], C["liq_step"], C["radice_lwr"], C["ice_step"]
            for n in ("extliq", "ssaliq", "asyliq", "extice", "ssaice", "asyice"):
                setattr(s, n, ptr(self._arr(C[n])))
            return s
        self.gas_lw, self.gas_sw = gas(self.lw), gas(self.sw)
        self.cld_lw, self.cld_sw = cld(self.cl), cld(self.cs)
        self.gas_src_lw = self._arr(self.lw["gas_src"], np.int32)
        self.gas_src_sw = self._arr(self.sw["gas_src"], np.int32)
        self.tbpvs_dev = self._arr(self.tbpvs)
        b = lambda v: self._arr(np.asarray(v))
        self.sw_precip = dict(
            b0r=b([0.496, 0.466, 0.437, 0.416, 0.391, 0.374, 0.352, 0.183, 0.048, 0.012, 0.000, 0.000, 0.000, 0.000]),
            b0s=b([0.460, 0.460, 0.460, 0.460, 0.460, 0.460, 0.460, 0.460, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000]),
            b1s=b([0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 1.62e-5, 1.62e-5, 0.000, 0.000, 0.000, 0.000]),
            c0r=b([0.980, 0.975, 0.965, 0.960, 0.955, 0.952, 0.950, 0.944, 0.894, 0.884, 0.883, 0.883, 0.883, 0.883]),
            c0s=b([0.970, 0.970, 0.970, 0.970, 0.970, 0.970, 0.970, 0.970, 0.970, 0.970, 0.700, 0.700, 0.700, 0.700]))

    # -------- one radiation call
    def time_scalars(self, idate4, jdate8, sec, deltim, fhswr=3600.0):
        """Per-call scalars: sol_update (solcon, declination, lag), coszmn constants, seeds base."""
        year = jdate8[0]
        solc0 = solar_constant_noaa(_pinned(self.dir, "solarconstant_noaa_an.txt"), year)
        r1, sdec, cdec, slag = solar_position(jdate8)
        solcon = solc0 / (r1 * r1)
        solhr = math.fmod(sec / 3600.0 + float(idate4[0]), 24.0)
        nswr = max(1, int(math.floor(fhswr / deltim + 0.5)))
        nstp = max(6, nswr)
        pid12 = CON_PI / 12.0
        anginc = pid12 * (fhswr / 3600.0) / float(nstp)
        co2map, co2glb = co2_month(self.dir, year, jdate8[1])
        ipseed, ipsd0 = mcica_ipseed(sec, idate4)
        return dict(solcon=solcon, sdec=sdec, cdec=cdec, slag=slag, solhr=solhr, nstp=nstp, anginc=anginc,
                    pid12=pid12, co2map=co2map, co2glb=co2glb, ipseed=ipseed, ipsd0=ipsd0, r1=r1, solc0=solc0)

    # -------- generic struct packing
    def _struct(self, spec, values):
        import ctypes
        Rc = self._Rc
        types = {"R": Rc, "P": ctypes.c_void_p, "I": ctypes.c_int}
        cls = type("S", (ctypes.Structure,), {"_fields_": [(n, types[t]) for n, t in spec]})
        st = cls()
        for n, t in spec:
            v = values[n]
            if t == "P":
                v = 0 if v is None else (v.data.ptr if hasattr(v, "data") else int(v))
            setattr(st, n, v)
        return self._upload(st)

    def _upload(self, st):
        import ctypes
        cp = self.cp
        raw = np.frombuffer(bytes(st), dtype=np.uint8).copy()
        d = cp.asarray(raw)
        self._keep.append(d)
        return d

    def _gas_ptr(self, s):
        return self._upload(s)

    COLIN = [("nc", "I"), ("nlay", "I")] + [(n, "P") for n in (
        "prsl", "tgrs", "prsi", "q", "o3", "qc", "qi", "qr", "qs", "effc", "effi", "effs", "cnvw", "tsfc", "semis",
        "lat", "lon", "alb_nir_dir", "alb_nir_dif", "alb_vis_dir", "alb_vis_dif")]
    COLWORK_LAY = ("p_lay", "t_lay", "vmr_h2o", "vmr_o3", "vmr_co2", "col_dry", "cf", "lwp", "iwp", "rwp", "swp",
                   "reliq", "reice", "resnow", "alpha", "qs_lay", "relhum", "dzc")
    COLWORK = [(n, "P") for n in ("p_lay", "t_lay", "p_lev", "t_lev", "vmr_h2o", "vmr_o3", "vmr_co2", "col_dry",
                                  "cf", "lwp", "iwp", "rwp", "swp", "reliq", "reice", "resnow", "alpha", "qs_lay",
                                  "relhum", "dzc", "coszen", "coszdg", "tsfg", "tsfa", "cldfra2d", "de_lgth",
                                  "cloudy_lw")]
    PREPCFG = [(n, "R") for n in ("lw_tmin", "lw_tmax", "lw_pmin", "lw_pmax", "radliq_lwr", "radliq_upr",
                                  "radice_lwr", "radice_upr", "con_g", "con_rd", "con_eps", "con_epsm1",
                                  "con_fvirt", "con_epsqs", "con_ttp", "con_pi", "alpha0")] + \
        [("smear", "I"), ("tbpvs", "P"), ("nxpvs", "I"), ("c1xpvs", "R"), ("c2xpvs", "R"), ("co2map", "P")] + \
        [(n, "R") for n in ("co2_glb_cyc", "prsco2", "resco2_tmp", "hfpi", "ch4", "n2o", "o2", "sdec", "cdec",
                            "slag", "solhr", "anginc", "pid12")] + [("nstp", "I")]

    def run(self, cols, ts, cells, nmesh, aer=None, sync=True, timers=None, clear_sky=True):
        """One radiation call on a set of columns.

        cols: dict of device arrays, levels bottom-first, layout [k][col]: prsl, tgrs, q (specific
        humidity), o3 (mmr), qc, qi, qr, qs, effc, effi, effs (microns), cnvw (convective cloud water),
        prsi ([nlay+1][col]); and per column tsfc, semis, lat, lon (radians), alb_nir_dir,
        alb_nir_dif, alb_vis_dir, alb_vis_dif.  cells: mesh index of each column (seeds are drawn
        for the whole mesh in mesh order, as the MPAS block of the GFS driver draws them).
        aer: optional dict lw_tau [16][nlay][col], sw_tau, sw_ssa, sw_g [14][nlay][col].
        Returns a dict of device arrays.
        """
        cp = self.cp
        self._keep = []
        dt = self.dt
        L = self.nlay
        nc = int(cols["tsfc"].size)
        A = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=dt))
        c = {k: A(v) for k, v in cols.items()}
        w = {n: cp.empty((L, nc), dt) for n in self.COLWORK_LAY}
        w["p_lev"] = cp.empty((L + 1, nc), dt)
        w["t_lev"] = cp.empty((L + 1, nc), dt)
        for n in ("coszen", "coszdg", "tsfg", "tsfa", "cldfra2d", "de_lgth"):
            w[n] = cp.empty(nc, dt)
        w["cloudy_lw"] = cp.empty(nc, cp.int32)
        colin = self._struct(self.COLIN, dict(nc=nc, nlay=L, **c))
        colwork = self._struct(self.COLWORK, w)
        co2map = self._arr(ts["co2map"])
        cfg = dict(lw_tmin=self.lw["temp_ref_min"], lw_tmax=self.lw["temp_ref_max"],
                   lw_pmin=self.lw["press_ref_min"], lw_pmax=self.lw["press_ref_max"],
                   radliq_lwr=self.cl["radliq_lwr"], radliq_upr=self.cl["radliq_upr"],
                   radice_lwr=self.cl["radice_lwr"], radice_upr=self.cl["radice_upr"],
                   con_g=CON_G, con_rd=CON_RD, con_eps=CON_EPS, con_epsm1=CON_EPSM1, con_fvirt=CON_FVIRT,
                   con_epsqs=CON_EPSQS, con_ttp=CON_TTP, con_pi=CON_PI, alpha0=200.0, smear=1,
                   tbpvs=self.tbpvs_dev, nxpvs=self.nxpvs, c1xpvs=self.c1xpvs, c2xpvs=self.c2xpvs, co2map=co2map,
                   co2_glb_cyc=ts["co2glb"], prsco2=788.0, resco2_tmp=(180.0 / CON_PI) / 15.0, hfpi=0.5 * CON_PI,
                   ch4=CH4VMR_DEF, n2o=N2OVMR_DEF, o2=O2VMR_DEF, sdec=ts["sdec"], cdec=ts["cdec"], slag=ts["slag"],
                   solhr=ts["solhr"], anginc=ts["anginc"], pid12=ts["pid12"], nstp=ts["nstp"])
        prepcfg = self._struct(self.PREPCFG, cfg)
        f = self.mod.get_function
        if timers is not None:
            _ev = cp.cuda.Event(); _ev.record(); timers.append(('start', _ev))
        f("gfs_rad_prep")(((nc + 127) // 128,), (128,), (colin, colwork, prepcfg))
        if timers is not None:
            _ev = cp.cuda.Event(); _ev.record(); timers.append(('prep', _ev))
        # seeds over the mesh, then masks
        sdsw = cp.empty(nmesh, cp.int32)
        sdlw = cp.empty(nmesh, cp.int32)
        f("gfs_rad_seeds_coop")((1,), (624,), (np.int32(nmesh), np.int32(ts["ipseed"]), np.int32(100000000), sdsw, sdlw))
        cells_d = cp.asarray(np.asarray(cells, dtype=np.int64))
        seeds_lw, seeds_sw = sdlw[cells_d], sdsw[cells_d]
        if timers is not None:
            _ev = cp.cuda.Event(); _ev.record(); timers.append(('seeds', _ev))
        cf64 = w["cf"].astype(cp.float64)
        al64 = w["alpha"].astype(cp.float64)
        day = (w["coszen"] >= 0.0001).astype(cp.int32)
        act_sw = w["cloudy_lw"] * day
        ngl, ngs = self.lw["ngpt"], self.sw["ngpt"]
        mlw = cp.zeros(nc * L * ((ngl + 31) // 32), cp.uint32)
        msw = cp.zeros(nc * L * ((ngs + 31) // 32), cp.uint32)
        f("gfs_rad_mask")(((nc + 63) // 64,), (64,), (np.int32(nc), np.int32(L), np.int32(ngl), seeds_lw, cf64, al64,
                                                     w["cloudy_lw"], mlw))
        f("gfs_rad_mask")(((nc + 63) // 64,), (64,), (np.int32(nc), np.int32(L), np.int32(ngs), seeds_sw, cf64, al64,
                                                     act_sw, msw))
        if timers is not None:
            _ev = cp.cuda.Event(); _ev.record(); timers.append(('masks', _ev))
        # aerosols
        nbl, nbs = self.lw["nbnd"], self.sw["nbnd"]
        if aer is None:
            aer = {}
        z = lambda nb: cp.zeros((nb, L, nc), dt)
        alw = A(aer["lw_tau"]) if "lw_tau" in aer else z(nbl)
        ast = A(aer["sw_tau"]) if "sw_tau" in aer else z(nbs)
        ass = A(aer["sw_ssa"]) if "sw_ssa" in aer else z(nbs)
        asg = A(aer["sw_g"]) if "sw_g" in aer else z(nbs)
        alb4 = cp.stack([c["alb_nir_dir"], c["alb_nir_dif"], c["alb_vis_dir"], c["alb_vis_dif"]])
        # toa for this call
        self._toa_dev[...] = cp.asarray(toa_flux(self.sw["solar_source"], ts["solcon"]).astype(dt))
        gaslw, gassw = self._upload(self.gas_lw), self._upload(self.gas_sw)
        cldlw, cldsw = self._upload(self.cld_lw), self._upload(self.cld_sw)
        V = self._struct([("ch4", "R"), ("n2o", "R"), ("o2", "R")], dict(ch4=CH4VMR_DEF, n2o=N2OVMR_DEF, o2=O2VMR_DEF))
        P = self._struct([("a0r", "R"), ("a0s", "R"), ("a1s", "R")] + [(n, "P") for n in ("b0r", "b0s", "b1s", "c0r", "c0s")],
                         dict(a0r=3.07e-3, a0s=0.0, a1s=1.5, **self.sw_precip))
        out = {n: cp.empty((L + 1, nc), dt) for n in ("flwu", "flwd", "flwuc", "flwdc", "fswu", "fswd", "fswuc", "fswdc")}
        sw_bdn = cp.empty((nbs, nc), dt)
        sw_bdir = cp.empty((nbs, nc), dt)
        sw_bdnc = cp.empty((nbs, nc), dt)
        dummy = cp.empty((nbs, nc), dt)
        ch = min(self.chunk, nc)
        sc = {n: cp.empty(((L + 1) * max(ngl, ngs) * ch,), dt) for n in ("a", "b", "c", "d", "e")}
        bl_lw = self._arr(self.lw["band_lims"], np.int32)
        bl_sw = self._arr(self.sw["band_lims"], np.int32)
        for c0 in range(0, nc, ch):
            nck = min(ch, nc - c0)
            lwo = self._struct([(n, "P") for n in ("up", "dn", "upc", "dnc")],
                               dict(up=sc["a"], dn=sc["b"], upc=sc["c"], dnc=sc["d"]))
            f("gfs_rad_lw")((nck,), (ngl,), (gaslw, cldlw, colwork, np.int32(nc), np.int32(L), self.gas_src_lw, V,
                                             c["semis"], mlw, alw, lwo, np.int32(c0), np.int32(nck),
                                             np.int32(1 if clear_sky else 0)))
            nt = nck * (L + 1)
            for src, dst in (("a", "flwu"), ("b", "flwd"), ("c", "flwuc"), ("d", "flwdc")):
                f("gfs_rad_reduce")(((nt + 255) // 256,), (256,), (sc[src], np.int32(nck), np.int32(L + 1), np.int32(ngl),
                                                                   np.int32(nbl), bl_lw, out[dst], np.uint64(0), np.int32(-1),
                                                                   np.int32(nc), np.int32(c0)))
            if timers is not None:
                _ev = cp.cuda.Event(); _ev.record(); timers.append(("lw", _ev))
            swo = self._struct([(n, "P") for n in ("up", "dn", "dir", "upc", "dnc")],
                               dict(up=sc["a"], dn=sc["b"], dir=sc["c"], upc=sc["d"], dnc=sc["e"]))
            f("gfs_rad_sw")((nck,), (ngs,), (gassw, cldsw, colwork, np.int32(nc), np.int32(L), self.gas_src_sw, V, msw,
                                             ast, ass, asg, alb4, P, swo, np.int32(c0), np.int32(nck),
                                             np.int32(1 if clear_sky else 0)))
            for src, dst, bo in (("a", "fswu", None), ("b", "fswd", sw_bdn), ("c", None, sw_bdir),
                                 ("d", "fswuc", None), ("e", "fswdc", sw_bdnc)):
                o_arr = out[dst] if dst else dummy
                if dst is None:
                    o_arr = cp.empty((L + 1, nc), dt)
                f("gfs_rad_reduce")(((nt + 255) // 256,), (256,), (sc[src], np.int32(nck), np.int32(L + 1), np.int32(ngs),
                                                                   np.int32(nbs), bl_sw, o_arr,
                                                                   (bo if bo is not None else np.uint64(0)), np.int32(0),
                                                                   np.int32(nc), np.int32(c0)))
            if timers is not None:
                _ev = cp.cuda.Event(); _ev.record(); timers.append(("sw", _ev))
        post = {n: cp.empty((L, nc), dt) for n in ("htrlw", "htrsw")}
        for n in ("nirbm", "nirdf", "visbm", "visdf", "uvbfc", "uvbf0", "sfcdlw", "sfculw", "sfcdsw", "sfcnsw",
                  "sfcdswc", "topflw_up", "topfsw_up", "topfsw_dn"):
            post[n] = cp.empty(nc, dt)
        pin = self._struct([(n, "P") for n in ("flwu", "flwd", "fswu", "fswd", "fswuc", "fswdc", "sw_bdn", "sw_bdir",
                                               "sw_bdnc", "band_wn")] + [("nbs", "I")],
                           dict(sw_bdn=sw_bdn, sw_bdir=sw_bdir, sw_bdnc=sw_bdnc, band_wn=self._arr(self.sw["band_wn"]),
                                nbs=nbs, **{k: out[k] for k in ("flwu", "flwd", "fswu", "fswd", "fswuc", "fswdc")}))
        pout = self._struct([(n, "P") for n in ("htrlw", "htrsw", "nirbm", "nirdf", "visbm", "visdf", "uvbfc", "uvbf0",
                                                "sfcdlw", "sfculw", "sfcdsw", "sfcnsw", "sfcdswc", "topflw_up",
                                                "topfsw_up", "topfsw_dn")], post)
        f("gfs_rad_post")(((nc + 127) // 128,), (128,), (colwork, np.int32(nc), np.int32(L), pin, pout))
        if timers is not None:
            _ev = cp.cuda.Event(); _ev.record(); timers.append(('post', _ev))
        res = dict(w)
        res.update(out)
        res.update(post)
        res["icsdsw"], res["icsdlw"] = seeds_sw, seeds_lw
        res["mask_lw"], res["mask_sw"] = mlw, msw
        if sync:
            cp.cuda.get_current_stream().synchronize()
        return res

    DCYCIN = [(n, "P") for n in ("coszen", "lon", "lat", "tf", "tsflw", "sfcdlw", "tsfc_lnd", "tsfc_ice", "tsfc_wat",
                                 "emis_lnd", "emis_ice", "emis_wat", "surf", "sfcnsw", "sfcdsw", "sfcdswc", "nirbmu",
                                 "nirdfu", "visbmu", "visdfu", "nirbmd", "nirdfd", "visbmd", "visdfd", "swh", "hlw")]
    DCYCOUT = [(n, "P") for n in ("xcosz", "xmu", "adjsfcdlw", "adjulw_lnd", "adjulw_ice", "adjulw_wat", "adjsfcnsw",
                                  "adjsfcdsw", "adjsfcdswc", "adjnirbmu", "adjnirdfu", "adjvisbmu", "adjvisdfu",
                                  "adjnirbmd", "adjnirdfd", "adjvisbmd", "adjvisdfd", "ten_t")]

    def dcyc2t3(self, inp, solhr, slag, sdec, cdec, deltim, fhswr=3600.0):
        cp = self.cp
        self._keep = []
        nc = int(inp["coszen"].size)
        L = self.nlay
        dt = self.dt
        d = {k: (cp.ascontiguousarray(cp.asarray(v, dtype=cp.int32)) if k == "surf" else
                 cp.ascontiguousarray(cp.asarray(v, dtype=dt))) for k, v in inp.items()}
        o = {n: cp.zeros(nc, dt) for n, _ in self.DCYCOUT}
        o["ten_t"] = cp.zeros((L, nc), dt)
        si = self._struct(self.DCYCIN, d)
        so = self._struct(self.DCYCOUT, o)
        cfg = self._struct([(n, "R") for n in ("solhr", "slag", "sdec", "cdec", "deltim", "fhswr", "con_pi", "con_sbc")] +
                           [("nlay", "I")], dict(solhr=solhr, slag=slag, sdec=sdec, cdec=cdec, deltim=deltim,
                                                 fhswr=fhswr, con_pi=CON_PI, con_sbc=CON_SBC, nlay=L))
        self.mod.get_function("gfs_dcyc2t3")(((nc + 127) // 128,), (128,), (np.int32(nc), si, so, cfg))
        cp.cuda.get_current_stream().synchronize()
        return o
