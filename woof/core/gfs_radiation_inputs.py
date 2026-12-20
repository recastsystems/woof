"""Everything GFS v17 radiation reads, prepared on the card (suite ``gfs_v17``, experimental, opt-in).

Ported from ufs-community/ccpp-physics 8b1a0085 (Apache-2.0, NOAA code; see the NOTICE lines at the end of this
docstring), in GFS v17's configuration (ufs-weather-model f268a330 control_p8_ugwpv1_tempo: ``iaer 1011``, ``ico2 2``,
``ictm 1``, ``isol 2``, ``ialb 2``, ``iems 2``, ``frac_grid true``, ``lsm 2`` Noah-MP):

* MERRA-2 monthly aerosol climatology (15 species, 72 levels, 0.5 x 0.625 degree), interpolated in time between
  the two bracketing months, bilinearly to the MPAS cell and linearly in pressure to the model layers:
  ``aerinterp.F90`` ``read_aerdata``/``read_netfaer``/``setindxaer``/``aerinterpol`` as ``GFS_phys_time_vary``
  runs them (``iflip 1``).
* GOCART optical properties of those aerosols in the 14 RRTMGP shortwave and 16 longwave bands:
  ``radiation_aerosols.F90`` ``aer_init``/``set_spectrum``/``gocart_aerinit`` (band tables, built here on the host
  in float64 exactly as the Fortran loops sum) and ``setaer``/``aer_property_gocart`` (per layer, on the card),
  with ``rrtmgp_aerosol_optics.F90``'s shortwave band reorder. Also the 550 nm optical depth by species
  (``aerodp``) and the 550 nm extinction profile (``ext550``).
* CO2 (``radiation_gases.F90`` ``gas_update``/``getgases``, ``ico2 2``: the 15-degree monthly map of the
  forecast year below 788 hPa, the global annual mean above) and the fixed N2O, CH4 and O2.
* Solar constant (``isol 2``: NOAA annual TSI table, ``radiation_astronomy.F90`` ``sol_init``/``sol_update``) and
  the orbit (``solar``: declination, equation of time, Earth-Sun distance), and the mean cosine of the solar
  zenith angle over the radiation interval (``coszmn``).
* Surface albedo in four streams and surface emissivity (``GFS_radiation_surface.F90`` with
  ``radiation_surface.F90`` ``setalb`` ``ialb 2`` and ``setemis`` ``iems 2``: Noah-MP's land albedo and
  emissivity, the GFS open-water and sea-ice formulas, fractional grid).

Layout: every device array is row-major ``(column, level[, band])`` with level 0 the lowest layer (GFS order).
Strict numerics (float64, ``--fmad=false``) reproduces the Fortran to rounding; fast numerics is float32.

NOTICE: ccpp-physics, Copyright UCAR/NOAA and the CCPP developers, Apache License 2.0
(https://github.com/ufs-community/ccpp-physics, commit 8b1a00854f). The MERRA-2 climatology and GOCART optics
tables are NASA GMAO data as NOAA distributes them in the GFS fix files; the CO2 and TSI tables are NOAA data.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
from woof.io.netcdf_serialization import netcdf4_session

try:  # the card is optional for the host-side table builders and their tests
    import cupy as cp
except Exception:  # pragma: no cover
    cp = None

# physcons.F90 (ccpp-physics 8b1a0085)
CON_PI = 4.0 * math.atan(1.0)
CON_G = 9.80665
CON_RD = 287.05
CON_T0C = 273.15
CON_TTP = 273.16
CON_C = 2.99792458e8
CON_PLNK = 6.6260693e-34
CON_BOLTZ = 1.3806505e-23
CON_SOLR_2008 = 1.3608e3

# RRTMG band edges (radsw_param.F90 wvnum1/2, radlw_param.F90 wvnlw1/2): the aerosol band tables use them
WVNSW1 = (2600.0, 3250.0, 4000.0, 4650.0, 5150.0, 6150.0, 7700.0, 8050.0, 12850.0, 16000.0, 22650.0, 29000.0,
          38000.0, 820.0)
WVNSW2 = (3250.0, 4000.0, 4650.0, 5150.0, 6150.0, 7700.0, 8050.0, 12850.0, 16000.0, 22650.0, 29000.0, 38000.0,
          50000.0, 2600.0)
WVNLW1 = (10., 350., 500., 630., 700., 820., 980., 1080., 1180., 1390., 1480., 1800., 2080., 2250., 2380., 2600.)
WVNLW2 = (350., 500., 630., 700., 820., 980., 1080., 1180., 1390., 1480., 1800., 2080., 2250., 2380., 2600., 3250.)

# radiation_aerosols.F90 set_spectrum: TOA solar flux per wavenumber interval
NWVNS0 = (100, 11, 14, 18, 24, 33, 50, 83, 12, 12, 13, 15, 15, 17, 18, 20, 21, 24, 26, 30, 32, 37, 42, 47, 55, 64,
          76, 91, 111, 139, 179, 238, 333, 41, 42, 45, 46, 48, 51, 53, 55, 58, 61, 64, 68, 71, 75, 79, 84, 89, 95,
          101, 107, 115, 123, 133, 142, 154, 167, 181, 197, 217, 238, 263, 293, 326, 368, 417, 476, 549, 641, 758,
          909, 101, 103, 105, 108, 109, 112, 115, 117, 119, 122, 125, 128, 130, 134, 137, 140, 143, 147, 151, 154,
          158, 163, 166, 171, 175, 181, 185, 190, 196, 201, 207, 213, 219, 227, 233, 240, 248, 256, 264, 274, 282,
          292, 303, 313, 325, 337, 349, 363, 377, 392, 408, 425, 444, 462, 483, 505, 529, 554, 580, 610, 641, 675,
          711, 751, 793, 841, 891, 947, 1008, 1075, 1150, 1231, 1323, 1425, 1538, 1667, 1633, 14300)
S0INTV = (1.60000E-6, 2.88000E-5, 3.60000E-5, 4.59200E-5, 6.13200E-5, 8.55000E-5, 1.28600E-4, 2.16000E-4,
          2.90580E-4, 3.10184E-4, 3.34152E-4, 3.58722E-4, 3.88050E-4, 4.20000E-4, 4.57056E-4, 4.96892E-4,
          5.45160E-4, 6.00600E-4, 6.53600E-4, 7.25040E-4, 7.98660E-4, 9.11200E-4, 1.03680E-3, 1.18440E-3,
          1.36682E-3, 1.57560E-3, 1.87440E-3, 2.25500E-3, 2.74500E-3, 3.39840E-3, 4.34000E-3, 5.75400E-3,
          7.74000E-3, 9.53050E-3, 9.90192E-3, 1.02874E-2, 1.06803E-2, 1.11366E-2, 1.15830E-2, 1.21088E-2,
          1.26420E-2, 1.32250E-2, 1.38088E-2, 1.44612E-2, 1.51164E-2, 1.58878E-2, 1.66500E-2, 1.75140E-2,
          1.84450E-2, 1.94106E-2, 2.04864E-2, 2.17248E-2, 2.30640E-2, 2.44470E-2, 2.59840E-2, 2.75940E-2,
          2.94138E-2, 3.13950E-2, 3.34800E-2, 3.57696E-2, 3.84054E-2, 4.13490E-2, 4.46880E-2, 4.82220E-2,
          5.22918E-2, 5.70078E-2, 6.19888E-2, 6.54720E-2, 6.69060E-2, 6.81226E-2, 6.97788E-2, 7.12668E-2,
          7.27100E-2, 7.31610E-2, 7.33471E-2, 7.34814E-2, 7.34717E-2, 7.35072E-2, 7.34939E-2, 7.35202E-2,
          7.33249E-2, 7.31713E-2, 7.35462E-2, 7.36920E-2, 7.23677E-2, 7.25023E-2, 7.24258E-2, 7.20766E-2,
          7.18284E-2, 7.32757E-2, 7.31645E-2, 7.33277E-2, 7.36128E-2, 7.33752E-2, 7.28965E-2, 7.24924E-2,
          7.23307E-2, 7.21050E-2, 7.12620E-2, 7.10903E-2, 7.12714E-2, 7.08012E-2, 7.03752E-2, 7.00350E-2,
          6.98639E-2, 6.90690E-2, 6.87621E-2, 6.52080E-2, 6.65184E-2, 6.60038E-2, 6.47615E-2, 6.44831E-2,
          6.37206E-2, 6.24102E-2, 6.18698E-2, 6.06320E-2, 5.83498E-2, 5.67028E-2, 5.51232E-2, 5.48645E-2,
          5.12340E-2, 4.85581E-2, 4.85010E-2, 4.79220E-2, 4.44058E-2, 4.48718E-2, 4.29373E-2, 4.15242E-2,
          3.81744E-2, 3.16342E-2, 2.99615E-2, 2.92740E-2, 2.67484E-2, 1.76904E-2, 1.40049E-2, 1.46224E-2,
          1.39993E-2, 1.19574E-2, 1.06386E-2, 1.00980E-2, 8.63808E-3, 6.52736E-3, 4.99410E-3, 4.39350E-3,
          2.21676E-3, 1.33812E-3, 1.12320E-3, 5.59000E-4, 3.60000E-4, 2.98080E-4, 7.46294E-5)

KAERBNDD, KAERBNDI, KRHLEV, KCM1, KCM2 = 61, 56, 36, 5, 10
NSWBND, NLWBND = 14, 16
RHLEV = (.00, .05, .10, .15, .20, .25, .30, .35, .40, .45, .50, .55, .60, .65, .70, .75, .80, .81, .82, .83, .84,
         .85, .86, .87, .88, .89, .90, .91, .92, .93, .94, .95, .96, .97, .98, .99)
GRIDCOMP = ("DU", "SS", "SU", "BC", "OC")
NUM_RADIUS = (5, 5, 1, 2, 2)
RADIUS_LOWER = (1, 6, 11, 12, 14)
SPECNAME = ("DU001", "DU002", "DU003", "DU004", "DU005", "SS001", "SS002", "SS003", "SS004", "SS005", "SO4",
            "BCPHOBIC", "BCPHILIC", "OCPHOBIC", "OCPHILIC")
AER_TIME = (15.5, 45., 74.5, 105., 135.5, 166., 196.5, 227.5, 258., 288.5, 319., 349.5, 380.5)
WVN550 = 1.0e4 / 0.55
#: fixed gases (radiation_gases.F90)
N2OVMR, CH4VMR, O2VMR, CO2VMR_DEF, PRSCO2, RESCO2 = 0.31e-6, 1.50e-6, 0.209, 350.0e-6, 788.0, 15.0


# ------------------------------------------------------------------------------------------------ host tables
def _list_reader(path):
    """Fortran list-directed reads, record by record: a header read with '(a40)' takes one line; a read of n
    numbers takes lines until it has n and drops the rest of the last line."""
    lines = open(path).read().splitlines()
    pos = [0]

    def header():
        pos[0] += 1

    def values(n):
        out = []
        while len(out) < n:
            out.extend(float(x) for x in lines[pos[0]].replace("D", "E").split())
            pos[0] += 1
        return out[:n]

    return header, values


def gocart_tables(fix_dir: str) -> dict:
    """gocart_aerinit: GOCART optics band-averaged onto the RRTMG SW (14) and LW (16) bands, float64, summed in
    the Fortran's order. Reads optics_DU/SS/SU/BC/OC.dat from ``fix_dir``."""
    # set_spectrum
    solfwv = []
    for nb in range(151):
        solfwv.extend([S0INTV[nb]] * NWVNS0[nb])
    tmp1 = (CON_PI + CON_PI) * CON_PLNK * CON_C * CON_C
    tmp2 = CON_PLNK * CON_C / (CON_BOLTZ * CON_T0C)
    eirfwv = []
    for nw in range(1, 4001):
        t3 = 100.0 * nw
        eirfwv.append((tmp1 * (t3 * t3 * t3)) / (math.exp(tmp2 * t3) - 1.0))
    # rd_gocart_luts
    rhidext0 = np.zeros((KAERBNDI, KCM1)); rhidsca0 = np.zeros_like(rhidext0)
    rhidssa0 = np.zeros_like(rhidext0); rhidasy0 = np.zeros_like(rhidext0)
    rhdpext0 = np.zeros((KAERBNDD, KRHLEV, KCM2)); rhdpsca0 = np.zeros_like(rhdpext0)
    rhdpssa0 = np.zeros_like(rhdpext0); rhdpasy0 = np.zeros_like(rhdpext0)
    from woof.core.gfs_radiation_fix import resolve_fix_file as _rad_fix
    header, values = _list_reader(_rad_fix(fix_dir, "optics_DU.dat"))
    header(); lam_du = values(KAERBNDI); header(); values(KRHLEV)
    bext = [[None] * KRHLEV for _ in range(5)]; bsca = [[None] * KRHLEV for _ in range(5)]
    gg = [[None] * KRHLEV for _ in range(5)]
    for arr in (bext, bsca, gg):
        for k in range(5):
            header()
            for j in range(KRHLEV):
                arr[k][j] = values(KAERBNDI)
    wavelength_du = [0.0] * KAERBNDI
    id550 = None
    for i in range(KAERBNDI):
        j = KAERBNDI - i - 1
        wavelength_du[j] = 1.e6 * lam_du[i]
        if int(wavelength_du[j] * 100) == 55:
            id550 = j
    for k in range(5):
        for i in range(KAERBNDI):
            ii = KAERBNDI - i - 1
            e, s = bext[k][0][i], bsca[k][0][i]
            rhidext0[ii, k] = e; rhidsca0[ii, k] = s
            rhidssa0[ii, k] = s / e if e != 0.0 else 1.0
            rhidasy0[ii, k] = gg[k][0][i]
    wavelength = [0.0] * KAERBNDD
    i550 = None
    for ib in range(1, 5):
        header, values = _list_reader(_rad_fix(fix_dir, f"optics_{GRIDCOMP[ib]}.dat"))
        ibeg = RADIUS_LOWER[ib] - KCM1
        nrad = NUM_RADIUS[ib]
        header(); lam = values(KAERBNDD); header(); values(KRHLEV)
        bext = [[None] * KRHLEV for _ in range(nrad)]; bsca = [[None] * KRHLEV for _ in range(nrad)]
        gg = [[None] * KRHLEV for _ in range(nrad)]
        for arr in (bext, bsca, gg):
            for k in range(nrad):
                header()
                for j in range(KRHLEV):
                    arr[k][j] = values(KAERBNDD)
        for i in range(KAERBNDD):
            j = KAERBNDD - i - 1
            wavelength[j] = 1.e6 * lam[i]
            if int(wavelength[j] * 100) == 55:
                i550 = j
        for k in range(nrad):
            ik = ibeg + k - 1
            for i in range(KAERBNDD):
                ii = KAERBNDD - i - 1
                for j in range(KRHLEV):
                    e, s = bext[k][j][i], bsca[k][j][i]
                    rhdpext0[ii, j, ik] = e; rhdpsca0[ii, j, ik] = s
                    rhdpssa0[ii, j, ik] = s / e if e != 0.0 else 1.0
                    rhdpasy0[ii, j, ik] = gg[k][j][i]
    iendwv = [int(10000. / w) for w in wavelength]
    iendwv_du = [int(10000. / w) for w in wavelength_du]

    def weights(nb, band_edges, flux, one_band=False):
        w = np.zeros((nb, KAERBNDD)); wdu = np.zeros((nb, KAERBNDI))
        tot = np.zeros(nb); tot_du = np.zeros(nb)
        n1 = [0] * nb; n2 = [0] * nb; n1d = [0] * nb; n2d = [0] * nb
        nv = None
        for ib in range(nb):
            iw1 = int(round(band_edges[0][ib])); iw2 = int(round(band_edges[1][ib]))
            if band_edges is _SW and band_edges[1][ib] >= WVN550 >= band_edges[0][ib]:
                nv = ib
            ii = 1
            while iw1 > iendwv[ii - 1]:
                if ii == KAERBNDD:
                    break
                ii += 1
            s = 0.0; n1[ib] = ii
            iix = 1
            while iw1 > iendwv_du[iix - 1]:
                if iix == KAERBNDI:
                    break
                iix += 1
            sd = 0.0; n1d[ib] = iix
            bt = 0.0; btd = 0.0
            for iw in range(iw1, iw2 + 1):
                f = flux[iw - 1]
                bt = bt + f; s = s + f
                if iw == iendwv[ii - 1]:
                    w[ib, ii - 1] = s
                    if ii < KAERBNDD:
                        s = 0.0; ii += 1
                btd = btd + f; sd = sd + f
                if iw == iendwv_du[iix - 1]:
                    wdu[ib, iix - 1] = sd
                    if iix < KAERBNDI:
                        sd = 0.0; iix += 1
            if iw2 != iendwv[ii - 1]:
                w[ib, ii - 1] = s
            if iw2 != iendwv_du[iix - 1]:
                wdu[ib, iix - 1] = sd
            tot[ib] = bt; tot_du[ib] = btd
            n2[ib] = ii; n2d[ib] = iix
        return w, wdu, tot, tot_du, n1, n2, n1d, n2d, nv

    sw = weights(NSWBND, _SW, solfwv)
    lw = weights(NLWBND, _LW, eirfwv)
    nv_aod = sw[8]
    nb_all = NSWBND + NLWBND
    extrhi = np.zeros((KCM1, nb_all)); scarhi = np.zeros_like(extrhi); ssarhi = np.zeros_like(extrhi)
    asyrhi = np.zeros_like(extrhi); extrhi550 = np.zeros(KCM1)
    extrhd = np.zeros((nb_all, KCM2, KRHLEV)); scarhd = np.zeros_like(extrhd); ssarhd = np.zeros_like(extrhd)
    asyrhd = np.zeros_like(extrhd); extrhd550 = np.zeros((KCM2, KRHLEV))

    def avg(w, n1, n2, rbd, ext0, sca0, ssa0, asy0):
        sumk = sums = sumok = sumokg = sumreft = 0.0
        for ni in range(n1, n2 + 1):
            e, s, a, g = ext0[ni - 1], sca0[ni - 1], ssa0[ni - 1], asy0[ni - 1]
            sp = math.sqrt((1.0 - a) / (1.0 - a * g))
            reft = (1.0 - sp) / (1.0 + sp)
            ww = w[ni - 1]
            sumreft = sumreft + reft * ww
            sumk = sumk + e * ww
            sums = sums + s * ww
            sumok = sumok + a * ww * e
            sumokg = sumokg + a * ww * e * g
        refb = sumreft * rbd
        ext = sumk * rbd
        sca = sums * rbd
        asy = sumokg / (sumok + 1.0e-10)
        ssa = 4.0 * refb / ((1.0 + refb) ** 2 - asy * (1.0 - refb) ** 2)
        return ext, sca, ssa, asy

    for part, off, nb in ((sw, 0, NSWBND), (lw, NSWBND, NLWBND)):
        w, wdu, tot, tot_du, n1, n2, n1d, n2d, _ = part
        for nb_ in range(nb):
            ib = off + nb_
            rbd = 1.0 / tot_du[nb_]
            for nc in range(KCM1):
                e, s, a, g = avg(wdu[nb_], n1d[nb_], n2d[nb_], rbd, rhidext0[:, nc], rhidsca0[:, nc],
                                 rhidssa0[:, nc], rhidasy0[:, nc])
                extrhi[nc, ib], scarhi[nc, ib], ssarhi[nc, ib], asyrhi[nc, ib] = e, s, a, g
                if off == 0 and nb_ == nv_aod:
                    extrhi550[nc] = rhidext0[id550, nc]
            rbd = 1.0 / tot[nb_]
            for nc in range(KCM2):
                for nh in range(KRHLEV):
                    e, s, a, g = avg(w[nb_], n1[nb_], n2[nb_], rbd, rhdpext0[:, nh, nc], rhdpsca0[:, nh, nc],
                                     rhdpssa0[:, nh, nc], rhdpasy0[:, nh, nc])
                    extrhd[ib, nc, nh], scarhd[ib, nc, nh], ssarhd[ib, nc, nh], asyrhd[ib, nc, nh] = e, s, a, g
                    if off == 0 and nb_ == nv_aod:
                        extrhd550[nc, nh] = rhdpext0[i550, nh, nc]
    return {"extrhi": extrhi, "scarhi": scarhi, "ssarhi": ssarhi, "asyrhi": asyrhi, "extrhi550": extrhi550,
            "extrhd": extrhd, "scarhd": scarhd, "ssarhd": ssarhd, "asyrhd": asyrhd, "extrhd550": extrhd550,
            "rhlev": np.asarray(RHLEV, dtype=np.float64), "nv_aod": nv_aod}


_SW = (WVNSW1, WVNSW2)
_LW = (WVNLW1, WVNLW2)


# Calendar (Fliegel and Van Flandern 1968, Comm. ACM 11(10), 657), as the GFS w3 calendar entry points answer.
def _tdiv(a: int, b: int) -> int:
    """Fortran integer division (truncates toward zero)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def jdn(y: int, m: int, d: int) -> int:
    a = _tdiv(m - 14, 12)
    return (d - 32075 + _tdiv(1461 * (y + 4800 + a), 4) + _tdiv(367 * (m - 2 - a * 12), 12)
            - _tdiv(3 * _tdiv(y + 4900 + a, 100), 4))


def day_of_year(y: int, m: int, d: int) -> int:
    return jdn(y, m, d) - jdn(y, 1, 1) + 1


def merra2_month_pair(year: int, month: int, day: int, hour: int):
    """aerinterpol's bracketing months n1, n2 (1-based) and time weights tx1, tx2 at the given valid time."""
    rjday = day_of_year(year, month, day) + hour / 24.
    if rjday < AER_TIME[0]:
        rjday = rjday + 365.
    n2 = 13
    for j in range(2, 13):
        if rjday < AER_TIME[j - 1]:
            n2 = j
            break
    n1 = n2 - 1
    if n2 > 12:
        n2 = n2 - 12
    # as aerinterpol writes it: the weight uses n2 after the wrap to January
    tx1 = (AER_TIME[n2 - 1] - rjday) / (AER_TIME[n2 - 1] - AER_TIME[n1 - 1])
    tx2 = 1.0 - tx1
    return n1, n2, tx1, tx2


@netcdf4_session()
def read_merra2_month(path: str):
    """read_netfaer with iflip 1: float32 pressure (Pa, cumulative DELP from the top, bottom first) and float32
    mixing ratios (bottom first, values outside [0, 1] set to 1e-15). Returns (aer_pres[72,lat,lon],
    aerin[15,72,lat,lon], lat, lon)."""
    import netCDF4
    ds = netCDF4.Dataset(path)
    ds.set_auto_maskandscale(False)
    lat = np.asarray(ds["lat"][:], dtype=np.float64)
    lon = np.asarray(ds["lon"][:], dtype=np.float64)
    delp = np.asarray(ds["DELP"][0], dtype=np.float32)          # (lev top-down, lat, lon)
    levsw = delp.shape[0]
    pres = np.empty_like(delp)
    pres[0] = np.float32(0.0)
    for k in range(1, levsw):
        pres[k] = pres[k - 1] + delp[k]                           # float32, sequential as the Fortran
    aer_pres = np.ascontiguousarray(pres[::-1])
    aerin = np.empty((15,) + delp.shape, dtype=np.float32)
    for ii, name in enumerate(SPECNAME):
        a = np.asarray(ds[name][0], dtype=np.float32)[::-1]
        a = np.where((a < 0) | (a > 1.), np.float32(1.e-15), a)
        aerin[ii] = a
    ds.close()
    return aer_pres, aerin, lat, lon


def co2_month_map(fix_dir: str, year: int, month: int):
    """gas_update (ico2 2, ictm 1: forecast year, extrapolated at 2 ppmv/yr past the table): the 24 x 12 map
    for ``month`` (rows north to south, columns 0E eastward) and the upper-air global mean."""
    from woof.core.gfs_radiation_fix import co2_history_file
    lines = open(co2_history_file(fix_dir, year)).read().splitlines()
    head = lines[0]
    iyr = int(head[0:4])
    co2g1 = float(head[98:105])
    rate = 2.00 * (year - iyr)
    co2_glb = (co2g1 + rate) * 1.0e-6
    rows = lines[1 + 12 * (month - 1): 1 + 12 * month]
    vals = np.array([[float(r[7 * c: 7 * c + 7]) for c in range(24)] for r in rows], dtype=np.float64)
    return (vals + rate) * 1.0e-6, co2_glb


@dataclass
class SolarState:
    solcon: float
    slag: float
    sdec: float
    cdec: float
    anginc: float
    nstp: int


def solar_state(fix_dir: str, y: int, m: int, d: int, h: int, mi: int = 0, s: int = 0,
                deltsw: float = 3600.0, deltim: float = 360.0) -> SolarState:
    """sol_init (isol 2) + sol_update + solar: TSI of the year from the NOAA annual table divided by the squared
    Earth-Sun distance, and the orbit, at the radiation time."""
    from woof.core.gfs_radiation_fix import resolve_fix_file
    lines = open(resolve_fix_file(fix_dir, "solarconstant_noaa_an.txt")).read().splitlines()
    first = lines[0].split()
    iyr1, iyr2, icy1, icy2, smean = int(first[0]), int(first[1]), int(first[2]), int(first[3]), float(first[4])
    iyr = y
    if iyr < iyr1:
        icy = icy1 - iyr1 + 1
        while iyr < iyr1:
            iyr += icy
    elif iyr > iyr2:
        icy = iyr2 - icy2 + 1
        while iyr > iyr2:
            iyr -= icy
    solc0 = CON_SOLR_2008
    for line in lines[1:]:
        jyr, solc1 = line.split()[:2]
        if int(jyr) == iyr:
            solc0 = smean + float(solc1)
            break
    hrday, minday, secday = 1.0 / 24.0, 1.0 / 1440.0, 1.0 / 86400.0
    jd1 = jdn(y, m, d)
    if h < 12:
        jd1 -= 1
        fjd1 = 0.5 + float(h) * hrday + float(mi) * minday + float(s) * secday
    else:
        fjd1 = float(h - 12) * hrday + float(mi) * minday + float(s) * secday
    fjd1 = fjd1 + jd1
    jd = int(fjd1)
    fjd = fjd1 - jd
    r1, sindec, cosdec, sollag = _solar(jd, fjd)
    nswr = max(1, int(round(deltsw / deltim)))
    dtswh = deltsw / 3600.0
    nstp = max(6, nswr)
    anginc = (CON_PI / 12.0) * dtswh / float(nstp)
    return SolarState(solc0 / (r1 * r1), sollag, sindec, cosdec, anginc, nstp)


def _solar(jd: int, fjd: float):
    cyear, ccr, tpp, svt6, jdor = 365.25, 1.3e-6, 1.55, 78.035, 2415020
    degrad = 180.0 / CON_PI
    tpi = 2.0 * CON_PI
    t1 = float(jd - jdor) / 36525.0
    year = 0.25964134e0 + 0.304e-5 * t1
    tyear = 0.24219879E0 - 0.614e-5 * t1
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
        cd = abs(e1 - ep); e1 = ep; it += 1
        if it > 10:
            break
    eq = 2.0 * math.atan(er * math.tan(0.5 * e1))
    dat = float(jd - jdor) - tpp + fjd
    date = math.fmod(dat, year)
    em = tpi * date / year
    e1, cr, it = 1.0, 1.0, 0
    while cr > ccr:
        ep = e1 - (e1 - ec * math.sin(e1) - em) / (1.0 - ec * math.cos(e1))
        cr = abs(e1 - ep); e1 = ep; it += 1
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
        alp = CON_PI - alp
    if alp < 0.0:
        alp = alp + tpi
    sun = tpi * (date - deleqn) / year
    if sun < 0.0:
        sun = sun + tpi
    sollag = sun - alp - 0.03255e0
    return r1, sindec, cosdec, sollag


# --------------------------------------------------------------------------------------------------- device
_KERNELS = ("merra2_setindx", "merra2_hinterp", "merra2_vinterp", "gocart_optics", "gocart_aerodp", "gfs_gases",
            "gfs_coszmn", "gfs_sfc_alb_emis")


def _module(fast: bool):
    kdir = os.path.join(os.path.dirname(__file__), "kernels")
    src = open(os.path.join(kdir, "gfs_radiation_inputs.cu")).read()
    if fast:
        opts = ("-std=c++17", "-DREAL=float")
    else:
        # glibc-equal log/pow and correctly rounded cos, and explicit round-to-nearest arithmetic
        src = (open(os.path.join(kdir, "glibc_flt64.cuh")).read() + "\n#define GPUWM_STRICT 1\n" + src)
        opts = ("-std=c++17", "-DREAL=double", "--fmad=false", "--ftz=false", "--prec-div=true",
                "--prec-sqrt=true")
    from woof.certify.kernel_manifest import record_module
    _mod = cp.RawModule(code=src, options=opts, name_expressions=None)
    record_module('gfs_v17:gfs_radiation_inputs:_module', source=src, options=opts, module=_mod)
    return _mod


def _grid(n, block=128):
    return ((int(n) + block - 1) // block,), (block,)


class GfsRadiationInputs:
    """Device-side radiation inputs for gfs_v17. ``fast=False`` is strict float64 (the reference path)."""

    def __init__(self, lat_rad, lon_rad, fix_dir: str | None = None, merra2_dir: str | None = None, fast: bool = False):
        if cp is None:
            raise RuntimeError("gfs_v17 radiation inputs run on the GPU: CuPy is not importable")
        from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
        self.fast = fast
        self.dt = cp.float32 if fast else cp.float64
        self.fix_dir = ensure_radiation_data_dir(fix_dir)
        self.merra2_dir = merra2_dir
        self.mod = _module(fast)
        self.k = {n: self.mod.get_function(n) for n in _KERNELS}
        self.lat = cp.asarray(lat_rad, dtype=cp.float64)
        # GFS's host hands its schemes longitude in [0, 2 pi): setindxaer has no wrap below the MERRA-2 grid's
        # first longitude, and getgases adds pi (not 2 pi) to a negative longitude. Normalise once here.
        lon_rad = np.mod(np.asarray(lon_rad, dtype=np.float64), 2.0 * math.pi)
        self.lon = cp.asarray(lon_rad, dtype=cp.float64)
        self.ncol = int(self.lat.size)
        # the host's sin/cos of latitude (libm, once per mesh), as GFS's host hands sinlat/coslat to coszmn
        lat_h = np.asarray(lat_rad, dtype=np.float64)
        self.sinlat = cp.asarray(np.array([math.sin(v) for v in lat_h]))
        self.coslat = cp.asarray(np.array([math.cos(v) for v in lat_h]))
        t = gocart_tables(self.fix_dir)
        if t["nv_aod"] != 9:
            raise RuntimeError("550 nm band is not RRTMG SW band 10; the kernel's NV_AOD is fixed at 9")
        self.tables = {kk: cp.asarray(v, dtype=self.dt) for kk, v in t.items() if kk != "nv_aod"}
        self._months = None
        self._idx = None
        self._co2 = None

    # aerosol climatology -------------------------------------------------------------------------------
    def _merra2_path(self, month: int) -> str:
        from woof.core.gfs_radiation_fix import resolve_merra2_file
        return str(resolve_merra2_file(month, merra2_dir=self.merra2_dir, data_dir=self.fix_dir))

    def _load_months(self, n1: int, n2: int):
        if self._months is not None and self._months[0] == (n1, n2):
            return
        p1, a1, lat, lon = read_merra2_month(self._merra2_path(n1))
        p2, a2, _, _ = read_merra2_month(self._merra2_path(n2))
        self.aer_pres = cp.asarray(np.stack([p1, p2]))
        self.aerin = cp.asarray(np.stack([a1, a2]))
        del a1, a2
        self.nlat, self.nlon = lat.size, lon.size
        self._months = ((n1, n2),)
        if self._idx is None:
            d_lat = cp.asarray(lat); d_lon = cp.asarray(lon)
            n = self.ncol
            self._idx = [cp.empty(n, cp.int32), cp.empty(n, cp.int32), cp.empty(n, cp.float64),
                         cp.empty(n, cp.int32), cp.empty(n, cp.int32), cp.empty(n, cp.float64)]
            lat_d = self.lat * 180.0 / CON_PI
            lon_d = self.lon * 180.0 / CON_PI
            g, b = _grid(n)
            self.k["merra2_setindx"](g, b, (lat_d, lon_d, np.int32(n), d_lat, np.int32(lat.size), d_lon,
                                            np.int32(lon.size), *self._idx))

    def aerosol_mixing_ratios(self, prsl, year, month, day, hour, col_slice=None):
        """aerinterpol: the 15 MERRA-2 mixing ratios (kg/kg) on the model layers, (col, lev, 15)."""
        n1, n2, tx1, tx2 = merra2_month_pair(year, month, day, hour)
        self._load_months(n1, n2)
        n, nlev = prsl.shape
        idx = self._idx if col_slice is None else [cp.ascontiguousarray(a[col_slice]) for a in self._idx]
        aerpm = cp.empty((n, 72, 15), self.dt)
        aerpres = cp.empty((n, 72), self.dt)
        g, b = _grid(n * 72)
        self.k["merra2_hinterp"](g, b, (self.aerin, self.aer_pres, np.int32(self.nlat), np.int32(self.nlon),
                                        np.int32(n), *idx, self.dt(tx1), self.dt(tx2), aerpm, aerpres))
        out = cp.empty((n, nlev, 15), self.dt)
        g, b = _grid(n * nlev)
        self.k["merra2_vinterp"](g, b, (cp.ascontiguousarray(prsl, dtype=self.dt), np.int32(n), np.int32(nlev),
                                        aerpm, aerpres, out))
        return out

    def aerosol_optics(self, aerfld, p_lev, p_lay, tv_lay, relhum):
        """setaer/aer_property_gocart + rrtmgp_aerosol_optics: SW (col, lev, 14) in RRTMGP band order,
        LW (col, lev, 16), aerodp (col, 6), ext550 (col, lev)."""
        n, nlev = p_lay.shape
        dt = self.dt
        o = {name: cp.empty((n, nlev, 14), dt) for name in ("aersw_tau", "aersw_ssa", "aersw_g")}
        o.update({name: cp.empty((n, nlev, 16), dt) for name in ("aerlw_tau", "aerlw_ssa", "aerlw_g")})
        o["ext550"] = cp.empty((n, nlev), dt)
        spcodp = cp.empty((n, nlev, 5), dt)
        o["aerodp"] = cp.empty((n, 6), dt)
        T = self.tables
        rovg = 0.001 * CON_RD / CON_G
        g, b = _grid(n * nlev)
        c = lambda a: cp.ascontiguousarray(a, dtype=dt)
        self.k["gocart_optics"](g, b, (np.int32(n), np.int32(nlev), c(p_lev), c(p_lay), c(tv_lay), c(relhum),
                                       c(aerfld), T["extrhi"], T["scarhi"], T["ssarhi"], T["asyrhi"],
                                       T["extrhi550"], T["extrhd"], T["scarhd"], T["ssarhd"], T["asyrhd"],
                                       T["extrhd550"], T["rhlev"], dt(CON_RD), dt(rovg),
                                       o["aersw_tau"], o["aersw_ssa"], o["aersw_g"], o["aerlw_tau"],
                                       o["aerlw_ssa"], o["aerlw_g"], o["ext550"], spcodp))
        g, b = _grid(n)
        self.k["gocart_aerodp"](g, b, (np.int32(n), np.int32(nlev), o["ext550"], spcodp, o["aerodp"]))
        return o

    # gases, sun, surface -------------------------------------------------------------------------------
    def gases(self, p_lev, year, month):
        n, nlevi = p_lev.shape
        nlev = nlevi - 1
        if self._co2 is None or self._co2[0] != (year, month):
            m, glb = co2_month_map(self.fix_dir, year, month)
            self._co2 = ((year, month), cp.asarray(m, dtype=self.dt), glb)
        _, co2map, glb = self._co2
        dt = self.dt
        out = {kk: cp.empty((n, nlev), dt) for kk in ("vmr_co2", "vmr_n2o", "vmr_ch4", "vmr_o2")}
        g, b = _grid(n * nlev)
        self.k["gfs_gases"](g, b, (np.int32(n), np.int32(nlev), cp.ascontiguousarray(p_lev, dtype=dt),
                                   self.lon.astype(dt), self.lat.astype(dt), co2map, dt(glb),
                                   dt((180.0 / CON_PI) / RESCO2), dt(CON_PI), dt(0.5 * CON_PI), dt(PRSCO2),
                                   dt(N2OVMR), dt(CH4VMR), dt(O2VMR), out["vmr_co2"], out["vmr_n2o"],
                                   out["vmr_ch4"], out["vmr_o2"]))
        return out

    def sun(self, y, m, d, h, mi=0, s=0, solhr=None, deltsw=3600.0, deltim=360.0):
        st = solar_state(self.fix_dir, y, m, d, h, mi, s, deltsw, deltim)
        if solhr is None:
            solhr = h + mi / 60.0 + s / 3600.0
        dt = self.dt
        n = self.ncol
        coszen = cp.empty(n, dt); coszdg = cp.empty(n, dt)
        solang = (CON_PI / 12.0) * (solhr - 12.0)
        g, b = _grid(n)
        self.k["gfs_coszmn"](g, b, (np.int32(n), self.lon.astype(dt), self.sinlat.astype(dt),
                                    self.coslat.astype(dt), dt(solang), dt(st.anginc), dt(st.slag),
                                    dt(st.sdec), dt(st.cdec), np.int32(st.nstp), dt(0.0001), coszen, coszdg))
        return st, coszen, coszdg

    def surface(self, sfc: dict, coszen, min_seaice=0.15, min_lakeice=0.15):
        """sfc holds (col,) arrays: landfrac, lakefrac, fice, snodi, zorl, hprime, tsfg, tisfc, sncovr_ice,
        albdvis_lnd, albdnir_lnd, albivis_lnd, albinir_lnd, semis_lnd, semis_ice (updated in place)."""
        dt = self.dt
        n = coszen.size
        c = lambda a: cp.ascontiguousarray(a, dtype=dt)
        semis_ice = c(sfc["semis_ice"]).copy()
        semis_wat = cp.empty(n, dt); semis = cp.empty(n, dt)
        sfcalb = cp.empty((n, 4), dt); dif = cp.empty(n, dt)
        g, b = _grid(n)
        self.k["gfs_sfc_alb_emis"](g, b, (np.int32(n), c(sfc["landfrac"]), c(sfc["lakefrac"]), c(sfc["fice"]),
                                          c(coszen), c(sfc["snodi"]), c(sfc["zorl"]), c(sfc["hprime"]),
                                          c(sfc["tsfg"]), c(sfc["tisfc"]), c(sfc["sncovr_ice"]),
                                          c(sfc["albdvis_lnd"]), c(sfc["albdnir_lnd"]), c(sfc["albivis_lnd"]),
                                          c(sfc["albinir_lnd"]), c(sfc["semis_lnd"]), semis_ice, semis_wat,
                                          dt(min_seaice), dt(min_lakeice), dt(CON_TTP), semis, sfcalb, dif))
        return {"semis": semis, "semis_ice": semis_ice, "semis_wat": semis_wat, "sfc_alb_nir_dir": sfcalb[:, 0],
                "sfc_alb_nir_dif": sfcalb[:, 1], "sfc_alb_uvvis_dir": sfcalb[:, 2],
                "sfc_alb_uvvis_dif": sfcalb[:, 3], "sfcalb": sfcalb, "sfc_alb_dif": dif}

    def prepare(self, when, prsl, p_lev, p_lay, tv_lay, relhum, sfc, coszen=None):
        """One radiation step: everything radiation reads, as device arrays named by CCPP standard names.
        ``when`` = (year, month, day, hour, minute) of the radiation call (forecast time)."""
        y, m, d, h, mi = when
        st, cz, czdg = self.sun(y, m, d, h, mi)
        if coszen is None:
            coszen = cz
        out = {"solcon": st.solcon, "slag": st.slag, "sdec": st.sdec, "cdec": st.cdec, "coszen": cz,
               "coszdg": czdg}
        aer = self.aerosol_mixing_ratios(prsl, y, m, d, h)
        out["aer_nm"] = aer
        out.update(self.aerosol_optics(aer, p_lev, p_lay, tv_lay, relhum))
        out.update(self.gases(p_lev, y, m))
        out.update(self.surface(sfc, coszen))
        return out
