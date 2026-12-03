"""GFS v17 ozone and stratospheric water-vapour photochemistry on the card (experimental, off by default).

The scheme is ccpp-physics' NRL 2015 prognostic ozone (``module_ozphys.run_o3prog_2015``, six monthly
coefficients) and NRL stratospheric water vapour (``module_h2ophys.run``), as ``GFS_photochemistry_run`` calls
them in the GFS v17 suite after the boundary-layer and drag tendencies are applied (ccpp-physics 8b1a00854f,
Apache-2.0; notice in ``woof/core/kernels/LICENSE-third-party.txt``). The forcing files are NOAA's public GFS
fix files (``fix/am/20220805``): ``ozprdlos_2015_new_sbuvO3_tclm15_nuchem.f77`` and ``global_h2o_pltc.f77``.

Everything on the step runs on the card in one launch: the forcing's time and latitude interpolation
(``update_o3prog`` / ``update``) is fused into the column kernel, so the per-step cost is one kernel and no
host round trip. The host does only clock arithmetic (the GFS ``rjday`` rule and the bracketing months).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

#: GFS physcons ``con_g``; GFS_photochemistry passes ``con_1ovg = 1 / con_g``.
CON_G = 9.80665
#: module_h2ophys ``prsmax`` (Pa) and its log (gfortran folds ``log(prsmax)`` correctly rounded).
H2O_PRSMAX = 10000.0
H2O_PMAXL = math.log(H2O_PRSMAX)

OZONE_FORCING = "ozprdlos_2015_new_sbuvO3_tclm15_nuchem.f77"
H2O_FORCING = "global_h2o_pltc.f77"
#: sha256 of NOAA's fix/am/20220805 copies (noaa-nws-global-pds), read 2026-12-01.
FORCING_SHA256 = {
    OZONE_FORCING: "41315c2c3ae49311a6e2ca36b0e08ace6242e1d15cf3ae08f2f90644094a5cc5",
    H2O_FORCING: "2d710cc6a58e077bcd4f0b8440dbe23397636d677aa442b311b6fec67a3e6f61",
}
FORCING_URL = "https://noaa-nws-global-pds.s3.amazonaws.com/fix/am/20220805/"
#: The scalar oz_phys_2015 carries (woof.core.state, woof.core.moist.extra_moist_species).
GFS_PHOTOCHEM_SCALARS = ("o3mr",)


@dataclass(frozen=True)
class PhotochemForcing:
    """One forcing file as ``load_o3prog`` / ``h2ophys%load`` hold it."""

    name: str
    ncf: int
    nlat: int
    nlev: int
    ntime: int
    lat: np.ndarray        # (nlat,) degrees, binary64 of the file's binary32
    pres: np.ndarray       # (nlev,) hPa
    plog: np.ndarray       # (nlev,) log(100 * pres), log(Pa), as the Fortran forms it
    time: np.ndarray       # (ntime + 1,) day of year
    data: np.ndarray       # (ntime, ncf, nlev, nlat) C order == Fortran data(nlat, nlev, ncf, ntime)


def _records(blob: bytes):
    """Fortran sequential unformatted records, big-endian 4-byte markers."""
    at = 0
    while at < len(blob):
        n = int.from_bytes(blob[at:at + 4], "big")
        yield blob[at + 4:at + 4 + n]
        if int.from_bytes(blob[at + 4 + n:at + 8 + n], "big") != n:
            raise ValueError("photochemistry forcing: record markers disagree")
        at += 8 + n


def read_forcing(path: str | os.PathLike) -> PhotochemForcing:
    """Read one GFS photochemistry forcing file exactly as ``load_o3prog`` reads it."""
    blob = Path(path).read_bytes()
    recs = _records(blob)
    head = next(recs)
    ncf, nlat, nlev, ntime = (int(v) for v in np.frombuffer(head[:16], ">i4"))
    vals = np.frombuffer(head[16:], ">f4").astype(np.float64)
    if vals.size != nlat + nlev + ntime + 1:
        raise ValueError(f"{path}: header holds {vals.size} values, expected {nlat + nlev + ntime + 1}")
    lat, pres, time = vals[:nlat], vals[nlat:nlat + nlev], vals[nlat + nlev:]
    data = np.empty((ntime, ncf, nlev, nlat), np.float64)
    for t in range(ntime):
        for c in range(ncf):
            for k in range(nlev):
                data[t, c, k] = np.frombuffer(next(recs), ">f4")
    # this%po3(:) = log(100.0*this%pres(:)): binary64 product, libm log (math.log), not numpy's vector log.
    plog = np.array([math.log(100.0 * float(p)) for p in pres], np.float64)
    return PhotochemForcing(Path(path).name, ncf, nlat, nlev, ntime, lat, pres, plog, time, data)


def gfs_rjday(valid: datetime) -> float:
    """``rjday = jdoy + jdat(5) / 24.`` of GFS_phys_time_vary_timestep_init (whole hours only)."""
    doy = valid.timetuple().tm_yday
    return float(doy) + float(valid.hour) / 24.0


def time_indices(forcing: PhotochemForcing, rjday: float) -> tuple[float, int, int, float, float]:
    """The GFS rule: +365 before the first month, find_photochem_time_index, then update's tx1/tx2.

    Returns (rjday used, n1, n2, tx1, tx2) with 1-based n1, n2 as the Fortran keeps them.
    """
    if rjday < forcing.time[0]:
        rjday = rjday + 365.0
    n2 = forcing.ntime + 1
    for j in range(2, forcing.ntime + 1):
        if rjday < forcing.time[j - 1]:
            n2 = j
            break
    n1 = n2 - 1
    if n2 > forcing.ntime:
        n2 = n2 - forcing.ntime
    tx1 = (forcing.time[n2 - 1] - rjday) / (forcing.time[n2 - 1] - forcing.time[n1 - 1])
    tx2 = 1.0 - tx1
    return rjday, n1, n2, tx1, tx2


def forcing_dir() -> Path:
    """Where the two fix files live: ``WOOF_GFS_PHOTOCHEM_DIR`` / ``WOOF_GFS_RADIATION_DATA``, else cache."""
    from woof.core.gfs_radiation_fix import default_gfs_v17_cache_dir
    for env_name in ("WOOF_GFS_PHOTOCHEM_DIR", "WOOF_GFS_RADIATION_DATA", "WOOF_GFS_FIX_DIR"):
        env = os.environ.get(env_name, "").strip()
        if env:
            return Path(env).expanduser()
    return default_gfs_v17_cache_dir()


def verified_forcing(name: str, folder: Path | None = None) -> PhotochemForcing:
    from woof.core.gfs_radiation_fix import resolve_photochem_file
    path = resolve_photochem_file(name, folder=folder)
    return read_forcing(path)


@dataclass
class GfsPhotochemistry:
    """The scheme's device tables and its one launch a step.

    ``precision``: "double" (binary64 arithmetic on the FP32 state; the strict path and the default) or
    "single" (binary32 arithmetic, the fast opt-in).
    """

    latitude_deg: object                 # (ncol,) degrees
    start_time: datetime
    ozone: bool = True
    h2o: bool = True
    precision: str = "double"
    folder: Path | None = None
    _dev: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        import cupy as cp
        if self.precision not in ("double", "single"):
            raise ValueError("gfs photochemistry precision must be 'double' or 'single'")
        if not (self.ozone or self.h2o):
            raise ValueError("GFS photochemistry built with neither ozone nor water vapour")
        # The ozone file is read even for h2o alone: GFS takes the +365 rule of the ozone file first.
        self.oz = verified_forcing(OZONE_FORCING, self.folder)
        self.h2of = verified_forcing(H2O_FORCING, self.folder) if self.h2o else None
        if self.oz.ncf != 6:
            raise ValueError(f"{OZONE_FORCING} carries {self.oz.ncf} coefficients; run_o3prog_2015 needs 6")
        rt = np.float64 if self.precision == "double" else np.float32
        self._rt = rt
        d = self._dev
        lat = np.asarray(cp.asnumpy(self.latitude_deg) if hasattr(self.latitude_deg, "get")
                         else self.latitude_deg, np.float64)
        d["lat"] = cp.asarray(lat.astype(rt))
        for key, f in (("oz", self.oz), ("h", self.h2of)):
            if f is None:
                continue
            d[key + "_lat"] = cp.asarray(f.lat.astype(rt))
            d[key + "_plog"] = cp.asarray(f.plog.astype(rt))
            d[key + "_data"] = cp.asarray(np.ascontiguousarray(f.data).astype(rt))
        self.ncol = int(lat.size)

    def _kernel(self, name):
        from woof.core.kernels import get_kernel
        return get_kernel("gfs_photochem", name)

    def clock(self, elapsed_seconds: float):
        valid = self.start_time + timedelta(seconds=float(elapsed_seconds))
        rj = gfs_rjday(valid)
        oz = time_indices(self.oz, rj)
        h = time_indices(self.h2of, oz[0]) if self.h2of is not None else (rj, 1, 1, 0.0, 0.0)
        return oz, h

    def rates(self, *, elapsed_seconds, dt, pressure, dp, temperature, ozone, qv,
              dtdt=None, doz_dt=None, dqv_dt=None, rate_oz=None, rate_qv=None):
        """Photochemical rates (dry mixing ratio per second) for ozone and vapour, level-major (nlev, ncol).

        ``temperature``, ``ozone`` and ``qv`` are the step's start values; ``dtdt``, ``doz_dt`` and
        ``dqv_dt`` the rates earlier schemes add this step (GFS applies them before photochemistry).
        """
        import cupy as cp
        nlev, ncol = pressure.shape
        if ncol != self.ncol:
            raise ValueError(f"photochemistry was built for {self.ncol} columns, given {ncol}")
        rt = self._rt
        if self.ozone and rate_oz is None:
            rate_oz = cp.empty((nlev, ncol), cp.float32)
        if self.h2o and rate_qv is None:
            rate_qv = cp.zeros((nlev, ncol), cp.float32)
        (_, n1, n2, tx1, tx2), (_, m1, m2, hx1, hx2) = self.clock(elapsed_seconds)
        d = self._dev
        null = np.uint64(0)

        def _as_f32(a):
            return null if a is None else cp.ascontiguousarray(a, dtype=cp.float32)
        h = self.h2of
        name = "gfs_photochem_engine_f64" if self.precision == "double" else "gfs_photochem_engine_f32"
        threads = 128
        self._kernel(name)(
            ((ncol + threads - 1) // threads,), (threads,),
            (np.int32(ncol), np.int32(nlev), rt(dt), rt(1.0 / CON_G), rt(H2O_PMAXL), rt(H2O_PRSMAX), d["lat"],
             _as_f32(pressure), _as_f32(dp), _as_f32(temperature), _as_f32(dtdt),
             _as_f32(ozone if self.ozone else None),
             _as_f32(doz_dt if self.ozone else None), _as_f32(qv), _as_f32(dqv_dt),
             rate_oz if self.ozone else null, rate_qv if self.h2o else null,
             d["oz_lat"], d["oz_plog"], d["oz_data"], np.int32(self.oz.nlat), np.int32(self.oz.nlev),
             np.int32(self.oz.ncf), np.int32(n1), np.int32(n2), rt(tx1), rt(tx2),
             np.int32(1 if h is not None else 0),
             d.get("h_lat", null), d.get("h_plog", null), d.get("h_data", null),
             np.int32(h.nlat if h else 0), np.int32(h.nlev if h else 0), np.int32(h.ncf if h else 0),
             np.int32(m1), np.int32(m2), rt(hx1), rt(hx2)))
        return (rate_oz if self.ozone else None), (rate_qv if self.h2o else None)
