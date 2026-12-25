"""The maps' surface, mixed-layer and most-unstable CAPE and cap in every history file, on every physics route.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.13, a 120 km global run, 16 December 2026): the one CAPE in a run's files was
MPAS's, 870 J/kg at a column where the run's own sounding showed 1,929, and its cap was positive where the map's and the
sounding's are negative, with nothing in the file saying which parcel it was. MPAS lifts one parcel, the level of the
largest equivalent potential temperature, by its own pseudoadiabat; the maps and the soundings lift SHARPpy's parcel from
the surface, the lowest 100 hPa and the most unstable level of the lowest 300 hPa.

These are the maps' and the soundings' own parcels (the renderer's ``cape_cin_lfc_el_core``), formed on the card from the
frame's own fields as they are written: ``theta``, ``pressure``, ``qv``, the 2 m temperature and humidity, the surface
pressure and ``zgrid``. The cap is negative, as on the maps, and missing where a parcel has no level of free convection.
MPAS's ``cape`` and ``cin`` stay as they are and say their parcel (:data:`MPAS_NOTES`).

Nothing of the forecast is read or written: a frame's arrays are already on the host, and the columns go through the card
a block at a time. ``WOOF_HEX_PARCEL_FIELDS=off`` leaves the fields out.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from typing import Any, Mapping, Sequence

import numpy as np

from .column_fields import MISSING

ENV = "WOOF_HEX_PARCEL_FIELDS"
_SURFACE = "the 2 m temperature and humidity at the surface pressure"
_MIXED = "the mean potential temperature and mixing ratio of the lowest 100 hPa"
_UNSTABLE = "the most unstable level of the lowest 300 hPa"
_CAP = "; negative, missing where the parcel has no level of free convection"
#: {history name: (units, long name)}. The names are the maps' own.
FIELDS: dict[str, tuple[str, str]] = {
    "sbcape": ("J kg^{-1}", f"Surface-based CAPE: the parcel is {_SURFACE}"),
    "sbcin": ("J kg^{-1}", f"Surface-based convective inhibition: the parcel is {_SURFACE}{_CAP}"),
    "mlcape": ("J kg^{-1}", f"Mixed-layer CAPE: the parcel is {_MIXED}"),
    "mlcin": ("J kg^{-1}", f"Mixed-layer convective inhibition: the parcel is {_MIXED}{_CAP}"),
    "mucape": ("J kg^{-1}", f"Most-unstable CAPE: the parcel is {_UNSTABLE}"),
    "mucin": ("J kg^{-1}", f"Most-unstable convective inhibition: the parcel is {_UNSTABLE}{_CAP}"),
}
#: What MPAS's own two fields say beside their units and description, on every route that writes them.
MPAS_NOTES: dict[str, str] = {
    "cape": "MPAS-A's parcel: the level of the largest equivalent potential temperature, lifted by a pseudoadiabat "
            "without ice. The maps' and soundings' CAPE is in sbcape, mlcape and mucape",
    "cin": "MPAS-A's parcel: the level of the largest equivalent potential temperature, lifted by a pseudoadiabat "
           "without ice; POSITIVE. The maps' and soundings' cap is in sbcin, mlcin and mucin, and is negative",
}
#: The frame's fields the parcels are formed from: {ours: the names the routes write it under}.
INPUTS = {"theta": ("theta",), "pressure": ("pressure",), "qv": ("qv",), "surface_pressure": ("surface_pressure",),
          "t2m": ("t2m", "t2"), "q2": ("q2",)}
BLOCK_CELLS = 65536

_said: set[str] = set()

#: One column a thread, from the ground up. The arithmetic is the renderer's parcel (wrf-core met::thermo, SHARPpy's
#: ``parcelx``), step for step: the surface and every level above it; the cap below the condensation level every hPa;
#: moist ascent level to level; the dominant buoyant layer's CAPE and the negative area under its free convection level.
SOURCE = r"""
typedef REAL real;
#define R(x) ((real)(x))
#define KK R(273.15)
#define ROCP R(0.28571426)
#define GRAV R(9.80665)
struct Column { int n, hint; real p[NV], lp[NV], h[NV], t[NV], d[NV], v[NV]; };

__device__ inline real not_a_number() { return R(0) / R(0); }
__device__ inline bool missing(real x) { return !(x == x); }
__device__ inline real theta_c(real p, real t, real p2) { return (t + KK) * pow(p2 / p, ROCP) - KK; }
__device__ inline real vappres(real t) {
  real pol = t * (R(1.1112018e-17) + t * R(-3.0994571e-20));
  pol = t * (R(2.1874425e-13) + t * (R(-1.789232e-15) + pol));
  pol = t * (R(4.3884180e-09) + t * (R(-2.988388e-11) + pol));
  pol = t * (R(7.8736169e-05) + t * (R(-6.111796e-07) + pol));
  pol = R(0.99999683) + t * (R(-9.082695e-03) + pol);
  real two = pol * pol, four = two * two;
  return R(6.1078) / (four * four);
}
__device__ inline real mixratio(real p, real t) {
  real x = R(0.02) * (t - R(12.5) + R(7500.0) / p);
  real fwesw = (R(1.0) + R(0.0000045) * p + R(0.0014) * x * x) * vappres(t);
  return R(621.97) * (fwesw / (p - fwesw));
}
__device__ inline real temp_at_mixrat(real w, real p) {
  real x = log10(w * p / (R(622.0) + w));
  real bend = pow(R(10.0), R(0.0915) * x) - R(1.2035);
  return (pow(R(10.0), R(0.0498646455) * x + R(2.4082965)) - R(7.07475) + R(38.9114) * bend * bend) - KK;
}
__device__ inline real virtemp(real p, real t, real td) {
  real w = R(0.001) * mixratio(p, td);
  if (!(w >= R(0)) || w > R(1e30)) return t;
  return (t + KK) * (R(1.0) + w / R(0.62197)) / (R(1.0) + w) - KK;
}
__device__ inline real wobf(real t) {
  t -= R(20.0);
  if (t <= R(0)) {
    real npol = R(1.0) + t * (R(-8.841660499999999e-3) + t * (R(1.4714143e-4) + t * (R(-9.671989000000001e-7)
              + t * (R(-3.2607217e-8) + t * R(-3.8598073e-10)))));
    real two = npol * npol;
    return R(15.13) / (two * two);
  }
  real ppol = t * (R(4.9618922e-07) + t * (R(-6.1059365e-09) + t * (R(3.9401551e-11) + t * (R(-1.2588129e-13)
            + t * R(1.6688280e-16)))));
  ppol = R(1.0) + t * (R(3.6182989e-03) + t * (R(-1.3603273e-05) + ppol));
  real two = ppol * ppol;
  return R(29.93) / (two * two) + R(0.96) * t - R(14.8);
}
__device__ inline real satlift(real p, real thetam) {
  if (fabs(p - R(1000.0)) <= R(0.001)) return thetam;
  real pwrp = pow(p / R(1000.0), ROCP), t1 = (thetam + KK) * pwrp - KK, e1 = wobf(t1) - wobf(thetam);
  real rate = R(1.0), eor = R(999.0);
  for (int i = 0; i < 100 && fabs(eor) > R(0.1); ++i) {
    real t2 = t1 - e1 * rate, back = (t2 + KK) / pwrp - KK;
    real e2 = back + wobf(t2) - wobf(back) - thetam;
    eor = e2 * rate;
    rate = (t2 - t1) / (e2 - e1);
    if (!(fabs(rate) < R(1e30))) break;
    t1 = t2;
    e1 = e2;
  }
  return t1 - eor;
}
__device__ inline real saturated_theta(real p, real t) {
  real th = theta_c(p, t, R(1000.0));
  return th - wobf(th) + wobf(t);
}
__device__ inline real wetlift(real p, real t, real p2) { return satlift(p2, saturated_theta(p, t)); }
__device__ inline void drylift(real p, real t, real td, real* plcl, real* tlcl) {
  real s = t - td;
  *tlcl = t - s * (R(1.2185) + R(0.001278) * t + s * (R(-0.00219) + R(1.173e-5) * s - R(0.0000052) * t));
  real th = theta_c(p, t, R(1000.0));
  *plcl = R(1000.0) / pow((th + KK) / (*tlcl + KK), R(1.0) / ROCP);
}
__device__ inline int bracket(Column* c, real p) {
  int n = c->n;
  if (missing(p) || p > c->p[0] || p < c->p[n - 1]) return -1;
  int i = c->hint > 0 ? c->hint - 1 : 0;
  if (i > n - 2) i = n - 2;
  if (c->p[i] < p) i = 0;
  while (i + 2 < n && c->p[i + 1] > p) ++i;
  c->hint = i;
  return i;
}
__device__ inline real at(const Column* c, const real* f, int i, real lnp) {
  if (i < 0) return not_a_number();
  return f[i] + (f[i + 1] - f[i]) * ((lnp - c->lp[i]) / (c->lp[i + 1] - c->lp[i]));
}
__device__ inline real interp(Column* c, const real* f, real p) { return at(c, f, bracket(c, p), log(p)); }

__device__ void lift(Column* c, real pres, real tmpc, real dwpc, real* cape, real* cin, bool* free_convection) {
  *cape = R(0); *cin = R(0); *free_convection = false;
  int top = c->n - 1;
  real pbot = c->p[0] > pres ? pres : c->p[0], totp = R(0), negall = R(0), plcl, tlcl;
  drylift(pres, tmpc, dwpc, &plcl, &tlcl);
  if (!(fabs(plcl) < R(1e30))) return;
  real lclpres = plcl < c->p[0] ? plcl : c->p[0];
  real theta_parcel = theta_c(plcl, tlcl, R(1000.0)), blmr = mixratio(pres, dwpc);
  real before = not_a_number(), below = not_a_number();
  for (real p = pbot; p >= plcl - R(1.0); p -= R(1.0)) {
    int i = bracket(c, p);
    real lnp = log(p), h = at(c, c->h, i, lnp), env = theta_c(p, at(c, c->t, i, lnp), R(1000.0));
    real dew = at(c, c->d, i, lnp), tv = missing(dew) ? env : virtemp(p, env, dew);
    real tdef = (virtemp(p, theta_parcel, temp_at_mixrat(blmr, p)) - tv) / (tv + KK);
    if (!missing(before) && !missing(below) && !missing(h)) {
      real area = GRAV * (before + tdef) / R(2.0) * (h - below);
      if (area < R(0)) negall += area;
    }
    before = tdef;
    below = h;
  }
  if (pbot > plcl) pbot = plcl;
  if (pbot < c->p[top]) return;
  int first = 0;
  while (first < c->n && !(c->p[first] < pbot)) ++first;
  if (first >= c->n) return;
  real pe1 = pbot, h1 = interp(c, c->h, pe1), te1 = interp(c, c->v, pe1), tp1 = wetlift(plcl, tlcl, pe1), area = R(0);
  real lfcpres = not_a_number(), open_lfc = R(0), open_cin = R(0), open_from = R(0), best = R(0), best_cin = R(0);
  bool open = false;
  for (int i = first; i < c->n; ++i) {
    real pe2 = c->p[i], h2 = c->h[i], te2 = c->v[i], tp2 = wetlift(pe1, tp1, pe2);
    real tdef1 = (virtemp(pe1, tp1, tp1) - te1) / (te1 + KK), tdef2 = (virtemp(pe2, tp2, tp2) - te2) / (te2 + KK);
    real last = area;
    area = GRAV * (tdef1 + tdef2) / R(2.0) * (h2 - h1);
    if (area > R(0)) totp += area;
    if (area < R(0)) negall += area;
    real pelast = pe1;
    pe1 = pe2; te1 = te2; tp1 = tp2; h1 = h2;
    if (area >= R(0) && last <= R(0)) {
      bool found = false;
      for (real p = pelast; p > R(0); p -= R(5.0)) {
        real wet = wetlift(pe1, tp1, p);
        if (interp(c, c->v, p) < virtemp(p, wet, wet)) { lfcpres = p; found = true; break; }
      }
      if (!missing(lfcpres) && lfcpres >= lclpres) lfcpres = lclpres;
      if (found && !open) {
        open = true;
        open_lfc = lfcpres;
        open_from = totp - (area > R(0) ? area : R(0));
        open_cin = negall - (area < R(0) ? area : R(0));
      }
    }
    if (area <= R(0) && last >= R(0)) {
      real p = pelast;
      while (true) {
        real wet = wetlift(pe1, tp1, p);
        if (interp(c, c->v, p) >= virtemp(p, wet, wet)) break;
        p -= R(5.0);
        if (p <= R(0)) break;
      }
      if (open) {
        open = false;
        if (p < open_lfc && totp - open_from > best) { best = totp - open_from; best_cin = open_cin; *free_convection = true; }
      }
    }
  }
  if (open && c->p[top] < open_lfc && totp - open_from > best) {
    best = totp - open_from; best_cin = open_cin; *free_convection = true;
  }
  *cape = best;
  *cin = best_cin;
}

__device__ void mixed_layer(Column* c, real depth, real* t, real* td) {
  real bottom = c->p[0], top = bottom - depth;
  real p0 = bottom, th0 = (c->t[0] + KK) * pow(R(1000.0) / p0, ROCP), w0 = mixratio(p0, c->d[0]), th = R(0), w = R(0);
  for (int i = 1; i <= c->n; ++i) {
    bool last = i == c->n || c->p[i] <= top;
    real p1, t1, d1;
    if (last) {
      int k = bracket(c, top);
      real lnp = log(top);
      p1 = top;
      t1 = k < 0 ? c->t[c->n - 1] : at(c, c->t, k, lnp);
      d1 = k < 0 ? c->d[c->n - 1] : at(c, c->d, k, lnp);
    } else { p1 = c->p[i]; t1 = c->t[i]; d1 = c->d[i]; }
    real th1 = (t1 + KK) * pow(R(1000.0) / p1, ROCP), w1 = mixratio(p1, d1);
    th += R(0.5) * (th0 + th1) * (p0 - p1);
    w += R(0.5) * (w0 + w1) * (p0 - p1);
    p0 = p1; th0 = th1; w0 = w1;
    if (last) break;
  }
  *t = th / depth * pow(bottom / R(1000.0), ROCP) - KK;
  *td = temp_at_mixrat(w / depth, bottom);
}

__device__ real most_unstable(Column* c, real depth) {
  real best = c->p[0], warmest = R(-1e30), stop = c->p[0] - depth;
  for (real p = c->p[0]; p >= stop; p -= R(1.0)) {
    int i = bracket(c, p);
    if (i < 0) continue;
    real lnp = log(p), plcl, tlcl;
    drylift(p, at(c, c->t, i, lnp), at(c, c->d, i, lnp), &plcl, &tlcl);
    real value = saturated_theta(plcl, tlcl);
    if (value > warmest) { warmest = value; best = p; }
  }
  return best;
}

__device__ inline real dewpoint(real q, real hpa) {
  if (!(q > R(1.0e-10))) q = R(1.0e-10);
  real e = q * hpa / (R(0.622) + q);
  if (!(e > R(1.0e-10))) e = R(1.0e-10);
  real l = log(e / R(6.112));
  return R(243.5) * l / (R(17.67) - l);
}

__device__ void column(int c, int nc, int nl, const float* theta, const float* pressure, const float* qv,
                       const float* zgrid, const float* psfc, const float* t2, const float* q2, float* out, float gone) {
  Column col;
  for (int f = 0; f < 6; ++f) out[f * nc + c] = gone;
  real ps = R(psfc[c]) / R(100.0), ts = R(t2[c]) - KK;
  if (!(ps > R(1.0)) || !(ts > R(-200.0))) return;
  real ds = dewpoint(R(q2[c]), ps);
  col.n = 1; col.hint = 0;
  col.p[0] = ps; col.t[0] = ts; col.d[0] = ds < ts ? ds : ts; col.h[0] = R(0);
  for (int k = 0; k < nl; ++k) {
    real pa = R(pressure[k * nc + c]);
    if (!(pa > R(0)) || !(theta[k * nc + c] > 0.0f)) return;
    real p = pa / R(100.0), t = R(theta[k * nc + c]) * pow(pa / R(1.0e5), R(287.0) / R(1004.5)) - KK;
    real h = R(0.5) * (R(zgrid[k * nc + c]) + R(zgrid[(k + 1) * nc + c])) - R(zgrid[c]);
    real d = dewpoint(R(qv[k * nc + c]), p);
    int n = col.n;
    if (n == 1 && fabs(p - ps) <= R(0.1)) { col.h[0] = h; continue; }
    if (p >= ps - R(0.1) || h <= col.h[0] + R(1.0) || p >= col.p[n - 1] || h <= col.h[n - 1]) continue;
    col.p[n] = p; col.t[n] = t; col.d[n] = d < t ? d : t; col.h[n] = h;
    col.n = n + 1;
  }
  if (col.n < 2) return;
  for (int k = 0; k < col.n; ++k) { col.lp[k] = log(col.p[k]); col.v[k] = virtemp(col.p[k], col.t[k], col.d[k]); }
  for (int parcel = 0; parcel < 3; ++parcel) {
    real p = col.p[0], t = col.t[0], td = col.d[0], cape, cin;
    bool rises;
    if (parcel == 1) mixed_layer(&col, R(100.0), &t, &td);
    if (parcel == 2) { p = most_unstable(&col, R(300.0)); t = interp(&col, col.t, p); td = interp(&col, col.d, p); }
    lift(&col, p, t, td < t ? td : t, &cape, &cin, &rises);
    out[2 * parcel * nc + c] = (float)cape;
    if (rises) out[(2 * parcel + 1) * nc + c] = (float)cin;
  }
}
"""

_KERNEL = r"""
extern "C" __global__ void parcels(int nc, int nl, const float* theta, const float* pressure, const float* qv,
    const float* zgrid, const float* psfc, const float* t2, const float* q2, float* out, float gone) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < nc) column(c, nc, nl, theta, pressure, qv, zgrid, psfc, t2, q2, out, gone);
}
"""


def enabled() -> bool:
    return (os.environ.get(ENV) or "on").strip().lower() not in ("off", "0", "false", "no")


def _fail(error: BaseException) -> None:
    """Said once: a diagnostic never stops a forecast."""
    _say(f"not written: {type(error).__name__}: {error}")


def _say(text: str) -> None:
    if text not in _said:
        _said.add(text)
        print(f"parcel_fields: {', '.join(FIELDS)} {text}", file=sys.stderr, flush=True)


@lru_cache(maxsize=None)
def _kernel(levels: int, real: str):
    import cupy as cp
    return cp.RawKernel(f"#define REAL {real}\n#define NV {levels + 1}\n" + SOURCE + _KERNEL, "parcels")


def block(cp: Any, *, theta: Any, pressure: Any, qv: Any, zgrid: Any, surface_pressure: Any, t2m: Any, q2: Any,
          real: str = "float") -> Any:
    """The six fields, in ``FIELDS`` order, of one block of columns: C-ordered float32 (level, cell) arrays from the
    ground up, ``theta`` the potential temperature (K), pressures in Pa, ``zgrid`` with one more level (m)."""
    levels, n = pressure.shape
    out = cp.empty((len(FIELDS), n), dtype=cp.float32)
    _kernel(levels, real)(((n + 63) // 64,), (64,), (np.int32(n), np.int32(levels), theta, pressure, qv, zgrid,
                                                    surface_pressure, t2m, q2, out, MISSING))
    return out


def device_fields(cp: Any, columns: Mapping[str, Any], *, form=block) -> dict[str, Any]:
    """{name: float32 a cell} on the card, from arrays on the card named as ``block``'s arguments (more cells than one
    block are taken a block at a time)."""
    cells = int(columns["pressure"].shape[-1])
    out = cp.empty((len(FIELDS), cells), dtype=cp.float32)
    for begin in range(0, cells, BLOCK_CELLS):
        take = slice(begin, min(cells, begin + BLOCK_CELLS))
        out[:, take] = form(cp, **{name: cp.ascontiguousarray(cp.asarray(array[..., take], dtype=cp.float32))
                                   for name, array in columns.items()})
    return {name: out[row] for row, name in enumerate(FIELDS)}


def frame_fields(arrays: Mapping[str, Any], zgrid: Any, *, device: int | None = None, cp: Any = None,
                 form=block) -> dict[str, np.ndarray]:
    """{name: one value a cell} of a frame whose arrays are on the host, ``(level, cell)`` from the ground up, under
    either route's names; {} when off, or when they could not be formed (said once)."""
    if not enabled():
        return {}
    try:
        found = {ours: next((arrays[name] for name in names if name in arrays), None) for ours, names in INPUTS.items()}
        absent = sorted(ours for ours, value in found.items() if value is None)
        if absent and zgrid is not None and set(absent) <= {"t2m", "q2"}:
            # A run without a surface layer (the `none` and `held_suarez` suites) writes no 2 m fields: the parcels are
            # left out, said plainly once, not as an error (it read "ValueError: the frame has no q2, t2m").
            _say(f"left out: the frame has no 2 m temperature or humidity ({', '.join(absent)}), which the parcels "
                 "start from; a run without a surface layer writes none")
            return {}
        if absent or zgrid is None:
            raise ValueError(f"the frame has no {', '.join(absent) or 'zgrid'}")
        # (the heights may be on the card already: they are the mesh's, not the frame's)
        columns = {**{name: np.asarray(value) for name, value in found.items()},
                   "zgrid": zgrid if hasattr(zgrid, "get") else np.asarray(zgrid)}
        cells = columns["pressure"].shape[1]
        columns = {name: value[..., :cells] for name, value in columns.items()}   # a pool's one column of padding
        if cp is None:
            import cupy as cp
        if not hasattr(cp, "cuda"):
            return {name: np.asarray(value) for name, value in device_fields(cp, columns, form=form).items()}
        with cp.cuda.Device(device), cp.cuda.Stream(non_blocking=True) as stream:
            formed = device_fields(cp, columns, form=form)
            host = {name: cp.asnumpy(value) for name, value in formed.items()}
            stream.synchronize()
        return host
    except Exception as error:  # noqa: BLE001
        _fail(error)
        return {}


def rank_fields(cp: Any, driver: Any, scalar_names: Sequence[str], prepared: Any,
                surface: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """``frame_fields`` for one partition of a run on several, from its own arrays on its card: ``prepared`` the physics'
    view of its columns, ``surface`` its 2 m fields. Every partition hands the same names, so one that could not form
    them hands the missing word."""
    if not enabled():
        return {}
    try:
        t2m = next(surface[name] for name in INPUTS["t2m"] if name in surface)
        atmosphere = driver.atmosphere
        formed = device_fields(cp, {
            "theta": prepared.th_p, "pressure": prepared.pres_p, "surface_pressure": prepared.psfc_p, "t2m": t2m,
            "q2": surface["q2"], "zgrid": atmosphere.vertical.zgrid,
            "qv": atmosphere.state.scalars[list(scalar_names).index("qv")]})
        return {name: cp.asnumpy(value) for name, value in formed.items()}
    except Exception as error:  # noqa: BLE001
        _fail(error)
        return {name: np.full(int(prepared.pres_p.shape[-1]), MISSING, dtype=np.float32) for name in FIELDS}


def refresh(arrays: Any, zgrid: Any, **how: Any) -> None:
    """The fields again, from a frame whose 2 m fields were completed after its partitions formed theirs (hour 0)."""
    for name, value in frame_fields(arrays, zgrid, **how).items():
        if name in arrays:
            arrays[name][...] = value
        else:
            arrays[name] = value
