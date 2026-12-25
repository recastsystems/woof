"""Where does Thompson's snow begin to melt, and does fog keep its water?  Every form a plain run compiles.

    python tools/thompson_real_column_parity/melt_fog_check.py [--card] [form ...]

``melt``: twelve layers of one pressure at 3 C, 1 g/kg of snow or 2 g/kg of graupel, one 2 s step.  Ice above 0 C melts by the
heat the air conducts to it less the heat its vapour carries off, ``K (T - T0) - Lv D (rho_vs(T0) - rho_v)``: the two balance
at one humidity.  Printed is how dry the air may be before the scheme stops melting (its vapour's distance from saturation at
0 C), over how dry it may be by that balance: 1 is right.
``fog``: thin layers near the ground, cloud in the second and third, none in the lowest, no wind and saturated air, one long
step.  Nothing of it can be left unbooked, so ``made``, the column's water and the ground's after the call minus before (mm),
has to be zero.
On the processor each form also runs without the two repairs (``before``: their statements undone in the compiled text, all of
them found).  ``--card`` runs the kernels and defaults of a plain run on a card instead.  Prints one JSON object."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
CARD = "--card" in sys.argv
for _name in [n for n in os.environ if n.startswith(("WOOF_FAST_DEFAULTS", "GPUWM_FAST_DEFAULTS", "WOOF_THOMPSON_",
                                                    "GPUWM_THOMPSON_", "GPUWM_FWD_SPEED", "WOOF_FWD_SPEED", "ARWEN_"))]:
    if "TABLE" not in _name:
        del os.environ[_name]
os.environ.update(GPUWM_NUMERICS="fast", GPUWM_WRF_EXACT="0", **({"WOOF_FAST_DEFAULTS": "1"} if CARD else {"WOOF_THOMPSON_CLOSED": "1"}))

import numpy as np  # noqa: E402

if not CARD:
    import host_backend
    host_backend.install()
import cupy as cp  # noqa: E402
from woof.core import microphysics as M, microphysics_aerosol as A, rcon, thompson_column, thompson_runtime  # noqa: E402
from woof.core import thompson_aerosol_launch as launch  # noqa: E402
from tools.thompson_aerosol_column_oracle.column_state import ColumnState  # noqa: E402

f32 = np.float32
T0, LV0, RCP = 273.15, 2.5e6, 287.0 / 1004.0
WATER = ("qv", "qc", "qr", "qi", "qs", "qg")
NUMBERS = ("ni", "nr", "nc", "nwfa", "nifa")
#: form: mp_physics, thompson_version, and a fog its cloud fall empties: step (s), cloud (g/kg), drops (per mg), lowest layer (m)
FORMS = {"mp8": (8, "wrf_461", (600, 1.0, 50, 8.0)), "mp8 wrf_44": (8, "wrf_44", (600, 1.0, 50, 8.0)),
         "mp28": (28, "wrf_461", (300, 1.0, 50, 10.0)), "mp28 wrf_39": (28, "wrf_39_noaa", (300, 1.0, 50, 10.0)),
         "mp29": (29, None, (300, 0.1, 20, 3.0)), "mp38": (38, "wrf_461", (300, 1.0, 50, 10.0))}
#: The statements of the two repairs, and what undoes each: (unit, words, undone, how many the unit has).
REPAIRS = [(unit, *row) for units, rows in (
    (("thompson",), ((r"\) \* rho;(?=  // as vapour)", ");", 3), (r"fminf\(dz\[idx\] / dt, ", "fminf(1.0e30f, ", 3))),
    (("thompson_aerosol_warm",), ((r"\) \* rho;(?=  // as vapour)", ");", 1), (r"aaf_fm\(L->rho, (?=fmaxf)", "aaf_fm(1.0f, ", 1),
                                 (r"thompson_aa_mul\(rho, (?=fmaxf)", "thompson_aa_mul(1.0f, ", 1))),
    (("thompson_aerosol_cold",), ((r"aaf_fm\(L->rho, (?=fmaxf)", "aaf_fm(1.0f, ", 1),)),
    (("thompson_aerosol_sed",), ((r"fminf\(dz\[idx\] / dt, ", "fminf(1.0e30f, ", 4),)),
    (("thompson_column", "rcon"), ((r"#define \w+_(MELTS_BY_VAPOUR_DENSITY|CLOUD_FALL_HELD) 1\n", "", 2),))) for unit in units for row in rows]


def undo(unit, text):
    for name, words, undone, count in REPAIRS:
        if name == unit:
            text, found = re.subn(words, undone, text)
            if found != count:
                raise ValueError(f"{unit} has {found} of {words!r}, {count} expected")
    return text


def rslf(p, t):
    """The scheme's own saturation mixing ratio over water (Flatau et al. 1992; module_mp_thompson.F RSLF)."""
    c = (.611583699e03, .444606896e02, .143177157e01, .264224321e-1, .299291081e-3, .203154182e-5, .702620698e-8,
         .379534310e-11, -.321582393e-13)
    x, e = max(-80.0, t - 273.16), 0.0
    for a in reversed(c):
        e = a + x * e
    e = min(e, p * 0.15)
    return .622 * e / (p - e)


def balance(p, t):
    """The vapour at which snow or graupel neither melts nor warms: K (T - T0) = Lv D (rho_vs(T0) - rho_v)."""
    qv = rslf(p, T0)
    for _ in range(60):
        rho = 0.622 * p / (287.04 * t * (qv + 0.622))
        diffu = 2.11e-5 * (t / T0) ** 1.94 * (101325.0 / p)
        tcond = (5.69 + 0.0168 * (t - T0)) * 1.0e-5 * 418.936
        qv = rslf(p, T0) - tcond * (t - T0) / (LV0 * diffu * rho)
    return qv


def _tables44(root, device):
    """WRF 4.4's collision tables are not needed: no question here has two species in one layer when the call begins."""
    from woof.core.thompson_contract import AUXILIARY_TABLE_RECORDS, read_sequential_records
    data = read_sequential_records(thompson_column.auxiliary_path(), AUXILIARY_TABLE_RECORDS[:5])
    empty = cp.zeros(16 * 1024 * 1024, np.float64)                                  # the largest has 37 x 100 x 45 x 55
    return {n: cp.asarray(data[n], np.float64, order="F") if n in data else empty for n in thompson_column.TABLE_ARGUMENTS}


def _tables_rcon(root, device):
    raw, offset, owner = np.memmap(rcon.table_root() / rcon.TABLE_FILENAME, np.uint8, "r"), 0, {}
    for name, spec in sorted(rcon.table_schema().items()):
        dtype = np.dtype({"double": "<f8", "float": "<f4"}[spec["typ"]])
        size = int(np.prod(spec["shape"])) * dtype.itemsize
        owner[name] = np.frombuffer(raw[offset:offset + size].tobytes(), dtype)
        offset += size
    return owner, np.asarray([owner[n].ctypes.data for n in sorted(owner)], np.uint64).view(np.float64)   # the shim's table type


thompson_column.tables, thompson_column.table_identity = _tables44, lambda cfg: None
if not CARD:
    thompson_runtime.snow_moment_table = lambda axis: None                          # the files' table: neither question reads it
    rcon.tables = _tables_rcon
    launch._hail_module = lambda name, deep=(): host_backend._module_int_cached(name, launch.HAIL_DEFINES + tuple(deep))


def run(form, cols, dt):
    """One call of ``form`` on (ncol, nz) columns: the water before and after, the layers' air (kg m-2) and the ground's mm."""
    mp, version, _ = FORMS[form]
    ncol, nz = cols["p"].shape
    given = {**{s: np.zeros((ncol, nz)) for s in (*WATER, *NUMBERS)}, "w": np.zeros((ncol, nz + 1)), **cols}
    inp = {k: np.ascontiguousarray(v, dtype=f32) for k, v in given.items()}
    inp["nwfa"][...], inp["nifa"][...], inp["nwfa2d"], inp["nifa2d"] = 1.0e9, 1.0e6, np.zeros(ncol, f32), np.zeros(ncol, f32)
    state = ColumnState(inp, cp, (*WATER, "ni", "nr") if mp == 8 else (*WATER, *NUMBERS), copy_inputs=True)
    if mp == 38:
        for name, value in (("ng", inp["qg"] / (np.pi * 500.0 / 6.0 * 1.0e-9)), ("qvolg", inp["qg"] / 500.0)):   # 1 mm, 500 kg m-3
            setattr(state, name, cp.asarray(np.ascontiguousarray(value.T.reshape(nz, 1, ncol), f32)))
    cfg = SimpleNamespace(mp_physics=mp, no_mp_heating=0, mp_tend_lim=10.0, thompson_version=version, aer_init_opt=1,
                          wif_input_opt=1, thompson_fork_snow_fall="blend", thompson_cloud_surface_booking=True)
    apply = {29: rcon.apply, 8: thompson_column.apply_generated if version == "wrf_44" else M._apply_thompson_default}
    surface = apply.get(mp, A._apply_thompson_aerosol)(state, cfg, dt)
    host = lambda a: np.asarray(cp.asnumpy(a), np.float64)
    before = {s: inp[s].astype(np.float64) for s in WATER}
    after = {s: host(getattr(state, s)).reshape(nz, ncol).T for s in WATER}
    t = inp["th"].astype(np.float64) * (inp["p"].astype(np.float64) / 1.0e5) ** RCP
    air = inp["p"] / (287.0 * t * (1.0 + before["qv"] * 461.6 / 287.0)) * np.diff(inp["geop"].astype(np.float64), axis=1) / 9.81
    ground = host(surface.rainncv).ravel()
    if state._scratch.get("mp_cloudncv") is not None:
        ground = ground + host(state._scratch["mp_cloudncv"]).ravel()
    return before, after, air, ground


def melting(form, species, p, t):
    """How dry the air may be, by the scheme over by the balance."""
    nz, right = 12, balance(p, t)
    qv = np.linspace(max(1.0e-5, right - 2.5e-3), min(rslf(p, t), right + 2.5e-3), 400)
    ones = np.ones((qv.size, nz))
    cols = {"p": p * ones, "th": t * (1.0e5 / p) ** RCP * ones, "qv": qv[:, None] * ones,
            "geop": np.arange(nz + 1) * 250.0 * 9.81 * np.ones((qv.size, 1)), species: (1.0e-3 if species == "qs" else 2.0e-3) * ones}
    _, after, _, _ = run(form, cols, 2.0)
    wet = after["qr"][:, -1] > 1.0e-9                             # the top layer: no rain falls into it, and only melting makes any
    return round(float((rslf(p, T0) - qv[np.argmax(wet)]) / (rslf(p, T0) - right)), 3) if wet.any() else None


def fog(form, dt, cloud, drops, dz0):
    nz = 12
    dz, fogged = dz0 * 1.13 ** np.arange(nz), (np.arange(nz) > 0) & (np.arange(nz) < 3)
    z = np.concatenate([[0.0], np.cumsum(dz)])
    mid = 0.5 * (z[1:] + z[:-1])
    t, p = 283.0 - 6.0e-3 * mid, 1.0e5 * np.exp(-mid / 8300.0)
    cols = {"p": p, "th": t * (1.0e5 / p) ** RCP, "qv": np.array([rslf(a, b) for a, b in zip(p, t)]), "geop": z * 9.81,
            "qc": 1.0e-3 * cloud * fogged, "nc": 1.0e6 * drops * fogged}
    before, after, air, ground = run(form, {k: v[None] for k, v in cols.items()}, float(dt))
    water = lambda s: float((sum(s.values()) * air).sum())
    return {"fog_mm": round(float((before["qc"] * air).sum()), 6), "made": round(water(after) + float(ground[0]) - water(before), 6)}


def answers(form):
    try:
        run(form, {"p": np.full((1, 12), 9.0e4), "th": np.full((1, 12), 280.0), "geop": np.arange(13)[None] * 981.0}, 1.0)
    except FileNotFoundError as missing:                                            # this form's tables are not on the machine
        print(f"{form}: {missing}", file=sys.stderr)
        return None
    return {"melt": {f"{s} {p // 100} hPa": melting(form, s, float(p), 276.15) for s in ("qs", "qg")
                     for p in (100000, 85000, 70000, 50000)}, "fog": fog(form, *FORMS[form][2])}


def main():
    forms = [a for a in sys.argv[1:] if a != "--card"] or [f for f in FORMS if not (CARD and f == "mp8 wrf_44")]
    out = {form: {"now": answers(form)} for form in forms}
    if not CARD:
        for unit in dict.fromkeys(row[0] for row in REPAIRS):
            host_backend.set_transform(unit, lambda text, unit=unit: undo(unit, text))
        rcon.module.cache_clear()
        for form in forms:
            out[form]["before"] = answers(form)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
