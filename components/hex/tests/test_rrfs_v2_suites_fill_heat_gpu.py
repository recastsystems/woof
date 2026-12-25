"""The two rrfs_v2 suites heat a layer once for the cloud their MYNN fills in.

They run woof's MYNN through ``run_mpas_column_physics`` and name no correct-mode key, so the answer is the default of
woof's own configuration. THE BREAKAGE THIS PREVENTS: that default, or hex's settings mapping, leaves
``mynn_fill_heat_once`` off and the heat of every fill goes into the layer twice.
"""
import datetime

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if not cp.cuda.is_available():
    pytest.skip("needs a card", allow_module_level=True)

from woof.hex import physics_suites  # noqa: E402

NCOL, DT, STEPS = 32, 60.0, 5
Z = np.concatenate([[0.0], np.cumsum(np.concatenate([np.linspace(40.0, 200.0, 20), np.linspace(250.0, 900.0, 28)]))])
MID = 0.5 * (Z[1:] + Z[:-1])
NZ = len(MID)


def _columns(species):
    """Afternoon land columns with shallow cumulus: plumes that condense where the air around them holds no cloud."""
    top = np.linspace(600.0, 1700.0, NCOL)[None, :]
    z = MID[:, None]
    pressure = lambda height: 101325.0 * (1.0 - 2.25577e-5 * height) ** 5.25588
    theta = np.where(z < top, 303.0, 303.2 + 0.0038 * (z - top)) + 2.5 * np.clip(1.0 - z / 150.0, 0.0, 1.0)
    qv = np.where(z < top, 0.0165, 0.0135 * np.exp(-(z - top) / 2200.0))
    qc = np.zeros((NZ, NCOL))
    p = np.repeat(pressure(MID)[:, None], NCOL, 1)
    fields = {"u": 4.0 + 0.002 * z + 0 * top, "v": 1.0 + 0 * z + 0 * top, "theta": theta, "pressure": p,
              "pressure_interface": np.repeat(pressure(Z)[:, None], NCOL, 1), "z_interface": np.repeat(Z[:, None], NCOL, 1),
              "w": np.full((NZ + 1, NCOL), 0.02), "rho_dry": p / (287.0 * theta * (p / 1.0e5) ** (287.0 / 1004.5))}
    water = {name: np.zeros((NZ, NCOL)) for name in species}
    water.update(qv=qv + 0 * z, qc=qc + 0 * z)
    for name, value in (("nwfa", 3.0e8), ("nifa", 1.0e6), ("nc", 1.0e8)):
        if name in water:
            water[name] = np.where(qc > 0, value, 0.0) if name == "nc" else np.full((NZ, NCOL), value)
    send = lambda values: cp.asarray(np.ascontiguousarray(values, dtype=np.float32))
    return {k: send(v) for k, v in fields.items()}, {k: send(v) for k, v in water.items()}


def _rates(suite, **settings):
    from woof.core import mpas_column_suite as seam
    physics = {**physics_suites.resolve_physics(suite=suite, nominal_dx_m=3000.0).engine_physics, **settings}
    plan = seam.column_physics_plan(physics)
    full = lambda value, kind=np.float32: np.full(NCOL, value, kind)
    soil = lambda top, deep: np.repeat(np.linspace(top, deep, plan.n_soil_levels)[:, None], NCOL, 1).astype(np.float32)
    names = seam.orographic_statistic_names("gsl")
    model = seam.run_mpas_column_physics(
        physics=physics, n_levels=NZ, n_columns=NCOL, dt=DT, radiation_seconds=600.0, surface_pbl_seconds=DT,
        cell_area_m2=np.full(NCOL, 7.8e6),
        start_time=datetime.datetime(2026, 7, 3, 19, 0), latitude_deg=full(41.5), longitude_deg=full(-94.5),
        terrain_height_m=full(0.0), z_interface_nominal_m=Z, p_top_pa=2000.0, dx_m=3000.0,
        surface=dict(landmask=full(1.0), xland=full(1.0), ivgtyp=full(10, np.int32), isltyp=full(6, np.int32),
                     vegfra=full(60.0), tsk=full(315.0), tmn=full(288.0), xice=full(0.0), snow=full(0.0),
                     snow_depth=full(0.0), soil_temperature=soil(308.0, 292.0), soil_moisture=soil(0.25, 0.30)),
        statics={name: full(0.0) for name in names})
    fields, water = _columns(plan.species)
    # The rates are read and not applied, so every step of two such runs starts from the same air.
    rates = []
    for _ in range(STEPS):
        out = model.run_phase1(dt=DT, **fields, species=water)
        rates.append([cp.asnumpy(getattr(out, name)).copy() for name in ("dtheta", "dqv", "dqc")])
        model.run_phase2(**{name: fields[name].copy() for name in ("theta", "pressure", "z_interface", "w", "rho_dry")},
                         species={name: value.copy() for name, value in water.items()})
    return {name: np.stack([r[i] for r in rates]) for i, name in enumerate(("dtheta", "dqv", "dqc"))}


@pytest.mark.parametrize("suite", ["rrfs_v2_dev", "rrfs_v2_tempo_candidate"])
def test_a_plain_run_heats_a_filled_layer_once(suite, monkeypatch):
    # A plain run computes in fast numerics, where these suites run woof's columns; the battery's own strict setting
    # sends them to MPAS's MYNN (tests/test_mynn_fill_heat_once.py).
    monkeypatch.setenv("WOOF_HEX_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    plain, twice = _rates(suite), _rates(suite, mynn_fill_heat_once=False)
    named = _rates(suite, mynn_fill_heat_once=True)
    for name in plain:
        np.testing.assert_array_equal(plain[name], named[name])
        assert np.isfinite(plain[name]).all()
    np.testing.assert_array_equal(plain["dqc"], twice["dqc"])
    extra = (twice["dtheta"] - plain["dtheta"]).astype(float) * 3600.0
    # The columns do fill cloud: with the correction off the same layers get its heat a second time, never less.
    filled = (extra > 0.001).any(axis=(0, 1))
    print(suite, "columns with a fill", int(filled.sum()), "of", NCOL, "by step", (extra > 0.001).any(1).sum(1), "largest extra heating K/h",
          float(extra.max()), "cloud water rate", float(plain["dqc"].min()), float(plain["dqc"].max()))
    assert filled.sum() >= 1 and extra.min() > -1.0e-3
