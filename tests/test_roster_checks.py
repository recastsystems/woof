"""The start checks on prepared bundles: zero in zero out, untouched inputs, the pair's mean, the hydrostatic ratio."""
from __future__ import annotations

import numpy as np

from woof.ensemble import roster_checks as C


class Fake:
    def __init__(self, arrays, opt=1):
        self.arrays = {key: {} for key in arrays}
        self._values = {key: np.asarray(value) for key, value in arrays.items()}
        self.header = {"metadata": {"coord_scalars": {"p_top": 5000.0}},
                       "identity": {"domain_config": {"run": {"hypsometric_opt": opt}}}}

    def has(self, key):
        return key in self._values

    def get(self, key):
        return self._values[key]


def _centre(seed=0):
    rng = np.random.default_rng(seed)
    nz, ny, nx = 4, 3, 5
    dnw = -np.full(nz, 0.25)
    c1h, c2h = np.ones(nz), np.zeros(nz)
    mub = np.full((ny, nx), 9.0e4)
    mu = rng.normal(size=(ny, nx)) * 50
    thb = np.full((nz, ny, nx), 300.0)
    thp = rng.normal(size=(nz, ny, nx))
    qv = 0.01 * rng.random((nz, ny, nx))
    pb = np.linspace(9.0e4, 3.0e4, nz)[:, None, None] * np.ones((1, ny, nx))
    p = rng.normal(size=(nz, ny, nx)) * 10
    alpha = 287.0 * (thb + thp) * (1 + 461.6 / 287.0 * qv) * ((pb + p) / 1e5) ** (2 / 7) / (pb + p)
    ph = np.zeros((nz + 1, ny, nx))
    for k in range(nz):
        ph[k + 1] = ph[k] - dnw[k] * (c1h[k] * (mub + mu) + c2h[k]) * alpha[k]
    return {"state/php": ph, "base/phb": np.zeros_like(ph), "state/mup": mu, "base/mub": mub,
            "base/thb": thb, "state/thp": thp, "state/qv": qv, "base/pb": pb, "state/p": p,
            "coord/dnw": dnw, "coord/c1h": c1h, "coord/c2h": c2h,
            "state/qc": rng.random((nz, ny, nx)).astype(np.float32),
            "surface/TSLB": rng.random((4, ny, nx)).astype(np.float32),
            "met/SST": np.full((ny, nx), 300.0, np.float32),
            "met/T2": (290 + rng.normal(size=(ny, nx))).astype(np.float32),
            "met/U10": rng.normal(size=(ny, nx + 1)).astype(np.float32)}


def test_scale_zero_is_the_centre_and_a_changed_array_is_named():
    centre = _centre()
    assert C.zero_in_zero_out(Fake(centre), Fake(dict(centre)))["pass"]
    changed = dict(centre, **{"met/T2": centre["met/T2"] + 1})
    result = C.zero_in_zero_out(Fake(centre), Fake(changed))
    assert not result["pass"] and result["differing"] == ["met/T2"]


def test_untouched_inputs_are_byte_equal_or_named_and_condensate_is_reported():
    centre = _centre()
    same = C.untouched(Fake(centre), Fake(dict(centre)))
    assert same["pass"] and same["compared"] == 2
    warm = dict(centre, **{"surface/TSLB": centre["surface/TSLB"] + 1, "state/qc": centre["state/qc"] * 2})
    result = C.untouched(Fake(centre), Fake(warm))
    assert result["failed"] == ["surface/TSLB"]
    assert not result["condensate_after_real_initialization"]["state/qc"]["byte_equal"]


def test_the_pair_mean_is_the_centre_and_an_asymmetric_pair_fails():
    centre = _centre()
    bump = np.linspace(-1, 1, centre["met/T2"].size).reshape(centre["met/T2"].shape).astype(np.float32)
    wind = np.linspace(-2, 2, centre["met/U10"].size).reshape(centre["met/U10"].shape).astype(np.float32)
    plus = dict(centre, **{"met/T2": centre["met/T2"] + bump, "met/U10": centre["met/U10"] + wind})
    minus = dict(centre, **{"met/T2": centre["met/T2"] - bump, "met/U10": centre["met/U10"] - wind})
    result = C.pair_symmetry(Fake(centre), Fake(plus), Fake(minus))
    assert result["pass"] and result["fields"]["met/U10"]["max_relative_where_symmetric"] < 1e-6
    skew = dict(minus, **{"met/T2": centre["met/T2"] - 0.5 * bump})
    assert C.pair_symmetry(Fake(centre), Fake(plus), Fake(skew))["fields"]["met/T2"]["max_relative_all"] > 1e-4


def test_the_hydrostatic_residual_of_a_balanced_column_is_round_off_and_a_kicked_one_is_not():
    centre = _centre()
    balanced = C.hydrostatic_residual(Fake(centre))
    assert balanced["max"] < 1e-6
    kicked = dict(centre, **{"state/php": centre["state/php"] + 30.0 * (np.arange(5)[:, None, None] % 2)})
    assert C.hydrostatic_residual(Fake(kicked))["max"] > 29.0
