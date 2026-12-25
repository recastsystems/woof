"""Sea-level pressure, 500 hPa height, CAPE and CIN in the default route's frames, under MPAS's names (column_fields)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import column_fields

LEVELS = 40


def _columns(cells):
    """A tropical-like column over ground of 0 to 900 m: (theta_m, exner, pressure, qv, zgrid), ground up."""
    ground = np.linspace(0.0, 900.0, cells)
    faces = ground + (20000.0 - ground) * (np.arange(LEVELS + 1)[:, None] / LEVELS) ** 1.5
    middle = 0.5 * (faces[1:] + faces[:-1])
    temperature = np.maximum(300.0 - 6.8e-3 * middle, 200.0)
    pressure = np.empty_like(middle)
    below, height = 101325.0 * np.exp(-9.80616 * ground / (287.0 * 300.0)), ground
    for k in range(LEVELS):
        pressure[k] = below * np.exp(-9.80616 * (middle[k] - height) / (287.0 * temperature[k]))
        below, height = pressure[k], middle[k]
    vapour = 611.2 * np.exp(17.67 * (temperature - 273.15) / (temperature - 29.65))
    qv = 0.8 * 0.622 * vapour / (pressure - vapour)
    exner = (pressure / 1.0e5) ** (287.0 / 1004.5)
    theta_m = temperature / exner * (1.0 + 461.6 / 287.0 * qv)
    return tuple(a.astype(np.float32) for a in (theta_m, exner, pressure, qv, faces))


def _driver(cells, xp=np):
    theta_m, exner, pressure, qv, faces = (xp.asarray(a) for a in _columns(cells))
    base = pressure.astype(xp.float64) * 0.99
    return SimpleNamespace(atmosphere=SimpleNamespace(
        saved=SimpleNamespace(theta_m=theta_m, exner=exner, pressure_perturbation=pressure - base),
        reference=SimpleNamespace(pressure_base=base), vertical=SimpleNamespace(zgrid=faces),
        state=SimpleNamespace(scalars=xp.stack([qv * 0, qv]))))


def test_every_block_is_formed_from_its_own_columns(monkeypatch):
    monkeypatch.setattr(column_fields, "BLOCK_CELLS", 7)
    widths = []

    def form(xp, *, theta_m, exner, pressure, qv, zgrid):
        widths.append(pressure.shape[1])
        assert {a.dtype for a in (theta_m, exner, pressure, qv, zgrid)} == {np.dtype("f4")} and zgrid.shape[0] == LEVELS + 1
        return np.stack([pressure[0], zgrid[0], qv[0], theta_m[0]])

    driver = _driver(17)
    found = column_fields.fields(driver, ["qc", "qv"], cp=np, form=form)
    assert widths == [7, 7, 3] and tuple(found) == tuple(column_fields.FIELDS)
    np.testing.assert_allclose(found["mslp"], _columns(17)[2][0], rtol=1e-6)
    np.testing.assert_array_equal(found["cape"], _columns(17)[3][0])


def test_a_failure_never_stops_the_forecast_and_is_said_once(capsys):
    column_fields._said.clear()

    def form(xp, **columns):
        raise RuntimeError("no room")

    for _ in range(2):
        assert column_fields.fields(_driver(4), ["qc", "qv"], cp=np, form=form) == {}
    assert capsys.readouterr().err.count("no room") == 1


def test_a_partition_that_could_not_form_them_hands_the_same_names(monkeypatch):
    monkeypatch.setattr(column_fields, "fields", lambda *a, **k: {})
    handed = column_fields.rank_fields(_driver(4), ["qc", "qv"])
    assert tuple(handed) == tuple(column_fields.FIELDS) and all((v == column_fields.MISSING).all() for v in handed.values())
    monkeypatch.setenv(column_fields.ENV, "off")
    assert column_fields.rank_fields(_driver(4), ["qc", "qv"]) == {}


def test_the_names_and_units_are_mpas_own():
    from woof.hex.streams_v842 import field_definition
    for name, (units, described) in column_fields.FIELDS.items():
        attrs = field_definition(name)["attrs"]
        assert (attrs["units"], attrs["long_name"]) == (units, described)


@pytest.mark.gpu
def test_the_values_on_the_card():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("no card")
    driver = _driver(300, cp)
    found = column_fields.fields(driver, ["qc", "qv"], cp=cp)
    assert np.abs(found["mslp"] - 101325.0).max() < 400.0, "ground up to 900 m reduces to the sea-level pressure given"
    _, _, pressure, _, faces = _columns(300)
    middle = 0.5 * (faces[1:] + faces[:-1])
    expected = [np.interp(np.log(50000.0), np.log(pressure[::-1, c]), middle[::-1, c]) for c in range(300)]
    assert np.abs(found["height_500hPa"] - expected).max() < 30.0
    assert found["cape"].min() > 500.0 and found["cape"].max() < 8000.0 and np.isfinite(found["cin"]).all()
    # a last column that is no part of the forecast is missing and moves no other
    driver.atmosphere.saved.theta_m[:, -1] = 0
    again = column_fields.fields(driver, ["qc", "qv"], cp=cp)
    for name in column_fields.FIELDS:
        assert again[name][-1] == column_fields.MISSING
        np.testing.assert_array_equal(again[name][:-1], found[name][:-1])
