"""Analytic controls for the paired history spectra."""
from datetime import datetime

import numpy as np
import pytest

from tools.compare_agl_power import at_height, compare, radar_fields, spectrum, summarize


def test_unequal_vertical_brackets_and_nearest():
    heights = np.array([[[850, 730]], [[1050, 910]], [[1200, 1010]]])
    profile = 0.1 * heights - 90
    np.testing.assert_allclose(at_height(profile, heights, 1000), [[10, 10]])
    np.testing.assert_allclose(at_height(profile, heights, 1000, nearest=True), [[15, 11]])
    with pytest.raises(ValueError, match="bracket"):
        at_height(profile, heights, 1020)


def test_bulk_reflectivity_and_floor_order():
    height = np.array([900, 1100]).reshape(2, 1, 1)
    zero = np.zeros_like(height, dtype=float)
    p = 90000
    temp = 280
    rho = p / (287 * temp)
    # Construct a 40 dBZ rain layer from the exponential drop distribution.
    slope = (720 * 8e6 * 1e18 / 1e4) ** (1/7)
    q = np.pi * 1000 * 8e6 / (rho * slope**4)
    fields = dict(P=zero, PB=zero + p, T=zero + temp * (1e5/p)**(2/7) - 300,
                  QVAPOR=zero, QRAIN=np.array([0, q]).reshape(height.shape),
                  QSNOW=zero, QGRAUP=zero, REFL_10CM=zero + 60)
    result = radar_fields(fields.__getitem__, height, 1000)
    # The dry layer contributes -30 dBZ until after interpolation.
    np.testing.assert_allclose(result["bulk_dbz"], 5)
    np.testing.assert_allclose(result["rain_dbz"], 5)
    np.testing.assert_allclose(result["rain_kg_kg"], q/2)
    np.testing.assert_allclose(result["nearest_dbz"], 0)


def test_ring_means_scale_and_timing():
    y, x = np.indices((180, 180))
    short = np.cos(2 * np.pi * (x - 89.5) / 3)
    long = np.cos(2 * np.pi * (y - 89.5) / 30)
    power, variance = spectrum(short)
    assert np.argmax(power) == 59
    assert variance == pytest.approx(.5, abs=1e-6)
    signal = long + short
    twice = signal * 2 + x - 2 * y
    result = summarize([(signal, twice), (signal, signal)])
    assert result["wavelength_cells"] == [2, 3, 4]
    assert result["raw"][1] == pytest.approx(2.5)
    assert result["normalized"][1] == pytest.approx(1)
    # Reducing only the short wave must lower the normalized power.
    result = summarize([(signal, long + short * .5)])
    assert result["normalized"][1] == pytest.approx(.25, abs=1e-5)


def test_missing_native_field_never_mixes_products(tmp_path, monkeypatch):
    t = datetime(2023, 3, 31, 21, 20)
    ref, run = tmp_path / "ref", tmp_path / "run"
    xy = np.indices((60, 60)).astype(float)
    delta = 0.

    def sample(path, when, target, trim):
        assert when == t
        assert path.parent in (ref, run)
        values = {"bulk_dbz": np.sin(xy[0] * 2*np.pi/3)}
        if path.parent == run:
            values["native_dbz"] = np.full_like(xy[0], 60.)
            return 320., xy + delta, values
        return 320., xy, values

    monkeypatch.setattr("tools.compare_agl_power.sample", sample)
    result = compare(ref, run, [t], 2, 1000, 30)
    assert list(result["fields"]) == ["bulk_dbz"]
    assert result["fields"]["bulk_dbz"]["raw"][1] == pytest.approx(1)
    delta = .001
    with pytest.raises(ValueError, match="Grid mismatch"):
        compare(ref, run, [t], 2, 1000, 30)
