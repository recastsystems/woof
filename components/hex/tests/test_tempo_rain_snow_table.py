"""TP5 and the rain-snow collection table are one correction (woof.hex.mpasphys.rrfs.tempo_v303).

THE BREAKAGE THIS PREVENTS: hrrrv5's default ran TEMPO's corrected snow moments with the collection table built on the
flipped ones, so between 0 and -2.5 C rain and snow collected each other 14 per cent too fast."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys.rrfs import tempo_v303 as tempo

R = np.array([m * 10.0 ** e for e in range(-6, -2) for m in range(1, 10)] + [1e-2])
N0 = np.array([m * 10.0 ** e for e in range(6, 10) for m in range(1, 10)] + [1e10])
T = (-0.01, -5.0, -10.0, -15.0, -20.0, -25.0, -30.0, -35.0, -40.0)
SA = (5.065339, -0.062659, -3.032362, 0.029469, -0.000285, 0.31255, 0.000204, 0.003199, 0.0, -0.015952)
SB = (0.476221, -0.015896, 0.165977, 0.007468, -0.000141, 0.060366, 0.000079, 0.000594, 0.0, -0.003577)


def _fit(c, t, n):
    return (c[0] + c[1] * t + c[2] * n + c[3] * t * n + c[4] * t * t + c[5] * n * n + c[6] * t * t * n
            + c[7] * t * n * n + c[8] * t ** 3 + c[9] * n ** 3)


def rain_kept_by_snow(i, j, k, m):
    """Rain that large snow takes and keeps as snow (tmr_racs2), summed over both size distributions with the second
    moment r_s / am_s (Field et al. 2005 for the third)."""
    def bins(low, high, n=100):
        x = low * (high / low) ** (np.arange(n + 1) / n)
        return np.sqrt(x[1:] * x[:-1]), np.diff(x)
    dr, wr = bins(50e-6, 0.005)
    ds, ws = bins(300e-6, 0.02)
    am_r = math.pi * 1000 / 6
    vr = -0.1021 + 4.932e3 * dr - 0.9551e6 * dr ** 2 + 0.07934e9 * dr ** 3 - 0.002362e12 * dr ** 4
    vs = 60 * ds ** 0.55 * np.exp(-100 * ds)
    lam = (N0[k] * am_r * 6 / R[m]) ** 0.25
    rain = N0[k] * np.exp(-lam * dr) * wr
    second = R[i] / 0.069
    third = 10 ** _fit(SA, T[j], 3) * second ** _fit(SB, T[j], 3)
    q = second / third
    snow = second * q ** 3 * (490.6 * np.exp(-20.78 * q * ds)
                              + 17.46 * q ** 0.6357 * ds ** 0.6357 * np.exp(-3.29 * q * ds)) * ws
    mass = am_r * dr ** 3
    sweep = math.pi * 0.25 * 0.95 * (ds[None] + dr[:, None]) ** 2 * np.maximum(vr[:, None] - vs[None], 0)
    return float((sweep * snow[None] * rain[:, None] * mass[:, None] * (mass[:, None] <= 1.5 * 0.069 * ds[None] ** 2)).sum())


def _xp():
    return SimpleNamespace(asarray=np.asarray, float64=np.float64, float32=np.float32,
                           cuda=SimpleNamespace(get_current_stream=lambda: SimpleNamespace(synchronize=lambda: None)))


def _bound_table(monkeypatch, corrections, packed=False):
    """The table blob one real microphysics bind leaves on the session, from a blob of the marker -7."""
    from woof.hex import device_share
    size = sum(math.prod(shape) for _, shape in tempo.TABLE_LAYOUT)
    monkeypatch.setattr(tempo, "_session_tables", lambda *a: np.full(size, -7.0))
    monkeypatch.setattr(tempo, "_fast", lambda: False)
    monkeypatch.setattr(device_share, "shared_readonly", lambda key, build, cp=None: build())

    class Stop(Exception):
        pass

    class Provider:
        level, cp = 2, _xp()
        native = SimpleNamespace(build={})

        def __getitem__(self, name):
            raise Stop

    provider = Provider()
    flags = (True,) * len(tempo.CONFIG_ARGUMENTS)
    provider.tempo_v303_resources = {"tables": np.full(size, -7.0) if packed else None, "flags": flags}
    call = SimpleNamespace(options=dict.fromkeys(tempo.CONFIG_ARGUMENTS, True), corrections=corrections)
    with pytest.raises(Stop):
        tempo._bind_native_views(provider, call)
    return provider.tempo_v303_resources["tables"]


def _array(blob, name):
    offset = 0
    for item, shape in tempo.TABLE_LAYOUT:
        if item == name:
            return blob[offset:offset + math.prod(shape)].reshape(shape, order="F")[..., 0]
        offset += math.prod(shape)


@pytest.mark.parametrize("packed", (False, True))
def test_the_corrected_moments_bring_their_own_rain_snow_table(monkeypatch, packed):
    from woof import tempo_assets
    from pathlib import Path
    asset = tempo_assets.TEMPO_SNOW_MOMENTS_ASSET
    if not (Path(tempo_assets.tempo_table_root()) / tempo_assets.TEMPO_SNOW_MOMENTS_DIR / asset.filename).is_file():
        pytest.skip("the corrected rain-snow table is not on this machine")
    blob = _bound_table(monkeypatch, frozenset({"TP4", "TP5"}), packed)
    table = _array(blob, "tmr_racs2")
    for i, j, k, m in ((27, 0, 9, 27), (22, 1, 12, 24), (29, 0, 5, 28), (18, 2, 15, 20), (27, 6, 9, 27)):
        assert table[i, j, k, m] == pytest.approx(rain_kept_by_snow(i, j, k, m), rel=1e-9)
    # Nothing else in the blob moved, and a run without TP5 keeps the pinned build's words.
    assert int((blob != -7.0).sum()) == len(tempo.RAIN_SNOW_TABLES) * table.size
    assert (_bound_table(monkeypatch, frozenset({"TP4"}), packed) == -7.0).all()


def test_without_the_table_the_run_keeps_the_released_moments(monkeypatch):
    monkeypatch.setattr(tempo, "corrected_snow_table", lambda: None)
    assert tempo.live_corrections(("TP4", "TP5", "TP6")) == ("TP4", "TP6")
    assert (_bound_table(monkeypatch, frozenset({"TP4", "TP5"})) == -7.0).all()
    monkeypatch.setattr(tempo, "corrected_snow_table", lambda: "somewhere")
    assert tempo.live_corrections(("TP4", "TP5", "TP6")) == ("TP4", "TP5", "TP6")
