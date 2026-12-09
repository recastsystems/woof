"""Dudhia shortwave on the (nz, ny, nx) fields in place (default, 3.0.12).

A Dudhia call with no cloud merge to make (no MYNN boundary-layer cloud, no cumulus, no shallow
cumulus cloud, no cumulus feedback) launches ``dudhia_sw_column`` on the bottom-up fields
through its strides instead of on transposed top-down copies.

THE BREAKAGE THIS PREVENTS
--------------------------
* A wrong stride or base: the in-place launch must give the column launch's heating (flipped
  back to bottom-up), SWDOWN and GSW word for word, on the WRF oracle's 82 columns under its
  four (SOLCON, swrad_scat, icloud) cases, laid out as one row and as two rows.
* The in-place path taken when a merge applies: the adapter must keep the column route when
  any of the four merges is configured.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

from woof.verify import dudhia_sw_oracle as do

NAMES = ("t", "p", "qv", "qc", "qr", "qi", "qs", "qg", "dz8w")


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("rows", (1, 2))
def test_in_place_launch_is_the_column_launch_word_for_word(rows):
    import cupy as cp
    from woof.core.dudhia import dudhia_shortwave_columns, dudhia_shortwave_levels

    inputs, _ = do.load_fixture()
    nz, ncol = inputs["t"].shape
    ny, nx = rows, ncol // rows
    use = ny * nx
    levels = [cp.asarray(np.ascontiguousarray(inputs[n][:, :use]).reshape(nz, ny, nx))
              for n in NAMES]
    columns = [cp.asarray(np.ascontiguousarray(inputs[n][::-1, :use].T)) for n in NAMES]
    exner = (0.7 + 0.3 * np.linspace(1.0, 0.0, nz, dtype=np.float32))[:, None]
    exner = np.broadcast_to(exner, (nz, use)).astype(np.float32)
    mu = inputs["coszen"][:use].astype(np.float32)
    albedo = inputs["albedo"][:use].astype(np.float32)
    for case in range(inputs["solcon"].size):
        kw = dict(solcon=float(inputs["solcon"][case]),
                  swrad_scat=float(inputs["swrad_scat"][case]),
                  icloud=int(inputs["icloud"][case]))
        heat_c, down_c, gsw_c = dudhia_shortwave_columns(
            *columns, cp.asarray(mu), cp.asarray(albedo),
            exner=cp.asarray(np.ascontiguousarray(exner[::-1].T)), **kw)
        heat_l, down_l, gsw_l = dudhia_shortwave_levels(
            *levels, cp.asarray(mu.reshape(ny, nx)), cp.asarray(albedo.reshape(ny, nx)),
            exner=cp.asarray(exner.reshape(nz, ny, nx)), **kw)
        want = cp.asnumpy(heat_c)[:, ::-1].T.reshape(nz, ny, nx)
        assert cp.asnumpy(heat_l).tobytes() == np.ascontiguousarray(want).tobytes(), case
        assert cp.asnumpy(down_l).tobytes() == cp.asnumpy(down_c).reshape(ny, nx).tobytes()
        assert cp.asnumpy(gsw_l).tobytes() == cp.asnumpy(gsw_c).reshape(ny, nx).tobytes()


@pytest.mark.parametrize("merge", ("mynn_bl_cloud", "cumulus", "shallow_cloud", "feedback"))
def test_the_adapter_keeps_the_column_route_when_a_merge_applies(merge):
    from woof.core.dudhia import in_place_applies

    plain = dict(cu_physics=0, shcu_physics=0, bl_pbl_physics=0, icloud_bl=0)
    assert in_place_applies(SimpleNamespace(**plain), {"cumulus_feedback": None}, icloud=1)
    cfg = SimpleNamespace(**plain)
    atmosphere = {"cumulus_feedback": None}
    if merge == "mynn_bl_cloud":
        cfg.bl_pbl_physics, cfg.icloud_bl = 5, 1
    elif merge == "cumulus":
        cfg.cu_physics = 3
    elif merge == "shallow_cloud":
        cfg.shcu_physics = 5
    else:
        atmosphere["cumulus_feedback"] = {}
    assert not in_place_applies(cfg, atmosphere, icloud=1)


@pytest.mark.gpu
@requires_gpu
def test_dudhia_adapter_in_place_equals_column_route_word_for_word(monkeypatch):
    from datetime import datetime
    from pathlib import Path
    import cupy as cp
    from woof.core import dudhia

    data = np.load(Path(__file__).resolve().parent / "fixtures" / "fast_physics_columns.npz")
    nz = data["theta"].shape[0]
    ny, nx = 4, 8
    sl = (slice(None), slice(0, ny), slice(0, nx))
    theta = cp.asarray(np.ascontiguousarray(data["theta"][sl], dtype=np.float32))
    exner = cp.asarray(np.ascontiguousarray(data["pii"][sl], dtype=np.float32))
    t = theta * exner
    p = cp.asarray(np.ascontiguousarray(data["pressure"][sl], dtype=np.float32))
    qv = cp.asarray(np.ascontiguousarray(data["qv"][sl], dtype=np.float32))
    qc = cp.asarray(np.ascontiguousarray(data["qc"][sl], dtype=np.float32))
    qr = cp.asarray(np.ascontiguousarray(data["qr"][sl], dtype=np.float32))
    qi = cp.asarray(np.ascontiguousarray(data["qi"][sl], dtype=np.float32))
    qs = cp.asarray(np.ascontiguousarray(data["qs"][sl], dtype=np.float32))
    qg = cp.asarray(np.ascontiguousarray(data["qg"][sl], dtype=np.float32))
    dz = cp.asarray(np.ascontiguousarray(data["dz"][sl], dtype=np.float32))
    albedo = cp.full((ny, nx), 0.20, dtype=cp.float32)
    atmosphere = {
        "temperature": t, "pressure": p, "qv": qv, "qc": qc, "qr": qr, "qi": qi, "qs": qs, "qg": qg, "exner": exner, "dz": dz,
        "cumulus_feedback": None,
    }
    fields = {"albedo": albedo, "glw": cp.full((ny, nx), 300.0, dtype=cp.float32)}
    state = SimpleNamespace(
        elapsed_seconds=0.0, qc=qc, qr=qr, qi=qi, qs=qs, qg=qg,
    )
    # Nonzero radt=12.0 exercises the 0.5*radt solar half-interval offset on BOTH routes.
    cfg = SimpleNamespace(
        cu_physics=0, shcu_physics=0, bl_pbl_physics=0, icloud_bl=0,
        radt=12.0, dt=18.0, solar_generation="wrf_480",
    )
    lat = np.full((ny, nx), 39.0, dtype=np.float32)
    lon = np.full((ny, nx), -98.0, dtype=np.float32)
    adapter = dudhia.DudhiaShortwaveRadiation(
        start_time=datetime(2024, 5, 21, 18, 0, 0),
        latitude_deg=lat, longitude_deg=lon,
    )
    assert dudhia.in_place_applies(cfg, atmosphere, icloud=adapter.icloud)
    out_ip = adapter(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)
    monkeypatch.setattr(dudhia, "in_place_applies", lambda *a, **k: False)
    out_col = adapter(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)
    for attr in ("rthratensw", "swdown", "gsw"):
        a = cp.asnumpy(getattr(out_ip, attr))
        b = cp.asnumpy(getattr(out_col, attr))
        assert np.isfinite(a).all() and float(np.abs(a).max()) > 0.0, attr
        assert a.tobytes() == b.tobytes(), attr
