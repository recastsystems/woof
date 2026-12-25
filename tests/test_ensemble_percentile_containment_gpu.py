"""The members' gust and the card route's percentiles never cost an hour its other products (GPU leg).

WHAT BREAKAGE THIS PREVENTS (fold check of 13 Dec 2026, L4): a gust raise or allocation failure inside a member's
history callback failed every member and the whole ensemble; a failed CUDA percentile reduction on the hex stage route
(gpu_replay) failed the hour's whole product set. Each failure is injected here and every other product file is shown
byte-identical to the switch-off output. The CPU-route cases are tests/test_ensemble_percentile_containment.py.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from test_ensemble_percentile_containment import (DEFAULT_KINDS, NX, NY, VALID, _ensbatch, _files, _requests,
                                                  _unavailable)

pytestmark = pytest.mark.gpu


# ---------------------------------------------------------------- the members' gust and the card route (GPU)

def _streamed_run(root, *, members=5, hours=3, **collector_options):
    """Synthetic members with full 3-D columns and no GUST row through HeadlineDiagnosticCollector."""
    import cupy as cp
    from woof import rustwx
    from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector
    ny, nx, nz = 20, 24, 24
    lat, lon = np.meshgrid(np.linspace(30, 40, ny, dtype=np.float32), np.linspace(-100, -88, nx, dtype=np.float32),
                           indexing="ij")
    start = datetime(2026, 12, 13, 0)
    collector = HeadlineDiagnosticCollector(root, members=members, renderer=Path(rustwx.find_renderer()),
                                            start_time=start, available_bytes=1 << 30, **collector_options)
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    hgt = (100 + 50 * np.sin(xx / 5)).astype(np.float32)
    levels = np.linspace(0, 15000, nz + 1, dtype=np.float32)
    middle = 0.5 * (levels[:-1] + levels[1:])[:, None, None]
    air = np.maximum(288.0 - 0.0068 * middle, 215.0)                          # K, over ground near 980 hPa
    pressure = 98000.0 * np.exp(-9.81 * middle / (287.0 * 0.5 * (air + 288.0)))
    phb = np.ascontiguousarray((levels[:, None, None] + hgt[None]) * np.float32(9.80665), dtype=np.float32)
    rain = np.zeros((members, ny, nx), np.float32)
    for hour in range(hours):
        for m in range(members):
            if hour:
                rain[m] += rng.gamma(0.6, 2.0, (ny, nx)).astype(np.float32)
            speed = (3 + m + rng.random((ny, nx))).astype(np.float32)
            shear = np.linspace(1.0, 4.0, nz, dtype=np.float32)[:, None, None]
            column = np.ones((1, ny, nx), np.float32)
            fields = {"U10": speed * 0.8, "V10": speed * 0.6, "T2": np.full((ny, nx), 285, np.float32),
                      "Q2": np.full((ny, nx), 0.006, np.float32), "PSFC": np.full((ny, nx), 98000, np.float32),
                      "RAINNC": rain[m].copy(),
                      "U": np.pad(speed * 0.8, ((0, 0), (0, 1)), mode="edge")[None] * shear,
                      "V": np.pad(speed * 0.6, ((0, 1), (0, 0)), mode="edge")[None] * shear,
                      "PH": np.zeros((nz + 1, ny, nx), np.float32), "PHB": phb, "HGT": hgt,
                      # The rows the gust and the severe fields are made from, a warmer and moister member each time.
                      "T": (air + 0.3 * m) * (1.0e5 / pressure) ** (2.0 / 7.0) * column - 300.0,
                      "P": np.zeros((nz, ny, nx), np.float32), "PB": pressure * column,
                      "QVAPOR": (0.008 + 0.001 * m) * np.exp(-middle / 2500.0) * column,
                      "UST": np.full((ny, nx), 0.4, np.float32), "HFX": np.full((ny, nx), 120.0, np.float32),
                      "QFX": np.full((ny, nx), 5.0e-5, np.float32),
                      "PBLH": (400 + 100 * m + 200 * rng.random((ny, nx))).astype(np.float32)}
            fields = {k: cp.asarray(np.ascontiguousarray(v, dtype=np.float32)) for k, v in fields.items()}
            collector.submit(state=None, streamed=SimpleNamespace(history_fields=lambda f=fields: f),
                             metadata={"XLAT": lat, "XLONG": lon}, refl_field=None,
                             valid_time=start + timedelta(hours=hour), grid_id=1, episode=0, member_id=m)
    collector.require_complete()
    collector.finish_run()
    manifest = json.loads((Path(root) / "d01" / "ensemble-manifest.json").read_text())
    return _files(root), manifest, collector


def _gust_files(files):
    return {name for name in files if "gust" in name.split("/")[-1] or name.endswith(".nc")}


@pytest.mark.gpu
@pytest.mark.parametrize("failure", ["raise", "allocation"])
def test_a_gust_failure_from_the_first_member_keeps_every_other_product(tmp_path, monkeypatch, failure):
    pytest.importorskip("cupy")
    if _ensbatch() is None:
        pytest.skip("no rw_ensbatch of this tree on this host")
    off, _, _ = _streamed_run(tmp_path / "off", gust=False)
    from woof.ensemble import gust as gust_module
    if failure == "raise":
        def diagnose(*args, **kwargs):
            raise ValueError("member gust needs staggered U, V, PH and PHB on the output grid (injected)")
        monkeypatch.setattr(gust_module, "diagnose", diagnose)
    else:
        from woof.ensemble.batch_storage import BatchArraySpec, BatchMemoryPlan
        monkeypatch.setattr(gust_module, "memory_plan", lambda shape: BatchMemoryPlan(
            (BatchArraySpec("gust:out", (1 << 20, 1 << 20), "shared"),), reserved_bytes=0))
    on, manifest, collector = _streamed_run(tmp_path / "on", gust=True)
    assert on == off, "every product file as the gust-off run writes it"
    assert collector.gust is False and collector.gust_unavailable
    assert "_gust_workspaces" not in collector.__dict__
    rows = [r for frame in manifest["frames"] for r in frame.get("product_availability", ())
            if r.get("field") == "gust" and r.get("status") == "unavailable"]
    assert rows and all("gust failed" in r["reason"] for r in rows)


@pytest.mark.gpu
def test_a_gust_failure_mid_run_drops_gust_from_that_hour_for_every_member(tmp_path, monkeypatch):
    pytest.importorskip("cupy")
    if _ensbatch() is None:
        pytest.skip("no rw_ensbatch of this tree on this host")
    off, _, _ = _streamed_run(tmp_path / "off", gust=False)
    from woof.ensemble import gust as gust_module
    real, calls = gust_module.diagnose, []

    def diagnose(*args, **kwargs):
        calls.append(1)
        if len(calls) == 5 + 3:     # hour 1, its third member: the first two of that hour have their gust
            raise ValueError("injected mid-run gust failure")
        return real(*args, **kwargs)
    monkeypatch.setattr(gust_module, "diagnose", diagnose)
    on, manifest, collector = _streamed_run(tmp_path / "on", gust=True)
    gust_maps = sorted(name for name in on if name.endswith(".png") and "_gust" in name)
    assert gust_maps and all("2026-12-13_00_00_00" in name for name in gust_maps), "gust only in the hour before"
    hour0 = [name for name in on if name.endswith("2026-12-13_00-00-00.nc")]
    same = {name: digest for name, digest in on.items() if name not in gust_maps and name not in hour0}
    assert same == {name: digest for name, digest in off.items() if name not in hour0}
    frames = {f["valid_time"]: f for f in manifest["frames"]}
    for valid in ("2026-12-13_01:00:00", "2026-12-13_02:00:00"):
        assert "gust" in frames[valid]["unavailable_fields"]
        assert any(r.get("field") == "gust" and r.get("status") == "unavailable"
                   for r in frames[valid]["product_availability"])
    assert "gust" in frames["2026-12-13_00:00:00"]["available_fields"]


@pytest.mark.gpu
def test_every_hour_has_the_severe_and_pressure_maps_and_a_failure_takes_only_them(tmp_path, monkeypatch):
    """The front door's whole path: member columns to maps (20 Dec 2026 list: an ensemble had none of these)."""
    pytest.importorskip("cupy")
    if _ensbatch() is None:
        pytest.skip("no rw_ensbatch of this tree on this host")
    from woof.ensemble import severe as severe_module
    off, _, _ = _streamed_run(tmp_path / "off", severe=False)
    on, manifest, _ = _streamed_run(tmp_path / "on")
    for field in ("mslp", "z500"):
        for product in ("mean", "spread", "min", "max", "paintball", "spaghetti", "postage"):
            assert sum(name.endswith(".png") and f"ens_{product}_{field}" in name for name in on) >= 3, (field, product)
    for frame in manifest["frames"]:
        assert set(severe_module.FIELDS) <= set(frame["available_fields"])
        undrawn = {r["field"] for r in frame["product_availability"] if r["status"] == "not drawn" and r["product"] == "all"}
        assert not undrawn & {"mslp", "z500"}
    of_severe = lambda name: any(f"_{field}" in name for field in severe_module.FIELDS)
    kept = {name: digest for name, digest in on.items() if name.endswith(".png") and not of_severe(name)}
    assert kept == {name: digest for name, digest in off.items() if name.endswith(".png")}

    def failed(*args, **kwargs):
        raise ValueError("injected")
    monkeypatch.setattr(severe_module, "diagnose", failed)
    broken, manifest, collector = _streamed_run(tmp_path / "broken")
    assert {n: d for n, d in broken.items() if n.endswith(".png")} == {n: d for n, d in off.items() if n.endswith(".png")}
    assert collector.severe is False and "injected" in collector.severe_unavailable
    rows = [r for frame in manifest["frames"] for r in frame["product_availability"] if r["field"] == "mucape"]
    assert rows and all(r["status"] == "unavailable" and "injected" in r["reason"] for r in rows)


@pytest.mark.gpu
def test_a_failed_card_percentile_reduction_keeps_the_switch_off_hour(tmp_path, monkeypatch):
    """The hex stage route (gpu_replay): the CUDA percentile kernel fails, every other file is the switch-off one."""
    cp = pytest.importorskip("cupy")
    renderer = _ensbatch()
    if renderer is None:
        pytest.skip("no rw_ensbatch of this tree on this host")
    from woof.ensemble import batch_products
    from woof.ensemble.batch_product_output import NativeDiagnosticSpool

    def hour(root, percentiles):
        rng = np.random.default_rng(3)
        lat, lon = np.meshgrid(np.linspace(30, 40, NY, dtype=np.float32), np.linspace(-100, -88, NX, dtype=np.float32),
                               indexing="ij")
        spool = NativeDiagnosticSpool(root, members=6, requests=_requests(percentiles), latitude=lat, longitude=lon,
                                      renderer=renderer, gpu_replay=True)
        fields = {"wind10": cp.asarray(rng.uniform(0, 25, (6, NY, NX)).astype(np.float32)),
                  "rain_total": cp.asarray(rng.gamma(0.6, 4.0, (6, NY, NX)).astype(np.float32))}
        spool.submit(fields, member_ids=tuple(range(6)), valid_time=VALID, array_module=cp)
        row = spool.finish(VALID, available_bytes=1 << 30, array_module=cp,
                           render_products=DEFAULT_KINDS + (("percentile",) if percentiles else ()))
        return _files(root), row
    off, _ = hour(tmp_path / "off", False)
    on_ok, _ = hour(tmp_path / "ok", True)
    assert any("/ens_pct" in name for name in on_ok)

    def kernel(xp):
        raise RuntimeError("injected CUDA percentile failure")
    monkeypatch.setattr(batch_products, "_percentile_kernel", kernel)
    on, row = hour(tmp_path / "on", True)
    assert on == off
    rows = _unavailable(row, "percentile")
    assert rows and all("percentile reduction failed" in r["reason"] for r in rows)
