"""Ensemble percentiles and the members' gust never cost an hour its other products.

WHAT BREAKAGE THIS PREVENTS (fold check of 13 Dec 2026, L4 and L9): a gust raise or allocation failure inside a
member's history callback failed every member and the whole ensemble; a failed percentile reduction or drawing failed
the hour's whole product set; a two-member "10th percentile" was 0.9 min + 0.1 max. Each failure is injected here and
every other product file of the hour is shown byte-identical to the switch-off output. The gust and card-route
cases are tests/test_ensemble_percentile_containment_gpu.py.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from woof.ensemble.batch_products import PERCENTILE_LEVELS, PERCENTILE_MIN_MEMBERS, FieldProducts

DEFAULT_KINDS = ("mean", "spread", "min", "max", "prob", "paintball", "postage", "pmm", "spaghetti")
VALID = "2026-12-13_03:00:00"
NY, NX = 12, 16


def _ensbatch():
    from woof import rustwx
    try:
        renderer = rustwx.find_ensemble_product_renderer(None)
    except Exception:
        return None
    if renderer is None or rustwx.ensemble_percentile_unavailable(renderer) is not None:
        return None
    return renderer


def _requests(percentiles):
    levels = PERCENTILE_LEVELS if percentiles else ()
    return (FieldProducts("wind10", "m s-1", (10.0, 15.0), paintball=True, spaghetti=True, postage_stamp=True,
                          percentiles=levels),
            FieldProducts("rain_total", "mm", (1.0,), paintball=True, percentiles=levels))


def _files(root):
    """{relative path: sha256} of the hour's product NetCDF and every map."""
    root = Path(root)
    rows = {}
    for path in sorted(list((root / "d01" / "ensemble" / "products").glob("*.nc")) + list((root / "maps").rglob("*.png"))):
        rows[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return rows


def _hour(root, members, *, percentiles, renderer):
    """One complete hour through NativeDiagnosticSpool (the Rust CPU reducer and the Rust drawer)."""
    from woof.ensemble.batch_product_output import NativeDiagnosticSpool
    rng = np.random.default_rng(members)
    lat, lon = np.meshgrid(np.linspace(30, 40, NY, dtype=np.float32), np.linspace(-100, -88, NX, dtype=np.float32),
                           indexing="ij")
    spool = NativeDiagnosticSpool(root, members=members, requests=_requests(percentiles), latitude=lat,
                                  longitude=lon, renderer=renderer)
    fields = {"wind10": rng.uniform(0, 25, (members, NY, NX)).astype(np.float32),
              "rain_total": rng.gamma(0.6, 4.0, (members, NY, NX)).astype(np.float32)}
    spool.submit(fields, member_ids=tuple(range(members)), valid_time=VALID, array_module=np)
    row = spool.finish(VALID, available_bytes=0,
                       render_products=DEFAULT_KINDS + (("percentile",) if percentiles else ()))
    return _files(root), row


def _unavailable(row, product):
    return [r for r in row.get("product_availability", ()) if r.get("product") == product
            and r.get("status") == "unavailable"]


@pytest.fixture
def renderer():
    found = _ensbatch()
    if found is None:
        pytest.skip("no rw_ensbatch of this tree (one with the percentile token) on this host")
    return found


def test_five_members_draw_percentiles_and_keep_every_other_file_and_variable(tmp_path, renderer):
    off, _ = _hour(tmp_path / "off", PERCENTILE_MIN_MEMBERS, percentiles=False, renderer=renderer)
    on, row = _hour(tmp_path / "on", PERCENTILE_MIN_MEMBERS, percentiles=True, renderer=renderer)
    added = sorted(set(on) - set(off))
    assert added and all("/ens_pct" in name for name in added)
    assert {name.split("/")[2] for name in added} == {f"ens_pct{int(p)}_{field}" for p in PERCENTILE_LEVELS
                                                      for field in ("wind10", "rain_total")}
    shared = sorted(set(on) & set(off))
    assert set(off) <= set(on)
    assert [n for n in shared if on[n] != off[n]] == [n for n in shared if n.endswith(".nc")]
    assert not _unavailable(row, "percentile")
    # The percentile variables come after every switch-off variable: the switch-off file's whole data section is the
    # start of the switch-on file's, byte for byte (only the header in front of it grows).
    (off_nc,) = (tmp_path / "off" / "d01" / "ensemble" / "products").glob("*.nc")
    (on_nc,) = (tmp_path / "on" / "d01" / "ensemble" / "products").glob("*.nc")
    off_bytes, on_bytes = off_nc.read_bytes(), on_nc.read_bytes()
    lat = np.meshgrid(np.linspace(30, 40, NY, dtype=np.float32), np.linspace(-100, -88, NX, dtype=np.float32),
                      indexing="ij")[0].astype(">f4").tobytes()
    off_start, on_start = off_bytes.find(lat), on_bytes.find(lat)
    assert off_start > 0 and on_start >= off_start
    data = off_bytes[off_start:]
    assert on_bytes[on_start:on_start + len(data)] == data
    from woof import netcdf_bridge
    with netcdf_bridge.Dataset(off_nc) as a, netcdf_bridge.Dataset(on_nc) as b:
        names_off, names_on = list(a.variables), list(b.variables)
        assert names_on[:len(names_off)] == names_off
        assert all(name.endswith(("_percentile", "_percentiles")) for name in names_on[len(names_off):])


@pytest.mark.parametrize("members, drawn", [(PERCENTILE_MIN_MEMBERS - 1, False), (PERCENTILE_MIN_MEMBERS, True)])
def test_fewer_than_five_members_make_no_percentile(tmp_path, renderer, members, drawn):
    off, _ = _hour(tmp_path / "off", members, percentiles=False, renderer=renderer)
    on, row = _hour(tmp_path / "on", members, percentiles=True, renderer=renderer)
    if drawn:
        assert any("/ens_pct" in name for name in on)
        assert not _unavailable(row, "percentile")
    else:
        assert on == off, "four members: every file as the switch-off hour writes it"
        rows = _unavailable(row, "percentile")
        assert rows and all(r["reason"].startswith(f"fewer than {PERCENTILE_MIN_MEMBERS} members") for r in rows)
        assert {r["field"] for r in rows} == {"wind10", "rain_total"}
        assert {r["product"] for r in row["product_availability"] if r["status"] == "complete"} >= {"mean", "min", "max"}


def test_a_failed_percentile_reduction_keeps_the_switch_off_hour(tmp_path, renderer, monkeypatch):
    from woof import rustwx
    off, _ = _hour(tmp_path / "off", 6, percentiles=False, renderer=renderer)
    real = rustwx.reduce_ensemble_diagnostics

    def failing(*args, requests, **kwargs):
        if any(r.percentiles for r in requests):
            raise RuntimeError("injected percentile reduction failure")
        return real(*args, requests=requests, **kwargs)
    monkeypatch.setattr(rustwx, "reduce_ensemble_diagnostics", failing)
    on, row = _hour(tmp_path / "on", 6, percentiles=True, renderer=renderer)
    assert on == off
    rows = _unavailable(row, "percentile")
    assert rows and all("percentile reduction failed" in r["reason"] and "injected" in r["reason"] for r in rows)


def test_a_failed_percentile_drawing_keeps_the_switch_off_hour(tmp_path, renderer, monkeypatch):
    from woof import rustwx
    off, _ = _hour(tmp_path / "off", 6, percentiles=False, renderer=renderer)
    real = rustwx.run_ensemble_product_renderer

    def failing(renderer_path, frame, *, out_dir, products, **kwargs):
        if "percentile" in products:
            # A drawing that dies part way: one map written, then the failure.
            stray = Path(out_dir) / "d01" / "ens_pct10_wind10" / VALID[:10] / f"ens_pct10_wind10_{VALID.replace(':', '_')}.png"
            stray.parent.mkdir(parents=True, exist_ok=True)
            stray.write_bytes(b"partial")
            raise RuntimeError("injected percentile drawing failure")
        return real(renderer_path, frame, out_dir=out_dir, products=products, **kwargs)
    monkeypatch.setattr(rustwx, "run_ensemble_product_renderer", failing)
    on, row = _hour(tmp_path / "on", 6, percentiles=True, renderer=renderer)
    assert on == off, "NetCDF without the percentile variables, no partial percentile map, every other map the same"
    rows = _unavailable(row, "percentile")
    assert rows and all("percentile maps failed" in r["reason"] for r in rows)
    assert not (tmp_path / "on" / "maps" / "d01" / "ens_pct10_wind10").exists()
