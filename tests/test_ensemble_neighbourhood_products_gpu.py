"""GPU NMEP and LPMM against the numpy referee (woof.da.enprod), word for word.

The referee is the CPU enprod suite, kept outside every run path: its NMEP is
``exceedance_probability(radius_cells=...)`` and its PMM is Ebert's exact
flat-index algorithm. A localized PMM at a point is that PMM restricted to the
in-domain disc around the point, read at the point.
"""

import numpy as np
import pytest

from conftest import requires_gpu
from woof.da import enprod
from woof.ensemble.batch_products import (FieldProducts, neighbourhood_cells,
    prepare_product_frame, reduce_neighbourhood, write_product_frame)

pytestmark = [pytest.mark.gpu, requires_gpu]


def _stack(members, ny, nx, *, seed, quantum=None, hole=True):
    rng = np.random.default_rng(seed)
    values = rng.gamma(1.2, 9.0, (members, ny, nx)).astype(np.float32) - 5.0
    if quantum:
        values = (np.round(values / quantum) * quantum).astype(np.float32)
    if hole:
        # Outside a mesh the lattice is NaN for every member, as rw_mpas_convert writes it.
        yy, xx = np.mgrid[:ny, :nx]
        outside = (yy - ny / 2) ** 2 / (ny / 2) ** 2 + (xx - nx / 2) ** 2 / (nx / 2) ** 2 > 1.0
        values[:, outside] = np.nan
    return values


def referee_lpmm(stack, radius_cells):
    """Ebert PMM over each point's clipped disc, read at the point (numpy, slow). Echo below 0 dBZ counts as 0."""
    stack = np.maximum(stack, np.float32(0))
    members, ny, nx = stack.shape
    out = np.full((ny, nx), np.nan)
    reach = int(np.floor(radius_cells))
    offsets = enprod.disc_offsets(radius_cells)
    for y in range(ny):
        for x in range(nx):
            if not np.isfinite(stack[:, y, x]).all():
                continue
            y0, y1 = max(0, y - reach), min(ny, y + reach + 1)
            x0, x1 = max(0, x - reach), min(nx, x + reach + 1)
            window = np.full((members, y1 - y0, x1 - x0), np.nan)
            for dy, dx in offsets:
                yy, xx = y + dy, x + dx
                if 0 <= yy < ny and 0 <= xx < nx and np.isfinite(stack[:, yy, xx]).all():
                    window[:, yy - y0, xx - x0] = stack[:, yy, xx]
            out[y, x] = enprod.probability_matched_mean(window, tie_rule="flat-index")[y - y0, x - x0]
    return out


@pytest.mark.parametrize("members,radius_km", [(1, 9.0), (5, 7.5), (14, 13.4), (14, 40.0)])
def test_nmep_equals_the_numpy_referee(members, radius_km):
    import cupy as cp
    values = _stack(members, 23, 31, seed=members)
    request = FieldProducts("refl", "dBZ", (5.0, 20.0, 35.0), comparison="gt",
                            nmep_km=(radius_km, 3.0), grid_spacing_m=3000)
    (radius_cells, small), _ = neighbourhood_cells(request)
    device = cp.asarray(values)
    before = device.get().tobytes()
    got = reduce_neighbourhood(device, request, cp)["refl:nmep"].get()
    assert device.get().tobytes() == before
    for r, cells in enumerate((radius_cells, small)):
        for t, threshold in enumerate(request.thresholds):
            want = enprod.exceedance_probability(values, threshold, radius_cells=cells)
            complete = np.isfinite(values).all(axis=0)
            want = np.where(complete, want, np.nan).astype(np.float32)
            assert np.array_equal(got[r, t], want, equal_nan=True), (r, t)


def test_nmep_takes_any_number_of_thresholds():
    # More thresholds than one launch counts are reduced in blocks; no threshold cap.
    import cupy as cp
    values = _stack(4, 15, 18, seed=17)
    thresholds = tuple(float(t) for t in range(-4, 36, 2))
    assert len(thresholds) == 20
    request = FieldProducts("refl", "dBZ", thresholds, comparison="gt", nmep_km=(9.0, 4.0), grid_spacing_m=3000)
    got = reduce_neighbourhood(cp.asarray(values), request, cp)["refl:nmep"].get()
    assert got.shape == (2, 20, 15, 18)
    complete = np.isfinite(values).all(axis=0)
    for r, cells in enumerate(neighbourhood_cells(request)[0]):
        for t, threshold in enumerate(thresholds):
            want = enprod.exceedance_probability(values, threshold, radius_cells=cells)
            want = np.where(complete, want, np.nan).astype(np.float32)
            assert np.array_equal(got[r, t], want, equal_nan=True), (r, t)


@pytest.mark.parametrize("relation", ["ge", "gt", "le", "lt"])
def test_nmep_is_any_member_event_in_the_disc(relation):
    import cupy as cp
    values = _stack(6, 17, 19, seed=11, quantum=5.0)
    request = FieldProducts("refl", "dBZ", (10.0, 15.0), comparison=relation,
                            nmep_km=(10.0,), grid_spacing_m=3000)
    got = reduce_neighbourhood(cp.asarray(values), request, cp)["refl:nmep"].get()
    compare = {"ge": np.greater_equal, "gt": np.greater, "le": np.less_equal, "lt": np.less}[relation]
    offsets = enprod.disc_offsets(10.0 / 3.0)
    members, ny, nx = values.shape
    for t, threshold in enumerate(request.thresholds):
        for y in range(ny):
            for x in range(nx):
                if not np.isfinite(values[:, y, x]).all():
                    assert np.isnan(got[0, t, y, x])
                    continue
                hits = 0
                for member in range(members):
                    hits += any(0 <= y + dy < ny and 0 <= x + dx < nx
                                and np.isfinite(values[member, y + dy, x + dx])
                                and compare(values[member, y + dy, x + dx], threshold)
                                for dy, dx in offsets)
                assert got[0, t, y, x] == np.float32(hits / members)


def test_nmep_never_falls_as_the_radius_grows():
    import cupy as cp
    values = _stack(9, 21, 25, seed=5)
    request = FieldProducts("refl", "dBZ", (20.0, 35.0), nmep_km=(3.0, 9.0, 15.0, 40.0),
                            grid_spacing_m=3000)
    got = reduce_neighbourhood(cp.asarray(values), request, cp)["refl:nmep"].get()
    finite = np.isfinite(got[0])
    assert np.all(np.diff(got[:, finite], axis=0) >= 0)


@pytest.mark.parametrize("members,radius_km,quantum", [(1, 12.0, None), (5, 10.0, None),
                                                        (14, 13.4, 2.5), (6, 60.0, 5.0)])
def test_lpmm_equals_the_numpy_referee(members, radius_km, quantum):
    import cupy as cp
    values = _stack(members, 19, 23, seed=40 + members, quantum=quantum)
    request = FieldProducts("refl", "dBZ", lpmm_km=radius_km, grid_spacing_m=3000)
    _, cells = neighbourhood_cells(request)
    got = reduce_neighbourhood(cp.asarray(values), request, cp)["refl:lpmm"].get()
    want = referee_lpmm(values, cells).astype(np.float32)
    assert np.array_equal(got, want, equal_nan=True)


def test_lpmm_over_the_whole_domain_is_the_global_pmm():
    import cupy as cp
    values = _stack(7, 13, 16, seed=3, hole=False)
    request = FieldProducts("refl", "dBZ", lpmm_km=3000.0, grid_spacing_m=3000)
    got = reduce_neighbourhood(cp.asarray(values), request, cp)["refl:lpmm"].get()
    counted = np.maximum(values, np.float32(0))
    want = enprod.probability_matched_mean(counted, tie_rule="flat-index").astype(np.float32)
    assert np.array_equal(got, want)
    # Every LPMM value is a member value from its own neighbourhood.
    assert np.isin(got, counted).all()


def test_lpmm_with_unequal_member_weights_is_refused_by_name():
    import cupy as cp
    values = cp.asarray(_stack(3, 8, 9, seed=1))
    request = FieldProducts("refl", "dBZ", lpmm_km=9.0, grid_spacing_m=3000)
    with pytest.raises(ValueError, match="LPMM with unequal member weights"):
        reduce_neighbourhood(values, request, cp, member_weights=(1.0, 2.0, 1.0))


def test_weighted_nmep_uses_member_mass():
    import cupy as cp
    values = _stack(3, 8, 9, seed=2, hole=False)
    request = FieldProducts("refl", "dBZ", (10.0,), comparison="gt", nmep_km=(6.0,), grid_spacing_m=3000)
    weights = (1.0, 2.0, 5.0)
    got = reduce_neighbourhood(cp.asarray(values), request, cp, member_weights=weights)["refl:nmep"].get()
    events = np.stack([enprod.exceedance_probability(values[m:m + 1], 10.0, radius_cells=2.0)
                       for m in range(3)])
    want = (np.asarray(weights)[:, None, None] * events).sum(axis=0) / sum(weights)
    assert np.allclose(got[0, 0], want, rtol=0, atol=1e-7)


def test_resident_frame_reduces_and_writes_the_neighbourhood_planes(tmp_path):
    import cupy as cp
    from netCDF4 import Dataset
    values = _stack(4, 12, 14, seed=8)
    request = FieldProducts("refl", "dBZ", (20.0, 35.0), paintball=True,
                            nmep_km=(9.0,), lpmm_km=12.0, grid_spacing_m=3000)
    frame = prepare_product_frame({"refl": cp.asarray(values)}, (request,), available_bytes=1 << 26)
    outputs = frame()
    direct = reduce_neighbourhood(cp.asarray(values), request, cp)
    assert np.array_equal(outputs["refl:nmep"].get(), direct["refl:nmep"].get(), equal_nan=True)
    assert np.array_equal(outputs["refl:lpmm"].get(), direct["refl:lpmm"].get(), equal_nan=True)
    receipt = frame.receipt()
    assert receipt["neighbourhood"]["refl"]["nmep_km"] == [9.0]
    lat, lon = np.mgrid[30:31:12j, -90:-89:14j].astype(np.float32)
    path = write_product_frame(tmp_path / "frame.nc", frame, valid_time="2026-12-07_06:00:00",
                               latitude=lat, longitude=lon)
    with Dataset(path) as data:
        assert data["refl_nmep"].dimensions == ("refl_nmep_radius", "refl_threshold", "south_north", "west_east")
        assert list(data["refl_nmep_radius_km"][:]) == [9.0]
        assert data["refl_nmep"].comparison == "ge"
        assert data["refl_lpmm"].lpmm_radius_km == 12.0
        assert np.array_equal(np.ma.filled(data["refl_lpmm"][:], np.nan), direct["refl:lpmm"].get(), equal_nan=True)


def test_plain_frame_writes_no_neighbourhood_variables(tmp_path):
    import cupy as cp
    from netCDF4 import Dataset
    values = _stack(3, 6, 7, seed=9)
    frame = prepare_product_frame({"refl": cp.asarray(values)}, (FieldProducts("refl", "dBZ", (35.0,)),),
                                  available_bytes=1 << 24)
    frame()
    assert "neighbourhood" not in frame.receipt()
    lat, lon = np.mgrid[30:31:6j, -90:-89:7j].astype(np.float32)
    with Dataset(write_product_frame(tmp_path / "plain.nc", frame, valid_time="t", latitude=lat,
                                     longitude=lon)) as data:
        assert not any("nmep" in name or "lpmm" in name for name in data.variables)


def _spool_renderer():
    import os
    from pathlib import Path
    from woof import rustwx
    renderer = (Path(os.environ["WOOF_ENSEMBLE_RENDERER"]) if "WOOF_ENSEMBLE_RENDERER" in os.environ
                else rustwx.find_renderer())
    if renderer is None:
        pytest.fail("the neighbourhood map gate needs the built native ensemble renderer")
    return renderer


@pytest.mark.parametrize("gpu_replay", [False, True])
def test_spool_reduces_and_draws_nmep_and_lpmm_maps(tmp_path, gpu_replay):
    import cupy as cp
    from PIL import Image
    from woof.ensemble.batch_product_output import NativeDiagnosticSpool
    values = _stack(5, 24, 28, seed=21)
    latitude = np.broadcast_to(np.linspace(41, 42, 24, dtype=np.float32)[:, None], (24, 28)).copy()
    longitude = np.broadcast_to(np.linspace(-76, -74.7, 28, dtype=np.float32), (24, 28)).copy()
    request = FieldProducts("refl", "dBZ", (20.0, 35.0), paintball=True, nmep_km=(12.0,), lpmm_km=15.0,
                            grid_spacing_m=3000)
    spool = NativeDiagnosticSpool(tmp_path, members=5, requests=(request,), latitude=latitude,
                                  longitude=longitude, renderer=_spool_renderer(), tile_rows=5,
                                  gpu_replay=gpu_replay)
    spool.submit({"refl": cp.asarray(values[:3])}, member_ids=(0, 1, 2), valid_time="2026-12-07_06:00:00")
    spool.submit({"refl": cp.asarray(values[3:])}, member_ids=(3, 4), valid_time="2026-12-07_06:00:00")
    row = spool.finish("2026-12-07_06:00:00", available_bytes=1 << 27,
                       **({"array_module": cp} if gpu_replay else {}))
    maps = [path for path in row["maps"] if "nmep" in path or "lpmm" in path]
    assert sorted(path.split("/")[2] for path in maps) == [
        "ens_lpmm_refl", "ens_nmep_refl_ge_20_r12km", "ens_nmep_refl_ge_35_r12km"]
    for relative in maps:
        with Image.open(spool.root / relative) as picture:
            picture.verify()
    kinds = {entry["product"] for entry in row["product_availability"]}
    assert {"nmep", "lpmm"} <= kinds
    from netCDF4 import Dataset
    direct = reduce_neighbourhood(cp.asarray(values), request, cp)
    with Dataset(spool.root / row["products"][0]) as data:
        assert np.array_equal(np.ma.filled(data["refl_nmep"][:], np.nan), direct["refl:nmep"].get(), equal_nan=True)
        assert np.array_equal(np.ma.filled(data["refl_lpmm"][:], np.nan), direct["refl:lpmm"].get(), equal_nan=True)


def test_spool_without_a_card_refuses_neighbourhood_by_name(tmp_path, monkeypatch):
    import cupy as cp
    from woof.ensemble.batch_product_output import NativeDiagnosticSpool
    values = _stack(3, 6, 7, seed=4)
    lat = np.broadcast_to(np.linspace(41, 42, 6, dtype=np.float32)[:, None], (6, 7)).copy()
    lon = np.broadcast_to(np.linspace(-76, -75, 7, dtype=np.float32), (6, 7)).copy()
    request = FieldProducts("refl", "dBZ", (35.0,), nmep_km=(9.0,), lpmm_km=15.0, grid_spacing_m=3000)
    spool = NativeDiagnosticSpool(tmp_path, members=3, requests=(request,), latitude=lat, longitude=lon,
                                  renderer=_spool_renderer(), tile_rows=3)
    spool.submit({"refl": cp.asarray(values)}, member_ids=(0, 1, 2), valid_time="t1")
    monkeypatch.setattr(cp.cuda.runtime, "getDeviceCount", lambda: 0)
    with pytest.raises(RuntimeError, match="NMEP/LPMM for refl run on the GPU and this product process has none"):
        spool.finish("t1", available_bytes=1 << 26)
