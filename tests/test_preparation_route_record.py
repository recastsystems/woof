"""A re-admitted preparation keeps its vertical-route record across a backend switch.

THE BREAKAGE (3.0.16 cut e10, R8 storm-scale rows): a paired start's
boundary source built its start time on one backend; the initial analysis
was re-admitted on its own price, the backend type switched, and the new
backend began an empty route record.  The streamed member's head then named
one vertical route and its seal two, so `woof go --roster` failed after a
whole forecast and every member ran twice.
"""
from types import SimpleNamespace

from woof.ingest import preprocess_backend as backend
from woof.ingest.bounded_cuda import BoundedCudaPreprocessBackend
from woof.ingest.preparation_price import price_preparation, SourceInventory

GIB = 1024**3
ROUTE = {"backend": "cuda", "column_levels": 34, "kernel_level_tier": 64,
         "reason": "the 34-level column (33 source levels plus the surface) fits the CUDA kernel's 64-level tier",
         "source_levels": 33}


def _price():
    from woof.config import RunConfig
    cfg = RunConfig(nx=1797, ny=1057, nz=50, dx=3000, dy=3000, dt=10, run_seconds=60,
                    ztop=20000, moist=True, terrain_opt=1, mp_physics=8)
    inventory = SourceInventory(levels=39, level_fields=11, surface_planes=29,
                                source_points=1799 * 1059, device_real_columns=True)
    return price_preparation("mapped", [cfg], inventory, platform="linux")


def _with_route(made):
    made.selection = {"requested": "cuda"}
    backend._record_vertical_route(made._vertical_routes, dict(ROUTE))
    return made


def test_a_switch_to_bounded_batches_keeps_the_routes_taken_before_it(monkeypatch):
    monkeypatch.setattr("woof.ingest.preparation_workers.host_available_bytes", lambda: 128 * GIB)
    monkeypatch.setattr("woof.ingest.boundary_stream.process_memory_bytes", lambda: (3 * GIB, 5 * GIB))
    before = _with_route(backend.CudaPreprocessBackend(host_workers=1))
    after = backend.admit_preparation(before, _price(), probe={"free_bytes": 31 * GIB, "total_bytes": 32 * GIB})
    assert isinstance(after, BoundedCudaPreprocessBackend)
    assert after._vertical_routes == [ROUTE]  # receipt()["vertical_interpolation"] is this list
    # One record: a route the new backend takes is the old one's too, as a head and its seal read it.
    after._vertical_routes.append({"source_levels": 50})
    assert before._vertical_routes is after._vertical_routes


def test_a_switch_to_the_full_device_keeps_the_routes_taken_before_it(monkeypatch):
    monkeypatch.setattr("woof.ingest.boundary_stream.process_memory_bytes", lambda: (3 * GIB, 5 * GIB))
    monkeypatch.setattr("woof.ingest.preparation_workers.host_available_bytes", lambda: 128 * GIB)
    from woof.ingest.preparation_price import price_preparation_floor
    from woof.config import RunConfig
    cfg = RunConfig(nx=700, ny=600, nz=50, dx=3000, dy=3000, dt=10, run_seconds=60,
                    ztop=20000, moist=True, terrain_opt=1, mp_physics=8)
    floor = price_preparation_floor("mapped", SimpleNamespace(domains=[SimpleNamespace(run=cfg)]))
    card = {"free_bytes": 22 * GIB, "total_bytes": 24 * GIB}
    bounded = backend.admit_preparation(_with_route(backend.CudaPreprocessBackend(host_workers=1)), floor, probe=card)
    assert isinstance(bounded, BoundedCudaPreprocessBackend)
    assert bounded._vertical_routes == [ROUTE]
    inventory = SourceInventory(levels=50, level_fields=11, surface_planes=29,
                                source_points=702 * 602, device_real_columns=True)
    price = price_preparation("mapped", [cfg], inventory, platform="linux")
    monkeypatch.setattr("woof.ingest.preparation_workers.host_available_bytes",
                        lambda: max(0, int(price.need_bytes) - int(price.terms["cuda_context"]) - GIB))
    assert price.need_bytes < card["free_bytes"]
    full = backend.admit_preparation(bounded, price, probe=card)
    assert type(full) is backend.CudaPreprocessBackend
    assert full._vertical_routes == [ROUTE]
    assert full._vertical_routes is bounded._vertical_routes
