"""A member that steps in tiles starts from its own spread, as the same member held whole on the card does.

Breakage these prevent (24 Dec 2026): the uniform-wind and surface-state recipes changed the state beside the tiles, which
no step reads. A member too large for its card stopped before its first step or ran unchanged under a receipt that said
"applied".
"""
from types import SimpleNamespace

import numpy as np
import pytest

WIND = {"kind": "uniform-wind", "amplitude": 0.5}
LAND = {"kind": "surface-state", "soil_moisture_scale": [0.8, 1.2], "sst_offset_k": [-1, 1]}


def _cupy():
    cp = pytest.importorskip("cupy", exc_type=ImportError)
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001
        pytest.skip("no CUDA device")
    return cp


def _start(seed=5, ny=6, nx=7, nz=4):
    """One small domain: ``{store key: float32 array}``."""
    rng = np.random.default_rng(seed)
    f32 = np.float32
    land = (rng.random((ny, nx)) > 0.4).astype(f32)
    total = rng.uniform(0.1, 0.4, (2, ny, nx)).astype(f32)
    store = {"state/u": rng.uniform(-15, 15, (nz, ny, nx + 1)), "state/v": rng.uniform(-15, 15, (nz, ny + 1, nx)),
             "fields/landmask": land, "fields/lakemask": np.zeros((ny, nx)), "fields/xice": np.zeros((ny, nx)),
             "fields/smois": total, "fields/sh2o": 0.5 * total, "fields/smfr3d": 0.5 * total,
             "fields/tsk": rng.uniform(280, 300, (ny, nx)), "fields/tsk_sea": rng.uniform(280, 300, (ny, nx)),
             "fields/hfx": np.zeros((ny, nx))}
    return {key: np.ascontiguousarray(value, dtype=f32) for key, value in store.items()}


def _state(arrays, move):
    fields = {key[7:]: move(value) for key, value in arrays.items() if key.startswith("fields/")}
    return SimpleNamespace(u=move(arrays["state/u"]), v=move(arrays["state/v"]), elapsed_seconds=0.0,
                           physics=SimpleNamespace(fields=fields, ruc_params=None))


def _model(state, case=None, ny=6, nx=7, nz=4):
    node = SimpleNamespace(cfg=SimpleNamespace(grid_id=1, run=SimpleNamespace(nx=nx, ny=ny, nz=nz)), state=state)
    return SimpleNamespace(walk_parent_first=lambda: iter((node,)), _prepared_by_grid_id={1: case})


def _callback(kind, record):
    from woof.ensemble.initial_perturbation import initial_perturbation_callback
    from woof.ensemble.surface_recipe import surface_initialization_callback
    if kind == "wind":
        return initial_perturbation_callback(WIND, member_id=3, seed=77, record=record)
    return surface_initialization_callback(SimpleNamespace(perturbation=LAND), member_id=3, seed=77, record=record)


def test_the_store_is_found_on_every_road_that_steps_in_tiles():
    from woof.ensemble.tiled_start import carrier_store
    store = {"state/u": 1}
    whole, case = SimpleNamespace(), SimpleNamespace(streamed_store=SimpleNamespace(store=store))
    assert carrier_store(whole) is None and carrier_store(whole, model=_model(whole), domain_id=1) is None
    assert carrier_store(whole, prepared_case=SimpleNamespace(streamed_store=None)) is None
    assert carrier_store(whole, prepared_case=case) is store
    assert carrier_store(whole, model=_model(whole, case), domain_id=1) is store
    # A stepper already attached owns the arrays, whatever the case still holds.
    live = {"state/u": 2}
    assert carrier_store(SimpleNamespace(_streamed_domain=SimpleNamespace(store=live)), prepared_case=case) is live


@pytest.mark.gpu
@pytest.mark.parametrize("home", ["main memory", "card"])
@pytest.mark.parametrize("road", ["store before its tiles", "attached tiles"])
@pytest.mark.parametrize("kind", ["wind", "land"])
def test_a_tiled_member_starts_with_the_words_of_the_whole_one(kind, road, home):
    cp = _cupy()
    arrays, receipts = _start(), []
    whole = _state(arrays, cp.asarray)
    _callback(kind, receipts.append)(model=_model(whole))
    store = {key: cp.asarray(value) if home == "card" else value.copy() for key, value in arrays.items()}
    beside = _state(arrays, cp.asarray)                  # as tall as the domain: nothing refused it
    if road == "attached tiles":
        beside._streamed_domain, case = SimpleNamespace(store=store), None
    else:
        case = SimpleNamespace(streamed_store=SimpleNamespace(store=store))
    start = _callback(kind, receipts.append)
    start(model=_model(beside, case))
    expected = {"state/u": whole.u, "state/v": whole.v, **{"fields/" + n: a for n, a in whole.physics.fields.items()}}
    changed = {key for key in arrays if not np.array_equal(cp.asnumpy(store[key]), arrays[key])}
    assert changed == ({"state/u", "state/v"} if kind == "wind" else
                       {"fields/smois", "fields/sh2o", "fields/smfr3d", "fields/tsk", "fields/tsk_sea"})
    for key, value in store.items():
        np.testing.assert_array_equal(cp.asnumpy(value).view(np.uint32), cp.asnumpy(expected[key]).view(np.uint32), key)
    assert receipts[0] == receipts[1] and receipts[1]["domains"][0]["applied"]
    start(model=_model(beside, case))                    # asked again at a rebuild: once is enough
    for key, value in store.items():
        np.testing.assert_array_equal(cp.asnumpy(value), cp.asnumpy(expected[key]), key)
