"""Noah mosaic and kim_tofd on the streamed and ranked roads.

Both used to be refused there for one shared cause: a tile buffer or rank
slab is built by ``prepared_tile_state_factory`` on neutral geography with
no initialization door run on it, so it held no Noah land-use tiles (only
the doors build them from LANDUSEF) and the geography gather had no VAR
plane for the revised MM5 form drag.  The factory now builds the tiles with
the door's own builder and the gather carries ``sfclay/varf``; these tests
fail on 3.0.9 (the refusals) and pass with the fix.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conftest import requires_gpu


# --------------------------------------------------------------- CPU doors

def test_the_streamed_road_no_longer_refuses_mosaic():
    from woof.core.streaming import StreamingRefused, attach
    cfg = SimpleNamespace(grid_id=3, slope_rad=0, sf_surface_mosaic=1)
    # Past the old refusal, to attach's own "does not stream" check.
    with pytest.raises(StreamingRefused, match="does not stream"):
        attach(None, cfg, SimpleNamespace(stream=False), tile_state_factory=None)


def test_the_ranked_road_no_longer_refuses_mosaic():
    from woof.core.devices import validate_ranked_physics
    validate_ranked_physics(SimpleNamespace(grid_id=2, chem_sets="", slope_rad=0,
                                            sf_surface_mosaic=1))


def test_slope_radiation_is_still_refused_on_ranks():
    from woof.core.devices import DevicesRefused, validate_ranked_physics
    with pytest.raises(DevicesRefused, match="slope_rad = 1"):
        validate_ranked_physics(SimpleNamespace(grid_id=2, chem_sets="", slope_rad=1,
                                                sf_surface_mosaic=1))


def test_the_physics_page_says_mosaic_streams_and_splits():
    """docs/public/PHYSICS.md told users a [tiles] domain refuses mosaic."""
    from pathlib import Path
    text = " ".join((Path(__file__).resolve().parents[1] / "docs" / "public"
                     / "PHYSICS.md").read_text(encoding="utf-8").split())
    assert "a domain that streams through `[tiles]`, are refused" not in text
    assert ("A domain that streams through `[tiles]` or splits through "
            "`[devices]` runs mosaic") in text


# --------------------------------------------------------------- GPU proofs

def _fractions(cfg, lucats, seed=7):
    rng = np.random.default_rng(seed)
    f = rng.random((lucats, cfg.ny, cfg.nx)).astype(np.float32) ** 4
    return (f / f.sum(axis=0, keepdims=True)).astype(np.float32)


def _attach_domain_mosaic(state, cfg):
    from woof.core.noah_mosaic_door import attach_noah_mosaic_to_driver
    driver = state.physics
    params = driver.noah_params
    lu = str(params.lutype).strip()
    ids = {"MODIFIED_IGBP_MODIS_NOAH": dict(ISURBAN=13, ISICE=15, ISWATER=17, ISLAKE=21),
           "USGS": dict(ISURBAN=1, ISICE=24, ISWATER=16, ISLAKE=-1)}[lu]
    attach_noah_mosaic_to_driver(
        driver, cfg, landusef=_fractions(cfg, int(params.lucats)),
        processed=True, landuse_attrs={"MMINLU": lu, **ids},
        fractional_seaice=False)


def _install_domain_inputs(monkeypatch, *, mosaic, tofd):
    """The full-domain fixture gets the door's tiles and a VAR plane; tile
    buffers and slabs (built with lsm_cold_start=False) get only what the
    factory itself builds."""
    from tilestream import harness

    original = harness.make_physics_state

    def build(cfg, *args, geography=None, **kwargs):
        domain = "lsm_cold_start" not in kwargs
        if domain and tofd and "terrain_drag_static" not in kwargs:
            j, i = np.indices((cfg.ny, cfg.nx), dtype=np.float32)
            kwargs["terrain_drag_static"] = {
                "HGT_M": np.asarray(geography.terrain, dtype=np.float32),
                "VAR": (40.0 + 3.0 * i + 5.0 * j).astype(np.float32)}
        state, drv = original(cfg, *args, geography=geography, **kwargs)
        if domain and mosaic:
            _attach_domain_mosaic(state, cfg)
        return state, drv

    monkeypatch.setattr(harness, "make_physics_state", build)


def _cfg(*, mosaic, tofd):
    from tilestream.ranks_gate import config
    cfg = replace(config(128, 104, 20), dx=3000.0, dy=3000.0)
    if mosaic:
        cfg = replace(cfg, sf_surface_mosaic=1, mosaic_cat=3)
    if tofd:
        cfg = replace(cfg, sf_sfclay_physics=1, kim_tofd=True)
    return cfg


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("mosaic,tofd", [(1, False), (0, True), (1, True)])
def test_factory_buffers_carry_the_domain_tiles_and_var(monkeypatch, mosaic, tofd):
    import cupy as cp
    from woof.core import streaming
    from woof.core.devices import DeviceOptions
    from tilestream import driver, gather, harness

    _install_domain_inputs(monkeypatch, mosaic=mosaic, tofd=tofd)
    cfg = _cfg(mosaic=mosaic, tofd=tofd)
    geo = harness.make_geography(cfg, terrain=True, periodic_faces=False)
    state, _ = harness.make_physics_state(cfg, 4242, geography=geo)
    # attach primes the domain's lazy carriers (the refl_10cm slot among
    # them) before it fills the store, and the factory primes every buffer
    # the same way, so the domain here is primed as attach primes it.
    streaming.prime_lazy_carriers(state, cfg)
    take = streaming.streamed_store_inventory()
    domain = {k: cp.asnumpy(a) for k, a in take(state).items()}
    geography = driver.geography_store(state, host=True)
    if tofd:
        assert "sfclay/varf" in geography
    factory = streaming.prepared_tile_state_factory(state, cfg)
    options = DeviceOptions(count=4, grid=(2, 2), ids=(0, 0, 0, 0))
    for window in streaming.ranked_specs(cfg, options, halo=9):
        tile = factory(harness.tile_config(cfg, window.cnx, window.cny))
        if mosaic:
            assert tile.physics.noah_mosaic == state.physics.noah_mosaic
        got = take(tile)
        assert set(got) == set(domain)
        for key, value in got.items():
            assert value.dtype == domain[key].dtype, key
            assert value.shape[:-2] == domain[key].shape[:-2], key
        driver._pin_scheme_geography(tile)
        gather.gather_tile(geography, tile, window,
                           inventory_fn=driver.geography_inventory, nz=cfg.nz)
        gather.gather_tile(domain, tile, window, allow_pageable=True,
                           inventory_fn=take, nz=cfg.nz)
        cp.cuda.runtime.deviceSynchronize()
        rows = slice(window.cj0, window.cj0 + window.cny)
        cols = slice(window.ci0, window.ci0 + window.cnx)
        if tofd:
            assert (cp.asnumpy(tile.physics.sfclay_varf).tobytes()
                    == geography["sfclay/varf"][rows, cols].tobytes())
        if mosaic:
            for name in ("landusef2", "mosaic_cat_index", "tsk_mosaic", "tslb_mosaic"):
                key = next(k for k in domain if k.endswith(name))
                assert (cp.asnumpy(got[key]).tobytes()
                        == np.ascontiguousarray(domain[key][..., rows, cols]).tobytes()), name
        del tile


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("mosaic,tofd", [(1, False), (0, True), (1, True)])
def test_ranked_forecast_with_mosaic_and_form_drag_is_byte_identical(monkeypatch, mosaic, tofd):
    import cupy as cp
    from woof.core import noah_mosaic, physics as physics_module
    from tilestream.ranks_gate import integrate

    _install_domain_inputs(monkeypatch, mosaic=mosaic, tofd=tofd)
    cfg = _cfg(mosaic=mosaic, tofd=tofd)
    calls = {"mosaic": 0, "tofd": 0}
    launch = noah_mosaic.launch_noah_mosaic

    def counted(*args, **kwargs):
        calls["mosaic"] += 1
        return launch(*args, **kwargs)

    monkeypatch.setattr(noah_mosaic, "launch_noah_mosaic", counted)
    original_sfclay = physics_module.launch_sfclay

    def counted_sfclay(*args, **kwargs):
        if kwargs.get("varf") is not None:
            calls["tofd"] += 1
        return original_sfclay(*args, **kwargs)

    monkeypatch.setattr(physics_module, "launch_sfclay", counted_sfclay)
    count = cp.cuda.runtime.getDeviceCount()
    result = integrate(cfg, grid=(2, 2), devices=list(range(min(2, count))),
                       mode="threads", nsteps=4, wind=15.0, change_live=False)
    assert result["differing"] == []
    assert result["resident_digest"] == result["ranked_digest"]
    # The schemes really ran on the resident reference and on every rank.
    if mosaic:
        assert calls["mosaic"] >= 4 * (1 + 4)
    if tofd:
        assert calls["tofd"] >= 4 * (1 + 4)


class _ResidentBundle:
    """ranks_gate's prepare hook: the store bundle comes from
    ``streaming.resident_ranked_bundle`` (the offline child's road onto the
    ranked builder) instead of the gate's own construction."""

    def __call__(self, state, cfg):
        return None

    def store_bundle(self, state, cfg, boundaries, geography):
        from woof.core import streaming
        return streaming.resident_ranked_bundle(
            state, cfg, boundaries=boundaries, slab_rows=16)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("mosaic", [0, 1])
def test_a_resident_domain_reaches_the_ranked_road_byte_identically(monkeypatch, mosaic):
    """The offline child's [devices] road: a domain built whole on one card,
    handed to the ranked builder through resident_ranked_bundle, steps as
    slabs byte for byte like the resident domain (carriers, digest and the
    joined history frame)."""
    import cupy as cp
    from tilestream.ranks_gate import integrate

    _install_domain_inputs(monkeypatch, mosaic=mosaic, tofd=False)
    cfg = _cfg(mosaic=mosaic, tofd=False)
    count = cp.cuda.runtime.getDeviceCount()
    result = integrate(cfg, grid=(1, 2), devices=list(range(min(2, count))),
                       mode="threads", nsteps=4, wind=15.0, change_live=False,
                       prepare=_ResidentBundle())
    assert result["differing"] == []
    assert result["history_differing"] == []
    assert result["resident_digest"] == result["ranked_digest"]
