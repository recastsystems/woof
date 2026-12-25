"""The legacy longwave radiation runs a column deeper than 128 layers.

The defect: its march kept four per-thread columns of 128 layers, so the US
3 km setup (HRRR-style physics, legacy RRTMG) refused more than 115 model
levels at the usual model top.  The columns are now compiled to the run's depth.
"""
from __future__ import annotations

import numpy as np
import pytest

from woof import physics_vertical_contract as contract
from woof.core import rrtmg_lw as lw
from test_rrtmg_legacy_wiring import (  # noqa: F401 - profile, env, adapter and baseline are fixtures
    START, _call, _env_from, _host_result, adapter, baseline, env, gpu_gate, profile)


def test_a_shallow_column_compiles_the_shipped_text_and_a_deep_one_only_a_larger_array():
    source = lw._gpu_source()
    assert lw._at_depth(source, contract.legacy_longwave_layer_tier(128)) == source
    deep = lw._at_depth(source, contract.legacy_longwave_layer_tier(129))
    changed = [(a, b) for a, b in zip(source.splitlines(), deep.splitlines(), strict=True) if a != b]
    assert set(changed) == {("#define RLW_MAXLAY 128", "#define RLW_MAXLAY 192")}


def test_the_name_released_hex_wheels_size_an_array_from_keeps_its_value():
    """woof hex 0.7.6 to 0.7.14 read ``rrtmg_lw.MAX_RADIATION_LAYERS``.  THE BREAKAGE THIS PREVENTS: at 1,280 each
    thread of their longwave takes 20,480 bytes of card stack instead of 2,048, about 3.4 GiB on a 24 GB card."""
    from woof.core import rrtmg_legacy
    assert lw.MAX_RADIATION_LAYERS == 128
    assert rrtmg_legacy.MAX_LONGWAVE_LAYERS == contract.MAX_LEGACY_LONGWAVE_LAYERS == 1280


def test_every_column_the_solver_admits_has_a_tier():
    for top in (100., 5_000., 26_000., 99_999.):
        for nz in (51, 116, 256, 1024):
            layers, _ = contract.legacy_radiation_layer_counts(nz, top)
            assert contract.legacy_longwave_layer_tier(layers) >= layers
    with pytest.raises(ValueError, match="1280"):
        contract.legacy_longwave_layer_tier(1281)


def test_the_deeper_columns_stack_is_priced():
    from dataclasses import replace
    from pathlib import Path

    from woof.core.preflight import kernel_local_frame_bytes
    from woof.experiment import VerticalConfig, load_experiment

    exp = load_experiment(Path(__file__).resolve().parents[1] / "examples" / "simulated_radar_bands.toml")

    def frame(nz):
        root = replace(exp.root, run=replace(exp.root.run, nz=nz, ra_lw_physics=4, ra_sw_physics=4,
                                             ra_rrtmg_variant="rrtmg_legacy"))
        eta = tuple(float(v) for v in np.linspace(1., 0., nz + 1))
        return kernel_local_frame_bytes(replace(
            exp, domains=(root,), vertical=VerticalConfig(eta_levels=eta, p_top=5000., hybrid_opt=2, etac=.2)
        ))["rrtmg_lw_legacy_chain"]

    assert frame(100) == 2048 and frame(116) == 2048 + 16 * 64


@gpu_gate
def test_the_deeper_module_gives_the_shipped_modules_radiation_word_for_word(adapter, env, baseline, monkeypatch):
    monkeypatch.setattr(lw, "legacy_longwave_layer_tier", lambda layers: 192)
    deeper = _host_result(_call(adapter, env))
    assert lw._LAYER_TIER == [192]
    for name, value in baseline.items():
        np.testing.assert_array_equal(deeper[name].view(np.uint32), value.view(np.uint32), err_msg=name)


@gpu_gate
def test_a_column_of_147_levels_runs_and_radiates_like_the_same_column_of_49(env, baseline):
    """Each layer of the fixture column cut in three: the same air, 172 radiation layers instead of 74."""
    from woof.core.rrtmg_legacy import RRTMGLegacyRadiation

    cuts, bundle = 3, dict(env.bundle)
    faces = bundle["p8w"]
    kte = bundle["kte"]
    where = np.arange(cuts * kte + 1) / cuts
    bundle["p8w"] = np.stack([np.interp(where, np.arange(kte + 1), row) for row in faces]).astype(np.float32)
    bundle["p3d"] = (0.5 * (bundle["p8w"][:, 1:] + bundle["p8w"][:, :-1])).astype(np.float32)
    bundle["dz8w"] = np.repeat(env.bundle["dz8w"] / cuts, cuts, axis=1).astype(np.float32)
    bundle["z_at_w"] = np.concatenate([np.zeros((len(faces), 1), np.float32),
                                       np.cumsum(bundle["dz8w"], axis=1, dtype=np.float32)], axis=1)
    for name in ("t3d", "pi3d", "qv", "qc", "qr", "qi", "qs", "qg", "effc", "effi", "effs"):
        bundle[name] = np.repeat(env.bundle[name], cuts, axis=1).astype(np.float32)
    bundle["fnm"], bundle["fnp"] = (np.full(cuts * kte, .5, np.float32) for _ in range(2))
    bundle["kte"] = cuts * kte
    deep = _env_from(bundle, env.sel, env.ny, env.nx, env.lat, env.lon)
    adapter = RRTMGLegacyRadiation(START, env.lat.reshape(env.ny, env.nx), env.lon.reshape(env.ny, env.nx),
                                   p_top=env.p_top)
    got = _host_result(_call(adapter, deep))
    layers, _ = contract.legacy_radiation_layer_counts(deep.nz, env.p_top)
    assert layers > 128 and lw._LAYER_TIER == [contract.legacy_longwave_layer_tier(layers)]
    # Clouds overlap by a random draw per layer, so clear columns are compared.
    clear = (env.bundle["qc"] + env.bundle["qi"] + env.bundle["qs"]).max(axis=1)[env.sel] == 0
    assert clear.sum() >= 3
    for name, close in (("olr", 6.), ("glw", 6.)):
        off = np.abs(got[name].ravel()[clear] - baseline[name].ravel()[clear])
        print(name, "clear-sky", baseline[name].ravel()[clear][:3], got[name].ravel()[clear][:3], "largest gap", off.max())
        assert np.isfinite(got[name]).all() and off.max() < close, name
    assert np.isfinite(got["rthratenlw"]).all()


@gpu_gate
def test_the_deeper_modules_stack_is_what_the_plan_prices(adapter, env, baseline):
    import cupy as cp
    from cupy.cuda import driver
    try:
        for tier in (192, 1280):
            lw._LAYER_TIER[0] = tier
            widest = max(driver.funcGetAttribute(driver.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, lw._gpu_kernel(name).ptr)
                         for name in ("rlw_rtrn_march_accum_ordered", "rlw_rtrn_march_coalesced", "rlw_rtrn_march_inline"))
            print("tier", tier, "march stack bytes", widest)
            assert widest <= 2048 + 16 * (tier - 128)
    finally:
        lw._bind_depth(128)
    del cp
