"""WOOF-ArWen+'s fused kernels solve the ordinary kernels' equations (``ARWEN_PLUS=1``, woof/core/arwen_plus.py).

The breakages these prevent: a fused kernel with a dropped term, a face on the wrong side or a boundary ring
treated otherwise passing as merely faster; a hand-written copy of a kernel without a correction the ordinary one
has had since (the gsd_41 boundary layer losing the water it lifts, correct-mode MY2); the scalars advected by
winds the upper-level limiter had already cut; and a land-model refusal lost because it was not read in its step.

Each fused launch runs beside the ordinary one on the same state.  The differences must be at rounding level and not
zero, so that the switch is seen to select the fused kernels.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]

SLOW = ("ARWEN_PLUS_ADVECTION", "ARWEN_PLUS_RK3_SLOW")


def _rel(a, b):
    import cupy as cp
    a, b = cp.asnumpy(a).astype(np.float64), cp.asnumpy(b).astype(np.float64)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-30))


def _parts(monkeypatch, *parts):
    from woof.core import arwen_plus
    monkeypatch.setattr(arwen_plus, "on", lambda part: part in parts)


@pytest.fixture(autouse=True)
def _fast_process(monkeypatch):
    from woof import numerics
    from woof.core import dycore
    if dycore.WRF_EXACT:
        pytest.skip("strict numerics refuses the switch")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")


_GARBAGE = """
extern "C" __global__ void fill_shared_memory(float value) {
    __shared__ float words[12000];
    volatile float* s = words;
    for (int n = threadIdx.x; n < 12000; n += blockDim.x) s[n] = value;
}
"""


@pytest.fixture
def unset_shared_memory_is_garbage(monkeypatch):
    """THE BREAKAGE THIS PREVENTS: a block's shared memory starts with whatever the last launch left there, so a fused
    kernel that reads a word it never wrote can agree with the ordinary one by luck.  With the advection's outer faces
    left unset this file passed on one card and failed on another, and a 300 x 300 forecast stopped on values out of
    range.  Every fused launch that uses shared memory here starts on NaN."""
    import cupy as cp
    from woof.core import arwen_plus_advection, arwen_plus_mixing, arwen_plus_rk3_slow
    fill = cp.RawModule(code=_GARBAGE).get_function("fill_shared_memory")
    launched = []

    def dirty(kernel):
        def launch(*args, **kwargs):
            fill((4096,), (256,), (np.float32(np.nan),))
            launched.append(kernel)
            return kernel(*args, **kwargs)
        return launch

    class Module:
        def __init__(self, module):
            self.module = module

        def get_function(self, name):
            return dirty(self.module.get_function(name))

    kernels = arwen_plus_advection._kernels
    monkeypatch.setattr(arwen_plus_advection, "_kernels", lambda device: tuple(dirty(k) for k in kernels(device)))
    for owner, name in ((arwen_plus_rk3_slow, "_module"), (arwen_plus_mixing, "_smag_module"),
                        (arwen_plus_mixing, "_diff6_module")):
        monkeypatch.setattr(owner, name, lambda *a, _real=getattr(owner, name), **k: Module(_real(*a, **k)))
    yield
    assert launched, "no fused launch was preceded by the fill"


def _state(seed=11, **changes):
    """Terrain, hybrid coordinate, map factors, Coriolis and water on a specified domain."""
    import cupy as cp
    from woof.verify.npref import random_acoustic_state
    state, cfg = random_acoustic_state(seed=seed, nz=12, ny=37, nx=45, hybrid_opt=2, hill_height=300.0,
                                       msf_amp=0.1, f_amp=1e-4, moist=True, mp_physics=8)
    rng = np.random.default_rng(5)
    for name, scale in {"qv": 1.2e-2, "qc": 5e-4, "qr": 3e-4, "qi": 1e-4, "qs": 2e-4, "qg": 1e-4}.items():
        getattr(state, name)[...] = cp.asarray(scale * rng.random(state.p.shape), dtype=cp.float32)
        getattr(state, name + "0")[...] = getattr(state, name)
    cfg = dataclasses.replace(cfg, **{"h_sca_adv_order": 5, "h_mom_adv_order": 5, "specified": True, "spec_zone": 1,
                                      "relax_zone": 4, "spec_bdy_width": 5, **changes})
    return state, cfg


@pytest.mark.parametrize("vertical", [3, 5])
def test_slow_tendencies_are_the_ordinary_ones_to_rounding(vertical, monkeypatch, unset_shared_memory_is_garbage):
    """37 x 45 columns: neither a multiple of the fused advection's 8 x 32 blocks, so its last interior u column and
    v row read the outer face from the thread that sits on it (before 3.0.16's fold they read unset shared memory:
    rv_t 2.8e-4 off the ordinary launches' in its last interior row)."""
    from woof.core import dycore, arwen_plus_advection, arwen_plus_rk3_slow
    from woof.core.acoustic import prepare_moist_cq
    fields = ("ru_t", "rv_t", "rw_t", "rth_t", "rph_t")
    taken = []
    advect, slow = arwen_plus_advection.launch, arwen_plus_rk3_slow.launch_slow_forcing_fused
    monkeypatch.setattr(arwen_plus_advection, "launch", lambda *a, **k: taken.append(advect(*a, **k)) or taken[-1])
    monkeypatch.setattr(arwen_plus_rk3_slow, "launch_slow_forcing_fused",
                        lambda *a, **k: taken.append("slow") or slow(*a, **k))
    out = []
    for parts in ((), SLOW):
        _parts(monkeypatch)
        state, cfg = _state(v_sca_adv_order=vertical, v_mom_adv_order=vertical)
        _parts(monkeypatch, *parts)
        for name in fields:
            getattr(state, name)[...] = 0
        ru, rv, ww = dycore.stage_fluxes(state, cfg, first_stage=True)
        dycore._add_slow_tendencies(state, cfg, ru, rv, ww, cq=prepare_moist_cq(state, cfg))
        out.append({name: getattr(state, name).copy() for name in fields})
    rel = {name: _rel(out[1][name], out[0][name]) for name in fields}
    assert all(np.isfinite(out[1][name].get()).all() for name in fields)
    assert max(rel.values()) < 1e-5, rel
    assert taken == [True, "slow"], "the fused launches did not run"


@pytest.mark.parametrize("form", ["wrf_461", "noaa_wrf39"])
def test_held_mixing_and_filter_are_the_ordinary_ones_to_rounding(form, monkeypatch, unset_shared_memory_is_garbage):
    """Every held tendency, the rim included: Smagorinsky on the winds and scalars and the sixth-order filter."""
    from woof.core import dycore
    slots = ("smag_ru", "smag_rv", "smag_rw", "smag_rth", "smag_rqv", "smag_rqc", "smag_rqr", "smag_rqi",
             "smag_rqs", "smag_rqg")
    from woof.core import arwen_plus_mixing
    taken = []
    fused = arwen_plus_mixing.compute_smag_hd_fast
    monkeypatch.setattr(arwen_plus_mixing, "compute_smag_hd_fast",
                        lambda *a, **k: taken.append(1) or fused(*a, **k))
    out = []
    for parts in ((), ("ARWEN_PLUS_MIXING",)):
        _parts(monkeypatch)
        state, cfg = _state(km_opt=4, diff_opt=2, bl_pbl_physics=5, diff_6th_opt=2, diff_6th_factor=0.12,
                            diff_6th_slopeopt=1, diff_6th_form=form)
        _parts(monkeypatch, *parts)
        dycore.prepare_fixed_tendencies(state, cfg)
        out.append({name: state._scratch[name].copy() for name in slots if name in state._scratch})
    assert out[0].keys() == out[1].keys() and len(out[0]) >= 9
    rel = {name: _rel(out[1][name], out[0][name]) for name in out[0]}
    assert max(rel.values()) < 2e-4, rel
    assert taken == [1], "the fused mixing did not run"


def _stepped(monkeypatch, parts, steps, **changes):
    from woof.core import dycore
    _parts(monkeypatch)
    state, cfg = _state(**changes)
    if changes.get("damp_opt") == 3:
        state.u[-4:] *= 12.0        # above the limiter's speed in its layer
    for old, new in (("u0", "u"), ("v0", "v"), ("w0", "w"), ("thp0", "thp"), ("php0", "php"), ("mup0", "mup")):
        getattr(state, old)[...] = getattr(state, new)
    _parts(monkeypatch, *parts)
    # The domain's own sides are held: the test has no boundary file, and the ring is the ordinary code's.
    monkeypatch.setattr(dycore, "apply_state_lateral_boundaries", lambda *a, **k: None)
    for _ in range(steps):
        dycore.step(state, cfg)
    return state


def test_scalar_mass_fluxes_follow_the_upper_wind_limiter(monkeypatch):
    """The limiter rewrites the stage's winds after the substeps, and WRF's sumflux adds the rewritten fluxes.  A
    last substep that had already averaged and added the old ones advects the scalars with the winds it cut."""
    # A doubly periodic domain: the test has no boundary file, and the limiter does not read the sides.
    changes = dict(damp_opt=3, zdamp=3000.0, dampcoef=0.2, upper_wind_limiter_form="noaa_wrf39", specified=False,
                   spec_bdy_width=0, spec_zone=0, relax_zone=0)
    ordinary = _stepped(monkeypatch, (), 1, **changes)
    reference = {name: ordinary._scratch[name].copy() for name in ("rk_ru_m", "rk_rv_m", "rk_ww_m")}
    fused = _stepped(monkeypatch, ("ARWEN_PLUS_ACOUSTIC",), 1, **changes)
    rel = {name: _rel(fused._scratch[name], reference[name]) for name in reference}
    assert max(rel.values()) < 1e-5, rel
    # The form as delivered: the last substep averages and adds the stage's fluxes whatever the limiter does after.
    from woof.core import arwen_plus_acoustic
    stage = arwen_plus_acoustic.prepare_fused_sumflux_stage
    monkeypatch.setattr(arwen_plus_acoustic, "prepare_fused_sumflux_stage",
                        lambda *a, finish=True, **k: stage(*a, finish=True, **k))
    delivered = _stepped(monkeypatch, ("ARWEN_PLUS_ACOUSTIC",), 1, **changes)
    rel = {name: _rel(delivered._scratch[name], reference[name]) for name in reference}
    assert max(rel.values()) > 1e-4, ("the test no longer sees the delivered form's defect", rel)


def _columns(monkeypatch, parts, **options):
    """tests/test_mynn_column_mass_gpu.py's evaporating boundary layer through the forecast's wrapper."""
    from test_mynn_column_mass_gpu import _run
    from woof.core import regional_speed
    monkeypatch.setattr(regional_speed, "fast_libm_enabled", lambda mode=None: True)
    _parts(monkeypatch, *parts)
    options = {"bl_mynn_cloud_tendency_form": "wrf_461", "bl_mynn_gsd41_unsquared_qtke": False,
               "mynn_boulac_down_sign": True, **options}
    return _run("gsd_41", **options)


def test_the_fused_boundary_layer_keeps_the_columns_water_and_momentum(monkeypatch):
    """Correct-mode MY2 is in the hand-written transport too.  Without it the fused form loses more than 4% of the
    surface's water as it lifts it, the defect 3.0.16 fixes in the ordinary kernels."""
    on = _columns(monkeypatch, ("ARWEN_PLUS_MYNN",), mynn_column_mass=True)
    assert on["fields"]["qke"].max() > 0.5 and (on["fields"]["maxmf"] != 0).mean() > 0.5
    assert np.abs(on["water"]).mean() < 0.01 * on["flux"].mean()
    assert np.abs(on["momentum"]).mean() < 0.01 * on["stress"].mean()
    off = _columns(monkeypatch, ("ARWEN_PLUS_MYNN",))
    assert off["water"].mean() < -0.04 * off["flux"].mean(), "the source's own form is still selectable"


@pytest.mark.parametrize("mass", [True, False])
def test_the_fused_boundary_layer_is_the_ordinary_one(mass, monkeypatch):
    options = {"mynn_column_mass": True} if mass else {}
    a = _columns(monkeypatch, (), **options)
    b = _columns(monkeypatch, ("ARWEN_PLUS_MYNN",), **options)
    for name in ("du", "dv", "dtheta", "dqv"):
        rms = np.sqrt(np.mean((a["out"][name] - b["out"][name]) ** 2) / np.mean(a["out"][name] ** 2))
        assert 0.0 < rms < 0.02, (name, rms)
    assert np.allclose(a["fields"]["qke"], b["fields"]["qke"], rtol=0.05, atol=1e-2)


def test_a_chunk_of_columns_writes_what_the_whole_domain_writes(monkeypatch):
    """A domain wider than one launch is solved in pieces that read and write the state at an offset."""
    whole = _columns(monkeypatch, ("ARWEN_PLUS_MYNN",), mynn_column_mass=True)
    pieces = _columns(monkeypatch, ("ARWEN_PLUS_MYNN",), mynn_column_mass=True, column_chunk=96)
    for name in ("du", "dv", "dtheta", "dqv", "dqc", "dqi"):
        np.testing.assert_array_equal(whole["out"][name], pieces["out"][name], err_msg=name)
    for name in ("qke", "maxmf"):
        np.testing.assert_array_equal(whole["fields"][name], pieces["fields"][name], err_msg=name)


def test_fused_tempo_is_the_ordinary_column_and_leaves_dry_columns_alone(monkeypatch):
    from woof.core.arwen_plus_tempo import ArwenPlusTempoRuntime
    from woof.core.tempo_runtime import TempoConfig, TempoRuntime
    from woof.tempo_assets import ensure_tempo_tables
    from test_tempo_regional_dry_gpu import DT, NZ, _case
    import cupy as cp
    root, base = ensure_tempo_tables(), _case()
    out = []
    for runtime in (TempoRuntime, ArwenPlusTempoRuntime):
        rt = runtime(table_dir=root, nz_max=NZ, max_work_bytes=1 << 30, version="v3.2.5")
        fields = {name: value.copy() for name, value in base[0].items()}
        eff = tuple(cp.zeros_like(base[1]) for _ in range(3))
        refl = cp.zeros_like(base[1])
        for _ in range(2):
            result = rt.step(fields, DT, TempoConfig(), exner=base[1], surface_emission=base[2], eff_out=eff,
                             refl_out=refl, skip_coldiag=True)
        out.append({**{name: cp.asnumpy(value).astype(np.float64) for name, value in fields.items()},
                    "refl": cp.asnumpy(refl).astype(np.float64),
                    **{"sfc_" + k: cp.asnumpy(v).astype(np.float64) for k, v in result["surface"].items()}})
    a, b = out
    assert all(np.isfinite(b[name]).all() for name in b)
    assert np.abs(a["t"] - b["t"]).max() < 2e-3
    for name in ("qv", "qc", "qr", "qi", "qs", "qg"):
        assert np.abs(a[name] - b[name]).max() < 2e-3 * max(np.abs(a[name]).max(), 1e-12), name
    water = [sum(r[name] for name in ("qv", "qc", "qr", "qi", "qs", "qg")) for r in out]
    assert np.abs(water[0] - water[1]).max() < 1e-6
    assert np.abs(a["refl"] - b["refl"]).max() < 0.5
    assert any((a[name] != b[name]).any() for name in a), "the fused runtime did not run"


def test_the_column_work_is_priced_at_what_the_card_holds():
    """woof.core.arwen_plus.tempo_work_bytes: the memory estimate reads the size the kernels report."""
    from woof.core import arwen_plus
    from woof.core.arwen_plus_tempo import ArwenPlusTempoRuntime
    from woof.tempo_assets import ensure_tempo_tables
    nz = 50
    rt = ArwenPlusTempoRuntime(table_dir=ensure_tempo_tables(), nz_max=nz, version="v3.2.5")
    held = rt.arwen_work_bytes + rt.arwen_col_bytes
    priced = (nz + 2) * arwen_plus.TEMPO_COLUMN_BYTES_PER_LEVEL
    assert held <= priced < 1.1 * held, (held, priced)


def test_every_species_mixes_as_the_one_at_a_time_solve_mixes_it():
    from types import SimpleNamespace
    import cupy as cp
    from woof.core.arwen_plus_mynn import scalar_pblmix_rates
    from woof.core.mynn_scalar_mix_gpu import scalar_pblmix_columns_cuda
    nz, ny, nx, dt = 40, 24, 31, 20.0
    rng = np.random.default_rng(3)
    f = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
    dz = f(np.linspace(40.0, 600.0, nz)[:, None, None] * rng.uniform(0.95, 1.05, (nz, ny, nx)))
    rho = f(np.linspace(1.2, 0.2, nz)[:, None, None] * rng.uniform(0.98, 1.02, (nz, ny, nx)))
    kh = f(np.where(np.arange(nz)[:, None, None] < 18, rng.uniform(5.0, 120.0, (nz, ny, nx)), 0.01))
    kh[0] = 0.0
    names = ("nc", "ni", "nwfa")
    mu = f(8.5e4 + 2e3 * rng.random((ny, nx)))
    slots = {}
    state = SimpleNamespace(c1h=f(np.linspace(1.0, 0.1, nz)), c2h=f(np.linspace(0.0, 5e3, nz)),
                            total_mu=lambda: mu,
                            scratch=lambda shape, slot: slots.setdefault(slot, cp.zeros(shape, cp.float32)),
                            **{name: f(1e8 * rng.random((nz, ny, nx))) for name in names})
    got = scalar_pblmix_rates(state, names, dz, rho, kh, dt, True)
    flat = lambda a: cp.asfortranarray(a.reshape(nz, -1).T)
    for name in names:
        _, rate = scalar_pblmix_columns_cuda(flat(getattr(state, name)), flat(dz), flat(rho), flat(kh), np.float32(dt))
        want = rate.T.reshape(nz, ny, nx) * (state.c1h[:, None, None] * mu[None] + state.c2h[:, None, None])
        inside = (slice(None), slice(1, -1), slice(1, -1))
        assert _rel(got[name][inside], want[inside]) < 1e-4, name
        assert not cp.any(got[name][:, 0]) and not cp.any(got[name][..., -1]), "the specified rim takes no rate"


def test_a_land_refusal_reaches_the_ledger_with_the_words_of_its_step():
    """The land step's refusal words are folded on the card and read after the step.  A refusal in one step must
    still stop the run when a clean step follows it, and must name what that step refused."""
    from types import SimpleNamespace
    import cupy as cp
    from woof.core import health_ledger, ruc_fused
    slab = cp.zeros(ruc_fused._DRIVER_FLAG_SLOTS + ruc_fused.ruc_gpu.RUC_SFCTMP_FLAGS_SIZE, cp.uint64)
    work = SimpleNamespace(flag_slab=slab, latch=None)
    seen = []

    class Stopped(Exception):
        pass

    def refusal(words, params, key):
        seen.append(words.copy())
        raise Stopped

    original, ruc_fused._refusal = ruc_fused._refusal, refusal
    ledger = health_ledger.HealthLedger()
    try:
        with health_ledger.deferring(ledger):
            assert ruc_fused._defer_refusal(work, None, None)
            ledger.drain()                                  # a clean step
            slab.view(cp.uint32)[3] = 7
            assert ruc_fused._defer_refusal(work, None, None)
            slab[...] = 0                                   # the next step clears and refuses nothing
            assert ruc_fused._defer_refusal(work, None, None)
            with pytest.raises(Stopped):
                ledger.drain()
        assert seen[0].view(np.uint32)[3] == 7
        assert not ruc_fused._defer_refusal(work, None, None), "without a ledger the caller reads at once"
    finally:
        ruc_fused._refusal = original
