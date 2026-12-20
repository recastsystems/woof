"""Can a physics scheme allocate its working set outside the arena again?

This file is the gate, and it exists because MYNN got all the way to a
production-width timing measurement while allocating **54,595 bytes per
column in 484 pool allocations per step** that no part of the preflight knew
about.  At the 360,000 columns of a d04 nest that is 18,743.8 MiB per step
against an estimate that did not move at all.  The failure mode is not
slowness.  It is that ``run_alloc_preflight`` returns a comfortable headroom
number for a configuration that will run the card out of memory, on hardware
with no ECC, where the observed symptom of running out is corrupted output
rather than an exception.

Five properties are gated, and each one is shown failing before it is shown
passing, because a gate nobody has watched fail is not evidence:

1. **No raw device allocation in a physics GPU module, and no new one
   anywhere.**  That one now lives in
   ``tests/test_physics_allocation_inventory.py``, and it had to move: it
   reads source with :mod:`ast` and opens no device, but ``_carried_hash``
   below imports cupy, and ``conftest`` marks a whole module ``gpu`` when a
   non-test function in it does.  So the ratchet ran only on the card, was
   red there for days, and no ``GPUWM_NO_LOCAL_GPU=1`` run could report it --
   four Noah-MP modules and one RUC function were missing from the inventory
   the entire time.  Do not move it back.
2. **Every slot is write-before-read.**
   :func:`test_poisoning_a_constant_zero_slot_is_visible` shows that
   corrupting a slot that is *not* write-before-read is caught, so the
   poison lever can see a lie, before
   :func:`test_poisoning_the_workspace_leaves_the_forecast_alone` NaN-fills
   every slot that is classified write-before-read and requires the same
   hash.
3. **The chunk boundary is not a seam.**  A carried forecast at several
   chunk widths must produce one identical hash.
4. **The declared workspace does not grow with the domain.**
5. **The registry prices exactly what the solver asks for**, in both
   directions.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from conftest import requires_gpu


def test_the_declared_workspace_does_not_grow_with_the_domain():
    """A 600x600 nest must declare no more workspace than a 501x501 one.

    This is the property that lets a launch gate refuse a configuration.  A
    workspace proportional to ``ny * nx`` would price accurately and still not
    fit: at 360,000 columns the old working set was 18.3 GiB of churn on a
    card whose correctness rail is 29,500 MiB total.

    The column chunk is a ceiling, not a fixed width, so the claim is a
    bound: identical for every domain at or above the chunk, and never
    larger below it.  A test that demanded equality with a 64x64 grid would
    be demanding that a 4,096-column domain allocate a full-width workspace,
    which is not the property anyone wants.

    The width is the shipped default rather than anything read off the
    card, so this reads it through the resolver and requires that number:
    the registry, the arena and the solver agree on ONE width, and it is
    the one that was measured.
    """
    from woof.config import RunConfig
    from woof.core import preflight as pf
    from woof.core.mynn_pbl_scratch import (
        choose_mynn_column_chunk, mynn_pbl_scratch_bytes,
        resolve_mynn_column_chunk)

    common = dict(nz=49, dx=750.0, dy=750.0, ztop=16000.0, dt=3.0,
                  run_seconds=60.0, moist=True, mp_physics=6,
                  sf_sfclay_physics=5, sf_surface_physics=2,
                  bl_pbl_physics=5)
    d04 = RunConfig(nx=600, ny=600, **common)
    d03 = RunConfig(nx=501, ny=501, **common)
    tiny = RunConfig(nx=64, ny=64, **common)

    def chunk_slots(cfg):
        return {name: shape
                for name, shape in pf.mynn_pbl_scratch_slots(cfg).items()
                if not name.startswith("mynn_pbl_out_")}

    chunk = resolve_mynn_column_chunk(49)
    # The resolver hands back the width the policy chooses (the widest the
    # card's memory admits, capped), not the derivation's floor, and a
    # guard that asked for the floor here would fail on a correct tree
    # while claiming to be testing how the workspace scales.
    assert chunk == choose_mynn_column_chunk(49).chunk
    assert pf.mynn_pbl_column_chunk(d04) == min(chunk, 600 * 600)
    assert pf.mynn_pbl_column_chunk(d03) == min(chunk, 501 * 501)
    if chunk <= 501 * 501:
        assert chunk_slots(d04) == chunk_slots(d03)
    # Below the ceiling the workspace shrinks; it never grows.
    assert pf.mynn_pbl_column_chunk(tiny) == 64 * 64
    for name, shape in chunk_slots(tiny).items():
        assert shape <= chunk_slots(d04)[name], name
    # And the whole thing is a bounded, reportable number: exactly the
    # chunk-bounded working set plus the six full-width returned tendency
    # fields, which are the only term that scales with the domain.  An
    # inequality against a round number would have gone on passing while
    # an unpriced slot grew underneath it.
    assert pf.mynn_pbl_scratch_bytes_for(d04) == (
        mynn_pbl_scratch_bytes(min(chunk, 600 * 600), 49)
        + 6 * 49 * 600 * 600 * 4)


def test_the_predicate_reductions_match_the_spellings_they_replaced():
    """``-ftz=true`` is appended by CuPy unconditionally.

    The validators used to be ``bool(cp.isfinite(a).all())``,
    ``cp.any(a <= 0.0)`` and ``cp.any(a != 0.0)``; they are now
    ``ReductionKernel``s with the same comparisons.  Both go through the
    same NVRTC invocation with the same flag, so a positive subnormal
    flushes to +0 and reads as non-positive in both -- but that is a claim
    about the toolchain, so it is measured here rather than asserted, on
    both signed zeros and on the smallest normal, subnormal and NaN.
    """
    pytest.importorskip("cupy")
    import cupy as cp

    from woof.core.mynn_pbl_gpu import (
        _nonfinite, _nonpositive, _nonzero)

    tiny = np.finfo(np.float32).tiny
    probes = np.array([
        0.0, -0.0, np.nextafter(np.float32(0), np.float32(1)),
        -np.nextafter(np.float32(0), np.float32(1)),
        tiny, -tiny, tiny / 2.0, 1.0, -1.0,
        np.inf, -np.inf, np.nan,
    ], dtype=np.float32)
    for value in probes:
        column = cp.full(8, value, dtype=cp.float32)
        assert (int(_nonpositive()(column)) != 0) \
            == bool(cp.any(column <= 0.0)), value
        assert (int(_nonzero()(column)) != 0) \
            == bool(cp.any(column != 0.0)), value
        assert (int(_nonfinite()(column)) != 0) \
            == (not bool(cp.isfinite(column).all())), value


def test_the_flag_mask_is_a_mask_and_not_an_accumulator():
    """A CuPy reduction writes ``out``; it does not fold what is there.

    ``_flag_mask`` depends on that, and the refusal message in
    ``mynn_tendencies_nomf_cuda`` depends on ``_flag_mask``: it names the
    arrays that are actually nonzero.  An implementation that ORed several
    arrays into one word would report the wrong names, so the per-array
    result is pinned here, including for a group longer than the flag block.
    """
    pytest.importorskip("cupy")
    import cupy as cp

    from woof.core.mynn_pbl_gpu import _flag_mask, _nonzero

    flags = cp.zeros(4, dtype=cp.int32)
    arrays = [cp.zeros(3, dtype=cp.float32) for _ in range(10)]
    for index in (0, 3, 4, 9):
        arrays[index][1] = np.float32(1.0)
    expected = [index in (0, 3, 4, 9) for index in range(10)]
    assert _flag_mask(_nonzero(), arrays, flags) == expected


# ---------------------------------------------------------------------------
# The forecast-neutrality gates.  These need a device.
# ---------------------------------------------------------------------------


def _carried_hash(state, driver, cfg):
    """SHA-256 over every carried array a MYNN restart would have to hold."""
    import cupy as cp

    from woof.core.mynn_pbl_runtime import (
        MYNN_PBL_DIAGNOSTICS_2D, MYNN_PBL_DIAGNOSTICS_INT_2D,
        MYNN_PBL_STATE_3D,
    )

    digest = hashlib.sha256()
    for name in ("u", "v", "w", "thp", "mup", "phi"):
        array = getattr(state, name, None)
        if array is not None:
            digest.update(name.encode())
            digest.update(cp.asnumpy(array).tobytes())
    if getattr(state, "moist", None) is not None:
        for name in sorted(state.moist):
            digest.update(name.encode())
            digest.update(cp.asnumpy(state.moist[name]).tobytes())
    names = (*MYNN_PBL_STATE_3D, *MYNN_PBL_DIAGNOSTICS_2D,
             *MYNN_PBL_DIAGNOSTICS_INT_2D,
             "exch_h", "exch_m", "pblh", "rmol", "kpbl")
    for name in names:
        digest.update(name.encode())
        digest.update(cp.asnumpy(driver.fields[name]).tobytes())
    return digest.hexdigest()


def _forecast(steps=6, chunk=None, poison=None, nx=24, ny=18):
    """Run a real MYNN 5/5 forecast and return the carried-state hash.

    ``poison`` is called with the live workspace before every step, which is
    how the write-before-read classification is put under load: a slot the
    kernel does not fully overwrite shows up as a NaN in the forecast.
    """
    from woof.core.dycore import step
    from woof.core.mynn_pbl_scratch import (
        MynnPblScratch, resolve_mynn_column_chunk)

    from test_mynn_pbl_runtime import _build

    state, cfg, driver = _build(nx=nx, ny=ny)
    if chunk is not None or poison is not None:
        import woof.core.mynn_pbl_runtime as runtime

        original = runtime.mynn_pbl_step

        def patched(atmosphere, fields, **kwargs):
            if chunk is not None:
                kwargs["column_chunk"] = chunk
            if poison is not None:
                nz = atmosphere["theta"].shape[0]
                ncol = (atmosphere["theta"].shape[1]
                        * atmosphere["theta"].shape[2])
                width = min(chunk or resolve_mynn_column_chunk(nz),
                            ncol)
                poison(MynnPblScratch.from_state(kwargs["state"], width, nz))
            return original(atmosphere, fields, **kwargs)

        runtime.mynn_pbl_step = patched
        import woof.core.physics as physics_module
        physics_module.mynn_pbl_step = patched
        try:
            for _ in range(steps):
                step(state, cfg)
        finally:
            runtime.mynn_pbl_step = original
            physics_module.mynn_pbl_step = original
    else:
        for _ in range(steps):
            step(state, cfg)
    return _carried_hash(state, driver, cfg)


@requires_gpu
def test_the_column_chunk_is_not_a_seam():
    """Every MYNN kernel owns one column, so the split must be bitwise.

    Measured separately on a synthetic 360,000-column d04 batch, every chunk
    from 2,048 to unchunked produced one identical carried-state hash; this
    is the same property through the real model, where the chunk walk also
    owns the field transposes and the write-back.
    """
    reference = _forecast(chunk=None)
    for chunk in (10_000_000, 512, 137, 1):
        assert _forecast(chunk=chunk) == reference, chunk


@requires_gpu
def test_poisoning_a_constant_zero_slot_is_visible():
    """The failing form, first: the poison lever must be able to see a lie.

    ``mynn_pbl_zero_layer`` and its five siblings are read-before-write by
    design -- WRF passes them to systems this identity switches off and every
    reader requires zero.  If they were classified write-before-read and
    handed to the shared arena, a neighbouring domain's writes would land in
    a tendency solve that is supposed to have no mass flux.  NaN-filling them
    is what that misclassification would look like, and it must not pass
    silently.

    It does not: the driver's own finiteness validator refuses the call.
    That refusal is the visibility, and it is asserted rather than assumed,
    because the alternative -- a NaN that reaches the forecast -- would be
    the same evidence with a worse blast radius.
    """
    from woof.core.mynn_pbl_scratch import MYNN_PBL_CONSTANT_ZERO_SLOTS
    from woof.core.state import DTYPE

    reference = _forecast()

    def poison_the_constants(work):
        for slot in MYNN_PBL_CONSTANT_ZERO_SLOTS:
            work._buffers[slot].fill(DTYPE(np.nan))

    with pytest.raises((ValueError, FloatingPointError)) as excinfo:
        _forecast(poison=poison_the_constants)
    assert "finite" in str(excinfo.value)
    # And the unpoisoned run that produced ``reference`` is reproducible, so
    # the refusal above is attributable to the poison and nothing else.
    assert _forecast() == reference


@requires_gpu
def test_poisoning_the_workspace_leaves_the_forecast_alone():
    """Every slot classified write-before-read really is.

    This is the property that lets the shared arena alias MYNN's slots
    between domains at all.  ``MynnPblScratch.poison`` NaN-fills every slot
    outside the constant-zero set before each step; a slot the owning kernel
    does not fully overwrite would carry the NaN into the forecast, and the
    preceding test shows that such a NaN is not silently absorbed.
    """
    assert _forecast(poison=lambda work: work.poison()) == _forecast()


@requires_gpu
def test_the_registry_prices_exactly_the_slots_the_solver_asks_for():
    """Both directions: no unpriced slot, no stale registry row.

    This is what closes the variable-slot allowlist entry in
    tests/test_preflight.py.  The solver asks for its workspace through two
    loops over shape functions, so the slot names are variables; the check
    that matters is that the set it actually requests at runtime equals the
    set the registry prices, name for name and shape for shape.
    """
    from woof.core import preflight as pf
    from woof.core.dycore import step
    from woof.core.state import DomainState

    from test_mynn_pbl_runtime import _build

    from woof.core.mynn_pbl_scratch import MynnPblScratch, SLOT_ZERO_FACE

    requested: dict[str, tuple[int, ...]] = {}
    zero_views: set[str] = set()
    original = DomainState.scratch
    original_from_state = MynnPblScratch.__dict__["from_state"]

    def recording(self, shape, slot, dtype=None):
        buffer = original(self, shape, slot, dtype=dtype)
        if slot.startswith("mynn_pbl_"):
            requested[slot] = tuple(buffer.shape)
        return buffer

    def binding(cls, state, chunk, nz, **options):
        # A borrowing domain binds its write-before-read slots from the
        # transient block and its constant-zero feeds to the zero face;
        # neither passes through DomainState.scratch, so the slot set the
        # solver binds is read here.
        work = original_from_state.__func__(cls, state, chunk, nz, **options)
        shared = getattr(work, "_shared_zero_slots", frozenset())
        for slot, buffer in work._buffers.items():
            if slot in shared and slot != SLOT_ZERO_FACE:
                assert buffer is work._buffers[SLOT_ZERO_FACE], slot
                zero_views.add(slot)
            else:
                requested[slot] = tuple(buffer.shape)
        return work

    DomainState.scratch = recording
    MynnPblScratch.from_state = classmethod(binding)
    try:
        state, cfg, driver = _build(nx=24, ny=18)
        for _ in range(2):
            step(state, cfg)
    finally:
        DomainState.scratch = original
        MynnPblScratch.from_state = original_from_state

    priced = {name: tuple(shape)
              for name, shape in pf.mynn_pbl_scratch_slots(cfg).items()}
    assert requested, "no MYNN slot was drawn from DomainState.scratch"
    # Each shared zero feed is a registry row (priced at its declared
    # shape; the estimate credits the sharing: mynn_pbl_shared_zero_saving).
    for slot in zero_views:
        assert slot in priced, slot
        requested[slot] = priced[slot]
    assert set(requested) == set(priced), (
        f"unpriced: {sorted(set(requested) - set(priced))}; "
        f"stale registry rows: {sorted(set(priced) - set(requested))}")
    assert requested == priced

    # And every one of them is classified in the lifetime audit, which is
    # what decides whether the shared arena may back it.
    for slot in priced:
        assert pf.scratch_slot_lifetime(slot) is not None, slot


@requires_gpu
def test_the_workspace_refuses_a_batch_wider_than_it_declared():
    """A chunk wider than the workspace must be refused, not silently wrong.

    Without this the capacity check would be the difference between a clear
    error and a view that reads past its slot into the next one.  Shown on a
    real leaf rather than on the guard in isolation, so the refusal is proved
    to be reachable from a call anyone could make.
    """
    import cupy as cp

    from woof.core.mynn_pbl_gpu import mynn_pblh_scale_columns_cuda
    from woof.core.mynn_pbl_scratch import MynnPblScratch

    ncol, nz = 8, 30
    thetav = cp.full((ncol, nz), np.float32(300.0), dtype=cp.float32)
    qke = cp.full((ncol, nz), np.float32(0.5), dtype=cp.float32)
    zw = cp.asarray(np.tile(np.arange(nz + 1, dtype=np.float32) * 100.0,
                            (ncol, 1)))
    dz = cp.full((ncol, nz), np.float32(100.0), dtype=cp.float32)
    xland = cp.ones(ncol, dtype=cp.float32)
    dx = cp.full(ncol, np.float32(750.0), dtype=cp.float32)

    wide = MynnPblScratch.standalone(ncol, nz)
    ok = mynn_pblh_scale_columns_cuda(thetav, qke, zw, dz, xland, dx,
                                      scratch=wide)
    assert int(cp.isfinite(ok.zi).all())

    narrow = MynnPblScratch.standalone(4, nz)
    with pytest.raises(ValueError, match="holds 4 columns"):
        mynn_pblh_scale_columns_cuda(thetav, qke, zw, dz, xland, dx,
                                     scratch=narrow)


def _generated_call_inputs(ncol, seed, nz=49):
    """``ncol`` afternoon boundary-layer columns, level first, and their
    carried MYNN fields: what one domain hands ``mynn_pbl_step``."""
    import cupy as cp
    from woof.core.mynn_pbl_runtime import (MYNN_PBL_DIAGNOSTICS_2D,
                                             MYNN_PBL_DIAGNOSTICS_INT_2D)
    from woof.core.mynn480_gpu import EDMF_2D_NEW

    f32 = np.float32
    rng = np.random.default_rng(seed)
    dz = np.minimum(40.0 * 1.085 ** np.arange(nz), 600.0)[:, None] * np.ones((1, ncol))
    z = np.cumsum(dz, 0) - 0.5 * dz
    zi = rng.uniform(600.0, 1800.0, ncol)[None]
    th = (rng.uniform(296.0, 304.0, ncol)[None]
          + np.where(z < zi, 0.0, 2.0 + 0.005 * (z - zi)) + 0.5 * np.exp(-z / 80.0))
    qv = np.where(z < zi, rng.uniform(0.008, 0.016, ncol)[None] * (1 - 0.05 * z / zi),
                  0.004 * np.exp(-(z - zi) / 2500.0))
    qc = np.where(np.abs(z - zi) < 150.0, 2.0e-4, 0.0)
    p = np.empty_like(z)
    below = np.full(ncol, 98000.0)
    for k in range(nz):
        p[k] = below * np.exp(-0.5 * dz[k] * 9.81 / (287.0 * th[k] * (below / 1e5) ** 0.2857))
        below = p[k] * np.exp(-0.5 * dz[k] * 9.81 / (287.0 * th[k] * (p[k] / 1e5) ** 0.2857))
    ex = (p / 1e5) ** (287.0 / 1004.5)
    t = th * ex
    u = 3.0 + 9.0 * (1 - np.exp(-z / 600.0)) + 0.002 * z
    atm = dict(dz=dz, u=u, v=0.3 * u, theta=th, pressure=p, exner=ex,
               rho=p * (1 + qv) / (287.0 * t * (1 + 461.6 / 287.0 * qv)),
               temperature=t, qv=qv, qc=qc, qi=np.zeros_like(z), qs=np.zeros_like(z))
    sfc = dict(xland=np.ones(ncol), tsk=t[0] + 4.0, psfc=np.full(ncol, 98000.0),
               ust=rng.uniform(0.3, 0.6, ncol), hfx=rng.uniform(80.0, 260.0, ncol),
               qfx=rng.uniform(5e-5, 1.6e-4, ncol), wspd=np.hypot(u[0], 0.3 * u[0]),
               pblh=zi[0], rmol=np.full(ncol, -0.02))
    atm = {k: cp.asarray(v.astype(f32).reshape(nz, 1, ncol)) for k, v in atm.items()}
    fields = {k: cp.asarray(v.astype(f32).reshape(1, ncol)) for k, v in sfc.items()}
    for k in ("qke", "tsq", "qsq", "cov", "el_pbl", "sh3d", "sm3d", "qc_bl",
              "qi_bl", "cldfra_bl", "exch_h", "exch_m"):
        fields[k] = cp.zeros((nz, 1, ncol), f32)
    fields["kpbl"] = cp.ones((1, ncol), cp.int32)
    for k in (*MYNN_PBL_DIAGNOSTICS_2D, *EDMF_2D_NEW):
        fields.setdefault(k, cp.zeros((1, ncol), f32))
    for k in MYNN_PBL_DIAGNOSTICS_INT_2D:
        fields.setdefault(k, cp.zeros((1, ncol), cp.int32))
    return atm, fields, cp.zeros((nz, 1, ncol), f32)


@requires_gpu
@pytest.mark.parametrize("exact", ["0", "1"])
@pytest.mark.parametrize("version", ["wrf_471", "wrf_480"])
def test_generated_columns_write_every_shared_word_they_read(version, exact, monkeypatch):
    """The WRF 4.7.1 / 4.8.0 columns may share one workspace between domains.

    THE BREAKAGE (recastsystems/arwen#13): their packed argument slabs and
    private column work (``mynn471_*`` / ``mynn480_*``) had no
    SCRATCH_SLOT_LIFETIME_AUDIT row, so every multi-domain run on either
    generation stopped in its memory estimate before the first step
    (``KeyError: scratch slot 'mynn480_f32' has no lifetime audit row``).
    The row admits them to the shared arena as write-before-read, where a
    smaller domain draws a prefix of the bytes a larger one left behind.

    This is that schedule on the real column: a larger "parent" call fills
    the workspace, every slot is NaN-poisoned, then a smaller "nest" call
    runs on a prefix of it; parent and nest alternate over a cold call and
    two warm ones, poisoned before each.  The nest's tendencies and carried
    fields must equal, word for word, the same nest on a workspace of its
    own (a private plane, as before the row).  Both launch forms: the fast
    phase kernels (with their launch graphs on 4.7.1) and the strict one.
    """
    import cupy as cp
    from woof.core.mynn_pbl_runtime import mynn_pbl_step
    from woof.core.mynn_pbl_scratch import MynnPblScratch

    monkeypatch.setenv("GPUWM_WRF_EXACT", exact)
    nz = 49
    holders = []
    current = {}

    def standalone(cls, chunk, nz_):
        holder = current["holder"]
        holders.append(holder)
        return holder

    monkeypatch.setattr(MynnPblScratch, "standalone", classmethod(standalone))

    def call(domain, itimestep):
        atm, fields, w = domain
        out = mynn_pbl_step(atm, fields, w=w, dx=3000.0, delt=20.0, itimestep=itimestep,
                            mp_physics=8, closure=2.6, bl_mynn_cloudpdf=2,
                            bl_mynn_mixlength=1, bl_mynn_version=version)
        cp.cuda.get_current_stream().synchronize()
        got = {"out/" + k: cp.asnumpy(v) for k, v in out.items()}
        got.update({"field/" + k: cp.asnumpy(v) for k, v in fields.items()})
        return got

    # The nest on a workspace of its own.
    nest = _generated_call_inputs(96, seed=7, nz=nz)
    current["holder"] = MynnPblScratch({}, chunk=96, nz=nz, lazy=True)
    alone = [call(nest, it) for it in (1, 2, 3)]

    # Parent and nest alternating on one workspace, poisoned between turns.
    parent = _generated_call_inputs(256, seed=3, nz=nz)
    nest = _generated_call_inputs(96, seed=7, nz=nz)
    shared = MynnPblScratch({}, chunk=256, nz=nz, lazy=True)
    current["holder"] = shared
    prefix = "mynn" + version.removeprefix("wrf_") + "_"
    together = []
    for it in (1, 2, 3):
        call(parent, it)
        assert {s for s in shared._buffers if s.startswith(prefix)} == {
            prefix + "f32", prefix + "i32", prefix + "work"}
        shared.poison()
        together.append(call(nest, it))
        shared.poison()

    assert all(h is shared for h in holders[3:])
    for it, (a, b) in enumerate(zip(alone, together), start=1):
        assert a.keys() == b.keys()
        for name in a:
            assert np.isfinite(a[name]).all() if a[name].dtype.kind == "f" else True, (it, name)
            assert a[name].tobytes() == b[name].tobytes(), (version, exact, it, name)
    # The columns mixed: the comparison is not of untouched zeros.
    assert alone[-1]["field/qke"].max() > 0.1
    assert np.abs(alone[-1]["out/dtheta"]).max() > 0.0
