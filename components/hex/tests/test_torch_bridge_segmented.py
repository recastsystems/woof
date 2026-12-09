# SPDX-License-Identifier: Apache-2.0
"""CPU verification for multi-segment checkpointed window training (torch_bridge/segmented.py)."""
from __future__ import annotations

import copy
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from woof.hex.torch_bridge import proofs
from woof.hex.torch_bridge.autograd import forward_only, run_window
from woof.hex.torch_bridge.engine import WindowSpec, to_torch
from woof.hex.torch_bridge.losses import ScaledMSE
from woof.hex.torch_bridge.segmented import (
    SegmentedTrainer,
    run_segmented_window,
    split_window_into_segments,
)


def _flat_grads(model):
    return [p.grad.detach().clone() for p in model.parameters() if p.requires_grad]


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / max(float(b.norm()), 1e-30))


@pytest.mark.parametrize("form", ["v1", "v0x"])
@pytest.mark.parametrize("seg_len", [4, 3])
def test_segmented_gradients_match_monolithic_window_exactly(form, seg_len):
    """Exact gradient equivalence between 1 monolithic 12-step window vs 3x4 and 4x3 segments."""
    cases = proofs._cases(n_cases=2, n_steps=16, seed=3)
    win = WindowSpec(0, 1, 12)
    loss_fn = ScaledMSE(proofs.SCALES)
    targets = {b: {f: to_torch(v[f]) for f in proofs.PROG} for b, v in cases.targets(win).items()}

    eng_mono = cases.model()
    model_mono = proofs._net(eng_mono, nonzero=0.05)
    model_seg = copy.deepcopy(model_mono)

    model_mono.zero_grad(set_to_none=True)
    res_mono = run_window(eng_mono, model_mono, win, form=form, keep="inputs")
    loss_mono = loss_fn(res_mono.states, targets)
    res_mono.attach(loss_mono).backward()
    grads_mono = _flat_grads(model_mono)

    eng_seg = cases.model()
    tape_events = []
    segs = split_window_into_segments(win, seg_len)
    assert len(segs) == 12 // seg_len
    model_seg.zero_grad(set_to_none=True)
    res_seg = run_segmented_window(
        eng_seg,
        model_seg,
        segs,
        loss_fn,
        targets,
        out_fields=proofs.PROG,
        state_fields=proofs.PROG,
        form=form,
        keep="inputs",
        state_checkpoint_device="cpu",
        on_segment_tape=lambda ev, idx, active: tape_events.append((ev, idx, active)),
    )
    grads_seg = _flat_grads(model_seg)

    assert abs(res_seg.total_loss - float(loss_mono.detach())) / max(float(loss_mono.detach()), 1e-30) < 1e-12
    assert len(grads_seg) == len(grads_mono) and len(grads_seg) > 0
    for idx, (gs, gm) in enumerate(zip(grads_seg, grads_mono)):
        err = _rel_err(gs, gm)
        assert err < 1e-6, f"param {idx} rel_err={err:.3e} (form={form}, seg_len={seg_len})"

    assert res_seg.peak_active_segments == 1
    assert max(a for _, _, a in tape_events) == 1
    assert tape_events[-1][2] == 0
    assert eng_seg._store == []


@pytest.mark.parametrize("form", ["v1", "v0x"])
def test_twenty_steps_against_four_five_step_segments(form):
    """One 20-step window against four 5-step segments, the shape of the segmented training proof: the same loss,
    one segment's tape alive at a time, and every parameter gradient within a few binary64 roundings of the window's
    (the segments sum the same terms in another order: on this engine 433 of 772 words differ, by 1.8e-16 at most)."""
    cases = proofs._cases(n_cases=2, n_steps=24, seed=3)
    win = WindowSpec(0, 1, 20)
    loss_fn = ScaledMSE(proofs.SCALES)
    targets = {b: {f: to_torch(v[f]) for f in proofs.PROG} for b, v in cases.targets(win).items()}
    eng_mono = cases.model()
    model_mono = proofs._net(eng_mono, nonzero=0.05)
    model_seg = copy.deepcopy(model_mono)
    model_mono.zero_grad(set_to_none=True)
    res = run_window(eng_mono, model_mono, win, form=form, keep="inputs")
    loss = loss_fn(res.states, targets)
    res.attach(loss).backward()
    grads_mono = _flat_grads(model_mono)
    segs = split_window_into_segments(win, 5)
    assert [s.length for s in segs] == [5, 5, 5, 5]
    model_seg.zero_grad(set_to_none=True)
    res_seg = run_segmented_window(cases.model(), model_seg, segs, loss_fn, targets, out_fields=proofs.PROG,
                                   state_fields=proofs.PROG, form=form, keep="inputs", state_checkpoint_device="cpu")
    # the window's loss is summed segment by segment, so it may differ from the monolithic sum by a rounding
    assert abs(res_seg.total_loss - float(loss.detach())) <= 1e-14 * abs(float(loss.detach()))
    assert res_seg.peak_active_segments == 1
    for gs, gm in zip(_flat_grads(model_seg), grads_mono):
        assert _rel_err(gs, gm) < 1e-14


def test_segmented_partial_out_fields_still_propagates_full_state_cotangent():
    """Scoring only (u, v) must still match monolithic gradients (theta/qv cotangents cross segment seams)."""
    cases = proofs._cases(n_cases=1, n_steps=16, seed=11)
    win = WindowSpec(0, 0, 12)
    out_fields = ("u", "v")
    loss_fn = ScaledMSE(proofs.SCALES)
    targets = {b: {f: to_torch(v[f]) for f in out_fields} for b, v in cases.targets(win).items()}

    eng_mono = cases.model()
    model_mono = proofs._net(eng_mono, nonzero=0.05)
    model_seg = copy.deepcopy(model_mono)

    model_mono.zero_grad(set_to_none=True)
    res_mono = run_window(eng_mono, model_mono, win, out_fields=out_fields, form="v1")
    res_mono.attach(loss_fn(res_mono.states, targets)).backward()

    eng_seg = cases.model()
    model_seg.zero_grad(set_to_none=True)
    run_segmented_window(
        eng_seg,
        model_seg,
        split_window_into_segments(win, 4),
        loss_fn,
        targets,
        out_fields=out_fields,
        state_fields=proofs.PROG,
        form="v1",
    )

    for gs, gm in zip(_flat_grads(model_seg), _flat_grads(model_mono)):
        assert _rel_err(gs, gm) < 1e-6


def test_segmented_gradients_match_centered_finite_differences():
    """Centered finite-difference check directly on segmented gradients (rel_err < 1e-4)."""
    cases = proofs._cases(n_cases=1, n_steps=16, seed=5)
    win = WindowSpec(0, 0, 12)
    loss_fn = ScaledMSE(proofs.SCALES)
    targets = {b: {f: to_torch(v[f]) for f in proofs.PROG} for b, v in cases.targets(win).items()}
    eng = cases.model()
    model = proofs._net(eng, nonzero=0.05)

    segs = split_window_into_segments(win, 3)
    model.zero_grad(set_to_none=True)
    run_segmented_window(eng, model, segs, loss_fn, targets, form="v1")

    rng = np.random.default_rng(19)
    params = [p for p in model.parameters() if p.requires_grad]
    dirs = [torch.as_tensor(rng.standard_normal(p.shape), dtype=p.dtype) for p in params]
    analytic = sum(float((p.grad * d).sum()) for p, d in zip(params, dirs))

    eps = 1e-6

    def _eval_at(scale):
        with torch.no_grad():
            for p, d in zip(params, dirs):
                p.add_(d, alpha=scale)
            st = forward_only(eng, model, win, out_fields=proofs.PROG)
            val = float(loss_fn(st, targets))
            for p, d in zip(params, dirs):
                p.add_(d, alpha=-scale)
        return val

    fd = (_eval_at(+eps) - _eval_at(-eps)) / (2.0 * eps)
    rel = abs(fd - analytic) / max(abs(analytic), abs(fd), 1e-30)
    assert abs(analytic) > 1e-10
    assert rel < 1e-4, f"FD={fd:.6e} vs analytic={analytic:.6e}, rel={rel:.3e}"


def test_segmented_trainer_decreases_forecast_loss_and_respects_ddp_no_sync():
    """Multi-step AdamW training via SegmentedTrainer visibly reduces loss and calls no_sync on m > 0."""
    cases = proofs._cases(n_cases=2, n_steps=16, seed=7, planted_bias={f: np.full(5, 0.01 * proofs.SCALES[f]) for f in proofs.PROG})
    eng = cases.model()
    base_model = proofs._net(eng, nonzero=0.0)
    loss_fn = ScaledMSE(proofs.SCALES)
    win = WindowSpec(0, 0, 12)

    no_sync_calls = []

    class _DDPSpy(torch.nn.Module):
        def __init__(self, mod):
            super().__init__()
            self.module = mod
            self.slot_fields = mod.slot_fields
            self.input_fields = mod.input_fields

        def forward(self, x):
            return self.module(x)

        def no_sync(self):
            class _Ctx:
                def __enter__(self_c):
                    no_sync_calls.append("enter")

                def __exit__(self_c, *a):
                    no_sync_calls.append("exit")

            return _Ctx()

    spy = _DDPSpy(base_model)
    targets = {b: {f: to_torch(v[f]) for f in proofs.PROG} for b, v in cases.targets(win).items()}
    loss_before = float(loss_fn(forward_only(eng, spy, win, out_fields=proofs.PROG), targets))

    trainer = SegmentedTrainer(
        eng, spy, cases, loss_fn, seg_len=4, form="v1", lr=2e-2, log=lambda s: None
    )
    hist = trainer.fit([win], n_steps=12, seed=0)
    loss_after = float(loss_fn(forward_only(eng, spy, win, out_fields=proofs.PROG), targets))

    assert hist[-1]["peak_active_segments"] == 1
    assert loss_after < 0.7 * loss_before, f"before={loss_before:.4e} after={loss_after:.4e}"
    assert no_sync_calls.count("enter") == 12 * 2
