# SPDX-License-Identifier: Apache-2.0
"""Multi-segment checkpointed window training with constant O(1) 1-segment GPU tape VRAM.

Pass 1 (no-record forward rollout):
  Steps sequentially through segments 0 .. M-1 with the model live in the slot and record=False,
  saving only the compact segment-start boundary states x_0, x_1, ..., x_{M-1} (optionally
  offloaded to CPU RAM).

Pass 2 (reverse segment-by-segment checkpointed backprop):
  Iterates m = M-1 down to 0:
    1. Restores segment m's start state x_m into the engine.
    2. Runs ONLY segment m forward with record=True (1-segment tape only).
    3. Scores local boundaries in segment m and injects incoming boundary cotangent g_{m+1}
       at the end of segment m.
    4. Runs reverse through segment m, accumulating exact dL/dW into model.parameters()
       and capturing exact boundary-0 state cotangent dL/dx_m (engine + step-0 model inputs)
       to hand to segment m-1.
    5. Releases segment m's tape immediately before proceeding to m-1.

Supports multi-rank PyTorch DDP via model.no_sync() on intermediate segments (m > 0) so DDP
all-reduces gradients once after segment 0, or via explicit torch.distributed.all_reduce when
using a plain nn.Module in a distributed process group.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import os
import random
import time
from typing import Callable, Mapping, Sequence

import torch

from .autograd import Timings, forward_only, run_window
from .engine import WindowSpec, to_torch


@dataclass(frozen=True)
class SegmentSpec:
    """One contiguous segment of a longer forecast window."""

    window: WindowSpec
    index: int
    global_offset: int
    length: int


@dataclass
class SegmentedResult:
    """Outcome of run_segmented_window after Pass 1 + Pass 2."""

    total_loss: float
    segment_losses: list[float]
    segment_count: int
    peak_active_segments: int
    timings: Timings
    step0_grad: dict[str, torch.Tensor] | None = None


def split_window_into_segments(window: WindowSpec, seg_len: int) -> list[SegmentSpec]:
    """Split a long forecast window into contiguous segments of at most seg_len steps."""
    if int(seg_len) < 1:
        raise ValueError(f"seg_len must be >= 1, got {seg_len}")
    total = int(window.length)
    if total < 1:
        raise ValueError(f"window.length must be >= 1, got {total}")
    seg_len = int(seg_len)
    out: list[SegmentSpec] = []
    offset = 0
    idx = 0
    while offset < total:
        length = min(seg_len, total - offset)
        if isinstance(window.start, int):
            seg_start = window.start + offset
        else:
            seg_start = window.start if offset == 0 else f"{window.start}+{offset}"
        out.append(SegmentSpec(WindowSpec(window.case, seg_start, length), idx, offset, length))
        offset += length
        idx += 1
    return out


def _normalize_segments(segments: Sequence[SegmentSpec | WindowSpec]) -> list[SegmentSpec]:
    out: list[SegmentSpec] = []
    offset = 0
    for idx, item in enumerate(segments):
        if isinstance(item, SegmentSpec):
            out.append(item)
            offset = item.global_offset + item.length
        elif isinstance(item, WindowSpec):
            out.append(SegmentSpec(item, idx, offset, int(item.length)))
            offset += int(item.length)
        else:
            raise TypeError(f"segment must be SegmentSpec or WindowSpec, got {type(item)!r}")
    if not out:
        raise ValueError("segments must be non-empty")
    return out


def _slice_targets(segments: list[SegmentSpec], targets_by_seg, out_fields: tuple[str, ...]) -> list[dict[int, dict[str, torch.Tensor]]]:
    """Accept either per-segment targets (list or {seg_idx: {local_b: ...}}) or flat {global_b: ...}."""
    m = len(segments)
    per_seg: list[dict[int, dict[str, torch.Tensor]]] = []
    if isinstance(targets_by_seg, Sequence) and not isinstance(targets_by_seg, (str, bytes)):
        if len(targets_by_seg) != m:
            raise ValueError(f"expected {m} segment target dicts, got {len(targets_by_seg)}")
        raw_list = list(targets_by_seg)
    elif isinstance(targets_by_seg, Mapping):
        first_val = next(iter(targets_by_seg.values()), None)
        is_nested_by_seg = (
            isinstance(first_val, Mapping)
            and bool(first_val)
            and isinstance(next(iter(first_val.values())), Mapping)
        )
        if is_nested_by_seg:
            raw_list = [targets_by_seg.get(i, {}) for i in range(m)]
        else:
            raw_list = []
            for seg in segments:
                lo, hi = seg.global_offset + 1, seg.global_offset + seg.length
                seg_t = {}
                for gb, fields in targets_by_seg.items():
                    gb_i = int(gb)
                    if lo <= gb_i <= hi:
                        seg_t[gb_i - seg.global_offset] = fields
                raw_list.append(seg_t)
    else:
        raise TypeError("targets_by_seg must be a sequence or mapping")

    for seg_t in raw_list:
        converted = {}
        for b, fields in seg_t.items():
            converted[int(b)] = {
                f: (fields[f] if isinstance(fields[f], torch.Tensor) else to_torch(fields[f]))
                for f in out_fields
                if f in fields
            }
        per_seg.append(converted)
    return per_seg


def _move_grad_dict(g_dict: Mapping[str, torch.Tensor] | None, device: str | torch.device | None):
    if not g_dict:
        return None
    if device is None:
        return {k: v.detach().clone() for k, v in g_dict.items()}
    return {k: v.detach().to(device=device).clone() for k, v in g_dict.items()}


def run_segmented_window(
    engine,
    model,
    segments: Sequence[SegmentSpec | WindowSpec],
    loss_fn: Callable,
    targets_by_seg,
    *,
    out_fields: Sequence[str] | None = None,
    state_fields: Sequence[str] | None = None,
    form: str = "v1",
    keep: str = "inputs",
    passes: int = 2,
    state_checkpoint_device: str = "cpu",
    average_over_boundaries: bool = True,
    ddp_sync: bool = True,
    on_segment_tape: Callable[[str, int, int], None] | None = None,
    timings: Timings | None = None,
) -> SegmentedResult:
    """Two-pass checkpointed segmented forward + reverse backprop with O(1) active tape memory.

    Accumulates exact gradients into model.parameters() (.grad += ...). Caller should zero_grad()
    before calling run_segmented_window (unless intentionally accumulating across multiple windows).
    """
    segs = _normalize_segments(segments)
    m_count = len(segs)
    raw_model = model.module if hasattr(model, "module") else model
    out_fields_t = tuple(out_fields or raw_model.slot_fields)
    state_fields_t = tuple(dict.fromkeys(state_fields or raw_model.slot_fields))
    seg_out_fields = tuple(dict.fromkeys(out_fields_t + state_fields_t))
    t = timings if timings is not None else Timings()

    targets_per_seg = _slice_targets(segs, targets_by_seg, out_fields_t)
    scored_counts = [len(tg) for tg in targets_per_seg]
    total_scored = sum(scored_counts)

    # ------------------------------------------------------------------ Pass 1: No-record forward rollout
    checkpoints: list[dict | None] = [None] * m_count
    pass1_losses: list[float] = [0.0] * m_count
    for m, seg in enumerate(segs):
        if m > 0 and checkpoints[m] is not None:
            engine.restore_state(checkpoints[m])
        scored_b = sorted(targets_per_seg[m].keys())
        captured_x0 = {"done": False}
        if m == 0 and hasattr(engine, "snapshot_state"):
            with torch.no_grad():
                from .autograd import _Run
                run0 = _Run(engine, model, seg.window, [], out_fields_t, "v0", "inputs", 0, Timings())
                p1_states = {}
                bset = set(scored_b)

                def _cb0(k, state):
                    if k == 0 and not captured_x0["done"]:
                        checkpoints[0] = engine.snapshot_state(device=state_checkpoint_device)
                        captured_x0["done"] = True
                    if k in bset:
                        p1_states[k] = run0.read(state, out_fields_t, clone=True)
                    return run0.slot_to_engine(model(run0.read(state, run0.inputs, clone=False)))

                engine.run_forward(seg.window, _cb0, record=False)
                if seg.length in bset:
                    p1_states[seg.length] = run0.read(engine.state(), out_fields_t, clone=True)
        else:
            p1_states = forward_only(engine, model, seg.window, out_fields=out_fields_t, boundaries=scored_b)

        if scored_b:
            with torch.no_grad():
                w_m = (scored_counts[m] / total_scored) if (average_over_boundaries and total_scored > 0) else 1.0
                pass1_losses[m] = float(loss_fn(p1_states, targets_per_seg[m]).detach()) * w_m
        if m + 1 < m_count:
            if not hasattr(engine, "snapshot_state"):
                raise RuntimeError("Segmented checkpointing requires engine.snapshot_state(device=...)")
            checkpoints[m + 1] = engine.snapshot_state(device=state_checkpoint_device)

    total_loss_val = float(sum(pass1_losses))

    # ------------------------------------------------- Pass 2: Reverse segment-by-segment checkpointed backprop
    g_next: dict[str, torch.Tensor] | None = None
    active_tapes = 0
    peak_active_tapes = 0
    step0_grad_final: dict[str, torch.Tensor] | None = None

    for m in range(m_count - 1, -1, -1):
        seg = segs[m]
        scored_b = sorted(targets_per_seg[m].keys())
        need_end = g_next is not None
        if not scored_b and not need_end:
            checkpoints[m] = None
            continue

        if checkpoints[m] is not None:
            engine.restore_state(checkpoints[m])

        req_boundaries = sorted(set(scored_b) | ({seg.length} if need_end else set()))
        capture_init = (m > 0)
        res = run_window(
            engine,
            model,
            seg.window,
            boundaries=req_boundaries,
            out_fields=seg_out_fields,
            form=form,
            keep=keep,
            passes=passes,
            timings=t,
            capture_init_grad=capture_init,
        )
        active_tapes += 1
        peak_active_tapes = max(peak_active_tapes, active_tapes)
        if on_segment_tape is not None:
            on_segment_tape("open", m, active_tapes)

        try:
            seg_obj = None
            if scored_b:
                w_m = (scored_counts[m] / total_scored) if (average_over_boundaries and total_scored > 0) else 1.0
                scored_states = {b: {f: res.states[b][f] for f in out_fields_t} for b in scored_b}
                seg_loss = loss_fn(scored_states, targets_per_seg[m])
                seg_obj = seg_loss * w_m if w_m != 1.0 else seg_loss

            if g_next is not None:
                end_state = res.states[seg.length]
                chain_terms = []
                for f, g in g_next.items():
                    if f in end_state:
                        ef = end_state[f]
                        chain_terms.append((ef * g.to(device=ef.device, dtype=ef.dtype)).sum())
                if chain_terms:
                    chain_dot = torch.stack(chain_terms).sum()
                    seg_obj = chain_dot if seg_obj is None else (seg_obj + chain_dot)

            if seg_obj is not None:
                sync_ctx = model.no_sync() if (ddp_sync and m > 0 and hasattr(model, "no_sync")) else nullcontext()
                with sync_ctx:
                    res.attach(seg_obj).backward()

            g_prev = res.init_state_grad(engine, state_fields=state_fields_t)
            if m == 0:
                step0_grad_final = _move_grad_dict(g_prev, device=None)
            g_next = _move_grad_dict(g_prev, device=state_checkpoint_device) if m > 0 else None
        finally:
            if hasattr(engine, "release_tape"):
                engine.release_tape()
            active_tapes -= 1
            if on_segment_tape is not None:
                on_segment_tape("close", m, active_tapes)
            checkpoints[m] = None
            del res

    if (
        ddp_sync
        and not hasattr(model, "no_sync")
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        world = torch.distributed.get_world_size()
        if world > 1:
            for p in model.parameters():
                if p.requires_grad and p.grad is not None:
                    torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.SUM)
                    p.grad.div_(world)

    return SegmentedResult(
        total_loss=total_loss_val,
        segment_losses=pass1_losses,
        segment_count=m_count,
        peak_active_segments=peak_active_tapes,
        timings=t,
        step0_grad=step0_grad_final,
    )


class SegmentedTrainer:
    """Multi-segment checkpointed trainer (constant 1-segment GPU tape VRAM) with AdamW, clipping, and checkpoints."""

    def __init__(
        self,
        engine,
        model,
        cases,
        loss,
        *,
        seg_len: int,
        form: str = "v1",
        keep: str = "inputs",
        passes: int = 2,
        out_fields=None,
        state_fields=None,
        state_checkpoint_device: str = "cpu",
        average_over_boundaries: bool = True,
        ddp_sync: bool = True,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        clip: float = 1.0,
        held_out=(),
        eval_every: int = 0,
        ckpt_path=None,
        ckpt_every: int = 0,
        log=print,
    ):
        raw_model = model.module if hasattr(model, "module") else model
        self.engine, self.model, self.cases, self.loss = engine, model, cases, loss
        self.seg_len = int(seg_len)
        self.form, self.keep, self.passes = form, keep, passes
        self.out_fields = tuple(out_fields or raw_model.slot_fields)
        self.state_fields = tuple(state_fields or raw_model.slot_fields)
        self.state_checkpoint_device = state_checkpoint_device
        self.average_over_boundaries = average_over_boundaries
        self.ddp_sync = ddp_sync
        self.opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
        self.clip = clip
        self.held_out = list(held_out)
        self.eval_every, self.ckpt_path, self.ckpt_every = eval_every, ckpt_path, ckpt_every
        self.log = log
        self.step_no = 0
        self.history = []
        self.eval_history = []

    def targets(self, window: WindowSpec):
        return {b: {f: to_torch(a[f]) for f in self.out_fields} for b, a in self.cases.targets(window).items()}

    def train_step(self, window: WindowSpec):
        t = Timings()
        t0 = time.perf_counter()
        self.opt.zero_grad(set_to_none=True)
        segs = split_window_into_segments(window, self.seg_len)
        res = run_segmented_window(
            self.engine,
            self.model,
            segs,
            self.loss,
            self.targets(window),
            out_fields=self.out_fields,
            state_fields=self.state_fields,
            form=self.form,
            keep=self.keep,
            passes=self.passes,
            state_checkpoint_device=self.state_checkpoint_device,
            average_over_boundaries=self.average_over_boundaries,
            ddp_sync=self.ddp_sync,
            timings=t,
        )
        params = [p for p in self.model.parameters() if p.requires_grad]
        gnorm = torch.nn.utils.clip_grad_norm_(params, self.clip if self.clip else float("inf"))
        self.opt.step()
        self.step_no += 1
        rec = {
            "step": self.step_no,
            "loss": res.total_loss,
            "gnorm": float(gnorm),
            "segments": res.segment_count,
            "peak_active_segments": res.peak_active_segments,
            "forward": t.forward,
            "record": t.record,
            "reverse": t.reverse,
            "network": t.network,
            "wall": time.perf_counter() - t0,
            "window": window,
        }
        self.history.append(rec)
        self.log(
            f"step {self.step_no} | loss {rec['loss']:.4e} | gnorm {rec['gnorm']:.3e} | "
            f"segs {rec['segments']} (peak {rec['peak_active_segments']}) | {t.line()} | "
            f"window {window.case}@{window.start}+{window.length}"
        )
        return rec

    def evaluate(self):
        if not self.held_out:
            return None
        total = 0.0
        for w in self.held_out:
            states = forward_only(self.engine, self.model, w, out_fields=self.out_fields)
            total += float(self.loss(states, self.targets(w)))
        score = total / len(self.held_out)
        self.eval_history.append((self.step_no, score))
        self.log(f"eval step {self.step_no} | held-out loss {score:.4e} over {len(self.held_out)} windows")
        return score

    def fit(self, windows, n_steps: int, seed: int = 0):
        rng = random.Random(seed)
        order = []
        if self.eval_every:
            self.evaluate()
        for _ in range(n_steps):
            if not order:
                order = list(windows)
                rng.shuffle(order)
            self.train_step(order.pop())
            if self.eval_every and self.step_no % self.eval_every == 0:
                self.evaluate()
            if self.ckpt_path and self.ckpt_every and self.step_no % self.ckpt_every == 0:
                self.save(self.ckpt_path)
        if self.ckpt_path:
            self.save(self.ckpt_path)
        return self.history

    def save(self, path):
        tmp = f"{path}.tmp"
        torch.save(
            {
                "model": self.model.state_dict(),
                "opt": self.opt.state_dict(),
                "step": self.step_no,
                "seg_len": self.seg_len,
                "form": self.form,
                "eval": self.eval_history,
            },
            tmp,
        )
        os.replace(tmp, path)

    def load(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.step_no = ck["step"]
        self.eval_history = list(ck.get("eval", []))
        return ck
