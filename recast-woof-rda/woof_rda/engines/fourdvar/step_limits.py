"""Gradient clip, block scaling and step cap of the regional 4dvar minimiser, on one card or split over several.

Radar covers part of the domain and only some levels, so most entries of a hydrometeor or wind control block have a
zero gradient. Statistics taken over the whole block are diluted by those zeros: the block then gets a scale that is
far too large where the observations are, and the analysis overshoots the radar there. Every statistic here is taken
over the entries that carry a gradient (or a step).

Both minimisers call this module, so a run split over several cards takes the same step as the same run on one card.
``StepLayout`` says how the control vector is laid out. With ``comm=None`` every block is whole and no exchange is
made. With a communicator the blocks marked as replicated are held identically by every rank and rank 0 speaks for
them; the others are split by owned cells and their statistics are combined over the ranks. Every rank takes the same
branch because every decision is made on a combined value.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple

import cupy as cp
import numpy as np


class StepLayout:
    def __init__(
        self,
        block_slices: Sequence[Tuple[int, int]],
        block_scales: Sequence[float],
        *,
        comm: Optional[Any] = None,
        block_is_replicated: Optional[Sequence[bool]] = None,
        global_block_sizes: Optional[Sequence[int]] = None,
    ) -> None:
        self.slices = [(int(a), int(b)) for a, b in block_slices]
        self.scales = [float(x) for x in block_scales]
        self.comm = comm
        self.replicated = (
            [bool(x) for x in block_is_replicated] if block_is_replicated is not None else [False] * len(self.slices)
        )
        self.sizes = (
            [int(x) for x in global_block_sizes]
            if global_block_sizes is not None
            else [b - a for a, b in self.slices]
        )

        #: One row per limited spike, for the receipt (clip_gradient).
        self.spikes: list = []
        self._sweep = -1

    def scale(self, i: int) -> float:
        return self.scales[i] if i < len(self.scales) else 1.0

    def _sum(self, values: Sequence[float], i: int) -> np.ndarray:
        local = np.asarray(values, dtype=np.float64)
        if self.comm is None:
            return local
        if self.replicated[i] and self.comm.rank != 0:
            local = np.zeros_like(local)
        return np.asarray(self.comm.allreduce_sum_f64(local), dtype=np.float64)

    def count(self, n: int, i: int) -> int:
        return int(self._sum([n], i)[0])

    def peak(self, magnitude: cp.ndarray, i: int) -> float:
        """Largest magnitude of block ``i`` over every rank."""
        local = float(magnitude.max().get()) if magnitude.size else 0.0
        if self.comm is None:
            return local
        every = self.comm.allgather_1d_f32(cp.asarray(np.array([local], dtype=np.float32)))
        return float(every[0] if self.replicated[i] else every.max())

    def percentile(self, sample: cp.ndarray, n: int, q: float, i: int) -> float:
        """The q-th percentile of all ``n`` entries of the sample over every rank, linear between two entries.

        THE BREAKAGE THIS PREVENTS: large blocks were judged by every 16th of their entries, taken after the active ones
        had been packed together. One entry that rounding moves over the threshold of "active" shifts all later ones, so
        another sixteenth was read and the cap moved by some tenths of a percent: the analysis then depended on the free
        memory of the card. On several cards each rank read its own sixteenth. Only the largest entries decide a high
        percentile, so each rank sends its own largest ones and nothing is sampled.
        """
        at = (n - 1) * q / 100.0
        low = min(int(math.floor(at)), n - 1)
        m = n - low                                      # entries from the lower neighbour to the largest
        if self.comm is not None and self.replicated[i] and self.comm.rank != 0:
            sample = sample[:0]
        k = min(m, int(sample.size))
        if 0 < k < int(sample.size):
            sample = cp.partition(sample, int(sample.size) - k)[int(sample.size) - k:]
        top = cp.asnumpy(sample) if self.comm is None else self.comm.allgather_1d_f32(sample)
        top = np.sort(np.asarray(top, dtype=np.float64))[-m:]
        return float(top[0] + (at - low) * (top[1] - top[0])) if m > 1 else float(top[0])

    def rms(self, values: cp.ndarray, n: int, i: int) -> float:
        """Root mean square of ``values``, which number ``n`` over every rank."""
        if self.comm is None:
            return math.sqrt(float(cp.mean(values.astype(cp.float64) ** 2).get()))
        local = float(cp.sum(values.astype(cp.float64) ** 2).get()) if values.size else 0.0
        return math.sqrt(float(self._sum([local], i)[0]) / max(1, n))


#: A block whose largest entry exceeds this many times the 99.99th percentile of its non-zero entries has a spike.
SPIKE_RATIO = 300.0
#: The background-error smoothing spreads one bad point over thousands of entries, which raises that percentile itself;
#: such a block is known by this many times its 99.9th percentile. Ordinary storm-stage fields reached 585 at most, the
#: two spiked ones 9,630 and 17,900 (Dec 2026). A blow-up over more than 0.1 % of the entries is not seen.
BROAD_SPIKE_RATIO = 2000.0


def clip_gradient(g_in: cp.ndarray, layout: StepLayout) -> cp.ndarray:
    """Soft clip at three times the 99.9th percentile of the active entries, block by block."""
    parts = []
    layout._sweep += 1
    for i, (s0, s1) in enumerate(layout.slices):
        gi = g_in[s0:s1]
        if layout.sizes[i] == 0:
            parts.append(gi)
            continue
        abs_g = cp.abs(gi)
        max_g = layout.peak(abs_g, i)
        if max_g <= 1e-12:
            parts.append(gi)
            continue
        # THE BREAKAGE THIS PREVENTS: now and then a reverse sweep blows up at a few points (1e7 where the block holds
        # 1e3). The active entries below are counted from the block's largest value, so the spike became its own
        # reference: nothing was clipped and the block's scale collapsed for the whole stage. A block without a spike
        # takes the same path as before, bit for bit.
        nonzero = abs_g[abs_g > 0]
        n_nz = layout.count(nonzero.size, i)
        if n_nz >= 10_000:
            top = layout.percentile(nonzero, n_nz, 99.99, i)
            spiked = top > 0.0 and max_g > SPIKE_RATIO * top
            if not spiked:
                wide = layout.percentile(nonzero, n_nz, 99.9, i)
                if wide > 0.0 and max_g > BROAD_SPIKE_RATIO * wide:
                    top, spiked = 10.0 * wide, True
            if spiked:
                lim = np.float32(3.0 * top)
                n_lim = layout.count(int((abs_g > lim).sum()), i)
                layout.spikes.append({"sweep": layout._sweep, "block": i, "largest": float(f"{max_g:.4g}"),
                                      "reference": float(f"{top:.4g}"), "entries_limited": n_lim})
                print(f"[step_limits] block {i}: largest gradient entry {max_g:.3g} is {max_g / top:.3g} times the block's "
                      f"reference {top:.3g}; {n_lim} entries limited", flush=True)
                names = ("u", "v", "w", "th", "qv", "sr", "ss", "sg", "syn_u", "syn_v", "syn_th", "syn_qv", "tskin")
                order = cp.argsort(-abs_g)[:5].get()
                print("[step_limits] SPIKE-AT " + str(names[i] if i < len(names) else i) + f" size {gi.size} " + " ".join(
                    f"{int(k)}:{float(gi[int(k)]):.3g}" for k in order), flush=True)
                gi = cp.clip(gi, -lim, lim)
                abs_g = cp.abs(gi)
                max_g = layout.peak(abs_g, i)
        act = abs_g[abs_g > np.float32(1e-5 * max_g)]
        n_act = layout.count(act.size, i)
        if n_act >= 16:
            p999 = layout.percentile(act, n_act, 99.9, i)
        else:
            p999 = max_g
        cap = np.float32(max(1e-6, 3.0 * p999))
        parts.append(gi / cp.sqrt(np.float32(1.0) + (gi / cap) ** 2))
    return cp.concatenate(parts).astype(cp.float32)


#: No block's scale is more than this many times the smallest one above zero. 10 is better for one report alone (cost 73.2, the
#: lowest, against 79.6) and worse for a full day: 20 August 2026 ended at 1.45 million against 1.15 with 100 and 1.16 with none.
SCALE_SPREAD = 100.0


def block_preconditioner(g_safe: cp.ndarray, layout: StepLayout) -> cp.ndarray:
    """One scale per block: its relative size over the root mean square of its active gradient entries, and at most
    ``SCALE_SPREAD`` times the smallest scale of all blocks.

    THE BREAKAGE THE LIMIT PREVENTS: the background term gives every block a curvature of at least 1, so a block on which
    the reports hardly pull must not step further than the others. Its first gradient is close to zero and its scale was up
    to 270,000 times the smallest: it moved for no reason and the search spent its steps undoing that. One aircraft wind
    alone ended at a cost of 92.7 where 73.2 is the lowest; now at 79.6."""
    scales = []
    for i, (s0, s1) in enumerate(layout.slices):
        gi = g_safe[s0:s1]
        rel = layout.scale(i)
        if layout.sizes[i] == 0 or rel <= 0.0:
            scales.append(np.float32(0.0))
            continue
        abs_g = cp.abs(gi)
        max_g = layout.peak(abs_g, i)
        if max_g <= 1e-12:
            scales.append(np.float32(0.0))
            continue
        act = gi[abs_g > np.float32(1e-3 * max_g)]
        n_act = layout.count(act.size, i)
        rms_i = layout.rms(act, n_act, i) if n_act >= 8 else layout.rms(gi, layout.sizes[i], i)
        scales.append(np.float32(rel / max(1e-6, rms_i)) if rms_i > 1e-12 else np.float32(0.0))
    # Each scale comes from values combined over the cards, so the smallest one is the same on every card.
    most = np.float32(SCALE_SPREAD) * min((s for s in scales if s > 0), default=np.float32(0.0))
    return cp.concatenate([cp.full((s1 - s0,), min(s, most), dtype=cp.float32)
                           for s, (s0, s1) in zip(scales, layout.slices)])


def cap_step(d: cp.ndarray, d_rms: float, max_step_rms: float, layout: StepLayout) -> cp.ndarray:
    """Shorten a step whose root mean square exceeds the limit, over the vector or over one block's active entries."""
    factor = (max_step_rms / d_rms) if d_rms > max_step_rms else 1.0
    for i, (s0, s1) in enumerate(layout.slices):
        rel = layout.scale(i)
        if layout.sizes[i] == 0 or rel <= 0.0:
            continue
        di = d[s0:s1]
        abs_d = cp.abs(di)
        max_d = layout.peak(abs_d, i)
        if max_d <= 1e-12:
            continue
        act = di[abs_d > np.float32(1e-3 * max_d)]
        n_act = layout.count(act.size, i)
        rms_d = layout.rms(act, n_act, i) if n_act >= 4 else max_d
        cap_b = float(max_step_rms) * max(0.5, rel)
        if rms_d > cap_b:
            factor = min(factor, cap_b / rms_d)
    return d * np.float32(factor) if factor < 1.0 else d


def step_lengths(attempt: int, has_history: bool) -> Tuple[float, ...]:
    """The shares of a search direction the line search tries, longest first.

    A direction built from past steps is given up after a sixteenth, and the next one is steepest descent.  Along that one a short
    enough step lowers any cost whose gradient is right, so it goes on to 1/256 before the solver stops: with a sixteenth as its end
    an analysis of 20 Aug 2026 stopped after 8 of its 15 iterations with 58 % of its first cost left, and on 14 July 2026 the first
    step of all was found only at that last length."""
    halvings = (1.0, 0.5, 0.25, 0.125, 0.0625)[min(attempt, 1):]
    return halvings if has_history else halvings + (0.03125, 0.015625, 0.0078125, 0.00390625)
