# SPDX-License-Identifier: Apache-2.0
"""Experimental PyTorch binding for a built gfs_v17_door.Run.window.

Add rates to the native tendencies before coupling. Read their cotangents
from the dynamics transpose before passing them to the GFS column reverse.
The native window owns one recording at a time.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import weakref

import torch
from torch.autograd.function import once_differentiable

from .engine import SLOT_FIELDS, to_engine, to_torch

FIELDS = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")


class _Recording(list):
    """A weak-referenceable snapshot sequence. Never keep a second tape alive."""


class _Corrected:
    """A view of one physics operator, scoped to one record or reverse."""
    def __init__(self, op, rates, multipliers=None, *, originals=None, rate_steps=0):
        self.op, self.rates, self.rate_steps = op, rates, rate_steps
        self.grad, self.seen = {}, set()
        self.multipliers = multipliers or {}
        self.originals = {} if originals is None else originals
        self.factor_grad = {key: 0. for key in self.originals}
        self.rate_dot, self.factor_dot = {}, {}

    def __getattr__(self, name):
        return getattr(self.op, name)

    def _active(self, k):
        return self.rate_steps == 0 or k < self.rate_steps

    def forward_step(self, k, atm, scal, dt):
        out = dict(self.op.forward_step(k, atm, scal, dt))
        for key, factor in self.multipliers.items():
            name = "d" + key
            if name not in out:
                raise ValueError(f"the GFS step has no {name} tendency to scale")
            if key in self.originals:
                # Only active scalars need the rate before the scale and add.
                # Match param-grad's binary32 tendency at the coupling boundary.
                import cupy as cp
                self.originals[key][k] = cp.asnumpy(out[name].astype(cp.float32, copy=False))
            if factor != 1.:
                out[name] = out[name] * out[name].dtype.type(factor)
        if not self._active(k):
            return out
        for key, table in self.rates.items():
            rate = table[k] if table.ndim == 3 else table
            name = "d" + key
            if name not in out or out[name].shape != rate.shape:
                raise ValueError(f"correction {name} must match the active physics grid, got {rate.shape}")
            out[name] = out[name] + rate
        return out

    def tl_step(self, k, datm, dscal, d_pool, dt):
        import cupy as cp
        rates, pool = self.op.tl_step(k, datm, dscal, d_pool, dt)
        out = dict(rates)
        for key, factor in self.multipliers.items():
            name = "d" + key
            out[name] = out[name] * factor
            if key in self.factor_dot:
                out[name] = out[name] + self.factor_dot[key] * cp.asarray(self.originals[key][k])
        if not self._active(k):
            return out, pool
        for key, table in self.rate_dot.items():
            out["d" + key] = out["d" + key] + (table[k] if table.ndim == 3 else table)
        return out, pool

    def ad_step(self, k, atend, a_pool, dt):
        import cupy as cp
        if k in self.seen:
            raise RuntimeError(f"duplicate reverse of tendency step {k}")
        self.seen.add(k)
        for name, table in self.rates.items():
            if not self._active(k):
                continue
            # The native window may offload these between its dynamics and
            # physics stages. Accumulate shared rates in double precision.
            g = cp.asarray(atend["d" + name], dtype=cp.float64)
            if name not in self.grad:
                self.grad[name] = cp.zeros(table.shape, dtype=cp.float64)
            if table.ndim == 3:
                self.grad[name][k] = g
            else:
                self.grad[name] += g
        if self.originals:
            from ..ad.gfs_v17_door import tendency_dot
            for key, table in self.originals.items():
                self.factor_grad[key] += tendency_dot(atend["d" + key], table[k])
        # The correction was added after scaling, so only the native
        # column reverse receives the transpose of the multiplier.
        if self.multipliers:
            atend = dict(atend)
            for key, factor in self.multipliers.items():
                atend["d"+key] = atend["d"+key] * factor
        return self.op.ad_step(k, atend, a_pool, dt)


@dataclass
class _Call:
    window: object
    steps: int
    initial: tuple
    rates: tuple
    fields: tuple
    multipliers: dict
    saved: object = None
    tape: weakref.ReferenceType | None = None
    originals: dict = field(default_factory=dict)
    rate_steps: int = 0

    def check(self):
        _check_steps(self.window, self.steps)
        if self.tape is None or self.tape() is None or self.tape() is not self.window.state_snaps:
            raise RuntimeError("the GFS recording was replaced. Backpropagate before reusing this Window")

    def check_coverage(self):
        # Use the same exclusions as the derivative door. A dropped operation
        # can pass a dot test when it is absent in both directions.
        from ..ad.gfs_v17_door import not_carried, not_carried_lines
        missing = not_carried_lines("torch_bridge", not_carried(self.window))
        if missing:
            raise RuntimeError("\n".join(missing))

    @contextmanager
    def bind(self, tensors, *, reverse=False):
        import cupy as cp
        w = self.window
        op, x0, old = w.physics_op, w.x0, w.start_saved
        n = len(self.initial)
        view = _Corrected(op, {k: to_engine(t, cp) for k, t in zip(self.rates, tensors[n:])},
                          self.multipliers, originals=self.originals, rate_steps=self.rate_steps)
        try:
            w.physics_op = view
            if self.initial:
                # Use the diagnostic offset of the native comparison forwards.
                from ..ad.compiled import engine as E
                w.x0 = {**x0, **{k: t.detach().cpu().numpy() for k, t in zip(self.initial, tensors)}}
                if not reverse:
                    E.restore_dycore_state(w.dycore, w.x0, rebuild_saved=True)
                    w._offset_start()
                    self.saved = {"saved." + k: cp.asnumpy(getattr(w.dycore.atmosphere.saved, k))
                                  for k in E.SAVED_KEYS}
                w.start_saved = self.saved
            yield view
        finally:
            w.physics_op, w.x0, w.start_saved = op, x0, old


class _Global(torch.autograd.Function):
    @staticmethod
    def forward(ctx, call, *inputs):
        import cupy as cp
        ctx.set_materialize_grads(False)
        ctx.call = call
        ctx.save_for_backward(*inputs)
        ctx.save_for_forward(*inputs)
        with call.bind(inputs):
            snap = call.window.record_forward(call.steps)
            # Native record_forward replaces this list on every call. A weak
            # reference also detects replacement after a Python address reuse.
            call.window.state_snaps = _Recording(call.window.state_snaps)
            call.tape = weakref.ref(call.window.state_snaps)
            return tuple(to_torch(cp.asarray(snap[k])) for k in call.fields)

    @staticmethod
    def jvp(ctx, unused, *directions):
        import cupy as cp
        call = ctx.call
        call.check()
        ni, nr = len(call.initial), len(call.rates)
        with call.bind(ctx.saved_tensors, reverse=True) as view:
            view.rate_dot = {k: to_engine(t, cp) for k, t in zip(call.rates, directions[ni:]) if t is not None}
            view.factor_dot = {k: t.item() for k, t in zip(call.originals, directions[ni+nr:]) if t is not None}
            dx = {k: to_engine(t, cp) for k, t in zip(call.initial, directions) if t is not None}
            for k in FIELDS:
                if k not in dx:
                    dx[k] = cp.zeros(call.window.x0[k].shape, dtype=cp.float32)
            tangent = call.window.run_tl(dx)
            call.check_coverage()
            return tuple(to_torch(cp.asarray(tangent[k], dtype=call.window.x0[k].dtype)) for k in call.fields)

    @staticmethod
    @once_differentiable
    def backward(ctx, *bars):
        import cupy as cp
        call = ctx.call
        call.check()
        inputs = ctx.saved_tensors
        with call.bind(inputs, reverse=True) as view:
            seed = {k: to_engine(g, cp) for k, g in zip(call.fields, bars) if g is not None}
            for k in FIELDS:
                if k not in seed:
                    seed[k] = cp.zeros(call.window.x0[k].shape, dtype=cp.float32)
            initial_grad = call.window.run_ad(seed)
            call.check_coverage()
            if view.seen != set(range(call.steps)):
                raise RuntimeError("the GFS reverse did not visit every tendency step")
            grad = [initial_grad[k] for k in call.initial] + [view.grad[k] for k in call.rates]
            active = inputs[len(grad):]
            return (None, *(to_torch(cp.asarray(g)).to(t) for g, t in zip(grad, inputs)),
                    *(t.new_tensor(view.factor_grad[k]) for k, t in zip(call.originals, active)))


def _check_steps(window, steps):
    limit = getattr(window, "_torch_step_limit", None)
    if limit == 0:
        raise RuntimeError("the global_case context has closed")
    if limit is not None and steps > limit:
        raise ValueError(f"this GFS window was admitted for at most {limit} steps")


def run_global(window, steps, *, rates=None, initial=None, fields=FIELDS, multipliers=None, rate_steps=0):
    """Differentiate the native coupled global GFS v17 window (experimental).

    Pass a built woof.hex.ad.gfs_v17_door.Run.window. Initial overrides
    use the coupled state names and exact shapes of window.x0. Rate tensors
    are [level,cell] or [step,level,cell] on the active CUDA device. Return
    the selected prognostics with mixing ratios in scalars in native order.
    rate_steps limits the correction to the first N steps, with zero meaning
    every step. A fixed rate stays two-dimensional at any duration.
    Pass positive scalar tensors to differentiate physical multipliers. Both
    torch.autograd.forward_ad and ordinary first-order backward are supported.
    """
    import cupy as cp
    rates, initial, fields = rates or {}, initial or {}, tuple(fields)
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    _check_steps(window, steps)
    if type(rate_steps) is not int or rate_steps < 0:
        raise ValueError("rate_steps must be zero or a positive integer")
    if not fields or len(set(fields)) != len(fields) or (set(fields) | set(initial)) - set(FIELDS):
        raise ValueError(f"choose distinct coupled fields from {FIELDS}")
    if set(rates) - set(SLOT_FIELDS):
        raise ValueError(f"unsupported correction. Choose from {SLOT_FIELDS}")
    for k, t in (*initial.items(), *rates.items()):
        if not t.is_cuda or t.device.index != cp.cuda.Device().id or t.dtype not in (torch.float32, torch.float64):
            raise ValueError(f"{k} must be float32 or float64 on the window's active CUDA device")
        if k in initial and tuple(t.shape) != tuple(window.x0[k].shape):
            raise ValueError(f"{k} must match window.x0, expected {window.x0[k].shape}")
        if k in rates and (t.ndim not in (2, 3) or (t.ndim == 3 and t.shape[0] != steps)):
            raise ValueError(f"{k} needs [level,cell] or [{steps},level,cell]")
    from ..tendency_multipliers import FIELDS as names, parse
    active, factors = {}, {}
    for k, v in (multipliers or {}).items():
        if isinstance(v, torch.Tensor):
            if v.ndim or v.dtype not in (torch.float32, torch.float64):
                raise ValueError(f"multiplier {k} must be a scalar float32 or float64")
            active[k] = v
            v = v.detach().item()
        if k not in names:
            raise ValueError(f"unknown tendency multiplier {k}")
        factors.update(parse(f"{k}={v}") or {})
        if k in active:
            factors[k] = float(v)
    call = _Call(window, steps, tuple(initial), tuple(rates), fields, factors,
                 originals={k:{} for k in active}, rate_steps=rate_steps)
    out = _Global.apply(call, *initial.values(), *rates.values(), *active.values())
    return dict(zip(fields, out))
