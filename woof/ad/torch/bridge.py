# SPDX-License-Identifier: Apache-2.0
"""``EngineModel``: an engine window as a ``torch.nn.Module``, its backward the native adjoint.

The forward of :class:`Rollout` copies the model's base state, writes the
input tensors into its prognostic fields, runs the engine's own steps (nothing
is recorded, so the numbers are the engine's) and returns the requested end
fields.  Its backward makes the same start again, records the same steps and
runs the engine's native adjoint with the incoming gradients as seeds.  Every
tensor crosses through DLPack on the card, with no copy to the host: an input
tensor is read where it lies, and a returned tensor is a copy made on the card
of the engine's array, in the inputs' type.

Precision.  The engines' forward runs in their own type (``float32`` for
the regional engine): a ``float64`` input is rounded to it, and the gradient
is the native adjoint's ``float64`` gradient at the rounded start.  A
``float32`` input gets the same gradient rounded to ``float32`` on the card;
that cast flushes float32 subnormals (below about 1.2e-38) to zero, as CuPy's
own cast does.

Which NVRTC builds the kernels.  ``EngineModel.compiler`` records it
(:func:`woof.nvrtc_pairing.compiler_record`): PyTorch's CUDA build pins its
own NVRTC, the environment holds that one, and a forecast's bytes follow it.
"""
from __future__ import annotations

import time

try:
    import torch
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError("woof.ad.torch needs PyTorch, an optional extra: pip install \"recast-woof[gpu-cu13,regional-torch]\" "
                      "(CUDA 13) or pip install \"recast-woof[gpu-cu12,regional-torch-cu12]\" (CUDA 12)") from exc

from woof import nvrtc_pairing
from woof.ad.torch.registry import EngineAdapter, get as get_engine

nvrtc_pairing.refuse_torch_cuda_mismatch(import_torch=True, where="woof.ad.torch")

__all__ = ["EngineModel", "Rollout", "rollout", "to_cupy", "to_torch"]

_CP_DTYPE = {torch.float32: "float32", torch.float64: "float64"}


def _cp():
    import cupy
    return cupy


def to_cupy(t: "torch.Tensor"):
    """The CUDA tensor ``t`` as a CuPy array over the same memory (no copy)."""
    if not t.is_cuda:
        raise ValueError(f"the PyTorch front works on the card: a tensor on {t.device} was given")
    t = t.detach()
    if not t.is_contiguous():
        t = t.contiguous()
    a = _cp().from_dlpack(t)
    if int(a.data.ptr) != int(t.data_ptr()):   # pragma: no cover - DLPack contract
        raise RuntimeError("DLPack handed over a copy, not the tensor's memory")
    return a


def to_torch(a) -> "torch.Tensor":
    """The CuPy array ``a`` as a CUDA tensor over the same memory (no copy)."""
    cp = _cp()
    a = cp.ascontiguousarray(a)
    t = torch.from_dlpack(a)
    if int(t.data_ptr()) != int(a.data.ptr):   # pragma: no cover - DLPack contract
        raise RuntimeError("DLPack handed over a copy, not the array's memory")
    return t


def _sync_torch():
    torch.cuda.current_stream().synchronize()


def _sync_cupy():
    _cp().cuda.get_current_stream().synchronize()


class EngineModel(torch.nn.Module):
    """``steps`` steps of an engine from a fixed base state, as a module.

    engine    an engine name (``woof.ad.torch.registry.names()``) or an EngineAdapter
    state, cfg
              the base state and its configuration; the module keeps its own copy,
              so later steps of ``state`` do not move it.  Fields not given as
              inputs (and every non-prognostic array: soil, boundaries, clock)
              come from this copy at every call.
    inputs    the fields the module takes, in order (default: all the engine's fields)
    outputs   the end fields it returns (default: ``inputs``)
    steps     engine steps per call
    slots     stored states of the checkpoint schedule in the backward pass
              (None: record the whole window; the gradient bytes are the same)

    Calling it with ``{field: tensor}`` returns ``{field: tensor}``; the tensors
    are on the engine's card, all ``float32`` or all ``float64``.
    """

    def __init__(self, engine, state, cfg, *, inputs=None, outputs=None, steps: int = 1,
                 slots: int | None = None):
        super().__init__()
        if not torch.version.cuda:
            major = nvrtc_pairing.cupy_cuda_major()[0]
            raise RuntimeError(
                f"woof.ad.torch works on the card, and PyTorch {torch.__version__} here is a CPU-only build "
                f"(PyPI's PyTorch for Windows is one).  Install a CUDA build of PyTorch for CuPy's CUDA:\n    "
                + nvrtc_pairing.cuda_torch_line(major))
        if not torch.cuda.is_available():
            raise RuntimeError(f"woof.ad.torch works on the card, and PyTorch {torch.__version__} "
                               f"(a CUDA {torch.version.cuda} build) sees no card in this process")
        # PyTorch is loaded: the NVRTC CuPy binds must be one that can build woof's kernels.
        nvrtc_pairing.refuse_mismatched_nvrtc(where="woof.ad.torch", force=True)
        ad = engine if isinstance(engine, EngineAdapter) else get_engine(engine)
        ad.prepare()
        ad.check(state, cfg)
        self.adapter = ad
        self.inputs = tuple(inputs) if inputs is not None else tuple(ad.fields)
        self.outputs = tuple(outputs) if outputs is not None else self.inputs
        for f in (*self.inputs, *self.outputs):
            if f not in ad.fields:
                raise ValueError(f"{f!r} is not a field of {ad.name} ({', '.join(ad.fields)})")
        if len(set(self.inputs)) != len(self.inputs) or len(set(self.outputs)) != len(self.outputs):
            raise ValueError("a field is named twice among the inputs or the outputs")
        if int(steps) < 1:
            raise ValueError("steps must be at least 1")
        self.steps = int(steps)
        self.slots = None if slots is None else int(slots)
        self.cfg = cfg
        self._base = ad.copy_state(state)
        self.shapes = {f: tuple(ad.get_field(self._base, f).shape) for f in ad.fields}
        cp = _cp()
        self.device = torch.device("cuda", int(cp.cuda.Device().id))
        #: which NVRTC builds the kernels here, with the CuPy and PyTorch beside it
        self.compiler = nvrtc_pairing.compiler_record()
        #: timings of the last call: forward_s, backward_s, steps, slots
        self.last = {}

    @classmethod
    def from_case(cls, engine: str, case: str, **kwargs) -> "EngineModel":
        """A module on one of the engine's built-in cases (``adapter.cases``)."""
        ad = get_engine(engine)
        if ad.build_case is None:
            raise ValueError(f"engine {engine!r} has no built-in cases; pass a state and its configuration")
        if case not in ad.cases:
            raise ValueError(f"{engine!r} has no case {case!r} (cases: {', '.join(ad.cases)})")
        state, cfg = ad.build_case(case)
        return cls(ad, state, cfg, **kwargs)

    # -- tensors in and out ---------------------------------------------------------------------
    def initial(self, dtype=torch.float64, requires_grad: bool = False, fields=None) -> dict:
        """The base state's fields (default: the inputs) as new tensors on the card."""
        if dtype not in _CP_DTYPE:
            raise ValueError("the PyTorch front takes float32 or float64 tensors")
        out = {}
        for f in (fields or self.inputs):
            a = self.adapter.get_field(self._base, f).astype(_CP_DTYPE[dtype])   # a copy
            t = to_torch(a)
            out[f] = t.requires_grad_(True) if requires_grad else t
        _sync_cupy()
        return out

    def _start(self, tensors):
        """A copy of the base state with the input tensors written into its fields."""
        ad = self.adapter
        st = ad.copy_state(self._base)
        _sync_torch()
        for f, t in zip(self.inputs, tensors):
            if tuple(t.shape) != self.shapes[f]:
                raise ValueError(f"{f}: shape {tuple(t.shape)} given, {self.shapes[f]} expected")
            if t.device != self.device:
                raise ValueError(f"{f}: the tensor is on {t.device}, the engine on {self.device}")
            ad.put_field(st, f, to_cupy(t))
        return st

    def forward(self, x: dict, *, steps: int | None = None, slots=...) -> dict:
        missing = [f for f in self.inputs if f not in x]
        if missing:
            raise ValueError(f"inputs missing: {missing}")
        extra = sorted(set(x) - set(self.inputs))
        if extra:
            raise ValueError(f"fields that are not inputs of this module: {extra}")
        n = self.steps if steps is None else int(steps)
        s = self.slots if slots is ... else slots
        outs = Rollout.apply(self, n, s, *[x[f] for f in self.inputs])
        return dict(zip(self.outputs, outs))


class Rollout(torch.autograd.Function):
    """``Rollout.apply(model, steps, slots, *input_tensors) -> output tensors``."""

    @staticmethod
    def forward(ctx, model: EngineModel, steps: int, slots, *tensors):
        dtypes = {t.dtype for t in tensors}
        if len(dtypes) != 1 or next(iter(dtypes)) not in _CP_DTYPE:
            raise ValueError("the inputs must all be float32 or all be float64")
        dtype = next(iter(dtypes))
        t0 = time.perf_counter()
        st = model._start(tensors)
        st = model.adapter.advance(st, model.cfg, int(steps))
        outs = tuple(to_torch(model.adapter.get_field(st, f).astype(_CP_DTYPE[dtype]))   # copies
                     for f in model.outputs)
        _sync_cupy()
        del st
        model.last = {"forward_s": time.perf_counter() - t0, "steps": int(steps), "slots": slots}
        ctx.model, ctx.steps, ctx.slots, ctx.dtype = model, int(steps), slots, dtype
        ctx.save_for_backward(*tensors)
        return outs

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grad_outputs):
        model: EngineModel = ctx.model
        cp = _cp()
        tensors = ctx.saved_tensors
        need = ctx.needs_input_grad[3:]
        none = (None, None, None)
        if not any(need):
            return (*none, *([None] * len(tensors)))
        t0 = time.perf_counter()
        _sync_torch()
        seeds = {f: to_cupy(g).astype(cp.float64, copy=False)
                 for f, g in zip(model.outputs, grad_outputs) if g is not None}
        if not seeds:
            grads = {f: cp.zeros(model.shapes[f], dtype=cp.float64) for f in model.inputs}
        else:
            st = model._start(tensors)
            grads = model.adapter.gradient(st, model.cfg, ctx.steps, seeds, ctx.slots)
            del st
        out = []
        for f, t, k in zip(model.inputs, tensors, need):
            if not k:
                out.append(None)
                continue
            g = grads[f]
            out.append(to_torch(g if ctx.dtype == torch.float64 else g.astype(_CP_DTYPE[ctx.dtype])))
        _sync_cupy()
        model.last = {**model.last, "backward_s": time.perf_counter() - t0}
        return (*none, *out)


def rollout(model: EngineModel, x: dict, *, steps: int | None = None, slots=...) -> dict:
    """The same as ``model(x, steps=..., slots=...)``."""
    return model(x, steps=steps, slots=slots)
