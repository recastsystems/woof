# SPDX-License-Identifier: Apache-2.0
"""A PyTorch front for woof's native adjoints (experimental, opt-in).

``torch.autograd`` sees an engine window as one differentiable function:
its forward runs the engine's own steps, its backward runs the engine's
native adjoint, and tensors cross between PyTorch and the engine through
DLPack on the card, without a copy to the host.

    import torch
    from woof.ad.torch import EngineModel

    model = EngineModel.from_case("arwen-regional", "storm32", inputs=("thp",), steps=3)
    x = model.initial(requires_grad=True)          # {"thp": tensor on the card, float64}
    y = model(x)                                   # the engine's 3 steps
    loss = ((y["thp"] - target) ** 2).mean()
    loss.backward()                                # the native adjoint: x["thp"].grad

PyTorch is an optional extra: ``pip install "recast-woof[gpu-cu13,regional-torch]"`` (CUDA 13)
or ``pip install "recast-woof[gpu-cu12,regional-torch-cu12]"`` (CUDA 12); nothing in woof
imports this package, and importing it imports PyTorch only when a name that
needs it is used (``EngineModel``, ``Rollout``, ``rollout``).  The engine table
(:mod:`woof.ad.torch.registry`) needs no PyTorch.

Importing it refuses by name (:class:`woof.nvrtc_pairing.CudaPairingError`) an
installed PyTorch built for another CUDA major than the installed CuPy: once
PyTorch is loaded, CuPy would compile woof's kernels with PyTorch's NVRTC and
none would build.  The check reads the installed files only.

Engines: ``arwen-regional`` (the regional adjoint, ``woof.ad.regional``)
is built in.  Another package adds its engine with
:func:`woof.ad.torch.registry.register` or an entry point in the group
``woof.ad.torch_engines``.  Documentation: docs/ad-torch.md.
"""
from __future__ import annotations

from importlib import import_module

from woof.nvrtc_pairing import refuse_torch_cuda_mismatch as _refuse

_refuse(import_torch=False, where="import woof.ad.torch")

__all__ = ["EngineModel", "Rollout", "rollout", "EngineAdapter", "register", "get_engine", "engine_names"]

_LAZY = {
    "EngineModel": ("woof.ad.torch.bridge", "EngineModel"),
    "Rollout": ("woof.ad.torch.bridge", "Rollout"),
    "rollout": ("woof.ad.torch.bridge", "rollout"),
    "EngineAdapter": ("woof.ad.torch.registry", "EngineAdapter"),
    "register": ("woof.ad.torch.registry", "register"),
    "get_engine": ("woof.ad.torch.registry", "get"),
    "engine_names": ("woof.ad.torch.registry", "names"),
}


def __getattr__(name):
    if name in _LAZY:
        mod, attr = _LAZY[name]
        return getattr(import_module(mod), attr)
    raise AttributeError(f"module 'woof.ad.torch' has no attribute {name!r}")
