# SPDX-License-Identifier: Apache-2.0
"""Experimental batched inference and gradients on cached Hex column features."""
from __future__ import annotations

import torch

from .column_features import INPUTS


def batched_rates(model, features: torch.Tensor, *, chunk_cases: int | None = None):
    """Return theta and water-vapor tendencies, each [case,10,cell], in K/s and kg/kg/s.

    Use a float32 ColumnPhysicsCorrector and float32 features [case,cell,31].
    Normalize each case independently before stacking. Leading case and member
    axes may be flattened together by the caller. No files, synchronization,
    compile, autocast or optimizer steps are implicit. The outputs remain in
    the graph. With autocast chosen by the caller the returned rates are cast
    back to float32, without recovering any precision lost inside the network.

    chunk_cases limits temporary batch size. Use activation checkpointing or
    a per-chunk backward when saved activations also need to be bounded.
    """
    if (features.ndim != 3 or not features.shape[0] or not features.shape[1] or
            features.shape[2] != INPUTS or features.dtype != torch.float32):
        raise ValueError(f"expected float32 features [case,cell,{INPUTS}] with nonempty cases and cells")
    if chunk_cases is not None and (type(chunk_cases) is not int or chunk_cases < 1):
        raise ValueError("chunk_cases must be a positive integer")
    if chunk_cases is None or chunk_cases >= features.shape[0]:
        theta, qv = model(features)
    else:
        pairs = [model(x) for x in features.split(chunk_cases)]
        theta = torch.cat([pair[0] for pair in pairs])
        qv = torch.cat([pair[1] for pair in pairs])
    return theta.float(), qv.float()
