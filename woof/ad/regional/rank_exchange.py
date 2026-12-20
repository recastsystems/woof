"""Experimental derivatives of a single same-host regional halo exchange.

Call from a coordinator with all ranks ready on their current streams.
Each rank supplies a dictionary of independent, contiguous NumPy or CuPy
arrays, including halos. Supply explicit zeros for absent derivatives.
The operation mutates these arrays. It does not attach a forecast recorder.
"""
from contextlib import nullcontext

import numpy as np


def _device(a):
    return nullcontext() if isinstance(a, np.ndarray) else a.device


def _apply(specs, fields, nz, reverse):
    from tilestream.multigpu import _bands, seam_plan

    if not specs or len(specs) != len(fields):
        raise ValueError("expected one set of fields per tile")
    names = sorted(fields[0])
    halo = specs[0].halo
    phases = {}
    for spec, arrays in zip(specs, fields):
        if sorted(arrays) != names or spec.halo != halo:
            raise ValueError("field names and halo widths must agree across ranks")
        if any(a.dtype not in (np.float32, np.float64) for a in arrays.values()):
            raise TypeError("exchange derivatives require float32 or float64")
    for seam in seam_plan(specs, halo):
        s, d = seam.src_gpu, seam.dst_gpu
        bands, _ = _bands(seam, fields[s], fields[d], nz, specs[s], specs[d], names)
        for band in bands:
            ss = seam.src_sel[band.variant]
            ds = seam.dst_sel[band.variant]
            x, y = fields[s][band.name], fields[d][band.name]
            if seam.axis == "x":
                pair = x[..., ss], y[..., ds]
            else:
                pair = x[..., ss, :], y[..., ds, :]
            phases.setdefault(seam.phase, []).append(pair)

    # A phase reads all senders before any write. On staggered grids a
    # sender can itself be overwritten in that phase. Transpose the
    # overwrite by consuming every destination before adding to any owner.
    for phase in sorted(phases, reverse=reverse):
        packets = []
        for x, y in phases[phase]:
            src, dst = (y, x) if reverse else (x, y)
            with _device(src):
                data = src.copy() if isinstance(src, np.ndarray) else src.get()
                if reverse:
                    src.fill(0)
            packets.append((dst, data))
        for dst, data in packets:
            with _device(dst):
                if not isinstance(dst, np.ndarray):
                    import cupy as cp
                    data = cp.asarray(data)
                if reverse:
                    dst += data
                else:
                    dst[...] = data


def exchange_tl(specs, tangents, nz):
    """Overwrite receiving tangent bands in forward phase order."""
    _apply(specs, tangents, nz, False)


def exchange_ad(specs, cotangents, nz):
    """Accumulate receiving cotangents onto owners in reverse phase order."""
    _apply(specs, cotangents, nz, True)
