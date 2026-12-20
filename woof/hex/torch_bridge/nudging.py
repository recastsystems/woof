# SPDX-License-Identifier: Apache-2.0
"""Large-scale relaxation on the native sphere or a regional subdomain (experimental)."""
from __future__ import annotations

import math

import torch
from torch import nn


class _Filter(torch.autograd.Function):
    # A symmetric polynomial in the area-normalized Laplacian. Its transpose
    # uses exactly the same recurrence and stores no intermediate graph fields.
    @staticmethod
    def forward(ctx, x, operator, coefficients):
        # Fixed geometry is already owned by the module. Do not copy its
        # sparse CSR matrix through dense saved-tensor offload hooks.
        ctx.operator = operator
        ctx.coefficients = coefficients
        prev = x
        cur = torch.sparse.mm(operator, x)
        out = coefficients[0]*prev + coefficients[1]*cur
        for c in coefficients[2:]:
            prev, cur = cur, 2*torch.sparse.mm(operator, cur) - prev
            out = out + c*cur
        return out

    @staticmethod
    def backward(ctx, grad):
        return _Filter.apply(grad.contiguous(), ctx.operator, ctx.coefficients), None, None


class SpectralNudging(nn.Module):
    """Relax large scales of level-major cell fields toward a differentiable target.

    For discrete wavenumber k (square root of a finite-volume Laplacian
    eigenvalue), the response is exp(-log(2)*(k*wavelength_m/(2*pi))**2).
    No flux crosses the edge of the mesh. The area-weighted mean passes
    unchanged. The complete mesh is needed, including at a refinement seam.
    """

    def __init__(self, mesh, *, wavelength_m, timescale_s):
        super().__init__()
        import numpy as np
        from scipy.special import ive
        if not all(math.isfinite(v) and v > 0 for v in (wavelength_m, timescale_s)):
            raise ValueError("wavelength_m and timescale_s must be positive and finite")
        if mesh.conductance is None:
            raise ValueError("spectral nudging needs dvEdge and dcEdge")
        self.mesh = mesh
        area = mesh.area.double()
        n = len(area)
        a, b = mesh.cells.T
        live = (a >= 0) & (b >= 0)
        i, j = a[live], b[live]
        c = mesh.conductance[live].double()
        if (not len(i) or not (area > 0).all() or not torch.isfinite(c).all() or (c < 0).any()):
            raise ValueError("expected positive cell areas and nonnegative finite edge conductances")
        degree = torch.zeros_like(area).index_add_(0,i,c).index_add_(0,j,c) / area
        # Eigenvalues of I - L / max(degree) lie in [-1,1] by the row bound.
        bound = float(degree.max())
        if not bound > 0:
            raise ValueError("the mesh has no conducting internal edge")
        diag = torch.arange(n, device=area.device)
        idx = torch.stack((torch.cat((i,j,diag)), torch.cat((j,i,diag))))
        edge = (c/bound) / (area[i]*area[j]).sqrt()
        values = torch.cat((edge,edge,1-degree/bound)).to(mesh.area.dtype)
        op = torch.sparse_coo_tensor(idx,values,(n,n),check_invariants=True).coalesce()
        self.register_buffer("operator",op.to_sparse_csr(),persistent=False)
        self.register_buffer("root_area",area.sqrt().to(mesh.area.dtype),persistent=False)
        length = math.log(2)*(wavelength_m/(2*math.pi))**2 * bound
        # Scaled Bessel coefficients of exp(length*(x-1)), normalized at x=1.
        terms = np.arange(16 + math.ceil(9*math.sqrt(length)))
        w = 2*ive(terms,length)
        w[0] *= .5
        if not np.isfinite(w).all() or w.sum() < 1 - 1.e-10:
            raise ValueError("spectral expansion did not converge for the requested wavelength and mesh")
        self.coefficients = tuple((w/w.sum()).tolist())
        self.timescale_s = timescale_s

    def lowpass(self, x):
        if x.shape[-1] != len(self.root_area) or x.dtype != self.root_area.dtype:
            raise ValueError("use the mesh's unpadded cells and floating type")
        values = (x*self.root_area).reshape(-1,len(self.root_area)).T.contiguous()
        y = _Filter.apply(values, self.operator, self.coefficients)
        return y.T.reshape_as(x)/self.root_area

    def forward(self, state, target, seconds):
        """Return updated fields. Supply only the cell variables to nudge in target."""
        if not target or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("give a nonempty target and positive elapsed seconds")
        out = dict(state)
        for k, ref in target.items():
            if k not in state or state[k].shape != ref.shape:
                raise ValueError(f"target {k} must match the corresponding state field")
            out[k] = state[k] - math.expm1(-seconds/self.timescale_s)*self.lowpass(ref-state[k])
        return out

    def rates(self, state, target):
        """Instantaneous cell tendencies, suitable for the external tendency slot."""
        return {k:self.lowpass(v-state[k])/self.timescale_s for k,v in target.items()}
