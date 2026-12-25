"""A sparse matrix times a dense array on the card, compiled here instead of taken from cuSPARSE.

THE BREAKAGE THIS PREVENTS (0.7.13): ``cupyx.scipy.sparse`` multiplies with NVIDIA's cuSPARSE, 366 MB of every install
that only a moving coupled ocean and a moving wave spectrum ever loaded.  With this the GPU extras leave it out
(pyproject.toml, ``gpu-cu12`` and ``gpu-cu13``) and those two options still need nothing extra.
"""
from __future__ import annotations

from .moving_cuda_work import BINARY64_OPTIONS

_SOURCE = r"""
extern "C" __global__ void hex_csr_product(int rows, int columns, const int *start, const int *column,
                                           const double *weight, const double *x, double *out)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (long long)rows * columns) return;
    const int row = (int)(at / columns), right = (int)(at % columns);
    double sum = 0.0;
    for (int k = start[row]; k < start[row + 1]; ++k) sum += weight[k] * x[(long long)column[k] * columns + right];
    out[at] = sum;
}
"""
_THREADS = 128
_kernels: dict = {}


def _kernel(cp):
    device = cp.cuda.Device().id
    if device not in _kernels:
        _kernels[device] = cp.RawKernel(_SOURCE, "hex_csr_product", options=BINARY64_OPTIONS)
    return _kernels[device]


def csr_product(xp, matrix):
    """``matrix`` as something ``@`` multiplies arrays of ``xp`` with: itself on the host, :class:`CsrProduct` on a card."""
    return matrix if xp.__name__ == "numpy" else CsrProduct(matrix)


class CsrProduct:
    """``matrix @ x`` for a SciPy CSR matrix: each row summed in its stored order, in float64."""

    def __init__(self, matrix):
        import cupy as cp
        self.shape = tuple(int(n) for n in matrix.shape)
        self.indptr = cp.asarray(matrix.indptr, dtype=cp.int32)
        self.indices = cp.asarray(matrix.indices, dtype=cp.int32)
        self.data = cp.asarray(matrix.data, dtype=cp.float64)

    def __matmul__(self, x):
        import cupy as cp
        if x.ndim not in (1, 2) or x.shape[0] != self.shape[1]:
            raise ValueError(f"a {self.shape} matrix cannot multiply an array of shape {x.shape}")
        dense = cp.ascontiguousarray(x, dtype=cp.float64)
        out = cp.empty((self.shape[0], *x.shape[1:]), dtype=cp.float64)
        if out.size:
            columns = x.shape[1] if x.ndim == 2 else 1
            _kernel(cp)(((out.size + _THREADS - 1) // _THREADS,), (_THREADS,),
                        (cp.int32(self.shape[0]), cp.int32(columns), self.indptr, self.indices, self.data, dense, out))
        return out
