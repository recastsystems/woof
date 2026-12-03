// SPDX-License-Identifier: Apache-2.0
// Must be refused: the double log drops the derivative of x.
typedef float real;

extern "C" __global__
void refused_cast(const real* __restrict__ x, real* __restrict__ y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = (real)log((double)x[i]);
}
