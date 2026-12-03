// SPDX-License-Identifier: Apache-2.0
// A kernel of our own whose scalar is a typedef and which reads a passive array of it.
#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;

extern "C" __global__
void masked_scale(const real* __restrict__ x, const real* __restrict__ mask, real* __restrict__ y,
                  real k, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = mask[i] * k * x[i] * x[i];
}
