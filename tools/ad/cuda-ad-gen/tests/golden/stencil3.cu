// SPDX-License-Identifier: Apache-2.0
// A small periodic stencil of our own for the generator's golden files.
typedef float real;

extern "C" __global__
void stencil3(const real* __restrict__ f, real* __restrict__ tend, real k, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int l = (i + n - 1) % n, r = (i + 1) % n;
    tend[i] += k * (f[l] - 2.0f * f[i] + f[r]);
}
