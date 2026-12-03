// SPDX-License-Identifier: Apache-2.0
// gpuwm.ad generator golden case: clamps whose non-finite result the compiled forward fixes itself.
// fmaxf(0, fminf(1, x)) of a NaN is 0 in the compiled forward (one saturating instruction), not the
// IEEE 1; tests/test_ad_clamp_nan_gpu.py runs these files beside this source on the card.
extern "C" __global__ void clamp01(const float* __restrict__ x, float* __restrict__ y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = fmaxf(0.0f, fminf(1.0f, x[i]));
}

extern "C" __global__ void clamp01_product(const float* __restrict__ a, const float* __restrict__ b,
                                           float* __restrict__ y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float r = 1.0f / b[i];
    y[i] = fmaxf(0.0f, fminf(1.0f, a[i] * r - r)) * 2.0f + a[i];
}

extern "C" __global__ void min_one(const float* __restrict__ x, float* __restrict__ y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = fminf(1.0f, x[i]);
}
