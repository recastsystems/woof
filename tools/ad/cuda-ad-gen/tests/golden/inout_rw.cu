// SPDX-License-Identifier: Apache-2.0
// gpuwm.ad generator golden case: an in-out word read back after this thread stored to it.
extern "C" __global__ void inout_rw(float* __restrict__ a, const float* __restrict__ b, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] = a[i] * b[i];
    a[i] = a[i] + 1.0f;
}
