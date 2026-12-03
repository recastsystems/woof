// SPDX-License-Identifier: Apache-2.0
// A small column kernel of our own for the generator's golden files: a
// branch, a helper, a const table and standard maths functions.
typedef float real;

static const real WEIGHTS[3] = {0.25f, 0.5f, 0.25f};

__device__ real saturation(real t)
{
    return 6.112f * expf(17.67f * (t - 273.15f) / (t - 29.65f));
}

extern "C" __global__
void column_relax(const real* __restrict__ t, const real* __restrict__ q,
                  real* __restrict__ qout, real* __restrict__ rate,
                  real tau, int nz, int ncol)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    for (int k = 0; k < nz; ++k) {
        int i = k * ncol + c;
        real qs = 0.622f * saturation(t[i]) / 1000.0f;
        real excess = q[i] - qs;
        real r = excess > 0.0f ? excess / tau : 0.0f;
        if (k > 0 && k < nz - 1) {
            r = WEIGHTS[0] * r + WEIGHTS[1] * r + WEIGHTS[2] * sqrtf(r * r + 1.0e-12f);
        }
        rate[i] = r;
        qout[i] = q[i] - r * tau;
    }
}
