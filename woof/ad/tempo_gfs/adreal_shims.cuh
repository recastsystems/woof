// SPDX-License-Identifier: Apache-2.0
// adreal_shims.cuh (gpuwm.ad.tempo_gfs): adreal.cuh is the hex house tape copied byte for byte (pinned by
// sha256).  It carries active overloads for maths the hex forward calls and the engine TEMPO v3.2.5 column
// never calls (Thompson's aa maths, the binary32 gfk/glibc helpers).  Those overloads name ::functions, so
// the module declares them here with their plain binary64/binary32 meaning; nothing in this twin calls any
// of them (the active column code calls tempo_exp / tempo_log / tempo_pow / tempo_log10, sqrt, tgamma,
// fabs, copysign, atan2 and hypot only).
__device__ __forceinline__ float thompson_aa_expf(float x) { return expf(x); }
__device__ __forceinline__ double thompson_aa_exp(double x) { return exp(x); }
__device__ __forceinline__ float thompson_aa_logf(float x) { return logf(x); }
__device__ __forceinline__ double thompson_aa_log(double x) { return log(x); }
__device__ __forceinline__ float thompson_aa_log10f(float x) { return log10f(x); }
__device__ __forceinline__ double thompson_aa_log10(double x) { return log10(x); }
__device__ __forceinline__ float ubm_log10f(float x) { return log10f(x); }
__device__ __forceinline__ float gfk_exp(float x) { return expf(x); }
__device__ __forceinline__ float gfk_log(float x) { return logf(x); }
__device__ __forceinline__ float glibc_cosf(float x) { return cosf(x); }
__device__ __forceinline__ float glibc_sinf(float x) { return sinf(x); }
__device__ __forceinline__ float gfk_tgamma(float x) { return tgammaf(x); }
__device__ __forceinline__ float thompson_aa_powf(float x, float y) { return powf(x, y); }
__device__ __forceinline__ double thompson_aa_pow(double x, double y) { return pow(x, y); }
__device__ __forceinline__ float gfk_pow(float x, float y) { return powf(x, y); }
__device__ __forceinline__ double thompson_aa_hypot(double x, double y) { return hypot(x, y); }
__device__ __forceinline__ double thompson_aa_atan2(double y, double x) { return atan2(y, x); }
