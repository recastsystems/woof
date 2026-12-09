// ======================================================================
// glibc 2.39 powf as x86-64 glibc runs it on a CPU with FMA and AVX2.
//
// glibc builds sysdeps/ieee754/flt-32/e_powf.c twice on x86-64 and picks
// one at load time (sysdeps/x86_64/fpu/multiarch/e_powf.c, ifunc): the
// plain SSE2 build, and e_powf-fma.c, the same source compiled with
// -mfma -mavx2.  GCC contracts every a*b+c of that source into one fused
// multiply-add in the second build, so on any CPU that has FMA (every
// x86-64 CPU WRF reference runs are made on today) powf returns the words
// of the fused evaluation, not those of the separately rounded one that
// gfk_pow (glibc_flt32.cuh) transcribes.  The two differ by 1 ULP on some
// inputs: powf(0x3bba0b68, 0x3fa41441) is 0x3aad3d73 from glibc on an FMA
// CPU and 0x3aad3d74 from gfk_pow.  That word is Thompson's snow third
// moment smoc = a_ * smo2**b_ (module_mp_thompson.F :3353), and it fed
// the snow fall speed on the 21 May 2024 3 km case from step 11.
//
// Same algorithm, same tables (glibc_flt32.cuh's GFK_POWF_* and
// GFK_EXP2F_*), same special cases (gfk_pow's); only the contractions
// differ.  Which products are fused follows GCC's rule: a product whose
// only use is one addition or subtraction is fused into it; r*r, r2*r2,
// y*logx and y*s have other uses or none and stay rounded.  The source of
// the transcription is the MIT-licensed Arm optimized-routines code named
// in glibc_flt32.cuh's notice, which covers this file too.
//
// Needs glibc_flt32.cuh first.  Only the strict WRF-ordered units include
// it; nothing in a default run compiles it.
// ======================================================================

// e_powf.c log2_inline, fused.
__device__ double gfk_powf_log2_fma(unsigned int ix)
{
    unsigned int tmp = ix - 0x3f330000u;
    int i = (int)((tmp >> 19) & 15u);
    unsigned int top = tmp & 0xff800000u;
    unsigned int iz = ix - top;
    int k = (int)top >> 23;
    double z = (double)__uint_as_float(iz);
    double r = __fma_rn(z, GFK_POWF_INVC[i], -1.0);
    double y0 = DADD(GFK_POWF_LOGC[i], (double)k);
    double r2 = DMUL(r, r);
    double y = __fma_rn(GFK_POWF_A[0], r, GFK_POWF_A[1]);
    double p = __fma_rn(GFK_POWF_A[2], r, GFK_POWF_A[3]);
    double r4 = DMUL(r2, r2);
    double q = __fma_rn(GFK_POWF_A[4], r, y0);
    q = __fma_rn(p, r2, q);
    return __fma_rn(y, r4, q);
}

// e_powf.c exp2_inline (TOINT_INTRINSICS = 0), fused.
__device__ double gfk_powf_exp2_fma(double xd, unsigned long long sign_bias)
{
    double kd = DADD(xd, GFK_EXP2F_SHIFT_SCALED);
    unsigned long long ki = (unsigned long long)__double_as_longlong(kd);
    kd = DSUB(kd, GFK_EXP2F_SHIFT_SCALED);
    double r = DSUB(xd, kd);
    unsigned long long t = GFK_EXP2F_TAB[ki & 31ULL];
    t += (ki + sign_bias) << (52 - 5);
    double s = __longlong_as_double((long long)t);
    double z = __fma_rn(GFK_EXP2F_P0, r, GFK_EXP2F_P1);
    double r2 = DMUL(r, r);
    double y = __fma_rn(GFK_EXP2F_P2, r, 1.0);
    y = __fma_rn(z, r2, y);
    return DMUL(y, s);
}

__device__ float gfk_pow_fma(float x, float y)
{
    unsigned int sign_bias = 0u;
    unsigned int ix = __float_as_uint(x);
    unsigned int iy = __float_as_uint(y);
    if (ix - 0x00800000u >= 0x7f800000u - 0x00800000u || gfk_zeroinfnan(iy)) {
        if (gfk_zeroinfnan(iy)) {
            if (2u * iy == 0u) return 1.0f;
            if (ix == 0x3f800000u) return 1.0f;
            if (2u * ix > 2u * 0x7f800000u || 2u * iy > 2u * 0x7f800000u)
                return FADD(x, y);
            if (2u * ix == 2u * 0x3f800000u) return 1.0f;
            if ((2u * ix < 2u * 0x3f800000u) == !(iy & 0x80000000u))
                return 0.0f;
            return FMUL(y, y);
        }
        if (gfk_zeroinfnan(ix)) {
            float x2 = FMUL(x, x);
            if ((ix & 0x80000000u) && gfk_checkint(iy) == 1) x2 = -x2;
            return (iy & 0x80000000u) ? FDIV(1.0f, x2) : x2;
        }
        if (ix & 0x80000000u) {
            int yint = gfk_checkint(iy);
            if (yint == 0) return __int_as_float(0x7fc00000);
            if (yint == 1) sign_bias = 1u << (5 + 11);
            ix &= 0x7fffffffu;
        }
        if (ix < 0x00800000u) {
            ix = __float_as_uint(FMUL(x, 8388608.0f)) & 0x7fffffffu;
            ix -= 23u << 23;
        }
    }
    double logx = gfk_powf_log2_fma(ix);
    double ylogx = DMUL((double)y, logx);
    unsigned int hi = (unsigned int)
        (((unsigned long long)__double_as_longlong(ylogx) >> 47) & 0xffffULL);
    if (hi >= (unsigned int)
            (((unsigned long long)__double_as_longlong(126.0) >> 47) & 0xffffULL)) {
        if (ylogx > 0x1.fffffffd1d571p+6)
            return sign_bias ? __int_as_float(0xff800000)
                             : __int_as_float(0x7f800000);
        if (ylogx <= -150.0) return sign_bias ? -0.0f : 0.0f;
    }
    return gfk_d2f_rn(gfk_powf_exp2_fma(ylogx, (unsigned long long)sign_bias));
}

