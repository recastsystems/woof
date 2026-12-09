// Correctly rounded binary32 atan2 on the device: cm_atan2f(y, x).
//
// A line-for-line CUDA transcription of CORE-MATH cr_atan2f
// (core-math/atan2f.c beside this file, CORE-MATH 284b3b0e198042c38f5c30316f696786b10816b0
// src/binary32/atan2/atan2f.c; MIT licence, LICENSE.core-math beside this file).
// Copyright (c) 2022-2025 Alexei Sibidanov and Paul Zimmermann.
//
// WHY IT IS HERE.  gfortran's real(4) atan2 is glibc's atan2f.  Since glibc 2.41 that is CORE-MATH's
// correctly rounded atan2f, so on the pinned MPAS-A v8.4.2 reference host (glibc 2.43) every native
// atan2f word is the correctly rounded angle.  bl_gwdo.F90:338 turns that angle into one of eight wind
// sectors with NINT, so one ULP decides the sector on a boundary, and the sector decides which
// orographic statistics the whole column's drag uses.  The rounding is the answer, not an accident of
// the algorithm, so any faithful transcription returns glibc 2.43's word for every input.
//
// Every double operation below is written with an explicit round-to-nearest intrinsic and fma() is
// the IEEE fused multiply-add the C source asks for (__builtin_fma), so the words do not depend on
// the unit's --fmad setting.  Division is IEEE double division (CUDA double '/' is always correctly
// rounded).  errno is not set (the C source sets it only under CORE_MATH_SUPPORT_ERRNO).
// Held to this host's glibc 2.43 atan2f by tools/strict_seed_columns/atan2f_cr_probe.py.
//
// CORE-MATH licence (MIT), as in the original file:
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#ifndef HEX_CORE_MATH_ATAN2F_CUH
#define HEX_CORE_MATH_ATAN2F_CUH

#define CM_ADD(a, b) __dadd_rn((a), (b))
#define CM_SUB(a, b) __dsub_rn((a), (b))
#define CM_MUL(a, b) __dmul_rn((a), (b))
#define CM_DIV(a, b) __ddiv_rn((a), (b))

__device__ __forceinline__ double cm_atan2f_muldd(double xh, double xl, double ch, double cl, double *l)
{
    double ahlh = CM_MUL(ch, xl), alhh = CM_MUL(cl, xh), ahhh = CM_MUL(ch, xh);
    double ahhl = fma(ch, xh, -ahhh);
    ahhl = CM_ADD(ahhl, CM_ADD(alhh, ahlh));
    ch = CM_ADD(ahhh, ahhl);
    *l = CM_ADD(CM_SUB(ahhh, ch), ahhl);
    return ch;
}

__constant__ double CM_ATAN2F_C[32][2] = {
    {0x1p+0, -0x1.8c1dac5492248p-87}, {-0x1.5555555555555p-2, -0x1.55553bf3a2abep-56},
    {0x1.999999999999ap-3, -0x1.99deed1ec9071p-57}, {-0x1.2492492492492p-3, -0x1.fd99c8d18269ap-58},
    {0x1.c71c71c71c717p-4, -0x1.651eee4c4d9dp-61}, {-0x1.745d1745d1649p-4, -0x1.632683d6c44a6p-58},
    {0x1.3b13b13b11c63p-4, 0x1.bf69c1f8af41dp-58}, {-0x1.11111110e6338p-4, 0x1.3c3e431e8bb68p-61},
    {0x1.e1e1e1dc45c4ap-5, -0x1.be2db05c77bbfp-59}, {-0x1.af286b8164b4fp-5, 0x1.a4673491f0942p-61},
    {0x1.86185e9ad4846p-5, 0x1.e12e32d79fceep-59}, {-0x1.642c6d5161faep-5, 0x1.3ce76c1ca03fp-59},
    {0x1.47ad6f277e5bfp-5, -0x1.abd8d85bdb714p-60}, {-0x1.2f64a2ee8896dp-5, 0x1.ef87d4b615323p-61},
    {0x1.1a6a2b31741b5p-5, 0x1.a5d9d973547eep-62}, {-0x1.07fbdad65e0a6p-5, -0x1.65ac07f5d35f4p-61},
    {0x1.ee9932a9a5f8bp-6, 0x1.f8b9623f6f55ap-61}, {-0x1.ce8b5b9584dc6p-6, 0x1.fe5af96e8ea2dp-61},
    {0x1.ac9cb288087b7p-6, -0x1.450cdfceaf5cap-60}, {-0x1.84b025351f3e6p-6, 0x1.579561b0d73dap-61},
    {0x1.52f5b8ecdd52bp-6, 0x1.036bd2c6fba47p-60}, {-0x1.163a8c44909dcp-6, 0x1.18f735ffb9f16p-60},
    {0x1.a400dce3eea6fp-7, -0x1.c90569c0c1b5cp-61}, {-0x1.1caa78ae6db3ap-7, -0x1.4c60f8161ea09p-61},
    {0x1.52672453c0731p-8, 0x1.834efb598c338p-62}, {-0x1.5850c5be137cfp-9, -0x1.445fc150ca7f5p-63},
    {0x1.23eb98d22e1cap-10, -0x1.388fbaf1d783p-64}, {-0x1.8f4e974a40741p-12, 0x1.271198a97da34p-66},
    {0x1.a5cf2e9cf76e5p-14, -0x1.887eb4a63b665p-68}, {-0x1.420c270719e32p-16, 0x1.efd595b27888bp-71},
    {0x1.3ba2d69b51677p-19, -0x1.4fb06829cdfc7p-73}, {-0x1.29b7e6f676385p-23, -0x1.a783b6de718fbp-77}};
__constant__ double CM_ATAN2F_CN[7] = {
    0x1p+0, 0x1.40e0698f94c35p+1, 0x1.248c5da347f0dp+1, 0x1.d873386572976p-1, 0x1.46fa40b20f1dp-3,
    0x1.33f5e041eed0fp-7, 0x1.546bbf28667c5p-14};
__constant__ double CM_ATAN2F_CD[7] = {
    0x1p+0, 0x1.6b8b143a3f6dap+1, 0x1.8421201d18ed5p+1, 0x1.8221d086914ebp+0, 0x1.670657e3a07bap-2,
    0x1.0f4951fd1e72dp-5, 0x1.b3874b8798286p-11};
#define CM_ATAN2F_PI   0x1.921fb54442d18p+1
#define CM_ATAN2F_PI2  0x1.921fb54442d18p+0
#define CM_ATAN2F_PI2L 0x1.1a62633145c07p-54
__constant__ double CM_ATAN2F_OFF[8] = {0.0f, CM_ATAN2F_PI2, CM_ATAN2F_PI, CM_ATAN2F_PI2,
                                       -0.0f, -CM_ATAN2F_PI2, -CM_ATAN2F_PI, -CM_ATAN2F_PI2};
__constant__ double CM_ATAN2F_OFFL[8] = {0.0f, CM_ATAN2F_PI2L, 2 * CM_ATAN2F_PI2L, CM_ATAN2F_PI2L,
                                        -0.0f, -CM_ATAN2F_PI2L, -2 * CM_ATAN2F_PI2L, -CM_ATAN2F_PI2L};

__device__ double cm_atan2f_polydd(double xh, double xl, double *l)
{
    int i = 31;
    double ch = CM_ATAN2F_C[i][0], cl = CM_ATAN2F_C[i][1];
    while (--i >= 0) {
        ch = cm_atan2f_muldd(xh, xl, ch, cl, &cl);
        double th = CM_ADD(ch, CM_ATAN2F_C[i][0]), tl = CM_ADD(CM_SUB(CM_ATAN2F_C[i][0], th), ch);
        ch = th;
        cl = CM_ADD(cl, CM_ADD(tl, CM_ATAN2F_C[i][1]));
    }
    *l = cl;
    return ch;
}

// for y/x tiny, use Taylor approximation z - z^3/3 where z=y/x
__device__ float cm_atan2f_tiny(float y, float x)
{
    double dy = y, dx = x;
    double z = CM_DIV(dy, dx);
    double e = fma(-z, (double)x, (double)y);
    const double c = -0x1.5555555555555p-2;  // -1/3 rounded to nearest
    double zz = CM_MUL(z, z);
    double cz = CM_MUL(c, z);
    e = CM_ADD(CM_DIV(e, dx), CM_MUL(cz, zz));
    unsigned long long t = (unsigned long long)__double_as_longlong(z);
    if ((t & 0xfffffffull) == 0) {           // boundary case
        if (CM_MUL(z, e) > 0) t += 1;
        else t -= 1;
    }
    return __double2float_rn(__longlong_as_double((long long)t));
}

__device__ float cm_atan2f(float y, float x)
{
    const double sgn[2] = {1, -1};
    const double m[2] = {0, 1};
    unsigned int ux = __float_as_uint(x), uy = __float_as_uint(y);
    unsigned int ax = ux & (~0u >> 1), ay = uy & (~0u >> 1);
    if (ay >= (0xffu << 23) || ax >= (0xffu << 23)) {          // x or y is nan or inf
        if (ay > (0xffu << 23)) return x + y;                   // case y nan
        if (ax > (0xffu << 23)) return x + y;                   // case x nan
        unsigned int yinf = ay == (0xffu << 23), xinf = ax == (0xffu << 23);
        if (yinf & xinf) {
            if (ux >> 31) return __double2float_rn(CM_MUL(0x1.2d97c7f3321d2p+1, sgn[uy >> 31]));  // +/-3pi/4
            else return __double2float_rn(CM_MUL(0x1.921fb54442d18p-1, sgn[uy >> 31]));          // +/-pi/4
        }
        if (xinf) {
            if (ux >> 31) return __double2float_rn(CM_MUL(CM_ATAN2F_PI, sgn[uy >> 31]));
            else return __double2float_rn(CM_MUL(0.0, sgn[uy >> 31]));
        }
        if (yinf) return __double2float_rn(CM_MUL(CM_ATAN2F_PI2, sgn[uy >> 31]));
    }
    if (ay == 0) {
        if (!ax) {
            unsigned int i = (uy >> 31) * 4 + (ux >> 31) * 2;
            if (ux >> 31) return __double2float_rn(CM_ADD(CM_ATAN2F_OFF[i], CM_ATAN2F_OFFL[i]));
            else return __double2float_rn(CM_ATAN2F_OFF[i]);
        }
        if (!(ux >> 31)) return __double2float_rn(CM_MUL(0.0, sgn[uy >> 31]));
    }
    unsigned int gt = ay > ax, i = (uy >> 31) * 4 + (ux >> 31) * 2 + gt;

    double zx = x, zy = y;
    double z = CM_DIV(CM_ADD(CM_MUL(m[gt], zx), CM_MUL(m[1 - gt], zy)),
                      CM_ADD(CM_MUL(m[gt], zy), CM_MUL(m[1 - gt], zx)));
    // z = x/y if |y| > |x|, and z = y/x otherwise
    double r;
    int d = (int)ax - (int)ay;
    if (d < (27 << 23) && d > (-(27 << 23))) {
        double z2 = CM_MUL(z, z), z4 = CM_MUL(z2, z2), z8 = CM_MUL(z4, z4);
        double cn0 = CM_ADD(CM_ATAN2F_CN[0], CM_MUL(z2, CM_ATAN2F_CN[1]));
        double cn2 = CM_ADD(CM_ATAN2F_CN[2], CM_MUL(z2, CM_ATAN2F_CN[3]));
        double cn4 = CM_ADD(CM_ATAN2F_CN[4], CM_MUL(z2, CM_ATAN2F_CN[5]));
        double cn6 = CM_ATAN2F_CN[6];
        cn0 = CM_ADD(cn0, CM_MUL(z4, cn2));
        cn4 = CM_ADD(cn4, CM_MUL(z4, cn6));
        cn0 = CM_ADD(cn0, CM_MUL(z8, cn4));
        double cd0 = CM_ADD(CM_ATAN2F_CD[0], CM_MUL(z2, CM_ATAN2F_CD[1]));
        double cd2 = CM_ADD(CM_ATAN2F_CD[2], CM_MUL(z2, CM_ATAN2F_CD[3]));
        double cd4 = CM_ADD(CM_ATAN2F_CD[4], CM_MUL(z2, CM_ATAN2F_CD[5]));
        double cd6 = CM_ATAN2F_CD[6];
        cd0 = CM_ADD(cd0, CM_MUL(z4, cd2));
        cd4 = CM_ADD(cd4, CM_MUL(z4, cd6));
        cd0 = CM_ADD(cd0, CM_MUL(z8, cd4));
        r = CM_DIV(cn0, cd0);
    } else {
        r = 1;
    }
    z = CM_MUL(z, sgn[gt]);
    r = CM_ADD(CM_MUL(z, r), CM_ATAN2F_OFF[i]);
    unsigned long long res = (unsigned long long)__double_as_longlong(r);
    if (((res + 8) & 0xfffffff) <= 16) {
        // check tiny y/x
        if (ay < ax && ((ax - ay) >> 23 >= 25)) return cm_atan2f_tiny(y, x);
        double zh, zl;
        if (!gt) {
            zh = CM_DIV(zy, zx);
            zl = CM_DIV(fma(zh, -zx, zy), zx);
        } else {
            zh = CM_DIV(zx, zy);
            zl = CM_DIV(fma(zh, -zy, zx), zy);
        }
        double z2l, z2h = cm_atan2f_muldd(zh, zl, zh, zl, &z2l);
        double pl, ph = cm_atan2f_polydd(z2h, z2l, &pl);
        zh = CM_MUL(zh, sgn[gt]);
        zl = CM_MUL(zl, sgn[gt]);
        ph = cm_atan2f_muldd(zh, zl, ph, pl, &pl);
        double sh = CM_ADD(ph, CM_ATAN2F_OFF[i]);
        double sl = CM_ADD(CM_ADD(CM_ADD(CM_SUB(CM_ATAN2F_OFF[i], sh), ph), pl), CM_ATAN2F_OFFL[i]);
        float rf = __double2float_rn(sh);
        double th = rf, dh = CM_SUB(sh, th), tm = CM_ADD(dh, sl);
        unsigned long long tth = (unsigned long long)__double_as_longlong(th);
        if (CM_ADD(th, CM_MUL(th, 0x1p-60)) == CM_SUB(th, CM_MUL(th, 0x1p-60))) {
            tth &= (unsigned long long)0x7ff << 52;
            tth -= (unsigned long long)24 << 52;
            if (fabs(tm) > __longlong_as_double((long long)tth)) tm = CM_MUL(tm, 1.25);
            else tm = CM_MUL(tm, 0.75);
        }
        r = CM_ADD(th, tm);
    }
    return __double2float_rn(r);
}

#undef CM_ADD
#undef CM_SUB
#undef CM_MUL
#undef CM_DIV
#endif  // HEX_CORE_MATH_ATAN2F_CUH
