// GPUWM_RRTMG_FAST=1 (experimental, opt-in): the legacy longwave radiance march and the
// g-point sums in one kernel.  Compiled ONLY appended to the fast longwave module that
// gpuwm/core/rrtmg_fast.py::lw_fast_source assembles from the ordinary longwave source (it
// uses rrtmg_lw.cu's RLW_* words, rlw_exp, NGPTLW/NBNDLW and RLW_TBLINT, and
// rrtmg_lw_chain.cu's RLW_REC6); alone it does not compile, and the ordinary module never
// contains it.
//
// rlw_rtrn_march_accum_fused: grid (ncol,), block 160 (the 140 g-points of one column).
// Each thread marches its g-point's downward radiance from the top, forming taut, the cloud
// optical depth and the effective cloud fraction in the thread as rlw_rtrn_march_inline does,
// and keeps its layer transmittances and sources in per-thread arrays (RLW_FAST_MAXLAY
// layers) for the upward march.  At every level the block sums radiance x wtdiff x
// delwave(band) over the 140 g-points (warp shuffles, then the five warps) and writes the
// level's total and clear fluxes; the seven per-g-point radiance slabs and
// rlw_rtrn_accum_rows are not needed.  The sums are reduced in a different order from
// rlw_rtrn_accum_rows: the fluxes round differently.
#define RLW_FAST_MAXLAY 64
__device__ __forceinline__ float rlw_warp_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

extern "C" __global__ void rlw_rtrn_march_accum_fused(
    int ncol, int nl,
    const float* __restrict__ cldfmc,
    const float* __restrict__ taucmc,
    const int* __restrict__ icldlyr,
    const float* __restrict__ secdiff,
    const float* __restrict__ semiss,
    const float* __restrict__ planklay,
    const float* __restrict__ planklev,
    const float* __restrict__ plankbnd,
    const float* __restrict__ fracs,
    const float* __restrict__ taug,
    const float* __restrict__ taua,
    const float* __restrict__ tau_tbl,
    const float* __restrict__ exp_tbl,
    const float* __restrict__ tfn_tbl,
    float bpade,
    const int* __restrict__ ngb,
    const float* __restrict__ delwave,
    float wtdiff,
    float* __restrict__ totuflux,
    float* __restrict__ totdflux,
    float* __restrict__ totuclfl,
    float* __restrict__ totdclfl)
{
    const int col = blockIdx.x;
    if (col >= ncol || nl > RLW_FAST_MAXLAY) return;
    const int tid = threadIdx.x;
    const bool active = (tid < NGPTLW);
    const int igc = active ? (tid + 1) : 1;
    const int iband = active ? ngb[igc - 1] : 1;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float sd = active ? secdiff[(long long)col * NBNDLW + (iband - 1)] : 0.0f;
    const float w_g = active ? RLW_MU(wtdiff, delwave[iband - 1]) : 0.0f;

    float atrans[RLW_FAST_MAXLAY], atot[RLW_FAST_MAXLAY],
          bbugas[RLW_FAST_MAXLAY], bbutot[RLW_FAST_MAXLAY];

    __shared__ float sm0[5], sm1[5];

#define F_CF(l) cldfmc[((long long)col * nl + ((l) - 1)) * NGPTLW + (igc - 1)]
#define F_TC(l) taucmc[((long long)col * nl + ((l) - 1)) * NGPTLW + (igc - 1)]
#define F_PLLAY(l) planklay[((long long)col * nl + ((l) - 1)) * NBNDLW + (iband - 1)]
#define F_PLLEV(l) planklev[((long long)col * (nl + 1) + (l)) * NBNDLW + (iband - 1)]
#define F_FR(l) fracs[((long long)col * nl + ((l) - 1)) * NGPTLW + (igc - 1)]
#define F_TG(l) taug[((long long)col * nl + ((l) - 1)) * NGPTLW + (igc - 1)]
#define F_TA(l) taua[((long long)col * nl + ((l) - 1)) * NBNDLW + (iband - 1)]

    float radld = 0.0f;
    float radclrd = 0.0f;
    int iclddn = 0;

    if (tid == 0) {
        totdflux[(long long)col * (nl + 1) + nl] = 0.0f;
        totdclfl[(long long)col * (nl + 1) + nl] = 0.0f;
    }

    for (int lev = nl; lev >= 1; --lev) {
        int is_cld_lay = icldlyr[(long long)col * nl + (lev - 1)];
        if (is_cld_lay == 1) iclddn = 1;
        if (active) {
            float plfrac = F_FR(lev);
            float blay = F_PLLAY(lev);
            float dplankup = RLW_SU(F_PLLEV(lev), blay);
            float dplankdn = RLW_SU(F_PLLEV(lev - 1), blay);
            float taut_v = RLW_AD(F_TG(lev), F_TA(lev));
            if (taut_v < 0.0f) taut_v = 0.0f;
            float odepth = RLW_MU(sd, taut_v);
            if (odepth < 0.0f) odepth = 0.0f;
            float bbd;
            if (is_cld_lay == 1) {
                float cf = F_CF(lev);
                float oc = (cf == 1.0f) ? RLW_MU(sd, F_TC(lev)) : 0.0f;
                float ef = (cf == 1.0f) ? RLW_MU(RLW_SU(1.0f, rlw_exp(-oc)), cf) : 0.0f;
                float odtot = RLW_AD(odepth, oc);
                float gassrc, bbdtot, at, ao, bug, but;
                if (odtot < 0.06f) {
                    at = RLW_SU(odepth, RLW_MU(0.5f, RLW_MU(odepth, odepth)));
                    float od_rec = RLW_MU(RLW_REC6, odepth);
                    gassrc = RLW_MU(RLW_MU(plfrac, RLW_AD(blay, RLW_MU(dplankdn, od_rec))), at);
                    ao = RLW_SU(odtot, RLW_MU(0.5f, RLW_MU(odtot, odtot)));
                    float odtot_rec = RLW_MU(RLW_REC6, odtot);
                    bbdtot = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(dplankdn, odtot_rec)));
                    bbd = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(dplankdn, od_rec)));
                    bug = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(dplankup, od_rec)));
                    but = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(dplankup, odtot_rec)));
                } else if (odepth <= 0.06f) {
                    at = RLW_SU(odepth, RLW_MU(0.5f, RLW_MU(odepth, odepth)));
                    float od_rec = RLW_MU(RLW_REC6, odepth);
                    gassrc = RLW_MU(RLW_MU(plfrac, RLW_AD(blay, RLW_MU(dplankdn, od_rec))), at);
                    float tblind = RLW_DV(odtot, RLW_AD(bpade, odtot));
                    int ittot = (int)RLW_AD(RLW_MU(RLW_TBLINT, tblind), 0.5f);
                    float tfactot = tfn_tbl[ittot];
                    bbdtot = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(tfactot, dplankdn)));
                    bbd = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(dplankdn, od_rec)));
                    ao = RLW_SU(1.0f, exp_tbl[ittot]);
                    bug = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(dplankup, od_rec)));
                    but = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(tfactot, dplankup)));
                } else {
                    float tblind = RLW_DV(odepth, RLW_AD(bpade, odepth));
                    int itgas = (int)RLW_AD(RLW_MU(RLW_TBLINT, tblind), 0.5f);
                    float tfacgas = tfn_tbl[itgas];
                    at = RLW_SU(1.0f, exp_tbl[itgas]);
                    bbd = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(tfacgas, dplankdn)));
                    gassrc = RLW_MU(bbd, at);
                    tblind = RLW_DV(odtot, RLW_AD(bpade, odtot));
                    int ittot = (int)RLW_AD(RLW_MU(RLW_TBLINT, tblind), 0.5f);
                    float tfactot = tfn_tbl[ittot];
                    bbdtot = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(tfactot, dplankdn)));
                    ao = RLW_SU(1.0f, exp_tbl[ittot]);
                    bug = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(tfacgas, dplankup)));
                    but = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(tfactot, dplankup)));
                }
                atrans[lev - 1] = at;
                atot[lev - 1] = ao;
                bbugas[lev - 1] = bug;
                bbutot[lev - 1] = but;
                radld = RLW_SU(radld, RLW_MU(radld, RLW_AD(at, RLW_MU(ef, RLW_SU(1.0f, at)))));
                radld = RLW_AD(radld, gassrc);
                radld = RLW_AD(radld, RLW_MU(cf, RLW_SU(RLW_MU(bbdtot, ao), gassrc)));
            } else {
                float at, bug;
                if (odepth <= 0.06f) {
                    at = RLW_SU(odepth, RLW_MU(0.5f, RLW_MU(odepth, odepth)));
                    float od_rec = RLW_MU(RLW_REC6, odepth);
                    bbd = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(dplankdn, od_rec)));
                    bug = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(dplankup, od_rec)));
                } else {
                    float tblind = RLW_DV(odepth, RLW_AD(bpade, odepth));
                    int itr = (int)RLW_AD(RLW_MU(RLW_TBLINT, tblind), 0.5f);
                    float tfac = tfn_tbl[itr];
                    at = RLW_SU(1.0f, exp_tbl[itr]);
                    bbd = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(tfac, dplankdn)));
                    bug = RLW_MU(plfrac, RLW_AD(blay, RLW_MU(tfac, dplankup)));
                }
                atrans[lev - 1] = at;
                bbugas[lev - 1] = bug;
                radld = RLW_AD(radld, RLW_MU(RLW_SU(bbd, radld), at));
            }
            if (iclddn == 1) {
                radclrd = RLW_AD(radclrd, RLW_MU(RLW_SU(bbd, radclrd), atrans[lev - 1]));
            } else {
                radclrd = radld;
            }
        }
        float wd = active ? (radld * w_g) : 0.0f;
        float wdc = (active && iclddn) ? (radclrd * w_g) : wd;
        float s0 = rlw_warp_sum(wd);
        float s1 = iclddn ? rlw_warp_sum(wdc) : s0;
        if (lane == 0) { sm0[warp] = s0; sm1[warp] = s1; }
        __syncthreads();
        if (tid == 0) {
            float td = sm0[0] + sm0[1] + sm0[2] + sm0[3] + sm0[4];
            float tdc = iclddn ? (sm1[0] + sm1[1] + sm1[2] + sm1[3] + sm1[4]) : td;
            totdflux[(long long)col * (nl + 1) + (lev - 1)] = td;
            totdclfl[(long long)col * (nl + 1) + (lev - 1)] = tdc;
        }
        __syncthreads();
    }

    float radlu = 0.0f, radclru = 0.0f;
    if (active) {
        float rad0 = RLW_MU(F_FR(1), plankbnd[(long long)col * NBNDLW + (iband - 1)]);
        float reflect = RLW_SU(1.0f, semiss[(long long)col * NBNDLW + (iband - 1)]);
        radlu = RLW_AD(rad0, RLW_MU(reflect, radld));
        radclru = RLW_AD(rad0, RLW_MU(reflect, radclrd));
    }
    {
        float wu = active ? (radlu * w_g) : 0.0f;
        float wuc = (active && iclddn) ? (radclru * w_g) : wu;
        float s0 = rlw_warp_sum(wu);
        float s1 = iclddn ? rlw_warp_sum(wuc) : s0;
        if (lane == 0) { sm0[warp] = s0; sm1[warp] = s1; }
        __syncthreads();
        if (tid == 0) {
            float tu = sm0[0] + sm0[1] + sm0[2] + sm0[3] + sm0[4];
            float tuc = iclddn ? (sm1[0] + sm1[1] + sm1[2] + sm1[3] + sm1[4]) : tu;
            totuflux[(long long)col * (nl + 1) + 0] = tu;
            totuclfl[(long long)col * (nl + 1) + 0] = tuc;
        }
        __syncthreads();
    }

    for (int lev = 1; lev <= nl; ++lev) {
        int is_cld_lay = icldlyr[(long long)col * nl + (lev - 1)];
        if (active) {
            if (is_cld_lay == 1) {
                float gassrc = RLW_MU(bbugas[lev - 1], atrans[lev - 1]);
                float cf = F_CF(lev);
                float oc = (cf == 1.0f) ? RLW_MU(sd, F_TC(lev)) : 0.0f;
                float ef = (cf == 1.0f) ? RLW_MU(RLW_SU(1.0f, rlw_exp(-oc)), cf) : 0.0f;
                radlu = RLW_SU(radlu, RLW_MU(radlu, RLW_AD(atrans[lev - 1],
                    RLW_MU(ef, RLW_SU(1.0f, atrans[lev - 1])))));
                radlu = RLW_AD(radlu, gassrc);
                radlu = RLW_AD(radlu, RLW_MU(cf, RLW_SU(RLW_MU(bbutot[lev - 1], atot[lev - 1]), gassrc)));
            } else {
                radlu = RLW_AD(radlu, RLW_MU(RLW_SU(bbugas[lev - 1], radlu), atrans[lev - 1]));
            }
            if (iclddn == 1) {
                radclru = RLW_AD(radclru, RLW_MU(RLW_SU(bbugas[lev - 1], radclru), atrans[lev - 1]));
            } else {
                radclru = radlu;
            }
        }
        float wu = active ? (radlu * w_g) : 0.0f;
        float wuc = (active && iclddn) ? (radclru * w_g) : wu;
        float s0 = rlw_warp_sum(wu);
        float s1 = iclddn ? rlw_warp_sum(wuc) : s0;
        if (lane == 0) { sm0[warp] = s0; sm1[warp] = s1; }
        __syncthreads();
        if (tid == 0) {
            float tu = sm0[0] + sm0[1] + sm0[2] + sm0[3] + sm0[4];
            float tuc = iclddn ? (sm1[0] + sm1[1] + sm1[2] + sm1[3] + sm1[4]) : tu;
            totuflux[(long long)col * (nl + 1) + lev] = tu;
            totuclfl[(long long)col * (nl + 1) + lev] = tuc;
        }
        __syncthreads();
    }
#undef F_CF
#undef F_TC
#undef F_PLLAY
#undef F_PLLEV
#undef F_FR
#undef F_TG
#undef F_TA
}
