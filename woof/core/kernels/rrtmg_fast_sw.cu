// GPUWM_RRTMG_FAST=1 (experimental, opt-in): the legacy shortwave spectral solver and band
// sums in one kernel.  Compiled ONLY appended to the fast shortwave module that
// gpuwm/core/rrtmg_fast.py::sw_fast_source assembles from kernels/rrtmg_sw.cu (it uses that
// file's real/AD/MU words, rsw_reftra_layer, rsw_etbl and table offsets); alone it does not
// compile, and the ordinary module never contains it.
//
// rsw_spcvmc_fused_b: grid (ncol,), block 128 (the 112 g-points of one column, 16 idle lanes).
// - No per-thread global workspace, no six per-g-point flux slabs, no rsw_spc_accum_b, no
//   atomics: two shared profiles s_rup[n1][112] and s_rupd[n1][112]
//   (2 * (nlayers + 1) * 112 * 4 bytes; 44.8 KiB at 50 layers).
// - Pass 1A (bottom up): clear-sky layer optics and the upward sweep, kept in shared memory;
//   marks whether any (layer, g-point) of the column holds subcolumn cloud.
// - Pass 1B (top down): recomputes the clear layer optics, carries the downward terms in
//   registers, reduces the band sums across the block (warp shuffles, then the four warps) and
//   writes the clear-sky outputs, and the total-sky ones too when the column has no cloud.
// - A column without cloud returns here.
// - Pass 2A / 2B: the same two sweeps with the cloudy layers' optics, for the g-points that
//   hold cloud; pass 2B writes the total-sky outputs.
// The band sums are reduced in a different order from rsw_spc_accum_b's g-point loop, the
// reciprocal of mu0 is multiplied where the ordinary solver divides, and a layer whose cloud
// fraction is above 0 but at most 1e-12 is treated as clear: the outputs round differently.
__device__ __forceinline__ float rsw_wsum32(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ void rsw_clear_layer_optics(
    real taur_v0, real taug_v0, real ptaua_v0, real pomga_v0, real pasya_v0,
    real prmu0, real inv_mu0, const real* __restrict__ exp_tbl,
    real& r_l, real& rd_l, real& t_l, real& td_l, real& dbt_l,
    real& dbt_nd_l, real& ztauc_d, real& zomcc_d, real& zgcc_d, real& ztauc_raw)
{
    real ztauc = AD(AD(taur_v0, taug_v0), ptaua_v0);
    real zomcc = AD(taur_v0, MU(ptaua_v0, pomga_v0));
    real zgcc = DV(MU(MU(pasya_v0, pomga_v0), ptaua_v0), zomcc);
    zomcc = DV(zomcc, ztauc);
    ztauc_raw = ztauc;
    dbt_nd_l = rsw_etbl(exp_tbl, MU(ztauc, inv_mu0));

    real zf = MU(zgcc, zgcc);
    real zwf = MU(zomcc, zf);
    ztauc_d = MU(SU(1.0f, zwf), ztauc);
    zomcc_d = DV(SU(zomcc, zwf), SU(1.0f, zwf));
    zgcc_d = DV(SU(zgcc, zf), SU(1.0f, zf));

    rsw_reftra_layer(true, zgcc_d, prmu0, ztauc_d, zomcc_d, exp_tbl,
                     r_l, rd_l, t_l, td_l);
    dbt_l = rsw_etbl(exp_tbl, MU(ztauc_d, inv_mu0));
}

__device__ __forceinline__ void rsw_cloudy_layer_optics(
    real zcloud,
    real taur_v0, real taug_v0, real ptaua_v0, real pomga_v0, real pasya_v0,
    real ptauc_v0, real pomgc_v0, real pasyc_v0, real ptaor_v0,
    real prmu0, real inv_mu0, const real* __restrict__ exp_tbl,
    real& r_l, real& rd_l, real& t_l, real& td_l, real& dbt_l, real& dbt_nd_l)
{
    real ztauc = AD(AD(taur_v0, taug_v0), ptaua_v0);
    real zomcc = AD(taur_v0, MU(ptaua_v0, pomga_v0));
    real zgcc = DV(MU(MU(pasya_v0, pomga_v0), ptaua_v0), zomcc);
    zomcc = DV(zomcc, ztauc);

    real zclear = SU(1.0f, zcloud);
    real tauorig = AD(ztauc, ptaor_v0);
    real zdbtmo_nd = rsw_etbl(exp_tbl, MU(tauorig, inv_mu0));
    if (zclear > 0.0f) {
        real zdbtmc_nd = rsw_etbl(exp_tbl, MU(ztauc, inv_mu0));
        dbt_nd_l = AD(MU(zclear, zdbtmc_nd), MU(zcloud, zdbtmo_nd));
    } else {
        dbt_nd_l = zdbtmo_nd;
    }

    real zf = MU(zgcc, zgcc);
    real zwf = MU(zomcc, zf);
    real ztauc_d = MU(SU(1.0f, zwf), ztauc);
    real zomcc_d = DV(SU(zomcc, zwf), SU(1.0f, zwf));
    real zgcc_d = DV(SU(zgcc, zf), SU(1.0f, zf));

    real ztauo = AD(ztauc_d, ptauc_v0);
    real zomco = AD(MU(ztauc_d, zomcc_d), MU(ptauc_v0, pomgc_v0));
    real zgco = DV(AD(MU(MU(ptauc_v0, pomgc_v0), pasyc_v0),
                      MU(MU(ztauc_d, zomcc_d), zgcc_d)), zomco);
    zomco = DV(zomco, ztauo);

    real ro, rdo, to, tdo;
    rsw_reftra_layer(true, zgco, prmu0, ztauo, zomco, exp_tbl,
                     ro, rdo, to, tdo);
    real zdbtmo = rsw_etbl(exp_tbl, MU(ztauo, inv_mu0));

    if (zclear > 0.0f) {
        real rc, rdc, tc, tdc;
        rsw_reftra_layer(true, zgcc_d, prmu0, ztauc_d, zomcc_d, exp_tbl,
                         rc, rdc, tc, tdc);
        real zdbtmc = rsw_etbl(exp_tbl, MU(ztauc_d, inv_mu0));
        r_l   = AD(MU(zclear, rc),     MU(zcloud, ro));
        rd_l  = AD(MU(zclear, rdc),    MU(zcloud, rdo));
        t_l   = AD(MU(zclear, tc),     MU(zcloud, to));
        td_l  = AD(MU(zclear, tdc),    MU(zcloud, tdo));
        dbt_l = AD(MU(zclear, zdbtmc), MU(zcloud, zdbtmo));
    } else {
        r_l   = ro;
        rd_l  = rdo;
        t_l   = to;
        td_l  = tdo;
        dbt_l = zdbtmo;
    }
}

extern "C" __global__ __launch_bounds__(128, 3)
void rsw_spcvmc_fused_b(
    int ncol, int nlayers,
    const real* __restrict__ tab,
    const int* __restrict__ ngb,
    const real* __restrict__ palbd,    // (ncol, 14)
    const real* __restrict__ palbp,
    const real* __restrict__ pcldfmc,  // (ncol, nl, 112)
    const real* __restrict__ ptaucmc,
    const real* __restrict__ pasycmc,
    const real* __restrict__ pomgcmc,
    const real* __restrict__ ptaormc,
    const real* __restrict__ ptaua,    // (ncol, 14, nl)
    const real* __restrict__ pasya,
    const real* __restrict__ pomga,
    const real* __restrict__ prmu0_v,  // (ncol,)
    const real* __restrict__ adjflux_v,// (ncol, 14)
    const real* __restrict__ sflux_v,  // (ncol, 112)
    const real* __restrict__ taug_v,   // (ncol, nl, 112)
    const real* __restrict__ taur_v,
    real* __restrict__ pbbfd, real* __restrict__ pbbfu,
    real* __restrict__ pbbcd, real* __restrict__ pbbcu,
    real* __restrict__ pbbfddir, real* __restrict__ pbbcddir,
    real* __restrict__ puvfd, real* __restrict__ puvcd,
    real* __restrict__ puvfddir, real* __restrict__ puvcddir,
    real* __restrict__ pnifd, real* __restrict__ pnicd,
    real* __restrict__ pnifddir, real* __restrict__ pnicddir)
{
    const int col = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const bool active = (tid < RSW_NGPT);
    const int klev = nlayers;
    const int n1 = nlayers + 1;
    const real* exp_tbl = tab + RSW_T_EXP_TBL;
    const real repclc = 1.0e-12f;

    // 2 SMEM arrays: s_rup[n1][112] and s_rupd[n1][112] = 45.5 KB @ nl=51
    extern __shared__ float sm[];
    float* s_rup  = sm;
    float* s_rupd = sm + n1 * RSW_NGPT;
    __shared__ float sh_red[2][4][5];

    const size_t ob  = (size_t)col * RSW_NBND;
    const size_t og  = (size_t)col * RSW_NGPT;
    const size_t ogl = (size_t)col * nlayers * RSW_NGPT;
    const size_t obl = (size_t)col * nlayers * RSW_NBND;
    const size_t o1  = (size_t)col * n1;

    const int ibm = active ? (ngb[tid] - 15) : 1;
    const bool is_uv = active && (ibm >= 10 && ibm <= 13);
    const bool is_ni = active && !is_uv;
    const real prmu0 = prmu0_v[col];
    const real inv_mu0 = DV(1.0f, prmu0);
    const real palbp_b = active ? palbp[ob + (ibm - 1)] : 0.0f;
    const real palbd_b = active ? palbd[ob + (ibm - 1)] : 0.0f;
    const real w_inc = active ? MU(MU(adjflux_v[ob + (ibm - 1)], sflux_v[og + tid]), prmu0) : 0.0f;

    const real* pcldfmc_c = pcldfmc + ogl;
    const real* taug_c    = taug_v + ogl;
    const real* taur_c    = taur_v + ogl;
    const real* ptaua_c   = ptaua + obl + (size_t)nlayers * (ibm - 1);
    const real* pasya_c   = pasya + obl + (size_t)nlayers * (ibm - 1);
    const real* pomga_c   = pomga + obl + (size_t)nlayers * (ibm - 1);

    int any_cloud = 0;

    // ---- PASS 1A: CLEAR SKY BOTTOM-UP (computes s_rup, s_rupd) ------------
    if (active) {
        real rup_cur = palbp_b;
        real rupd_cur = palbd_b;
        s_rup[klev * RSW_NGPT + tid] = rup_cur;
        s_rupd[klev * RSW_NGPT + tid] = rupd_cur;

        for (int J = klev - 1; J >= 0; --J) {
            int K = klev - 1 - J;
            size_t pKw = (size_t)K * RSW_NGPT + tid;
            if (pcldfmc_c[pKw] > repclc) any_cloud = 1;

            real r_l, rd_l, t_l, td_l, dbt_l, dbt_nd_l;
            real ztauc_d, zomcc_d, zgcc_d, ztauc_raw;
            rsw_clear_layer_optics(
                taur_c[pKw], taug_c[pKw], ptaua_c[K], pomga_c[K], pasya_c[K],
                prmu0, inv_mu0, exp_tbl,
                r_l, rd_l, t_l, td_l, dbt_l, dbt_nd_l,
                ztauc_d, zomcc_d, zgcc_d, ztauc_raw);

            real zref = DV(1.0f, SU(1.0f, MU(rupd_cur, rd_l)));
            rup_cur = AD(r_l, MU(MU(td_l, AD(MU(SU(t_l, dbt_l), rupd_cur), MU(dbt_l, rup_cur))), zref));
            rupd_cur = AD(rd_l, MU(MU(MU(td_l, td_l), rupd_cur), zref));
            s_rup[J * RSW_NGPT + tid] = rup_cur;
            s_rupd[J * RSW_NGPT + tid] = rupd_cur;
        }
    }

    const int col_has_cloud = __syncthreads_or(any_cloud);

    // ---- PASS 1B: CLEAR SKY TOP-DOWN + BLOCK REDUCTION --------------------
    {
        real ztdn_cur = 1.0f;
        real prdnd_cur = 0.0f;
        real tdbt_cur = 1.0f;
        real nodel_cur = 1.0f;

        for (int jk = 0; jk <= klev; ++jk) {
            float fu = 0.0f, fd = 0.0f, nd = 0.0f;
            if (active) {
                real rup_j = s_rup[jk * RSW_NGPT + tid];
                real rupd_j = s_rupd[jk * RSW_NGPT + tid];
                real zref = DV(1.0f, SU(1.0f, MU(prdnd_cur, rupd_j)));
                fu = w_inc * MU(AD(MU(tdbt_cur, rup_j), MU(SU(ztdn_cur, tdbt_cur), rupd_j)), zref);
                fd = w_inc * AD(tdbt_cur, MU(AD(SU(ztdn_cur, tdbt_cur), MU(MU(tdbt_cur, rup_j), prdnd_cur)), zref));
                nd = w_inc * nodel_cur;

                if (jk < klev) {
                    int K = klev - 1 - jk;
                    size_t pKw = (size_t)K * RSW_NGPT + tid;
                    real r_l, rd_l, t_l, td_l, dbt_l, dbt_nd_l;
                    real ztauc_d, zomcc_d, zgcc_d, ztauc_raw;
                    rsw_clear_layer_optics(
                        taur_c[pKw], taug_c[pKw], ptaua_c[K], pomga_c[K], pasya_c[K],
                        prmu0, inv_mu0, exp_tbl,
                        r_l, rd_l, t_l, td_l, dbt_l, dbt_nd_l,
                        ztauc_d, zomcc_d, zgcc_d, ztauc_raw);
                    real zref2 = DV(1.0f, SU(1.0f, MU(rd_l, prdnd_cur)));
                    ztdn_cur = AD(MU(tdbt_cur, t_l),
                        MU(MU(td_l, AD(SU(ztdn_cur, tdbt_cur), MU(MU(tdbt_cur, r_l), prdnd_cur))), zref2));
                    prdnd_cur = AD(rd_l, MU(MU(MU(td_l, td_l), prdnd_cur), zref2));
                    tdbt_cur = MU(tdbt_cur, dbt_l);
                    nodel_cur = MU(nodel_cur, dbt_nd_l);
                }
            }
            const int buf = jk & 1;
            float s_uvd   = rsw_wsum32(is_uv ? fd : 0.0f);
            float s_nid   = rsw_wsum32(is_ni ? fd : 0.0f);
            float s_uvdir = rsw_wsum32(is_uv ? nd : 0.0f);
            float s_nidir = rsw_wsum32(is_ni ? nd : 0.0f);
            float s_bbu   = rsw_wsum32(fu);
            if (lane == 0) {
                sh_red[buf][warp_id][0] = s_uvd;
                sh_red[buf][warp_id][1] = s_nid;
                sh_red[buf][warp_id][2] = s_uvdir;
                sh_red[buf][warp_id][3] = s_nidir;
                sh_red[buf][warp_id][4] = s_bbu;
            }
            __syncthreads();
            if (tid == 0) {
                float uvd   = sh_red[buf][0][0] + sh_red[buf][1][0] + sh_red[buf][2][0] + sh_red[buf][3][0];
                float nid   = sh_red[buf][0][1] + sh_red[buf][1][1] + sh_red[buf][2][1] + sh_red[buf][3][1];
                float uvdir = sh_red[buf][0][2] + sh_red[buf][1][2] + sh_red[buf][2][2] + sh_red[buf][3][2];
                float nidir = sh_red[buf][0][3] + sh_red[buf][1][3] + sh_red[buf][2][3] + sh_red[buf][3][3];
                float bbu   = sh_red[buf][0][4] + sh_red[buf][1][4] + sh_red[buf][2][4] + sh_red[buf][3][4];
                float bbd   = uvd + nid;
                float bbdir = uvdir + nidir;
                size_t idx = o1 + (klev - jk);
                pbbcd[idx]    = bbd;
                pbbcu[idx]    = bbu;
                pbbcddir[idx] = bbdir;
                puvcd[idx]    = uvd;
                puvcddir[idx] = uvdir;
                pnicd[idx]    = nid;
                pnicddir[idx] = nidir;
                if (!col_has_cloud) {
                    pbbfd[idx]    = bbd;
                    pbbfu[idx]    = bbu;
                    pbbfddir[idx] = bbdir;
                    puvfd[idx]    = uvd;
                    puvfddir[idx] = uvdir;
                    pnifd[idx]    = nid;
                    pnifddir[idx] = nidir;
                }
            }
        }
    }

    if (!col_has_cloud) return;

    // ---- PASS 2A: CLOUDY COLUMNS ONLY (overwrite s_rup/s_rupd on cloudy g-pts)
    const real* ptaucmc_c = ptaucmc + ogl;
    const real* pasycmc_c = pasycmc + ogl;
    const real* pomgcmc_c = pomgcmc + ogl;
    const real* ptaormc_c = ptaormc + ogl;

    if (active && any_cloud) {
        real rup_cur = palbp_b;
        real rupd_cur = palbd_b;
        s_rup[klev * RSW_NGPT + tid] = rup_cur;
        s_rupd[klev * RSW_NGPT + tid] = rupd_cur;

        for (int J = klev - 1; J >= 0; --J) {
            int K = klev - 1 - J;
            size_t pKw = (size_t)K * RSW_NGPT + tid;
            real zcloud = pcldfmc_c[pKw];
            real r_l, rd_l, t_l, td_l, dbt_l, dbt_nd_l;
            if (zcloud > repclc) {
                rsw_cloudy_layer_optics(
                    zcloud,
                    taur_c[pKw], taug_c[pKw], ptaua_c[K], pomga_c[K], pasya_c[K],
                    ptaucmc_c[pKw], pomgcmc_c[pKw], pasycmc_c[pKw], ptaormc_c[pKw],
                    prmu0, inv_mu0, exp_tbl,
                    r_l, rd_l, t_l, td_l, dbt_l, dbt_nd_l);
            } else {
                real ztauc_d, zomcc_d, zgcc_d, ztauc_raw;
                rsw_clear_layer_optics(
                    taur_c[pKw], taug_c[pKw], ptaua_c[K], pomga_c[K], pasya_c[K],
                    prmu0, inv_mu0, exp_tbl,
                    r_l, rd_l, t_l, td_l, dbt_l, dbt_nd_l,
                    ztauc_d, zomcc_d, zgcc_d, ztauc_raw);
            }
            real zref = DV(1.0f, SU(1.0f, MU(rupd_cur, rd_l)));
            rup_cur = AD(r_l, MU(MU(td_l, AD(MU(SU(t_l, dbt_l), rupd_cur), MU(dbt_l, rup_cur))), zref));
            rupd_cur = AD(rd_l, MU(MU(MU(td_l, td_l), rupd_cur), zref));
            s_rup[J * RSW_NGPT + tid] = rup_cur;
            s_rupd[J * RSW_NGPT + tid] = rupd_cur;
        }
    }
    __syncthreads();

    // ---- PASS 2B: CLOUDY TOTAL-SKY TOP-DOWN + BLOCK REDUCTION -------------
    {
        real ztdn_cur = 1.0f;
        real prdnd_cur = 0.0f;
        real tdbt_cur = 1.0f;
        real nodel_cur = 1.0f;

        for (int jk = 0; jk <= klev; ++jk) {
            float fu = 0.0f, fd = 0.0f, nd = 0.0f;
            if (active) {
                real rup_j = s_rup[jk * RSW_NGPT + tid];
                real rupd_j = s_rupd[jk * RSW_NGPT + tid];
                real zref = DV(1.0f, SU(1.0f, MU(prdnd_cur, rupd_j)));
                fu = w_inc * MU(AD(MU(tdbt_cur, rup_j), MU(SU(ztdn_cur, tdbt_cur), rupd_j)), zref);
                fd = w_inc * AD(tdbt_cur, MU(AD(SU(ztdn_cur, tdbt_cur), MU(MU(tdbt_cur, rup_j), prdnd_cur)), zref));
                nd = w_inc * nodel_cur;

                if (jk < klev) {
                    int K = klev - 1 - jk;
                    size_t pKw = (size_t)K * RSW_NGPT + tid;
                    real r_l, rd_l, t_l, td_l, dbt_l, dbt_nd_l;
                    real zcloud = any_cloud ? pcldfmc_c[pKw] : 0.0f;
                    if (zcloud > repclc) {
                        rsw_cloudy_layer_optics(
                            zcloud,
                            taur_c[pKw], taug_c[pKw], ptaua_c[K], pomga_c[K], pasya_c[K],
                            ptaucmc_c[pKw], pomgcmc_c[pKw], pasycmc_c[pKw], ptaormc_c[pKw],
                            prmu0, inv_mu0, exp_tbl,
                            r_l, rd_l, t_l, td_l, dbt_l, dbt_nd_l);
                    } else {
                        real ztauc_d, zomcc_d, zgcc_d, ztauc_raw;
                        rsw_clear_layer_optics(
                            taur_c[pKw], taug_c[pKw], ptaua_c[K], pomga_c[K], pasya_c[K],
                            prmu0, inv_mu0, exp_tbl,
                            r_l, rd_l, t_l, td_l, dbt_l, dbt_nd_l,
                            ztauc_d, zomcc_d, zgcc_d, ztauc_raw);
                    }
                    real zref2 = DV(1.0f, SU(1.0f, MU(rd_l, prdnd_cur)));
                    ztdn_cur = AD(MU(tdbt_cur, t_l),
                        MU(MU(td_l, AD(SU(ztdn_cur, tdbt_cur), MU(MU(tdbt_cur, r_l), prdnd_cur))), zref2));
                    prdnd_cur = AD(rd_l, MU(MU(MU(td_l, td_l), prdnd_cur), zref2));
                    tdbt_cur = MU(tdbt_cur, dbt_l);
                    nodel_cur = MU(nodel_cur, dbt_nd_l);
                }
            }
            const int buf = jk & 1;
            float s_uvd   = rsw_wsum32(is_uv ? fd : 0.0f);
            float s_nid   = rsw_wsum32(is_ni ? fd : 0.0f);
            float s_uvdir = rsw_wsum32(is_uv ? nd : 0.0f);
            float s_nidir = rsw_wsum32(is_ni ? nd : 0.0f);
            float s_bbu   = rsw_wsum32(fu);
            if (lane == 0) {
                sh_red[buf][warp_id][0] = s_uvd;
                sh_red[buf][warp_id][1] = s_nid;
                sh_red[buf][warp_id][2] = s_uvdir;
                sh_red[buf][warp_id][3] = s_nidir;
                sh_red[buf][warp_id][4] = s_bbu;
            }
            __syncthreads();
            if (tid == 0) {
                float uvd   = sh_red[buf][0][0] + sh_red[buf][1][0] + sh_red[buf][2][0] + sh_red[buf][3][0];
                float nid   = sh_red[buf][0][1] + sh_red[buf][1][1] + sh_red[buf][2][1] + sh_red[buf][3][1];
                float uvdir = sh_red[buf][0][2] + sh_red[buf][1][2] + sh_red[buf][2][2] + sh_red[buf][3][2];
                float nidir = sh_red[buf][0][3] + sh_red[buf][1][3] + sh_red[buf][2][3] + sh_red[buf][3][3];
                float bbu   = sh_red[buf][0][4] + sh_red[buf][1][4] + sh_red[buf][2][4] + sh_red[buf][3][4];
                size_t idx = o1 + (klev - jk);
                pbbfd[idx]    = uvd + nid;
                pbbfu[idx]    = bbu;
                pbbfddir[idx] = uvdir + nidir;
                puvfd[idx]    = uvd;
                puvfddir[idx] = uvdir;
                pnifd[idx]    = nid;
                pnifddir[idx] = nidir;
            }
        }
    }
}
