// Cloudy-columns-only twins of rmcw_subcol_states and rmcw_walk_fill_column
// (rrtmg_mcica_wrf.cu, kernels 4 and 5), compiled AFTER that file in one
// translation unit (gpuwm/core/rrtmg_mcica.py::_mcica_cloudy_module) so they
// use its RMCW_* intrinsics, seed derivation and kissvec words unchanged.
// rrtmg_mcica_wrf.cu itself, and the module built from it alone, are not
// changed by this file.
//
// Why a clear column may be skipped with the same bits.  A column whose every
// layer has cldfrac < RMCW_CLDMIN (NaN counts as clear: the stock floor test
// leaves a NaN that every later comparison rejects) has cfl == 0 in every
// layer, so the stock decision is walked >= 1.0f.  kissvec draws are
// int2float(kiss) * 2.328306e-10f + 0.5f, at most 0.99999988f, below 1.0f
// (tests/test_rrtmg_mcica_cloudy_gpu.py checks the bound over all 2^32 kiss
// words); with every clear fraction exactly 1.0f the walk keeps
// walked = RMCW_MU(draw, 1.0f) = draw (or the previous walked, itself below
// 1.0f).  So the stock walk writes clearval[j] at every cell of such a column.
// The host fills every output with its clear value first
// (rrtmg_mcica.py::_gpu_generate_subcolumns), these kernels skip clear
// columns outright, and inside a cloudy column they store only the cloudy
// cells, whose values are the stock walk's (same draw, same walk, same
// decision, same source word).
//
// A column's kissvec stream depends only on its own play and the permute
// seed, so not producing the states of a clear column changes nobody else's.

// Kernel 4c -- rmcw_subcol_states for the cloudy columns of the chunk only;
// the rows of clear columns are left unwritten and must only ever be read by
// rmcw_walk_fill_column_cloudy, which never reads them.
extern "C" __global__ void rmcw_subcol_states_cloudy(
    int col0, int nc, int nlay, int ngpt, int change_seed,
    const float *__restrict__ play,     // (ncol_total, nlay) mb
    const float *__restrict__ cldfrac,  // (ncol_total, nlay)
    uint4 *__restrict__ states)         // (nc, ngpt)
{
    int cc = blockDim.x * blockIdx.x + threadIdx.x;
    if (cc >= nc) return;
    const float *cfcol = cldfrac + (size_t)(col0 + cc) * nlay;
    bool has_cloud = false;
    for (int l = 0; l < nlay; ++l) {
        if (cfcol[l] >= RMCW_CLDMIN) { has_cloud = true; break; }
    }
    if (!has_cloud) return;
    const float *pcol = play + (size_t)(col0 + cc) * nlay;
    unsigned int s1 = rmcw_seed_from_play(pcol[0]);
    unsigned int s2 = rmcw_seed_from_play(pcol[1]);
    unsigned int s3 = rmcw_seed_from_play(pcol[2]);
    unsigned int s4 = rmcw_seed_from_play(pcol[3]);
    for (int i = 0; i < change_seed; ++i)
        rmcw_kiss_advance(s1, s2, s3, s4);
    uint4 *row = states + (size_t)cc * ngpt;
    for (int g = 0; g < ngpt; ++g) {
        row[g] = make_uint4(s1, s2, s3, s4);
        for (int l = 0; l < nlay; ++l)
            rmcw_kiss_advance(s1, s2, s3, s4);
    }
}

// Kernel 5c -- rmcw_walk_fill_column on cloudy columns, storing cloudy cells
// only (every output already holds its clear value).  The draw, walk and
// decision statements are rmcw_walk_fill_column's.
extern "C" __global__ void rmcw_walk_fill_column_cloudy(
    int ncol_total, int col0, int nc, int nlay, int ngpt,
    const uint4 *__restrict__ states,                // (nc, ngpt)
    const float *__restrict__ cldfrac,               // (ncol_total, nlay)
    int nout,
    const unsigned long long *__restrict__ outptrs,  // [nout] float*
    const unsigned long long *__restrict__ srcptrs,  // [nout] float*
    const int *__restrict__ srckind,                 // [nout]
    const int *__restrict__ bandoff)                 // [ngpt] 0-based
{
    long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= (long long)ngpt * nc) return;
    int isub = (int)(t % ngpt);
    int cc = (int)(t / ngpt);
    int col = col0 + cc;
    const float *cfcol = cldfrac + (size_t)col * nlay;
    bool has_cloud = false;
    for (int l = 0; l < nlay; ++l) {
        if (cfcol[l] >= RMCW_CLDMIN) { has_cloud = true; break; }
    }
    if (!has_cloud) return;
    uint4 st = states[t];
    unsigned int s1 = st.x, s2 = st.y, s3 = st.z, s4 = st.w;
    int band = bandoff[isub];
    float prev = 0.0f;
    for (int l = 0; l < nlay; ++l) {
        float walked = rmcw_kiss_draw(s1, s2, s3, s4);
        if (l > 0) {
            float cfb = cfcol[l - 1];
            cfb = (cfb < RMCW_CLDMIN) ? 0.0f : cfb;
            float clear = RMCW_SU(1.0f, cfb);
            walked = (prev > clear) ? prev : RMCW_MU(walked, clear);
        }
        float cfl = cfcol[l];
        cfl = (cfl < RMCW_CLDMIN) ? 0.0f : cfl;
        bool cloudy = walked >= RMCW_SU(1.0f, cfl);
        prev = walked;
        if (!cloudy) continue;
        size_t oidx = ((size_t)col * nlay + l) * ngpt + isub;
        for (int j = 0; j < nout; ++j) {
            int kind = srckind[j];
            const float *src = (const float *)srcptrs[j];
            float v;
            if (kind == RMCW_SRC_CONST1) {
                v = 1.0f;
            } else if (kind == RMCW_SRC_PERCOL) {
                v = src[(size_t)col * nlay + l];
            } else {
                v = src[((size_t)band * ncol_total + col) * nlay + l];
            }
            ((float *)outptrs[j])[oidx] = v;
        }
    }
}

// The largest kissvec draw over every 32-bit kiss word, as raw float bits
// (test instrumentation: the clear-column argument above needs it < 1.0f).
extern "C" __global__ void rmcw_draw_bound(unsigned int *__restrict__ max_bits)
{
    unsigned long long t = (unsigned long long)blockDim.x * blockIdx.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
    unsigned int best = 0u;
    for (unsigned long long k = t; k < (1ull << 32); k += stride) {
        unsigned int kiss = (unsigned int)k;
        float draw = RMCW_AD(RMCW_MU(__int2float_rn((int)kiss), RMCW_KISS_SCALE), 0.5f);
        unsigned int bits = __float_as_uint(draw);
        if (bits > best) best = bits;
    }
    atomicMax(max_bits, best);
}
