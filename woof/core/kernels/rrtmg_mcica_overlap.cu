// WRF's other RRTMG cloud overlaps: cldovrlp 1 (random), 3 (maximum), 4
// (exponential) and 5 (exponential-random), compiled AFTER rrtmg_mcica_wrf.cu
// in one translation unit (gpuwm/core/rrtmg_mcica.py::_mcica_overlap_module)
// so the seed derivation and the kissvec words are that file's.  The module of
// the default overlap (2, maximum-random) is not changed by this file.
//
// Fortran authority: mcica_subcol_gen_lw, phys/module_ra_rrtmg_lw.F,
// generate_stochastic_clouds, and its shortwave copy.  Draws per subcolumn, in
// stream order: overlap 1, one a layer; 3, one for the whole column; 4 and 5,
// two a layer (the value, then the one that decides whether the layer keeps
// the value of the layer below).  The host forms alpha(col, lay), the chance
// of keeping it, from the layer heights and the decorrelation length.
//
// Clear columns are skipped and clear cells are not written: a cell is cloudy
// where cdf >= 1 - cldfrac, a draw is below one, and every value here is a
// draw, so a layer without cloud never passes.  The host fills every output
// with its clear value first (rrtmg_mcica_cloudy.cu gives the bound).

__device__ __forceinline__ bool rmco_cloudy_column(const float *cf, int nlay)
{
    for (int l = 0; l < nlay; ++l)
        if (cf[l] >= RMCW_CLDMIN) return true;
    return false;
}

// One thread per column: the stream state before each subcolumn's first draw.
extern "C" __global__ void rmco_states(
    int col0, int nc, int nlay, int ngpt, int change_seed, int draws,
    const float *__restrict__ play,     // (ncol_total, nlay) mb
    const float *__restrict__ cldfrac,  // (ncol_total, nlay)
    uint4 *__restrict__ states)         // (nc, ngpt)
{
    int cc = blockDim.x * blockIdx.x + threadIdx.x;
    if (cc >= nc) return;
    if (!rmco_cloudy_column(cldfrac + (size_t)(col0 + cc) * nlay, nlay)) return;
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
        for (int d = 0; d < draws; ++d)
            rmcw_kiss_advance(s1, s2, s3, s4);
    }
}

// One thread per (column, subcolumn): draw, overlap, cloud decision, store in
// the column layout (ncol_total, nlay, ngpt).
extern "C" __global__ void rmco_walk_fill_column(
    int ncol_total, int col0, int nc, int nlay, int ngpt, int overlap,
    const uint4 *__restrict__ states,                // (nc, ngpt)
    const float *__restrict__ cldfrac,               // (ncol_total, nlay)
    const float *__restrict__ alpha,                 // (ncol_total, nlay), overlap 4 and 5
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
    if (!rmco_cloudy_column(cfcol, nlay)) return;
    uint4 st = states[t];
    unsigned int s1 = st.x, s2 = st.y, s3 = st.z, s4 = st.w;
    int band = bandoff[isub];
    float cdf = 0.0f;
    for (int l = 0; l < nlay; ++l) {
        if (overlap >= 4) {
            float fresh = rmcw_kiss_draw(s1, s2, s3, s4);
            float keep = rmcw_kiss_draw(s1, s2, s3, s4);
            if (l == 0 || !(keep < alpha[(size_t)col * nlay + l])) cdf = fresh;
        } else if (overlap == 1 || l == 0) {
            cdf = rmcw_kiss_draw(s1, s2, s3, s4);
        }
        float cf = cfcol[l];
        cf = (cf < RMCW_CLDMIN) ? 0.0f : cf;
        if (!(cdf >= RMCW_SU(1.0f, cf))) continue;
        size_t oidx = ((size_t)col * nlay + l) * ngpt + isub;
        for (int j = 0; j < nout; ++j) {
            const float *src = (const float *)srcptrs[j];
            float v = 1.0f;
            if (srckind[j] == RMCW_SRC_PERCOL)
                v = src[(size_t)col * nlay + l];
            else if (srckind[j] == RMCW_SRC_BAND)
                v = src[((size_t)band * ncol_total + col) * nlay + l];
            ((float *)outptrs[j])[oidx] = v;
        }
    }
}
