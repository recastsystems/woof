// SA-TKE-EDMF as gfs_v17 runs it: the engine unit satmedmf_gfsv17_tempo (satmedmf.cu with SM_GFS_V17:
// dspheat on, xkzm_h 1, xkzm_s 1, bl_dnfr 0.1, sfc_rlm 0; GFS v17 TEMPO's tracers, ntrac 10 with TKE at
// ntke = ntrac - 1 and ozone last, not diffused as TKE).  The options below are that unit's SM_OPT_* values,
// pinned through MANIFEST.json's forward_unit_text_sha256.
// Optimized adjoint entry: warp-interleaved SoA CompactTape + coalesced 16-byte SMWorkspace +
// __syncwarp-synchronized aliasing of adj_base over scratch + analytic tridiagonal + register TKE substepping.
__device__ void sm_gfsv17_tempo_run_column_ad(
    int column, int nc, int km, int ntrac, double dt,
    const double* input, double* output,
    int* output_kpbl, ad_t* scratch, int capacity, const double* table, int* highwater,
    CompactTape& tape, uint16_t* out_ids_base)
{
    SMWorkspace ws(scratch, table, capacity);
    int offset = 0;
    auto load = [&](int off) -> ad_t {
        uint64_t idx = (uint64_t)off * (uint64_t)nc + (uint64_t)column;
        uint32_t id = tape.push_leaf((uint32_t)off);
        return ad_t(input[idx], id);
    };
    ad_t* u1    = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) sm_at(u1, j) = load(offset + j); offset += km;
    ad_t* v1    = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) sm_at(v1, j) = load(offset + j); offset += km;
    ad_t* t1    = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) sm_at(t1, j) = load(offset + j); offset += km;
    ad_t* q1    = ws.alloc<ad_t>(ntrac*km);  for (int j = 0; j < ntrac*km; ++j) sm_at(q1, j) = load(offset + j); offset += ntrac * km;
    ad_t* swh   = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) sm_at(swh, j) = load(offset + j); offset += km;
    ad_t* hlw   = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) sm_at(hlw, j) = load(offset + j); offset += km;
    ad_t* prsi  = ws.alloc<ad_t>(km+1);      for (int j = 0; j < km+1; ++j) sm_at(prsi, j) = load(offset + j); offset += km + 1;
    ad_t* prsl  = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) sm_at(prsl, j) = load(offset + j); offset += km;
    ad_t* prslk = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) sm_at(prslk, j) = load(offset + j); offset += km;
    ad_t* phii  = ws.alloc<ad_t>(km+1);      for (int j = 0; j < km+1; ++j) sm_at(phii, j) = load(offset + j); offset += km + 1;
    ad_t* phil  = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) sm_at(phil, j) = load(offset + j); offset += km;
    ad_t* psk    = ws.alloc<ad_t>(1); sm_at(psk, 0)    = load(offset + 0);
    ad_t* rbsoil = ws.alloc<ad_t>(1); sm_at(rbsoil, 0) = load(offset + 1);
    ad_t* zorl   = ws.alloc<ad_t>(1); sm_at(zorl, 0)   = load(offset + 2);
    ad_t* tsea   = ws.alloc<ad_t>(1); sm_at(tsea, 0)   = load(offset + 3);
    ad_t* heat   = ws.alloc<ad_t>(1); sm_at(heat, 0)   = load(offset + 4);
    ad_t* evap   = ws.alloc<ad_t>(1); sm_at(evap, 0)   = load(offset + 5);
    ad_t* stress = ws.alloc<ad_t>(1); sm_at(stress, 0) = load(offset + 6);
    ad_t* spd1   = ws.alloc<ad_t>(1); sm_at(spd1, 0)   = load(offset + 7);
    ad_t* u10m   = ws.alloc<ad_t>(1); sm_at(u10m, 0)   = load(offset + 8);
    ad_t* v10m   = ws.alloc<ad_t>(1); sm_at(v10m, 0)   = load(offset + 9);
    ad_t* fm     = ws.alloc<ad_t>(1); sm_at(fm, 0)     = load(offset + 10);
    ad_t* fh     = ws.alloc<ad_t>(1); sm_at(fh, 0)     = load(offset + 11);
    ad_t* xmu    = ws.alloc<ad_t>(1); sm_at(xmu, 0)    = load(offset + 12);
    ad_t* garea  = ws.alloc<ad_t>(1); sm_at(garea, 0)  = load(offset + 13);
    ad_t* zvfun  = ws.alloc<ad_t>(1); sm_at(zvfun, 0)  = load(offset + 14);
    ad_t* sigmaf = ws.alloc<ad_t>(1); sm_at(sigmaf, 0) = load(offset + 15);
    offset += 16;

    ad_t* du    = ws.alloc<ad_t>(km);
    ad_t* dv    = ws.alloc<ad_t>(km);
    ad_t* tdt   = ws.alloc<ad_t>(km);
    ad_t* rtg   = ws.alloc<ad_t>(ntrac*km);
    ad_t* hpbl  = ws.alloc<ad_t>(1);
    ad_t* dkt   = ws.alloc<ad_t>(km);
    ad_t* dku   = ws.alloc<ad_t>(km);
    ad_t* del   = ws.alloc<ad_t>(km);
    ad_t* usfco = ws.alloc<ad_t>(1);
    ad_t* vsfco = ws.alloc<ad_t>(1);
    ad_t* dusfc = ws.alloc<ad_t>(1);
    ad_t* dvsfc = ws.alloc<ad_t>(1);
    ad_t* dtsfc = ws.alloc<ad_t>(1);
    ad_t* dqsfc = ws.alloc<ad_t>(1);
    int*  kpbl  = ws.alloc<int>(1);
    int*  kinver= ws.alloc<int>(1);
    int*  dtidx = ws.alloc<int>(1);
    ad_t* dtend = ws.alloc<ad_t>(1);
    sm_at(kinver, 0) = km;
    for (int j = 0; j < km; ++j) sm_at(del, j) = sm_sub(sm_at(prsi, j), sm_at(prsi, j + 1));
    char errmsg[1]; int errflg = 0;

    sm_satmedmfvdifq_run(
        1, km, ntrac, 2, 3, 4, ntrac - 1,
        ad_t(sm_g), ad_t(sm_rd), ad_t(sm_cp), ad_t(sm_rv), ad_t(sm_hvap), ad_t(sm_hfus),
        ad_t(sm_fvirt), ad_t(sm_eps), ad_t(sm_epsm1),
        dv, du, tdt, rtg, u1, v1, t1, q1, usfco, vsfco, 0, swh, hlw,
        xmu, garea, zvfun, sigmaf, psk, rbsoil, zorl, u10m, v10m, fm, fh,
        tsea, heat, evap, stress, spd1, kpbl, prsi, del, prsl, prslk, phii, phil,
        ad_t(dt), true, dusfc, dvsfc, dtsfc, dqsfc, hpbl, dkt, dku, kinver,
        ad_t(1.), ad_t(1.), ad_t(1.), ad_t(1.), ad_t(0.13), ad_t(0.1),
        ad_t(300.), ad_t(300.), 0, 0, 1, dtend, dtidx, 1, 2, 3, 1,
        false, false, errmsg, errflg, ws);

    auto record_out = [&](int off, const ad_t& x) {
        if (output) {
            size_t idx = (size_t)off * (size_t)nc + (size_t)column;
            output[idx] = x.v;
        }
        out_ids_base[(size_t)off * 32ULL] = (uint16_t)x.idx;
    };
    offset = 0;
    for (int j = 0; j < km; ++j) record_out(offset + j, sm_at(du, j)); offset += km;
    for (int j = 0; j < km; ++j) record_out(offset + j, sm_at(dv, j)); offset += km;
    for (int j = 0; j < km; ++j) record_out(offset + j, sm_at(tdt, j)); offset += km;
    for (int j = 0; j < ntrac * km; ++j) record_out(offset + j, sm_at(rtg, j)); offset += ntrac * km;
    record_out(offset, sm_at(hpbl, 0)); offset += 1;
    for (int j = 0; j < km; ++j) record_out(offset + j, sm_at(dkt, j)); offset += km;
    for (int j = 0; j < km; ++j) record_out(offset + j, sm_at(dku, j)); offset += km;
    record_out(offset++, sm_at(dusfc, 0));
    record_out(offset++, sm_at(dvsfc, 0));
    record_out(offset++, sm_at(dtsfc, 0));
    record_out(offset++, sm_at(dqsfc, 0));
    if (output_kpbl) output_kpbl[column] = sm_at(kpbl, 0);
    if (highwater)   highwater[column]   = ws.highwater;
}
} // namespace sm_ad

extern "C" __global__ void satmedmf_gfsv17_tempo_column_ad(
    int nc, int col_offset, int tile_nc, int km, int ntrac, double dt,
    const double* input, double* g_input,
    double* output, const double* gy_output,
    int* kpbl,
    unsigned char* scratch_adj_buf,
    int ws_cap,
    size_t slab_bytes_per_col,
    const double* table, int* highwater,
    uint8_t* tape_op,
    uint32_t* tape_pp,
    double* tape_w,
    double* tridi_dbl_buf,
    uint16_t* tridi_idx_buf,
    int tridi_dbl_per_col,
    int tridi_idx_per_col,
    uint32_t max_nodes,
    uint32_t max_weights,
    int* overflow,
    uint32_t* peak_nodes,
    uint32_t* peak_weights)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= tile_nc) return;
    const unsigned mask = __activemask();
    const int c = col_offset + tid;
    const size_t warp_id = (size_t)(tid >> 5);
    const size_t lane    = (size_t)(tid & 31);

    unsigned char* warp_slab = scratch_adj_buf + warp_id * slab_bytes_per_col * 32ULL;
    sm_ad::ad_t* ws_base = reinterpret_cast<sm_ad::ad_t*>(warp_slab) + lane;
    double* adj_base     = reinterpret_cast<double*>(warp_slab) + lane;

    uint8_t*  op_base = tape_op + warp_id * (size_t)max_nodes * 32ULL + lane;
    uint32_t* pp_base = tape_pp + warp_id * (size_t)max_nodes * 32ULL + lane;
    double*   w_base  = tape_w  + warp_id * (size_t)max_weights * 32ULL + lane;

    double*   td_base = tridi_dbl_buf + warp_id * (size_t)tridi_dbl_per_col * 32ULL + lane;
    double*   tw_base = td_base + (size_t)(tridi_dbl_per_col - 3 * km) * 32ULL;
    uint16_t* ti_base = tridi_idx_buf + warp_id * (size_t)tridi_idx_per_col * 32ULL + lane;
    const int n_out = (5 + ntrac) * km + 5;
    uint16_t* out_ids = ti_base + (size_t)(tridi_idx_per_col - n_out) * 32ULL;

    sm_ad::CompactTape _ad_tape(
        op_base, pp_base, w_base, adj_base, td_base, ti_base, tw_base,
        max_nodes, max_weights, overflow, peak_nodes, peak_weights);
    sm_ad::sm_tape_s[threadIdx.x] = &_ad_tape;

    sm_ad::sm_gfsv17_tempo_run_column_ad(
        c, nc, km, ntrac, dt, input, output,
        kpbl, ws_base, ws_cap, table, highwater, _ad_tape, out_ids);

    // Every lane in this warp has finished reading/writing ws_base and saved out_ids;
    // safe to alias adj_base over warp_slab with zero cross-warp or intra-warp races.
    __syncwarp(mask);

    const uint32_t nn = _ad_tape.n_nodes;
    for (uint32_t i = 0u; i < nn; ++i) {
        adj_base[(size_t)i * 32ULL] = 0.0;
    }
    if (gy_output) {
        for (int j = 0; j < n_out; ++j) {
            uint32_t oid = (uint32_t)out_ids[(size_t)j * 32ULL];
            if (oid != sm_ad::SM_NONE && oid < nn) {
                adj_base[(size_t)oid * 32ULL] += gy_output[(size_t)j * (size_t)nc + (size_t)c];
            }
        }
    }
    _ad_tape.reverse_sweep(g_input, nc, c);
}
