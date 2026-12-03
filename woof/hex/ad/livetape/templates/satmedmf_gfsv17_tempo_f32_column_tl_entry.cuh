// Pure-FP32 Dekker df32 SA-TKE-EDMF GFS v17 tangent-linear entry (0 .f64 PTX ops).
__device__ void sm_gfsv17_tempo_f32_run_column_tl(
    int column, int nc, int km, int ntrac, uint64_t dt_bits,
    const uint64_t* input, const uint64_t* d_input,
    uint64_t* output, uint64_t* d_output,
    int* output_kpbl, ad_t* scratch, int ws_cap, const uint64_t* table, int* highwater)
{
    SMWorkspace ws(scratch, table, ws_cap);
    df32 dt = ieee64_to_df32(dt_bits);
    int offset = 0;
    auto load = [&](int off) -> ad_t {
        size_t idx = (size_t)off * (size_t)nc + (size_t)column;
        return ad_t(ieee64_to_df32(input[idx]), d_input ? ieee64_to_df32(d_input[idx]) : df32(0.0f));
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
        ad_t(df32(1.0f)), ad_t(df32(1.0f)), ad_t(df32(1.0f)), ad_t(df32(1.0f)), ad_t(df_c(0.13)), ad_t(df_c(0.1)),
        ad_t(df32(300.0f)), ad_t(df32(300.0f)), 0, 0, 1, dtend, dtidx, 1, 2, 3, 1,
        false, false, errmsg, errflg, ws);

    auto store = [&](int off, const ad_t& x) {
        size_t idx = (size_t)off * (size_t)nc + (size_t)column;
        if (output)   output[idx]   = df32_to_ieee64(x.v);
        if (d_output) d_output[idx] = df32_to_ieee64(x.d);
    };
    offset = 0;
    for (int j = 0; j < km; ++j) store(offset + j, sm_at(du, j)); offset += km;
    for (int j = 0; j < km; ++j) store(offset + j, sm_at(dv, j)); offset += km;
    for (int j = 0; j < km; ++j) store(offset + j, sm_at(tdt, j)); offset += km;
    for (int j = 0; j < ntrac * km; ++j) store(offset + j, sm_at(rtg, j)); offset += ntrac * km;
    store(offset, sm_at(hpbl, 0)); offset += 1;
    for (int j = 0; j < km; ++j) store(offset + j, sm_at(dkt, j)); offset += km;
    for (int j = 0; j < km; ++j) store(offset + j, sm_at(dku, j)); offset += km;
    store(offset++, sm_at(dusfc, 0));
    store(offset++, sm_at(dvsfc, 0));
    store(offset++, sm_at(dtsfc, 0));
    store(offset++, sm_at(dqsfc, 0));
    if (output_kpbl) output_kpbl[column] = sm_at(kpbl, 0);
    if (highwater)   highwater[column]   = ws.highwater;
}
} // namespace sm_tl_f32

extern "C" __global__ void satmedmf_gfsv17_tempo_f32_column_tl(
    int nc, int col_offset, int tile_nc, int km, int ntrac, uint64_t dt_bits,
    const uint64_t* input, const uint64_t* d_input,
    uint64_t* output, uint64_t* d_output,
    int* kpbl, unsigned char* scratch_buf, int ws_cap, size_t slab_bytes_per_col,
    const uint64_t* table, int* highwater)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= tile_nc) return;
    const int c = col_offset + tid;
    const size_t warp_id = (size_t)(tid >> 5);
    const size_t lane    = (size_t)(tid & 31);
    unsigned char* warp_slab = scratch_buf + warp_id * slab_bytes_per_col * 32ULL;
    sm_tl_f32::ad_t* ws_base = reinterpret_cast<sm_tl_f32::ad_t*>(warp_slab) + lane;
    sm_tl_f32::sm_gfsv17_tempo_f32_run_column_tl(
        c, nc, km, ntrac, dt_bits, input, d_input, output, d_output,
        kpbl, ws_base, ws_cap, table, highwater);
}
