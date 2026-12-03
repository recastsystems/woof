// Pure-FP32 Dekker df32 zero-Wengert-tape source-to-source reverse-mode entry for GFS v17 SA-TKE-EDMF (0 .f64 PTX ops).
__device__ void sm_gfsv17_tempo_s2s_f32_run_column_ad(
    int column, int nc, int km, int ntrac, uint64_t dt_bits,
    const uint64_t* input, uint64_t* g_input, const uint64_t* gy_output,
    df32* ws_base, df32* aws_base, int ws_cap, const uint64_t* table,
    S2SStack& stk, int* highwater)
{
    SMWorkspace ws(ws_base, table, ws_cap);
    SMWorkspace aws(aws_base, table, ws_cap);
    df32 dt = ieee64_to_df32(dt_bits);

    int offset = 0;
    auto load_in = [&](int off) -> df32 {
        return ieee64_to_df32(input[(size_t)off * (size_t)nc + (size_t)column]);
    };
    df32* u1    = ws.alloc_raw<df32>(km);        for (int j = 0; j < km; ++j) sm_at(u1, j) = load_in(offset + j); offset += km;
    df32* v1    = ws.alloc_raw<df32>(km);        for (int j = 0; j < km; ++j) sm_at(v1, j) = load_in(offset + j); offset += km;
    df32* t1    = ws.alloc_raw<df32>(km);        for (int j = 0; j < km; ++j) sm_at(t1, j) = load_in(offset + j); offset += km;
    df32* q1    = ws.alloc_raw<df32>(ntrac*km);  for (int j = 0; j < ntrac*km; ++j) sm_at(q1, j) = load_in(offset + j); offset += ntrac * km;
    df32* swh   = ws.alloc_raw<df32>(km);        for (int j = 0; j < km; ++j) sm_at(swh, j) = load_in(offset + j); offset += km;
    df32* hlw   = ws.alloc_raw<df32>(km);        for (int j = 0; j < km; ++j) sm_at(hlw, j) = load_in(offset + j); offset += km;
    df32* prsi  = ws.alloc_raw<df32>(km+1);      for (int j = 0; j < km+1; ++j) sm_at(prsi, j) = load_in(offset + j); offset += km + 1;
    df32* prsl  = ws.alloc_raw<df32>(km);        for (int j = 0; j < km; ++j) sm_at(prsl, j) = load_in(offset + j); offset += km;
    df32* prslk = ws.alloc_raw<df32>(km);        for (int j = 0; j < km; ++j) sm_at(prslk, j) = load_in(offset + j); offset += km;
    df32* phii  = ws.alloc_raw<df32>(km+1);      for (int j = 0; j < km+1; ++j) sm_at(phii, j) = load_in(offset + j); offset += km + 1;
    df32* phil  = ws.alloc_raw<df32>(km);        for (int j = 0; j < km; ++j) sm_at(phil, j) = load_in(offset + j); offset += km;
    df32* psk    = ws.alloc_raw<df32>(1); sm_at(psk, 0)    = load_in(offset + 0);
    df32* rbsoil = ws.alloc_raw<df32>(1); sm_at(rbsoil, 0) = load_in(offset + 1);
    df32* zorl   = ws.alloc_raw<df32>(1); sm_at(zorl, 0)   = load_in(offset + 2);
    df32* tsea   = ws.alloc_raw<df32>(1); sm_at(tsea, 0)   = load_in(offset + 3);
    df32* heat   = ws.alloc_raw<df32>(1); sm_at(heat, 0)   = load_in(offset + 4);
    df32* evap   = ws.alloc_raw<df32>(1); sm_at(evap, 0)   = load_in(offset + 5);
    df32* stress = ws.alloc_raw<df32>(1); sm_at(stress, 0) = load_in(offset + 6);
    df32* spd1   = ws.alloc_raw<df32>(1); sm_at(spd1, 0)   = load_in(offset + 7);
    df32* u10m   = ws.alloc_raw<df32>(1); sm_at(u10m, 0)   = load_in(offset + 8);
    df32* v10m   = ws.alloc_raw<df32>(1); sm_at(v10m, 0)   = load_in(offset + 9);
    df32* fm     = ws.alloc_raw<df32>(1); sm_at(fm, 0)     = load_in(offset + 10);
    df32* fh     = ws.alloc_raw<df32>(1); sm_at(fh, 0)     = load_in(offset + 11);
    df32* xmu    = ws.alloc_raw<df32>(1); sm_at(xmu, 0)    = load_in(offset + 12);
    df32* garea  = ws.alloc_raw<df32>(1); sm_at(garea, 0)  = load_in(offset + 13);
    df32* zvfun  = ws.alloc_raw<df32>(1); sm_at(zvfun, 0)  = load_in(offset + 14);
    df32* sigmaf = ws.alloc_raw<df32>(1); sm_at(sigmaf, 0) = load_in(offset + 15);
    offset += 16;

    df32* du    = ws.alloc<df32>(km);
    df32* dv    = ws.alloc<df32>(km);
    df32* tdt   = ws.alloc<df32>(km);
    df32* rtg   = ws.alloc<df32>(ntrac*km);
    df32* hpbl  = ws.alloc<df32>(1);
    df32* dkt   = ws.alloc<df32>(km);
    df32* dku   = ws.alloc<df32>(km);
    df32* del   = ws.alloc<df32>(km);
    df32* usfco = ws.alloc<df32>(1);
    df32* vsfco = ws.alloc<df32>(1);
    df32* dusfc = ws.alloc<df32>(1);
    df32* dvsfc = ws.alloc<df32>(1);
    df32* dtsfc = ws.alloc<df32>(1);
    df32* dqsfc = ws.alloc<df32>(1);
    int*  kpbl  = ws.alloc<int>(1);
    int*  kinver= ws.alloc<int>(1);
    int*  dtidx = ws.alloc<int>(1);
    df32* dtend = ws.alloc<df32>(1);
    sm_at(kinver, 0) = km;
    for (int j = 0; j < km; ++j) sm_at(del, j) = sm_at(prsi, j) - sm_at(prsi, j + 1);

    df32* a_u1    = aws.alloc<df32>(km);
    df32* a_v1    = aws.alloc<df32>(km);
    df32* a_t1    = aws.alloc<df32>(km);
    df32* a_q1    = aws.alloc<df32>(ntrac*km);
    df32* a_swh   = aws.alloc<df32>(km);
    df32* a_hlw   = aws.alloc<df32>(km);
    df32* a_prsi  = aws.alloc<df32>(km+1);
    df32* a_prsl  = aws.alloc<df32>(km);
    df32* a_prslk = aws.alloc<df32>(km);
    df32* a_phii  = aws.alloc<df32>(km+1);
    df32* a_phil  = aws.alloc<df32>(km);
    df32* a_psk    = aws.alloc<df32>(1);
    df32* a_rbsoil = aws.alloc<df32>(1);
    df32* a_zorl   = aws.alloc<df32>(1);
    df32* a_tsea   = aws.alloc<df32>(1);
    df32* a_heat   = aws.alloc<df32>(1);
    df32* a_evap   = aws.alloc<df32>(1);
    df32* a_stress = aws.alloc<df32>(1);
    df32* a_spd1   = aws.alloc<df32>(1);
    df32* a_u10m   = aws.alloc<df32>(1);
    df32* a_v10m   = aws.alloc<df32>(1);
    df32* a_fm     = aws.alloc<df32>(1);
    df32* a_fh     = aws.alloc<df32>(1);
    df32* a_xmu    = aws.alloc<df32>(1);
    df32* a_garea  = aws.alloc<df32>(1);
    df32* a_zvfun  = aws.alloc<df32>(1);
    df32* a_sigmaf = aws.alloc<df32>(1);
    df32* a_du    = aws.alloc<df32>(km);
    df32* a_dv    = aws.alloc<df32>(km);
    df32* a_tdt   = aws.alloc<df32>(km);
    df32* a_rtg   = aws.alloc<df32>(ntrac*km);
    df32* a_hpbl  = aws.alloc<df32>(1);
    df32* a_dkt   = aws.alloc<df32>(km);
    df32* a_dku   = aws.alloc<df32>(km);
    df32* a_del   = aws.alloc<df32>(km);
    df32* a_usfco = aws.alloc<df32>(1);
    df32* a_vsfco = aws.alloc<df32>(1);
    df32* a_dusfc = aws.alloc<df32>(1);
    df32* a_dvsfc = aws.alloc<df32>(1);
    df32* a_dtsfc = aws.alloc<df32>(1);
    df32* a_dqsfc = aws.alloc<df32>(1);

    if (gy_output) {
        auto load_gy = [&](int off) -> df32 {
            return ieee64_to_df32(gy_output[(size_t)off * (size_t)nc + (size_t)column]);
        };
        int o = 0;
        for (int j = 0; j < km; ++j) sm_at(a_du, j) = load_gy(o + j); o += km;
        for (int j = 0; j < km; ++j) sm_at(a_dv, j) = load_gy(o + j); o += km;
        for (int j = 0; j < km; ++j) sm_at(a_tdt, j) = load_gy(o + j); o += km;
        for (int j = 0; j < ntrac * km; ++j) sm_at(a_rtg, j) = load_gy(o + j); o += ntrac * km;
        sm_at(a_hpbl, 0) = load_gy(o); o += 1;
        for (int j = 0; j < km; ++j) sm_at(a_dkt, j) = load_gy(o + j); o += km;
        for (int j = 0; j < km; ++j) sm_at(a_dku, j) = load_gy(o + j); o += km;
        sm_at(a_dusfc, 0) = load_gy(o++);
        sm_at(a_dvsfc, 0) = load_gy(o++);
        sm_at(a_dtsfc, 0) = load_gy(o++);
        sm_at(a_dqsfc, 0) = load_gy(o++);
    }

    char errmsg[1]; int errflg = 0;
    sm_satmedmfvdifq_run_s2s_ad(
        1, km, ntrac, 2, 3, 4, ntrac - 1,
        sm_g, sm_rd, sm_cp, sm_rv, sm_hvap, sm_hfus,
        sm_fvirt, sm_eps, sm_epsm1,
        dv, du, tdt, rtg, u1, v1, t1, q1, usfco, vsfco, 0, swh, hlw,
        xmu, garea, zvfun, sigmaf, psk, rbsoil, zorl, u10m, v10m, fm, fh,
        tsea, heat, evap, stress, spd1, kpbl, prsi, del, prsl, prslk, phii, phil,
        dt, true, dusfc, dvsfc, dtsfc, dqsfc, hpbl, dkt, dku, kinver,
        df32(1.0f), df32(1.0f), df32(1.0f), df32(1.0f), df_c(0.13), df_c(0.1),
        df32(300.0f), df32(300.0f), 0, 0, 1, dtend, dtidx, 1, 2, 3, 1,
        false, false, errmsg, errflg,
        a_dv, a_du, a_tdt, a_rtg, a_u1, a_v1, a_t1, a_q1, a_usfco, a_vsfco, a_swh, a_hlw,
        a_xmu, a_garea, a_zvfun, a_sigmaf, a_psk, a_rbsoil, a_zorl, a_u10m, a_v10m, a_fm, a_fh,
        a_tsea, a_heat, a_evap, a_stress, a_spd1, a_prsi, a_del, a_prsl, a_prslk, a_phii, a_phil,
        a_dusfc, a_dvsfc, a_dtsfc, a_dqsfc, a_hpbl, a_dkt, a_dku,
        ws, aws, stk);

    for (int j = 0; j < km; ++j) {
        df32 ad = sm_at(a_del, j);
        sm_at(a_prsi, j)     += ad;
        sm_at(a_prsi, j + 1) -= ad;
    }

    auto add_out = [&](int off, df32 val) {
        size_t idx = (size_t)off * (size_t)nc + (size_t)column;
        g_input[idx] = df32_to_ieee64(ieee64_to_df32(g_input[idx]) + val);
    };
    offset = 0;
    for (int j = 0; j < km; ++j) add_out(offset + j, sm_at(a_u1, j)); offset += km;
    for (int j = 0; j < km; ++j) add_out(offset + j, sm_at(a_v1, j)); offset += km;
    for (int j = 0; j < km; ++j) add_out(offset + j, sm_at(a_t1, j)); offset += km;
    for (int j = 0; j < ntrac * km; ++j) add_out(offset + j, sm_at(a_q1, j)); offset += ntrac * km;
    for (int j = 0; j < km; ++j) add_out(offset + j, sm_at(a_swh, j)); offset += km;
    for (int j = 0; j < km; ++j) add_out(offset + j, sm_at(a_hlw, j)); offset += km;
    for (int j = 0; j < km + 1; ++j) add_out(offset + j, sm_at(a_prsi, j)); offset += km + 1;
    for (int j = 0; j < km; ++j) add_out(offset + j, sm_at(a_prsl, j)); offset += km;
    for (int j = 0; j < km; ++j) add_out(offset + j, sm_at(a_prslk, j)); offset += km;
    for (int j = 0; j < km + 1; ++j) add_out(offset + j, sm_at(a_phii, j)); offset += km + 1;
    for (int j = 0; j < km; ++j) add_out(offset + j, sm_at(a_phil, j)); offset += km;
    add_out(offset + 0,  sm_at(a_psk, 0));
    add_out(offset + 1,  sm_at(a_rbsoil, 0));
    add_out(offset + 2,  sm_at(a_zorl, 0));
    add_out(offset + 3,  sm_at(a_tsea, 0));
    add_out(offset + 4,  sm_at(a_heat, 0));
    add_out(offset + 5,  sm_at(a_evap, 0));
    add_out(offset + 6,  sm_at(a_stress, 0));
    add_out(offset + 7,  sm_at(a_spd1, 0));
    add_out(offset + 8,  sm_at(a_u10m, 0));
    add_out(offset + 9,  sm_at(a_v10m, 0));
    add_out(offset + 10, sm_at(a_fm, 0));
    add_out(offset + 11, sm_at(a_fh, 0));
    add_out(offset + 12, sm_at(a_xmu, 0));
    add_out(offset + 13, sm_at(a_garea, 0));
    add_out(offset + 14, sm_at(a_zvfun, 0));
    add_out(offset + 15, sm_at(a_sigmaf, 0));

    if (highwater) {
        atomicMax(highwater + 0, ws.highwater);
        atomicMax(highwater + 1, aws.highwater);
    }
}
} // namespace sm_s2s_f32

extern "C" __global__ void satmedmf_gfsv17_tempo_s2s_f32_column_ad(
    int nc, int col_offset, int tile_nc, int km, int ntrac, uint64_t dt_bits,
    const uint64_t* input, uint64_t* g_input, const uint64_t* gy_output,
    df32* ws_buf, df32* aws_buf, int ws_cap,
    const uint64_t* table,
    df32* fstack_buf, int fcap,
    int* istack_buf, int icap,
    uint32_t* bstack_buf, int bcap_words,
    int* overflow, int* stats)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= tile_nc) return;
    const int c = col_offset + tid;
    const size_t warp_id = (size_t)(tid >> 5);
    const size_t lane    = (size_t)(tid & 31);

    df32* ws_col   = ws_buf  + warp_id * (size_t)ws_cap * 32ULL + lane;
    df32* aws_col  = aws_buf + warp_id * (size_t)ws_cap * 32ULL + lane;
    df32* fb_col   = fstack_buf + (size_t)tid * (size_t)fcap;
    int*  ib_col   = istack_buf + (size_t)tid * (size_t)icap;
    uint32_t* bb_col = bstack_buf + (size_t)tid * (size_t)bcap_words;

    sm_s2s_f32::S2SStack stk(fb_col, fcap, ib_col, icap, bb_col, bcap_words, overflow);
    sm_s2s_f32::sm_gfsv17_tempo_s2s_f32_run_column_ad(
        c, nc, km, ntrac, dt_bits, input, g_input, gy_output,
        ws_col, aws_col, ws_cap, table, stk, stats);

    if (stats) {
        atomicMax(stats + 2, stk.fpeak);
        atomicMax(stats + 3, stk.ipeak);
        atomicMax(stats + 4, stk.bpeak);
    }
}
