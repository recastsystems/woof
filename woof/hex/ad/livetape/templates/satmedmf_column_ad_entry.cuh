__device__ void sm_run_column_ad(
    int column, int nc, int km, int ntrac, double dt,
    const double* input, double* output, const double* gy_output,
    int* output_kpbl, ad_t* scratch, const double* table, int* highwater,
    ad::RevTape<double>& tape)
{
    int capacity = (220 + 16 * ntrac) * km + 4096;
    SMWorkspace ws(scratch, table, capacity);
    int offset = 0;
    auto load = [&](int off) -> ad_t {
        uint64_t idx = (uint64_t)off * (uint64_t)nc + (uint64_t)column;
        return tape.input(0u, idx, input[idx]);
    };
    ad_t* u1    = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) u1[j] = load(offset + j); offset += km;
    ad_t* v1    = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) v1[j] = load(offset + j); offset += km;
    ad_t* t1    = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) t1[j] = load(offset + j); offset += km;
    ad_t* q1    = ws.alloc<ad_t>(ntrac*km);  for (int j = 0; j < ntrac*km; ++j) q1[j] = load(offset + j); offset += ntrac * km;
    ad_t* swh   = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) swh[j] = load(offset + j); offset += km;
    ad_t* hlw   = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) hlw[j] = load(offset + j); offset += km;
    ad_t* prsi  = ws.alloc<ad_t>(km+1);      for (int j = 0; j < km+1; ++j) prsi[j] = load(offset + j); offset += km + 1;
    ad_t* prsl  = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) prsl[j] = load(offset + j); offset += km;
    ad_t* prslk = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) prslk[j] = load(offset + j); offset += km;
    ad_t* phii  = ws.alloc<ad_t>(km+1);      for (int j = 0; j < km+1; ++j) phii[j] = load(offset + j); offset += km + 1;
    ad_t* phil  = ws.alloc<ad_t>(km);        for (int j = 0; j < km; ++j) phil[j] = load(offset + j); offset += km;
    ad_t* psk    = ws.alloc<ad_t>(1); psk[0]    = load(offset + 0);
    ad_t* rbsoil = ws.alloc<ad_t>(1); rbsoil[0] = load(offset + 1);
    ad_t* zorl   = ws.alloc<ad_t>(1); zorl[0]   = load(offset + 2);
    ad_t* tsea   = ws.alloc<ad_t>(1); tsea[0]   = load(offset + 3);
    ad_t* heat   = ws.alloc<ad_t>(1); heat[0]   = load(offset + 4);
    ad_t* evap   = ws.alloc<ad_t>(1); evap[0]   = load(offset + 5);
    ad_t* stress = ws.alloc<ad_t>(1); stress[0] = load(offset + 6);
    ad_t* spd1   = ws.alloc<ad_t>(1); spd1[0]   = load(offset + 7);
    ad_t* u10m   = ws.alloc<ad_t>(1); u10m[0]   = load(offset + 8);
    ad_t* v10m   = ws.alloc<ad_t>(1); v10m[0]   = load(offset + 9);
    ad_t* fm     = ws.alloc<ad_t>(1); fm[0]     = load(offset + 10);
    ad_t* fh     = ws.alloc<ad_t>(1); fh[0]     = load(offset + 11);
    ad_t* xmu    = ws.alloc<ad_t>(1); xmu[0]    = load(offset + 12);
    ad_t* garea  = ws.alloc<ad_t>(1); garea[0]  = load(offset + 13);
    ad_t* zvfun  = ws.alloc<ad_t>(1); zvfun[0]  = load(offset + 14);
    ad_t* sigmaf = ws.alloc<ad_t>(1); sigmaf[0] = load(offset + 15);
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
    int*  dtidx = ws.alloc<int>(100 + ntrac);
    ad_t* dtend = ws.alloc<ad_t>(ntrac*km);
    kinver[0] = km;
    for (int j = 0; j < km; ++j) del[j] = sm_sub(prsi[j], prsi[j + 1]);
    char errmsg[1]; int errflg = 0;

    sm_satmedmfvdifq_run(
        1, km, ntrac, 2, 3, 4, ntrac,
        ad_t(sm_g), ad_t(sm_rd), ad_t(sm_cp), ad_t(sm_rv), ad_t(sm_hvap), ad_t(sm_hfus),
        ad_t(sm_fvirt), ad_t(sm_eps), ad_t(sm_epsm1),
        dv, du, tdt, rtg, u1, v1, t1, q1, usfco, vsfco, 0, swh, hlw,
        xmu, garea, zvfun, sigmaf, psk, rbsoil, zorl, u10m, v10m, fm, fh,
        tsea, heat, evap, stress, spd1, kpbl, prsi, del, prsl, prslk, phii, phil,
        ad_t(dt), false, dusfc, dvsfc, dtsfc, dqsfc, hpbl, dkt, dku, kinver,
        ad_t(1.), ad_t(0.01), ad_t(0.2), ad_t(1.), ad_t(0.13), ad_t(0.13),
        ad_t(300.), ad_t(300.), 1, 0, 1, dtend, dtidx, 1, 2, 3, 1,
        false, false, errmsg, errflg, ws);

    auto store = [&](int off, const ad_t& x) {
        size_t idx = (size_t)off * (size_t)nc + (size_t)column;
        if (output) output[idx] = x.v;
        if (gy_output && x.idx != ad::AD_NONE) tape.seed(x.idx, gy_output[idx]);
    };
    offset = 0;
    for (int j = 0; j < km; ++j) store(offset + j, du[j]); offset += km;
    for (int j = 0; j < km; ++j) store(offset + j, dv[j]); offset += km;
    for (int j = 0; j < km; ++j) store(offset + j, tdt[j]); offset += km;
    for (int j = 0; j < ntrac * km; ++j) store(offset + j, rtg[j]); offset += ntrac * km;
    store(offset, hpbl[0]); offset += 1;
    for (int j = 0; j < km; ++j) store(offset + j, dkt[j]); offset += km;
    for (int j = 0; j < km; ++j) store(offset + j, dku[j]); offset += km;
    store(offset++, dusfc[0]);
    store(offset++, dvsfc[0]);
    store(offset++, dtsfc[0]);
    store(offset++, dqsfc[0]);
    if (output_kpbl) output_kpbl[column] = kpbl[0];
    if (highwater)   highwater[column]   = ws.highwater;
}
} // namespace sm_ad

extern "C" __global__ void satmedmf_column_ad(
    int nc, int col_offset, int tile_nc, int km, int ntrac, double dt,
    const double* input, double* g_input,
    double* output, const double* gy_output,
    int* kpbl, sm_ad::ad_t* scratch, const double* table, int* highwater,
    ad::RevNode<double>* _ad_tape_nodes,
    double* _ad_tape_adj,
    size_t _ad_tape_max_threads,
    uint32_t _ad_tape_max_nodes,
    int* _ad_tape_overflow,
    int _ad_use_atomic,
    uint32_t* _ad_thread_n_nodes,
    uint32_t* _ad_peak_nodes)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= tile_nc) return;
    int c = col_offset + tid;
    ad::RevTape<double> _ad_tape(
        _ad_tape_nodes, _ad_tape_adj, (size_t)tid, _ad_tape_max_threads,
        _ad_tape_max_nodes, _ad_tape_overflow, _ad_thread_n_nodes, _ad_peak_nodes);
    double* _ad_grad_inputs[1] = { g_input };
    ad::RevSweepGuard<double> _ad_guard{ &_ad_tape, _ad_grad_inputs, _ad_use_atomic == 1, _ad_use_atomic == 2 };
    size_t cap = (size_t)((220 + 16 * ntrac) * km + 4096);
    sm_ad::sm_run_column_ad(
        c, nc, km, ntrac, dt, input, output, gy_output,
        kpbl, scratch + cap * (size_t)tid, table, highwater, _ad_tape);
}
