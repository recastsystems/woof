// Saved-frame precipitation type and amounts by type, one ensemble member frame.
// Counters mm, temperatures K, pressures Pa, geopotential m2 s-2. Forecast state is const.
// The type is the lowest-level fall-flux classifier of rw_wrfbatch::push_precip_type (snow, ice pellets,
// rain, and a mix: snow with rain, or with freezing rain where T2 <= 273.15 K), with the freezing-rain gate of saved_frame_ice (ice_accretion.cu:
// T2 or skin below 273.15 K), so ptype_freezing_rain agrees with freezing_rain_total. Amounts follow the
// right-endpoint rule of saved_frame_ice: an interval's precipitation takes the type at its end.
// TYPED LIQUIDS (rw-wrfbatch ptype_series::typed_split, 24 Nov 2026): the interval's precipitation is split by the type
// at its end into rain, freezing rain, sleet and snow liquid that add up to it (a rain-snow mix, and no type: the
// counters' frozen water is snow, the rest rain where T2 > 273.15 K; at or below, freezing rain, which saved_frame_ice
// counts: ens-ptype check r3 defect 2, a cold mix's liquid was "rain"), and the snowfalls count only what their titles say: 10:1 snow
// and sleet, Kuchera and NBM snow, model snow in the share of the frozen water typed snow. Missing history stays
// missing: a nonfinite or decreasing counter gives NaN, never zero.
// ICE AT THE GROUND (rustwx-calc ptype.rs NO_ICE_AT_K): where the 2 m air is 3 C or more nothing is snow, sleet or freezing
// rain, and the interval's frozen water is rain: ice that lands there is hail or melting graupel. THE BREAKAGE (22 Dec 2026,
// ten 3 km members over Oklahoma): up to 1.4 in of 10:1 snow was drawn under storms where no member was below 10 C.
// ICE BEFORE RAIN (ptype_series::typed_split_keeping_ice): an interval that ends as freezing rain or rain gives its frozen
// water to sleet, as the single run does. THE BREAKAGE (5 Jan 2025, 18 h against HRRR's own every-step amounts): the
// ensemble's freezing rain was 20 % too much and its sleet 36 % too little.
// ONE ARITHMETIC WITH THE SINGLE RUN (ens-ptype check r2, defect 2): a member's map must be the single run's map of the
// same member (rw_wrfbatch ptype_series, which hex members and single runs use). The tests and constants are wrf-core's
// and ptype_series': temperature (T + 300) (p / 1e5)^0.2857142857, height above ground (PH + PHB destaggered) / 9.80665
// - HGT, freezing where T2 <= 273.15 K or the skin < 273.15 K, the Kuchera ratio worked in float32 on the float32 column
// maximum, a mixed cell's rain share rounded to float32. The module is built with --fmad=false (precip_type.py) so no
// multiply-add is fused where the Rust path rounds twice. THE BREAKAGE: the kernel used R/cp = 287.04/1004.5, g = 9.81
// over the lowest geopotential, a strict T2 < 273.15 and a double Kuchera ratio, so a member's sleet differed from the
// single run's map of that member in 29 cells by up to 1.7 mm and its Kuchera snowfall in 19,000 of 32,000 cells.
#define PTYPE_KAPPA 0.2857142857
#define PTYPE_GRAVITY 9.80665
__device__ static float kuchera_ratio(double tmax) {
    // NOAA forecast-guide Kuchera ratio with a nonnegative floor (rustwx-calc snow.rs kuchera_slr): float32 throughout,
    // on the column maximum rounded to float32 (snow.rs column_max), as the Rust path works it.
    float t = (float)tmax;
    float d = __fsub_rn(271.16f, t);
    float r = t > 271.16f ? __fadd_rn(12.0f, __fmul_rn(2.0f, d)) : __fadd_rn(12.0f, d);
    return fmaxf(r, 0.0f);
}

extern "C" __global__ void saved_frame_precip_type(
    const float *rain, const float *previous_rain,
    const float *snownc, const float *previous_snownc,
    const float *graupelnc, const float *previous_graupelnc,
    const float *t2, const float *skin, const float *psfc,
    const float *qr, const float *qs, const float *qg,
    const float *theta, const float *pressure, const float *base_pressure,
    const float *geopotential, const float *base_geopotential,
    const float *ratio, const float *snowfallac, const float *previous_snowfallac, const float *snowh,
    const float *hgt,
    const float *previous_snow_liquid, const float *previous_snow_10to1, const float *previous_snow_kuchera,
    const float *previous_snow_nbm, const float *previous_ice_pellets, const float *previous_rain_liquid,
    const float *previous_snow_model,
    float *snow_liquid, float *snow_10to1, float *snow_kuchera, float *snow_nbm,
    float *ice_pellets, float *rain_liquid, float *snow_model, float *snow_depth,
    float *flag_snow, float *flag_ice_pellets, float *flag_freezing_rain, float *flag_rain,
    unsigned long long cells, int levels, int have_skin, int have_graupel, int have_column, int have_ratio,
    double hours, int base_pressure_by_level, int base_geopotential_by_level, int have_model_snow, int have_depth,
    int have_hgt) {
    // PB and PHB are full [level, cell] volumes, or one value per level (a base state that is flat), by the flags.
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    const float missing = __int_as_float(0x7fc00000);
    double t = t2[i], p = psfc[i];
    double r = qr[i], s = qs[i], g = have_graupel ? qg[i] : 0.0;
    bool sampled = isfinite(t) && t > 0 && isfinite(p) && p > 0 && isfinite(r) && isfinite(s) && isfinite(g) &&
                   (!have_skin || (isfinite(skin[i]) && skin[i] > 0));
    // --- column: warm layer within 3 km above ground, Tmax through 500 hPa (both from the mass levels) ---
    bool column = have_column && sampled;
    bool warm_aloft = false;
    double tmax = -1.0e30;
    if (column) {
        double surface = (double)geopotential[i] + base_geopotential[base_geopotential_by_level ? 0 : i];
        bool kuchera_open = true;
        for (int k = 0; k < levels; ++k) {
            unsigned long long at = (unsigned long long)k * cells + i;
            unsigned long long above = (unsigned long long)(k + 1) * cells + i;
            double pk = (double)pressure[at] + base_pressure[base_pressure_by_level ? k : at];
            double phi = 0.5 * (((double)geopotential[at] + base_geopotential[base_geopotential_by_level ? k : at]) +
                                ((double)geopotential[above] + base_geopotential[base_geopotential_by_level ? k + 1 : above]));
            double th = (double)theta[at] + 300.0;
            if (!isfinite(pk) || pk <= 0 || !isfinite(phi) || !isfinite(th) || th <= 0 || !isfinite(surface)) {
                column = false; break;
            }
            double tk = th * pow(pk / 100000.0, PTYPE_KAPPA);
            // wrf-core height_agl: the destaggered geopotential over g, less the terrain (HGT); the lowest staggered
            // geopotential stands in only for a member that carries no HGT.
            double agl = have_hgt ? phi / PTYPE_GRAVITY - (double)hgt[i] : (phi - surface) / PTYPE_GRAVITY;
            if (agl <= 3000.0 && tk > 273.15) warm_aloft = true;
            if (pk < 50000.0) kuchera_open = false;
            if (kuchera_open) tmax = fmax(tmax, tk);
            if (agl > 3000.0 && !kuchera_open) break;
        }
        if (!(tmax > 0)) column = false;
    }
    const bool warm = t2[i] >= 276.15f;      // 3 C in the 32 bits of the histories, as rustwx-calc has it
    // --- type at the frame time ---
    float fs = 0.0f, fip = 0.0f, ffz = 0.0f, fr = 0.0f;
    double liquid_share = 0.0;       // share of the interval's precipitation that fell as rain (not freezing)
    bool pellets = false;
    if (!sampled) {
        fs = fip = ffz = fr = missing;
    } else {
        double rr = fmax(r, 0.0) * 5.0, ss = fmax(s, 0.0), gg = fmax(g, 0.0) * 3.0;
        double total = rr + ss + gg;
        double rate = p / (287.04 * t) * total * 3600.0;
        if (total > 0 && rate >= 0.1) {
            double frozen = warm ? 0.0 : (ss + gg) / total;
            if (frozen >= 0.7) {
                if (!column) { fs = fip = missing; }
                else if (gg > ss && t <= 273.15 && warm_aloft) { fip = 1.0f; pellets = true; }
                else fs = 1.0f;
            } else if (frozen <= 0.3) {
                if (t <= 273.15 || (!warm && have_skin && skin[i] < 273.15f)) ffz = 1.0f;
                else { fr = 1.0f; liquid_share = 1.0; }
            } else {
                fs = 1.0f;
                if (t <= 273.15) ffz = 1.0f;       // no rain falls as rain into freezing air (rustwx-calc ptype.rs)
                else { fr = 1.0f; liquid_share = (double)(float)(rr / total); }
            }
        }
    }
    flag_snow[i] = fs; flag_ice_pellets[i] = fip; flag_freezing_rain[i] = ffz; flag_rain[i] = fr;
    // --- amounts over the interval that ends at this frame ---
    double dp = (double)rain[i] - previous_rain[i];
    double dsn = (double)snownc[i] - previous_snownc[i];
    double dgr = have_graupel ? (double)graupelnc[i] - previous_graupelnc[i] : 0.0;
    bool counters = isfinite(dsn) && dsn >= 0 && isfinite(dgr) && dgr >= 0;
    bool precipitation = isfinite(dp) && dp >= 0;
    bool typed = precipitation && sampled && isfinite(fip) && isfinite(fs) && counters;
    double add = hours > 0 ? dp : 0.0;
    double frozen = warm ? 0.0 : fmin(fmax(dsn + dgr, 0.0), add);
    double t_ra = 0.0, t_ip = 0.0, t_sn = 0.0;          // freezing rain is saved_frame_ice's
    if (typed && add > 0) {
        if (ffz >= 0.5f && fs >= 0.5f) t_sn = frozen;
        else if (ffz >= 0.5f) t_ip = frozen;
        else if (fip >= 0.5f) t_ip = add;
        else if (fr >= 0.5f && fs >= 0.5f) { t_sn = frozen; if (t > 273.15) t_ra = add - frozen; }
        else if (fr >= 0.5f) { t_ip = frozen; t_ra = add - frozen; }
        else if (fs >= 0.5f) t_sn = add;
        else { t_sn = frozen; if (t > 273.15) t_ra = add - frozen; }
    }
    snow_liquid[i] = typed ? (float)((double)previous_snow_liquid[i] + t_sn) : missing;
    snow_10to1[i] = typed ? (float)((double)previous_snow_10to1[i] + 10.0 * (t_sn + t_ip)) : missing;
    snow_kuchera[i] = typed && column ? (float)((double)previous_snow_kuchera[i] + t_sn * kuchera_ratio(tmax))
                                      : missing;
    if (hours <= 0) {
        // The start frame has no interval, so it needs no ratio (NBM publishes none at its F000).
        snow_nbm[i] = typed ? previous_snow_nbm[i] : missing;
    } else if (have_ratio) {
        double q = ratio[i];
        snow_nbm[i] = typed && isfinite(q) && q >= 0 ? (float)((double)previous_snow_nbm[i] + t_sn * q) : missing;
    } else {
        snow_nbm[i] = missing;
    }
    ice_pellets[i] = typed ? (float)((double)previous_ice_pellets[i] + t_ip) : missing;
    rain_liquid[i] = typed ? (float)((double)previous_rain_liquid[i] + t_ra) : missing;
    // The land model's own snowfall (RUC SNOWFALLAC, mm of snow, its density) in the share of the frozen water typed
    // snow, and the standing snow depth (SNOWH, m).
    double dm = have_model_snow ? (double)snowfallac[i] - previous_snowfallac[i] : (double)missing;
    double share = (dsn + dgr) > 0 ? fmin(fmax(t_sn / (dsn + dgr), 0.0), 1.0) : 0.0;
    snow_model[i] = have_model_snow && typed && isfinite(dm) && dm >= 0 ? (float)((double)previous_snow_model[i] + dm * share)
                                                                       : missing;
    double depth = have_depth ? (double)snowh[i] : (double)missing;
    snow_depth[i] = have_depth && isfinite(depth) && depth >= 0 && depth < 1.0e3 ? (float)(depth * 1000.0) : missing;
}
