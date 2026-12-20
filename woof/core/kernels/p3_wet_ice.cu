// gpuwm/core/kernels/p3_wet_ice.cu
//
// Wet growth, melting and the radar reflectivity of wet ice for the P3
// microphysics (RunConfig p3_wet_ice_refl = 1, experimental, off by default;
// gpuwm.core.p3_wet_ice).
//
// P3's reflectivity takes every ice particle as dry: the dielectric factor of
// ice, 0.19 of water's.  A melting snowflake or a hailstone in wet growth is
// coated in liquid and returns up to 6.5 dB more at the same mass.  This
// kernel diagnoses the liquid a particle of P3's own mean size holds, from the
// heat its surface gains or loses, and returns P3's reflectivity with the ice
// part scaled for it.  It reads the state P3 left and writes reflectivity
// only: no mass, number or temperature changes.
//
// Where the ice holds no liquid the words are P3's.
//
// Surface heat balance of one particle of diameter D at the melting point T0
// (Musil 1970; Pruppacher and Klett 1997, section 16):
//   loss = 2 pi D [k_a f (T0 - T) + L_v D_v f (rho_vs(T0) - rho_v)]
//          + c_l (T0 - T) collected
// Below T0 the loss freezes the liquid it collects; what it cannot freeze is
// the wet-growth surplus.  Above T0 the gain melts the particle.  The liquid
// held is the surplus over the shedding time plus half the melt over the time
// the particle has been falling through air warmer than T0.  The film a large
// particle can hold is Rasmussen and Heymsfield's (1987, J. Atmos. Sci. 44,
// 2754); beyond it the liquid is shed.
//
// All powers are smoothed at zero, so every derivative is bounded; gpuwm.ad
// generates the tangent and the adjoint from this text.

#define P3W_T0 273.15f
#define P3W_RT0 3.6609923e-3f    // 1 / P3W_T0
#define P3W_RD 287.0f
#define P3W_LF 3.337e5f
#define P3W_RLF 2.9967036e-6f  // 1 / P3W_LF
#define P3W_LV 2.501e6f
#define P3W_CL 4218.0f
#define P3W_PI 3.14159265f
// P3's dry-ice factor, and the same mass as a water drop: (917/1000)^2.
#define P3W_DRY 0.1892f
#define P3W_WET 0.840889f

// x where x >> e, 0 where x << -e, smooth between.  The negative side is
// written without the difference of two near-equal numbers.
__device__ __forceinline__ real p3w_pos(real x, real e)
{
    const real s = sqrtf(x * x + e * e);
    if (x >= 0.0f) return 0.5f * (x + s);
    return 0.5f * e * e / (s - x);
}

extern "C" __global__ void p3_wet_ice_reflectivity(
    const real* __restrict__ th,      // potential temperature (K)
    const real* __restrict__ p,       // pressure (Pa)
    const real* __restrict__ qv,
    const real* __restrict__ qc,
    const real* __restrict__ qr,
    const real* __restrict__ nr,      // rain number (1/kg)
    const real* __restrict__ qi,      // total ice mass
    const real* __restrict__ di,      // P3's mass-weighted ice size (m)
    const real* __restrict__ rhoi,    // and its bulk density (kg/m3)
    const real* __restrict__ vi,      // and its mass-weighted fall speed (m/s)
    const real* __restrict__ zdry,    // P3's reflectivity (dBZ)
    real* __restrict__ zwet,          // dBZ
    real* __restrict__ fw,            // liquid fraction of the ice, 0 to 1
    int n)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const real z = zdry[c];
    zwet[c] = z;
    fw[c] = 0.0f;
    // Less ice than a hundredth of a milligram per kilogram returns nothing a
    // radar sees, and below -40 C there is no liquid to collect.
    if (qi[c] < 1.0e-8f || di[c] <= 0.0f || rhoi[c] <= 0.0f) return;
    const real tk = th[c] * powf(p[c] * 1.0e-5f, 0.28571429f);
    if (tk < 233.15f) return;

    const real tc = tk - P3W_T0;
    const real rho = p[c] / (P3W_RD * tk);
    const real d = fminf(fmaxf(di[c], 2.0e-5f), 0.05f);
    const real v = fminf(fmaxf(vi[c], 0.1f), 40.0f);
    const real mass = P3W_PI / 6.0f * fminf(fmaxf(rhoi[c], 5.0f), 917.0f) * d * d * d;

    // Air properties (Pruppacher and Klett 1997, eqs. 13-18a and 13-3).
    const real ka = 0.0238f + 7.1e-5f * tc;
    const real dv = 2.11e-5f * powf(tk * P3W_RT0, 1.94f) * (101325.0f / p[c]);
    const real visc = 1.718e-5f + 4.9e-8f * tc;
    const real re = rho * v * d / visc;
    const real vent = 0.78f + 0.308f * 0.8921f * sqrtf(re);   // Sc^(1/3) = 0.892

    const real esat0 = 611.2f;
    const real rvs0 = esat0 / (461.6f * P3W_T0);
    const real rv = rho * qv[c];
    const real conduct = 2.0f * P3W_PI * d * vent;

    // Liquid swept up by the particle (kg/s).
    const real swept = 0.25f * P3W_PI * d * d * v * rho
                     * (p3w_pos(qc[c], 1.0e-7f) + p3w_pos(qr[c], 1.0e-7f));
    const real loss = conduct * (ka * (P3W_T0 - tk) + P3W_LV * dv * (rvs0 - rv))
                    + P3W_CL * (P3W_T0 - tk) * swept;

    // What the surface can freeze, and what it melts (kg/s).  The smoothing
    // width is the conduction of a tenth of a degree.
    const real width = conduct * ka * 0.1f;
    const real freeze = p3w_pos(loss, width) * P3W_RLF;
    const real melt = p3w_pos(-loss, width) * P3W_RLF;

    const real warm = p3w_pos(tc, 0.05f);
    const real surplus = p3w_pos(swept - freeze, 0.02f * width * P3W_RLF);
    // Time below the freezing level at 6.5 K/km, and 30 s to shed a film.
    const real fallen = warm / (6.5e-3f * v);
    const real cold = 1.0f / (1.0f + expf(fminf(fmaxf(tc * 8.0f, -40.0f), 40.0f)));
    const real held = cold * surplus * 30.0f
                    + (1.0f - cold) * 0.5f * melt * fallen;
    const real asked = held / mass;

    // A film of at most 2.68e-4 kg + 0.1389 of the mass stays on a large
    // dense particle; a snowflake soaks up its own meltwater.
    const real most = (2.68e-4f + 0.1389f * mass) / (2.68e-4f + 1.1389f * mass);
    const real liquid = asked / (1.0f + asked);
    const real f = liquid * most / sqrtf(liquid * liquid + most * most);

    // Rain's share of the reflectivity, from its exponential spectrum.
    const real zlin = powf(10.0f, 0.1f * z) * 1.0e-18f;
    const real r = p3w_pos(qr[c], 1.0e-9f);
    const real nrain = p3w_pos(nr[c], 1.0e-2f);
    const real water = P3W_PI * 1000.0f;
    const real zrain = rho * 720.0f * r * r / (nrain * water * water);
    const real zice = fmaxf(zlin - zrain, 0.0f);
    // Dielectric factor of the mixture: ice at 0, a water drop at 1.
    const real gain = (P3W_WET / P3W_DRY - 1.0f) * powf(f * f + 1.0e-8f, 0.65f);
    const real lift = zice * gain / (zlin + 1.0e-30f);
    fw[c] = f;
    // Less than a thousandth of a decibel is no liquid: keep P3's word.
    if (lift > 2.3e-4f) zwet[c] = z + 4.3429448f * logf(1.0f + lift);
}
