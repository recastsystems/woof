/* Correct mode, finding KF2 (RunConfig.kf_closed_heat): a Kain-Fritsch column keeps its heat.
 *
 * With the scheme's own L(T) and cp(1 + 0.887 q), a column that gives its rain away as liquid must satisfy
 *
 *     sum_k M_k [ cp_k dT_k + Lv(T_k) dqv_k - (Ls(T_k) - Lv(T_k)) dq(ice)_k ] = 0.
 *
 * The Kain-Fritsch schemes check their water this way and never their heat.  Two statements of the downdraft break it: the
 * cooling by melting snow is taken from the downdraft's air as if its mass flux were the updraft's at cloud base
 * (DTMELT = RLF*PPTMLT/(CP*UMF(KLCL)), module_cu_kfeta.F:1437-1441) and the downdraft is then scaled to about a third of that,
 * and the downdraft's air is mixed and moistened at constant equivalent potential temperature, which is not the moist enthalpy.
 * The remainder is counted when the rates are formed and given to the air the downdraft leaves behind, wherever the scheme's own
 * transport has carried it by then; a column without a downdraft gives it to the cloud's outflow.  Water, rain, winds and the
 * life of the cloud are not touched.
 *
 * THE BREAKAGE THIS PREVENTS: on 2,672 raining columns of a real 120 km globe the scheme lost 4.7 W/m2 of 937 on average and
 * 29 W/m2 and more in one column of twenty: the air under a storm's downdraft ends up too cold.
 * WRF's text is what compiles or runs without the key.  gpuwm-hex carries the same closure (mpasphys/kain_fritsch_heat.py). */
#ifndef GPUWM_KF_CLOSED_HEAT_CUH
#define GPUWM_KF_CLOSED_HEAT_CUH
struct KfHeat {
    float over, room;                                                          /* W and J K-1 of the column */

    /* Where the air that a draft leaves in the layers (kg s-1; the downdraft's, or without one the updraft's) is after the
     * scheme's time steps: kilograms of it per kilogram of layer, in `air`.  Same upstream transport as the scheme's cloud water
     * (F:2349-2382): fxm(k) is the flux through the lower face of layer k, down counted positive. */
    template <class Air, class Flux, class Down, class Up, class Per>
    __device__ __forceinline__ static void follow(const Air& air, const Flux& fxm, const Down& ddr, const Up& udr,
                                                  const Per& per_mass, float dtime, int steps, int top) {
        bool downdraft = false;
        for (int k = 1; k <= top; ++k) {
            air(k) = 0.0f;
            if (ddr(k) > 0.0f) downdraft = true;
        }
        for (int n = 1; n <= steps; ++n) {
            float below = 0.0f;
            for (int k = 1; k <= top; ++k) {
                const float left = downdraft ? ddr(k) : udr(k), face = k < top ? fxm(k + 1) : 0.0f;
                const float above = k < top ? -face * (face <= 0.0f ? air(k) : air(k + 1)) : 0.0f;
                air(k) = air(k) + (below - above + (left > 0.0f ? left : 0.0f)) * dtime * per_mass(k);
                below = above;
            }
        }
    }
    /* one layer: its mass (kg), the Exner function, the followed air, and what the layer is given (K s-1, s-1; frozen is the ice
     * handed over) */
    __device__ __forceinline__ void add(float mass, float cp, float t, float q, float pi, float air, float dtdt, float dqdt,
                                        float frozen) {
        const float lv = 3.15e6f - 2370.0f * t, cpm = cp * (1.0f + 0.887f * q);
        over += mass * (cpm * dtdt + lv * dqdt - ((2.905e6f - 259.532f * t) - lv) * frozen);
        room += mass * cpm * pi * air;
    }
    /* what goes off the layer's heating, K s-1: the followed air changes its potential temperature by one amount */
    __device__ __forceinline__ float share(float pi, float air) const { return room > 0.0f ? over * pi * air / room : 0.0f; }
};
#endif
