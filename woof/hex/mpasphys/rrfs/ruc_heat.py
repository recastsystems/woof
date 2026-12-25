"""RUC's heat in soil, snow and sea ice, closed: what crosses the surface is what the levels, the ice and the snow receive.

The pinned RUC (NOAA-GSL/RUCLSM 8c9f1a8, and WRF 4.6.1's) divides the heat that crosses a layer by that layer's own heat
capacity instead of the capacity of the level it enters, takes the latent heat of soil water at the middle of a layer
while the ice forms at the levels, and charges the melt of patchy snow to the covered part of the cell while the whole
cell loses it. Freezing bare soil, thin snow on freezing soil, frozen soil thawing in the sun and drying soil at noon
each gain or lose heat from nothing, and the skin is 2 to 5 C off for it.

``whole`` solves the skin, the snow and RUC's own levels as one implicit column with the pinned conductivities and
freezing curve. Each flux is taken once and given to both of its neighbours. A level's water freezes at the level, from
its own heat (Newton's method on the levels that hold ice; other columns need no second pass), and each level then takes
the temperature and ice its balance asks, so the column closes to 32-bit rounding. Snow keeps its cold through its mean
temperature, melts with the heat that reaches it, and a patchy cover loses the melt its share of the cell pays for.
The part of a temperature that a 32-bit kelvin drops is kept in the array of the pinned form's freezing flag, which this
form does not need: without it deep levels stand still and lose up to 2 W/m2. The flux of heat to the air counts the
adiabatic difference over the lowest half layer, which the pinned form leaves out. woof's RUC runs the same text
(woof/core/kernels/ruc_heat.cuh). The ground has a snow cover of its own, by depth and density (``_COVER``): RUC's counts snow
water, so 22 mm of new snow, 33 cm deep, left 0.3 of a cell to be solved as open ground.

It is an option (experimental): ``WOOF_HEX_RUC_HEAT=whole``. The pinned form, ``ruclsm``, is the default, as in woof: over
freezing ground its 2 m temperature is nearer to the stations by day and on calm nights (docs/physics-suites.md). ``whole``
needs the water of ruc_water's ``whole`` and stops beside the pinned water.
"""
from __future__ import annotations

import os
import re

from . import ruc_water

FORMS = ("ruclsm", "whole")
FORM_ENV = "WOOF_HEX_RUC_HEAT"

#: The step itself, word for word woof's kernels/ruc_heat.cuh.
CORE = r"""
// The heat of one column for one step: the ground's levels (the last one's temperature is held) and the snow on them.
// Every flux is taken once and given to both of its neighbours, and ice is a state that only heat changes. C, J, W, kg, m, s.
#define RUC_HEAT_FUSION 3.35e8f     // J per m3 of water: RUC's xlmelt
#define RUC_HEAT_SPREAD 2.083e6f    // J/m3/K: the heat capacity of water less that of the ice it makes (RUC's cw - ci/riw)
#define RUC_HEAT_SNOW 2090.f        // J/kg/K
struct RucHeat {
    int levels;                     // of the ground
    float step;
    float depth[RUC_HEAT_LEVELS];   // of ground that a level stands for
    float pass[RUC_HEAT_LEVELS];    // W/m2/K from a level to the next one down
    float hold[RUC_HEAT_LEVELS];    // J/m3/K with all its water liquid
    float water[RUC_HEAT_LEVELS];   // m3/m3 above the residual
    float t[RUC_HEAT_LEVELS];       // at the start, and at the end
    float ice[RUC_HEAT_LEVELS];     // m3/m3 of that water that is frozen, at the start and at the end
    float full, residual, curve, power;   // liquid + residual = full*(b/((273.15 - b)*curve))**(-1/power) at b K below 0 C
    float skin;                     // its temperature at the start (that of the half layer of air too), and at the end
    float flux, loss;               // W/m2 into a skin of that temperature but for vapour; W/m2/K less for each K above it
    float latent;                   // J/kg
    float soil, leaves, wet;        // kg/m2/s: vapour from the soil or the snow, from plants; the soil's share of saturation
    float dew, bare, air;           // kg/m2/s: all the dew; the share of it the snow takes; half a layer of air, per step
    float qa, qold, pressure;       // kg/kg in the air, at the skin before; what the table is divided by
    int layers;                     // of snow: 0, 1 or 2
    float pack, cold;               // kg of snow on a m2 of the ground under it; its J/m2 above 0 C, at the start and at the end
    float upper, over[2];           // the upper layer's share of the pack; W/m2/K through the upper (or only) layer and the lower
    float cover;                    // share of this ground that melting snow keeps at 0 C
    float pace;                     // W/m2 per K above 0 C that the top of the snow may melt with; negative: no limit
    bool floe; float limit;         // sea ice, and the temperature at which it stops warming
    float q, top, below;            // results: humidity at the skin; W/m2 into the surface, and from level 1 to level 2
    float melt, topmelt, thaw, middle;   // W/m2 that melt snow, of them at its top, that melt sea ice; C between two layers
    int turns;
};
RUCDEV float ruc_heat_least(float a, float b) { return a < b ? a : b; }
RUCDEV float ruc_heat_most(float a, float b) { return a > b ? a : b; }
// K below 0 C at which so much water starts to freeze
RUCDEV float ruc_heat_point(const RucHeat &h, float water) {
    const float wet = ruc_heat_most(ruc_heat_least((water + h.residual) / h.full, 1.f), 1.e-3f);
    const float x = h.curve * RUC_HEAT_POW(wet, -h.power);
    return 273.15f * x / (1.f + x);
}
RUCDEV float ruc_heat_humidity(const RucHeat &h, RUC_HEAT_TABLE_ARG, float t) {
    const float r = (t + 100.05f) * 20.f;
    const int i = r < 1.f ? 1 : r > 5000.f ? 5000 : int(r);
    return (RUC_HEAT_TABLE(i) + (RUC_HEAT_TABLE(i + 1) - RUC_HEAT_TABLE(i)) * (r - float(i))) / h.pressure;
}
RUCDEV float ruc_heat_vapour(const RucHeat &h, float q) {    // W/m2 that leave the skin with vapour
    const float more = q - h.qa, wet = more < 0.f ? 1.f : h.wet;
    return h.latent * ((more < 0.f ? h.dew : h.soil * h.wet + h.leaves) * more + h.air * (h.qa + wet * more - h.qold));
}
RUCDEV float ruc_heat_gone(const RucHeat &h, float q) {      // kg/m2/s that the snow loses to the air
    return (q < h.qa ? h.bare * h.dew : h.soil) * (q - h.qa);
}
// The skin where hold*(t - from) + the heat of its vapour is rest, on RUC's table of saturation (173.15 K, steps of 0.05 K)
RUCDEV bool ruc_heat_skin(const RucHeat &h, RUC_HEAT_TABLE_ARG, float hold, float from, float rest, float &t, float &q) {
    for (int dew = 0; dew < 2; ++dew) {
        const float take = h.latent * (dew ? h.dew + h.air : h.soil * h.wet + h.leaves + h.air * h.wet);
        const float a = take / (h.pressure * hold), b = (rest + take * h.qa - h.latent * h.air * (h.qa - h.qold)) / hold;
        const float r = (from + 100.05f) * 20.f;
        float part = 0.f, low = 0.f, rise = 0.f, node = 0.f;
        int i = r < 1.f ? 1 : r > 5000.f ? 5000 : int(r), turn = 0;
        for (; turn < 60; ++turn) {
            node = .05f * float(i) - 100.05f;
            low = RUC_HEAT_TABLE(i);
            rise = RUC_HEAT_TABLE(i + 1) - low;
            part = (b - (node - from) - a * low) / (.05f + a * rise);
            if (part >= -1.e-3f && part <= 1.001f) break;
            const float far = part < -5000.f ? -5000.f : part > 5000.f ? 5000.f : part;
            const int to = i + int(far) - (far < 0.f ? 1 : 0), next = to < 1 ? 1 : to > 5000 ? 5000 : to;
            if (next == i) return false;
            i = next;
        }
        if (turn == 60) return false;
        t = node + .05f * part;
        q = (low + rise * part) / h.pressure;
        if (q >= h.qa) break;
    }
    return true;
}
// No ice above 0 C: where a level has both, the one melts the other
RUCDEV void ruc_heat_even(float hold, float &t, float &ice) {
    if (t <= 0.f || ice <= 0.f) return;
    const float have = (hold - ice * RUC_HEAT_SPREAD) * t, asks = ice * RUC_HEAT_FUSION;
    ice = have < asks ? ice - __fdiv_rn(have, RUC_HEAT_FUSION) : 0.f;
    t = have < asks ? 0.f : (have - asks) / hold;
}
// A level's temperature and ice from the heat it gained (J/m3): what the balance asks, whatever the iteration left
RUCDEV void ruc_heat_level(float hold, float water, float gain, bool frozen, float t0, float &t, float &ice) {
    const float ice0 = ice;
    if (frozen) {
        const float made = ((hold - ice0 * RUC_HEAT_SPREAD) * (t - t0) - gain) / (RUC_HEAT_FUSION + RUC_HEAT_SPREAD * t);
        ice = ruc_heat_least(ruc_heat_most(ice0 + made, 0.f), water);
    } else ice = 0.f;
    t = t0 + (gain + (ice - ice0) * (RUC_HEAT_FUSION + RUC_HEAT_SPREAD * t0)) / (hold - ice * RUC_HEAT_SPREAD);
    ruc_heat_even(hold, t, ice);
}
RUCDEV bool ruc_heat_solve(RucHeat &h, RUC_HEAT_TABLE_ARG) {
    const int m = h.levels - 1;
    const float per = 1.f / h.step;
    const bool snow = h.layers > 0, two = h.layers == 2;
    // The pack's cold, shared among its skin, its middle and the foot that stands on the ground's first level
    float ms = 0.f, mm = 0.f, mb = 0.f, es = 0.f, em = 0.f, eb = 0.f, mid = 0.f;
    if (snow) {
        const float half = .5f * RUC_HEAT_SNOW * h.pack, cold = ruc_heat_least(h.cold, 0.f);
        ms = two ? half * h.upper : half;
        mm = two ? half : 0.f;
        mb = two ? half * (1.f - h.upper) : half;
        eb = ruc_heat_most(cold, mb * ruc_heat_least(h.t[0], 0.f));
        if (two) {
            es = ruc_heat_most(cold - eb, ms * ruc_heat_least(h.skin, 0.f));
            em = cold - eb - es;
            mid = em / mm;
        } else es = cold - eb;
        es += h.cold - cold;
    }
    const float ts = h.skin, t00 = h.t[0], from = snow ? ts : t00, top = h.flux - h.loss * (from - ts);
    const float gs = h.over[0], gb = two ? h.over[1] : h.over[0], high = two ? mid : ts;
    const float lim = h.floe ? h.limit : 0.f, share = h.floe ? 1.f : h.cover;
    float al[RUC_HEAT_LEVELS], be[RUC_HEAT_LEVELS], d[RUC_HEAT_LEVELS], at[RUC_HEAT_LEVELS], point[RUC_HEAT_LEVELS];
    bool frozen[RUC_HEAT_LEVELS];
    for (int k = 0; k < m; ++k) {
        point[k] = !h.floe && h.t[k] < 0.f ? ruc_heat_point(h, h.water[k]) : -1.f;
        frozen[k] = point[k] >= 0.f && h.t[k] < -point[k];
        at[k] = h.t[k];
        d[k] = 0.f;
    }
    d[m] = 0.f;
    bool foot = snow && t00 >= lim, middle = two && mid > -1.e-6f, done = false, held_at_limit = false;
    float tskin = from, q = 0.f, tm = mid;
    int turn = 0;
    for (; turn < 12 && !done; ++turn) {
        done = true;
        // Up: what is left of a level's conductance to the one below, and that one's pull
        float ease = h.pass[m - 1], push = 0.f, hold = 0.f, rest = 0.f;
        for (int k = m - 1; k >= 0; --k) {
            const float a0 = h.depth[k] * per, had = h.ice[k] * (RUC_HEAT_FUSION + RUC_HEAT_SPREAD * h.t[k]);
            float a = a0 * h.hold[k], off = a0 * had;
            if (frozen[k]) {                                  // its water follows the curve, about at[k]
                const float b = -at[k];
                float liquid = h.full * RUC_HEAT_POW(b / ((273.15f - b) * h.curve), -1.f / h.power);
                float slope = liquid / h.power * 273.15f / ((273.15f - b) * b);
                liquid -= h.residual;
                if (liquid <= 0.f) { liquid = 0.f; slope = 0.f; }
                const float ice = h.water[k] - ruc_heat_least(liquid, h.water[k]);
                const float fuse = RUC_HEAT_FUSION + RUC_HEAT_SPREAD * at[k], went = at[k] - h.t[k];
                a = a0 * (h.hold[k] - ice * RUC_HEAT_SPREAD + slope * fuse);
                off = a0 * (h.hold[k] * went - ice * fuse + had) - a * went;
            }
            hold = a + ease;
            rest = push - off - h.pass[k] * (h.t[k] - h.t[k + 1]);
            if (k == 0) break;
            const float up = h.pass[k - 1], all = hold + up;
            al[k] = up / all;
            be[k] = (rest + up * (h.t[k - 1] - h.t[k])) / all;
            ease = up * hold / all;
            push = up * be[k];
        }
        // the snow between the ground's first level and the skin
        float free0 = 0.f, freem = 0.f, sum0 = 1.f, summ = 1.f, alm = 0.f, bem = 0.f;
        if (snow) {
            hold += mb * per;
            rest -= (mb * t00 - eb) * per;
            sum0 = hold + gb;
            free0 = (rest + gb * (high - t00)) / sum0;
            al[0] = gb / sum0;
            be[0] = free0;
            if (foot) {                                       // the covered share stays at 0 C
                be[0] = lim + (1.f - share) * (t00 + free0 - lim) - t00;
                al[0] *= 1.f - share;
            }
            ease = foot ? gb * (1.f - al[0]) : gb * hold / sum0;
            push = gb * be[0];
            float next = t00;
            if (two) {
                const float holdm = mm * per + ease;
                summ = holdm + gs;
                freem = (push - gb * (mid - t00) + gs * (ts - mid)) / summ;
                alm = middle ? 0.f : gs / summ;
                bem = middle ? -mid : freem;
                ease = middle ? gs : gs * holdm / summ;
                push = gs * bem;
                next = mid;
            }
            hold = ms * per + ease;
            rest = push - (ms * ts - es) * per - gs * (ts - next);
        }
        hold += h.loss;
        rest += top;
        if (!ruc_heat_skin(h, RUC_HEAT_TABLE_PASS, hold, from, rest, tskin, q)) return false;
        h.topmelt = 0.f;
        held_at_limit = false;
        if (snow && tskin > 0.f) {
            // what would hold the covered share at 0 C melts snow, as far as there is snow and the pace allows
            const float mean = (1.f - h.cover) * (h.floe ? lim : tskin), qm = ruc_heat_humidity(h, RUC_HEAT_TABLE_PASS, mean);
            const float need = ruc_heat_most(rest - hold * (mean - from) - ruc_heat_vapour(h, qm), 0.f);
            float give = RUC_HEAT_FUSION * 1.e-3f * ruc_heat_most(h.pack * per - ruc_heat_gone(h, qm), 0.f);
            if (h.pace >= 0.f) give = ruc_heat_least(give, h.pace * ruc_heat_most(1.f, tskin));
            h.topmelt = ruc_heat_least(give, need);
            if (give >= need) { tskin = mean; q = qm; }
            else if (give > 0.f && !ruc_heat_skin(h, RUC_HEAT_TABLE_PASS, hold, from, rest - give, tskin, q)) return false;
        } else if (h.floe && !snow && tskin > lim) {
            held_at_limit = true;
            tskin = lim;
            q = ruc_heat_humidity(h, RUC_HEAT_TABLE_PASS, lim);
        }
        if (snow) {                                           // no more vapour than there is snow
            const float gone = ruc_heat_gone(h, q) * h.step;
            if (gone > 1.00001f * h.pack) { h.soil *= h.pack / gone; done = false; }
        }
        // and down again
        float step = tskin - from;
        if (two) {
            const bool melts = mid + freem + gs / summ * step > 0.f;
            step = bem + alm * step;
            tm = mid + step;
            if (melts != middle) { middle = melts; done = false; }
        }
        if (snow) {
            const bool melts = t00 + free0 + gb / sum0 * step > lim;
            d[0] = be[0] + al[0] * step;
            if (melts != foot) { foot = melts; done = false; }
        } else d[0] = step;
        for (int k = 1; k < m; ++k) d[k] = be[k] + al[k] * d[k - 1];
        if (h.floe) continue;
        for (int k = 0; k < m; ++k) {
            const float t = h.t[k] + d[k];
            if (!frozen[k]) {
                if (t >= 0.f) continue;
                if (point[k] < 0.f) point[k] = ruc_heat_point(h, h.water[k]);
                if (t < -point[k]) { frozen[k] = true; at[k] = -point[k]; done = false; }
            } else if (t > -point[k]) {
                if (at[k] >= -point[k]) frozen[k] = false; else at[k] = -point[k];
                done = false;
            } else if ((t < at[k] ? at[k] - t : t - at[k]) > 1.e-4f - .02f * ruc_heat_most(t, at[k])) {
                at[k] = t;
                done = false;
            }
        }
    }
    h.turns = turn;
    // The books: every flux once, then each level's own balance
    h.q = q;
    h.top = top - h.loss * (tskin - from) - ruc_heat_vapour(h, q);
    h.thaw = 0.f;
    float below[RUC_HEAT_LEVELS], into = h.top, melt = h.topmelt, held = 0.f, t = t00 + d[0], gain0;
    for (int k = 0; k < m; ++k) below[k] = h.pass[k] * ((h.t[k] - h.t[k + 1]) + (d[k] - d[k + 1]));
    h.below = below[0];
    if (snow) {
        const float first = gs * (tskin - (two ? tm : t));
        held = es + h.step * (h.top - first - h.topmelt);
        into = first;
        if (two) {
            const float second = gb * (tm - t), more = em + h.step * (first - second);
            if (more > 0.f) melt += more * per; else held += more;
            into = second;
        }
        gain0 = ((into - below[0]) * h.step + eb - mb * t00) / h.depth[0];
        const float all = h.hold[0] + mb / h.depth[0];
        float ice = h.ice[0];
        if (foot) {
            const float over = (gain0 - all * (t - t00) - ice * (RUC_HEAT_FUSION + RUC_HEAT_SPREAD * t00)) * h.depth[0] * per;
            if (over > 0.f) {
                if (h.floe) h.thaw = over; else melt += over;
                ice = 0.f;
            } else foot = false;
        }
        if (!foot) ruc_heat_level(all, h.water[0], gain0, frozen[0], t00, t, ice);
        held += mb * t;
        h.ice[0] = ice;
    } else {
        gain0 = (into - below[0]) * h.step / h.depth[0];
        if (held_at_limit) h.thaw = (gain0 - h.hold[0] * d[0]) * h.depth[0] * per;
        else ruc_heat_level(h.hold[0], h.water[0], gain0, frozen[0], t00, t, h.ice[0]);
    }
    for (int k = 1; k < m; ++k) {
        const float t0 = h.t[k];
        h.t[k] = t0 + d[k];
        ruc_heat_level(h.hold[k], h.water[k], (below[k - 1] - below[k]) * h.step / h.depth[k], frozen[k], t0, h.t[k], h.ice[k]);
    }
    if (snow) {
        const float gone = ruc_heat_gone(h, q), left = RUC_HEAT_FUSION * 1.e-3f * ruc_heat_most(h.pack * per - gone, 0.f);
        float pack = h.pack - h.step * (gone + melt * (1.e3f / RUC_HEAT_FUSION)), give = 0.f;
        if (melt >= left || pack < 1.e-4f) {                  // the last of it: the ground has what the snow no longer takes
            give = (melt - left) * h.step + held;
            melt = left;
            pack = held = 0.f;
        } else {                                              // no colder than its coldest part
            const float low = RUC_HEAT_SNOW * pack * ruc_heat_least(ruc_heat_least(tskin, two ? tm : 0.f), ruc_heat_least(t, 0.f));
            if (held < low) { give = held - low; held = low; }
        }
        if (give != 0.f) {
            const float t0 = t;
            ruc_heat_level(h.hold[0], h.water[0], give / h.depth[0], h.ice[0] > 0.f, t0, t, h.ice[0]);
        }
        h.pack = pack;
        h.cold = held;
    }
    h.melt = melt;
    h.t[0] = t;
    h.middle = two ? tm : t;
    h.skin = snow ? tskin : t;
    return true;
}
// ---- between the column and RUC's own words: rows of levels count from 1, temperatures are in K, snow in m of water ----
struct RucHeatAir { float conflx, rain, patm, tabs, qvatm, emiss, rnet, qkms, tkms, rho, cp, stbolt; };   // rain: W/m2/K
struct RucHeatSoil { float rhocs, cp, cvw, dqm, qmin, psis, bclh; };
struct RucHeatSnow { float fresh, share, cover, deltsn, snth, keff, pace, stays; };   // pack and fresh are of the whole cell, share its part under snow
// J/m3/K of soil whose water above the residual is all liquid, as in soilprop
RUCDEV float ruc_heat_hold(const RucHeatSoil &s, float water) {
    return (1.f - s.dqm - s.qmin) * s.rhocs + (water + s.qmin) * s.cvw + (s.dqm - water) * s.cp * 1.2f;
}
// A temperature in C with the part its 32-bit kelvin drops, and back
RUCDEV float ruc_heat_celsius(float kelvin, float rest) {
    return (kelvin - 273.15f) + ((rest > -1.e-4f && rest < 1.e-4f) ? rest : 0.f);
}
RUCDEV void ruc_heat_kelvin(float t, float &kelvin, float &rest) {
    kelvin = 273.15f + t;
    rest = t - (kelvin - 273.15f);
}
// The words the state holds drop the last digits of the ice, 0.4 W/m2 in a metre of frozen soil: the temperature takes them
RUCDEV float ruc_heat_reword(float t, float hold, float ice, float kept) {
    return t + (kept - ice) * (RUC_HEAT_FUSION + RUC_HEAT_SPREAD * t) / (hold - kept * RUC_HEAT_SPREAD);
}
RUCDEV void ruc_heat_column(RucHeat &h, int nzs, float delt, RUC_HEAT_ROW z, RUC_HEAT_ROW thdif, RUC_HEAT_ROW cap) {
    h.levels = nzs; h.step = delt;
    for (int k = 1; k <= nzs; ++k) {
        h.depth[k - 1] = .5f * ((k < nzs ? z(k + 1) + z(k) : 2.f * z(nzs)) - (k > 1 ? z(k) + z(k - 1) : 0.f));
        h.pass[k - 1] = k < nzs ? thdif(k) * cap(k) / (z(k + 1) - z(k)) : 0.f;
        h.water[k - 1] = h.ice[k - 1] = 0.f;
    }
    h.full = 1.f; h.residual = h.curve = 0.f; h.power = 1.f;
    h.leaves = 0.f; h.wet = h.bare = h.cover = h.upper = 1.f; h.pace = -1.f;
    h.layers = 0; h.pack = h.cold = h.over[0] = h.over[1] = 0.f;
    h.floe = false; h.limit = 0.f;
}
RUCDEV void ruc_heat_ground(RucHeat &h, const RucHeatSoil &s, int nzs, float delt, RUC_HEAT_ROW z, RUC_HEAT_ROW thdif, RUC_HEAT_ROW cap,
        RUC_HEAT_ROW soilmois, RUC_HEAT_ROW soiliqw, RUC_HEAT_ROW tso, RUC_HEAT_ROW keepfr) {
    ruc_heat_column(h, nzs, delt, z, thdif, cap);
    h.full = s.dqm + s.qmin; h.residual = s.qmin; h.curve = __fdiv_rn(9.81f * (-s.psis), 3.35e5f); h.power = s.bclh;
    for (int k = 1; k <= nzs; ++k) {
        h.water[k - 1] = soilmois(k);
        h.hold[k - 1] = ruc_heat_hold(s, soilmois(k));
        h.t[k - 1] = ruc_heat_celsius(tso(k), keepfr(k));
        // Water that something else put into a warm level (irrigation, an analysis) is not ice
        h.ice[k - 1] = h.t[k - 1] > 1.e-3f ? 0.f : ruc_heat_most(soilmois(k) - soiliqw(k), 0.f);
    }
}
RUCDEV void ruc_heat_floe(RucHeat &h, int nzs, float delt, RUC_HEAT_ROW z, RUC_HEAT_ROW thdifice, RUC_HEAT_ROW capice, RUC_HEAT_ROW tso) {
    ruc_heat_column(h, nzs, delt, z, thdifice, capice);
    h.floe = true; h.limit = 271.4f - 273.15f;
    for (int k = 1; k <= nzs; ++k) {
        h.hold[k - 1] = capice(k);
        h.t[k - 1] = ruc_heat_least(tso(k) - 273.15f, h.limit);
    }
}
// The first level's air brought down to the ground. RUC takes the flux of heat from the two temperatures as they are, so
// ground warmed air of its own potential temperature: 11 W/m2 too much upward on a plains day with a level at 8.7 m.
RUCDEV float ruc_heat_lowered(float tabs, float conflx, float cp) { return tabs + 9.81f / cp * conflx; }
// The skin's terms: net radiation at the old skin, half of the emission taken anew, half of the lowest layer of air, and
// rain that falls at its own temperature. Returns the W/m2/K of the skin that neither air nor rain takes.
RUCDEV float ruc_heat_sky(RucHeat &h, const RucHeatAir &a, float latent, float soilt, float qvg) {
    const float half = .5f * a.conflx / h.step * a.rho, warm = a.tkms * a.cp * a.rho;
    const float still = half * a.cp + .5f * a.emiss * a.stbolt * soilt * (soilt * soilt);
    h.skin = soilt - 273.15f;
    h.flux = a.rnet + warm * (ruc_heat_lowered(a.tabs, a.conflx, a.cp) - soilt) + a.rain * (ruc_heat_most(273.15f, a.tabs) - soilt);
    h.loss = warm + still + a.rain;
    h.latent = latent; h.dew = a.qkms * a.rho; h.air = half; h.qa = a.qvatm; h.qold = qvg; h.pressure = a.patm * 1.e3f;
    return still;
}
// RUC's x: what the skin, the air under the lowest half level and the rain hold back
RUCDEV float ruc_heat_store(const RucHeat &h, const RucHeatAir &a, float still, float soilt, float tn, float qvg) {
    return still * (soilt - tn) + h.latent * h.air * (qvg - h.qold) - a.rain * (ruc_heat_most(273.15f, a.tabs) - soilt);
}
RUCDEV void ruc_heat_return(const RucHeat &h, int nzs, RUC_HEAT_ROW soilmois, RUC_HEAT_ROW soiliqw, RUC_HEAT_ROW soilice, RUC_HEAT_ROW tso,
        RUC_HEAT_ROW keepfr) {
    for (int k = 1; k < nzs; ++k) {
        soilice(k) = __fdiv_rn(h.ice[k - 1], .9f);
        const float kept = .9f * soilice(k);
        ruc_heat_kelvin(ruc_heat_reword(h.t[k - 1], h.hold[k - 1], h.ice[k - 1], kept), tso(k), keepfr(k));
        soiliqw(k) = ruc_heat_most(soilmois(k) - kept, 0.f);
    }
}
// Soil under the open sky. soil and leaves: kg/m2/s of vapour from the ground and from plants for each kg/kg
RUCDEV bool ruc_heat_bare(const RucHeatAir &a, const RucHeatSoil &g, int nzs, float delt, float soil, float leaves, float mavail, float ease,
        float xlv, RUC_HEAT_TABLE_ARG, RUC_HEAT_ROW z, RUC_HEAT_ROW thdif, RUC_HEAT_ROW cap, RUC_HEAT_ROW soilmois, RUC_HEAT_ROW soiliqw,
        RUC_HEAT_ROW soilice, RUC_HEAT_ROW tso, RUC_HEAT_ROW keepfr, float &soilt, float &qvg, float &qsg, float &qcg, float &s, float &x) {
    RucHeat h;
    ruc_heat_ground(h, g, nzs, delt, z, thdif, cap, soilmois, soiliqw, tso, keepfr);
    h.pass[0] *= ease;
    const float tn = soilt, still = ruc_heat_sky(h, a, xlv, soilt, qvg);
    h.soil = soil; h.leaves = leaves; h.wet = mavail;
    if (!ruc_heat_solve(h, RUC_HEAT_TABLE_PASS)) return false;
    ruc_heat_return(h, nzs, soilmois, soiliqw, soilice, tso, keepfr);
    soilt = 273.15f + h.skin;
    qsg = h.q;
    qcg = h.q < h.qa ? (1.f - mavail) * (h.qa - h.q) : 0.f;
    qvg = h.q < h.qa ? h.q : h.qa + mavail * (h.q - h.qa);
    s = h.top;
    x = ruc_heat_store(h, a, still, soilt, tn, qvg);
    return true;
}
// The snow of the covered ground, its cold and its layers
RUCDEV void ruc_heat_pack(RucHeat &h, const RucHeatSnow &w, float snwe, float snhei, float tsnav, float tabs) {
    const float whole = 1.e3f / w.share, fresh = ruc_heat_least(w.fresh, snwe) * whole;
    h.pack = snwe * whole;
    h.cold = RUC_HEAT_SNOW * (h.pack * tsnav + fresh * (ruc_heat_least(tabs - 273.15f, 0.f) - tsnav));
    h.cover = w.cover;
    h.pace = w.pace < 0.f ? w.pace : w.pace * RUC_HEAT_FUSION * (1.f - w.stays);
    if (snhei > w.deltsn + w.snth) {
        h.layers = 2; h.upper = w.deltsn / snhei;
        h.over[0] = w.keff / w.deltsn; h.over[1] = w.keff / (snhei - w.deltsn);
    } else {
        h.layers = 1;
        h.over[0] = w.keff / ruc_heat_most(snhei, 2.e-3f);    // 2 mm and less: the ground's own resistance is the larger
    }
}
// What is left of the pack. Of what melts at its top a share stays as wet snow and makes the pack denser; heat was taken for the rest
RUCDEV void ruc_heat_unpack(const RucHeat &h, const RucHeatSnow &w, float delt, float &snwe, float &snhei, float &rhosn, float &tsnav, float &rsm) {
    rsm = w.stays / (1.f - w.stays) * h.topmelt * (1.e3f / RUC_HEAT_FUSION) * delt;
    if (rsm > 0.f && h.pack > rsm)
        rhosn = ruc_heat_least(ruc_heat_most(58.8f, (rhosn * (h.pack - rsm) + 1.e3f * rsm) / h.pack), 500.f);
    rsm *= 1.e-3f * w.share;
    snwe = h.pack * 1.e-3f * w.share;
    snhei = snwe * 1.e3f / rhosn;
    tsnav = h.pack > 0.f ? h.cold / (RUC_HEAT_SNOW * h.pack) : h.skin;
}
// Soil under snow. soil: the vapour of snow no plant covers, apart: the share plants leave free. melt: m/s of water from the covered
// ground; s and melted: W/m2 there, into the snow and the soil and into melting; beta: less than 1 where the air would take more than there is
RUCDEV bool ruc_heat_covered(const RucHeatAir &a, const RucHeatSoil &g, const RucHeatSnow &w, int nzs, float delt, float soil, float leaves,
        float apart, float xlvm, RUC_HEAT_TABLE_ARG, RUC_HEAT_ROW z, RUC_HEAT_ROW thdif, RUC_HEAT_ROW cap, RUC_HEAT_ROW soilmois,
        RUC_HEAT_ROW soiliqw, RUC_HEAT_ROW soilice, RUC_HEAT_ROW tso, RUC_HEAT_ROW keepfr, float &soilt, float &soilt1, float &tsnav, float &qvg,
        float &snwe, float &snhei, float &rhosn, float &rsm, float &beta, float &melt, float &melted, float &s, float &x, int &ilnb) {
    RucHeat h;
    ruc_heat_ground(h, g, nzs, delt, z, thdif, cap, soilmois, soiliqw, tso, keepfr);
    const float tn = soilt, still = ruc_heat_sky(h, a, xlvm, soilt, qvg);
    h.soil = soil; h.leaves = leaves; h.bare = apart;
    ruc_heat_pack(h, w, snwe, snhei, tsnav, a.tabs);
    if (!ruc_heat_solve(h, RUC_HEAT_TABLE_PASS)) return false;
    ruc_heat_return(h, nzs, soilmois, soiliqw, soilice, tso, keepfr);
    soilt = 273.15f + h.skin;
    ilnb = h.layers;
    soilt1 = h.layers == 2 ? 273.15f + h.middle : tso(1);
    qvg = h.q;
    beta = soil > 0.f ? h.soil / soil : 1.f;
    melt = __fdiv_rn(h.melt, RUC_HEAT_FUSION);
    melted = h.melt;
    s = h.top - h.melt;
    ruc_heat_unpack(h, w, delt, snwe, snhei, rhosn, tsnav, rsm);
    x = ruc_heat_store(h, a, still, soilt, tn, qvg);
    return true;
}
// Sea ice under the open sky or under snow. thaw: W/m2 that melt the ice, whose depth RUC keeps
RUCDEV bool ruc_heat_ice(const RucHeatAir &a, const RucHeatSnow &w, int nzs, float delt, float latent, RUC_HEAT_TABLE_ARG, RUC_HEAT_ROW z,
        RUC_HEAT_ROW thdifice, RUC_HEAT_ROW capice, RUC_HEAT_ROW tso, float &soilt, float &soilt1, float &tsnav, float &qvg, float &snwe,
        float &snhei, float &rhosn, float &rsm, float &eeta, float &melted, float &thaw, float &s, float &x, int &ilnb) {
    RucHeat h;
    ruc_heat_floe(h, nzs, delt, z, thdifice, capice, tso);
    const float tn = soilt, still = ruc_heat_sky(h, a, latent, soilt, qvg);
    h.soil = h.dew;
    if (snwe > 0.f) ruc_heat_pack(h, w, snwe, snhei, tsnav, a.tabs);
    if (!ruc_heat_solve(h, RUC_HEAT_TABLE_PASS)) return false;
    for (int k = 1; k < nzs; ++k) tso(k) = 273.15f + h.t[k - 1];
    soilt = 273.15f + h.skin;
    ilnb = h.layers;
    soilt1 = h.layers == 2 ? 273.15f + h.middle : tso(1);
    qvg = h.q;
    eeta = (h.q < h.qa ? h.dew : h.soil) * (h.q - h.qa);
    melted = h.melt;
    thaw = h.thaw;
    s = h.top - h.melt - h.thaw;
    if (h.layers) ruc_heat_unpack(h, w, delt, snwe, snhei, rhosn, tsnav, rsm);
    x = ruc_heat_store(h, a, still, soilt, tn, qvg);
    return true;
}
// After the soil's water moved: ice stays where it is, unless its level holds less water than that; the level pays the melt
RUCDEV void ruc_heat_settle(const RucHeatSoil &s, int nzs, RUC_HEAT_ROW soilmois, RUC_HEAT_ROW soiliqw, RUC_HEAT_ROW soilice,
        RUC_HEAT_ROW smfrkeep, RUC_HEAT_ROW tso, RUC_HEAT_ROW keepfr) {
    for (int k = 1; k <= nzs; ++k) {
        const float ice = .9f * soilice(k);
        if (ice > soilmois(k)) {
            soilice(k) = __fdiv_rn(soilmois(k), .9f);
            ruc_heat_kelvin(ruc_heat_reword(ruc_heat_celsius(tso(k), keepfr(k)), ruc_heat_hold(s, soilmois(k)), ice, .9f * soilice(k)),
                tso(k), keepfr(k));
        }
        soiliqw(k) = ruc_heat_most(soilmois(k) - .9f * soilice(k), 0.f);
        smfrkeep(k) = soilice(k);
    }
}
// A cell from its bare part (a) and its snow-covered part (b), whose heat adds up
RUCDEV void ruc_heat_blend(const RucHeatSoil &s, float share, int nzs, RUC_HEAT_ROW qa, RUC_HEAT_ROW ia, RUC_HEAT_ROW ta, RUC_HEAT_ROW ra,
        RUC_HEAT_ROW qb, RUC_HEAT_ROW ib, RUC_HEAT_ROW tb, RUC_HEAT_ROW rb, RUC_HEAT_ROW liquid, RUC_HEAT_ROW smfrkeep) {
    const float apart = 1.f - share;
    for (int k = 1; k <= nzs; ++k) {
        const float a = ruc_heat_celsius(ta(k), ra(k)), b = ruc_heat_celsius(tb(k), rb(k));
        const float more = (qa(k) - qb(k)) * (s.cvw - s.cp * 1.2f) - (ia(k) - ib(k)) * .9f * RUC_HEAT_SPREAD;
        qb(k) = qa(k) * apart + qb(k) * share;
        const float hold = ruc_heat_hold(s, qb(k));
        float ice = (ia(k) * apart + ib(k) * share) * .9f;
        float t = a * apart + b * share + apart * share * (a - b) * more / (hold - ice * RUC_HEAT_SPREAD);
        ruc_heat_even(hold, t, ice);
        ib(k) = __fdiv_rn(ice, .9f);
        ruc_heat_kelvin(t, tb(k), rb(k));
        liquid(k) = ruc_heat_most(qb(k) - ib(k) * .9f, 0.f);
        smfrkeep(k) = ib(k);
    }
}
// The start's water, split once between ice and liquid by this step's own curve at the start's temperature. RUC's start
// (ruclsminit) splits it for the soil class that covers most of a cell, the step for the mean of the cell's classes
// (mosaic_soil). Paid for in heat, that difference cooled ground at -7 C by 7 C, or warmed it by 3, in the first hour.
RUCDEV void ruc_heat_begin(const RucHeatSoil &s, int nzs, RUC_HEAT_ROW water, RUC_HEAT_ROW soiliqw, RUC_HEAT_ROW soilice, RUC_HEAT_ROW smfrkeep,
        RUC_HEAT_ROW tso, RUC_HEAT_ROW keepfr) {
    const float curve = __fdiv_rn(9.81f * (-s.psis), 3.35e5f);
    for (int k = 1; k <= nzs; ++k) {
        const float b = -ruc_heat_celsius(tso(k), keepfr(k));
        float liquid = water(k);
        if (b > 0.f) {
            const float held = (s.dqm + s.qmin) * RUC_HEAT_POW(b / ((273.15f - b) * curve), -1.f / s.bclh) - s.qmin;
            liquid = ruc_heat_least(ruc_heat_most(held, 0.f), liquid);
        }
        soiliqw(k) = liquid;
        soilice(k) = __fdiv_rn(water(k) - liquid, .9f);
        smfrkeep(k) = soilice(k);
    }
}
// The state's own words for a level's water (total and liquid, residual included), and its temperature with what they drop of the ice
RUCDEV void ruc_heat_words(const RucHeatSoil &s, float total, float liquid, float ice, float &tso, float &keepfr) {
    const float water = ruc_heat_least(ruc_heat_most(total - s.qmin, 0.f), s.dqm);
    const float kept = water - ruc_heat_least(ruc_heat_most(liquid - s.qmin, 0.f), water);
    ruc_heat_kelvin(ruc_heat_reword(ruc_heat_celsius(tso, keepfr), ruc_heat_hold(s, water), ice, kept), tso, keepfr);
}
"""
#: What the step asks of the engine around it.
_WORDS = """
#define RUC_HEAT_POW(x, y) gfk_pow(x, y)
#define RUC_HEAT_LEVELS 9
#define RUC_HEAT_ROW FArray<float>
#define RUC_HEAT_TABLE_ARG FArray<float> tbq
#define RUC_HEAT_TABLE_PASS tbq
#define RUC_HEAT_TABLE(i) tbq(i)
"""
#: Sea ice, in place of the pinned routines.
_ICE = r"""
RUCDEV void ice_sice(@SICE@) {
    const RucHeatAir air{conflx, rainf * cw * prcpms, patm, tabs, qvatm, emiss, rnet, qkms, tkms, rho, cp, stbolt};
    const RucHeatSnow none{0.f, 1.f, 1.f, 0.f, 0.f, 0.f, -1.f, 0.f};
    float snow = 0.f, depth = 0.f, dense = 0.f, wet = 0.f, first, mean = 0.f, melted, thaw, x;
    int layers;
    if (!ruc_heat_ice(air, none, nzs, delt, xls, tbq, zsmain, thdifice, capice, tso, soilt, first, mean, qvg, snow, depth, dense, wet, eeta,
        melted, thaw, s, x, layers)) { atomicOr(arena.error, 1); return; }
    qsg = qvg;
    qcg = 0.f;
    dew = ruc_heat_most(qkms * (qvatm - qsg), 0.f);
    hfx = tkms * cp * rho * (soilt - ruc_heat_lowered(tabs, conflx, cp));
    qfx = xls * eeta;
    fltot = rnet - hfx - qfx - s - x - thaw;                  // thaw melts the ice, whose depth RUC keeps
    hfx = hfx * gfk_pow(p1000mb * 0.00001f / patm, rovcp);
    evapl = eeta;
    prcpl = prcpms;
}
RUCDEV void ice_snowseaice(@SNOWSEAICE@, float fresh, float snow_cover) {
#ifdef RUC_ICE_ENTRY_CONTEXT
    if (arena.snowtemp_calls) ++*arena.snowtemp_calls;
#endif
    const float snth = 0.01f * 1.e3f / rhosn, xlvm = xlv + 3.35e5f;
    float x, melted, thaw, deltsn = 0.05f * 1.e3f / rhosn;
    snhei = snwe * 1.e3f / rhosn;
    if (snhei >= deltsn + snth && snhei - deltsn - snth < snth) deltsn = 0.5f * (snhei - snth);
    const RucHeatAir air{conflx, rainf * cw * prcpms, patm, tabs, qvatm, emiss, rnet, qkms, tkms, rho, cp, stbolt};
    const RucHeatSnow pack{fresh, snow_cover, snowfrac, deltsn, snth, 0.265f, -1.f,
        snhei > 0.01f ? ruc_heat_least(.18f, ruc_heat_most(.08f, snwe / .10f * .13f)) : 0.f};
    if (!ruc_heat_ice(air, pack, nzs, delt, xlvm, tbq, zsmain, thdifice, capice, tso, soilt, soilt1, tsnav, qvg, snwe, snhei, rhosn, rsm, eeta,
        melted, thaw, s, x, ilnb)) { atomicOr(arena.error, 1); return; }
    qsg = qvg;
    qcg = 0.f;
    smelt = __fdiv_rn(melted, RUC_HEAT_FUSION);                         // m/s of water from the ice under the snow
    snweprint = snwe;
    snheiprint = snhei;
    snom += smelt * snow_cover * delt * 1.e3f;
    dew = ruc_heat_most(qkms * (qvatm - qsg), 0.f);
    hfx = tkms * cp * rho * (soilt - ruc_heat_lowered(tabs, conflx, cp));
    sublim = eeta;
    qfx = xlvm * eeta;
    fltot = rnet - hfx - qfx - s - melted - x - thaw;
    snoh = melted * snow_cover;
    snflx = s * snow_cover;
    hfx = hfx * gfk_pow(p1000mb * 0.00001f / patm, rovcp);
    prcpl = prcpms;
    if (snhei == 0.f) {
        tsnav = soilt - 273.15f;
        emiss = 0.98f;
        znt = 0.011f;
        alb = 0.55f;
    }
}
"""

#: The conductivity and the pace of melting of the two snow forms (ruc_snow_hrrr). Where the pinned form covers all of the
#: ground it holds the skin at freezing, so all of the heat melts.
_CONDUCTIVITY = {
    "hrrr": "0.265f",
    "ruclsm": "(newsnow <= 0.f && snhei > 1.f && rhosn > 250.f) ? 4.431718e-7f * RUC_HEAT_SNOW * rhosn\n"
              "        : (rhosn < 156.f || (newsnow > 0.f && rhonewsn < 156.f)) ? 0.023f + 0.234f * rhosn * 1.e-3f\n"
              "        : 0.138f - 1.01f * rhosn * 1.e-3f + 3.233f * rhosn * rhosn * 1.e-6f",
}
_PACE = {
    "hrrr": "5.6e-8f * meltfactor",
    "ruclsm": "(snowfrac < 1.f && soilt < 283.f && (rhosn < 350.f || (newsnow > 0.f && rhonewsn < 450.f)))\n"
              "        ? delt / 60.f * 5.6e-8f * meltfactor : -1.f",
}
#: Whether part of the melt stays in the pack.
_STAYS = {"hrrr": "snhei > 0.01f", "ruclsm": "snhei > 0.01f && rhosn < 350.f"}
_SOIL = "RucHeatSoil{rhocs, cp, cvw, dqm, qmin, psis, bclh}"
_AIR = "RucHeatAir{conflx, rainf * cvw * prcpms, patm, tabs, qvatm, emiss, rnet, qkms, tkms, rho, cp, stbolt}"
_LEAVES = "qkms * rho * vegfrac * (wetcan + transum * drycan / zshalf(nroot + 1))"
_GROUND = f"""    if (!ruc_heat_bare({_AIR}, {_SOIL}, nzs, delt,
        qkms * rho * (1.f - vegfrac) * soilres, {_LEAVES}, mavail, 1.f, xlv,
        tbq, zsmain, thdif, cap, soilmois, soiliqw, soilice, tso, keepfr, soilt, qvg, qsg, qcg, s, x)) {{ atomicOr(arena.error, 1); return; }}
"""
_SNOW = f"""    {{
    // Of what melts at the top RUC keeps a share as wet snow; heat is taken for the water that leaves
    const RucHeatSnow pack{{fresh, snow_cover, snowfrac, deltsn, snth, @CONDUCTIVITY@,
        @PACE@,
        @STAYS@ ? ruc_heat_least(.18f, ruc_heat_most(.08f, snwe / .10f * .13f)) : 0.f}};
    if (!ruc_heat_covered({_AIR}, {_SOIL}, pack, nzs, delt,
        qkms * rho * (1.f - vegfrac), {_LEAVES}, 1.f - vegfrac, xlvm,
        tbq, zsmain, thdif, cap, soilmois, soiliqw, soilice, tso, keepfr, soilt, soilt1, tsnav, qvg, snwe, snhei, rhosn, rsm, beta, smelt,
        snoh, snflx, x, ilnb)) {{ atomicOr(arena.error, 1); return; }}
    qsg = qvg;
    qcg = 0.f;
    snweprint = snwe;
    snheiprint = snhei;
    }}
"""
_SETTLE = f"    ruc_heat_settle({_SOIL}, nzs, soilmois, soiliqw, soilice, smfrkeep, tso, keepfr);\n"
_BLEND = (f"    ruc_heat_blend({_SOIL.replace('cvw', 'cw')}, snowfrac, nzs, soilm1ds, soilices, ts1ds, keepfrs, soilm1d, soilice, ts1d, keepfr, soiliqw,\n"
          "        smfrkeep);\n")
_START = "const float snow_before = snwe;                         // m of water, before this step's snowfall\n"
#: By function: the pinned source's first and last line of a stretch, and the text in its place.
_STRETCHES = {
    "land_ruc_land": (
        ("1132", "1132", "    if (xice(i, j) < xice_threshold && k < nzs)\n"
         "        ruc_heat_words(RucHeatSoil{rhocs, cp, cw, dqm, qmin, psis, bclh}, soilmois(i, k, j), sh2o(i, k, j), .9f * soilice(k), tso1d(k), keepfr(k));\n"
         "    tso(i, k, j) = tso1d(k);\n"),),
    "land_sfctmp": (
        ("1509", "1509", "    newsn = 0.f;\n    " + _START),
        ("1907", "1918", _BLEND)),
    "land_soil": (
        ("2287", "2288", ""),                                 # the ice of the state stands
        ("2312", "2333", ""), ("2351", "2357", ""), ("2368", "2374", ""),
        ("2485", "2485", _GROUND),
        ("2529", "2548", ""), ("2575", "2583", _SETTLE), ("2658", "2658", "")),
    "land_snowsoil": (
        ("2979", "2979", ""), ("3011", "3033", ""), ("3051", "3057", ""), ("3068", "3074", ""), ("3118", "3122", ""),
        ("3152", "3152", _SNOW),
        ("3201", "3220", ""),
        ("3249", "3249", "    smelt = __fmul_rn(smelt, snow_cover);\n    snom = __fadd_rn(snom, __fmul_rn(__fmul_rn(smelt, delt), 1.e3f));\n"),
        ("3260", "3268", _SETTLE)),
    "land_soilprop": (("5104", "5104", ""),),                 # the latent heat is the level's
    "ice_icetmp": (("967", "967", "    newsn = 0.f;\n    " + _START),),
}
#: RUC's cover is what the sky sees: 32 kg/m2 of snow for all of it, however deep they lie. The rest of a cell is not all open
#: ground: 22 kg/m2 of new snow lie 33 cm deep, and what shows above them is plants. The ground's own cover goes by the depth
#: and RUC's own density: tanh(h / (2.5 z0 (rho / rho_new)^m)), Niu and Yang 2007 (J. Geophys. Res. 112, D21101), with
#: z0 = 0.01 m, rho_new = 100 kg/m3 and m = 1 as in CLM 4.0; 1 / (2.5 * 0.01 / 100) = 4000.
_COVER = """const float seen = snowfrac;                            // the share of the cell where the sky sees snow
    if (snow_mosaic == 1.f) {
        snowfrac = ruc_heat_most(seen, sfire_tanhf(__fdiv_rn(4000.f * snhei, rhosn)));       // the share of the ground under it
        if (snowfrac >= .75f) { snow_mosaic = 0.f; snowfrac = seen; }
    }
    const float shows = snow_mosaic == 1.f ? __fdiv_rn(seen, snowfrac) : 1.f;
    if ((snow_mosaic == 1.f)) {"""
_LOWERED = ("__fsub_rn(tabs, soilt)", "__fsub_rn(ruc_heat_lowered(tabs, conflx, cp), soilt)")
#: By function: a line, the text there and the text in its place.
_EDITS = {
    "land_ruc_land": (
        ("942", "lmavail(i, j) = ", "if (ktau == 1 && !restart && !cycling && xice(i, j) < xice_threshold)\n"
         "        ruc_heat_begin(RucHeatSoil{rhocs, cp, cw, dqm, qmin, psis, bclh}, nzs, soilm1d, soiliqw, soilice, smfrkeep, tso1d, keepfr);\n"
         "    lmavail(i, j) = "),),
    "land_sfctmp": (
        # Rain that drips from leaves onto snow reaches the ground as rain
        ("1642", "(snow_mosaic == 1.f)", "true"),
        ("1870", "infiltr, ", "infiltr, ruc_heat_most(__fsub_rn(snwe, snow_before), 0.f), "),
        # The ground has its own cover, and the two parts of a cell are the ground under snow and the open ground
        ("1746", "if ((snow_mosaic == 1.f)) {", _COVER),
        ("1747", "albsn = alb_snow;", "albsn = alb_snow_free + (alb_snow - alb_snow_free) * shows;"),
        ("1756", "emiss = emissn;", "emiss = emiss_snowfree + (emissn - emiss_snowfree) * shows;"),
        ("1866", "snfr = 1.f;", "snfr = shows;"),
        ("1940", "snowfrac)", "seen)"),
        ("1958", "if ((snhei == 0.f)) {", "snowfrac = seen;\n    if ((snhei == 0.f)) {")),
    "land_soil": (("2590", *_LOWERED), ("2591", *_LOWERED)),
    "land_snowsoil": (
        ("3274", *_LOWERED), ("3279", *_LOWERED),
        ("3226", "(snow_cover > 0.f) ? __fdiv_rn(smelt, snow_cover) : smelt", "smelt"),
        ("3345", "snoh), x);", "snoh), x);\n    snoh = __fmul_rn(snoh, snow_cover);\n    snflx = __fmul_rn(snflx, snow_cover);")),
    "ice_icetmp": (
        ("1202", "prcpl, fltot);", "prcpl, fltot, ruc_heat_most(__fsub_rn(snwe, snow_before), 0.f), (snow_mosaic == 1.f) ? snowfrac : 1.f);"),
        ("1254", "runoff1 = ", "smelt = __fmul_rn(smelt, snowfrac);\n    runoff1 = ")),
}


def form(named=None, numerics="fast", water=None) -> str:
    """The heat form: the caller's word, then the environment's, then the pinned source's."""
    word = named or os.environ.get(FORM_ENV) or "ruclsm"
    if word not in FORMS:
        raise ValueError(f"{FORM_ENV} {word!r} is not one of {', '.join(FORMS)}")
    return word


def _function(source: str, name: str) -> tuple[int, int, str]:
    """Where a function's body begins and ends, and its parameters."""
    begin = re.search(rf"^RUCDEV void {name}\(([^\n]*)\) \{{$", source, re.M)
    if begin is None:
        raise ValueError(f"RUC heat source changed: {name} is not where it was")
    return begin.end(), source.index("\n}\n", begin.end()), begin.group(1)


def _line(body: str, name: str, line: str) -> tuple[int, int]:
    """Where the statement of the pinned source's line begins and ends."""
    marks = list(re.finditer(rf"// L{line}\b[^\n]*\n", body))
    if len(marks) != 1:
        raise ValueError(f"RUC heat source changed: line {line} of {name} found {len(marks)} times")
    before = [mark.end() for mark in re.finditer(r"// L\d+[^\n]*\n", body[:marks[0].start()])]
    return (before[-1] if before else 0), marks[0].end()


def apply(source: str) -> str:
    """The RUC source, with either snow form, with its heat closed. Its water must be closed already (ruc_water)."""
    if "float  snow_cover) {" not in source:
        raise ValueError(f"{FORM_ENV}=whole needs {ruc_water.FORM_ENV}=whole: a pack pays for the water it loses")
    snow = "hrrr" if "the HRRR branch's snow" in source else "ruclsm"
    source, count = re.subn(r"^(RUCDEV void land_snowsoil\([^\n]*), float  snow_cover\)( \{|;)$",
                            r"\1, float  fresh, float  snow_cover)\2", source, flags=re.M)
    if count != 2:
        raise ValueError(f"RUC heat source changed: land_snowsoil is declared or defined {count} times")
    for name in dict.fromkeys((*_STRETCHES, *_EDITS)):
        begin, end, _ = _function(source, name)
        body = source[begin:end + 1]
        for line, before, after in _EDITS.get(name, ()):
            start, stop = _line(body, name, line)
            text = body[start:stop]
            if text.count(before) != 1:
                raise ValueError(f"RUC heat source changed: {before!r} in line {line} of {name} found {text.count(before)} times")
            body = body[:start] + text.replace(before, after) + body[stop:]
        for first, last, text in reversed(_STRETCHES.get(name, ())):      # from the end: a line is found by the mark before it
            start, stop = _line(body, name, first)[0], _line(body, name, last)[1]
            body = body[:start] + text + body[stop:]
        if name == "land_sfctmp" and snow == "hrrr":          # each routine has weighed its own by the cover
            for text in ("snoh = __fmul_rn(snoh, snowfrac);", "snflx = __fmul_rn(snflx, snowfrac);"):
                if body.count(text) != 1:
                    raise ValueError(f"RUC heat source changed: {text!r} is not where it was")
                body = body.replace(text, "")
        source = source[:begin] + body + source[end + 1:]
    source = source.replace("@CONDUCTIVITY@", _CONDUCTIVITY[snow]).replace("@PACE@", _PACE[snow]).replace("@STAYS@", _STAYS[snow])
    ice = _ICE
    for name, mark in (("ice_sice", "@SICE@"), ("ice_snowseaice", "@SNOWSEAICE@")):
        ice = ice.replace(mark, _function(source, name)[2])
    for name in ("land_soiltemp", "land_snowtemp", "ice_sice", "ice_snowseaice"):       # their work is the new functions'
        begin, end, _ = _function(source, name)
        source = source[:source.rindex("\n", 0, begin - 2) + 1] + source[end + 3:]
        source = re.sub(rf"^RUCDEV void {name}\([^\n]*\);\n", "", source, flags=re.M)
    first = re.search(r"^RUCDEV void land_ruc_land\([^\n]*\);$", source, re.M)
    if first is None:
        raise ValueError("RUC heat source changed: land_ruc_land is not declared")
    # The step stands before the declarations that the pinned routines call one another by; the ice routines keep theirs.
    return source[:first.start()] + _WORDS.lstrip("\n") + CORE.lstrip("\n") + ice.lstrip("\n") + source[first.start():]
