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
