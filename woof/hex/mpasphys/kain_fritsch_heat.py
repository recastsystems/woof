# SPDX-License-Identifier: Apache-2.0
"""KF2: a Kain-Fritsch column keeps its heat.

With L(T) and cp(1 + 0.887 q), the constants of the scheme and of the microphysics that takes its water over, a column that gives
its rain away as liquid must satisfy

    sum_k M_k [ cp_k dT_k + Lv(T_k) dqv_k - (Ls(T_k) - Lv(T_k)) (dqi_k + dqs_k) ] = 0.

Kain-Fritsch checks its water this way (module_cu_kfeta.F:2194-2232) and never its heat.  Two statements of its downdraft break it:

* the cooling by melting snow is taken from the downdraft's air as if its mass flux were the updraft's at cloud base
  (DTMELT = RLF*PPTMLT/(CP*UMF(KLCL)), F:1437-1441), and the downdraft is then scaled to about a third of that, so two thirds of
  the heat of melting are never taken (12.6 W/m2 made on raining columns);
* the downdraft's air is mixed and moistened at constant equivalent potential temperature, which is not the moist enthalpy
  (17.3 W/m2 lost).

The remainder is counted at the end and given to the air the downdraft leaves behind, wherever the scheme's own upstream transport
(its loop for cloud water, module_cu_kfeta.F:2015-2059) has carried that air by then: the followed air changes its potential temperature by one
amount.  A column without a downdraft gives it to the cloud's outflow.  Winds, water, rain and the life time of the cloud are not
touched.

THE BREAKAGE THIS PREVENTS: on 2,672 raining columns of a real 120 km globe the scheme lost 4.7 W/m2 of 937 on average, 29 W/m2
and more in one column of twenty, 207 W/m2 at worst: the air under a storm's downdraft ends up too cold."""
from __future__ import annotations

FINDING = "KF2"
_AT = "    pratec(i, j) = __fdiv_rn(__fmul_rn(pptflx, __fsub_rn(1.f, fbfrc)), dxsq); // L2320\n"
_CLOSED = """    { // KF2 (hexcore.mpasphys.kain_fritsch_heat): what the column's heat is over goes out of the air the downdraft left
    float over = 0.f, room = 0.f; bool down = false;
    for (k = 1; k <= kx; k += 1) {
    rl = xlv0 - xlv1 * t0(k);
    const float frozen = f_qi ? dqidt(k) + dqsdt(k) : ((!warm_rain && k > ml) ? dqcdt(k) + dqrdt(k) : 0.f);
    over += ems(k) * (cp * (1.f + 0.887f * q0(k)) * dtdt(k) + rl * dqdt(k) - ((xls0 - xls1 * t0(k)) - rl) * frozen);
    if (k <= ltop && ddr(k) > 0.f) down = true;    // above the cloud the scheme never writes ddr: an earlier column's lies there
    }
    // qlfxin: kilograms of that air per kilogram of layer; its last use as a flux of cloud water lies behind
    for (k = 1; k <= ltop; k += 1) qlfxin(k) = 0.f;
    for (int step = 1; step <= nstep; ++step) {
    float below = 0.f;
    for (k = 1; k <= ltop; k += 1) {
    const float face = k < ltop ? fxm(k + 1) : 0.f;
    const float above = k < ltop ? -face * (face <= 0.f ? qlfxin(k) : qlfxin(k + 1)) : 0.f;
    qlfxin(k) = qlfxin(k) + (below - above + kf_max<float>(down ? ddr(k) : udr(k), 0.f)) * dtime * emsd(k);
    below = above;
    }
    }
    for (k = 1; k <= ltop; k += 1) room += ems(k) * cp * (1.f + 0.887f * q0(k)) * qlfxin(k) / exn(k);
    if (room > 0.f)
    for (k = 1; k <= ltop; k += 1) dtdt(k) -= over * qlfxin(k) / (exn(k) * room);
    }
"""


def corrected(source: str) -> str:
    """The scheme's CUDA text with the column's heat closed before its rates are published."""
    if source.count(_AT) != 1:
        raise RuntimeError("kain_fritsch_v842: the end of the scheme's column is not where KF2 expects it")
    return source.replace(_AT, _CLOSED + _AT)
