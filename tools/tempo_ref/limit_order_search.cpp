// SPDX-License-Identifier: Apache-2.0
// Built mixes through TEMPO's own limiter: check_over_depletion and sum_tendencies of one kernel generation, compiled
// for the processor.  tests/test_tempo_limit_order.py builds and runs it; by hand:
//
//   g++ -std=c++17 -O1 -w -DHAIL=1 -DHDR_COMMON='"DIR/tempo_common.cuh"' -DHDR_COLUMN='"DIR/tempo_column.cuh"'
//       limit_order_search.cpp -o search          (DIR: gpuwm/core/kernels/tempo325; HAIL=0 for kernels/tempo)
//   ./search LEVELS SEED warm|cold|both FLAG      (FLAG: rain_snow_closed_flag, 0 upstream, 1 closed)
//   ./search cases 0 both FLAG                    (the two smallest mixes that broke the old order)
//
// A level holds any set of vapour, cloud, ice, rain, snow, graupel and hail, and every rate the process functions can
// leave (tempo_processes.cuh), each a share of what its giver holds, for a step of 20 to 600 s.  Printed: the levels a
// species leaves below zero (the floors behind the limiter turn that into water made from nothing), the worst of them,
// the water and heat the processes themselves do not balance, and the numbers and volumes out of step with their mass.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include HDR_COMMON
#include HDR_COLUMN

static const int NZ = 100;
static const double STEPS[8] = {20, 40, 60, 90, 120, 300, 360, 600};
static const double DENS[9] = {50, 100, 200, 300, 400, 500, 600, 700, 800};  // graupel's density classes
static const char* NAMES[7] = {"vapour", "cloud", "ice", "rain", "snow", "graupel", "hail"};

static std::mt19937_64 GEN;
static double U(double a, double b) { return a + (b - a) * std::uniform_real_distribution<double>(0, 1)(GEN); }
static double PZERO = .25, PFULL = .25;
// a share of ``top``: nothing, all of it, or anything between
static double share(double top) {
  double u = U(0, 1);
  if (u < PZERO) return 0.0;
  if (u < PZERO + (1 - PZERO) * PFULL) return top;
  return top * pow(10., U(-2, 0));
}
static double mass(double pnone) { return U(0, 1) < pnone ? 1e-12 : pow(10., U(-8, -1.9)); }

static TempoTend T, T0;
static double rho[128], temp[128], qvsi[128], qv[128], rc[128], ri[128], rr[128], rs[128], rg[128], rh[128];
static double lvap[128], ocp[128];
static int idx[128];
static bool lc[128], li[128], lr[128], ls[128], lg[128], lh[128];

static void present(int k) {
  lc[k] = rc[k] > 1e-12; li[k] = ri[k] > 1e-12; lr[k] = rr[k] > 1e-12;
  ls[k] = rs[k] > 1e-12; lg[k] = rg[k] > 1e-12; lh[k] = rh[k] > 1e-12;
}

static void level(int k, bool warm, double dt) {
  const double o = 1. / dt, big = 3.0;  // big: the collections that are not capped at what the giver holds
  const double q3 = U(0, 3);
  PZERO = q3 < 1 ? .15 : (q3 < 2 ? .5 : .8);
  PFULL = U(.1, .8);
  temp[k] = warm ? (U(0, 1) < .1 ? 273.15 : 273.15 + U(0, 8)) : 273.15 - U(1e-6, 60);
  rho[k] = U(.3, 1.2);
  idx[k] = 1 + (int)U(0, 8.999);
  rc[k] = mass(.3); ri[k] = warm ? mass(.95) : mass(.3); rr[k] = mass(.2); rs[k] = mass(.2); rg[k] = mass(.2);
  rh[k] = HAIL ? mass(.5) : 1e-12;
  present(k);
  qvsi[k] = pow(10., U(-4, -2.2));
  qv[k] = qvsi[k] * U(.2, 1.3);
  const double room = (qv[k] - qvsi[k]) * rho[k] * o * .999;
  if (lc[k]) {  // cloud water gives
    const double b = rc[k] * o;
    T.prr_wau[k] = share(b); T.pnr_wau[k] = T.prr_wau[k] / 6e-11; T.pnc_wau[k] = T.prr_wau[k] / 1e-12;
    if (!warm) { T.pri_wfz[k] = share(b); T.pni_wfz[k] = T.pri_wfz[k] / 2e-12; }
    if (lr[k]) { T.prr_rcw[k] = share(b); T.pnc_rcw[k] = T.prr_rcw[k] / 1e-12; }
    if (ls[k]) {
      T.prs_scw[k] = share(b); T.pnc_scw[k] = T.prs_scw[k] / 1e-12;
      if (!warm && U(0, 1) < .5) {
        const double f = U(0, .95);
        T.prg_scw[k] = f * T.prs_scw[k]; T.png_scw[k] = T.prg_scw[k] / 1e-8; T.pbg_scw[k] = 1000 * T.prg_scw[k] / 200.;
        T.prs_scw[k] *= 1 - f;
      }
    }
    if (lg[k]) {
      T.prg_gcw[k] = share(b * big); T.pnc_gcw[k] = T.prg_gcw[k] / 1e-12;
      if (!warm) T.pbg_gcw[k] = 1000 * T.prg_gcw[k] / 300.;
      const double d = T.prs_scw[k] + T.prg_gcw[k];
      if (!warm && d > 0 && U(0, 1) < .5) {  // rime splinters
        const double many = U(0, 1) < .2 ? 1e3 : 1.;
        T.pni_ihm[k] = many * 3.5e8 * U(0, 1) * T.prg_gcw[k];
        T.pri_ihm[k] = 1e-12 * T.pni_ihm[k];
        T.prs_ihm[k] = T.prs_scw[k] / d * T.pri_ihm[k];
        T.prg_ihm[k] = T.prg_gcw[k] / d * T.pri_ihm[k];
      }
    }
#if HAIL
    if (lh[k]) { T.prh_hcw[k] = share(b * big); T.pnc_hcw[k] = T.prh_hcw[k] / 1e-12; }
#endif
  }
  if (lr[k] && ls[k]) {
    if (!warm) {  // three parts: a of the rain is taken, sh of it by the snow, and b of the snow turns to graupel
      const double a = share(rr[k] * o * big), sh = U(0, 1), b = share(rs[k] * o * big);
      const double prr = -a, prs = a * sh - b, prg = a * (1 - sh) + b;
      double s = tempo_cap_scale(1., prr, -rr[k] * o);
      s = tempo_cap_scale(s, prs, -rs[k] * o);
      s = tempo_cap_scale(s, -prg, -(rr[k] + rs[k]) * o);
      T.prr_rcs[k] = prr * s; T.prs_rcs[k] = prs * s; T.prg_rcs[k] = prg * s;
      T.pnr_rcs[k] = a * s / 1e-7; T.png_rcs[k] = a * (1 - sh) * s / 1e-7; T.pbg_rcs[k] = 1000 * T.prg_rcs[k] / 800.;
    } else {
      T.prs_rcs[k] = U(0, 1) < .6 ? share(rr[k] * o * big) : -share(rs[k] * o);
      T.prr_rcs[k] = -T.prs_rcs[k];
    }
  }
  if (lr[k] && lg[k]) {
    if (!warm) {
      T.prg_rcg[k] = share(rr[k] * o); T.prr_rcg[k] = -T.prg_rcg[k];
      T.pnr_rcg[k] = T.prg_rcg[k] / 1e-7; T.pbg_rcg[k] = 1000 * T.prg_rcg[k] / 800.;
    } else {
      T.prr_rcg[k] = share(rg[k] * o); T.prg_rcg[k] = -T.prr_rcg[k];
      T.png_rcg[k] = T.prr_rcg[k] / 1e-7; T.pnr_rcg[k] = -T.prr_rcg[k] / 1e-6;
      T.pbg_rcg[k] = 1000 * T.prg_rcg[k] / DENS[idx[k] - 1];
    }
  }
#if HAIL
  if (lr[k] && lh[k] && !warm) {
    T.prh_rch[k] = share(rr[k] * o); T.prr_rch[k] = -T.prh_rch[k]; T.pnr_rch[k] = T.prh_rch[k] / 1e-7;
  }
#endif
  if (!warm) {
    if (lr[k]) {
      T.prg_rfz[k] = share(rr[k] * o); T.pnr_rfz[k] = T.png_rfz[k] = T.prg_rfz[k] / 1e-7;
      T.pbg_rfz[k] = 1000 * T.prg_rfz[k] / 800.;
      T.pri_rfz[k] = share(rr[k] * o); T.pni_rfz[k] = T.pri_rfz[k] / 1e-9;
    }
    if (room > 0) {
      T.pri_inu[k] = share(room); T.pni_inu[k] = T.pri_inu[k] / 1e-12;
      T.pri_iha[k] = share(room); T.pni_iha[k] = T.pri_iha[k] / 1e-13;
      if (li[k]) { const double d = share(room), f = U(0, 1); T.pri_ide[k] = d * f; T.prs_ide[k] = d * (1 - f); }
      if (ls[k]) T.prs_sde[k] = share(room);
    } else {
      if (li[k]) { T.pri_ide[k] = -std::min(share(-room), ri[k] * o); T.pni_ide[k] = T.pri_ide[k] / 1e-10; }
      if (ls[k]) T.prs_sde[k] = -std::min(share(-room), rs[k] * o);
      if (lg[k]) { T.prg_gde[k] = -std::min(share(-room), rg[k] * o); T.png_gde[k] = T.prg_gde[k] / 1e-7; }
#if HAIL
      if (lh[k]) T.prh_hde[k] = -std::min(share(-room), rh[k] * o);
#endif
    }
    if (li[k]) {
      T.prs_iau[k] = .99 * share(ri[k] * o); T.pni_iau[k] = T.prs_iau[k] / 1e-10;
      if (ls[k]) { T.prs_sci[k] = share(ri[k] * o * big); T.pni_sci[k] = T.prs_sci[k] / 1e-10; }
      if (lr[k]) {
        T.pri_rci[k] = share(ri[k] * o * big); T.pni_rci[k] = T.pri_rci[k] / 1e-10;
        T.prr_rci[k] = share(rr[k] * o); T.pnr_rci[k] = T.png_rci[k] = T.prr_rci[k] / 1e-7;
        T.prg_rci[k] = T.pri_rci[k] + T.prr_rci[k]; T.pbg_rci[k] = 1000 * T.prg_rci[k] / 800.;
      }
    }
  } else if (temp[k] > 273.15) {
    if (ls[k]) {
      if (U(0, 1) < .6) { T.prr_sml[k] = share(rs[k] * o); T.pnr_sml[k] = T.prr_sml[k] / 1e-8; }
      else if (room < 0) T.prs_sde[k] = -share(rs[k] * o);
    }
    if (lg[k]) {
      if (U(0, 1) < .6) {
        T.prr_gml[k] = share(rg[k] * o); T.pnr_gml[k] = T.prr_gml[k] / 1e-7; T.pbg_gml[k] = 1000 * T.prr_gml[k] / 400.;
      } else if (room < 0) { T.prg_gde[k] = -share(rg[k] * o); T.png_gde[k] = T.prg_gde[k] / 1e-7; }
    }
#if HAIL
    if (lh[k] && U(0, 1) < .6) { T.prr_hml[k] = share(rh[k] * o); T.pnr_hml[k] = T.prr_hml[k] / 1e-6; }
#endif
    if (dt > 120.) { T.prr_rcw[k] += T.prs_scw[k] + T.prg_gcw[k]; T.prs_scw[k] = 0; T.prg_gcw[k] = 0; }
  }
}

// The two smallest mixes.  Odd levels, 1 C: rain holds 1 g/m3, gives 2 to the snow it freezes on and counts 1 of graupel
// it sweeps up and melts; graupel holds 1, sublimes 1 as well, and is cut by half.  Even levels, -5 C: rain is asked for
// twice what it holds, so half of what it gives graupel falls away, while graupel sublimes and splinters all it holds
// and the whole of that gain.
static void smallest(int k, double dt) {
  const double o = 1. / dt;
  rho[k] = 1.; idx[k] = 5; qvsi[k] = 9e-3; qv[k] = 2e-3;
  rc[k] = ri[k] = rh[k] = 1e-12;
  if (k % 2) {
    temp[k] = 274.15; rr[k] = 1e-3; rs[k] = 5e-3; rg[k] = 1e-3;
    T.prs_rcs[k] = 2e-3 * o; T.prr_rcs[k] = -T.prs_rcs[k];
    T.prr_rcg[k] = 1e-3 * o; T.prg_rcg[k] = -T.prr_rcg[k];
    T.png_rcg[k] = T.prr_rcg[k] / 1e-7; T.pnr_rcg[k] = -T.prr_rcg[k] / 1e-6;
    T.pbg_rcg[k] = 1000 * T.prg_rcg[k] / DENS[idx[k] - 1];
    T.prg_gde[k] = -1e-3 * o; T.png_gde[k] = T.prg_gde[k] / 1e-7;
  } else {
    temp[k] = 268.15; rr[k] = 1e-4; rs[k] = 1e-12; rg[k] = 1e-4;
    T.prg_rcg[k] = 1e-4 * o; T.prr_rcg[k] = -T.prg_rcg[k];
    T.pnr_rcg[k] = T.prg_rcg[k] / 1e-7; T.pbg_rcg[k] = 1000 * T.prg_rcg[k] / 800.;
    T.pri_rfz[k] = 1e-4 * o; T.pni_rfz[k] = T.pri_rfz[k] / 1e-9;
    T.prg_gde[k] = -1e-4 * o; T.png_gde[k] = T.prg_gde[k] / 1e-7;
    T.prg_ihm[k] = 1e-4 * o; T.pri_ihm[k] = T.prg_ihm[k]; T.pni_ihm[k] = T.pri_ihm[k] / 1e-12;
  }
  present(k);
}

int main(int argc, char** argv) {
  if (argc < 5) return 2;
  const bool cases = !strcmp(argv[1], "cases");
  const long levels = cases ? NZ : atol(argv[1]);
  GEN.seed(atoi(argv[2]));
  const char* regime = argv[3];
  const int flag = atoi(argv[4]);
  static TempoBlob* L = (TempoBlob*)calloc(1, sizeof(TempoBlob));
  TempoParams P{L};
  L->eps[0] = 1e-15; L->t0[0] = 273.15; L->lsub[0] = 2.834e6; L->lvap0[0] = 2.5e6; L->lfus[0] = 2.834e6 - 2.5e6;
  L->meters3_to_liters[0] = 1000.; L->nrhg[0] = 9; L->rho_i[0] = 890.; L->xm0i[0] = 1e-12; L->r1[0] = 1e-12;
  for (int i = 0; i < 9; ++i) L->rho_g[i] = DENS[i];
  static double tt[128], tv[128], tc[128], nc[128], tii[128], ni[128], ts[128], tr[128], nr[128], tg[128], ng[128],
      tb[128], th[128];
  long n = 0, below = 0, big = 0, bad[7] = {0}, off = 0;
  double worst = 0, water = 0, heat = 0, step = 0;
  for (long done = 0; done < levels; done += NZ) {
    TempoCtx C;
    memset(&C, 0, sizeof C);
    const double dt = cases ? 300. : STEPS[(int)U(0, 7.999)];
    C.global_dt = dt; C.global_inverse_dt = 1. / dt; C.rain_snow_closed_flag = flag;
    memset(&T, 0, sizeof T);
    for (int k = 1; k <= NZ; ++k) {
      if (cases) smallest(k, dt);
      else level(k, !strcmp(regime, "warm") || (!strcmp(regime, "both") && U(0, 1) < .5), dt);
      lvap[k] = 2.5e6 - 2112. * (temp[k] - 273.15); ocp[k] = 1. / 1004.;
    }
    T0 = T;
    for (double* v : {tt, tv, tc, nc, tii, ni, ts, tr, nr, tg, ng, tb, th}) memset(v, 0, sizeof tt);
#if HAIL
    check_over_depletion(P, C, NZ, rho, temp, qvsi, qv, lc, rc, li, ri, lr, rr, ls, rs, lg, rg, lh, rh, T);
    sum_tendencies(P, C, NZ, rho, temp, idx, lvap, ocp, T, tt, tv, tc, nc, tii, ni, ts, tr, nr, tg, ng, tb, th);
#else
    check_over_depletion(P, C, NZ, rho, temp, qvsi, qv, lc, rc, li, ri, lr, rr, ls, rs, lg, rg, T);
    sum_tendencies(P, NZ, rho, temp, idx, lvap, ocp, T, tt, tv, tc, nc, tii, ni, ts, tr, nr, tg, ng, tb);
#endif
    if (flag) collected_cloud_fusion_heat(P, NZ, rho, temp, ocp, T, tt);
    for (int k = 1; k <= NZ; ++k, ++n) {
      const double had[7] = {qv[k] * rho[k], rc[k], ri[k], rr[k], rs[k], rg[k], rh[k]};
      const double rate[7] = {tv[k], tc[k], tii[k], tr[k], ts[k], tg[k], th[k]};
      double made = 0, sum = 0;
      for (int i = 0; i < 7; ++i) {
        const double left = had[i] + rate[i] * rho[k] * dt;
        sum += rate[i] * dt;
        if (left < 0) { made -= left / rho[k]; if (-left / rho[k] > 1e-14) ++bad[i]; }
      }
      if (made > 1e-14) ++below;
      if (made > 1e-6) ++big;
      if (made > worst) { worst = made; step = dt; }
      water = std::max(water, fabs(sum));
      const double lf = temp[k] < 273.15 ? 2.834e6 - lvap[k] : 2.834e6 - 2.5e6;
      heat = std::max(heat, fabs((tt[k] - ocp[k] * (2.834e6 * (-tv[k]) + lf * (-(tc[k] + tr[k])))) * dt));
      auto pair = [&](const double* m0, const double* m1, const double* c0, const double* c1) {
        if (m0[k] != 0 && c0[k] != 0 && fabs(m1[k] / m0[k] - c1[k] / c0[k]) > 1e-9) ++off;
      };
#define WITH(m, c) pair(T0.m, T.m, T0.c, T.c);
      WITH(prr_wau, pnr_wau) WITH(prg_scw, png_scw) WITH(prg_scw, pbg_scw) WITH(prg_gcw, pbg_gcw)
      WITH(pri_rci, pni_rci) WITH(prr_rci, pnr_rci) WITH(prg_rci, png_rci) WITH(prg_rfz, pnr_rfz)
      WITH(prg_rfz, png_rfz) WITH(prg_rfz, pbg_rfz) WITH(pri_rfz, pni_rfz) WITH(prr_rcs, pnr_rcs)
      WITH(prg_rcs, png_rcs) WITH(prg_rcs, pbg_rcs) WITH(prr_rcg, pnr_rcg) WITH(prg_rcg, png_rcg)
      WITH(prg_rcg, pbg_rcg) WITH(prr_sml, pnr_sml) WITH(prr_gml, pnr_gml) WITH(prr_gml, pbg_gml)
      WITH(prg_gde, png_gde) WITH(pri_ihm, pni_ihm)
#if HAIL
      WITH(prr_rch, pnr_rch) WITH(prr_hml, pnr_hml)
#endif
    }
  }
  printf("levels %ld\nbelow_zero %ld\nover_1mg %ld\nworst %.4g\nworst_step %.0f\nwater %.3g\nheat %.3g\nnumbers_off %ld\n", n,
         below, big, worst, step, water, heat, off);
  for (int i = 0; i < 7; ++i) printf("%s %ld\n", NAMES[i], bad[i]);
}
