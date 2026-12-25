// SPDX-License-Identifier: Apache-2.0
// Does the ground get the water the column loses?  TEMPO's fall routines of one kernel generation, compiled for the
// processor, on columns that a call has warmed or cooled before anything falls.  tests/test_tempo_fall_mass.py builds
// and runs it; by hand:
//
//   g++ -std=c++17 -O1 -w -DHAIL=1 -DHDR_COMMON='"DIR/tempo_common.cuh"' -DHDR_COLUMN='"DIR/tempo_column.cuh"'
//       fall_mass_check.cpp -o fall                       (DIR: gpuwm/core/kernels/tempo325; HAIL=0 for kernels/tempo)
//   ./fall COLUMNS SEED explicit|semi FLAG [left_out]     (FLAG: rain_snow_closed_flag, 0 upstream, 1 closed;
//                                                          left_out: without fall_on_host_mass)
//
// A model layer keeps its dry mass, rho * dz of the state handed in, through the whole call.  Printed: the ground's
// water minus what the layers lost by that mass (mm: the worst column and the mean size), the precipitation, the largest
// step between a species' content and its mixing ratio times the density of the fall (rain apart: it keeps the smaller
// content of before its evaporation), the absent species moved off their floor, and the most water a layer is left short
// of (kg/kg).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include HDR_COMMON
#include HDR_COLUMN

static const int NZ = 50;
static std::mt19937_64 GEN;
static double U(double a, double b) { return a + (b - a) * std::uniform_real_distribution<double>(0, 1)(GEN); }

int main(int argc, char** argv) {
  if (argc < 5) return 2;
  const int columns = atoi(argv[1]);
  GEN.seed(atoi(argv[2]));
  const bool semi = !strcmp(argv[3], "semi");
  static TempoBlob* L = (TempoBlob*)calloc(1, sizeof(TempoBlob));
  TempoParams P{L};
  L->r1[0] = 1e-12; L->r2[0] = 1e-6; L->min_qv[0] = 1e-10; L->low_limit_mass_for_precip[0] = 1e-9;
  L->rdry[0] = 287.04; L->roverrv[0] = 0.622; L->rho_not[0] = 101325. / (287.05 * 298.);
  static TempoWork W;
  static double t1[TEMPO_NZP], qv1[TEMPO_NZP], dz[TEMPO_NZP], vt[TEMPO_NZP], ten[TEMPO_NZP], sed[TEMPO_NZP],
      mass[TEMPO_NZP], q[8][TEMPO_NZP], had[8][TEMPO_NZP];
  double worst = 0, mean = 0, fell = 0, moved = 0, shortest = 0;
  long floors = 0;
  // the model's dry air: WRF's gas constants, or the ones a GFS v17 run (flag 2) hands TEMPO
  const double gas = atoi(argv[4]) == 2 ? L->rdry[0] : 287.0, ratio = atoi(argv[4]) == 2 ? L->roverrv[0] : 287.0 / 461.6;
  auto air = [&](double p, double t, double qv) { return ratio * p / (gas * t * (qv + ratio)); };
  for (int c = 0; c < columns; ++c) {
    TempoCtx C;
    memset(&C, 0, sizeof C);
    memset(&W, 0, sizeof W);
    const double dt = c % 2 ? 300. : 20.;
    C.global_dt = dt; C.global_inverse_dt = 1. / dt; C.rain_snow_closed_flag = atoi(argv[4]);
#if HAIL
    const int ns = 6;
    double *x[] = {W.rr, W.rs, W.rg, W.ri, W.rc, W.rh}, *qten[] = {W.qrten, W.qsten, W.qgten, W.qiten, W.qcten, W.qhten};
    bool* l[] = {W.l_qr, W.l_qs, W.l_qg, W.l_qi, W.l_qc, W.l_qh};
#else
    const int ns = 5;
    double *x[] = {W.rr, W.rs, W.rg, W.ri, W.rc}, *qten[] = {W.qrten, W.qsten, W.qgten, W.qiten, W.qcten};
    bool* l[] = {W.l_qr, W.l_qs, W.l_qg, W.l_qi, W.l_qc};
#endif
    static double q1[8][TEMPO_NZP];  // the mixing ratios handed in
    const double speed[] = {7., 1.5, 8., .5, .03, 20.};
    double p = 1e5, warmth = U(-6, 6);
    for (int k = 1; k <= NZ; ++k) {
      dz[k] = 50. + 10. * k;
      t1[k] = std::max(210., 295. - 6.5e-3 * dz[k] * k * .6) + U(-1, 1);
      qv1[k] = U(.2, 1.) * .015 * exp(-k / 12.);
      p *= exp(-9.8 * dz[k] / (287. * t1[k]));
      W.pres[k] = p;
      mass[k] = air(p, t1[k], qv1[k]) * dz[k];
      W.rho[k] = air(p, t1[k] + warmth * U(0, 1), std::max(1e-10, qv1[k] + U(-2e-3, 2e-3)));  // after the processes
      W.rhof[k] = sqrt(L->rho_not[0] / W.rho[k]);
      for (int s = 0; s < ns; ++s) {
        l[s][k] = U(0, 1) < .6;
        q[s][k] = l[s][k] ? pow(10., U(-6, -2)) : 1e-12 / W.rho[k];
        q1[s][k] = l[s][k] ? q[s][k] * U(0, 2) : 0.;            // the rest came from the processes
        qten[s][k] = l[s][k] ? (q[s][k] - q1[s][k]) / dt : 0.;
        // formed with the density before the last processes: rain's evaporation cools, the others' step has either sign
        x[s][k] = had[s][k] = q[s][k] * W.rho[k] * (!l[s][k] ? 1. : s ? 1. + U(-.005, .005) : 1. - U(0, .003));
      }
#if HAIL
      W.qh1d[k] = q1[5][k];
#endif
      W.nr[k] = W.ni[k] = W.ng[k] = W.nc[k] = W.rb[k] = 1.;
    }
    if (argc < 6) fall_on_host_mass(P, C, NZ, W, t1, qv1, q1[4], q1[3], q1[1], q1[2]);
    double made = 0, ground = 0;
    for (int s = 0; s < ns; ++s) {
      for (int k = 1; k <= NZ; ++k) {
        if (l[s][k] && s) moved = std::max(moved, fabs(x[s][k] / W.rho[k] / q[s][k] - 1.));
        if (!l[s][k] && x[s][k] != had[s][k]) ++floors;
      }
      double rain = 0;
      memset(ten, 0, sizeof ten);
      vt[NZ + 1] = 0;
      for (int k = NZ; k >= 1; --k) vt[k] = l[s][k] ? speed[s] * U(.5, 1.5) : vt[k + 1];
      int steps = 1;
      for (int k = 1; k <= NZ; ++k) steps = std::max(steps, (int)(dt * vt[k] / dz[k]) + 1);
      if (semi) steps = steps / 10 + 1;
      for (int n = 0; n < steps; ++n) {
        if (semi) semilagrangian_sedimentation(P, C, NZ, W, dz, W.rho, x[s], ten, vt, steps, 1e-12, &rain);
        else sedimentation(P, C, NZ, x[s], vt, dz, W.rho, ten, 1e-12, steps, NZ - 1, &rain, sed);
      }
      for (int k = 1; k <= NZ; ++k) {
        made += ten[k] * dt * mass[k];
        shortest = std::min(shortest, q[s][k] + ten[k] * dt);
      }
      made += rain; ground += rain;
    }
    worst = std::max(worst, fabs(made)); mean += fabs(made) / columns; fell += ground / columns;
  }
  printf("worst %.4g\nmean %.4g\nprecipitation %.4g\ncontent_step %.3g\nfloors %ld\nshort %.3g\n", worst, mean, fell,
         moved, floors, shortest);
}
