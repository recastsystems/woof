// SPDX-License-Identifier: Apache-2.0
// What the sum of the rates does to the density of graupel: sum_tendencies of kernels/tempo325, compiled for the
// processor.  tests/test_tempo_graupel_volume.py builds and runs it; by hand:
//
//   g++ -std=c++17 -O1 -w -DHDR_COMMON='"DIR/tempo_common.cuh"' -DHDR_COLUMN='"DIR/tempo_column.cuh"'
//       graupel_volume_check.cpp -o check          (DIR: gpuwm/core/kernels/tempo325)
//   ./check FLAG                                   (FLAG: rain_snow_closed_flag, 0 upstream, 1 closed)
//
// Printed, one line a case: the density (kg/m3) graupel should have after the step and the one it gets.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include HDR_COMMON
#include HDR_COLUMN

static const double DENS[9] = {50, 100, 200, 300, 400, 500, 600, 700, 800};
static TempoTend T;

int main(int argc, char** argv) {
  static TempoBlob* L = (TempoBlob*)calloc(1, sizeof(TempoBlob));
  TempoParams P{L};
  L->eps[0] = 1e-15; L->t0[0] = 273.15; L->lsub[0] = 2.834e6; L->lvap0[0] = 2.5e6; L->lfus[0] = 2.834e6 - 2.5e6;
  L->meters3_to_liters[0] = 1000.; L->nrhg[0] = 9; L->r1[0] = 1e-12;
  for (int i = 0; i < 9; ++i) L->rho_g[i] = DENS[i];
  TempoCtx C;
  memset(&C, 0, sizeof C);
  const double dt = 20., had = 1e-3, rho[2] = {0, 0.8}, ocp[2] = {0, 1. / 1004.}, lvap[2] = {0, 2.52e6};
  C.global_dt = dt; C.global_inverse_dt = 1. / dt; C.rain_snow_closed_flag = atoi(argv[1]);
  static double t[13][128];
  // loses: a twentieth of the graupel sublimes (0), or splinters off (1), at each density class, below and above 0 C
  for (int way = 0; way < 2; ++way)
    for (int c = 1; c <= 9; ++c)
      for (int warm = 0; warm < 2; ++warm) {
        memset(&T, 0, sizeof T); memset(t, 0, sizeof t);
        const double temp[2] = {0, warm ? 276.15 : 263.15}, lost = .05 * had * rho[1] / dt;
        const int idx[2] = {0, c};
        if (way == 0) T.prg_gde[1] = -lost; else T.prg_ihm[1] = lost;
        sum_tendencies(P, C, 1, rho, temp, idx, lvap, ocp, T, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8],
                       t[9], t[10], t[11], t[12]);
        const double left = had + t[9][1] * dt, litres = had * 1000. / DENS[c - 1] + t[11][1] * dt;
        printf("loses %.10g %.10g\n", DENS[c - 1], litres > 0 ? left * 1000. / litres : 1e30);
      }
  // grows: drops freeze onto it (800 kg/m3) beside rime of 300, the drops leading; the mean by mass is the aim
  for (int i = 0; i <= 9; ++i) {
    memset(&T, 0, sizeof T); memset(t, 0, sizeof t);
    const double temp[2] = {0, 258.15}, drops = 4e-7, rime = drops * i / 10.;
    const int idx[2] = {0, 5};
    T.prg_rfz[1] = drops; T.pbg_rfz[1] = 1000. * drops / 800.;
    T.prg_gcw[1] = rime; T.pbg_gcw[1] = 1000. * rime / 300.;
    sum_tendencies(P, C, 1, rho, temp, idx, lvap, ocp, T, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9],
                   t[10], t[11], t[12]);
    printf("grows %.10g %.10g\n", (800. * drops + 300. * rime) / (drops + rime), t[9][1] * 1000. / t[11][1]);
  }
  return 0;
}
