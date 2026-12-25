// SPDX-License-Identifier: Apache-2.0
// When ice starts to melt in dry air: the heat and vapour terms of TEMPO's melting balance, from thermo_vars of
// kernels/tempo325 or kernels/tempo, compiled for the processor.  tests/test_tempo_melting_balance.py builds and runs it:
//
//   g++ -std=c++17 -O1 -w -DHDR_COMMON='"DIR/tempo_common.cuh"' -DHDR_COLUMN='"DIR/tempo_column.cuh"'
//       melting_balance_check.cpp -o check         (DIR: gpuwm/core/kernels/tempo325 or .../tempo)
//   ./check FLAG                                   (FLAG: rain_snow_closed_flag, 0 upstream, 1 closed)
//
// Printed, one line a pressure: the pressure (hPa), and the vapour deficit at which ice 3 K above freezing stops
// melting, over the deficit of air whose wet bulb is 0 C.  A wet bulb of 0 C is where melting starts whatever the
// height, so the second number is one constant, the heat conductivity over the diffusivity of vapour (0.85 to 0.9).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include HDR_COMMON
#include HDR_COLUMN

int main(int argc, char** argv) {
  static TempoBlob* L = (TempoBlob*)calloc(1, sizeof(TempoBlob));
  TempoParams P{L};
  L->eps[0] = 1e-15; L->t0[0] = 273.15; L->lvap0[0] = 2.5e6; L->cp[0] = 1004.; L->rho_not[0] = 101325. / (287.05 * 298.);
  L->orv[0] = 1. / 461.5; L->roverrv[0] = 0.622; L->rdry[0] = 287.04;
  TempoCtx C;
  memset(&C, 0, sizeof C);
  C.rain_snow_closed_flag = atoi(argv[1]);
  for (double hpa : {1000., 850., 700., 550., 400.}) {
    const double temp[2] = {0, 276.15}, pres[2] = {0, hpa * 100.}, qv[2] = {0, 1e-3};
    const double rho[2] = {0, 0.622 * pres[1] / (287.04 * temp[1] * (qv[1] + 0.622))};
    double o[16][2]; bool super;
    thermo_vars(P, C, 1, qv, temp, pres, rho, o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7], o[8], o[9], o[10], o[11],
                o[12], o[13], o[14], o[15], &super);
    const double diffu = o[9][1], tcond = o[14][1], per_deficit = o[3][1] / (calc_rslf(pres[1], 273.15) - qv[1]);
    printf("%.0f %.10g\n", hpa, 3. * tcond / (2.5e6 * diffu * per_deficit) / (1004. * 3. / 2.5e6));
  }
  return 0;
}
