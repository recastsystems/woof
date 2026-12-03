// Probe: does fdlibm's log10 construction on glibc log equal glibc's log10?  And is glibc log10
// correctly rounded (compared with a long double reference)?
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

static double fd_log10(double x) {
  const double ivln10 = 4.34294481903251816668e-01, log10_2hi = 3.01029995663611771306e-01,
               log10_2lo = 3.69423907715893078616e-13, two54 = 1.80143985094819840000e+16;
  int64_t bits; memcpy(&bits, &x, 8);
  int hx = (int)(bits >> 32); int k = 0;
  if (hx < 0x00100000) { k -= 54; x *= two54; memcpy(&bits, &x, 8); hx = (int)(bits >> 32); }
  if (hx >= 0x7ff00000) return x + x;
  k += (hx >> 20) - 1023;
  int i = (int)(((unsigned)k & 0x80000000u) >> 31);
  hx = (hx & 0x000fffff) | ((0x3ff - i) << 20);
  double y = (double)(k + i);
  int64_t nb = ((int64_t)hx << 32) | (bits & 0xffffffffLL); memcpy(&x, &nb, 8);
  double z = y * log10_2lo + ivln10 * log(x);
  return z + y * log10_2hi;
}

int main(int argc, char** argv) {
  long n = argc > 1 ? atol(argv[1]) : 10000000;
  unsigned long long s = 88172645463325252ULL;
  long mism_fd = 0, mism_cr = 0, mism_fdcr = 0;
  for (long t = 0; t < n; t++) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    double u = (double)(s >> 11) * (1.0 / 9007199254740992.0);
    double x = (t & 1) ? 0.1 + 0.9 * u : 1e-3 + 10.0 * u;   // satratio-like and wider
    double g = log10(x), f = fd_log10(x);
    double c = (double)log10l((long double)x);
    if (g != f) mism_fd++;
    if (g != c) mism_cr++;
    if (f != c) mism_fdcr++;
  }
  printf("n=%ld glibc!=fdlibm_on_glibc_log: %ld  glibc!=round(long double): %ld  fdlibm!=round(ld): %ld\n", n, mism_fd,
         mism_cr, mism_fdcr);
  return 0;
}
