#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
/* powf_host IN OUT FUNC: IN is pairs (or singles) of float32, OUT the libm words. */
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f) / 4; fseek(f, 0, SEEK_SET);
    float *a = malloc(n * 4); fread(a, 4, n, f); fclose(f);
    int two = strcmp(argv[3], "powf") == 0;
    long m = two ? n / 2 : n; float *o = malloc(m * 4);
    for (long i = 0; i < m; i++) {
        if (two) o[i] = powf(a[2*i], a[2*i+1]);
        else if (!strcmp(argv[3], "logf")) o[i] = logf(a[i]);
        else if (!strcmp(argv[3], "expf")) o[i] = expf(a[i]);
        else if (!strcmp(argv[3], "log10f")) o[i] = log10f(a[i]);
    }
    f = fopen(argv[2], "wb"); fwrite(o, 4, m, f); fclose(f); return 0;
}
