"""powf_probe.py DIR N: gfk_pow and gfk_pow_fma on the card against glibc 2.39 powf on this CPU (in the pinned image)."""
import sys, os, subprocess, numpy as np, cupy as cp
d, n = sys.argv[1], int(sys.argv[2])
K = os.path.join(os.environ["REPO"], "woof/core/kernels")
src = open(f"{K}/glibc_flt32.cuh").read() + open(f"{d}/glibc_flt32_fma.cuh").read() + r'''
extern "C" __global__ void probe(const float* x, const float* y, float* a, float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  a[i] = gfk_pow(x[i], y[i]); b[i] = gfk_pow_fma(x[i], y[i]); }'''
mod = cp.RawModule(code=src, options=("--fmad=false", "-std=c++17"))
k = mod.get_function("probe")
rng = np.random.default_rng(7)
# Bases spread over every exponent (positive normal and subnormal, and some negatives), exponents mostly in the
# range the physics uses plus integers.
x = (rng.integers(1, 0x7f800000, n, dtype=np.int64)).astype(np.uint32).view(np.float32).copy()
x[: n // 4] = rng.uniform(1e-12, 1e3, n // 4).astype(np.float32)
y = rng.uniform(-6, 6, n).astype(np.float32)
y[n // 2: n // 2 + n // 8] = rng.uniform(0.0, 1.0, n // 8).astype(np.float32)
y[-(n // 16):] = np.round(y[-(n // 16):])
# the step-11 seed pair
x[0] = np.uint32(0x3BBA0B68).view(np.float32); y[0] = np.uint32(0x3FA41441).view(np.float32)
inter = np.empty(2 * n, np.float32); inter[0::2] = x; inter[1::2] = y
inter.tofile(f"{d}/pin.bin")
subprocess.run(["podman", "run", "--rm", "--userns=keep-id", "-v", f"{d}:{d}", "localhost/wrfref2404:1", "bash", "-c",
                f"gcc -O2 -o {d}/powf_host {d}/powf_host.c -lm && {d}/powf_host {d}/pin.bin {d}/pout.bin powf"], check=True)
host = np.fromfile(f"{d}/pout.bin", np.float32).view(np.uint32)
gx, gy = cp.asarray(x), cp.asarray(y); a = cp.empty(n, cp.float32); b = cp.empty(n, cp.float32)
k(((n + 255) // 256,), (256,), (gx, gy, a, b, np.int32(n)))
a = a.get().view(np.uint32); b = b.get().view(np.uint32)
nan = np.isnan(host.view(np.float32))
for name, v in (("gfk_pow", a), ("gfk_pow_fma", b)):
    sub = (x.view(np.uint32) & 0x7f800000) == 0
    bad = (v != host) & ~(nan & np.isnan(v.view(np.float32))) & ~sub
    print(f"  ({int(sub.sum())} subnormal or zero bases left out; {int(((v != host) & sub).sum())} of them differ)")
    print(f"{name}: {int(bad.sum())} of {n} differ from glibc powf; seed pair {v[0]:08x} (glibc {host[0]:08x})")
    for i in np.flatnonzero(bad)[:3]:
        print(f"   x {x.view(np.uint32)[i]:08x} y {y.view(np.uint32)[i]:08x}: {v[i]:08x} vs {host[i]:08x}")
for f in ("pin.bin", "pout.bin"): os.remove(f"{d}/{f}")
