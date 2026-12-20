"""Exercise both production FP32 gate kernels on 94,592 by 59 points.

Pass the path to the file containing the CUDA source. The scalar code uses
one thread index and no shared data. By default a C++ loop supplies that
index with contraction disabled. With --gpu the same source runs in CUDA.
"""
import argparse
import ast
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def source(path):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            text = node.value.value
            if isinstance(text, str) and "void smooth_tempo_gate_fwd_f32(" in text:
                return text[:text.index('extern "C" __global__ void smooth_tanh_clamp_fwd_f32')]
    raise ValueError("gate source missing")


def host(text, folder):
    prefix = """
#define __global__
struct Dim {int x;};
static Dim blockIdx{0}, blockDim{1}, threadIdx{0};
"""
    wrapper = """
extern "C" void run(int n, float s, float *q, float *e, float *p, float *ae, float *ap, float *a) {
    for (threadIdx.x = 0; threadIdx.x < n; ++threadIdx.x) {
        smooth_tempo_gate_fwd_f32(n,s,q,e,p);
        smooth_tempo_gate_ad_f32(n,s,q,ae,ap,a);
    }
}
"""
    lib = str(Path(folder) / "gate.so")
    subprocess.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-shared", "-fPIC",
                    "-o", lib, "-x", "c++", "-"], input=prefix + text + wrapper,
                   text=True, check=True)
    f = ctypes.CDLL(lib).run
    f.argtypes = [ctypes.c_int, ctypes.c_float] + [ctypes.c_void_p] * 6
    f.restype = None

    def evaluate(s, *xs):
        f(xs[0].size, s, *(x.ctypes.data for x in xs))

    return evaluate


def device(text):
    import cupy as cp
    mod = cp.RawModule(code=text, options=("--std=c++17",))
    forward = mod.get_function("smooth_tempo_gate_fwd_f32")
    reverse = mod.get_function("smooth_tempo_gate_ad_f32")
    print(cp.cuda.runtime.getDeviceProperties(0)["name"], cp.__version__)

    def evaluate(s, q, e, p, ae, ap, a):
        fields = [cp.asarray(v) for v in (q, ae, ap)]
        u, v, w = [cp.empty_like(fields[0]) for _ in range(3)]
        args = (np.int32(q.size), np.float32(s), fields[0])
        blocks = ((q.size + 255) // 256,)
        forward(blocks, (256,), args + (u, v))
        reverse(blocks, (256,), args + (*fields[1:], w))
        for x, y in zip((u, v, w), (e, p, a)):
            x.get(out=y)

    return evaluate


def check(run):
    shape = (94592, 59)
    size = int(np.prod(shape))
    q = np.linspace(0.003, 0.005, size, dtype="f")
    q[::17] = 0
    q[::53] = -1.e-9
    e, p, a = (np.empty_like(q) for _ in range(3))
    ae = np.linspace(0.3, 1.2, size, dtype="f")
    ap = np.linspace(-0.5, -0.1, size, dtype="f")
    failed = []
    for width in (5.e-6, 1.e-9, 1.e-18):
        run(width, q, e, p, ae, ap, a)
        bad = [int(np.count_nonzero(~np.isfinite(x))) for x in (e, p, a)]
        row = dict(shape=shape, width=width, nonfinite=bad,
                   hashes=[hashlib.sha256(x).hexdigest() for x in (e, p, a)])
        if not any(bad):
            # Independent tangent of the two outputs using the inverse ratio.
            z = (float(np.float32(width)) / np.where(q > 0, q, 1.).astype('d')) ** 3
            dp = np.where(q > 0, z * (z - 2) / (1 + z) ** 2, 1.)
            dx = np.linspace(0.2, 1.3, size)
            lhs = np.sum(((1 - dp) * ae + dp * ap) * dx)
            rhs = np.sum(a * dx)
            err = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
            row.update(lhs=lhs, rhs=rhs, dot=err)
            reference = np.where(q > 0, q / (1 + z), 0.)
            if (err > 1.e-6 or not np.array_equal(e + p, q) or
                    not np.allclose(e, reference, atol=0., rtol=2.e-7)):
                failed.append(width)
        else:
            failed.append(width)
        print(json.dumps(row), flush=True)
    assert not failed, failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--gpu", action="store_true")
    opts = parser.parse_args()
    cuda = source(opts.path)
    print(opts.path.name, hashlib.sha256(cuda.encode()).hexdigest())
    with tempfile.TemporaryDirectory() as output:
        check(device(cuda) if opts.gpu else host(cuda, output))
