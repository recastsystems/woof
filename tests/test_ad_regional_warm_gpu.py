"""The derivative kernels a regional window launches are compiled before it runs (woof/ad/regional/warm.py).

Breakage this prevents: ``woof sensitivity`` compiled each derivative unit one after another inside the window's
first step (a storm32 window: 280 s of compiling on the four-card machine), so a storm192 window priced at 15 s took
496 s with nothing said.  The units compiled up front must be every unit the window then loads, in the arithmetic
it loads them in (a single-precision window keeps Thompson's cleanup in double), and a second call must read them
from the cache.
"""
import subprocess
import sys
import textwrap

from conftest import requires_gpu


@requires_gpu
def test_the_window_loads_no_derivative_unit_the_warm_up_did_not():
    code = textwrap.dedent("""
        import numpy as np
        from woof.ad import regional
        from woof.ad.regional import cases as C, session, warm
        from woof.certify.kernel_manifest import kernel_manifest
        regional.attach()
        st0, cfg = C.build_case("storm32", spinup=37)
        for prec in ("f32", "f64"):
            first = warm.compile_derivatives(cfg, prec)
            again = warm.compile_derivatives(cfg, prec)
            assert again["compiled"] == 0 and again["seconds"] < 30, again
            before = set(kernel_manifest())
            rng = np.random.default_rng(3)
            session.Adjoint(C.snapshot(st0), cfg, precision=prec).gradient(
                3, {"thp": rng.standard_normal(st0.thp.shape)})
            late = sorted(set(kernel_manifest()) - before)
            assert late == [], (prec, late)
            print(prec, first["units"], "units,", first["compiled"], "compiled in", round(first["seconds"]), "s")
        print("ok")
    """)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1800)
    assert proc.returncode == 0 and "ok" in proc.stdout, proc.stdout[-4000:] + proc.stderr[-4000:]
