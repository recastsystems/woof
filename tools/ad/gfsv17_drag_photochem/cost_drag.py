# Warm cost of the drag forward, tangent and adjoint on all deck columns at a given adjoint chunk.
import json, sys, time
import numpy as np, cupy as cp
from woof.core import ugwpv1_gsldrag as m
from woof.ad.gfsv17_drag_photochem.drag import ACTIVE, OUTPUTS, GfsV17DragTwin
z = dict(np.load(sys.argv[1], allow_pickle=True)); nc = z["u"].shape[1]
s = m.GfsV17DragSettings.for_mesh(float(np.sqrt(np.mean(z["area"]))))
drag = m.GfsV17Drag(z["zu"], s, precision="double", threads=nc)
out = {}
for chunk in [int(c) for c in sys.argv[2].split(",")]:
    twin = GfsV17DragTwin(drag, chunk=chunk)
    cols = {k: cp.asarray(z[k]) for k in m.MASS_FIELDS + m.INTERFACE_FIELDS + m.SURFACE_FIELDS + ("kpbl", "vtype")}
    stat = {k: cp.asarray(z[k]) for k in m.STATIC_FIELDS + m.STATIC_PLANES}
    rng = np.random.default_rng(0)
    dx = {"u": cp.asarray(rng.standard_normal(z["u"].shape))}
    _, tan = twin.tl(cols, stat, 150.0, dx)
    def warm(fn, n=3):
        fn(); cp.cuda.Device().synchronize(); t0 = time.perf_counter()
        for _ in range(n): fn()
        cp.cuda.Device().synchronize(); return (time.perf_counter() - t0) / n * 1e3
    f = warm(lambda: drag.run(cols, stat, dtp=150.0)); t = warm(lambda: twin.tl(cols, stat, 150.0, dx)); a = warm(lambda: twin.ad(cols, stat, 150.0, tan))
    out[chunk] = {"forward_ms": f, "tl_ms": t, "ad_ms": a, "tl_x": t / f, "ad_x": a / f, "tape": twin.stats,
                  "pool_total_GB": cp.get_default_memory_pool().total_bytes() / 1e9}
    print(chunk, json.dumps(out[chunk]), flush=True)
out["card"] = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()
json.dump(out, open(sys.argv[3], "w"), indent=1)
