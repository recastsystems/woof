"""The eager WRF deformation kernel launches at (32, 8, 1) on every route that takes it.

Breakage this prevents: strict numerics, WOOF_FAST_DEFAULTS=0 and GPUWM_WRF_EXACT=1 (the paper's strict row)
launch ``wrf_smag_deform`` rather than the default route's ``wrf_smag_deform_fast``; four dycore launch sites and
the km_opt 5 driver each launched it as a flat (_TPB, 1, 1) row, so a site left on the old shape, or a new site,
loses the tiled launch silently.  The kernel computes every cell from its inputs alone, so the shape must change no
output word: the card test launches both shapes at the 3 km Table 3 grid (500 x 400 x 49) in each numerics mode, with
open and periodic boundaries, and compares every word of d11, d22 and d12.
"""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]


def test_launcher_takes_the_eager_kernel_at_32_by_8(monkeypatch):
    from woof.core import dycore
    calls = []

    def get_kernel(module, entry):
        def launch(grid, block, args):
            calls.append((module, entry, grid, block, args))
        return launch

    monkeypatch.setattr(dycore, "get_kernel", get_kernel)
    common = ["c%d" % n for n in range(22)]
    dims = [49, 400, 500, 1, 1, 1]
    dycore.launch_wrf_smag_deform(common, "d11", "d22", "d12", dims)
    assert calls == [("smag2d", "wrf_smag_deform", (16, 50, 49), (32, 8, 1),
                      tuple(common + ["d11", "d22", "d12"] + dims))]
    calls.clear()
    dycore.launch_wrf_smag_deform(common, "a", "b", "c", [50, 539, 673, 1, 0, 0])
    assert calls[0][2:4] == ((22, 68, 50), (32, 8, 1))


def _eager_deform_sites(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    sites = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if (isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == "get_kernel"
                    and [getattr(a, "value", None) for a in node.args[:2]] == ["smag2d", "wrf_smag_deform"]):
                sites.append((fn.name, node.lineno))
    # a call nested in an inner function is also inside its outer one; keep the innermost name
    return {line: name for name, line in sites}


def test_every_eager_deform_launch_goes_through_the_launcher():
    found = {}
    for path in sorted((ROOT / "woof" / "core").glob("*.py")):
        for line, name in _eager_deform_sites(path).items():
            found[f"{path.name}:{line}"] = name
    assert found and set(found.values()) == {"launch_wrf_smag_deform"}, found


_CHECK = r"""
import hashlib, json, os, sys
import numpy as np, cupy as cp
from woof.core import dycore
from woof.core.kernels import get_kernel
nz, ny, nx = 49, 400, 500
rng = np.random.default_rng(20261208)
def arr(shape, lo, hi):
    return cp.asarray(rng.uniform(lo, hi, size=shape).astype(np.float32))
class Cfg:
    dx = 3000.0
    dy = 3000.0
class State:
    pass
st = State()
st.u, st.v = arr((nz, ny, nx + 1), -30, 30), arr((nz, ny + 1, nx), -30, 30)
st.w, st.php = arr((nz + 1, ny, nx), -3, 3), arr((nz + 1, ny, nx), -500, 500)
st.phb = (cp.asarray(np.linspace(0, 196000, nz + 1, dtype=np.float32))[:, None, None]
          + 9.81 * arr((ny, nx), 0, 3000)[None]).astype(np.float32)
st.alt, st.qv = arr((nz, ny, nx), 0.8, 3.0), arr((nz, ny, nx), 0.0, 0.02)
st.dnw = st.dn = cp.full(nz, -1.0 / nz, np.float32)
st.fnm = arr((nz,), 0.4, 0.6)
st.fnp = (1 - st.fnm).astype(np.float32)
st.cf1, st.cf2, st.cf3 = 1.8333334, -1.1666666, 0.33333334
st.msfu, st.msfv, st.msft = arr((ny, nx + 1), 0.97, 1.03), arr((ny + 1, nx), 0.97, 1.03), arr((ny, nx), 0.97, 1.03)
common = dycore._wrf_smag_grid_args(st, Cfg(), time_t=False)
out = {}
for edge in (0, 1):
    dims = [np.int32(nz), np.int32(ny), np.int32(nx), np.int32(1), np.int32(edge), np.int32(edge)]
    tiled = [cp.full((nz, ny, nx), np.nan, np.float32) for _ in range(3)]
    flat = [cp.full((nz, ny, nx), np.nan, np.float32) for _ in range(3)]
    dycore.launch_wrf_smag_deform(common, *tiled, dims)
    get_kernel("smag2d", "wrf_smag_deform")(((nx + 127) // 128, ny, nz), (128, 1, 1), tuple(common + flat + dims))
    cp.cuda.Device().synchronize()
    out[edge] = {"differing_words": int(sum(int((a.view(np.uint32) != b.view(np.uint32)).sum()) for a, b in zip(tiled, flat))),
                 "finite": bool(all(bool(cp.isfinite(a).all()) for a in tiled)),
                 "sha256": hashlib.sha256(b"".join(cp.asnumpy(a).tobytes() for a in tiled)).hexdigest()}
print("RES " + json.dumps(out))
"""

_MODES = {"default": {}, "fast_defaults_0": {"WOOF_FAST_DEFAULTS": "0"},
          "strict": {"GPUWM_NUMERICS": "strict"},
          "wrf_exact": {"GPUWM_NUMERICS": "strict", "GPUWM_WRF_EXACT": "1"}}


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("mode", sorted(_MODES))
def test_tiled_launch_is_word_identical_to_the_flat_row_at_the_3km_grid(mode):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPUWM_", "WOOF_"))}
    env.update(_MODES[mode])
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    proc = subprocess.run([sys.executable, "-c", _CHECK], capture_output=True, text=True, env=env, cwd=ROOT,
                          timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    res = json.loads([line for line in proc.stdout.splitlines() if line.startswith("RES ")][-1][4:])
    for edge, row in res.items():
        assert row["finite"], (mode, edge)
        assert row["differing_words"] == 0, (mode, edge, row)
