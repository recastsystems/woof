"""Clouds that freeze whole in TEMPO leave as much behind in fast numerics as in TEMPO's own arithmetic (GPU tier).

THE BREAKAGE THIS PREVENTS: with the products of the time step fused into the adds, 11 percent of untouched clouds kept a last
place of themselves above TEMPO's 1e-12 limit at an 18 s step; TEMPO keeps none. See test_tempo_step_products.py.
"""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu

from test_tempo_step_products import TEMPOS, _program  # noqa: E402

SCALARS = {"t0": 273.15, "hgfrz": 235.16, "lsub": 2.834e6, "lfus": 3.337e5, "r1": 1.0e-12, "nt_c_min": 2.0, "nt_c_max": 1.999e9}
N, DT = 400_000, 18.0


def _left(tempo, mode, cloud, rate):
    """Cloud water after the freezing below -38 C and the last update, kg/kg."""
    source, options = _program(tempo, mode)
    const = "__constant__ TempoScalarsF tempo_k" in source
    base, place = ("&tempo_k", "tempo_k.") if const else ("L", "L->")
    first = "" if const else "[0]"
    rows = "\n".join(f"  out[{2 * i}] = (long long)((const char*)&{place}{n}{first} - (const char*){base}); out[{2 * i + 1}] = sizeof({place}{n}{first});"
                     for i, n in enumerate(SCALARS))
    source += f'''
extern "C" __global__ void places(const TempoBlob* L, long long* out) {{
{rows}
  out[{2 * len(SCALARS)}] = sizeof(TempoBlob);
}}
'''
    module = cp.RawModule(code=source, options=tuple(options))
    places = cp.zeros(2 * len(SCALARS) + 1, dtype=cp.int64)
    module.get_function("places")((1,), (1,), (np.uint64(0), places))
    places = cp.asnumpy(places)
    blob = cp.zeros(int(places[-1]) // 8 + 1, dtype=cp.float64)
    for i, value in enumerate(SCALARS.values()):
        data = np.array([value], np.float64 if places[2 * i + 1] == 8 else np.float32)
        target = module.get_global("tempo_k") + int(places[2 * i]) if const else blob.data + int(places[2 * i])
        target.copy_from_host(data.ctypes.data, data.nbytes)
    out = cp.zeros(N, dtype=cp.float32)
    both = cp.asarray(np.concatenate([cloud, rate]).astype(np.float32))
    module.get_function("freeze_and_update")(((N + 63) // 64,), (64,), (blob, np.int32(N), np.float32(DT), both, out))
    return cp.asnumpy(out)


@TEMPOS
def test_what_is_left_of_a_frozen_cloud_is_tempos_own(tempo):
    draw = np.random.default_rng(7)
    cloud = np.exp(draw.uniform(np.log(1e-7), np.log(2e-3), N)).astype(np.float32)
    share = draw.random(N)
    for name, rate in (("untouched", np.zeros(N)), ("part used up", -0.9 * share * cloud / DT), ("grown", 0.2 * share * cloud / DT)):
        exact, fast = (_left(tempo, mode, cloud, rate) for mode in ("strict", "fast"))
        assert (exact == fast).all(), (name, (exact > 0).mean(), (fast > 0).mean())
        print(name, "left over:", (exact > 0).mean())
    assert not _left(tempo, "fast", cloud, np.zeros(N)).any()
