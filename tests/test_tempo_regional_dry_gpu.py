"""GPU tier: the TEMPO dry-column skip writes every word the published compact route writes.

Breakage this prevents: an admitted dry column whose classifier writes (theta through Exner, zeroed numbers and hail
volume, -35 dBZ, zero radii, zero surface amounts, the emission at the lowest level) differ from what the column
kernel writes for it, or an active column lost from the permutation.  The case mixes dry, near-saturated, cloudy,
precipitating, supersaturated and ice-supersaturated columns at 59 levels, with the theta interface, reflectivity,
radii and an nwfa emission, and compares the second call (the first call always takes the published route).
"""

from __future__ import annotations

import os

import numpy as np

try:
    import pytest
except ImportError:  # run as a script on a host without pytest: python tests/test_tempo_regional_dry_gpu.py
    pytest = None
if pytest is not None:
    cp = pytest.importorskip("cupy")
    gpu = pytest.mark.gpu
else:
    import cupy as cp

    def gpu(f):
        return f

NZ, NCOL, DT = 59, 4099, 18.0


def _case(seed: int = 7):
    rng = np.random.default_rng(seed)
    z = np.linspace(20.0, 16000.0, NZ)[:, None]
    t = np.maximum(288.0 - 6.5e-3 * z, 216.65) + rng.normal(0.0, 0.5, (NZ, NCOL))
    p = 101325.0 * (np.maximum(288.0 - 6.5e-3 * z, 216.65) / 288.0) ** 5.256 * np.ones((1, NCOL))
    exner = (p / 1.0e5) ** (287.04 / 1004.0)
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    qsat = 0.622 * es / (p - es)
    kind = rng.integers(0, 6, NCOL)  # 0,1 dry; 2 near saturation; 3 cloudy; 4 precipitating; 5 supersaturated
    rh = np.where(kind[None, :] <= 1, 0.4, np.where(kind[None, :] == 2, 0.99, 0.8)) * np.ones((NZ, 1))
    rh[20:30, kind == 5] = 1.03
    rh[40:45, kind == 1] = 0.97  # cold levels: near ice saturation, still admitted or not by the kernel's own test
    qv = rh * qsat
    f = {n: np.zeros((NZ, 1, NCOL)) for n in
         ("t", "p", "w", "dz", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "nc", "nwfa", "nifa", "ng", "qb")}
    f["t"][:, 0] = t / exner
    f["p"][:, 0] = p
    f["w"][:, 0] = rng.normal(0.0, 0.2, (NZ, NCOL))
    f["dz"][:, 0] = np.gradient(z[:, 0])[:, None]
    f["qv"][:, 0] = qv
    cloudy = kind == 3
    f["qc"][10:20, 0, cloudy] = 2.0e-4
    f["nc"][10:20, 0, cloudy] = 1.0e8
    f["qi"][35:40, 0, cloudy] = 5.0e-6
    f["ni"][35:40, 0, cloudy] = 1.0e4
    rain = kind == 4
    f["qr"][0:15, 0, rain] = 3.0e-4
    f["nr"][0:15, 0, rain] = 1.0e4
    f["qs"][20:30, 0, rain] = 1.0e-4
    f["qg"][15:20, 0, rain] = 5.0e-5
    f["ng"][15:20, 0, rain] = 1.0e3
    f["qb"][15:20, 0, rain] = 1.0e-7
    f["nwfa"][:] = 1.0e9
    f["nifa"][:] = 1.0e6
    fields = {n: cp.asarray(v.astype(np.float32)) for n, v in f.items()}
    return fields, cp.asarray(exner[:, None, :].astype(np.float32)), cp.asarray(
        rng.uniform(0.0, 1.0e5, (1, NCOL)).astype(np.float32))


def _run(rt, base):
    fields = {n: v.copy() for n, v in base[0].items()}
    exner, emission = base[1].copy(), base[2].copy()
    refl = cp.zeros_like(exner)
    eff = (cp.zeros_like(exner), cp.zeros_like(exner), cp.zeros_like(exner))
    from woof.core.tempo_runtime import TempoConfig
    out = None
    for _ in range(2):
        out = rt.step(fields, DT, TempoConfig(), exner=exner, surface_emission=emission, eff_out=eff, refl_out=refl)
    cp.cuda.Device().synchronize()
    words = {n: cp.asnumpy(v).view(np.uint32) for n, v in fields.items()}
    words.update(refl=cp.asnumpy(refl).view(np.uint32), effc=cp.asnumpy(eff[0]).view(np.uint32),
                 effi=cp.asnumpy(eff[1]).view(np.uint32), effs=cp.asnumpy(eff[2]).view(np.uint32))
    words.update({"sfc:" + k: cp.asnumpy(v).view(np.uint64) for k, v in out["surface"].items()})
    return words


@gpu
def test_dry_skip_equals_published_compact_route_word_for_word(monkeypatch):
    # The battery binds strict numerics (tests/conftest.py); the dry skip is a fast-route
    # opt-in, so this test selects fast as tests/test_gfs_v17_pbl_conv_gwd_fast_gpu.py does.
    from woof import numerics
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.setenv("WOOF_TEMPO_REGIONAL_DRY", "1")
    report = compare()
    assert report["route"] == "dry-skip" and report["dry"] > 0 and report["active"] > 0
    assert report["differ"] == {}, report["differ"]


def compare() -> dict:
    from woof.core.tempo_regional_dry import RegionalDryTempoRuntime
    from woof.core.tempo_runtime import TempoRuntime
    from woof.tempo_assets import ensure_tempo_tables

    root = ensure_tempo_tables()
    base = _case()
    plain = TempoRuntime(table_dir=root, nz_max=NZ, max_work_bytes=1 << 30, version="v3.2.5")
    assert plain.fast_float, "the published binary32 column is not selected in this process"
    a = _run(plain, base)
    del plain
    skip = RegionalDryTempoRuntime(table_dir=root, nz_max=NZ, max_work_bytes=1 << 30, version="v3.2.5")
    b = _run(skip, base)
    differ = {k: int((a[k] != b[k]).sum()) for k in a if (a[k] != b[k]).any()}
    return {"route": skip.last_route, **(skip.last_counts or {}), "differ": differ, "fields": len(a)}


if __name__ == "__main__":
    os.environ.setdefault("GPUWM_FWD_SPEED", "1")
    os.environ.setdefault("WOOF_TEMPO_REGIONAL_DRY", "1")
    rep = compare()
    print(rep)
    print("DRY GPU TEST", "PASS" if rep["route"] == "dry-skip" and rep["dry"] > 0 and not rep["differ"] else "FAIL")
