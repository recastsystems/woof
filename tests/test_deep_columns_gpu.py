"""Thompson fallout deeper than 256 levels, on the card (audit rows 25/26, 3.0.18).

Three claims, each against something the lift did not write:

1. A capacity moves no bits: a column the 256 capacity holds gives the same
   words through a deeper capacity (the define sizes storage only).
2. A deep column is the same column at 256 levels: 300 levels whose top 44
   carry no hydrometeor give, on their lowest 256, exactly the words the
   256-level column gives, and the same surface precipitation.
3. A deep column conserves its water: what leaves the column is what lands.

Every route the shipped capacity has is driven: the ordinary units, the
algebraic-power unit (a fast-numerics default) and the binary32 unit.
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

NY, NX = 2, 3
DT = 10.0


def _profile(nz: int, wet_top: int = 256):
    """Host column fields; hydrometeors only below ``wet_top``."""
    k = np.arange(nz, dtype=np.float64)
    dz = 60.0 + 0.2 * k
    z = np.cumsum(dz) - 0.5 * dz
    t = np.maximum(300.0 - 0.0065 * z, 205.0)
    p = 100000.0 * np.exp(-z / 8000.0)
    qv = 0.015 * np.exp(-z / 2500.0)
    rng = np.random.default_rng(7)
    jitter = 1.0 + 0.2 * rng.random((nz, NY, NX))

    def band(lo, hi, peak):
        shape = np.where((k >= lo) & (k < min(hi, wet_top)), 1.0, 0.0)
        return peak * shape[:, None, None] * jitter

    fields = {
        "temperature": np.broadcast_to(t[:, None, None], (nz, NY, NX)),
        "pressure": np.broadcast_to(p[:, None, None], (nz, NY, NX)),
        "qv": np.broadcast_to(qv[:, None, None], (nz, NY, NX)),
        "dz": np.broadcast_to(dz[:, None, None], (nz, NY, NX)),
        "qr": band(0, 70, 2.0e-3), "nr": band(0, 70, 4.0e3),
        "qi": band(120, 230, 3.0e-5), "ni": band(120, 230, 2.0e5),
        "qs": band(0, 200, 8.0e-4), "qg": band(0, 160, 1.5e-3),
        "qc": band(0, 90, 4.0e-4), "w": band(0, 90, 0.5),
    }
    return {name: np.ascontiguousarray(value, dtype=np.float32)
            for name, value in fields.items()}


def _surface():
    import cupy as cp
    return [cp.zeros((NY, NX), dtype=cp.float32) for _ in range(4)]


def _run(species: str, host):
    """Run one classic fallout pass; return (column words, surface words)."""
    import cupy as cp
    from woof.core import thompson as th
    f = {name: cp.asarray(value) for name, value in host.items()}
    s = _surface()
    if species == "rain":
        th.launch_rain_sedimentation(f["qr"], f["nr"], f["temperature"], f["pressure"],
                                     f["qv"], f["dz"], s[0], s[1], DT)
        out = (f["qr"], f["nr"])
    elif species == "ice":
        th.launch_ice_sedimentation(f["qi"], f["ni"], f["temperature"], f["pressure"],
                                    f["qv"], f["dz"], s[0], s[1], s[2], s[3], DT)
        out = (f["qi"], f["ni"])
    elif species == "snow":
        th.launch_snow_sedimentation(f["qs"], f["temperature"], f["pressure"], f["qv"],
                                     f["dz"], s[0], s[1], s[2], s[3], DT)
        out = (f["qs"],)
    elif species == "graupel":
        th.launch_graupel_sedimentation(f["qg"], f["temperature"], f["pressure"], f["qv"],
                                        f["dz"], s[0], s[1], s[2], s[3], DT)
        out = (f["qg"],)
    elif species == "cloud":
        th.launch_cloud_sedimentation(f["qc"], f["temperature"], f["pressure"], f["qv"],
                                      f["w"], f["dz"], DT)
        out = (f["qc"],)
    else:
        raise AssertionError(species)
    cp.cuda.Stream.null.synchronize()
    return ([cp.asnumpy(a).view(np.uint32) for a in out],
            [cp.asnumpy(a).view(np.uint32) for a in s])


SPECIES = ("rain", "ice", "snow", "graupel", "cloud")
ROUTES = {
    "ordinary": {"WOOF_THOMPSON_FAST_POW": "0", "WOOF_THOMPSON_F32": "0"},
    "fast_pow": {"WOOF_THOMPSON_FAST_POW": "1", "WOOF_THOMPSON_F32": "0"},
    "binary32": {"WOOF_THOMPSON_FAST_POW": "0", "WOOF_THOMPSON_F32": "1"},
}


@pytest.fixture(params=sorted(ROUTES))
def route(request, monkeypatch):
    from woof import numerics
    from woof.core import thompson, thompson_f32, thompson_fast_pow
    if request.param != "ordinary":
        # The fast routes are fast numerics' own (refused under strict).  The
        # closed limiter, also a fast default, is held off: it edits the
        # ordinary unit in memory, and the session's kernel caches would keep
        # that edit for the tests after this one.
        monkeypatch.setattr(numerics, "_mode", None)
        monkeypatch.setenv("GPUWM_NUMERICS", "fast")
        monkeypatch.setenv("WOOF_THOMPSON_CLOSED", "0")
        for var in ("GPUWM_WRF_EXACT", "GPUWM_FWD_SPEED", "WOOF_FWD_SPEED_ALL"):
            monkeypatch.delenv(var, raising=False)
    for key, value in ROUTES[request.param].items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(thompson_fast_pow, "_MODULES", {})
    monkeypatch.setattr(thompson, "get_kernel", thompson.get_kernel)   # restored after the test
    thompson_f32.install_launch_router()
    return request.param


@pytest.mark.parametrize("species", SPECIES)
def test_a_deeper_capacity_moves_no_bits(species, route, monkeypatch):
    from woof.core import thompson as th
    from woof.core import thompson_deep as td
    host = _profile(200)
    shipped = _run(species, host)
    # Send the same 200-level column through the 384 capacity.
    monkeypatch.setattr(th, "_KMAX", 128)
    monkeypatch.setattr(td, "capacity", lambda nz: 384)
    deep = _run(species, host)
    for a, b in zip(shipped[0] + shipped[1], deep[0] + deep[1]):
        np.testing.assert_array_equal(a, b)
    assert any(np.any(a != 0) for a in shipped[1]) or species in ("cloud", "ice")
    if species != "cloud":   # cloud water barely moves in one step; the bits are the claim
        entry = _profile(200)[{"rain": "qr", "ice": "qi", "snow": "qs", "graupel": "qg"}[species]]
        assert np.any(shipped[0][0] != entry.view(np.uint32)), "nothing fell"


@pytest.mark.parametrize("species", SPECIES)
def test_a_300_level_column_is_the_same_column_at_256_levels(species, route):
    shallow = _profile(256)
    deep_host = _profile(300)
    for name in shallow:
        np.testing.assert_array_equal(deep_host[name][:256], shallow[name])
    assert not np.any(deep_host["qr"][256:]) and not np.any(deep_host["qs"][256:])
    a = _run(species, shallow)
    b = _run(species, deep_host)
    for x, y in zip(a[0], b[0]):
        np.testing.assert_array_equal(x, y[:256])
        assert not np.any(y[256:]), "nothing may appear above the wet column"
    for x, y in zip(a[1], b[1]):
        np.testing.assert_array_equal(x, y)


def test_a_deep_rain_column_conserves_its_water(route):
    host = _profile(300, wet_top=300)
    host["qr"][230:300] += np.float32(1.0e-3)
    host["nr"][230:300] += np.float32(2.0e3)
    rho = (0.622 * host["pressure"] / (287.04 * host["temperature"]
                                       * (host["qv"] + 0.622))).astype(np.float64)
    before = np.sum(rho * host["qr"] * host["dz"], axis=0)
    (qr, _), surface = _run("rain", host)
    after = np.sum(rho * qr.view(np.float32) * host["dz"], axis=0)
    landed = surface[1].view(np.float32).astype(np.float64)
    assert np.all(landed > 0.0)
    np.testing.assert_allclose(before - after, landed, rtol=2.0e-5, atol=2.0e-7)


def test_the_deep_aerosol_aware_rain_column_is_the_same_column_at_256_levels():
    import cupy as cp
    from woof.core.thompson_aerosol_sed import launch_aa_rain_sedimentation_accumulate

    def run(host):
        f = {name: cp.asarray(value) for name, value in host.items()}
        rho = (np.float32(0.622) * f["pressure"] / (np.float32(287.04) * f["temperature"]
               * (f["qv"] + np.float32(0.622)))).astype(cp.float32)
        qrten = cp.zeros_like(f["qr"])
        nrten = cp.zeros_like(f["qr"])
        rainnc, rainncv = (cp.zeros((NY, NX), dtype=cp.float32) for _ in range(2))
        launch_aa_rain_sedimentation_accumulate(
            f["qr"], f["nr"], qrten, nrten, f["temperature"], f["pressure"], f["qv"],
            f["dz"], rainnc, rainncv, DT, reference_density=rho)
        cp.cuda.Stream.null.synchronize()
        return [cp.asnumpy(a).view(np.uint32) for a in (qrten, nrten, rainnc, rainncv)]

    a = run(_profile(256))
    b = run(_profile(300))
    for x, y in zip(a[:2], b[:2]):
        np.testing.assert_array_equal(x, y[:256])
        assert not np.any(y[256:])
    for x, y in zip(a[2:], b[2:]):
        np.testing.assert_array_equal(x, y)
    assert np.any(a[3] != 0)


def test_the_deep_frames_are_what_preflight_prices():
    """The driver's frame at each deeper capacity, every route, is at most
    what ``woof.core.preflight`` reserves for it."""
    import re
    from woof.core import preflight as pf
    from woof.core import thompson_deep as td
    from woof.core.kernels import _KDIR, get_kernel_int_defines

    def frame(kernel):
        import cupy as cp
        if type(kernel).__name__ == "_Binary32Launch":
            kernel = kernel._kernel
        attrs = getattr(kernel, "attributes", None)
        if attrs is not None:
            return int(attrs["local_size_bytes"])
        return int(cp.cuda.driver.funcGetAttribute(3, kernel.ptr))

    for unit, define in (("thompson", td.CLASSIC_DEFINE),
                         ("thompson_aerosol_sed", td.AEROSOL_DEFINE)):
        text = (_KDIR / f"{unit}.cu").read_text()
        symbols = sorted(set(re.findall(r'extern "C" __global__ void (\w+_256\w*)\s*\(', text)))
        assert symbols
        for cap in td.DEEP_CAPACITIES:
            readings = []
            for f in symbols:
                try:
                    readings.append(frame(get_kernel_int_defines(unit, f, ((define, cap),))))
                except Exception as exc:  # a symbol another route compiles
                    if "NOT_FOUND" not in str(exc) and "not found" not in str(exc):
                        raise
            assert readings
            assert max(readings) <= pf.thompson_deep_frame_bytes(unit, cap), (unit, cap, max(readings))


# ---------------------------------------------------------------------------
# generated column units (UDM, RCON, the generated Thompson column): the
# workspace route above 256 levels
# ---------------------------------------------------------------------------

def _udm_fields(nz: int, wet_top: int = 256):
    import cupy as cp
    from woof.core import udm
    host = _profile(nz, wet_top)
    t, p, qv, dz = host["temperature"], host["pressure"], host["qv"], host["dz"]
    pii = (p / 100000.0) ** (287.04 / 1004.5)
    rho = p / (287.04 * t * (1.0 + 0.608 * qv))
    volume = {
        "th": t / pii, "q": qv, "qc": host["qc"], "qr": host["qr"], "qi": host["qi"],
        "qs": host["qs"], "qg": host["qg"], "qh": 0.2 * host["qg"],
        "nn": np.where(np.arange(nz)[:, None, None] < wet_top, 1.0e8, 0.0) + 0 * t,
        "nc": 1.0e8 * (host["qc"] > 0), "nr": host["nr"], "den": rho, "pii": pii,
        "p": p, "delz": dz,
        "re_cloud": 0 * t, "re_ice": 0 * t, "re_snow": 0 * t,
    }
    fields = {name: cp.asarray(np.ascontiguousarray(value, dtype=np.float32))
              for name, value in volume.items()}
    for name in udm.SURFACE + udm.OPTIONAL[1:]:
        fields[name] = cp.zeros((NY, NX), dtype=cp.float32)
    fields["refl_10cm"] = cp.zeros((nz, NY, NX), dtype=cp.float32)
    return fields


def _udm_run(fields):
    import cupy as cp
    from woof.core import udm
    udm.launch_driver(fields, udm.scalar_arguments(DT, 1.0e8), first=False, radar=True)
    cp.cuda.Stream.null.synchronize()
    return {name: cp.asnumpy(value).view(np.uint32) for name, value in fields.items()}


def _force_workspace(monkeypatch):
    from woof.core import column_workspace as cw
    real = cw.unit_defines
    monkeypatch.setattr(cw, "uses_workspace", lambda nz: True)
    monkeypatch.setattr(cw, "unit_defines", lambda unit, nz: (
        real(unit, nz) if any(k == cw.WORKSPACE_DEFINE for k, _ in real(unit, nz))
        else real(unit, nz) + ((cw.WORKSPACE_DEFINE, 1),)))


def test_the_udm_workspace_route_gives_the_frame_routes_words(monkeypatch):
    """At a capacity both routes compile (64), the same column gives the same
    words: the workspace moves storage only."""
    fields = _udm_fields(48, wet_top=48)
    shipped = _udm_run({k: v.copy() for k, v in fields.items()})
    _force_workspace(monkeypatch)
    workspace = _udm_run({k: v.copy() for k, v in fields.items()})
    for name in shipped:
        np.testing.assert_array_equal(shipped[name], workspace[name], err_msg=name)
    assert np.any(shipped["rainncv"] != 0)


def test_a_300_level_udm_column_is_the_same_column_at_256_levels(monkeypatch):
    _force_workspace(monkeypatch)
    a = _udm_run(_udm_fields(256))
    b = _udm_run(_udm_fields(300))
    for name in a:
        if a[name].ndim == 3:
            np.testing.assert_array_equal(a[name], b[name][:256], err_msg=name)
        else:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)


def test_the_workspace_frames_are_what_preflight_prices():
    from woof.core import column_workspace as cw
    from woof.core import preflight as pf
    from woof.core.kernels import load_module_int_defines
    import cupy as cp
    entry = {"thompson_column": "thompson_column_step", "udm": "udm_step", "rcon": "rcon_step"}
    readings = {}
    for unit in cw.UNITS:
        module = load_module_int_defines(unit, cw.unit_defines(unit, 300))
        kernel = module.get_function(entry[unit])
        attrs = getattr(kernel, "attributes", None)
        readings[unit] = (int(attrs["local_size_bytes"]) if attrs is not None
                          else int(cp.cuda.driver.funcGetAttribute(3, kernel.ptr)))
    assert all(readings[u] <= pf.GENERATED_WORKSPACE_FRAMES[u] for u in readings), readings
