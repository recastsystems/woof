"""SPPT at NOAA's settings has the size, the width and the height weights of NOAA's own pattern.

THE BREAKAGE THESE PREVENT (to 0.7.15): with NOAA's RRFS v2 numbers (0.8, 450 km, logit, surface limit) the factor on
the physics was 1.6 times as strong at a point as NOAA's and 1.4 to 1.9 times as wide, and it reached full strength at
500 m where NOAA's does at the third level. Measured on public model output only (s3://noaa-ufs-regtests-pds,
develop-20261221): ``stoch_pattern_sppt`` of the MPAS globe ``control_gfs_mpas_stochy_gnu`` (three scales of 0.1: 500,
1000, 2000 km; four times) and ``sppt_wts`` of the 3 km region ``regional_spp_sppt_shum_skeb_oneapi`` (0.7, 150 km).
"""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.stochastic import (NOAA_SURFACE_LEVELS, StochasticConfig, noaa_length, resolve_options, route_options)

RRFS = "mpasphys_rrfs_44c0849"
#: Root mean square of NOAA's factor less one, aloft: the globe's four times, and the region about zero.
MEASURED = {"globe": (0.088, 0.1*math.sqrt(3), 0.03), "region": (0.36, 0.7, 0.16)}


@pytest.fixture(scope="module")
def bound(tmp_path_factory):
    """The kernel's own ``sppt_factor``, compiled for the host."""
    compiler = shutil.which("g++")
    if not sys.platform.startswith("linux") or compiler is None:
        pytest.skip("the host build of the kernel source needs Linux and g++")
    import ctypes
    folder = tmp_path_factory.mktemp("bound")
    kernel = Path(__file__).parent.parent/"../../woof/hex/stochastic.cu"
    shim = Path(__file__).with_name("stochastic_pattern_shim.cpp").read_text().replace(
        '"../../../woof/hex/stochastic.cu"', f'"{kernel}"')
    (folder/"shim.cpp").write_text(shim + """
extern "C" void bounds(const float *r, float *out, int n, float clip, int logit) {
    for (int i=0; i<n; ++i) out[i]=sppt_factor(r[i], 1.f, clip, logit);
}
""")
    built = subprocess.run([compiler, "-std=c++17", "-O2", "-shared", "-fPIC", str(folder/"shim.cpp"), "-o",
                            str(folder/"bound.so")], capture_output=True, text=True, timeout=60)
    assert built.returncode == 0, built.stderr
    library = ctypes.CDLL(str(folder/"bound.so"))
    pointer = ctypes.POINTER(ctypes.c_float)
    library.bounds.argtypes = (pointer, pointer, ctypes.c_int, ctypes.c_float, ctypes.c_int)

    def run(values, clip=1.0, logit=1):
        values = np.ascontiguousarray(values, np.float32)
        out = np.empty_like(values)
        library.bounds(values.ctypes.data_as(pointer), out.ctypes.data_as(pointer), values.size, clip, logit)
        return out.astype(np.float64)
    return run


@pytest.mark.parametrize("sample", MEASURED)
def test_the_smooth_bound_gives_the_size_noaa_writes_out(bound, sample):
    measured, before_the_bound, tolerance = MEASURED[sample]
    points, weights = np.polynomial.hermite_e.hermegauss(80)
    size = math.sqrt(weights @ bound(before_the_bound*points)**2/weights.sum())
    assert size == pytest.approx(measured, rel=tolerance)


def test_the_smooth_bound_is_the_logistic_curve_inside_the_clip(bound):
    r = np.linspace(-12, 12, 241)
    assert np.allclose(bound(r), 2/(1+np.exp(-r))-1, atol=2e-7)
    assert np.abs(bound(r, clip=0.8)).max() <= 0.8
    # The hard clip, the default of the other suites, is as it was.
    assert np.array_equal(bound(r, logit=0), np.clip(r, -1, 1).astype(np.float32))


def test_a_noaa_length_is_the_distance_where_likeness_falls_to_one_over_e():
    deck = "&nam_stochy do_sppt=.true., config_sppt_1=0.8, config_sppt_lscale_1=450000., config_sppt_tau_1=21600. /"
    for scales in (resolve_options(namelist=deck).sppt_scales, route_options('{"sppt": true}', table_key=RRFS).sppt_scales):
        (_amplitude, length, _tau, _seed), = scales
        assert math.exp(-450000.**2/(2*length**2)) == pytest.approx(math.exp(-1), rel=1e-12)
    # A length given in this module's own words stays what it is.
    own = route_options('{"sppt": true, "sppt_scales": [[0.8, 450000, 21600, 9]]}', table_key=RRFS)
    assert own.sppt_scales == ((0.8, 450000, 21600, 9),)


def _physics(monkeypatch, config, heights, cell_mask=None):
    """The height weights of the real constructor, over a stand-in mesh (NumPy in CuPy's place; no kernel runs)."""
    from woof.hex import stochastic
    monkeypatch.setitem(sys.modules, "cupy", np)
    monkeypatch.setitem(sys.modules, "woof.hex.stochastic_timing", SimpleNamespace(StepTimings=lambda cp: None))
    cells = 3
    resource = SimpleNamespace(cells=cells, cov=np.array([[0, 1, 2]]), cell_mask=cell_mask)
    monkeypatch.setattr(stochastic.MeshHarmonics, "cached", classmethod(lambda cls, mesh, degree: resource))
    monkeypatch.setattr(stochastic, "ForcingPatterns", lambda resource, config: SimpleNamespace(
        base=SimpleNamespace(curl_rms=1.0)))
    zgrid = np.repeat(np.asarray(heights, float)[:, None], cells, axis=1)
    vertical = SimpleNamespace(zgrid=zgrid, n_vert_levels=len(heights)-1, zz=None)
    return stochastic.StochasticPhysics(SimpleNamespace(attrs={}, n_cells=cells), vertical, config)


#: Interfaces of the first levels of the 59-level grid of hrrrv5, metres, then coarse steps to its top.
HEIGHTS = [0, 20, 60, 125, 215, 330, 470, 635, 825, 5000, 14000, 21000, 26000]


def test_noaas_surface_limit_is_nothing_half_and_all_for_sppt_and_leaves_the_backscatter(monkeypatch):
    noaa = _physics(monkeypatch, route_options('{"sppt": true, "skeb": true}', table_key=RRFS), HEIGHTS)
    assert np.allclose(noaa.taper[:, 0], [0, .5, 1, 1, 1, 1, 1, 1, 1, 1, (27000-17500)/12000, (27000-23500)/12000])
    middle = (np.array(HEIGHTS[1:9])+np.array(HEIGHTS[:8]))/2
    ramp = np.clip(middle/500, 0, 1); ramp[0] = 0
    assert np.allclose(noaa.heat_taper[:8, 0], ramp) and np.allclose(noaa.vertex_taper[:8, 0], ramp)
    assert noaa.heat_taper is not noaa.taper


def test_the_other_suites_keep_their_ramp_word_for_word(monkeypatch):
    plain = _physics(monkeypatch, StochasticConfig(sppt=True, skeb=True), HEIGHTS)
    middle = (np.array(HEIGHTS[1:9])+np.array(HEIGHTS[:8]))/2
    ramp = np.clip(middle/500, 0, 1); ramp[0] = 0
    assert np.array_equal(plain.taper[:8, 0], ramp.astype(np.float32)) and plain.heat_taper is plain.taper


def test_the_boundary_zone_takes_neither(monkeypatch):
    held = _physics(monkeypatch, route_options('{"sppt": true, "skeb": true}', table_key=RRFS), HEIGHTS,
                    cell_mask=np.array([1, 0, 1], np.float32))
    assert not held.taper[:, 1].any() and not held.heat_taper[:, 1].any() and held.taper[2, 0] == 1


def test_a_runs_own_weights_near_the_ground_win_over_noaas():
    given = route_options('{"sppt": true, "surface_m": 300.0}', table_key=RRFS)
    assert given.surface_levels == () and given.surface_m == 300.0
    named = route_options('{"sppt": true, "surface_m": 300.0, "surface_levels": [0.0, 0.25]}', table_key=RRFS)
    assert named.surface_levels == (0.0, 0.25)
    # What the door hands on resolves to itself, and a deck without the limit has none.
    assert route_options(given.json(), table_key=RRFS) == given
    assert not resolve_options(namelist="&nam_stochy do_sppt=.true., config_sppt_sfclimit=.false. /").surface_levels


def test_a_member_keeps_its_draws_and_an_older_checkpoint_of_the_smooth_bound_is_refused():
    config = StochasticConfig(sppt=True, member=3, seed=711)
    import hashlib
    assert config.member_seed == int.from_bytes(hashlib.sha256(b"gpuwm-hex.stochastic/v3:3:711").digest()[:8], "little")
    # A run on the hard clip goes on from a checkpoint of 0.7.15: the same words.
    before = {k: v for k, v in json.loads(config.json()).items() if k not in ("restart_required", "surface_levels")}
    assert json.loads(config.state_json()) == before
    smooth = StochasticConfig(sppt=True, logit=True)
    older = {k: v for k, v in json.loads(smooth.json()).items() if k not in ("restart_required", "surface_levels")}
    assert json.loads(smooth.state_json()) != older


def test_noaa_length_and_levels_are_the_routes_own():
    base = route_options('{"sppt": true}', table_key=RRFS)
    assert base.sppt_scales[0][1] == noaa_length(450000.0) and base.surface_levels == NOAA_SURFACE_LEVELS


def test_the_memory_price_counts_the_second_height_weights():
    """SKEB keeps its ramp beside NOAA's lowest levels for SPPT: one more field of every cell and level on the card."""
    from woof.hex.forecast_door import stochastic_array_ledger
    row = "mpasphys_rrfs_44c0849"
    both = stochastic_array_ledger(35879, '{"sppt": true, "skeb": true}', levels=59, table_key=row)
    assert both["member_heat_taper"] == 4*59*35879
    for words in ('{"sppt": true}', '{"sppt": true, "skeb": true, "surface_m": 500}'):
        assert "member_heat_taper" not in stochastic_array_ledger(35879, words, levels=59, table_key=row)
    assert "member_heat_taper" not in stochastic_array_ledger(35879, '{"sppt": true, "skeb": true}', levels=59)


@pytest.mark.parametrize("catalog", ["compiler-recipes.json", "compiler-recipes-cuda12.json"])
def test_the_kernel_packs_are_built_from_the_current_text(catalog):
    """The packs are compiled from the recorded texts: with an older one there, every first run compiles these kernels."""
    import woof.hex
    from pathlib import Path
    from woof.hex.cuda_backend.aot_build import catalog_path, read_catalog
    root = Path(woof.hex.__file__).parent
    text = (root / "stochastic.cu").read_text()
    assert any(row.get("source") == text for row in read_catalog(catalog_path(root / "data", catalog)))
