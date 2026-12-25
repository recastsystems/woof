"""moist_adv_opt and scalar_adv_opt 3 and 4 against WRF 4.7.1's own advect_scalar_weno and advect_scalar_wenopd.

``tools/weno_scalar_wrf471_oracle/native.json`` holds the SHA-256 of what the unmodified Fortran gives on fifteen
cases: real 3 km weather inside a domain, at open, specified and mixed edges, over steep terrain, with extreme map
factors, a sharp moisture edge with the limiter at work, tracers down to the smallest binary32 number, a smooth wave.
Each case has the tendency, the tendency of a backward step and every face flux.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "weno_scalar_wrf471_oracle"
if str(TOOL) not in sys.path:
    sys.path.insert(0, str(TOOL))

import weno_scalar_oracle as oracle  # noqa: E402

NATIVE = json.loads((TOOL / "native.json").read_text(encoding="utf-8"))
ROWS = {f"{case.name}-{kind}-{field}": (case, kind, field) for case, kind, field, _ in oracle.rows()}


def test_every_case_has_its_native_words_and_the_reference_is_defined():
    assert set(NATIVE["rows"]) == set(ROWS) and len(ROWS) == 45
    for name, row in NATIVE["rows"].items():
        # A copy that also stores its fluxes, an -O2 build and one with signalling NaN in every local give the same
        # words, and so does any pair of advection orders in the namelist: WRF fixes both stencils at five here.
        assert all(value for key, value in row.items() if key.endswith("_same") or key.startswith(("taps_", "undefined_"))), name
        assert row["nonfinite"] == 0
    # The limiter works at every kind of edge and with map factors.
    for case in ("map_factor_extremes", "steep_terrain_patches", "open_edge_patches", "stripes_specified"):
        assert min(NATIVE["rows"][f"{case}-wenopd-scalar_pd"]["faces_the_limiter_cut"].values()) > 200, case


@pytest.mark.parametrize("name", ROWS)
def test_the_strict_kernel_text_gives_wrfs_words(name):
    """The text ``GPUWM_WRF_EXACT=1`` compiles, by the host's compiler: every tendency and flux word is WRF's.

    On the first form of these kernels option 3 (and theta with 3 or 4) differed in every third-order face:
    advect_scalar_weno writes them as two products, advect_scalar as one quotient by 12.
    """
    if oracle.processor_library("weno_scalar") is None:
        pytest.skip("no host C++ compiler")
    case, kind, field = ROWS[name]
    tendency, fluxes = oracle.processor_words(case, kind, field)
    backward, _ = oracle.processor_words(case, kind, field, backward=True)
    got = {"tendency": tendency, "backward": backward, **{f"flux_{k}": v for k, v in fluxes.items()}}
    expected = NATIVE["rows"][name]["sha256"]
    assert {k: oracle.digest(case, k, v) for k, v in got.items()} == {k: expected[k] for k in got}


@pytest.mark.gpu
@pytest.mark.parametrize("name", ROWS)
def test_the_plain_form_stays_beside_wrf(name):
    """The binary32 text a plain run compiles, on a card, against the strict words above."""
    cp = pytest.importorskip("cupy")
    if oracle.processor_library("weno_scalar") is None:
        pytest.skip("no host C++ compiler")
    case, kind, field = ROWS[name]
    exact, exact_fluxes = oracle.processor_words(case, kind, field)
    with oracle.binary32_text():
        got, fluxes = oracle.engine_words(case, kind, field, plain32=True)
    assert np.isfinite(got).all()
    size = np.sqrt(np.mean(exact.astype(np.float64) ** 2))
    assert np.sqrt(np.mean((got.astype(np.float64) - exact) ** 2)) <= 1e-4 * size          # measured: 5e-5 at the most (theta at open edges)
    for key, value in fluxes.items():
        mask = oracle.owned_faces(case, key)
        native = exact_fluxes[key][mask].astype(np.float64)
        whole = exact_fluxes[key[0]][mask].astype(np.float64)
        assert np.abs(value[mask] - native).max() <= 1e-5 * max(np.abs(native).max(), np.abs(whole).max())
