"""Smoke, dust and gases lifted by a cumulus scheme's storms (WRF v4.7.1 grelldrvct)."""

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof import chem_table
from woof.core import chem_context, chem_convective
from woof.verify.chem_oracle import ORACLE_ROOT, load

ROOT = ORACLE_ROOT / "smoke" / "convective"
#: WRF's dissolved fractions in the oracle's species order (sulf, dms, msa,
#: p25, bc1, bc2, oc1, oc2, dust 1-5, sea salt 1-4, p10); so2 is left out
#: (convective_prelude.inc says why).
NAMES = ("so2", "sulf", "dms", "msa", "p25", "bc1", "bc2", "oc1", "oc2", "dust_1", "dust_2",
         "dust_3", "dust_4", "dust_5", "seas_1", "seas_2", "seas_3", "seas_4", "p10")


def _cfg(**over):
    return SimpleNamespace(**{"chem_sets": "gocart_simple", "chem_sources": "", "cu_physics": 1,
                              "chem_conv_tr": 1, **over})


def test_a_cumulus_scheme_brings_the_transport_to_every_species():
    table = chem_table.load(_cfg())
    keys = [key for key, _module in chem_context.chem_processes(table)]
    assert keys.index("settling.gocart") < keys.index("convection.grell") < keys.index("chem.sulfur")
    assert chem_convective.rows(table) == table.transported
    for off in ({"cu_physics": 0}, {"chem_conv_tr": 0}):
        plain = chem_table.load(_cfg(**off))
        assert "convection.grell" not in plain.processes
        # The species table is the same one: nothing of a run without storms moves.
        assert plain.identity == table.identity


def test_the_dissolved_fractions_are_wrf_s():
    table = chem_table.load(_cfg())
    fraction, henry = chem_convective.scavenged([table.row(name) for name in NAMES], True)
    assert fraction.tolist() == pytest.approx(
        [0, 1, 0, 0, .5, 0, .8, 0, .8, .5, .5, .5, .5, .5, 1, 1, 1, 1, .5])
    assert henry[:2].tolist() == pytest.approx([1.2, 3100.0]) and not henry[2:].any()
    fraction, henry = chem_convective.scavenged([table.row(name) for name in NAMES], False)
    assert not fraction.any() and not henry.any()


def test_the_rain_window_is_wrf_s():
    flags = [chem_convective.window(60.0 * n, 60.0, 1800.0) for n in range(90)]
    assert [first for first, _close in flags] == [n < 30 for n in range(90)]
    assert [n for n, (_first, close) in enumerate(flags) if close] == [29, 59, 89]


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("name", ("nz39", "nz59"))
@pytest.mark.parametrize("scavenging", (0, 1))
def test_the_transport_is_wrf_s(name, scavenging):
    import cupy as cp

    case = load(ROOT)[name]
    table = chem_table.load(_cfg())
    fraction, henry = chem_convective.scavenged([table.row(n) for n in NAMES], bool(scavenging))
    henry[:] = 0        # the oracle's so2 is an undissolved gas
    start = case["chem"].transpose(3, 1, 2, 0)
    wrf = case[f"after_scav{scavenging}"].transpose(3, 1, 2, 0)
    met = {key: cp.asarray(case[key].transpose(1, 2, 0).copy()) for key in ("t", "qv", "p", "u", "v")}
    nz, ny, nx = met["t"].shape
    fields = [cp.asarray(row.copy()) for row in start]
    chem_convective.transport(
        fields, rate=cp.asarray((case["rain"] / case["dt"]).T.copy()),
        surface_z=cp.asarray(case["surface_z"].T.copy()),
        # Five columns a launch, so the slices are walked too.
        work=cp.full((chem_convective.WORK_VOLUMES * nz * 5,), cp.nan, dtype=cp.float32),
        dt=float(case["dt"]), fraction=fraction, henry=henry, **met)
    got = np.stack([cp.asnumpy(field) for field in fields])
    moved = np.abs(wrf - start).max(axis=(0, 1, 2)) > 0
    assert moved.sum() == 22 and not moved[[6, 19]].any()    # no rain, and a capped column
    np.testing.assert_array_equal(got[..., ~moved], start[..., ~moved])
    # WRF's single-precision heights differ from the card's in the last bits
    # (logf), so the words are compared through each species' own change.
    change = np.abs(wrf - start).max(axis=1, keepdims=True)
    error = np.abs(got - wrf) / np.maximum(change, 1e-6 * np.abs(start).max(axis=1, keepdims=True))
    assert float(error[..., moved].max()) < 2e-3
    np.testing.assert_allclose(got, wrf, rtol=2e-4, atol=1e-7)


@pytest.mark.gpu
@requires_gpu
def test_the_rain_rate_is_the_step_s_then_the_window_s():
    import cupy as cp
    from woof.core.kernels import get_kernel

    kernel = get_kernel("chem_convective", "chem_convective_rain")
    rain = cp.zeros((1, 2), cp.float32)
    planes = [cp.zeros((1, 2), cp.float32) for _ in range(4)]
    rates, fell = [], [0.0, 0.1, 0.2, 0.0, 0.4, 0.4, 0.0, 0.0, 0.1]
    for n, amount in enumerate(fell):
        rain += cp.asarray([[amount, 0.0]], cp.float32)
        first, close = chem_convective.window(60.0 * n, 60.0, 180.0)
        kernel((1,), (128,), (rain, *planes, np.float32(60), np.int32(n == 0), np.int32(first),
                              np.int32(close), np.int32(2)))
        rates.append(cp.asnumpy(planes[2])[0].tolist())
    assert [row[1] for row in rates] == [0.0] * 9
    assert [row[0] * 180 for row in rates] == pytest.approx(
        [0.0, 0.3, 0.3, 0.3, 0.3, 0.8, 0.8, 0.8, 0.1], abs=1e-5)
