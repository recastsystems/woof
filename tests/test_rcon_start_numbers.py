"""An RCON start and its boundary ring carry a number wherever they carry a mass.

Defect (3.0.16 and earlier): real.exe seeds the cloud, rain and ice numbers of
THOMPSON, THOMPSONAERO and RCON_MP_SCHEME where a mass arrives without one
(WRF v4.7.1 dyn_em/module_initialize_real.F:4801-4852), but the table of
real.exe's rows named mp_physics 8 and 28 only.  An RCON (mp_physics = 29)
start held every cloud, rain and ice mass with a zero number (1,248 of 1,248
mass cells of the unit start below), and its specified ring brought the masses
in with none, so RCON's first call sized them at its limits.  A preparation
made before the fix is refused where a forecast starts on it.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof import correct_mode
from woof.boundary_fields import (
    BOUNDARY_HYDROMETEOR_MASSES, COLD_START_SEEDED_NUMBERS,
    admissible_boundary_inventory, boundary_hydrometeor_fields,
    cold_start_number_pairs, external_scalar_fields, source_boundary_species)
from woof.config import RunConfig
from woof.ingest.handover_numbers import handover_number_pairs
from woof.ingest.microphysics_cold_start import cold_start_seeded_numbers

PAIRS = (("qc", "nc"), ("qr", "nr"), ("qi", "ni"))
NUMBERS = tuple(number for _, number in PAIRS)
FIVE = BOUNDARY_HYDROMETEOR_MASSES
MODES = ("correct", "exact")
#: One value per source level, 100 to 1000 hPa: a low cloud.
CLOUD = [0.0, 1e-5, 2e-5, 5e-5, 2e-4, 3e-4]
#: An analysis that carries its own aerosol, so no climatology or table is
#: opened by the start.
AEROSOL = {"QNWFA": np.float32(5.0e8), "QNIFA": np.float32(1.0e6),
           "QNWFA_SFC": np.float32(5.0e8), "QNIFA_SFC": np.float32(1.0e6)}


def _cfg(mode="correct", **overrides):
    values = dict(nx=12, ny=12, nz=8, dx=3000.0, dy=3000.0, ztop=16000.0,
                  dt=15.0, run_seconds=60.0, moist=True, specified=True,
                  mp_physics=29)
    return RunConfig(**{**values, **correct_mode.resolve(mode).settings,
                        **overrides})


@pytest.mark.parametrize("mode", MODES)
def test_rcon_is_one_of_real_exes_rows_in_every_mode(mode):
    cfg = _cfg(mode)
    assert COLD_START_SEEDED_NUMBERS[29] == PAIRS
    assert cold_start_number_pairs(cfg) == PAIRS
    assert handover_number_pairs(29, cfg) == PAIRS
    assert cold_start_seeded_numbers(cfg) == {
        "nc": ("qc", "droplet_number_seed"),
        "nr": ("qr", "rain_number_seed"),
        "ni": ("qi", "ice_number_seed")}


@pytest.mark.parametrize("mode", MODES)
def test_rcons_ring_carries_the_numbers_of_its_masses(mode):
    cfg = _cfg(mode)
    expected = (*FIVE, *NUMBERS)
    assert boundary_hydrometeor_fields(cfg, FIVE) == expected
    assert external_scalar_fields(cfg, boundary_species=FIVE) == ("qv", *expected)
    assert admissible_boundary_inventory(cfg, ("qv", *expected))
    # A preparation sealed before 3.0.17 holds the masses alone: a known
    # inventory, refused where a forecast starts on it (below), so a resume
    # keeps the boundary its checkpoint ran on.
    assert admissible_boundary_inventory(cfg, ("qv", *FIVE))
    # A source with no hydrometeors is unchanged.
    assert external_scalar_fields(cfg) == ("qv",)


def _start(mp_physics, mode):
    from test_real_init import _analyzed_hrrr_real_init
    return _analyzed_hrrr_real_init(
        mp_physics, shape=(12, 13), specified=True, cloud_water=CLOUD,
        extra_fields=AEROSOL,
        init_kwargs={"boundary_species": source_boundary_species("hrrr-prs"),
                     "analyzed_number_fields": ("QNWFA", "QNIFA")},
        **correct_mode.resolve(mode).settings)


@pytest.mark.parametrize("mode", MODES)
def test_an_rcon_start_takes_real_exes_numbers(mode):
    """A mass-only start: RCON's numbers are aerosol-aware Thompson's, bit
    for bit, since real.exe seeds both with the same make_ functions."""
    rcon, _ = _start(29, mode)
    thompson, _ = _start(28, mode)
    for mass, number in PAIRS:
        q = np.asarray(getattr(rcon.state, mass))
        n = np.asarray(getattr(rcon.state, number))
        assert (q > 0).any()
        assert int(((q > 0) & (n <= 0)).sum()) == 0, f"{number} is zero beside {mass}"
        assert (n[q == 0] == 0).all()
        np.testing.assert_array_equal(n, np.asarray(getattr(thompson.state, number)))
    closure = rcon.hydrometeor_initialization["cold_start_moment_closure"]
    assert closure["mp_physics"] == 29
    assert closure["written_state_fields"] == list(NUMBERS)
    assert rcon.hydrometeor_initialization["lateral_boundary_species"] == [
        *FIVE, *NUMBERS]


def _reader(*interval_fields):
    intervals = [{"fields": sorted(fields)} for fields in interval_fields]
    return SimpleNamespace(header={"metadata": {"lbc": {"intervals": intervals}}})


DYNAMICS = ("mu", "phi", "theta", "u", "v", "qv")


def test_a_preparation_made_before_the_fix_is_refused_at_the_start():
    from woof.prepared_single_domain_forecast import (
        refuse_ring_without_numbers, refuse_start_without_ring_numbers)
    cfg = _cfg()
    root = Path("prepared-root")
    old = _reader((*DYNAMICS, *FIVE), (*DYNAMICS, *FIVE))
    with pytest.raises(ValueError) as refused:
        refuse_ring_without_numbers(cfg, old, source="hrrr", prepared_root=root)
    text = str(refused.value)
    assert "was made before 3.0.17" in text
    assert "nc (of qc), nr (of qr), ni (of qi)" in text
    assert "mp_physics = 29" in text
    assert "woof prep --source hrrr" in text
    inputs = SimpleNamespace(
        experiment=SimpleNamespace(root=SimpleNamespace(run=cfg)),
        domains=(SimpleNamespace(cache_reader=old),), source="hrrr",
        prepared_root=root)
    with pytest.raises(ValueError, match="before 3.0.17"):
        refuse_start_without_ring_numbers(inputs)
    # Exact mode seeds them too: real.exe's own rows.
    with pytest.raises(ValueError, match="before 3.0.17"):
        refuse_ring_without_numbers(_cfg("exact"), old, source="hrrr",
                                    prepared_root=root)
    # Nothing it holds changes: a ring with no hydrometeor, and a new one.
    refuse_ring_without_numbers(cfg, _reader(DYNAMICS), source="hrrr",
                                prepared_root=root)
    refuse_ring_without_numbers(cfg, _reader((*DYNAMICS, *FIVE, *NUMBERS)),
                                source="hrrr", prepared_root=root)
    # TEMPO's refusal still names the release that fixed it.
    with pytest.raises(ValueError, match="before 3.0.16"):
        refuse_ring_without_numbers(_cfg(mp_physics=900), old, source="hrrr",
                                    prepared_root=root)


def test_rcons_first_frame_reflectivity_stays_wrfs_initial_zero():
    """RCON fills REFL_10CM inside its own step (module_mp_rcon.F), so the
    analysis frame is WRF's initialized zero; the seeded numbers do not
    change that."""
    from woof.core.refl import analysis_refl_10cm
    shape = (8, 5, 6)
    state = SimpleNamespace(
        qv=np.full(shape, 1e-3, np.float32),
        **{name: np.full(shape, 1e-4, np.float32) for name in FIVE},
        **{name: np.full(shape, 1e5, np.float32) for name in NUMBERS})
    cfg = SimpleNamespace(mp_physics=29, gsd_diagnostics=1, do_radar_ref=True)
    frame = analysis_refl_10cm(state, cfg, shape=shape, array_module=np)
    assert frame.shape == shape and frame.dtype == np.float32
    assert not frame.any()


def test_the_preparation_prices_rcons_three_closed_numbers():
    """The card's closure holds three candidate number arrays for RCON, as for
    aerosol-aware Thompson; unpriced, a large RCON start could be admitted
    onto a card it does not fit."""
    from dataclasses import replace
    from woof.ingest import preparation_price as pp
    from test_preparation_price import _cfg as _price_cfg
    inventory = pp.SourceInventory(1, 1, 1, device_real_columns=True)
    cfg = replace(_price_cfg(800, 600, 50), mp_physics=29)
    terms = pp._build(cfg, inventory)
    cells = cfg.nx * cfg.ny * cfg.nz
    # Three float32 number arrays over the grid on the device REAL route
    # (temperature and pressure already resident), plus the bounded chunks.
    assert terms["setup_residual"] >= 4 * 3 * cells + 112 * min(cells, 1048576)


@pytest.mark.parametrize("strict", (False, True))
def test_a_plain_run_counts_its_drops_and_a_strict_one_keeps_wrfs_words(monkeypatch, strict):
    """Several processes may each take all droplets of a level; the debt went to the next cloud there, and below -38 C to
    the crystals (rcon_generated.cuh, after WRF's lines 3032 and 4013)."""
    from woof import numerics
    from woof.core import kernels
    monkeypatch.setattr(numerics, "is_strict", lambda: strict)
    text = kernels.module_source("rcon")
    assert text.count("#ifdef RCON_COUNTS_ITS_DROPS") == 2
    assert ("#define RCON_COUNTS_ITS_DROPS 1" in text) is not strict
