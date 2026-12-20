"""A Thompson graupel-hail start and its boundary carry a number and a volume
wherever they carry a mass.

Three defects (3.0.16), all of mp_physics = 38, which real.exe seeds nothing
for (WRF v4.7.1 module_initialize_real.F:4801 names THOMPSON, THOMPSONAERO
and RCON):

* graupel, which no source here publishes a number or a volume for, entered
  the first call with neither, and that call leaves every such mass at the
  scheme's largest median size, 25.4 mm, at 800 kg m-3: one-inch hail in a
  supercell's core and in a trace of graupel alike.  Cloud, rain and ice that
  arrived with no number were sized at the scheme's limits;
* the specified boundary brought cloud, rain, ice and graupel in with no
  number and no volume, on every step of the forecast;
* the first frame's reflectivity was blank, because a state without numbers
  has none to draw.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof import correct_mode
from woof.boundary_fields import (
    BOUNDARY_HYDROMETEOR_MASSES, COLD_START_SEEDED_NUMBERS,
    admissible_boundary_inventory, boundary_hydrometeor_fields,
    cold_start_number_pairs, external_scalar_fields, source_boundary_species)
from woof.config import RunConfig
from woof.ingest.microphysics_cold_start import (
    cold_start_seeded_numbers, hrrr_cold_start_preflight)

MP = 38
PAIRS = (("qc", "nc"), ("qr", "nr"), ("qi", "ni"))
MOMENTS = ("nc", "nr", "ni", "ng", "qvolg")
FIVE = BOUNDARY_HYDROMETEOR_MASSES
#: One value per source level, 100 to 1000 hPa: a low cloud.
CLOUD = [0.0, 1e-5, 2e-5, 5e-5, 2e-4, 3e-4]


def _cfg(**overrides):
    values = dict(nx=12, ny=12, nz=24, dx=3000.0, dy=3000.0, ztop=16000.0,
                  dt=15.0, run_seconds=60.0, moist=True, specified=True,
                  mp_physics=MP)
    return RunConfig(**{**values, **overrides})


def _exact(**overrides):
    return _cfg(**{**correct_mode.resolve("exact").settings, **overrides})


@pytest.fixture(autouse=True)
def _no_table_floor(monkeypatch):
    """initialize_real asks for the 674 MB hail table, which a start never
    reads (tests/test_real_init.py does the same)."""
    import woof.ingest.real as real_ingest
    monkeypatch.setattr(real_ingest, "validate_run_preparation", lambda cfg: None)


def _start(**overrides):
    from test_real_init import _analyzed_hrrr_real_init
    return _analyzed_hrrr_real_init(
        MP, shape=(12, 13), specified=True, cloud_water=CLOUD,
        init_kwargs={"boundary_species": source_boundary_species("hrrr-prs")},
        mp28_aerosol_source="synthetic", **overrides)


def test_the_seeds_are_correct_modes_and_exact_mode_has_none():
    assert MP not in COLD_START_SEEDED_NUMBERS      # real.exe's own rows
    assert cold_start_number_pairs(_cfg()) == PAIRS
    assert cold_start_number_pairs(_exact()) == ()
    assert cold_start_seeded_numbers(_cfg()) == {
        "nc": ("qc", "droplet_number_seed"),
        "nr": ("qr", "rain_number_seed"),
        "ni": ("qi", "ice_number_seed"),
        "ng": ("qg", "graupel_number_seed"),
        "qvolg": ("qg", "graupel_volume_seed")}
    assert cold_start_seeded_numbers(_exact()) == {}
    assert {"QNGRAUPEL", "QVGRAUPEL"} <= set(hrrr_cold_start_preflight(_cfg()))
    assert correct_mode.key_in_scope(
        "hydrometeor_handover_numbers", {"mp_physics": MP})
    assert "HN1" in correct_mode.in_effect(_cfg())["findings"]


def test_the_ring_carries_the_numbers_and_the_volume_of_its_masses():
    expected = (*FIVE, *MOMENTS)
    assert boundary_hydrometeor_fields(_cfg(), FIVE) == expected
    assert external_scalar_fields(_cfg(), boundary_species=FIVE)[:11] == ("qv", *expected)
    assert admissible_boundary_inventory(_cfg(), ("qv", *expected))
    assert admissible_boundary_inventory(_cfg(), ("qv", *expected, "nwfa", "nifa"))
    # A source with no hydrometeors is unchanged; exact mode keeps WRF's ring.
    assert boundary_hydrometeor_fields(_cfg(), ()) == ()
    assert boundary_hydrometeor_fields(_exact(), FIVE) == FIVE
    assert admissible_boundary_inventory(_exact(), ("qv", *FIVE))


def test_graupel_takes_this_schemes_relation_and_density():
    """WRF v4.6.1 module_mp_thompson.F:1267-1277, the driver's branch for a
    host with no graupel number or volume, transcribed in float64."""
    from woof.ingest.handover_numbers import graupel_moments
    rho = np.float64(0.7)
    mass = np.array([1e-8, 1e-6, 1e-4, 1e-3, 5e-3], np.float32)
    number, volume = graupel_moments(MP, mass, rho)
    rg, am = mass.astype(np.float64) * rho, np.pi * 400.0 / 6.0
    zans1 = np.clip(
        3.0 + 2.0 / 7.0 * (np.log10(np.maximum(1e-9, rg)) + 8.0), 2.0, 6.0)
    lam = (10.0 ** zans1 * am * 6.0 / rg) ** 0.25
    np.testing.assert_allclose(number, rg * lam ** 3 / 6.0 / am / rho, rtol=1e-6)
    np.testing.assert_allclose(volume, mass / 400.0, rtol=1e-6)
    median_mm = 3.672 / lam * 1000.0
    # Small where there is a trace, hail in a core.
    assert median_mm[0] < 1.1 and 7.5 < median_mm[3] < 8.5
    assert (np.diff(median_mm) > 0).all()
    # Inside the first call's own limits, so it changes neither.
    assert median_mm.min() > 0.05 and median_mm.max() < 25.4
    tempo = graupel_moments(900, mass, rho)
    assert (tempo[0] != number).all() and (tempo[1] != volume).all()
    tiny = graupel_moments(MP, np.array([1e-42], np.float32), rho)
    assert tiny[0][0] > 0 and tiny[1][0] > 0


def test_a_mass_only_start_has_every_number_and_the_volume():
    from woof.core.thompson_entry import R1
    from test_real_init import _analyzed_hrrr_real_init
    result, _ = _start()
    state = result.state
    for mass, number in (*PAIRS, ("qg", "ng"), ("qg", "qvolg")):
        q, n = (np.asarray(getattr(state, name)) for name in (mass, number))
        assert (q > R1).any()
        assert (n[q > R1] > 0).all(), f"{number} is zero beside {mass}"
        assert (n[~(q > 0)] == 0).all()
    # Cloud, rain and ice: aerosol-aware Thompson's, which real.exe seeds.
    thompson, _ = _analyzed_hrrr_real_init(
        28, shape=(12, 13), specified=True, cloud_water=CLOUD,
        mp28_aerosol_source="synthetic")
    for _, number in PAIRS:
        np.testing.assert_array_equal(
            np.asarray(getattr(state, number)),
            np.asarray(getattr(thompson.state, number)), err_msg=number)
    has = np.asarray(state.qg) > 1e-9
    np.testing.assert_allclose(
        (np.asarray(state.qg) / np.where(has, state.qvolg, 1))[has], 400.0, rtol=1e-5)
    closure = result.hydrometeor_initialization["cold_start_moment_closure"]
    assert closure["mp_physics"] == MP
    for key in ("graupel_number_seed", "graupel_volume_seed"):
        assert closure[key]["seeded_cells"] == int((np.asarray(state.qg) > 0).sum())
    assert result.hydrometeor_initialization["lateral_boundary_species"][:10] == [
        *FIVE, *MOMENTS]


def test_an_analysed_number_is_kept_and_only_the_missing_ones_are_filled():
    level = np.arange(6, dtype=np.float32)[:, None, None]
    nr = np.broadcast_to(3.0e3 + 10.0 * level, (6, 12, 13)).astype(np.float32).copy()
    nr[:, :, 6:] = 0.0                       # half the grid arrives without it
    from test_real_init import _analyzed_hrrr_real_init
    result, _ = _analyzed_hrrr_real_init(
        MP, shape=(12, 13), specified=True, cloud_water=CLOUD,
        mp28_aerosol_source="synthetic",
        extra_fields={"QNR": nr, "QNR_SFC": np.zeros((12, 13), np.float32)},
        init_kwargs={"boundary_species": source_boundary_species("hrrr-prs"),
                     "analyzed_number_fields": ("QNR",)})
    state_nr, state_qr = np.asarray(result.state.nr), np.asarray(result.state.qr)
    has = state_qr > 1.0e-8
    assert has[:, :, :6].any() and has[:, :, 7:].any()
    assert (state_nr[has] > 0).all()
    kept = state_nr[2][:, :6]
    assert 2.9e3 < float(kept.min()) and float(kept.max()) < 3.1e3


def test_exact_mode_starts_at_real_exes_zeros():
    result, _ = _start(**correct_mode.resolve("exact").settings)
    for number in MOMENTS:
        assert not np.asarray(getattr(result.state, number)).any(), number
    assert "cold_start_moment_closure" not in result.hydrometeor_initialization


def test_the_ring_numbers_belong_to_their_own_frames_masses():
    from woof.core.thompson_entry import R1
    from woof.ingest.lateral_bc import StateBoundaryFrames
    first, _ = _start()
    second, _ = _start()
    frames = StateBoundaryFrames(spec_bdy_width=5, spec_zone=1, relax_zone=4)
    frames.add_state(first.state)
    frames.add_state(second.state)
    interval = frames.build([0.0, 3600.0]).intervals[0]
    assert {*FIVE, *MOMENTS} <= set(interval.fields)
    mu = float(np.asarray(first.state.total_mu()).max())
    for mass, number in (*PAIRS, ("qg", "ng"), ("qg", "qvolg")):
        q = interval.fields[mass].west.value
        n = interval.fields[number].west.value
        has = q > 10.0 * R1 * mu
        assert has.any() and (n[has] > 0).all(), number


def _ring_tables(names):
    nz, n, width = 3, 40, 5
    shapes = {"west": (nz, n, width), "east": (nz, n, width),
              "south": (nz, width, n), "north": (nz, width, n)}
    tables = {}
    for side, shape in shapes.items():
        along = np.arange(n, dtype=np.float32)
        profile = 1e-3 * (1.0 + 0.5 * np.sin(along / 3.0)) * (along > 4)
        q = np.broadcast_to(profile[None, :, None] if side in ("west", "east")
                            else profile[None, None, :], shape).astype(np.float32).copy()
        for name, scale in names.items():
            tables[name, side, "value"] = (q * scale).astype(np.float32)
            tables[name, side, "tendency"] = (q * scale * 1e-4).astype(np.float32)
    return shapes, tables


def test_the_hold_cuts_the_volume_with_its_mass_and_leaves_nssls_alone():
    from woof.ingest.lateral_bc import hold_hydrometeor_ring_envelope
    for number in ("ng", "qng"):
        shapes, tables = _ring_tables(
            {"qg": 1.0, number: 2.0e5, "qvolg": 1.0 / 400.0})
        before = {key: value.copy() for key, value in tables.items()}
        hold_hydrometeor_ring_envelope(
            lambda name, side, item: tables[name, side, item],
            ("qg", number, "qvolg"), 3600.0, 4, np)
        for side in shapes:
            q, volume = tables["qg", side, "value"], tables["qvolg", side, "value"]
            assert (q < 0.95 * before["qg", side, "value"])[q > 0].any()
            if number == "qng":
                np.testing.assert_array_equal(volume, before["qvolg", side, "value"])
                continue
            has = q > 0
            np.testing.assert_allclose(
                (volume / np.where(has, q, 1))[has], 1 / 400.0, rtol=1e-4)
            assert (volume[~has] == 0).all()


def test_a_ring_graupel_number_cancelled_to_zero_is_closed_with_its_volume():
    """The step that ends on a forcing record (lateral_bc._ring_at_record_end)."""
    from woof.ingest import lateral_bc
    nz, ny, nx = 3, 6, 6
    zeros = lambda: np.zeros((nz, ny, nx), np.float32)
    state = SimpleNamespace(
        qg=zeros(), ng=zeros(), qvolg=zeros(),
        alt=np.full((nz, ny, nx), 1.0 / 1.1, np.float32),
        p=np.full((nz, ny, nx), 8.5e4, np.float32),
        thp=zeros(), thb=np.full(nz, 300.0, np.float32))
    state.qg[2, 0, 3] = 1.0e-4
    state.qg[2, 3, 3] = 1.0e-4               # interior: the scheme's
    cfg = SimpleNamespace(spec_zone=1, mp_physics=MP)
    lateral_bc.close_ring_numbers(state, cfg, (("qg", "ng"),))
    assert state.ng[2, 0, 3] > 0 and state.ng[2, 3, 3] == 0
    np.testing.assert_allclose(state.qvolg[2, 0, 3], 1.0e-4 / 400.0, rtol=1e-5)


def test_a_start_on_an_earlier_preparation_is_refused(tmp_path):
    from woof.prepared_single_domain_forecast import refuse_ring_without_numbers
    fields = ["mu", "phi", *FIVE, "qv", "theta", "u", "v", "nwfa", "nifa"]
    reader = SimpleNamespace(header={"metadata": {"lbc": {
        "intervals": [{"fields": fields}]}}})
    with pytest.raises(ValueError) as refused:
        refuse_ring_without_numbers(_cfg(), reader, source="hrrr",
                                    prepared_root=tmp_path)
    for text in ("nc (of qc), nr (of qr), ni (of qi)", "mp_physics = 38",
                 "woof prep --source hrrr"):
        assert text in str(refused.value)
    # The loader knows the inventory, so the refusal is the one that names it.
    assert admissible_boundary_inventory(_cfg(), ("qv", *FIVE, "nwfa", "nifa"))
    refuse_ring_without_numbers(_exact(), reader, source="hrrr",
                                prepared_root=tmp_path)
    fields += list(MOMENTS)
    refuse_ring_without_numbers(_cfg(), reader, source="hrrr",
                                prepared_root=tmp_path)


def test_a_resume_keeps_the_boundary_its_checkpoint_ran_on(tmp_path, monkeypatch):
    from dataclasses import dataclass
    from woof.core.tempo import adopt_checkpoint_generation
    from woof.io import restart

    @dataclass(frozen=True)
    class Domain:
        run: RunConfig

    @dataclass(frozen=True)
    class Experiment:
        domains: tuple

    experiment = Experiment((Domain(_cfg()),))
    for stored, expected in (
            ({"mp_physics": MP}, False),
            ({"mp_physics": MP, "hydrometeor_handover_numbers": True}, True)):
        monkeypatch.setattr(restart, "read_restart_header",
                            lambda path, stored=stored: {"config": stored})
        kept = adopt_checkpoint_generation(experiment, tmp_path / "c.npz")
        assert kept.domains[0].run.hydrometeor_handover_numbers is expected
        assert (kept is experiment) is expected
    # The echo of the resumed configuration is the one the checkpoint wrote.
    assert "hydrometeor_handover_numbers" not in restart.configuration_echo(_exact())


def test_the_first_frame_is_zero_only_where_the_start_has_no_numbers():
    from woof.core.refl import analysis_refl_10cm
    state = SimpleNamespace(qv=np.full((4, 2, 2), 0.01, np.float32))
    frame = analysis_refl_10cm(state, _exact())
    np.testing.assert_array_equal(frame, np.zeros((4, 2, 2), np.float32))


@requires_gpu
def test_the_device_closure_gives_the_host_closures_numbers():
    import cupy as cp
    host, _ = _start()
    device, _ = _start(state_backend="cuda")
    for _, number in PAIRS:
        np.testing.assert_array_equal(
            cp.asnumpy(getattr(device.state, number)),
            np.asarray(getattr(host.state, number)), err_msg=number)
    for moment in ("ng", "qvolg"):
        assert np.asarray(getattr(host.state, moment)).any()
        np.testing.assert_allclose(
            cp.asnumpy(getattr(device.state, moment)),
            np.asarray(getattr(host.state, moment)), rtol=3e-7, err_msg=moment)


@requires_gpu
def test_the_relation_is_the_ports_own_for_a_scheme_with_no_graupel_number():
    """The kernel that diagnoses aerosol-aware Thompson's graupel number, in
    the WRF routine both schemes are (mp_gt_driver)."""
    import cupy as cp
    from woof.core.thompson_aerosol_state import launch_aa_graupel_number_init
    from woof.ingest.handover_numbers import graupel_moments
    q = cp.asarray(np.geomspace(1e-9, 1e-2, 40).astype(np.float32).reshape(40, 1, 1))
    t, p, qv = (cp.full_like(q, value) for value in (265.0, 6.0e4, 2.0e-3))
    kernel = cp.zeros_like(q)
    launch_aa_graupel_number_init(q, t, p, qv, kernel)
    number, _ = graupel_moments(MP, q, 0.622 * p / (287.04 * t * (qv + 0.622)))
    np.testing.assert_allclose(cp.asnumpy(number), cp.asnumpy(kernel), rtol=1e-5)


CORE, TRACE = slice(10, 14), slice(16, 20)


def _graupel_over_a_column(cp, *, closed):
    """A storm core and a trace above it, as an analysis hands them over."""
    from woof.ingest.handover_numbers import close_numbers
    from test_restart import _physics_state
    state, cfg, _ = _physics_state(
        cp, mp_physics=MP, nz=24, ztop=14000.0, dt=2.0, sf_sfclay_physics=91)
    for name in ("qc", "qr", "qi", "qs", "nc", "nr", "ni", "qg", "ng", "qvolg"):
        getattr(state, name)[...] = 0.0
    state.qg[CORE], state.qg[TRACE] = 3.0e-3, 1.0e-7
    if closed:
        close_numbers(MP, {"qg": state.qg}, {"ng": state.ng, "qvolg": state.qvolg},
                      rho=1.0 / state.alt, temperature=lambda idx: idx[0])
    return state, cfg


def _sizes(cp, state):
    """Median volume diameter (mm) of the core and the trace, core density."""
    from woof.core.thompson_aerosol_launch import hail_aware_scope
    from woof.core.thompson_aerosol_state import launch_hail_size
    density, mvd = cp.zeros_like(state.qg), cp.zeros_like(state.qg)
    with hail_aware_scope(True):
        launch_hail_size(state.qg, state.ng, state.qvolg, density, mvd)
    inner = (slice(None), slice(1, -1), slice(1, -1))
    return tuple(float(cp.median(field[levels][inner])) for field, levels in (
        (mvd, CORE), (mvd, TRACE), (density, CORE)))


@requires_gpu
def test_the_first_call_made_every_graupel_mass_inch_hail_and_no_longer_does():
    import cupy as cp
    from woof.core.microphysics import apply, microphysics_init
    for closed in (False, True):
        state, cfg = _graupel_over_a_column(cp, closed=closed)
        microphysics_init(state, cfg)
        apply(state, cfg, cfg.dt)
        core, trace, density = _sizes(cp, state)
        if closed:
            assert 8.0 < core < 13.0 and 1.0 < trace < 2.6, (core, trace)
            np.testing.assert_allclose(density, 400.0, rtol=0.02)
        else:
            # What exact mode keeps: module_mp_thompson.F's end-of-call bound.
            assert min(core, trace) > 25.0 and density > 780.0, (core, trace, density)


@requires_gpu
def test_the_first_frame_draws_the_analysed_storm():
    import cupy as cp
    from woof.core.refl import analysis_refl_10cm
    state, cfg = _graupel_over_a_column(cp, closed=True)
    frame = cp.asnumpy(analysis_refl_10cm(state, cfg))
    assert 45.0 < frame[CORE].max() < 75.0, frame[CORE].max()
    assert frame[TRACE].max() < 25.0, frame[TRACE].max()
    exact = replace(cfg, **correct_mode.resolve("exact").settings)
    assert not cp.asnumpy(analysis_refl_10cm(state, exact)).any()
