"""A TEMPO start and its boundary ring carry a number wherever they carry a mass.

Four defects (3.0.16), all of TEMPO (mp_physics = 900):

* the cold-start closure that gives Thompson a number for every analysed
  cloud, rain or ice mass left TEMPO out, so a cloud that arrived with no
  droplet number was sized at TEMPO's limit, 100 um droplets, and rained out
  in minutes (a pressure-level HRRR start has no numbers at all);
* the specified boundary brought the source's cloud, rain and ice masses in
  with no number, on every step of the forecast;
* graupel, which no source publishes a number for, started at one 5 mm median
  size whatever its mass, so the trace graupel of an HRRR winter stratus read
  as hail of 10 mm and more over 15 % of the domain, and came through the
  boundary with neither number nor volume, as 10-26 mm hail along the edge;
* a column with no aerosol beside columns that have some ran the forecast at
  TEMPO's floor: the profile TEMPO makes for such a column is overwritten from
  the host's zero column two lines later.
"""
from dataclasses import replace

import numpy as np
import pytest

from conftest import requires_gpu
from woof import correct_mode
from woof.boundary_fields import (
    BOUNDARY_HYDROMETEOR_MASSES, admissible_boundary_inventory,
    boundary_hydrometeor_fields, cold_start_number_pairs,
    external_scalar_fields, source_boundary_species)
from woof.config import RunConfig
from woof.ingest.microphysics_cold_start import (
    cold_start_seeded_numbers, hrrr_cold_start_preflight)

PAIRS = (("qc", "nc"), ("qr", "nr"), ("qi", "ni"))
#: What the ring carries beside the five masses: graupel's volume last.
MOMENTS = ("nc", "nr", "ni", "ng", "volg")
FIVE = BOUNDARY_HYDROMETEOR_MASSES
#: One value per source level, 100 to 1000 hPa: a low cloud.
CLOUD = [0.0, 1e-5, 2e-5, 5e-5, 2e-4, 3e-4]


def _cfg(**overrides):
    values = dict(nx=12, ny=12, nz=8, dx=3000.0, dy=3000.0, ztop=16000.0,
                  dt=15.0, run_seconds=60.0, moist=True, specified=True,
                  mp_physics=900)
    return RunConfig(**{**values, **overrides})


def _exact(**overrides):
    return _cfg(**{**correct_mode.resolve("exact").settings, **overrides})


def test_tempo_takes_thompsons_three_seeds_in_correct_mode_only():
    assert cold_start_number_pairs(_cfg()) == PAIRS
    assert cold_start_number_pairs(_exact()) == ()
    assert cold_start_seeded_numbers(_cfg()) == {
        "nc": ("qc", "droplet_number_seed"),
        "nr": ("qr", "rain_number_seed"),
        "ni": ("qi", "ice_number_seed"),
        "ng": ("qg", "graupel_number_seed"),
        "volg": ("qg", "graupel_volume_seed")}
    assert cold_start_seeded_numbers(_exact()) == {}
    assert "QNCLOUD" in hrrr_cold_start_preflight(_cfg())
    # GFS v17's TEMPO carries no droplet number.
    gfs = _cfg(tempo_profile="gfs_v17", tempo_hailhyperaware=False)
    assert cold_start_number_pairs(gfs) == PAIRS[1:]
    assert set(cold_start_seeded_numbers(gfs)) == {"nr", "ni"}
    assert boundary_hydrometeor_fields(gfs, FIVE) == (*FIVE, "nr", "ni")
    # real.exe's own rows do not depend on the mode.
    for mode in ("correct", "exact"):
        on = correct_mode.resolve(mode).settings
        assert cold_start_number_pairs(_cfg(mp_physics=28, **on)) == PAIRS
        assert cold_start_number_pairs(_cfg(mp_physics=8, **on)) == PAIRS[1:]


def test_tempos_ring_carries_the_numbers_of_its_masses():
    cfg = _cfg()
    expected = (*FIVE, *MOMENTS)
    assert boundary_hydrometeor_fields(cfg, FIVE) == expected
    assert external_scalar_fields(cfg, boundary_species=FIVE) == ("qv", *expected)
    assert admissible_boundary_inventory(cfg, ("qv", *expected))
    # A source with no hydrometeors is unchanged; exact mode keeps WRF's ring.
    assert external_scalar_fields(cfg) == ("qv",)
    assert boundary_hydrometeor_fields(_exact(), FIVE) == FIVE
    assert admissible_boundary_inventory(_exact(), ("qv", *FIVE))


def test_hn1_is_in_force_on_tempo():
    values = {"mp_physics": 900}
    assert correct_mode.key_in_scope("hydrometeor_handover_numbers", values)
    assert "HN1" in correct_mode.in_effect(_cfg())["findings"]
    assert "HN1" not in correct_mode.uncorrected(_cfg())


def _start(**overrides):
    from test_real_init import _analyzed_hrrr_real_init
    return _analyzed_hrrr_real_init(
        900, shape=(12, 13), specified=True, cloud_water=CLOUD,
        init_kwargs={"boundary_species": source_boundary_species("hrrr-prs")},
        **overrides)


def test_a_mass_only_start_gives_tempo_real_exes_numbers():
    """No analysed number at all: the pressure-level HRRR, RAP, GFS case."""
    from woof.core.thompson_entry import R1, droplet_mean_diameter_m
    result, _ = _start()
    state = result.state
    for mass, number in PAIRS:
        q, n = (np.asarray(getattr(state, name)) for name in (mass, number))
        has = q > R1
        assert has.any()
        assert (n[has] > 0).all(), f"{number} is zero beside {mass}"
        assert (n[~(q > 0)] == 0).all()
    qc, nc = np.asarray(state.qc), np.asarray(state.nc)
    rho = 1.0 / np.asarray(result.total_specific_volume)
    has = qc > 1.0e-6
    diameter = droplet_mean_diameter_m(qc[has] * rho[has], nc[has] * rho[has])
    # No aerosol yet, over land: real.exe's 11 um continental droplets, not
    # the 100 um TEMPO's first call gives a cloud with no number.
    assert float(diameter.max()) < 20.0e-6
    closure = result.hydrometeor_initialization["cold_start_moment_closure"]
    assert closure["mp_physics"] == 900
    assert closure["written_state_fields"] == ["nc", "nr", "ni"]
    assert result.hydrometeor_initialization["lateral_boundary_species"] == [
        *FIVE, *MOMENTS]
    for key, name in (("graupel_number_seed", "ng"), ("graupel_volume_seed", "volg")):
        assert closure[key]["seeded_cells"] == int((np.asarray(state.qg) > 0).sum())
        assert (np.asarray(getattr(state, name)) > 0).sum() == closure[key]["seeded_cells"]


def test_graupel_takes_tempos_own_single_moment_sizes_not_one_5_mm_stone():
    """module_mp_tempo_main.F90 graupel_check_and_update, the branch for a
    host with no graupel number, transcribed in float64."""
    from woof.ingest.handover_numbers import graupel_moments
    rho = np.float64(1.1)
    mass = np.array([1e-8, 1e-6, 1e-5, 1e-4, 1e-3], np.float32)
    number, volume = graupel_moments(900, mass, rho)
    rg, am = mass.astype(np.float64) * rho, np.pi * 500.0 / 6.0
    zans1 = 3.4 + 2.0 / 7.0 * (np.log10(np.maximum(1e-9, rg)) + 8.0)
    n0 = np.clip(10.0 ** zans1, 1e2, 1e6)
    lam = (n0 * am * 6.0 / rg) ** 0.25
    np.testing.assert_allclose(number, rg * lam ** 3 / 6.0 / am / rho, rtol=1e-6)
    np.testing.assert_allclose(volume, mass / 500.0, rtol=1e-6)
    median_mm = 3.672 / lam * 1000.0
    assert 0.7 < median_mm[0] < 0.9 and 2.7 < median_mm[2] < 3.1
    assert (np.diff(median_mm) > 0).all()
    # A mass near the bottom of FP32 still carries both.
    tiny = graupel_moments(900, np.array([1e-42], np.float32), rho)
    assert tiny[0][0] > 0 and tiny[1][0] > 0


def test_the_hold_keeps_ring_graupel_at_its_own_density():
    """lbc_hydrometeor_envelope_km cuts a ring mass that is not wide enough;
    its number and its volume are cut with it."""
    from woof.ingest.lateral_bc import hold_hydrometeor_ring_envelope
    nz, n, width = 3, 40, 5
    shapes = {"west": (nz, n, width), "east": (nz, n, width),
              "south": (nz, width, n), "north": (nz, width, n)}
    tables = {}
    for side, shape in shapes.items():
        along = np.arange(n, dtype=np.float32)
        profile = 1e-3 * (1.0 + 0.5 * np.sin(along / 3.0)) * (along > 4)
        q = np.broadcast_to(profile[None, :, None] if side in ("west", "east")
                            else profile[None, None, :], shape).astype(np.float32).copy()
        for name, scale in (("qg", 1.0), ("ng", 2.0e5), ("volg", 1.0 / 400.0)):
            tables[name, side, "value"] = (q * scale).astype(np.float32)
            tables[name, side, "tendency"] = (q * scale * 1e-4).astype(np.float32)
    before = {side: tables["qg", side, "value"].copy() for side in shapes}
    hold_hydrometeor_ring_envelope(
        lambda name, side, item: tables[name, side, item],
        ("qg", "ng", "volg"), 3600.0, 4, np)
    for side in shapes:
        q = tables["qg", side, "value"]
        assert (q < 0.95 * before[side])[before[side] > 0].any()
        has = q > 0
        np.testing.assert_allclose(
            (tables["volg", side, "value"] / np.where(has, q, 1))[has], 1 / 400.0, rtol=1e-4)
        assert (tables["volg", side, "value"][~has] == 0).all()


def test_the_same_numbers_as_aerosol_aware_thompson_on_the_same_columns():
    from test_real_init import _analyzed_hrrr_real_init
    tempo, _ = _start()
    thompson, _ = _analyzed_hrrr_real_init(
        28, shape=(12, 13), specified=True, cloud_water=CLOUD,
        mp28_aerosol_source="synthetic")
    for _, number in PAIRS:
        np.testing.assert_array_equal(
            np.asarray(getattr(tempo.state, number)),
            np.asarray(getattr(thompson.state, number)), err_msg=number)


def test_an_analysed_number_is_kept_and_only_the_missing_ones_are_filled():
    level = np.arange(6, dtype=np.float32)[:, None, None]
    nc = np.broadcast_to(2.0e8 + 1.0e6 * level, (6, 12, 13)).astype(np.float32).copy()
    nc[:, :, 6:] = 0.0                       # half the grid arrives without it
    surface = np.zeros((12, 13), np.float32)
    kwargs = {"boundary_species": source_boundary_species("hrrr-prs"),
              "analyzed_number_fields": ("QNC",)}
    from test_real_init import _analyzed_hrrr_real_init
    result, _ = _analyzed_hrrr_real_init(
        900, shape=(12, 13), specified=True, cloud_water=CLOUD,
        extra_fields={"QNC": nc, "QNC_SFC": surface}, init_kwargs=kwargs)
    state_nc, state_qc = np.asarray(result.state.nc), np.asarray(result.state.qc)
    has = state_qc > 1.0e-6
    assert has[:, :, :6].any() and has[:, :, 6:].any()
    assert (state_nc[has] > 0).all()
    analysed = state_nc[2][:, :6]
    assert 1.9e8 < float(analysed.min()) and float(analysed.max()) < 2.1e8


def test_exact_mode_keeps_real_exes_zeros_for_tempo():
    result, _ = _start(**correct_mode.resolve("exact").settings)
    for number in MOMENTS:
        assert not np.asarray(getattr(result.state, number)).any()
    assert "cold_start_moment_closure" not in result.hydrometeor_initialization


def test_the_ring_number_belongs_to_its_own_frames_mass():
    from woof.core.thompson_entry import R1
    from woof.ingest.lateral_bc import StateBoundaryFrames
    first, _ = _start()
    second, _ = _start()
    frames = StateBoundaryFrames(spec_bdy_width=5, spec_zone=1, relax_zone=4)
    frames.add_state(first.state)
    frames.add_state(second.state)
    interval = frames.build([0.0, 3600.0]).intervals[0]
    assert {*FIVE, *MOMENTS} <= set(interval.fields)
    for mass, number in (*PAIRS, ("qg", "ng"), ("qg", "volg")):
        q = interval.fields[mass].west.value
        n = interval.fields[number].west.value
        mu = float(np.asarray(first.state.total_mu()).max())
        has = q > 10.0 * R1 * mu
        assert has.any() and (n[has] > 0).all(), number


def test_a_start_on_a_ring_without_numbers_is_refused(tmp_path):
    from types import SimpleNamespace
    from woof.prepared_single_domain_forecast import (
        refuse_ring_without_numbers, refuse_start_without_ring_numbers)
    fields = ["mu", "phi", *FIVE, "qv", "theta", "u", "v"]
    reader = SimpleNamespace(header={"metadata": {"lbc": {
        "intervals": [{"fields": fields}]}}})
    with pytest.raises(ValueError) as refused:
        refuse_ring_without_numbers(_cfg(), reader, source="hrrr",
                                    prepared_root=tmp_path)
    assert "nc (of qc), nr (of qr), ni (of qi)" in str(refused.value)
    assert "woof prep --source hrrr" in str(refused.value)
    # The loader knows the inventory, so the refusal is the one that names it.
    assert admissible_boundary_inventory(_cfg(), ("qv", *FIVE))
    for cfg in (_exact(), _cfg(mp_physics=28)):
        refuse_ring_without_numbers(cfg, reader, source="hrrr",
                                    prepared_root=tmp_path)
    # The same on a forecast's bound inputs: one domain, and a tree's root.
    bound = dict(source="hrrr", prepared_root=tmp_path, experiment=SimpleNamespace(
        root=SimpleNamespace(run=_cfg())))
    single = SimpleNamespace(cache_reader=reader, **bound)
    tree = SimpleNamespace(domains=(SimpleNamespace(cache_reader=reader),), **bound)
    for inputs in (single, tree):
        with pytest.raises(ValueError, match="was made before 3.0.16"):
            refuse_start_without_ring_numbers(inputs)
    fields += list(MOMENTS)
    refuse_ring_without_numbers(_cfg(), reader, source="hrrr",
                                prepared_root=tmp_path)
    refuse_start_without_ring_numbers(single)
    refuse_start_without_ring_numbers(tree)


def test_an_ensemble_member_on_a_ring_without_numbers_is_refused(tmp_path):
    """The ensemble session drives its members itself, past the two runners'
    own check."""
    from types import SimpleNamespace
    from test_ensemble_member_inputs import prepared, session
    inputs = prepared()
    inputs.experiment.root.run.mp_physics = 900
    inputs.source, inputs.prepared_root = "hrrr", tmp_path
    fields = ["mu", "phi", *FIVE, "qv", "theta", "u", "v"]
    inputs.cache_reader = SimpleNamespace(header={"metadata": {"lbc": {
        "intervals": [{"fields": fields}]}}})
    ran = []
    start = lambda: session(tmp_path, 1).run_prepared(
        lambda *a, **k: ran.append(1) or {"status": "PASS"}, inputs)
    with pytest.raises(ValueError, match="was made before 3.0.16"):
        start()
    assert not ran
    fields += list(MOMENTS)
    assert start()["status"] == "PASS" and ran == [1]


def test_a_resume_keeps_the_boundary_its_checkpoint_ran_on(tmp_path, monkeypatch):
    from woof.core import tempo
    from woof.domain_wizard import experiment_from_text
    from woof.io import restart
    from test_tempo_hrrr_route import FIXTURE
    experiment = experiment_from_text(
        FIXTURE.read_text(encoding="utf-8"), source=str(FIXTURE))
    assert experiment.root.run.hydrometeor_handover_numbers is True
    base = {"mp_physics": 900, "tempo_version": "v3.2.5"}
    for stored, expected in ((base, False), (
            {**base, "hydrometeor_handover_numbers": True}, True)):
        monkeypatch.setattr(restart, "read_restart_header",
                            lambda path, stored=stored: {"config": stored})
        kept = tempo.adopt_checkpoint_generation(experiment, tmp_path / "c.npz")
        assert kept.root.run.hydrometeor_handover_numbers is expected
        assert kept.root.run.tempo_version == "v3.2.5"
    # The echo of the resumed configuration is the one the checkpoint wrote.
    earlier = replace(experiment.root.run, hydrometeor_handover_numbers=False)
    assert "hydrometeor_handover_numbers" not in restart.configuration_echo(earlier)
    assert restart.configuration_echo(experiment.root.run)[
        "hydrometeor_handover_numbers"] is True


@requires_gpu
def test_the_device_closure_gives_the_host_closures_numbers():
    import cupy as cp
    host, _ = _start()
    device, _ = _start(state_backend="cuda")
    for _, number in PAIRS:
        assert np.asarray(getattr(host.state, number)).any()
        np.testing.assert_array_equal(
            cp.asnumpy(getattr(device.state, number)),
            np.asarray(getattr(host.state, number)), err_msg=number)
    for moment in ("ng", "volg"):
        assert np.asarray(getattr(host.state, moment)).any()
        np.testing.assert_allclose(
            cp.asnumpy(getattr(device.state, moment)),
            np.asarray(getattr(host.state, moment)), rtol=3e-7, err_msg=moment)


def _tempo_state_with_a_clean_block(cp):
    from woof.config import validate_run_config
    from test_physics import _balanced_state, _mp_only_cfg
    cfg = validate_run_config(_mp_only_cfg(mp_physics=900))
    state = _balanced_state(cp, cfg)
    state.nwfa[...] = 1.0e9
    state.nifa[...] = 1.0e6
    state.nwfa2d[...] = 2.0e3
    state.nwfa[:, :, :3] = 0.0               # three columns with no CCN
    state.nwfa2d[:, :3] = 0.0
    state.nifa[:, 4:, :] = 0.0               # two rows with no ice nuclei
    return state, cfg


@requires_gpu
def test_a_column_without_aerosol_keeps_the_profile_through_tempos_first_call():
    """Before, the block ran at the floor, 11.1e6 per kg of CCN and 5e3 of
    ice nuclei, from the first call to the end of the forecast."""
    import cupy as cp
    from woof.core import tempo
    from woof.core.physics import DECLARED_CONSTANT_GLW_WM2, initialize_physics
    state, cfg = _tempo_state_with_a_clean_block(cp)
    reference, _ = _tempo_state_with_a_clean_block(cp)
    reference.nwfa[...] = 0.0
    reference.nifa[...] = 0.0
    driver = initialize_physics(state, cfg, glw=DECLARED_CONSTANT_GLW_WM2)
    initialize_physics(reference, cfg, glw=DECLARED_CONSTANT_GLW_WM2)
    assert driver.microphysics_init_receipt["aerosol_profile"] == {
        "ccn": False, "in": False,
        "columns_filled": {"nwfa": 18, "nifa": 16}}
    # The filled columns hold the all-domain fill's own words, the others
    # what they came with.
    np.testing.assert_array_equal(
        cp.asnumpy(state.nwfa[:, :, :3]), cp.asnumpy(reference.nwfa[:, :, :3]))
    np.testing.assert_array_equal(
        cp.asnumpy(state.nifa[:, 4:]), cp.asnumpy(reference.nifa[:, 4:]))
    np.testing.assert_array_equal(
        cp.asnumpy(state.nwfa2d[:, :3]), cp.asnumpy(reference.nwfa2d[:, :3]))
    assert float(cp.abs(state.nwfa[:, :, 3:] - 1.0e9).max()) == 0.0
    assert float(cp.abs(state.nwfa2d[:, 3:] - 2.0e3).max()) == 0.0
    tempo.apply(state, cfg, cfg.dt)
    # 1 km deep model layers here, so the lowest one holds 1.2e8 of the
    # profile; the floor is 1.11e7, and 5e3 for ice nuclei.
    assert float(state.nwfa[0, :, :3].min()) > 1.0e8
    assert float(state.nifa[0, 4:].min()) > 5.0e5


@requires_gpu
def test_exact_mode_leaves_a_column_without_aerosol_as_tempo_publishes_it():
    """The fill is a correction: with every correct-mode key off the column
    still runs at TEMPO's floor, as 3.0.15 and TEMPO's own driver have it."""
    import cupy as cp
    from woof.core import tempo
    from woof.core.physics import DECLARED_CONSTANT_GLW_WM2, initialize_physics
    state, cfg = _tempo_state_with_a_clean_block(cp)
    cfg = replace(cfg, **correct_mode.resolve("exact").settings)
    driver = initialize_physics(state, cfg, glw=DECLARED_CONSTANT_GLW_WM2)
    assert driver.microphysics_init_receipt["aerosol_profile"] == {
        "ccn": False, "in": False}
    assert not state.nwfa[:, :, :3].any() and not state.nifa[:, 4:].any()
    tempo.apply(state, cfg, cfg.dt)
    assert float(state.nwfa[0, :, :3].max()) < 1.2e7


@requires_gpu
def test_a_cloud_with_no_number_no_longer_rains_out_of_tempos_first_calls():
    """The same cloud, one start through the closure and one at number zero:
    ten minutes of TEMPO alone."""
    import cupy as cp
    from woof.config import validate_run_config
    from woof.core import tempo
    from woof.core.physics import DECLARED_CONSTANT_GLW_WM2, initialize_physics
    from woof.ingest.handover_numbers import close_numbers
    from test_physics import _balanced_state, _mp_only_cfg
    cfg = validate_run_config(_mp_only_cfg(mp_physics=900, dt=15.0))
    left = {}
    for closed in (False, True):
        state = _balanced_state(cp, cfg)
        state.w[...] = 0.0
        state.qc[0:3] = 5.0e-4
        theta = (state.thb[:, None, None] if state.thb.ndim == 1 else state.thb) + state.thp
        temperature = theta * (state.p / 1.0e5) ** (287.0 / 1004.5)
        # saturated, so neither start evaporates its cloud
        e = 611.2 * cp.exp(17.67 * (temperature - 273.15) / (temperature - 29.65))
        state.qv[0:3] = (0.622 * e / (state.p - e))[0:3]
        initialize_physics(state, cfg, glw=DECLARED_CONSTANT_GLW_WM2)
        if closed:
            close_numbers(
                900, {"qc": state.qc}, {"nc": state.nc},
                rho=state.p / (287.0 * temperature), temperature=temperature,
                nwfa=state.nwfa)
            assert float(state.nc[0].min()) > 0.0
        for _ in range(40):
            tempo.apply(state, cfg, cfg.dt)
        left[closed] = float(state.qc[0:3].mean())
    assert left[True] > 1.5 * left[False], left
