"""The terrain clock finds the crest-level wind of every input by that input's own names.

The breakage these prevent: the reader of decoded ERA5 forcing asked for the WPS names UU, VV and GHT; both decoders of
that door publish U, V and Z (geopotential), so it read no wind for any domain, and each ran WRF's uncapped adaptive
clock.  A 12 km domain over the Andes that the measured map holds at 30 s stretched to 93 s and went non-finite at its
twelfth step.  The run's log said no more than "no wind reading".  A missing wind is now either refused (forcing that
carries none) or said by the names that were asked for.
"""
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof import terrain_clock as tc
from woof.ingest.grib import Era5Snapshot
from test_terrain_clock import (_acoustic, _cache_reader, _jet_state, _ramp_static, _wind, _wizard_experiment)

G = 9.81
START = datetime(1978, 10, 28, 15)
LEVELS = np.array([1000.0, 850.0, 700.0, 500.0, 400.0, 300.0])
HEIGHTS = np.array([110.0, 1500.0, 3050.0, 5650.0, 7250.0, 9300.0])  # m, a spring column in ERA5's shape
SPEEDS = np.array([6.0, 14.0, 24.0, 38.0, 46.0, 58.0])               # m/s, rising to the jet


def _forcing(hours=0.0, *, ground_m=2500.0, everywhere=False, height="Z", soil="SOILGEO", drop=None):
    """A 0.25 degree snapshot as the ERA5 decoders publish it: latitude north to south, U / V / Z / SOILGEO."""
    lat = np.arange(-28.0, -40.25, -0.25)
    lon = np.arange(-76.0, -59.75, 0.25)
    shape = (lat.size, lon.size)
    ridge = np.full(shape, ground_m) if everywhere else (
        np.where(np.abs(lon + 70.0) < 0.6, ground_m, 300.0)[None, :] * np.ones(shape))
    u = np.stack([np.full(shape, speed * (1.0 + hours / 100.0)) for speed in SPEEDS])
    z = np.stack([np.full(shape, value) for value in HEIGHTS])
    fields = {"U": u, "V": np.zeros_like(u), height: z * G if height == "Z" else z,
              soil: ridge * G if soil == "SOILGEO" else ridge,
              "T": np.full(u.shape, 260.0), "PSFC": np.full(shape, 9.0e4)}
    if drop:
        fields.pop(drop)
    return Era5Snapshot(valid_time=START + timedelta(hours=hours), levels_hpa=LEVELS, latitude=lat, longitude=lon,
                        fields=fields)


def _winds(*snapshots):
    lat, lon = np.meshgrid(np.linspace(-38.0, -30.0, 20), np.linspace(-74.0, -62.0, 24), indexing="ij")
    return tc.SnapshotWinds("d01", tuple(snapshots), lat, lon, START)


# ---------------------------------------------------------------------------
# Decoded forcing.
# ---------------------------------------------------------------------------


def test_both_decoders_of_the_forcing_door_publish_the_names_the_reader_asks_for():
    """Read off the decoders' own tables, so a renamed field fails here and not in a forecast over mountains."""
    from woof.ingest import grib
    from woof.ingest.regular_netcdf import REGULAR_FIELD_UNITS

    vtable = Path(grib.__file__).parents[1] / "data" / "vtables" / "Vtable.ERA5_CDO"
    for published in (grib.canonical_units(grib.parse_vtable(vtable)), REGULAR_FIELD_UNITS):
        shape = (2, 3, 4)
        snapshot = SimpleNamespace(valid_time=START, fields={
            name: np.ones(shape if name in {"U", "V", "Z", "HGT", "T"} else shape[1:]) for name in published})
        u, v, heights, ground = tc._snapshot_wind_fields(snapshot)
        assert u is snapshot.fields["U"] and v is snapshot.fields["V"]
        assert ground is not None and np.allclose(heights, 1.0 / G)


def test_the_crest_wind_is_read_off_the_decoders_names():
    winds, crest = _winds(*(_forcing(hours) for hours in (0.0, 6.0, 12.0, 18.0))), 5550.0
    # 500 hPa (5650 m) is the first level at or above the crest; the wind grows to the last boundary time.
    speed, height, when = winds.strongest(crest)
    assert speed == pytest.approx(SPEEDS[3] * 1.18) and height == pytest.approx(HEIGHTS[3], abs=0.5)
    assert when == "boundary at +18 h"
    band = winds.column_band(np.full((20, 24), crest))
    assert np.isfinite(band).all() and np.allclose(band, SPEEDS[3] * 1.18)


def test_geopotential_and_height_give_one_reading():
    """Z is m2 s-2 and HGT is metres; a GRIB source may carry either, and either ground."""
    crest = 4000.0
    geopotential = _winds(_forcing()).strongest(crest)
    metres = _winds(_forcing(height="HGT", soil="SOILHGT")).strongest(crest)
    assert metres[0] == geopotential[0] and metres[1] == pytest.approx(geopotential[1], abs=1e-6)


def test_ground_above_a_level_hides_that_levels_wind():
    # 1000 to 500 hPa lie under a 6000 m plateau; 400 hPa is the first level above it.
    speed, height, _ = _winds(_forcing(ground_m=6000.0, everywhere=True)).strongest(6000.0)
    assert speed == pytest.approx(SPEEDS[4]) and height == pytest.approx(HEIGHTS[4], abs=0.5)


@pytest.mark.parametrize("drop", ["U", "V", "Z"])
def test_forcing_without_a_wind_or_a_height_is_refused_by_name(drop):
    """No wind reading is what lets the clock run uncapped, so forcing that carries none stops the run."""
    winds = _winds(_forcing(drop=drop))
    with pytest.raises(ValueError, match=f"1978-10-28 15:00:00 carries no {drop}"):
        winds.strongest(5000.0)
    with pytest.raises(ValueError, match=f"carries no {drop}"):
        winds.column_band(np.full((20, 24), 5000.0))


@pytest.mark.parametrize("clock", ["measured", "local_face"])
def test_the_run_route_shortens_the_step_over_steep_windy_ground(monkeypatch, capfd, clock):
    """The whole door, from decoded ERA5 forcing to the step the run takes."""
    from woof import runtime
    import woof.ingest.preflight as preflight
    from woof.acoustic_adaptation import readings_from_static
    from woof.static.projection import grids_from_projection_config

    exp = _wizard_experiment([(60, 60)], (), 3000.0, hours=3)
    exp = replace(exp, domains=tuple(replace(dc, run=replace(dc.run, terrain_clock=clock)) for dc in exp.domains))
    grids = tuple(grids_from_projection_config(exp))
    terrain = {1: np.asarray(_ramp_static(60, 60, slope=0.35, crest=5000.0)["HGT_M"])}
    static = {"HGT_M": terrain[1], "MAPFAC_U": grids[0].mapfac_u(), "MAPFAC_V": grids[0].mapfac_v()}
    slope = float(readings_from_static(exp, {1: static}, grids_by_grid_id={1: grids[0]})[1].slope)

    def snapshot(hours):
        lat, lon = grids[0].latlon_mass()
        found = _forcing(hours, ground_m=300.0)
        return Era5Snapshot(valid_time=exp.start_time + timedelta(hours=hours), levels_hpa=found.levels_hpa,
                            latitude=np.linspace(np.min(lat) - 1, np.max(lat) + 1, found.latitude.size),
                            longitude=np.linspace(np.min(lon) - 1, np.max(lon) + 1, found.longitude.size),
                            fields={**found.fields, "U": np.asarray(found.fields["U"]) * 1.8})

    snapshots = {item.valid_time: item for item in (snapshot(0.0), snapshot(3.0))}
    monkeypatch.setattr(runtime, "forcing_snapshots", lambda data, catalog=None: snapshots)
    monkeypatch.setattr(preflight, "build_input_catalog", lambda data: None)
    adapted, adaptations = runtime._terrain_clock_for_case(
        exp, SimpleNamespace(forcing=[Path("era5-combined.nc")]), _acoustic(exp, {1: slope}), terrain, grids, {})
    assert adaptations[0].status != "NO_WIND_READING"
    assert adaptations[0].crest.wind_m_s == pytest.approx(SPEEDS[3] * 1.8 * 1.03)
    assert adapted.dt_exact(1) < exp.dt_exact(1)
    said = capfd.readouterr()
    assert "no terrain limit" not in said.out + said.err


# ---------------------------------------------------------------------------
# Prepared starts: every other source reaches the forecast as one.
# ---------------------------------------------------------------------------


def test_a_prepared_cache_carries_the_names_the_reader_asks_for(tmp_path):
    """GFS, HRRR, RRFS, IFS, ICON, RAP, NAM, AIFS and met_em starts all reach the clock through this one writer."""
    from woof.ingest.prepared_cache import PreparedCacheReader, write_prepared_cache
    from test_prepared_cache import _fixture

    initial, met, boundaries = _fixture()
    # The fixture's state holds u and the set-up arrays; a start state also holds these two.
    initial.state.v = np.ones((2, 3, 2), dtype=np.float32)
    initial.state.php = np.zeros((3, 2, 2), dtype=np.float32)
    write_prepared_cache(tmp_path / "cache", identity={"source": "gfs"}, initial_result=initial, met=met,
                         boundaries=boundaries)
    reader = PreparedCacheReader(tmp_path / "cache", expected_identity={"source": "gfs"})
    assert set(tc._START_KEYS.values()) <= set(reader.arrays)
    assert tc.start_winds_from_cache(reader, "d01") is not None


def _said(monkeypatch):
    import woof.explain as explain

    lines = []
    monkeypatch.setattr(explain, "warn", lambda sentence, why=None, **_: lines.append(sentence))
    return lines


@pytest.mark.parametrize("clock", ["measured", "local_face"])
def test_a_prepared_start_without_winds_is_said_by_the_names_it_lacks(monkeypatch, clock):
    exp = _wizard_experiment([(60, 60)], (), 3000.0)
    exp = replace(exp, domains=tuple(replace(dc, run=replace(dc.run, terrain_clock=clock)) for dc in exp.domains))
    lines = _said(monkeypatch)
    reader = _cache_reader(_jet_state(60, 60))
    for name in ("state/u", "state/php"):
        del reader.arrays[name]
    same, adaptations = tc.clock_for_prepared_cache(
        exp, _acoustic(exp, {1: 0.35}), readers={1: reader}, statics={1: _ramp_static(60, 60)})
    assert same is exp and adaptations[0].status == "NO_WIND_READING"
    (line,) = lines
    assert "d01 runs its configured clock with no terrain limit" in line
    assert "its prepared start state carries no state/u, state/php" in line
    assert tc.clock_receipt(adaptations)["domains"][0]["wind_not_read"] == (
        "its prepared start state carries no state/u, state/php")


def test_a_wrfinput_without_winds_is_said_by_the_names_it_lacks(monkeypatch):
    exp = _wizard_experiment([(60, 60)], (), 3000.0)
    lines = _said(monkeypatch)
    state = _jet_state(60, 60)
    raw = {"U": state.u, "V": state.v, "PHB": state.phb}
    _, adaptations = tc.clock_for_wrfinput(
        exp, _acoustic(exp, {1: 0.35}), restored={1: SimpleNamespace(raw=raw)}, statics={1: _ramp_static(60, 60)},
        boundaries=None)
    assert adaptations[0].wind_note == "its wrfinput carries no PH"
    assert len(lines) == 1 and "its wrfinput carries no PH" in lines[0]


def test_a_domain_whose_winds_were_read_says_nothing_new(monkeypatch):
    exp = _wizard_experiment([(60, 60)], (), 3000.0)
    lines = _said(monkeypatch)
    _, adaptations = tc.clock_for_prepared_cache(
        exp, _acoustic(exp, {1: 0.35}), readers={1: _cache_reader(_jet_state(60, 60, jet=10.0))},
        statics={1: _ramp_static(60, 60)})
    assert not [line for line in lines if "no terrain limit" in line]
    assert "wind_not_read" not in tc.clock_receipt(adaptations)["domains"][0]


def test_a_pinned_clock_names_the_wind_it_did_not_read():
    run = replace(_wizard_experiment([(60, 60)], (), 3000.0).domains[0].run, terrain_clock="pinned")
    adaptation = replace(tc.derive_clock(1, run, tc.Fraction(15), 0.35, None), wind_note="its wrfinput carries no U")
    assert "no crest-level wind was read (its wrfinput carries no U)" in adaptation.pinned_sentence()
    read = tc.derive_clock(1, run, tc.Fraction(15), 0.35, _wind(40.0))
    assert "40 m/s" in read.pinned_sentence() and "no crest-level wind" not in read.pinned_sentence()


def test_a_checkpoint_from_before_the_limit_is_refused_by_the_settings_that_differ():
    """An ERA5 checkpoint carries no named identity parts, so its refusal said only "a different run"."""
    from woof.io import restart

    run = replace(_wizard_experiment([(60, 60)], (), 3000.0).domains[0].run, use_adaptive_time_step=True,
                  max_time_step=21, max_time_step_den=2)
    model = SimpleNamespace(nodes_by_grid_id={1: SimpleNamespace(cfg=SimpleNamespace(run=run))})
    before = {**restart.configuration_echo(run), "dt": 18.0, "max_time_step": -1, "max_time_step_den": 0}
    reason = restart.tree_fingerprint_mismatch_reason(1, {"config": before}, model)
    assert "max_time_step -1 -> 21, max_time_step_den 0 -> 2" in reason and "dt 18.0" not in reason
    assert restart.TERRAIN_LIMIT_RESTART_NOTICE in reason
    # A fixed step is named itself; a run that differs in something else gets no word of the terrain.
    fixed = replace(run, use_adaptive_time_step=False, max_time_step=-1, max_time_step_den=0, dt=7.5)
    model.nodes_by_grid_id[1].cfg.run = fixed
    reason = restart.tree_fingerprint_mismatch_reason(
        1, {"config": {**restart.configuration_echo(fixed), "dt": 15.0}}, model)
    assert "dt 15.0 -> 7.5" in reason and restart.TERRAIN_LIMIT_RESTART_NOTICE in reason
    reason = restart.tree_fingerprint_mismatch_reason(
        1, {"config": {**restart.configuration_echo(fixed), "epssm": 0.9}}, model)
    assert "epssm 0.9 -> " in reason and restart.TERRAIN_LIMIT_RESTART_NOTICE not in reason
