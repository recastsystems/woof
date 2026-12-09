"""TEMPO over a long step on the WOOF-ArWen route, on by default (woof.hex.global_door.microphysics_inner_step).

An engine carrying woof.core.tempo_substep names tempo-arwen-column-long-step-v1, which retires the 150 s
whole-step cap, and (since 1 Dec 2026) tempo-arwen-column-semi-lagrangian-v1: a step above 150 s then takes
TEMPO's semi-Lagrangian sedimentation and one call per 300 s inner step (one call at 360 s), and the door hands
the engine tempo_sedi_semi=1, tempo_decfl=10 and tempo_inner_seconds=300.  --physics tempo_sedi_semi=0 keeps the
explicit sedimentation and its ceil(dt / 150) calls.  A step at or under 150 s passes nothing."""
import pytest

from woof.hex.global_door import (GlobalDoorError, engine_identities, load_table, microphysics_inner_step,
                                 microphysics_step_cap)

TEMPO = {"config_microp_scheme": "mp_tempo"}
MESH = {"dt_seconds": 360.0, "source": "mesh"}
LONG = "tempo-arwen-column-long-step-v1"
SEMI = "tempo-arwen-column-semi-lagrangian-v1"
NEW = frozenset({LONG, SEMI})
INNER_ONLY = frozenset({LONG})


def test_table_carries_the_inner_step_and_the_semi_lagrangian_row_beside_the_old_cap():
    table = load_table()
    for name in ("mp_tempo", "mp_tempo_in"):
        row = table["microphysics_step_caps"][name]
        assert row["inner_step_seconds"] == 150 and row["max_dt_seconds"] == 150
        assert row["max_dt_retired_by_engine"] == [LONG]
        assert "dt_inner" in row["inner_step_why"] and "n_microp" in row["inner_step_why"]
        semi = row["semi_lagrangian"]
        assert (semi["above_seconds"], semi["inner_step_seconds"], semi["decfl"]) == (150, 300, 10)
        assert semi["engine_identity"] == SEMI and "Juang" in semi["why"]


def test_engine_with_the_inner_step_retires_the_cap():
    tempo_substep = pytest.importorskip("woof.core.tempo_substep")
    if not hasattr(tempo_substep, "LONG_STEP_IDENTITY"):
        pytest.skip("engine predates the default-on inner step")
    engine = engine_identities()
    assert LONG in engine
    if hasattr(tempo_substep, "SEMI_LAGRANGIAN_IDENTITY"):
        assert SEMI in engine
    sel = microphysics_step_cap(MESH, TEMPO, radiation_seconds=3600.0, table=load_table())
    assert sel["dt_seconds"] == 360.0 and sel["microphysics_cap_retired"]["scheme"] == "mp_tempo"
    explicit = microphysics_step_cap({"dt_seconds": 600.0, "source": "explicit"}, TEMPO, radiation_seconds=3600.0,
                                     table=load_table())
    assert explicit["dt_seconds"] == 600.0


def test_older_engine_still_takes_the_cap():
    capped = microphysics_step_cap(MESH, TEMPO, radiation_seconds=3600.0, engine=frozenset(), table=load_table())
    assert capped["dt_seconds"] == 150.0 and capped["source"] == "physics cap"
    # 0.7.4: an explicit longer step runs sub-stepped, with one line (it was refused)
    assert microphysics_step_cap({"dt_seconds": 600.0, "source": "explicit"}, TEMPO, radiation_seconds=3600.0,
                              engine=frozenset(), table=load_table())["microphysics_cap_explicit"]


@pytest.mark.parametrize("dt,calls", [(151.0, 1), (300.0, 1), (360.0, 1), (449.0, 1), (450.0, 2), (600.0, 2),
                                      (720.0, 2), (900.0, 3), (1200.0, 4)])
def test_long_step_is_one_semi_lagrangian_call_per_inner_step(dt, calls):
    inner = microphysics_inner_step(dt, TEMPO, {}, table=load_table(), engine=NEW)
    assert inner["sedimentation"] == "semi-Lagrangian" and inner["decfl"] == 10
    assert inner["calls_per_step"] == calls and inner["inner_seconds"] == 300.0
    assert inner["call_seconds"] == pytest.approx(dt / calls)
    assert inner["pass_words"] == {"tempo_sedi_semi": 1, "tempo_decfl": 10, "tempo_inner_seconds": 300.0}
    assert "global-runs" in inner["source"]


@pytest.mark.parametrize("dt", [20.0, 75.0, 120.0, 150.0])
@pytest.mark.parametrize("engine", [NEW, INNER_ONLY])
def test_short_step_passes_nothing(dt, engine):
    # Every step the old cap allowed: one explicit call, no word, so the run is the run it was.
    inner = microphysics_inner_step(dt, TEMPO, {}, table=load_table(), engine=engine)
    assert inner["calls_per_step"] == 1 and inner["sedimentation"] == "explicit"
    assert inner["pass_words"] == {} and inner["pass_to_engine"] is False


@pytest.mark.parametrize("dt,calls", [(360.0, 3), (600.0, 4), (720.0, 5), (300.0, 2)])
def test_explicit_fallback_by_hand_and_on_an_engine_without_the_scheme(dt, calls):
    for engine, words in ((NEW, {"tempo_sedi_semi": 0}), (INNER_ONLY, {})):
        inner = microphysics_inner_step(dt, TEMPO, words, table=load_table(), engine=engine)
        assert inner["sedimentation"] == "explicit" and inner["decfl"] is None
        assert inner["calls_per_step"] == calls and inner["inner_seconds"] == 150.0
        assert inner["pass_words"] == {"tempo_inner_seconds": 150.0}


def test_physics_words_by_hand():
    inner = microphysics_inner_step(360.0, TEMPO, {"tempo_inner_seconds": 90.0}, table=load_table(), engine=NEW)
    assert inner["sedimentation"] == "semi-Lagrangian" and inner["calls_per_step"] == 4
    assert inner["pass_words"] == {"tempo_sedi_semi": 1, "tempo_decfl": 10}
    inner = microphysics_inner_step(120.0, TEMPO, {"tempo_sedi_semi": "1", "tempo_decfl": "4"}, table=load_table(),
                                    engine=NEW)
    assert inner["sedimentation"] == "semi-Lagrangian" and inner["calls_per_step"] == 1 and inner["decfl"] == 4
    assert inner["pass_words"] == {"tempo_inner_seconds": 300.0}
    assert inner["source"] == "--physics tempo_sedi_semi, tempo_decfl"
    inner = microphysics_inner_step(360.0, TEMPO, {"tempo_sedi_semi": 0, "tempo_inner_seconds": 90.0},
                                    table=load_table(), engine=NEW)
    assert inner["sedimentation"] == "explicit" and inner["calls_per_step"] == 4 and inner["pass_words"] == {}
    for bad in (0, -5, "abc", float("nan")):
        with pytest.raises(GlobalDoorError, match="tempo_inner_seconds"):
            microphysics_inner_step(360.0, TEMPO, {"tempo_inner_seconds": bad}, table=load_table(), engine=NEW)
    for word, bad in (("tempo_sedi_semi", 2), ("tempo_sedi_semi", "yes"), ("tempo_decfl", 0), ("tempo_decfl", 2.5)):
        with pytest.raises(GlobalDoorError, match=word):
            microphysics_inner_step(360.0, TEMPO, {word: bad}, table=load_table(), engine=NEW)
    with pytest.raises(GlobalDoorError, match="lacks TEMPO's semi-Lagrangian"):
        microphysics_inner_step(360.0, TEMPO, {"tempo_sedi_semi": 1}, table=load_table(), engine=INNER_ONLY)


def test_mpas_route_and_other_schemes_have_no_inner_step():
    assert microphysics_inner_step(360.0, TEMPO, {}, route="mpas", table=load_table(), engine=NEW) is None
    assert microphysics_inner_step(360.0, {"config_microp_scheme": "mp_wsm6"}, {}, table=load_table(),
                                   engine=NEW) is None
    assert microphysics_inner_step(360.0, {"config_microp_scheme": "mp_tempo_in"}, {},
                                   table=load_table(), engine=NEW)["calls_per_step"] == 1


def test_inner_step_words_keep_the_compact_admission_row():
    from woof.hex.device_admission import physics_overrides_move_footprint
    assert physics_overrides_move_footprint([("tempo_inner_seconds", 150.0)]) is False
    assert physics_overrides_move_footprint(["tempo_inner_seconds=90"]) is False
    assert physics_overrides_move_footprint(["tempo_sedi_semi=1", "tempo_decfl=10"]) is False


def test_a_default_step_keeps_the_cap_on_every_suite_but_gfs_v17():
    """Decided 1 Dec 2026 06:00Z: tempo_edmf's default step stays 150 s at 60 km (the cap binds a default step);
    the long default step belongs to gfs_v17 (long_default=True); an explicit long step still runs as given."""
    table = load_table()
    kept = microphysics_step_cap(MESH, TEMPO, radiation_seconds=3600.0, table=table, long_default=False, engine=NEW)
    assert kept["dt_seconds"] == 150.0 and kept["source"] == "physics cap"
    assert "engine_lacks" not in kept and "microphysics_cap_retired" not in kept
    long = microphysics_step_cap(MESH, TEMPO, radiation_seconds=3600.0, table=table, long_default=True, engine=NEW)
    assert long["dt_seconds"] == 360.0 and long["microphysics_cap_retired"]["scheme"] == "mp_tempo"
    explicit = microphysics_step_cap({"dt_seconds": 360.0, "source": "explicit"}, TEMPO, radiation_seconds=3600.0,
                                     table=table, long_default=False, engine=NEW)
    assert explicit["dt_seconds"] == 360.0 and explicit["microphysics_cap_retired"]["scheme"] == "mp_tempo"


@pytest.mark.parametrize("engine", [frozenset(), NEW], ids=["engine-without-long-step", "engine-with-long-step"])
def test_gfs_v17_takes_its_own_step_and_tempo_edmf_keeps_the_cap(engine):
    """gfs_v17's TEMPO (tempo_profile gfs_v17: semi-Lagrangian sedimentation, dt_inner = the model step) is not
    the column the 150 s cap was measured on: its 360 s default step at 60 km and an explicit 720 s step run as given
    on any engine; tempo_edmf's default step on an engine without the long-step identity still takes 150 s, and an
    explicit longer one is still refused."""
    import json
    from importlib.resources import files

    from woof.hex.global_door import GFS_V17_PROFILE

    suites = {row["name"]: row for row in json.loads(
        files("woof.hex").joinpath("data/profiles/mpas-physics-suites.v1.json").read_text(encoding="utf-8"))["suites"]}
    assert suites["gfs_v17"]["settings"]["tempo_profile"] == GFS_V17_PROFILE
    assert (suites["tempo_edmf"].get("settings") or {}).get("tempo_profile") != GFS_V17_PROFILE
    table = load_table()
    gfs = {"config_microp_scheme": suites["gfs_v17"]["selectors"]["config_microp_scheme"]}
    assert gfs == TEMPO
    sel = microphysics_step_cap(MESH, gfs, radiation_seconds=3600.0, table=table, engine=engine,
                                long_default=True, profile=GFS_V17_PROFILE)
    assert sel["dt_seconds"] == 360.0 and sel["source"] == "mesh"
    assert sel["microphysics_cap_exempt"]["profile"] == GFS_V17_PROFILE
    explicit = microphysics_step_cap({"dt_seconds": 720.0, "source": "explicit"}, gfs,
                                     radiation_seconds=3600.0, table=table, engine=engine, profile=GFS_V17_PROFILE)
    assert explicit["dt_seconds"] == 720.0
    kept = microphysics_step_cap(MESH, TEMPO, radiation_seconds=3600.0, table=table, engine=engine,
                                 long_default=False)
    assert kept["dt_seconds"] == 150.0 and kept["source"] == "physics cap"
    if not engine:
        # 0.7.4: an explicit longer step runs sub-stepped, with one line (it was refused)
        assert microphysics_step_cap({"dt_seconds": 360.0, "source": "explicit"}, TEMPO,
                                  radiation_seconds=3600.0, table=table, engine=engine, long_default=False)["microphysics_cap_explicit"]


def test_the_column_suite_refusal_says_what_the_door_does_with_a_long_step():
    """THE BREAKAGE: the derivative doors' reason for an ArWen-route column suite said its TEMPO is "sub-cycled inside
    a step longer than 150 s by default". On an engine without the long-step identity (gpuwm 3.0.8) the door caps a
    default step at 150 s and refuses an explicit longer one, so the sentence promised a run the door refuses."""
    from woof.hex.ad import rows

    assert "by default" not in rows.COLUMN_SUITE_REASON and "sub-cycled" not in rows.COLUMN_SUITE_REASON
    assert "only when asked for" in rows.COLUMN_SUITE_REASON
    selectors = {"config_microp_scheme": "mp_tempo"}
    capped = microphysics_step_cap({"dt_seconds": 360.0, "source": "mesh"}, selectors, radiation_seconds=1800.0,
                                   engine=frozenset(), long_default=False)
    assert capped["dt_seconds"] == 150.0 and capped["source"] == "physics cap"
    # 0.7.4: an explicit longer step runs sub-stepped, with one line (it was refused)
    assert microphysics_step_cap({"dt_seconds": 360.0, "source": "--dt"}, selectors, radiation_seconds=1800.0,
                              engine=frozenset(), long_default=False)["microphysics_cap_explicit"]
