"""TEMPO over a long step on the WOOF-ArWen route, on by default (woof.hex.global_door.microphysics_inner_step).

Every engine hex runs on (gpuwm 3.0.14 and later) names tempo-arwen-column-semi-lagrangian-v1: a step above 150 s takes
TEMPO's semi-Lagrangian sedimentation and one call per 300 s inner step (one call at 360 s), and the door hands
the engine tempo_sedi_semi=1, tempo_decfl=10 and tempo_inner_seconds=300.  --physics tempo_sedi_semi=0 keeps the
explicit sedimentation and its ceil(dt / 150) calls.  A step at or under 150 s passes nothing."""
import pytest

from woof.hex.global_door import GlobalDoorError, engine_identities, load_table, microphysics_inner_step

TEMPO = {"config_microp_scheme": "mp_tempo"}
SEMI = "tempo-arwen-column-semi-lagrangian-v1"
NEW = frozenset({SEMI})
INNER_ONLY = frozenset()


def test_the_engine_names_the_long_step_scheme_and_the_table_reads_it():
    pytest.importorskip("woof.core.tempo_substep")
    assert SEMI in engine_identities()
    for name in ("mp_tempo", "mp_tempo_in"):
        row = load_table()["microphysics_long_steps"][name]
        assert row["inner_step_seconds"] == 150 and row["semi_lagrangian"]["engine_identity"] == SEMI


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
    # One explicit call, no word, so the run is the run it was.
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
