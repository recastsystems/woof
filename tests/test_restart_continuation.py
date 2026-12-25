"""A checkpoint of an earlier release, or of a shorter forecast, goes on.

Breakage it prevents: the identity a checkpoint carries digests the program's
own files and the preparation as a whole, so every saved forecast ended at an
upgrade ("runtime_source_identity differ(s) from the checkpoint"), and a
finished forecast prepared for more hours was refused as another model setup.
"""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from woof import checkpoint_identity
from woof.io import restart, restart_continuation
from test_restart import _cfg, _fill_setup, _rewrite_restart_archive, _shim_state
from test_restart_preserved_forcing import _live, _specified, _streamed


@pytest.fixture
def fast(monkeypatch):
    import woof.numerics
    monkeypatch.setattr(woof.numerics, "is_strict", lambda: False)


def _with_length(cfg, seconds):
    return dataclasses.replace(cfg, run_seconds=float(seconds))


def _another_release(path, tmp_path, version="3.0.19"):
    return _rewrite_restart_archive(
        path, tmp_path / "older.npz",
        lambda payload, header: header["producer"].update(version=version))


def test_a_scheme_that_moved_between_releases_is_named_and_the_forecast_goes_on(
        tmp_path, monkeypatch, fast):
    cfg = _cfg(moist=True, mp_physics=6)
    original = _shim_state(cfg, monkeypatch)
    _fill_setup(original)
    original.thp.fill(3.)
    with monkeypatch.context() as old:
        old.setitem(checkpoint_identity.MICROPHYSICS_ALGORITHM_IDENTITIES, 6, "wsm6-as-it-was")
        path = restart.write_restart(tmp_path / "state.npz", original, cfg)
    live = _shim_state(cfg, monkeypatch)
    _fill_setup(live)
    # The same release with other arithmetic is another build of it: refused.
    with pytest.raises(restart.RestartMismatchError, match="scheme implementations"):
        restart.restore_restart(path, live, cfg)
    info = restart.restore_restart(_another_release(path, tmp_path), live, cfg)
    np.testing.assert_array_equal(live.thp, original.thp)
    lines = restart_continuation.said(
        {1: info.header}, SimpleNamespace(root=SimpleNamespace(cfg=SimpleNamespace(run=cfg))))
    assert "written by woof 3.0.19" in lines[0]
    assert "mp_physics=6" in lines[1] and "wsm6-as-it-was" in lines[1]


def test_strict_numerics_goes_on_only_under_the_build_that_wrote_it(tmp_path, monkeypatch):
    import woof.numerics
    monkeypatch.setattr(woof.numerics, "is_strict", lambda: True)
    cfg = _cfg(moist=True, mp_physics=6)
    original = _shim_state(cfg, monkeypatch)
    _fill_setup(original)
    with monkeypatch.context() as old:
        old.setitem(checkpoint_identity.MICROPHYSICS_ALGORITHM_IDENTITIES, 6, "wsm6-as-it-was")
        path = restart.write_restart(tmp_path / "state.npz", original, cfg)
    live = _shim_state(cfg, monkeypatch)
    _fill_setup(live)
    with pytest.raises(restart.RestartMismatchError, match="scheme implementations"):
        restart.restore_restart(_another_release(path, tmp_path), live, cfg)


def test_a_changed_setting_is_still_refused_by_name_from_another_release(tmp_path, monkeypatch, fast):
    cfg = _cfg(moist=True, mp_physics=6)
    original = _shim_state(cfg, monkeypatch)
    _fill_setup(original)
    path = _another_release(restart.write_restart(tmp_path / "state.npz", original, cfg), tmp_path)
    changed = dataclasses.replace(cfg, epssm=0.3)
    live = _shim_state(changed, monkeypatch)
    _fill_setup(live)
    with pytest.raises(restart.RestartMismatchError, match="epssm"):
        restart.restore_restart(path, live, changed)


@pytest.mark.parametrize("ready", [None, 3])
def test_a_finished_forecast_goes_on_over_a_longer_preparation(tmp_path, monkeypatch, ready):
    cfg = _specified()
    original = _live(cfg, monkeypatch, count=2)
    end = float(original.lateral_boundaries.intervals[-1].end_seconds)
    original.elapsed_seconds = end
    original.thp.fill(17.)
    path = restart.write_restart(tmp_path / "state.npz", original, _with_length(cfg, end))
    live = _live(cfg, monkeypatch, count=4)
    if ready is not None:  # the longer preparation is still being written
        _streamed(live, ready=ready, head="b" * 64)
    longer = _with_length(cfg, 2 * end)
    info = restart.restore_restart(path, live, longer)
    assert info.elapsed_seconds == end
    np.testing.assert_array_equal(live.thp, original.thp)


def test_a_checkpoint_from_before_the_seal_goes_on_over_a_longer_preparation(tmp_path, monkeypatch):
    cfg = _specified()
    original = _streamed(_live(cfg, monkeypatch, count=3), ready=2)
    end = float(original.lateral_boundaries.intervals._intervals[-1].end_seconds)
    original.elapsed_seconds = 60.
    path = restart.write_restart(tmp_path / "state.npz", original, _with_length(cfg, end))
    live = _streamed(_live(cfg, monkeypatch, count=4), ready=2, head="b" * 64)
    # Another preparation of the same length is another run.
    with pytest.raises(restart.RestartMismatchError, match="prepared head"):
        restart.restore_restart(path, live, _with_length(cfg, end))
    assert restart.restore_restart(path, live, _with_length(cfg, 2 * end)).elapsed_seconds == 60.


@pytest.mark.parametrize("other", ["forcing", "base"])
def test_a_longer_preparation_of_other_data_is_refused_before_any_write(tmp_path, monkeypatch, other):
    cfg = _specified()
    original = _live(cfg, monkeypatch, count=2)
    end = float(original.lateral_boundaries.intervals[-1].end_seconds)
    original.elapsed_seconds = end
    path = restart.write_restart(tmp_path / "state.npz", original, _with_length(cfg, end))
    live = _live(cfg, monkeypatch, count=4, seed=12 if other == "forcing" else 11)
    if other == "base":
        live.thb += 1
    before = live.thp.copy()
    with pytest.raises(restart.RestartMismatchError, match="different model setup"):
        restart.restore_restart(path, live, _with_length(cfg, 2 * end))
    np.testing.assert_array_equal(live.thp, before)


def _older_preparation(cfg, monkeypatch, tmp_path, *, streamed=False):
    """A 3.0.19 checkpoint, and the forcing the next release prepares for it."""
    original = _live(cfg, monkeypatch, count=3)
    original.alt[...] = original.alb[:, None, None] + original.al
    if streamed:
        original = _streamed(original, ready=2)
    original.elapsed_seconds = 60.
    original.thp.fill(17.)
    path = _another_release(restart.write_restart(tmp_path / "state.npz", original, cfg), tmp_path)
    live = _live(cfg, monkeypatch, count=3)
    def rounded(side):
        return dataclasses.replace(side, value=side.value * (1 + 2e-6))

    def again(field):
        return dataclasses.replace(field, **{
            side.name: rounded(getattr(field, side.name)) for side in dataclasses.fields(field)})

    live.lateral_boundaries = dataclasses.replace(live.lateral_boundaries, intervals=tuple(
        dataclasses.replace(interval, fields={
            name: again(field) for name, field in interval.fields.items()})
        for interval in live.lateral_boundaries.intervals))
    return path, live, original


@pytest.mark.parametrize("streamed", [False, True])
def test_a_forecast_of_another_release_goes_on_over_boundaries_prepared_again(
        tmp_path, monkeypatch, fast, streamed):
    cfg = _specified()
    path, live, original = _older_preparation(cfg, monkeypatch, tmp_path, streamed=streamed)
    info = restart.restore_restart(path, live, cfg)
    np.testing.assert_array_equal(live.thp, original.thp)
    assert "boundary data was prepared again by this release" in restart_continuation.said(
        {1: info.header}, SimpleNamespace(root=SimpleNamespace(cfg=SimpleNamespace(run=cfg))))[0]


def test_another_release_does_not_go_on_over_another_terrain(tmp_path, monkeypatch, fast):
    cfg = _specified()
    path, live, _ = _older_preparation(cfg, monkeypatch, tmp_path)
    live.alb *= 1 + 5e-6  # what about half a metre more terrain does near the ground
    before = live.thp.copy()
    with pytest.raises(restart.RestartMismatchError, match="different model setup"):
        restart.restore_restart(path, live, cfg)
    np.testing.assert_array_equal(live.thp, before)


def _model(cfg, **components):
    return SimpleNamespace(root=SimpleNamespace(cfg=SimpleNamespace(run=cfg)),
                           _experiment_fingerprint_components=components)


def _header(cfg, version, **components):
    return {"producer": {"version": version}, "config": {"run_seconds": cfg.run_seconds},
            "experiment_fingerprint_components": components}


def test_which_identity_components_may_differ(fast):
    six, twelve = (_with_length(_specified(), hours * 3600) for hours in (6, 12))
    this = restart_continuation._this_version()
    accepts = restart_continuation.accepts
    # Another build of the program over the same preparation.
    same = dict(source="hrrr", prepared_content_sha256="a")
    assert accepts(_header(six, this, runtime_source_identity="1", **same),
                   _model(six, runtime_source_identity="2", **same))
    # Another preparation of the same length, same release: another run.
    assert not accepts(_header(six, this, source="hrrr", prepared_content_sha256="a"),
                       _model(six, source="hrrr", prepared_content_sha256="b"))
    # A longer preparation, and the plan and inputs that come with it.
    files = [{"role": "forcing", "path": "f06", "sha256": "6"}]
    more = [*files, {"role": "forcing", "path": "f12", "sha256": "12"}]
    short = dict(prepared_content_sha256="a", input_catalog={"files": files})
    long_ = dict(prepared_content_sha256="b", input_catalog={"files": more})
    assert accepts(_header(six, this, **short), _model(twelve, **long_))
    assert not accepts(_header(six, this, **short), _model(
        twelve, prepared_content_sha256="b",
        input_catalog={"files": [{**files[0], "sha256": "other"}, more[1]]}))
    # What the forecast is stays bound whatever the release or the length.
    assert not accepts(_header(six, "3.0.19", source="hrrr"), _model(twelve, source="gfs"))
    assert not accepts(_header(six, "3.0.19", terrain_autosmooth={"passes": 1}), _model(six))


def test_the_restore_says_what_differs(fast, capsys):
    six, twelve = (_with_length(_specified(), hours * 3600) for hours in (6, 12))
    model = _model(twelve)
    restart_continuation.announce({1: _header(six, "3.0.19")}, model)
    printed = capsys.readouterr().err
    assert "written by woof 3.0.19" in printed and "ran to 6 h and goes on to 12 h" in printed
    assert model._restart_differs
    assert restart_continuation.announce({1: _header(six, restart_continuation._this_version())},
                                         _model(six)) == []
