"""An ordinary checkpoint carries the reflectivity the REFD_MAX window reads.

Microphysics writes ``refl_10cm`` only on history-due steps; between frames
the native NWP REFD_MAX window reads the volume held from the last frame on
every step.
The breakage these tests prevent, seen on the plain 3 km HRRR-route case with
the published 3.0.11 wheels: a run resumed from a checkpoint written at a
history frame had no held volume, its first step after the frame folded zero
instead of that frame's reflectivity into REFD_MAX, and the next frame's
REFD_MAX differed from the uninterrupted run's in 5,045 words, by up to
33.29 dBZ.  A checkpoint written before the member existed still resumes, as
before, and says what its first frame then holds.
"""
import dataclasses

import numpy as np
import pytest

from woof.io import restart
from test_lifecycle_reflectivity_restart import _with_held_reflectivity
from test_restart import _rewrite_restart_archive

KEY = "scratch/refl_10cm"


def _run(node, run):
    return dataclasses.replace(node.cfg.run, **run) if run else node.cfg.run


def _checkpoint(tmp_path, monkeypatch, *, streamed, elapsed, run=None):
    source, _, endpoints, expected = _with_held_reflectivity(
        monkeypatch, streamed=streamed)
    node = source.root
    node.state.elapsed_seconds = float(elapsed)
    if streamed:
        endpoints[1].scalars["elapsed_seconds"] = float(elapsed)
        path = endpoints[1].write_restart(tmp_path / "ordinary.npz",
                                          _run(node, run)).path
    else:
        path = restart.write_restart(tmp_path / "ordinary.npz", node.state,
                                     _run(node, run))
    return path, expected[1]


def _resume(path, monkeypatch, *, streamed, run=None):
    resumed, _, targets, _ = _with_held_reflectivity(
        monkeypatch, streamed=streamed, clear=True)
    node = resumed.root
    if streamed:
        target = targets[1]
        target.apply_restart(target.validate_restart(path, _run(node, run)))
        return target.store.get(KEY)
    # Production resident preparation does not allocate this lazy volume.
    del node.state._scratch["refl_10cm"]
    restart.restore_restart(path, node.state, _run(node, run))
    return node.state._scratch.get("refl_10cm")


@pytest.mark.parametrize("source_streamed", [False, True])
@pytest.mark.parametrize("restore_streamed", [False, True])
def test_ordinary_checkpoint_carries_and_restores_the_held_reflectivity(
        tmp_path, monkeypatch, source_streamed, restore_streamed):
    path, expected = _checkpoint(tmp_path, monkeypatch,
                                 streamed=source_streamed, elapsed=600.0)
    with np.load(path, allow_pickle=False) as archive:
        assert archive.files.count(KEY) == 1, (
            "an ordinary checkpoint dropped the reflectivity held from the last "
            "frame, so a resume at that frame folds zero into REFD_MAX")
        assert archive[KEY].tobytes() == expected.tobytes()
        assert not any(name.startswith("driver/refl_10cm") for name in archive.files)
    restored = _resume(path, monkeypatch, streamed=restore_streamed)
    assert restored is not None
    assert restored.dtype == expected.dtype == np.float32
    assert restored.tobytes() == expected.tobytes()


def test_a_resident_checkpoint_before_any_held_reflectivity_has_no_member(
        tmp_path, monkeypatch):
    # Before its first history-due microphysics call a resident run has no
    # volume at all; the window reads its zero stand-in and nothing is made up.
    source, _, _, _ = _with_held_reflectivity(monkeypatch, streamed=False)
    node = source.root
    del node.state._scratch["refl_10cm"]
    path = restart.write_restart(tmp_path / "early.npz", node.state, node.cfg.run)
    with np.load(path, allow_pickle=False) as archive:
        assert KEY not in archive.files


def _strip(path, tmp_path):
    def old_format(payload, header):
        payload.pop(KEY, None)
    amended = _rewrite_restart_archive(path, tmp_path / "old.npz", old_format)
    path.write_bytes(amended.read_bytes())


@pytest.mark.parametrize("restore_streamed", [False, True])
@pytest.mark.parametrize("elapsed, frame", [(600.0, True), (450.0, False)])
def test_a_checkpoint_without_the_member_still_resumes_and_says_so_at_a_frame(
        tmp_path, monkeypatch, capsys, restore_streamed, elapsed, frame):
    path, _ = _checkpoint(tmp_path, monkeypatch, streamed=False, elapsed=elapsed)
    _strip(path, tmp_path)
    capsys.readouterr()
    restored = _resume(path, monkeypatch, streamed=restore_streamed)
    lines = [line for line in capsys.readouterr().out.splitlines()
             if KEY in line and "REFD_MAX" in line]
    # What such a checkpoint resumed with before: no volume on the resident
    # road, a zeroed transport slot on the streamed one.
    if restore_streamed:
        assert restored is not None and not np.any(restored)
    else:
        assert restored is None
    if frame:
        assert len(lines) == 1, lines
        assert "first history frame after this resume" in lines[0]
    else:
        # Mid-interval the window already holds the frame's reflectivity.
        assert lines == []


@pytest.mark.parametrize("restore_streamed", [False, True])
@pytest.mark.parametrize("run", [dict(gsd_diagnostics=1),
                                 dict(nwp_diagnostics=0)],
                         ids=["gsd", "nwp-off"])
def test_a_run_without_the_native_window_prints_no_note_at_a_frame(
        tmp_path, monkeypatch, capsys, restore_streamed, run):
    # The GSD fork's REFD_MAX is computed from qr/qs/qg on every step and
    # never reads the held volume, and with nwp_diagnostics = 0 no REFD_MAX
    # window runs at all.  Breakage this prevents: a GSD run resumed at a
    # frame from a 3.0.11 checkpoint told the user its first REFD_MAX lacked
    # that frame's reflectivity, which is untrue.
    path, _ = _checkpoint(tmp_path, monkeypatch, streamed=False,
                          elapsed=600.0, run=run)
    _strip(path, tmp_path)
    capsys.readouterr()
    restored = _resume(path, monkeypatch, streamed=restore_streamed, run=run)
    lines = [line for line in capsys.readouterr().out.splitlines()
             if KEY in line and "REFD_MAX" in line]
    if restore_streamed:
        assert restored is not None and not np.any(restored)
    else:
        assert restored is None
    assert lines == []


@pytest.mark.parametrize("restore_streamed", [False, True])
@pytest.mark.parametrize("run", [dict(gsd_diagnostics=1),
                                 dict(nwp_diagnostics=0)],
                         ids=["gsd", "nwp-off"])
def test_a_run_without_the_native_window_still_carries_the_held_volume(
        tmp_path, monkeypatch, restore_streamed, run):
    # No REFD_MAX window reads the volume in these runs, but the canonical
    # state digest hashes it whenever the slot exists, so a checkpoint that
    # dropped it would leave a run resumed at a frame with a different
    # digest from its uninterrupted run until the next history-due
    # microphysics call.  Breakage this prevents: narrowing the member to
    # the native window's runs.
    from woof import state_digest
    source, _, _, _ = _with_held_reflectivity(monkeypatch, streamed=False)
    assert KEY in state_digest._canonical_extra_manifest(source.root.state)
    path, expected = _checkpoint(tmp_path, monkeypatch, streamed=False,
                                 elapsed=600.0, run=run)
    with np.load(path, allow_pickle=False) as archive:
        assert archive.files.count(KEY) == 1
        assert archive[KEY].tobytes() == expected.tobytes()
    restored = _resume(path, monkeypatch, streamed=restore_streamed, run=run)
    assert restored is not None
    assert restored.tobytes() == expected.tobytes()


@pytest.mark.parametrize("nwp, gsd, note", [(1, 0, True), (1, 1, False),
                                            (0, 1, False), (0, 0, False)])
def test_the_note_follows_the_native_window_switch(monkeypatch, nwp, gsd, note):
    source, _, _, _ = _with_held_reflectivity(monkeypatch, streamed=False)
    cfg = dataclasses.replace(source.root.cfg.run, nwp_diagnostics=nwp,
                              gsd_diagnostics=gsd)
    from woof.core import nwp_diagnostics
    assert nwp_diagnostics.active(cfg) is note
    line = restart.held_reflectivity_absence_note("old.npz", (), cfg, 600.0)
    assert (line is not None) is note


def test_the_restart_page_names_the_member_and_the_native_scope():
    # docs/public/RESTARTS.md tells a user what a resume at a frame writes in
    # REFD_MAX and that native WRF 4.7.1 keeps no refl_10cm in its restart
    # file.  Breakage this prevents: the page and the engine naming different
    # carried members, or the page dropping the native-restart scope.
    from pathlib import Path
    page = (Path(__file__).resolve().parents[1] / "docs" / "public"
            / "RESTARTS.md").read_text(encoding="utf-8")
    for slot in restart.HELD_OUTPUT_SCRATCH_SLOTS:
        assert f"`scratch/{slot}`" in page
    assert "WRF 4.7.1" in page
    assert "not a natively restarted `wrf.exe` run" in page
