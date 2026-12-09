"""woof les-batch's first history frame, on the CPU: it waits one step for the
first radiation call's OLR and is otherwise the start state's frame.

The card-level test of the same frame (T2, TH2, Q2, PSFC and OLR of a full-physics
member, and the rest of the frame's words) is in tests/test_les_batch.py.
"""
from pathlib import Path

import numpy as np

from woof.ensemble import les_batch as lb


class _FakeDriver:
    """A physics driver's first-frame surface: OLR held between radiation calls."""

    def __init__(self, shape=(3, 4)):
        self.olr = np.zeros(shape, np.float32)
        self.call_counts = {"radiation": 0}

    def radiate(self, value):
        self.olr[...] = value
        self.call_counts["radiation"] += 1


def test_first_frame_olr_is_the_first_radiation_call(tmp_path, monkeypatch):
    """The first history frame is the start state; its OLR is the first radiation
    call's (which radiates the start state), so the frame waits one step for it.
    Later frames are written as before, from the state at their own time."""
    driver = _FakeDriver()
    state = type("State", (), {"physics": driver})()
    written = []

    def start_frame(state):
        return {"T2": np.full((3, 4), 300.5, np.float32), "OLR": np.array(driver.olr, copy=True), "U": "start"}

    def write_history(state, cfg, member, outdir, seconds, frame=None):
        frame = {"OLR": np.array(driver.olr, copy=True), "U": "later"} if frame is None else frame
        path = Path(outdir) / f"wrfout_{seconds:07.1f}"
        path.write_bytes(np.asarray(frame["OLR"]).tobytes())
        written.append((seconds, frame))
        return path

    def dycore_step(state, cfg):
        driver.radiate(280.0 + len(written))   # radiation runs once, at the first step

    monkeypatch.setattr(lb, "build_member", lambda shape, member: (type("Cfg", (), {"dt": 0.6})(), state))
    monkeypatch.setattr(lb, "_start_frame", start_frame)
    monkeypatch.setattr(lb, "_write_history", write_history)
    monkeypatch.setattr(lb, "_dycore_step", dycore_step)
    monkeypatch.setattr(lb, "_synchronize", lambda: None)
    shape = lb.LesShape(nx=8, nz=8, minutes=0.06, history_interval_s=0.6, warm_steps=1, write_restart=False)
    run = lb.MemberRun(shape, lb.LesMember(0), tmp_path)
    run.build()
    assert [seconds for seconds, _ in written] == [0.0]
    first = written[0][1]
    assert first["U"] == "start" and float(first["T2"].min()) == 300.5
    assert float(first["OLR"].min()) == float(first["OLR"].max()) == 280.0
    assert list(run.receipt["histories_sha256"]) == ["wrfout_00000.0"]


def test_first_frame_olr_untouched_without_a_radiation_call():
    driver = _FakeDriver()
    frame = {"OLR": np.zeros((3, 4), np.float32)}
    assert lb._waits_for_first_radiation(frame, driver)
    assert not lb._fill_start_radiation(frame, driver, calls_before=0)
    assert float(np.abs(frame["OLR"]).max()) == 0.0
    driver.radiate(250.0)
    assert lb._fill_start_radiation(frame, driver, calls_before=0)
    assert float(frame["OLR"].min()) == 250.0
    driver.olr = None   # no top-of-atmosphere longwave producer: nothing to wait for
    assert not lb._waits_for_first_radiation(frame, driver)
