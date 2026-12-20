"""An ensemble member's forecast is bound only to a PUBLISHED prepared head.

The defect (gpuwm 3.0.16, 2026-12-17): a
10-member GEFS wofs ensemble failed one minute into ``woof go`` with

    .../members/member-003/prepare/chain/.tmp-7bcb45f8/boundary-stream/head.json
    is not a readable gpuwm-boundary-stream-head-v1

A route writes its head inside a ``.tmp-*`` staging folder and renames that
folder to its output root right after.  The door's head watch
(``recipe_door._HeadWatch``) runs on every member's head event, because the
preparation relay is process-wide, so another member's "prepared head"
event can make it look while this member sits between the head's write and
the rename.  On 3.0.16 it then bound the staging path, which is empty a
moment later.  These tests force that ordering with the writer's own
``publish`` seam; no timing is involved.  The canary's head watch shares
the scan and is held to the same rule.

Every test is CPU-only and needs no device.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np

from woof.core.grid import BaseState, make_vertical_coord
from woof.ensemble import recipe_door
from woof.ingest.boundary_stream import PreparedTreeWriter, read_head
from woof.ingest.lateral_bc import StateBoundaryFrames
from woof.io.restart import STATE_SETUP_ARRAYS


FIELDS = ("u", "v", "theta", "phi", "mu")
PROOF_HEAD = {"schema": "test-proof", "forcing_hours": [0, 1, 2]}

#: Another member's head event, as the process-wide relay delivers it to
#: every member's event stream (runplan._preparation_relay).
HEAD_EVENT = {
    "code": "preparation_progress", "phase": "prepare",
    "message": "Publish prepared head",
    "preparation": {"schema": "gpuwm.prep-stage.v1", "stage": "prepared_head",
                    "event": "finished", "label": "Publish prepared head"}}


def _snapshots(count=3, nz=3, ny=12, nx=14):
    rng = np.random.default_rng(20261217)
    return [{name: rng.standard_normal((nz, ny, nx)) for name in FIELDS}
            for _ in range(count)]


def _initial():
    state = SimpleNamespace(u=np.arange(12, dtype=np.float32).reshape(3, 2, 2))
    for index, name in enumerate(STATE_SETUP_ARRAYS):
        setattr(state, name, np.array([index], dtype=np.float32))
    for name, value in {
            "mub": None, "p_top": 10_000.0, "cf1": 1.0, "cf2": 2.0,
            "cf3": 3.0, "cfn": 4.0, "cfn1": 5.0, "has_msf": True,
            "rotational": True}.items():
        setattr(state, name, value)
    state.lateral_boundaries = None
    base = BaseState(
        mub=np.full((2, 2), 90_000.0), p_top=10_000.0,
        pb=np.full((2, 2, 2), 50_000.0), alb=np.full((2, 2, 2), 0.8),
        thb=np.full((2, 2, 2), 290.0), phb=np.zeros((3, 2, 2)),
        terrain_z=np.zeros((2, 2)))
    return SimpleNamespace(
        state=state, coord=make_vertical_coord(2, hybrid_opt=0), base=base,
        surface_pressure=np.full((2, 2), 99_000.0),
        surface_qv=np.full((2, 2), 0.01))


def _met():
    surface = np.ones((2, 2), dtype=np.float32)
    return SimpleNamespace(fields={
        "LANDSEA": surface, "SKINTEMP": 280.0 * surface,
        "SOILT": np.ones((9, 2, 2), dtype=np.float32),
        "SOILW": np.full((9, 2, 2), 0.2, dtype=np.float32),
        "T2": 279.0 * surface,
        "U10": np.ones((2, 3), dtype=np.float32),
        "V10": np.ones((3, 2), dtype=np.float32)})


def _member_preparation(prepare: Path, *, publish, after_head=lambda: None):
    """A member's route: head in ``chain/.tmp-7bcb45f8``, renamed by ``publish``."""

    snapshots = _snapshots()
    start = datetime(2026, 12, 16, 18)
    times = [start + timedelta(hours=n) for n in range(len(snapshots))]
    seconds = [(t - times[0]).total_seconds() for t in times]
    chain = prepare / "chain"
    staging = chain / ".tmp-7bcb45f8"
    staging.mkdir(parents=True)
    output = chain / "prepared"
    writer = PreparedTreeWriter(
        staging=staging, output_root=output,
        identity={"source": "head-watch-test"}, chained=True, publish=publish)
    frames = StateBoundaryFrames(spec_bdy_width=5, spec_zone=1, relax_zone=4)
    frames.add_snapshot(snapshots[0], index=0)
    head_sha256 = writer.write_head(
        initial_result=_initial(), met=_met(), lbc={
            "spec_bdy_width": 5, "spec_zone": 1, "relax_zone": 4,
            "schedule": [[seconds[k], seconds[k + 1]]
                         for k in range(len(times) - 1)],
            "fields": frames.inventory},
        proof_head=PROOF_HEAD, input_manifest_sha256="0" * 64, forcing=frames)
    assert writer.chained and writer.published
    after_head()
    for index in range(1, len(snapshots)):
        frames.add_snapshot(snapshots[index], index=index)
        writer.write_segment(index - 1, frames.interval(index - 1, times))
        frames.release(index - 1)
    receipt = writer.seal_cache()
    writer.publish({**PROOF_HEAD,
                    "prepared_cache": {"content_sha256": receipt["content_sha256"]},
                    "boundary_stream": writer.boundary_stream_proof()})
    return staging, output, head_sha256


def test_a_head_event_between_the_head_write_and_its_rename_binds_the_published_root(tmp_path):
    """The failing run's ordering, forced: the watch looks inside the window."""

    prepare = tmp_path / "members" / "member-003" / "prepare"
    prepare.mkdir(parents=True)
    bound = []
    watch = recipe_door._HeadWatch(prepare, lambda root, sha: bound.append((Path(root), sha)),
                                   since=time.time() - 1.0)
    seen_in_window = []

    def publish(source, destination):
        # head.json is written and the tree is not yet renamed: another
        # member's head event reaches this member's watch now.
        seen_in_window.append((Path(source) / "boundary-stream" / "head.json").is_file())
        watch("warning", HEAD_EVENT)
        os.replace(source, destination)

    staging, output, head_sha256 = _member_preparation(
        prepare, publish=publish,
        # This member's own event, after write_head returned (mapped_direct's
        # "Publish prepared head" stage ends there).
        after_head=lambda: watch("warning", HEAD_EVENT))

    assert seen_in_window == [True]
    assert not staging.exists()
    assert len(bound) == 1, bound
    root, sha = bound[0]
    # What the member's forecast reads first (stage_cli.resolve_head_bundle).
    # On 3.0.16 this raised "<...>/.tmp-7bcb45f8/boundary-stream/head.json is
    # not a readable gpuwm-boundary-stream-head-v1".
    head = read_head(root, expected_sha256=sha)
    assert root == output
    assert sha == head_sha256 == head["head_sha256"]


def test_concurrent_head_events_call_on_head_once(tmp_path):
    prepare = tmp_path / "prepare"
    prepare.mkdir()
    _staging, output, head_sha256 = _member_preparation(prepare, publish=os.replace)
    calls = []
    barrier = threading.Barrier(8)

    def on_head(root, sha):
        calls.append((Path(root), sha))
        time.sleep(0.05)

    watch = recipe_door._HeadWatch(prepare, on_head, since=time.time() - 60.0)

    def member():
        barrier.wait()
        watch("warning", HEAD_EVENT)

    threads = [threading.Thread(target=member) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert calls == [(output, head_sha256)]


def test_published_heads_skip_staging_folders_and_named_folders(tmp_path):
    from woof.ingest.boundary_stream import published_heads

    def head(*parts):
        path = tmp_path.joinpath(*parts, "boundary-stream", "head.json")
        path.parent.mkdir(parents=True)
        path.write_text("{}", encoding="utf-8")
        return path

    published = head("chain", "prepared")
    nested = head("tree", "hierarchy", "d02")
    head("chain", ".tmp-7bcb45f8")
    head("chain", ".d-0123456789", "inner")
    head("downloads", "cache")
    assert published_heads(tmp_path, skip=("downloads",)) == sorted([published, nested])
    assert published_heads(tmp_path / "missing") == []


def test_the_canary_watch_never_binds_a_staging_head(tmp_path, monkeypatch):
    from woof import stage_cli
    from woof.ensemble import canary

    monkeypatch.setattr(stage_cli, "_schema_index", lambda: {"test-proof": {}})

    class Probe(canary.HeadCanaries):
        def __init__(self):
            self.bound = []
            self.arrived = threading.Event()

        def submit(self, binding):
            self.bound.append(binding)
            self.arrived.set()

        def check(self):
            pass

    probe = Probe()
    directory = tmp_path / "member-003"
    (directory / "prepare").mkdir(parents=True)
    check, stop = probe.watch(directory, source="gefs", config="c.toml", namelist="n.wps")
    try:
        def publish(source, destination):
            # The head sits in staging for three of the watch's 0.2 s polls.
            time.sleep(0.7)
            assert probe.bound == []
            os.replace(source, destination)

        _staging, output, head_sha256 = _member_preparation(
            directory / "prepare", publish=publish)
        assert probe.arrived.wait(5.0)
    finally:
        stop()
    check()
    assert [(Path(row["prepared_root"]), row["head_sha256"]) for row in probe.bound] == [
        (output, head_sha256)]

