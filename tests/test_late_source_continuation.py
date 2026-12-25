"""`woof go CONFIG` again continues the forecast a late source stopped.

A lead later than its budget ends an as-posted forecast with exit 75 and a
checkpoint at the seam.  The same command typed again used to start at hour
0, and the restart command the pages named was refused because the
preparation it named had failed with the source.  These hold the fix: the
same command restores that checkpoint on a copy of the published intervals,
with a producer beside it for the rest.

CPU-only: the forecast and the stage processes are doubled as in
test_go_prepare_only_resume; the prefix copy and the producer that finishes
it are the real ones.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

import woof.late_source as late_source
from woof.ingest import boundary_stream as stream
from woof.ingest.stream_resume import DESCRIPTOR_NAME, verify_prefix
from test_boundary_stream import _assert_same_interval, _chained_tree, _snapshots
from test_go_chain import _a_card_whose_free_vram_this_file_decides  # noqa: F401  (fixture)
from test_go_chain_events import (  # noqa: F401  (fixtures)
    _a_gpu_runtime_this_file_decides, _a_renderer_catalog_this_file_decides,
    _run_a_chain, gfs_config, staged_geog)
from test_go_prepare_only_resume import _capture_launch, _second_step
import woof.go_cli as go_cli

BEHIND = {"event": "source_behind", "source": "gfs", "cycle": "2026-09-30T12",
          "lead": 6, "model_elapsed_seconds": 10800.0, "frames_kept": 4}
FAILED = {"event": "failed", "status": "FAILED", "exit_code": 75,
          "error_class": "SourceBehind"}


def _records(folder: Path, *records) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "events.jsonl").open("a", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record) + "\n")


def _checkpoint(folder: Path, name="wrfrst_d01") -> Path:
    path = folder / "run" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"checkpoint")
    return path


def test_only_a_run_that_ended_on_a_late_lead_with_a_checkpoint_is_continued(tmp_path):
    late = tmp_path / "late"
    checkpoint = _checkpoint(late)
    _records(late, {**BEHIND, "checkpoint": str(checkpoint)}, FAILED)
    stop = late_source.late_source_stop(late)
    assert stop["checkpoint"] == checkpoint.resolve() and stop["lead"] == 6
    assert "gfs f006 was late" in late_source.say(stop) and "at 3 h" in late_source.say(stop)

    # A run folder moved since still holds its checkpoint.
    moved = tmp_path / "moved"
    late.rename(moved)
    assert late_source.late_source_stop(moved)["checkpoint"].parent.parent == moved.resolve()

    none = tmp_path / "none"
    _records(none, {**BEHIND, "checkpoint": None}, FAILED)
    assert late_source.late_source_stop(none) is None

    finished = tmp_path / "finished"
    _records(finished, {**BEHIND, "checkpoint": str(_checkpoint(finished))}, FAILED,
             {"event": "completed"})
    assert late_source.late_source_stop(finished) is None

    running = tmp_path / "running"
    _records(running, {**BEHIND, "checkpoint": str(_checkpoint(running))})
    assert late_source.late_source_stop(running) is None
    assert late_source.late_source_stop(tmp_path / "absent") is None


def test_a_continuation_that_stopped_before_a_checkpoint_uses_the_one_it_restored(tmp_path):
    first = tmp_path / "run"
    checkpoint = _checkpoint(first)
    _records(first, {**BEHIND, "checkpoint": str(checkpoint)}, FAILED)
    assert late_source.continued_folder(first) == first / "continued-1"
    second = first / "continued-1"
    _records(second, {"event": "resolved_plan", "run_options": {"restart": str(checkpoint)}},
             {**BEHIND, "checkpoint": None}, FAILED)
    stop = late_source.late_source_stop(first)
    assert stop["folder"] == second and stop["checkpoint"] == checkpoint.resolve()
    assert late_source.continued_folder(first) == first / "continued-2"
    # The continued forecast finished: nothing is left to continue.
    _records(second, {"event": "completed"})
    assert late_source.late_source_stop(first) is None


PRODUCE = '''
from pathlib import Path
import sys
sys.path.insert(0, str(Path(sys.argv[2]).parent)); sys.path.insert(0, sys.argv[2])
from test_boundary_stream import _chained_tree,_snapshots,_frames,_times,PROOF_HEAD
pack=_snapshots()
writer,root=_chained_tree(Path(sys.argv[1]),pack,name="producer",stop_after=0)
frames=_frames(pack)
for index in (1,2):
    writer.write_segment(index,frames.interval(index,_times(len(pack))))
receipt=writer.seal_cache()
writer.publish({**PROOF_HEAD,"prepared_cache":{"content_sha256":receipt["content_sha256"]},
                "boundary_stream":writer.boundary_stream_proof()})
'''


@pytest.mark.parametrize("stopped_at", [60.0, 3600.0])
def test_the_stopped_preparation_is_copied_and_its_rest_is_produced(tmp_path, monkeypatch, stopped_at):
    """The failed preparation binds no forecast; its published prefix does.

    A late lead stops a forecast at the end of the last published interval (3600), so the interval after it is the
    missing one: asking for it refused every real continuation and started the forecast again at hour 0.
    """

    writer, original = _chained_tree(tmp_path, _snapshots(), name="original", stop_after=0)
    writer._stop_heartbeat(final="stopped")
    stream._write_json_atomic(stream.stream_dir(original) / stream.FAILED_NAME,
                              {"reason": "gfs f006 is late"})
    monkeypatch.setattr("woof.io.restart.read_restart_header",
                        lambda path: {"elapsed_seconds": stopped_at,
                                      "lateral_boundary_prefix": {"intervals": [{}]}})
    work = tmp_path / "continuation"
    work.mkdir()
    prefix = late_source.seal_stopped_prefix(original, tmp_path / "wrfrst", work)
    assert (prefix / DESCRIPTOR_NAME).is_file()
    assert not (stream.stream_dir(prefix) / stream.FAILED_NAME).exists()

    script = tmp_path / "produce.py"
    script.write_text(PRODUCE, encoding="utf-8")
    command = late_source.producer_command("case.toml", prefix, work)
    assert command[command.index("--producer") + 1:][:5] == [
        sys.executable, "-m", "woof", "go", "case.toml"]
    assert "--prepare-only" in command
    command = [*command[:command.index("--producer") + 1], sys.executable, str(script),
               str(work), str(Path(__file__).parent)]
    producer = late_source.Producer(command, prefix=prefix, log=work / "log")
    try:
        producer.wait_alive()
    finally:
        producer.settle(finished=True)
    assert producer.process.returncode == 0, (work / "log").read_text()
    _descriptor, head = verify_prefix(prefix)
    stream.verify_seal(prefix, head=head)
    left = stream.StreamedIntervals(prefix, head=head)
    right = stream.StreamedIntervals(work / "producer", head=head)
    for index in range(3):
        _assert_same_interval(left[index], right[index])


def test_a_producer_that_cannot_begin_is_said(tmp_path):
    producer = late_source.Producer([sys.executable, "-c", "raise SystemExit(3)"],
                                    prefix=tmp_path, log=tmp_path / "log")
    with pytest.raises(RuntimeError, match="ended 3 before it began"):
        producer.wait_alive()
    producer.settle(finished=False)


class _Producer:
    made: list = []

    def __init__(self, command, *, prefix, log):
        self.command, self.prefix, self.settled = command, prefix, []
        _Producer.made.append(self)

    def wait_alive(self):
        pass

    def settle(self, *, finished):
        self.settled.append(finished)


@pytest.fixture
def stopped_run(tmp_path, monkeypatch, gfs_config, staged_geog, capsys):
    """A stamped GFS run folder whose forecast a late f006 stopped at 3 h."""

    rc, root = _run_a_chain(tmp_path, monkeypatch, gfs_config, staged_geog,
                            early_render=False,
                            extra_argv=("--prepare-only",))
    assert rc == 0
    (root / go_cli.PREPARE_ONLY_RECORD).unlink()
    events = root / "events.jsonl"
    events.write_text("".join(
        line for line in events.read_text(encoding="utf-8").splitlines(keepends=True)
        if '"completed"' not in line), encoding="utf-8")
    checkpoint = _checkpoint(root)
    _records(root, {**BEHIND, "checkpoint": str(checkpoint)}, FAILED)
    # What the authority stage leaves beside the preparation it binds.
    authority = root / "authority"
    authority.mkdir(exist_ok=True)

    def bound(path, text=None):
        if text is not None:
            path.write_text(text, encoding="utf-8")
        return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    (authority / "authority-receipt.json").write_text(json.dumps({
        "base": {"experiment_config": bound(Path(gfs_config))},
        "generated": {
            "experiment_config": bound(authority / "experiment.toml", "# generated\n"),
            "wps_namelist": bound(authority / "namelist.wps", "&share\n/\n")}}),
        encoding="utf-8")
    capsys.readouterr()
    _Producer.made = []
    monkeypatch.setattr(late_source, "Producer", _Producer)
    monkeypatch.setattr(late_source, "seal_stopped_prefix",
                        lambda prepared, checkpoint, work: work / "prepared")
    _capture_launch(monkeypatch)
    argv = [str(gfs_config), "--outdir", str(tmp_path / "go"),
            "--geog-root", str(staged_geog)]
    return root, checkpoint, argv


def test_the_same_command_continues_from_the_checkpoint(stopped_run, capsys):
    root, checkpoint, argv = stopped_run
    launched = _second_step([*argv, "--late-after-minutes", "90"])
    launch = launched.launch
    assert Path(launch.restart) == checkpoint.resolve()
    assert Path(launch.prepared_root) == root / "continuation" / "prepared"
    assert Path(launch.wps_namelist) == root / "authority" / "namelist.wps"
    assert Path(launched.plan_config).parent == root / "authority"
    # A run folder of its own under the same case folder.
    assert Path(launch.outdir) == root.parent
    # The fetch's own options went to the producer, which reads the folder
    # the stopped run downloaded into.
    assert launch.late_after_minutes is None
    producer, = _Producer.made
    command = producer.command
    assert command[command.index("--late-after-minutes") + 1] == "90.0"
    assert Path(command[command.index("--data-dir") + 1]).parent == (root.parent / "downloads").resolve()
    assert producer.settled[-1] is False   # the doubled launch raised
    said = capsys.readouterr().out
    assert "gfs f006 was late" in said and "continuing it from there" in said


def test_start_over_and_dry_run_do_not_continue(stopped_run, monkeypatch, capsys):
    root, checkpoint, argv = stopped_run

    class Fresh(Exception):
        pass

    def chain(args, **_kwargs):
        assert args.restart is None
        raise Fresh

    monkeypatch.setattr(go_cli, "_go_prepared_main", chain)
    from woof.cli import main
    with pytest.raises(Fresh):
        main(["go", *argv, "--start-over"])
    assert "was late" not in capsys.readouterr().out
    with pytest.raises(Fresh):
        main(["go", *argv, "--dry-run"])
    assert "without --dry-run this command continues it" in capsys.readouterr().out
    assert not _Producer.made and not (root / "continuation").exists()


def test_another_configuration_starts_its_own_run_and_says_why(
        stopped_run, tmp_path, monkeypatch, capsys):
    root, _checkpoint_path, argv = stopped_run

    class Fresh(Exception):
        pass

    monkeypatch.setattr(go_cli, "_go_prepared_main",
                        lambda args, **_k: (_ for _ in ()).throw(Fresh()))
    other = tmp_path / "other.toml"
    other.write_text(Path(argv[0]).read_text(encoding="utf-8") + "\n# edited\n",
                     encoding="utf-8")
    from woof.cli import main
    with pytest.raises(Fresh):
        main(["go", str(other), *argv[1:]])
    said = capsys.readouterr().out
    assert "is not continued" in said and "starts at hour 0" in said
    assert not _Producer.made
