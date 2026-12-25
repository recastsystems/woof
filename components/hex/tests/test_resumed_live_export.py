"""A zoom globe that goes on from a checkpoint: its live export waits only for the frames after it."""
import json

from woof.hex import export_door


def test_a_forecast_from_its_start_waits_for_every_frame():
    assert export_door.resumed_frames(["--physics-suite=hrrrv5"], "2026-12-21_00:00:00", 72, 60) == (73, None)


def test_a_forecast_from_a_checkpoint_waits_for_the_frames_after_it(tmp_path):
    checkpoint = tmp_path / "checkpoint.f051.pkl"
    checkpoint.write_bytes(b"state")
    assert export_door.resumed_frames([f"--restart-from={checkpoint}"], "2026-12-21_00:00:00", 72, 60) == (
        21, "2026-12-23_04:00:00")
    # Named by valid time (the gfs_v17 route), as two words, and with 15-minute frames.
    stamped = tmp_path / "checkpoint.2026-12-21_12.00.00.pkl"
    stamped.write_bytes(b"state")
    assert export_door.resumed_frames(["--restart-from", str(stamped)], "2026-12-21_00:00:00", 24, 15) == (
        48, "2026-12-21_12:15:00")
    # A checkpoint whose time is read from its receipt.
    other = tmp_path / "carrier.pkl"
    other.write_bytes(b"state")
    (tmp_path / "carrier.pkl.json").write_text(json.dumps({"valid_time": "2026-12-21_06:00:00"}))
    assert export_door.resumed_frames([f"--restart-from={other}"], "2026-12-21_00:00:00", 12, 60) == (
        6, "2026-12-21_07:00:00")


def test_the_follower_skips_the_frames_before_the_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setenv(export_door.LIVE_EXPORT_ENVIRONMENT, json.dumps(["--out", str(tmp_path / "export"),
                                                                        "--follow-from", "2026-12-21_00:00:00"]))
    argv = export_door.live_export_command(tmp_path / "forecast", grid="g.nc", init="i.nc",
                                           start_time="2026-12-21_00:00:00", frames=21,
                                           follow_from="2026-12-23_04:00:00")
    assert argv[argv.index("--follow-frames") + 1] == "21"
    assert argv[argv.index("--follow-from") + 1] == "2026-12-23_04:00:00"
    assert argv.count("--follow-from") == 1
    plain = export_door.live_export_command(tmp_path / "forecast", grid="g.nc", init="i.nc",
                                            start_time="2026-12-21_00:00:00", frames=73)
    assert "--follow-from" in plain and plain[plain.index("--follow-from") + 1] == "2026-12-21_00:00:00"
