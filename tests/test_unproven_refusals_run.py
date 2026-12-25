"""Refusals that named no breakage now run, with one log line.

The refusal audit of 3 Dec 2026 found checks that refused a run only because
it had not been measured ('unproven', 'not certified', 'not replayed', a cap
nobody set).  Each now starts; what was measured lives in the docs.  These are
the CPU-tier checks that each one starts.
"""
from __future__ import annotations

import pytest


def test_go_runs_on_when_the_compile_probe_only_timed_out(monkeypatch, capsys):
    from woof import doctor, go_cli

    monkeypatch.setattr(doctor, "no_local_gpu", lambda: False)
    monkeypatch.setattr("woof.local_gpu.no_local_gpu", lambda: False)
    monkeypatch.setattr(doctor, "_cuda_headers_check", lambda **_kw: doctor.Check(
        "CUDA kernel headers", "info",
        "not judged -- the cold compile did not finish (no answer within 180 s)",
        brief="compile timed out", blocking=False))
    go_cli._require_forecast_device()
    assert "GPU readiness not judged (compile timed out)" in capsys.readouterr().err


def test_go_still_refuses_a_measured_compile_failure(monkeypatch):
    from woof import doctor, go_cli

    monkeypatch.setattr("woof.local_gpu.no_local_gpu", lambda: False)
    monkeypatch.setattr(doctor, "_cuda_headers_check", lambda **_kw: doctor.Check(
        "CUDA kernel headers", "missing", "NVRTC_ERROR: cuda_fp16.h not found", "remedy",
        action="pip install 'cupy-cuda13x[ctk]'", brief="toolkit headers missing"))
    with pytest.raises(go_cli.GoRefusal, match="GPU readiness is missing"):
        go_cli._require_forecast_device()


def test_held_radiation_windows_are_judged_and_run_like_any_other():
    # 235: the gates scoped a held-radiation window's finite differences out by name and the command took
    # --held-radiation refuse, for a php miss that radiation every step shows as well (docs/adjoint.md,
    # "Held radiation")
    import argparse
    import inspect
    from types import SimpleNamespace
    from woof.ad.cli import register_cli
    from woof.ad.regional import gates
    assert "held_radiation" not in inspect.signature(gates._scoped_out).parameters
    # The words stay as a name for programs that import them; no gate reads them.
    assert inspect.getsource(gates).count("HELD_RADIATION_SCOPE") == 1
    assert gates._scoped_out(6, "smooth", SimpleNamespace(diff_6th_opt=2)) is None
    p = argparse.ArgumentParser()
    register_cli(p.add_subparsers())
    args = p.parse_args(["sensitivity", "storm32", "--steps", "2", "--measure", "thp"])
    assert args.held_radiation == "allow"
    args = p.parse_args(["sensitivity", "storm32", "--steps", "2", "--measure", "thp", "--held-radiation", "refuse"])
    assert args.func(args) == 2       # said at once, before a case is read


def _nested_folder(monkeypatch, tmp_path, feedback):
    from types import SimpleNamespace
    from woof import wrfinput_door
    from woof.ad.regional import suite
    domain = SimpleNamespace(run=SimpleNamespace(nx=10, ny=10, nz=5, dx=3000.0, dt=18.0, radt=0.0))
    run = SimpleNamespace(experiment=SimpleNamespace(domains=[domain, domain], feedback=feedback,
                                                     start_time="2026-12-03"),
                          restart_paths=None, directory=tmp_path)
    monkeypatch.setattr(wrfinput_door, "resolve_wrfinput_run", lambda folder, **kw: run)
    monkeypatch.setattr(suite, "check_config", lambda cfg: None)


def test_a_one_way_nested_folder_runs_d01_alone(monkeypatch, tmp_path, capsys):
    from woof.ad.regional import door
    _nested_folder(monkeypatch, tmp_path, feedback=0)
    shape = door.check_wrfinput(tmp_path)
    assert (shape["nx"], shape["ny"]) == (10, 10)
    assert "feedback = 0 (one-way nesting)" in capsys.readouterr().err


def test_a_two_way_nested_folder_is_still_refused(monkeypatch, tmp_path):
    from woof.ad.regional import door
    from woof.ad.regional.suite import RefusedOption
    _nested_folder(monkeypatch, tmp_path, feedback=1)
    with pytest.raises(RefusedOption, match="feedback = 1"):
        door.check_wrfinput(tmp_path)


def test_a_moved_hex_file_pin_is_one_line_not_a_stale_twin(monkeypatch, capsys):
    from woof.ad.gfs_v17 import pins

    class Twin:
        slot = "dynamics"
        forward = ("hexfile:cuda_driver.py", "file:core/gfs_v17_bind.py")

    monkeypatch.setattr(pins, "load", lambda: {"dynamics": {"hexfile:cuda_driver.py": "0" * 64,
                                                            "file:core/gfs_v17_bind.py": "own"}})
    monkeypatch.setattr(pins, "digest", lambda item: "own" if item.startswith("file:") else "1" * 64)
    pins._HEXFILE_NOTED.clear()
    assert pins.stale(Twin) == []
    assert "cuda_driver.py of the installed woof hex" in capsys.readouterr().err
    # woof's own files still make a twin stale
    monkeypatch.setattr(pins, "digest", lambda item: "moved")
    assert pins.stale(Twin) == ["file:core/gfs_v17_bind.py"]


def _backend_variable_restored_after(monkeypatch):
    """Clear WOOF_BACKEND so that teardown puts back whatever it was, absent included.

    woof.backend.select writes os.environ itself, and monkeypatch.delenv on an absent name
    records nothing to restore, so the "hip" written below outlived this test and sent every
    later test in the same process down the ROCm path: tests/test_spot_restart_request.py
    failed loading /opt/rocm/lib/libamdhip64.so on a machine with no ROCm (3.0.16 run of
    15 Dec 2026).  setenv first records the original state.
    """
    monkeypatch.setenv("WOOF_BACKEND", "")
    monkeypatch.delenv("WOOF_BACKEND")


def test_a_rocm_only_cupy_selects_the_amd_backend_with_one_line(monkeypatch, capsys):
    import woof.backend as backend

    _backend_variable_restored_after(monkeypatch)
    monkeypatch.setattr(backend, "rocm_only_cupy", lambda: True)
    monkeypatch.setattr(backend, "_selected", None)
    assert backend.consume_backend_option(["run", "case.toml"]) == ["run", "case.toml"]
    assert backend.os.environ["WOOF_BACKEND"] == "hip"
    assert "ROCm build" in capsys.readouterr().err
    # An explicit --backend cuda still wins.
    monkeypatch.delenv("WOOF_BACKEND", raising=False)
    backend.consume_backend_option(["--backend", "cuda", "run"])
    assert backend.os.environ["WOOF_BACKEND"] == "cuda"


def test_a_cuda_cupy_leaves_the_default_alone(monkeypatch):
    import woof.backend as backend

    _backend_variable_restored_after(monkeypatch)
    monkeypatch.setattr(backend, "rocm_only_cupy", lambda: False)
    backend.consume_backend_option(["run"])
    assert "WOOF_BACKEND" not in backend.os.environ
