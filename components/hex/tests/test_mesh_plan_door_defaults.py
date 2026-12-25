"""`mesh-plan --global-mesh` takes `global`'s physics default, and every composing door gives its card back when the
forecast ends, before it waits for the first look (woof hex 0.7.12).

THE BREAKAGES THESE PREVENT (woof hex 0.7.11 public-package chain, one RTX 5090, 18 Dec 2026):
- `mesh-plan --global-mesh --generate --run --source gfs` ran convection_permitting where `woof hex global` from the
  same GFS start runs gfs_v17; its plan line named the suite but not that gfs_v17 was passed over or how to ask.
- the door gave its card back after look.finish(): the card sat at 0 % from the forecast's end (07:30:33Z) to the
  command's end (07:34:24Z); the host's pool offers a phase file and no GPU_DONE, so it was never told at all; and
  the live draws inherited the card, so a renderer context of theirs held it after the forecast.
"""
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex import card_fit, card_lease, card_queue, export_door, first_look, global_door, mesh_plan_door, mesh_point
from woof.hex import mesh_rows
from woof.hex.cli import build_parser
from woof.hex.errors import MpasPortError

EARLIER = "--physics-suite convection_permitting"  # 15 km cells: the plain set (the storm physics is for under 10 km)


def _args(tmp_path, *extra, card="96gb"):
    return build_parser().parse_args(["mesh-plan", "--global-mesh", "--point", "40,-98", "--background-km", "60",
                                      "--fine-dx-m", "15000", "--radius-km", "1800", "--card", card,
                                      "--out-dir", str(tmp_path), *extra])


def _sized(monkeypatch, cells=216000):
    from woof.hex.swath import sizing
    monkeypatch.setattr("woof.hex.engines.resolve", lambda *a: Path("/engine"))
    monkeypatch.setattr(sizing, "dry_run", lambda *a, **k: {"predicted_cells": cells})


def _plan(tmp_path, monkeypatch, *extra):
    _sized(monkeypatch)
    out = tmp_path / "plan.json"
    assert mesh_plan_door.run_global_mesh(_args(tmp_path, "--out", str(out), *extra)) == 0
    return json.loads(out.read_text())


def test_a_plain_zoom_globe_from_gfs_runs_gfs_v17_by_the_global_rule_and_words(tmp_path, monkeypatch, capsys):
    receipt = _plan(tmp_path, monkeypatch, "--source", "gfs")
    assert receipt["prediction_before_generation"]["physics"]["suite"] == "gfs_v17"
    line = capsys.readouterr().err
    # global's words (global_default_suite), with this door's name and the exact flags of its earlier default
    assert ("woof hex mesh-plan: physics gfs_v17 (GFS v17), the default for a global run from --source gfs "
            "(the GFS analysis itself).") in line
    assert f"{EARLIER} runs the mesh's earlier default instead." in line
    choice = receipt["physics_choice"]
    assert choice["suite"] == "gfs_v17" and choice["earlier"] == "convection_permitting"
    assert choice["line"] in line


def test_the_global_door_keeps_its_own_words(monkeypatch, capsys):
    """The rule's words on `global` are unchanged: only the door's name and its way of naming a suite differ."""
    monkeypatch.setattr("woof.hex.turbo_controls.apply_gfs_v17_fast_default", lambda suite: None)
    args = SimpleNamespace(command="global", forecast_arg=[], physics_row=None, source="gfs")
    assert global_door.global_default_suite(args, {"route": "mpas"}, {"nominal_dx_m": 60000.0}) == "gfs_v17"
    err = capsys.readouterr().err
    assert err.startswith("woof hex global: physics gfs_v17 (GFS v17), the default for a global run from --source gfs")
    assert "--physics-suite convection_permitting runs the mesh's earlier default instead." in err


def test_a_named_suite_wins_and_prices_what_was_named(tmp_path, monkeypatch, capsys):
    receipt = _plan(tmp_path, monkeypatch, "--source", "gfs", "--physics-suite", "convection_permitting",
                    "--forecast-arg=--physics-profile=hrrr-like-aerosol")
    physics = receipt["prediction_before_generation"]["physics"]
    assert (physics["suite"], physics["profile"]) == ("convection_permitting", "hrrr-like-aerosol")
    assert "physics_choice" not in receipt and "physics gfs_v17" not in capsys.readouterr().err


def test_a_start_with_no_gfs_v17_row_keeps_the_earlier_default_and_says_why(tmp_path, monkeypatch, capsys):
    # A plan with no --source is priced on the start its run would take (here GFS: an 1,800 km core is wider than
    # HRRR's map), so on that start's physics.  THE BREAKAGE (0.7.13): it was priced on convection_permitting, 10,062
    # MiB, where the GFS run of the same mesh asks 14,972.
    receipt = _plan(tmp_path, monkeypatch)
    assert receipt["prediction_before_generation"]["physics"]["suite"] == "gfs_v17"
    assert "physics     gfs_v17, as a run from gfs takes (--source names another start)" in capsys.readouterr().out
    args = SimpleNamespace(command="mesh-plan", global_mesh=True, forecast_arg=[], physics_row=None, source="hrrr")
    assert global_door.global_default_suite(args, {"route": "mpas"}, {"nominal_dx_m": 15000.0}, source="hrrr") is None
    assert "gfs_v17 is the default only from a source with a gfs_v17 start" in capsys.readouterr().err


def test_a_refusal_for_the_default_names_the_earlier_default(tmp_path, monkeypatch):
    _sized(monkeypatch)
    monkeypatch.setattr(card_fit, "run_stage", lambda *a, **k: pytest.fail("must not start"))
    with pytest.raises(MpasPortError) as refused:
        mesh_plan_door.run_global_mesh(_args(tmp_path, "--generate", "--source", "gfs", card="32gb"))
    words = str(refused.value)
    assert "gfs_v17 is this run's default, not a suite it named" in words
    assert f"{EARLIER} runs the mesh's earlier default (convection_permitting)" in words


def _bind(tmp_path, monkeypatch, order):
    """The whole zoom-globe binding with every engine stood in (test_global_vr_mesh_plan's harness)."""
    from woof.hex import init_sources
    from woof.hex.swath import sizing
    binary = tmp_path / "engine"
    binary.write_bytes(b"binary")
    monkeypatch.setattr("woof.hex.engines.resolve", lambda *a: binary)
    monkeypatch.setattr(init_sources, "resolve_writer", lambda *a: binary)
    monkeypatch.setattr(init_sources, "resolve_vtable", lambda *a: binary)
    monkeypatch.setattr(sizing, "dry_run", lambda *a, **k: {"predicted_cells": 216000})
    monkeypatch.setattr(mesh_point, "resolve_geog", lambda *a: tmp_path)
    monkeypatch.setattr(mesh_point, "static_coordinate_errors", lambda *a: [])
    monkeypatch.setattr(mesh_point, "admit_pair", lambda *a, **k:
                        {"n_cells": 215000, "timestep_choice": {"dt_seconds": 90}, "regional": False})
    row = SimpleNamespace(name="generated-row", n_cells=215000, as_dict=lambda: {"name": "generated-row"})
    monkeypatch.setattr(mesh_rows, "describe_resolution_spec", lambda **k: row)
    monkeypatch.setattr(mesh_rows, "write_rows", lambda path, rows: path.write_text("runtime rows"))

    def run(argv, *, name, directory, env):
        order.append(name)
        if name == "mesh-template":
            Path(argv[argv.index("--out") + 1]).write_bytes(b"template grid")
        if name == "init-source":
            (tmp_path / "init").mkdir()
            (tmp_path / "init" / "init-source-receipt.json").write_text(json.dumps({"source": "gfs"}))
        return {"returncode": 0, "wall_seconds": 10, "peak_process_vram_mib": 16000}

    class Background:
        started_utc = "2026-12-18T00:00:00+00:00"

        def __init__(self, argv):
            self.argv = [str(a) for a in argv]

        def finish(self):
            return {"stage": "init-source-decode", "returncode": 0, "wall_seconds": 1.0, "log": "decode.log"}

        def cancel(self):
            pass

    monkeypatch.setattr(card_fit, "run_stage", run)
    monkeypatch.setattr(card_fit, "start_stage", lambda argv, **k: Background(argv))
    monkeypatch.setattr("woof.hex.moving_mesh.rotate_grid", lambda source, output, **k: (
        Path(output).write_bytes(b"rotated"), {"sha256": "rotated", "wall_seconds": 0.1})[1])

    class Look:
        def __init__(self, *a, **k):
            pass

        def start(self):
            order.append("first-look-start")

        def finish(self, timeout=None):
            order.append("first-look-finish")
            return {"status": "drawn"}

        def receipt(self):
            return None

    monkeypatch.setattr(first_look, "FirstLook", Look)
    monkeypatch.setattr(card_lease, "gpu_work_done", lambda env=None: order.append("card-given-back") or True)


def test_the_zoom_globe_gives_its_card_back_when_the_forecast_ends_before_the_first_look(tmp_path, monkeypatch):
    order = []
    _bind(tmp_path, monkeypatch, order)
    request = _args(tmp_path, "--generate", "--run", "--source", "gfs", "--cycle", "2023-03-31T12",
                    "--physics-suite", "convection_permitting")
    assert mesh_plan_door.run_global_mesh(request) == 0
    forecast = order.index("forecast")
    assert order[forecast + 1:forecast + 3] == ["card-given-back", "first-look-finish"]
    assert order.index("products") > order.index("first-look-finish")
    receipt = json.loads((tmp_path / "global-vr-receipt.json").read_text())
    assert receipt["card_given_back_before_first_look"] is True and receipt["card_given_back_before_products"] is True
    assert receipt["card_given_back_utc"]


def test_the_global_door_gives_its_card_back_before_the_first_look(tmp_path, monkeypatch):
    order = []
    _bind(tmp_path, monkeypatch, order)
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    monkeypatch.setattr(global_door, "_run_door", lambda argv, env: order.append(str(argv[0])) or 0)
    monkeypatch.setattr(global_door, "forecast_memory_refusal", lambda value: None)
    args = build_parser().parse_args(["global", "--row", "global-120km", "--cycle", "2026-10-11T12",
                                      "--work-dir", str(tmp_path / "run"), "--cache-dir", str(tmp_path / "cache"),
                                      "--stage", "all", "--skip", "mesh", "--skip", "static", "--skip", "init",
                                      "--skip", "export", "--skip", "score"])
    assert global_door.run_global(args) == 0
    assert order.index("card-given-back") < order.index("first-look-finish")


def _queue(monkeypatch, tmp_path, name, *, prefix=""):
    for key in card_queue.all_names({card_queue.PREFIX_ENV: "SITE_POOL_"}):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(card_queue.PREFIX_ENV, prefix)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("GPUWM_NO_LOCAL_GPU", raising=False)
    path = tmp_path / name
    monkeypatch.setenv(f"{prefix or card_queue.PREFIX}PHASE", str(path))
    return path


def _answer(path, seen):
    """The pool's side: read the request, answer it in FILE.ack with its seq."""
    def answer():
        for _ in range(200):
            if path.is_file():
                request = json.loads(path.read_text())
                seen.append(request)
                path.with_name(path.name + ".ack").write_text(json.dumps({"seq": request["seq"], "phase": "cpu"}))
                return
            time.sleep(0.01)
    thread = threading.Thread(target=answer)
    thread.start()
    return thread


@pytest.mark.parametrize("prefix", ["", "SITE_POOL_"])
def test_a_phase_queue_gets_the_card_back(tmp_path, monkeypatch, prefix):
    path = _queue(monkeypatch, tmp_path, f"phase-{os.getppid()}-token.json", prefix=prefix)
    seen, env = [], {"CUDA_VISIBLE_DEVICES": "0"}
    thread = _answer(path, seen)
    assert card_lease.gpu_work_done(env) is True
    thread.join()
    assert seen[0]["phase"] == "cpu" and seen[0]["keep_mib"] == 0
    assert env == card_lease.CPU_ONLY and os.environ["CUDA_VISIBLE_DEVICES"] == ""


def test_only_the_leases_own_command_tells_a_phase_queue(tmp_path, monkeypatch):
    path = _queue(monkeypatch, tmp_path, f"phase-{os.getppid() + 1}-token.json")
    env = {"CUDA_VISIBLE_DEVICES": "0"}
    assert card_lease.gpu_work_done(env) is False
    assert not path.exists() and env == {"CUDA_VISIBLE_DEVICES": "0"} and os.environ["CUDA_VISIBLE_DEVICES"] == "0"


def test_every_first_look_draw_starts_with_no_visible_card(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    seen = []

    class Proc:
        def __init__(self, argv, **kwargs):
            seen.append(kwargs["env"])

    monkeypatch.setattr(first_look.subprocess, "Popen", Proc)
    look = first_look.FirstLook(tmp_path / "forecast", grid="g.nc", init="i.nc", start_time="2026-12-18_00:00:00",
                                out=tmp_path / "products", case="c", log=tmp_path / "first-look.log")
    frame = tmp_path / "forecast" / "history.2026-12-18_00.00.00.nc"
    assert look._launch([frame], first=True) and look._launch([frame], first=False)
    assert all(env["CUDA_VISIBLE_DEVICES"] == "" and env["GPUWM_NO_LOCAL_GPU"] == "1" for env in seen)
    # Vulkan ignores CUDA_VISIBLE_DEVICES: the sounding renderer is told to draw on the CPU by name
    assert all(env["GPUWM_SOUNDINGS_RENDERER"] == "cpu" for env in seen)


def test_the_live_export_starts_with_no_visible_card(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(export_door, "live_export_command", lambda *a, **k: ["export", "--follow"])
    seen = []
    monkeypatch.setattr("subprocess.Popen", lambda argv, **kwargs: seen.append(kwargs["env"]))
    export_door.LiveExport(tmp_path, grid="g", init="i", start_time="s", frames=2, log=tmp_path / "x.log").start()
    assert seen[0]["CUDA_VISIBLE_DEVICES"] == "" and seen[0]["GPUWM_SOUNDINGS_RENDERER"] == "cpu"
