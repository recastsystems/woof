"""A region stopped while it fetched or decoded its source goes on when the same command is given again.

THE BREAKAGE THIS PREVENTS: 0.7.13 to 0.7.15 stopped for good in such a folder ("met/fetch/f00 is not empty but carries no
readable fetch-manifest.json", then "File exists: met/admissions"); see regional_door._clear_cut_attempt.
"""
from pathlib import Path

import pytest

from woof.hex import hrrr_intermediate, regional_door
from woof.hex.cli import build_parser


class Status:
    def __init__(self):
        self.said = []

    def note(self, message):
        self.said.append(message)


def order(tmp_path, *more):
    argv = ["regional", "--point", "38.5,-98", "--fine-dx-m", "3000", "--radius-km", "200", "--source", "hrrr",
            "--cycle", "2024-05-06T18", "--hours", "3", "--work-dir", str(tmp_path / "RUN"), *more]
    args = build_parser().parse_args(argv)
    return args, regional_door.plan(args)


def put(path: Path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def cut_folder(met: Path):
    """What Ctrl-C leaves: hour 0 half downloaded, hour 1 whole, a decode begun."""
    half = put(met / "fetch" / "f00" / "hrrr.t18z.wrfnatf00.grib2.part")
    whole = put(met / "fetch" / "f01" / "hrrr.t18z.wrfnatf01.grib2")
    put(met / "fetch" / "f01" / hrrr_intermediate.HOUR_FETCHED, "{}")
    begun = [put(met / "admissions" / "f00.tsv"), put(met / "native" / "f00.bin"), put(met / "series.tsv"),
             put(met / "MET:2024-05-06_18")]
    return half, whole, begun


def test_unfinished_files_go_and_whole_hours_stay(tmp_path):
    _, value = order(tmp_path)
    met, status = Path(value["paths"]["met"]), Status()
    half, whole, begun = cut_folder(met)
    regional_door._clear_cut_attempt(value, status)
    assert whole.is_file() and not half.parent.exists()
    assert not any(path.exists() for path in begun) and not (met / "admissions").exists()
    assert len(status.said) == 1
    regional_door._clear_cut_attempt(value, status)
    assert len(status.said) == 1            # nothing left to say


def test_a_finished_stage_is_not_touched(tmp_path):
    _, value = order(tmp_path)
    met = Path(value["paths"]["met"])
    half, whole, begun = cut_folder(met)
    put(met / "intermediate-receipt.json", "{}")
    regional_door._clear_cut_attempt(value, Status())
    assert all(path.exists() for path in (half, whole, *begun))


@pytest.mark.parametrize("own", [True, False])
def test_only_the_run_s_own_download_folder_is_cleared(tmp_path, own):
    kept = tmp_path / "my-gribs"
    _, value = order(tmp_path, *([] if own else ["--grib-dir", str(kept)]))
    grib = Path(value["paths"]["grib"])
    cut, edges = put(grib / "rrfs.f000.grib2"), put(grib / "boundaries" / "gfs.f000.grib2")
    regional_door._clear_cut_attempt(value, Status())
    assert edges.is_file() and cut.exists() is (not own)


def test_the_stage_clears_before_it_decodes(tmp_path, monkeypatch):
    args, value = order(tmp_path)
    half, whole, begun = cut_folder(Path(value["paths"]["met"]))
    seen = []
    monkeypatch.setattr(regional_door, "_intermediate_argv", lambda args, value: ["intermediate"])
    monkeypatch.setattr(regional_door, "_cli", lambda argv, status: seen.append(
        [path.exists() for path in (half, whole, *begun)]) or 0)
    regional_door._stage_one_intermediate(args, value, Status())
    assert seen == [[False, True] + [False] * len(begun)]


def test_a_later_stage_without_a_mesh_says_what_to_do(tmp_path):
    _, value = order(tmp_path)
    with pytest.raises(regional_door.RegionalRefusal, match="has no mesh yet: give the same command once with --stage mesh"):
        regional_door._generated(value)


def test_ctrl_c_while_an_hour_is_decoded_ends_the_fetch_ahead_too(tmp_path, monkeypatch):
    """The fetch-ahead thread waited for an hour nobody would read; the run ended after the 60 s limit on a stop."""
    import threading
    from datetime import datetime

    ended = []
    request = hrrr_intermediate.IntermediateRequest(
        hrrr_intermediate.source_row("hrrr"), tmp_path / "grib", datetime(2026, 9, 13, 15), (0, 1, 2, 3),
        hrrr_intermediate.LatLonTarget(41.90, -94.85, 0.025, 0.025, 3, 3), tmp_path / "out")

    class Producer:
        process = None

        def __init__(self, **words): pass
        def start(self): pass
        def wait_preflight(self): pass
        def wait_hour(self, hour): raise KeyboardInterrupt
        def cancel(self): ended.append("decoder")

    monkeypatch.setattr(hrrr_intermediate, "_native_projected_entry", lambda: None)
    monkeypatch.setattr(hrrr_intermediate, "resolve_decoder", lambda *words: tmp_path / "decoder")
    monkeypatch.setattr(hrrr_intermediate, "source_window_for", lambda *words: hrrr_intermediate.SourceWindow(0, 8, 0, 8))
    monkeypatch.setattr(hrrr_intermediate, "_engine_pieces", lambda row: {"resolve_backend": lambda name, **words: None,
                                                                          "producer": Producer})
    monkeypatch.setattr(hrrr_intermediate, "_ensure_hour",
                        lambda request, hour, log: request.out_dir / "fetch" / f"f{hour:02d}")
    monkeypatch.setattr(hrrr_intermediate, "_admit_hour", lambda *words: {})

    def order():
        try:
            hrrr_intermediate.build_intermediates(request, log=lambda text: None)
        except KeyboardInterrupt:
            ended.append("run")

    run = threading.Thread(target=order, daemon=True)
    run.start()
    run.join(20)
    assert ended == ["decoder", "run"]


def test_a_mesh_that_was_cut_off_is_built_again(tmp_path, monkeypatch):
    """The parent mesh was written, the cut was not: the same command stopped at "exists; pass --clobber"."""
    args, value = order(tmp_path)
    mesh, status, seen = Path(value["paths"]["mesh"]), Status(), []
    log = put(mesh / "logs" / "mesh-build.log")
    grid = put(mesh / "point-n38.50w98.00-3000m-r200km.grid.nc")
    monkeypatch.setattr(regional_door, "_start_source_prefetch", lambda *words: None)
    monkeypatch.setattr(regional_door, "_generate_mesh", lambda *words: seen.append(grid.exists()) or {"returncode": 0})
    regional_door._stage_mesh(args, value, status)
    assert seen == [False] and log.is_file() and len(status.said) == 1


def test_files_the_generator_did_not_write_and_finished_meshes_stay(tmp_path):
    mesh, status = tmp_path / "mesh", Status()
    own = put(mesh / "mine.grid.nc")
    regional_door._clear_cut_mesh(mesh, status)
    assert own.is_file() and not status.said


def test_ctrl_c_while_a_mesh_is_copied_from_the_cache_leaves_none_of_it(tmp_path, monkeypatch):
    import json

    from woof.hex import mesh_cache

    key, name = {"argv": []}, mesh_cache.key_sha256({"argv": []})
    files = [{"path": f"m.{end}", "text": False, "sha256": "0"} for end in ("grid.nc", "point-generate.json")]
    put(tmp_path / name / "entry.json", json.dumps({"schema": mesh_cache.SCHEMA, "key": key, "files": files}))

    def cut(source, destination, **words):
        put(destination)
        raise KeyboardInterrupt

    monkeypatch.setattr(mesh_cache, "_copy_hashing", cut)
    with pytest.raises(KeyboardInterrupt):
        mesh_cache.fetch(tmp_path, key, tmp_path / "mesh")
    assert not list((tmp_path / "mesh").iterdir())
