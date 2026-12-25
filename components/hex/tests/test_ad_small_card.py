# SPDX-License-Identifier: Apache-2.0
"""A plain derivative command on a card smaller than the default example's need runs the GFS v17 window (host-only).

THE BREAKAGE THESE PREVENT (woof hex 0.7.13): the plain commands of the README asked for the 120 km hrrrv5 example's
73,156 MiB of card memory, so every card of 48 GB or less was refused, while the GFS v17 window runs on a 32 GB card.
"""

from __future__ import annotations

import pytest

from woof.hex import ad_doors as D
from woof.hex.cli import build_parser

PLAIN = ["--steps", "3", "--metric", "theta_m", "--box", "30,48,-105,-80", "--levels", "1-10"]


@pytest.fixture
def plain(tmp_path, monkeypatch):
    monkeypatch.delenv(D.SMALL_CARD_ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    made = []

    def start(door):
        made.append(door)
        folder = tmp_path / "start"
        (folder / "init").mkdir(parents=True, exist_ok=True)
        return folder

    monkeypatch.setattr(D, "small_card_start", start)

    def args(door="sensitivity", *more):
        words = PLAIN if door != "tangent" else PLAIN[:2]   # the README's words for each command
        return build_parser().parse_args([door, *words, *more, "--out", str(tmp_path / "out")])

    return args, made, tmp_path


@pytest.mark.parametrize("door", ["sensitivity", "tangent", "adjoint-test", "param-grad"])
def test_a_48_gb_card_runs_the_gfs_v17_window(plain, monkeypatch, capsys, door):
    args, made, tmp_path = plain
    monkeypatch.setattr(D, "_first_card_total", lambda _args: 49_140)
    a = args(door)
    assert D.small_card_window(a, door)
    # the README's 3 steps of temperature are 36 minutes here; the gradient doors take the 2 steps run for theta_m
    steps = 2 if door in ("sensitivity", "param-grad") else 3
    assert (a.suite, a.mesh, a.init, a.steps) == ("gfs_v17", "x1.40962", str(tmp_path / "start"), steps)
    assert made == [door]
    said = capsys.readouterr().out
    assert "49,140 MiB in all" in said and "GFS v17 window at 120 km" in said
    from woof.hex.ad import gfs_v17_door
    assert gfs_v17_door.wants(a)


def test_the_restart_runs_the_same_window_without_asking_the_card_again(plain, monkeypatch):
    args, made, tmp_path = plain
    monkeypatch.setattr(D, "_first_card_total", lambda _args: 49_140)
    assert D.small_card_window(args(), "sensitivity")
    monkeypatch.setattr(D, "_first_card_total", lambda _args: pytest.fail("the restart read the card again"))
    again = args()
    assert D.small_card_window(again, "sensitivity") and again.init == str(tmp_path / "start") and made == ["sensitivity"]


def test_a_window_run_for_the_quantity_keeps_its_steps(plain, monkeypatch):
    args, _made, _ = plain
    monkeypatch.setattr(D, "_first_card_total", lambda _args: 49_140)
    a = build_parser().parse_args(["sensitivity", "--steps", "3", "--metric", "ps", "--box", "30,48,-105,-80",
                                   "--out", "se"])
    assert D.small_card_window(a, "sensitivity") and a.steps == 3     # ps was run over 15 steps at 120 km


def test_a_card_that_holds_the_example_runs_the_example(plain, monkeypatch):
    args, made, _ = plain
    monkeypatch.setattr(D, "_first_card_total", lambda _args: 97_887)
    monkeypatch.setattr(D, "example_libraries_not_here", lambda table, row: None)   # a Python 3.14 install of [ad]
    a = args()
    assert not D.small_card_window(a, "sensitivity") and a.suite == "hrrrv5" and made == []


def test_another_python_runs_the_gfs_v17_window(plain, monkeypatch, capsys):
    """THE BREAKAGE THIS PREVENTS (0.7.13): the package installs on any Python, and the README's example refused every
    Python but 3.14, because the example plan replays CuPy's CUB and Thrust modules as built for CPython 3.14."""
    args, made, tmp_path = plain
    monkeypatch.setattr(D, "_first_card_total", lambda _args: 97_887)
    site = tmp_path / "site"   # a Python 3.12 install: cupy's modules carry another name
    (site / "cupy" / "cuda").mkdir(parents=True)
    (site / "cupy" / "cuda" / "cub.cpython-312-x86_64-linux-gnu.so").write_bytes(b"\0")
    monkeypatch.setattr(D, "install_site_packages", lambda: site)
    a = args()
    assert D.small_card_window(a, "sensitivity") and (a.suite, a.mesh, a.steps) == ("gfs_v17", "x1.40962", 2)
    said = capsys.readouterr().out
    assert "is not in this install" in said and "Python 3.14" in said and "runs the GFS v17 window at 120 km" in said
    assert made == ["sensitivity"]


def test_another_build_of_the_files_runs_the_gfs_v17_window(plain, monkeypatch, capsys):
    args, made, tmp_path = plain
    monkeypatch.setattr(D, "_first_card_total", lambda _args: 97_887)
    site = tmp_path / "site"
    table = D.load_table()
    for lib in D.plan_libraries(table, D._row(table, None, "sensitivity")[1]):
        (site / lib["path"]).parent.mkdir(parents=True, exist_ok=True)
        (site / lib["path"]).write_bytes(b"another build")
    monkeypatch.setattr(D, "install_site_packages", lambda: site)
    said = capsys.readouterr().out if D.small_card_window(args(), "sensitivity") else ""
    assert "libcublas.so.13 (cuBLAS of cuda-toolkit 13.4.3) is another build here" in said


@pytest.mark.parametrize("more", [["--row", "hrrrv5-x1.40962"], ["--mesh", "x1.10242"], ["--suite", "gfs_v17"]])
def test_a_command_that_names_its_own_choice_is_not_changed(plain, monkeypatch, more):
    args, made, _ = plain
    monkeypatch.setattr(D, "_first_card_total", lambda _args: 49_140)
    a = args("sensitivity", *more)
    assert not D.small_card_window(a, "sensitivity") and made == []


def test_the_start_is_the_guides_global_run_made_once(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    ran = []

    def fake_run(argv, *a, **k):
        ran.append(argv)
        folder = D.small_card_start_dir()
        (folder / "init").mkdir(parents=True)
        (folder / "init" / "init.nc").write_bytes(b"x")
        return type("P", (), {"returncode": 0})()

    monkeypatch.setattr(D.subprocess, "run", fake_run)
    folder = D.small_card_start("sensitivity")
    assert folder == D.small_card_start("sensitivity") and len(ran) == 1
    words = ran[0][3:]
    assert words[:5] == ["global", "--row", "global-120km", "--cycle", "2024-05-21T00"]
    assert ["--physics-suite", "gfs_v17"] == words[words.index("--physics-suite"):words.index("--physics-suite") + 2]
    # the plan and the start only: the window steps the forecast itself, and no forecast waits for a card first
    assert {w for i, w in enumerate(words) if i and words[i - 1] == "--skip"} >= {"forecast", "products"}


def test_a_start_that_was_not_made_stops_before_any_card(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(D.subprocess, "run", lambda *a, **k: type("P", (), {"returncode": 2})())
    with pytest.raises(D.AdDoorError, match="global exited 2"):
        D.small_card_start("sensitivity")
