# SPDX-License-Identifier: Apache-2.0
"""The EXPERIMENTAL compiled reverse (woof.hex.ad.compiled, --reverse compiled): what ships, what is refused by
name before any card, and that the default route is the one the doors ran before. No GPU: every refusal here comes
before any card is taken. The GPU checks are test_ad_compiled_reverse_gpu.py and
tools/ad/compiled_reverse_forward_bytes.py."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pytest

import woof.hex
from woof.hex import ad_doors as d

PKG = Path(woof.hex.__file__).resolve().parent / "ad" / "compiled"


@pytest.fixture
def opened(monkeypatch):
    """The door's checks on a checked architecture (sm_120) and a checked size (120 km)."""
    from woof.hex.ad.compiled import door as cd
    monkeypatch.setattr(d, "compute_capability", lambda card: "12.0")
    monkeypatch.setattr(cd, "_grid_cells", lambda grid: 40962)
    return cd


def test_the_compiled_route_runs_on_every_architecture_with_one_line_off_the_measured_one(tmp_path, monkeypatch, capsys):
    """0.7.3: --reverse compiled runs on every compute capability; off sm_120 (the measured one) it prints one line.
    The rules compile with NVRTC for the card in hand, and adjoint-test's dot check is the proof on a new card."""
    from woof.hex.ad.compiled import door as cd
    assert cd.COMPILED_REFUSED is None and cd.ARCHS_CHECKED == ("12.0", "8.9")
    grid, init = tmp_path / "g.nc", tmp_path / "i.nc"
    grid.write_bytes(b"")
    init.write_bytes(b"")
    covered = ["--reverse", "compiled", "--dycore-only", "--grid", str(grid), "--init", str(init)]
    for cc, sm in (("8.6", "sm_86"), ("9.0", "sm_90"), ("10.0", "sm_100"), ("12.1", "sm_121"), (None, "could not be read")):
        monkeypatch.setattr(d, "compute_capability", lambda card, cc=cc: cc)
        monkeypatch.setattr(cd, "_grid_cells", lambda grid: 40962)
        assert d.compiled_route(_parse("adjoint-test", "--out", "o", *covered), "adjoint-test") is True
        said = capsys.readouterr().out
        assert "not among the measured architectures (sm_120, sm_89)" in said and sm in said
    monkeypatch.setattr(d, "compute_capability", lambda card: "12.0")
    monkeypatch.setattr(cd, "_grid_cells", lambda grid: 40962)
    assert d.compiled_route(_parse("sensitivity", "--out", "o", *covered), "sensitivity") is True
    assert d.compiled_route(_parse("adjoint-test", "--out", "x"), "adjoint-test") is False
    assert str(_fifteen_km_refusal()).startswith("15 km does not fit one card: measured 100.26 GB")


def _fifteen_km_refusal():
    from woof.hex.ad.compiled.door import CompiledRefusal, choose_mode
    try:
        choose_mode(2621442, 55, 1, 96 * 2**30, 1800 * 2**30, False)
    except CompiledRefusal as error:
        return error
    raise AssertionError("15 km was admitted")


def _parse(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="woof hex")
    d.add_ad_parsers(parser.add_subparsers(dest="command"))
    return parser.parse_args(list(argv))


def _texts(suffixes: tuple[str, ...]):
    for path in sorted(PKG.rglob("*")):
        if path.is_file() and path.suffix in suffixes:
            yield path, path.read_text(encoding="utf-8")


def test_no_restrict_on_any_shipped_kernel_pointer():
    """No pointer of a shipped compiled rule is declared __restrict__ (.cu, .cuh, and CUDA held in .py strings).
    THE BREAKAGE: a __restrict__ view of an in-out array lets the compiler reorder the read and the write of one
    word; the drop's helper headers carried it on four tape pointers."""
    hits = [f"{p.relative_to(PKG)}:{n}" for p, t in _texts((".cu", ".cuh", ".py"))
            for n, line in enumerate(t.splitlines(), 1) if "__restrict__" in line and "test" not in p.name]
    assert hits == [], hits


def test_kernels_ship_and_every_manifest_rule_has_its_sources():
    manifest = json.loads((PKG / "kernels" / "generated" / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) >= 60
    stems = {info["stem"] for info in manifest.values()}
    for stem in stems:
        for part in ("ad", "tl"):
            assert (PKG / "kernels" / "generated" / f"{stem}_{part}.cu").is_file(), (stem, part)
    for name in ("mpas_ad_helpers.cuh", "mpas_special_ad.cu", "mpas_v841_fast_gather_ad.cu",
                 "mpas_dycore_fast_gather_2_ad.cu", "include/ad_dual_rev.cuh"):
        assert (PKG / "kernels" / name).is_file(), name
    for path, text in _texts((".cu", ".cuh")):
        for inc in re.findall(r'#include\s+"([^"]+)"', text):
            assert (path.parent / inc).is_file() or (PKG / "kernels" / inc).is_file() or \
                (PKG / "kernels" / "include" / inc).is_file(), (path.name, inc)


def test_imports_are_package_relative_no_paths_no_compiler():
    """No sys.path insertion, no absolute path, no path-search helper, no nvcc: NVRTC through CuPy only."""
    for path, text in _texts((".py",)):
        assert "sys.path" not in text, path
        assert "_ad_paths" not in text, path
        assert not re.search(r"['\"](/home|/work|/tmp|[A-Za-z]:[\\/])", text), path
        assert "subprocess" not in text, path
        assert "nvcc" not in text.lower(), path
        for m in re.finditer(r"RawModule\(", text):
            window = text[m.start():m.start() + 400]
            assert 'backend="nvrtc"' in window, (path, window[:120])


#: An import of one of the four gfs_v17 derivative modules (the coupled step, its window, its door, the window's
#: start), in any form: ``from woof.hex.ad import gfs_v17_door``, ``from ..ad.gfs_v17_door import PARAMS``,
#: ``import woof.hex.ad.gfs_v17_window``. A mention in a comment or a docstring is not an import.
_GFS_AD = r"gfs_v17_(?:coupled|window|door|forecast_start)\b"
_GFS_AD_IMPORT = re.compile(
    rf"^(?P<indent>[ \t]*)(?:from[ \t]+[\w.]*{_GFS_AD}[ \t]+import\b"
    rf"|from[ \t]+[\w.]+[ \t]+import[ \t]+(?:\([^)]*|[^\n#]*)\b{_GFS_AD}"
    rf"|import[ \t]+[\w.]*{_GFS_AD})", re.MULTILINE)


def _derivative_imports(text: str) -> list[tuple[int, bool]]:
    """(line, at module level) of each import of a gfs_v17 derivative module in ``text``."""
    return [(text.count("\n", 0, m.start()) + 1, m.group("indent") == "") for m in _GFS_AD_IMPORT.finditer(text)]


def test_the_forecast_imports_nothing_of_the_compiled_reverse():
    """Only the adjoint doors, the session and the gfs_v17 derivative modules (the coupled step, its window, its
    door and the window's start, which builds the forecast's dycore on a kernel cache the derivative engine can
    observe; all adjoint modules) import woof.hex.ad.compiled, and the PyTorch bridge (the optional torch extra), whose
    three modules that run the reverse import it inside the function that does. Outside the adjoint package, only the
    hillclimb tools and the PyTorch bridge import one of those four gfs_v17 modules, and only inside the function that
    needs it (the door's metrics, host price, tendency multipliers and reverse), never at module level.

    THE BREAKAGE IT PREVENTS: a forecast that loads the derivative engine on import, so the forward run is no longer
    the run with adjoints off. The 0.7.12 hillclimb fold named the door in hillclimb/climb.py, investigate_plan.py,
    investigate_steps.py and options.py (and in tendency_multipliers.py's comments); the earlier text scan failed
    on the comments. The import check below and the sys.modules check that follows it test the import itself."""
    src = Path(woof.hex.__file__).resolve().parent
    users = sorted(p.relative_to(src).as_posix() for p in src.rglob("*.py")
                   if "ad/compiled" not in p.as_posix() and ("ad.compiled" in p.read_text(encoding="utf-8")
                                                         or "from .compiled" in p.read_text(encoding="utf-8")))
    assert users == ["ad/gfs_v17_coupled.py", "ad/gfs_v17_door.py", "ad/gfs_v17_forecast_start.py",
                     "ad/gfs_v17_window.py", "ad_doors.py", "ad_session.py", "torch_bridge/global_window.py",
                     "torch_bridge/pretrained.py", "torch_bridge/regional.py"], users
    bridge = [f"{rel}:{n}" for rel in users if rel.startswith("torch_bridge/")
              for n, line in enumerate((src / rel).read_text(encoding="utf-8").splitlines(), 1)
              if line.startswith(("import ", "from ")) and "ad.compiled" in line]
    assert bridge == [], bridge
    wrong = []
    for path in sorted(src.rglob("*.py")):
        rel = path.relative_to(src).as_posix()
        if rel.startswith(("ad/", "ad_")):
            continue
        for line, module_level in _derivative_imports(path.read_text(encoding="utf-8")):
            if module_level or not rel.startswith(("hillclimb/", "torch_bridge/")):
                wrong.append(f"{rel}:{line}")
    assert wrong == [], wrong


def test_the_import_pattern_reads_imports_not_mentions():
    found = _derivative_imports(
        "from woof.hex.ad import gfs_v17_door as G\n"
        "def f():\n    from ..ad.gfs_v17_door import PARAMS\n"
        "import woof.hex.ad.gfs_v17_window\n"
        "from woof.hex.ad import (\n    gfs_v17_coupled,\n)\n"
        "# the door's host price (gfs_v17_door.HOST)\n"
        "x = 'woof.hex.ad.gfs_v17_door.PARAMS'\n")
    assert found == [(1, True), (3, False), (4, True), (5, True)], found


def test_importing_the_forecast_and_hillclimb_loads_no_derivative_module():
    """The forecast door, the command line, the tendency multipliers and the hillclimb tools import without loading
    the derivative engine: no woof.hex.ad.compiled module and none of the four gfs_v17 derivative modules."""
    import subprocess
    import sys as _sys
    code = (
        "import sys\n"
        "import woof.hex.cli, woof.hex.forecast_door, woof.hex.tendency_multipliers\n"
        "import woof.hex.hillclimb.climb, woof.hex.hillclimb.options, woof.hex.hillclimb.investigate_plan\n"
        "import woof.hex.hillclimb.investigate_steps\n"
        "bad = sorted(m for m in sys.modules if m.startswith('woof.hex.ad.compiled') or m in (\n"
        "    'woof.hex.ad.gfs_v17_coupled', 'woof.hex.ad.gfs_v17_window', 'woof.hex.ad.gfs_v17_door',\n"
        "    'woof.hex.ad.gfs_v17_forecast_start'))\n"
        "print(','.join(bad))\n")
    env = {k: v for k, v in __import__("os").environ.items()}
    env["PYTHONPATH"] = str(Path(woof.hex.__file__).resolve().parents[1])
    env["CUDA_VISIBLE_DEVICES"] = ""
    out = subprocess.run([_sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "", out.stdout


def test_default_is_the_window_route_and_runs_as_before():
    for door in ("adjoint-test", "sensitivity"):
        args = _parse(door, "--out", "x")
        assert args.reverse == "window"
        assert d.compiled_route(args, door) is False


def _covered(tmp_path: Path, door: str, *extra: str) -> argparse.Namespace:
    grid, init = tmp_path / "g.grid.nc", tmp_path / "init.nc"
    grid.write_bytes(b"")
    init.write_bytes(b"")
    return _parse(door, "--out", str(tmp_path / "o"), "--reverse", "compiled", "--dycore-only",
                  "--grid", str(grid), "--init", str(init), *extra)


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_a_covered_case_is_admitted(tmp_path, door, opened):
    assert d.compiled_route(_covered(tmp_path, door, "--steps", "2", "--card", "0"), door) is True


REFUSALS = [
    ("adjoint-test", ["--reverse", "compiled"], "covers the dry v841 dynamical core step"),
    ("sensitivity", ["--reverse", "compiled"], "covers the dry v841 dynamical core step"),
    ("adjoint-test", ["--dycore-only"], "run only with --reverse compiled"),
    ("sensitivity", ["--dycore-levels", "30"], "run only with --reverse compiled"),
    ("adjoint-test", ["--spill-dir", "/x"], "run only with --reverse compiled"),
    ("sensitivity", ["--reverse-precision", "f64"], "run only with --reverse compiled"),
]

REFUSED_WORDS = [
    ("adjoint-test", ["--plan", "p"], "--plan is refused"),
    ("adjoint-test", ["--row", "r"], "--row is refused"),
    ("sensitivity", ["--mesh", "x1.40962"], "--mesh is refused"),
    ("adjoint-test", ["--cumulus", "cu_ntiedtke"], "--cumulus is refused: no physics scheme"),
    ("sensitivity", ["--hrrrv5-rules", "experimental"], "--hrrrv5-rules is refused"),
    ("adjoint-test", ["--inner-model", "reduced"], "--inner-model is refused"),
    ("sensitivity", ["--physics-mode", "exact"], "--physics-mode is refused"),
    ("adjoint-test", ["--boundary-layer", "taped"], "--boundary-layer is refused"),
    ("adjoint-test", ["--plant-error", "k:1.01"], "--plant-error is refused"),
    ("adjoint-test", ["--record-ranks", "2"], "the compiled door's ranks are --cards A,B"),
    ("sensitivity", ["--rank-plans", "p"], "the compiled door's ranks are --cards A,B"),
    ("adjoint-test", ["--cards", "0,1", "--ad-grad-prec", "f32"], "--ad-grad-prec runs on one card only"),
    ("sensitivity", ["--session", "on"], "--session is refused"),
    ("sensitivity", ["--metric", "qv"], "--metric qv"),
    ("adjoint-test", ["--directions", "all"], "--directions is refused"),
    ("adjoint-test", ["--steps", "0"], "at least one step"),
]


@pytest.mark.parametrize("door,words,said", REFUSALS)
def test_refused_without_the_covered_case(door, words, said, opened):
    with pytest.raises(d.AdDoorError, match=re.escape(said)):
        d.compiled_route(_parse(door, "--out", "x", *words), door)


@pytest.mark.parametrize("door,words,said", REFUSED_WORDS)
def test_refused_by_name_before_any_card(tmp_path, door, words, said, opened):
    with pytest.raises(d.AdDoorError) as caught:
        d.compiled_route(_covered(tmp_path, door, *words), door)
    assert said in str(caught.value) and "Nothing ran" in str(caught.value)


@pytest.mark.parametrize("word", ["--grid", "--init"])
def test_grid_and_init_are_needed(tmp_path, word, opened):
    args = _covered(tmp_path, "adjoint-test")
    setattr(args, word[2:], None)
    with pytest.raises(d.AdDoorError, match=f"needs {word}"):
        d.compiled_route(args, "adjoint-test")


def test_the_door_refuses_before_it_builds_anything(tmp_path, monkeypatch, opened):
    """run_adjoint_test returns the refusal before the dycore builder is reached."""
    from woof.hex.ad.compiled import door as cd

    def boom(*a, **k):
        raise AssertionError("the dycore was built")
    monkeypatch.setattr(cd, "_build", boom)
    monkeypatch.setattr(cd, "_use_card", boom)
    with pytest.raises(d.AdDoorError, match="runs on one card only"):
        d.run_adjoint_test(_covered(tmp_path, "adjoint-test", "--cards", "0,1", "--ad-grad-prec", "auto"))
    with pytest.raises(d.AdDoorError, match="--cumulus is refused"):
        d.run_sensitivity(_covered(tmp_path, "sensitivity", "--cumulus", "cu_ntiedtke"))


def test_session_reverse_word(tmp_path, opened):
    from woof.hex.ad_session import SensitivitySession
    with pytest.raises(d.AdDoorError, match="reverse='bogus'"):
        SensitivitySession(tmp_path / "s", reverse="bogus")
    with pytest.raises(d.AdDoorError, match="covers the dry v841 dynamical core step"):
        SensitivitySession(tmp_path / "s", reverse="compiled")
    grid, init = tmp_path / "g.nc", tmp_path / "i.nc"
    grid.write_bytes(b"")
    init.write_bytes(b"")
    words = ["--dycore-only", "--grid", str(grid), "--init", str(init)]
    with pytest.raises(d.AdDoorError, match="--cumulus is refused"):
        SensitivitySession(tmp_path / "s", reverse="compiled", words=words + ["--cumulus", "cu_ntiedtke"])
    with pytest.raises(d.AdDoorError, match="runs on one card only"):
        SensitivitySession(tmp_path / "s", reverse="compiled", words=words + ["--cards", "0,1", "--ad-grad-prec",
                                                                              "f32"])
    s = SensitivitySession(tmp_path / "s", reverse="compiled", words=words)
    assert s.compiled and s.gradients == 0
    with pytest.raises(d.AdDoorError, match="metric 'qv'"):
        s.gradient("qv")
    s.close()


def test_help_labels_it_experimental():
    parser = argparse.ArgumentParser(prog="woof hex")
    sub = parser.add_subparsers(dest="command")
    d.add_ad_parsers(sub)
    for door in ("adjoint-test", "sensitivity"):
        text = sub.choices[door].format_help()
        assert "--reverse {window,compiled}" in text and "EXPERIMENTAL" in text, door


GIB = 2**30


def test_the_mode_is_chosen_where_it_fits_and_refused_by_name_with_the_need_where_nothing_fits():
    """THE BREAKAGE: the card tape at 60 km, 55 levels held a 51,532 MiB card peak (one step) and grows 7.6 GiB a
    further step; the 15 km
    forward alone is 86 GiB; above 60,000 cells the host offload ran out of a 32 GB card at 32.42 GB in its recorded
    forward (60 km, 55 levels, dt 360, snapshots on disk). The door chooses where the recording goes before anything is
    built, and refuses with the measured need where nothing fits, never an unnamed out-of-memory."""
    from woof.hex.ad.compiled.door import CompiledRefusal, choose_mode
    assert choose_mode(40962, 45, 1, 90 * GIB, 1800 * GIB, False)[0] is False        # 120 km: the card tape
    off, why = choose_mode(163842, 55, 1, 90 * GIB, 1800 * GIB, False)               # 60 km on a 96 GB card
    assert off is False and "scaled from a 51,532 MiB card peak" in why
    assert choose_mode(163842, 55, 2, 90 * GIB, 1800 * GIB, False)[0] is False       # two steps: 72.9 GiB measured
    assert choose_mode(40962, 45, 50, 4 * GIB, 1800 * GIB, False)[0] is True         # small card: offload
    off, why = choose_mode(40962, 55, 1, 15 * GIB, 28 * GIB, False)                   # 120 km on a 16 GB card
    assert off is True and "host offload" in why     # the card tape peaked at 17.1 GB at 45 levels: it cannot fit
    assert choose_mode(40962, 55, 1, 31 * GIB, 64 * GIB, False)[0] is False          # 120 km on a 32 GB card: tape
    with pytest.raises(CompiledRefusal, match=r"needs about 86 GiB.*Nothing ran"):
        choose_mode(2621442, 55, 1, 50 * GIB, 1800 * GIB, False)                     # 15 km on a part card
    with pytest.raises(CompiledRefusal, match=r"^15 km does not fit one card: measured 100.26 GB.*host offload needs"):
        choose_mode(2621442, 55, 1, 96 * GIB, 1800 * GIB, False)                     # 15 km on a whole 97 GB card
    for spill in (False, True):                                                       # 60 km on a 32 GB card
        with pytest.raises(CompiledRefusal, match=r"^163,842 cells at 55 levels.*about 55 GiB.*host offload needs "
                                                  r"about 33 GiB.*32.42 GB"):
            choose_mode(163842, 55, 1, 31 * GIB, 64 * GIB, spill)
    with pytest.raises(CompiledRefusal, match=r"host offload needs"):
        choose_mode(163842, 45, 4, 20 * GIB, 40 * GIB, True)
    # 0.7.3: on a 40-48 GB card the 60 km host offload is priced (about 33 GiB, a lower bound) and runs with a line
    off, why = choose_mode(163842, 55, 1, 46 * GIB, 400 * GIB, True)
    assert off is True and "offload priced at about 33 GiB" in why
    with pytest.raises(CompiledRefusal, match=r"neither route fits.*--spill-dir"):
        choose_mode(40962, 55, 400, 6 * GIB, 8 * GIB, False)
    assert choose_mode(40962, 55, 400, 6 * GIB, 8 * GIB, True)[0] is True            # spill: offload to disk


def test_the_60km_card_tape_is_priced_from_its_measured_card_peak_plus_the_one_margin():
    """THE BREAKAGE: the door priced 60 km, 55 levels, one step at about 65 GiB (65.27 GiB, an earlier build) and took
    the card tape only within 0.9 of the card's free memory, so it asked about 73 GiB free; through this door on a
    96 GB card (30 Nov 2026) the run PASSED with a whole-card peak of 51,532 MiB, and a card with 56 to 72 GiB free
    was refused where it fits. The price is that peak plus the one 10 % margin, never under the peak."""
    from woof.hex.ad.compiled import door as cd
    mib = 2**20
    need = 51_532 * mib * 1.10
    assert cd.CARD_TAPE_60KM_ONE_STEP == 51_532 * mib and cd.CARD_TAPE_MARGIN == 0.10
    off, why = cd.choose_mode(163842, 55, 1, int(need) + mib, 1800 * GIB, False)      # just room: the card tape
    assert off is False and "needs about 55 GiB free" in why and "plus 10%" in why
    off, why = cd.choose_mode(163842, 55, 1, 56 * GIB, 1800 * GIB, False)            # 56 GiB free: was refused
    assert off is False
    for short in (int(need) - mib, 51_532 * mib):                                      # under the price, at the peak
        # 0.7.3: under the card tape's price the host offload is priced on this card (about 33 GiB) and taken
        off, why = cd.choose_mode(163842, 55, 1, short, 1800 * GIB, False)
        assert off is True and "card tape would need about 55 GiB" in why
    # a further step adds the measured growth, priced with the same margin
    two = (51_532 * mib + (72.9 - 65.272) * GIB) * 1.10
    assert cd.choose_mode(163842, 55, 2, int(two) + mib, 1800 * GIB, False)[0] is False
    assert cd.choose_mode(163842, 55, 2, int(two) - mib, 1800 * GIB, False)[0] is True
    with pytest.raises(cd.CompiledRefusal, match=r"about 64 GiB of card memory free .*host offload needs about 33 GiB"):
        cd.choose_mode(163842, 55, 2, 30 * GIB, 1800 * GIB, False)


@pytest.mark.parametrize("door", ["tangent", "adjoint-test", "sensitivity", "param-grad"])
def test_the_hrrrv5_switch_runs_on_whole_windows_with_its_measured_drift_said(door, monkeypatch, capsys):
    """0.7.3: --hrrrv5-rules experimental goes past the check to the context, with one line naming the drift measured
    on the one whole 3 km window (2026-11-26). Until 0.7.3 every door refused it for whole windows."""
    assert d.HRRRV5_RULES_REFUSED is None and "drift bar" in d.HRRRV5_RULES_MEASURED

    class Reached(Exception):
        pass

    def reached(*a, **k):
        raise Reached
    monkeypatch.setattr(d, "Context", reached)
    monkeypatch.setattr(d, "plant_request", reached)
    run = {"tangent": d.run_tangent, "adjoint-test": d.run_adjoint_test, "sensitivity": d.run_sensitivity,
           "param-grad": d.run_param_grad}[door]
    with pytest.raises(Exception) as caught:
        run(_parse(door, "--out", "x", "--hrrrv5-rules", "experimental"))
    assert "not offered for whole windows" not in str(caught.value)
    assert "8 of 8 directions one-signed" in capsys.readouterr().out


def test_the_session_takes_the_hrrrv5_switch(tmp_path, capsys):
    from woof.hex.ad_session import SensitivitySession
    try:
        SensitivitySession(tmp_path / "s", words=["--hrrrv5-rules", "experimental"])
    except d.AdDoorError as error:          # a later step of a session on a CPU host may refuse; not this switch
        assert "not offered for whole windows" not in str(error)
    assert "8 of 8 directions one-signed" in capsys.readouterr().out


def test_the_precision_word(tmp_path, opened):
    """--reverse-precision is a word of the compiled route (admitted with it, refused without it); f64 (the true-double
    step) is the default; the f64 dot bar is the release bar of a true-double step."""
    args = _covered(tmp_path, "adjoint-test", "--reverse-precision", "f32")
    assert d.compiled_route(args, "adjoint-test") is True and opened.precision_of(args) == "f32"
    assert opened.precision_of(_covered(tmp_path, "sensitivity")) == "f64"
    assert opened.DOT_BARS == {"f32": 1e-4, "f64": 1e-10}


def test_the_gradient_precision_word(tmp_path, opened):
    """--ad-grad-prec is a word of the compiled route on both doors: parsed, admitted with --reverse compiled, handed
    to the engine, refused by name without it. THE BREAKAGE THIS PREVENTS (hex 0.7.1): the route listed the word as
    one it reads and the engine took it (woof.hex.ad.compiled.engine.resolve_grad_precision), but no parser registered
    it, so `--ad-grad-prec auto` stopped at argparse and only the HEX_AD_GRAD_PREC variable could reach the engine."""
    for door in ("adjoint-test", "sensitivity"):
        for word in ("f64", "f32", "auto"):
            args = _covered(tmp_path, door, "--ad-grad-prec", word)
            assert d.compiled_route(args, door) is True and opened.grad_precision_of(args) == word
        assert opened.grad_precision_of(_covered(tmp_path, door)) is None      # absent: the engine's f64 default
        with pytest.raises(d.AdDoorError, match=re.escape("run only with --reverse compiled")):
            d.compiled_route(_parse(door, "--out", "x", "--ad-grad-prec", "auto"), door)
    with pytest.raises(SystemExit):
        _parse("adjoint-test", "--out", "x", "--ad-grad-prec", "f16")
    assert opened.GRAD_PRECISION_CHOICES == ("f64", "f32", "auto")


def test_the_receipts_name_the_gradient_type():
    """Both compiled doors write the word given (--ad-grad-prec) and the type the engine resolved into receipt.json.
    THE BREAKAGE THIS PREVENTS: receipts of a run with auto and of one with f64 could not be told apart, while auto
    on a compute capability 12.0 card makes the gradient differ from run to run (the repeat test reads FAIL)."""
    src = (PKG / "door.py").read_text(encoding="utf-8")
    assert src.count('"grad_precision_word": grad_precision_of(args)') == 2
    assert '"grad_precision": info1.get("grad_precision")' in src and '"grad_precision": info.get("grad_precision")' in src


def test_the_help_names_the_largest_checked_mesh():
    """THE BREAKAGE: the --reverse compiled help was written by hand and still said sm_120 only and 60 km
    after the 210,178-cell variable mesh was admitted; it is read from SIZES_CHECKED."""
    from woof.hex.ad.compiled import door as cd
    parser = argparse.ArgumentParser(prog="woof hex")
    sub = parser.add_subparsers(dest="command")
    d.add_ad_parsers(sub)
    text = " ".join(sub.choices["adjoint-test"].format_help().split())
    assert f"measured meshes up to {max(cd.SIZES_CHECKED)[1]}" in text


def test_meshes_above_the_largest_measured_run_with_one_line(tmp_path, monkeypatch, capsys):
    """0.7.3: SIZES_CHECKED is the record of the measured whole-step runs (120 km, 60 km, the 210,178-cell variable mesh); a larger mesh runs, with
    one line, and its memory is priced against the card by choose_mode (15 km on one card is refused there, by its
    measured 100.26 GB)."""
    from woof.hex.ad.compiled import door as cd
    assert max(cd.SIZES_CHECKED)[0] == 210178
    monkeypatch.setattr(d, "compute_capability", lambda card: "12.0")
    grid, init = tmp_path / "g.nc", tmp_path / "i.nc"
    grid.write_bytes(b"")
    init.write_bytes(b"")
    covered = ["--reverse", "compiled", "--dycore-only", "--grid", str(grid), "--init", str(init)]
    for cells in (40962, 163842, 210178):
        monkeypatch.setattr(cd, "_grid_cells", lambda grid, c=cells: c)
        assert d.compiled_route(_parse("adjoint-test", "--out", "o", *covered), "adjoint-test") is True
    for cells in (2621442, 655362, 3000000):
        monkeypatch.setattr(cd, "_grid_cells", lambda grid, c=cells: c)
        assert d.compiled_route(_parse("adjoint-test", "--out", "o", *covered), "adjoint-test") is True
        assert f"a mesh of {cells:,} cells is above the largest measured" in capsys.readouterr().out
    for ranks in (1, 2, 4, 8):
        cd.refuse_size(2621442, n_ranks=ranks)
        cd.refuse_size(655362, n_ranks=ranks)
    with pytest.raises(cd.CompiledRefusal, match="n_ranks must be"):
        cd.refuse_size(655362, n_ranks=0)
    cd.refuse_size(163842, n_ranks=2)


def test_an_unreadable_grid_is_refused_by_name(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "compute_capability", lambda card: "12.0")
    grid, init = tmp_path / "g.nc", tmp_path / "i.nc"
    grid.write_bytes(b"not netcdf")
    init.write_bytes(b"")
    with pytest.raises(d.AdDoorError, match="not a readable MPAS grid file"):
        d.compiled_route(_parse("adjoint-test", "--out", "o", "--reverse", "compiled", "--dycore-only", "--grid",
                                str(grid), "--init", str(init)), "adjoint-test")


def test_param_tl_context_and_halo_ad_exports():
    """Verify halo_ad & param_ad public exports, ParamTLContext f64/f32 semantics, and zero global patching."""
    pytest.importorskip("cupy")  # imports the compiled kernels, which load CuPy
    import cupy as cp
    from woof.hex.ad.compiled import (
        PARAM_SPECS,
        HaloAdjointPlan,
        NcclHaloAdjointLink,
        ParamTLContext,
        ProcessHaloAdjointLink,
        SameHostHaloAdjointLink,
    )
    assert "tofd_beljaars_a1" in PARAM_SPECS
    assert "mesoscale_gwd_xlinv" in PARAM_SPECS
    assert "flow_blocking_cd" in PARAM_SPECS
    assert "mynn_sfc_charnock_base" in PARAM_SPECS
    assert "sas_pgcon" in PARAM_SPECS
    assert "ngw_amp" in PARAM_SPECS
    for prec in ("f64", "f32"):
        ctx = ParamTLContext(tangents={"tofd_beljaars_a1": 0.1}, precision=prec)
        ctx.add_grad("tofd_beljaars_a1", 2.5)
        assert abs(ctx.dot_grad({"tofd_beljaars_a1": 0.1}) - 0.25) < 1e-12
    assert HaloAdjointPlan is not None and SameHostHaloAdjointLink is not None
    assert ProcessHaloAdjointLink is not None and NcclHaloAdjointLink is not None
    assert cp.RawModule.__module__.startswith("cupy")


def test_every_parameter_evaluator_builds_its_source_from_the_shipped_schemes():
    """THE BREAKAGE: the non-orographic drag evaluator matched a comment of the shipped ugwp_ngw_v842 source with
    "--" where the source has an em dash, so building it asserted on the folded branch. Each evaluator's source is
    text built from the installed scheme sources; no card is needed to build it (CuPy is: param_ad imports it)."""
    pytest.importorskip("cupy")
    from woof.hex.ad.compiled.param_ad import GfsSasParamAD, MynnSurfaceParamAD, UgwpNgwParamAD, UgwpOroParamAD
    for evaluator in (MynnSurfaceParamAD(), UgwpOroParamAD(55), GfsSasParamAD(), UgwpNgwParamAD(55)):
        for precision in ("f64", "f32"):
            src = evaluator._build_source(precision)
            assert isinstance(src, str) and "__global__" in src, (type(evaluator).__name__, precision)


def test_parameter_evaluators_refuse_by_name_what_they_do_not_cover(monkeypatch):
    """sas_pgcon reaches no output of the released SAS (no momentum tendency is returned): a tangent on it is
    refused, before anything is compiled. MYNN surface and SAS reproduce the released kernels under the default
    numerics only, and are refused under strict numerics. The orographic drag evaluator's primal is checked on sm_120
    only (52,614 B off on sm_89)."""
    pytest.importorskip("cupy")
    from woof.hex import numerics
    from woof.hex.ad.compiled import param_ad as pa
    pa.GfsSasParamAD.refuse_pgcon(pa.ParamTLContext(tangents={"sas_pgcon": 1.0}))   # 0.7.3: a line, its tangent is 0
    assert "no output depends on it" in pa.PARAM_SPECS["sas_pgcon"].site_note
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    for evaluator in (pa.MynnSurfaceParamAD(), pa.GfsSasParamAD()):
        with pytest.raises(pa.ParamADRefusal, match="refused under strict numerics"):
            evaluator._mod("f64")
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    assert pa.ORO_ARCHS_CHECKED == ("12.0",)
    pa.refuse_architecture("UgwpOroParamAD", pa.ORO_ARCHS_CHECKED, "12.0")
    pa.refuse_architecture("UgwpOroParamAD", pa.ORO_ARCHS_CHECKED, "8.9")   # 0.7.3: one line naming the sm_89 bits


def test_the_region_validation_kernel_is_a_no_op_of_the_reverse():
    """solve_region_validate_v841 writes only an int flag (a finite/positive check): the multi-rank route listed it
    as a kernel without a rule; it is a no-op of the reverse, as the other validation kernels are."""
    pytest.importorskip("cupy")
    from woof.hex.ad.compiled import engine as E
    assert "solve_region_validate_v841" in E.NOOP_KERNELS


def _mpas_mesh_file(path: Path, cells_on_cell, bdy=None) -> Path:
    import netCDF4
    import numpy as np
    coc = np.asarray(cells_on_cell, dtype=np.int32)
    with netCDF4.Dataset(str(path), "w") as f:
        f.createDimension("nCells", coc.shape[0])
        f.createDimension("maxEdges", coc.shape[1])
        f.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))[:] = coc
        f.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = np.full(coc.shape[0], coc.shape[1], np.int32)
        if bdy is not None:
            f.createVariable("bdyMaskCell", "i4", ("nCells",))[:] = np.asarray(bdy, dtype=np.int32)
    return path


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_a_limited_area_mesh_is_refused_by_name_before_any_card(tmp_path, monkeypatch, door):
    """The compiled reverse is the global dry dynamical core step, with no lateral-boundary rule: a limited-area --grid
    or --init (a cell whose neighbour is outside the mesh, or a lateral-boundary zone) is refused by name before any
    card; a closed mesh with an all-zero boundary mask is admitted as before.

    THE BREAKAGE THIS PREVENTS: a limited-area grid was taken, and the card ran the global step's derivative on a mesh
    with open lateral edges, a model that is not the regional forecast."""
    monkeypatch.setattr(d, "compute_capability", lambda card: "12.0")
    ring = [[2, 3, 4], [1, 3, 4], [1, 2, 4], [1, 2, 3]]   # every neighbour inside the mesh
    cut = [[2, 0, 0], [1, 3, 0], [2, 4, 0], [3, 0, 0]]    # a cut: neighbour 0 is outside it
    closed_grid = _mpas_mesh_file(tmp_path / "closed.grid.nc", ring)
    closed_init = _mpas_mesh_file(tmp_path / "closed.init.nc", ring, bdy=[0, 0, 0, 0])
    cut_grid = _mpas_mesh_file(tmp_path / "cut.grid.nc", cut)
    cut_init = _mpas_mesh_file(tmp_path / "cut.init.nc", ring, bdy=[7, 1, 0, 0])

    def args(grid, init):
        return _parse(door, "--out", str(tmp_path / "o"), "--reverse", "compiled", "--dycore-only",
                      "--grid", str(grid), "--init", str(init))

    assert d.compiled_route(args(closed_grid, closed_init), door) is True
    for grid, init, word, said in ((cut_grid, closed_init, "grid", "4 cells with a neighbour outside the mesh, 0 cells"),
                                   (closed_grid, cut_init, "init", "0 cells with a neighbour outside the mesh, 2 cells")):
        with pytest.raises(d.AdDoorError) as caught:
            d.compiled_route(args(grid, init), door)
        words = str(caught.value)
        assert f"--{word} " in words and "is a limited-area mesh" in words and said in words, words
        assert "refused on a limited-area mesh" in words and words.endswith("Nothing ran"), words



# ----------------------------------------------------------------------------------------------------------------
# --cards A,B on the compiled doors: the multi-rank halo adjoint (EXPERIMENTAL)
# ----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_cards_run_the_multi_rank_halo_adjoint(tmp_path, monkeypatch, door, opened):
    """--cards A,B with --reverse compiled is the multi-rank route: admitted, and the door hands the cards to it.
    THE BREAKAGE (0.7.1): the multi-rank halo adjoint was a Python call only; --cards A,B was refused by name."""
    pytest.importorskip("cupy")  # imports the compiled kernels, which load CuPy
    # the route is the subject, not the cards of the job running the test: under a one-card job the door rightly
    # refuses --cards 0,1, so the job's CUDA_VISIBLE_DEVICES is cleared and each card reads as compute capability 12.0
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(d, "compute_capability", lambda card: "12.0")
    args = _covered(tmp_path, door, "--cards", "0,1")
    assert d.compiled_route(args, door) is True and opened.cards_of(args) == [0, 1]
    assert opened.cards_of(_covered(tmp_path, door, "--cards", "0,0")) == [0, 0]   # two ranks sharing one card
    seen = {}
    monkeypatch.setattr(opened, "run_multi_rank_adjoint_test", lambda a, cards: seen.setdefault("at", cards) and 0)
    monkeypatch.setattr(opened, "multi_rank_sensitivity",
                        lambda a, cards: seen.setdefault("s", cards) and {"passed": True})
    if door == "adjoint-test":
        assert d.run_adjoint_test(args) == 0 and seen["at"] == [0, 1]
    else:
        assert d.run_sensitivity(args) == 0 and seen["s"] == [0, 1]


def test_cards_name_what_the_multi_rank_route_has_not_measured(tmp_path, monkeypatch, opened, capsys):
    """0.7.4: every card of --cards is named against the measured architectures (one line off them), and a mesh above
    the measured sizes runs with one line at every rank count; malformed card indices are refused by name. The job's own CUDA_VISIBLE_DEVICES is cleared: under a two-card job
    the door rightly refuses --cards 0,1,2,3, which is not what this test asks."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(d, "compute_capability", lambda card: "12.0" if str(card) == "0" else "8.6")
    monkeypatch.setattr(opened, "_grid_cells", lambda grid: 40962)
    assert d.compiled_route(_covered(tmp_path, "adjoint-test", "--cards", "0,1"), "adjoint-test") is True
    assert "sm_86" in capsys.readouterr().out
    monkeypatch.setattr(d, "compute_capability", lambda card: "12.0")
    monkeypatch.setattr(opened, "_grid_cells", lambda grid: 655362)
    assert d.compiled_route(_covered(tmp_path, "sensitivity", "--cards", "0,1,2,3"), "sensitivity") is True
    assert "a mesh of 655,362 cells is above the largest measured" in capsys.readouterr().out
    with pytest.raises(d.AdDoorError, match="card indices"):
        d.compiled_route(_covered(tmp_path, "adjoint-test", "--cards", "0,x"), "adjoint-test")

def test_the_multi_rank_mode_budgets_each_rank():
    """With n_ranks the memory need is each rank's (a ceil(cells/R) share and 15 % for the halo rings)."""
    from woof.hex.ad.compiled.door import choose_mode
    one, _ = choose_mode(40962, 55, 1, 15 * GIB, 100 * GIB, False)
    two, why = choose_mode(40962, 55, 1, 15 * GIB, 100 * GIB, False, n_ranks=2)
    assert one is True and two is False and why.startswith("card tape")


def test_a_loaded_gather_function_belongs_to_its_card(monkeypatch):
    """The gather reverses' function caches are keyed by card. THE BREAKAGE (fold check fix 15): keyed by name only,
    the second card of a two-card multi-rank reverse in one process would launch the first card's function. (The
    taped rules' scatter function in mpas_dycore_ad.py is held once for the process; that file is pinned by woof
    3.0.9's gfs_v17 twin and stays as 0.7.1 has it: its per-card fix is on lm/hex-compiled-reverse-doors-072-repin.)"""
    pytest.importorskip("cupy")  # imports the compiled kernels, which load CuPy
    from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg
    card = {"id": 0}

    class _Dev:
        def __init__(self, *a):
            self.id = card["id"]

    class _Mod:
        def __init__(self, *a, **k):
            pass

        def get_function(self, name):
            return (name, card["id"])

    monkeypatch.setattr(fg.cp.cuda, "Device", _Dev)
    for getter, fn in (("_get_mod", fg._fn1_for), ("_get_mod2", fg._fn2_for), ("_get_mod3", fg._fn3_for),
                       ("_get_mod4", fg._fn4_for)):
        monkeypatch.setattr(fg, getter, lambda *a, **k: _Mod())
        card["id"] = 0
        assert fn("k_test_card") == ("k_test_card", 0)
        card["id"] = 1
        assert fn("k_test_card") == ("k_test_card", 1), getter


# ----------------------------------------------------------------------------------------------------------------
# param-grad --reverse compiled: the parameter gradients of woof.hex.ad.compiled.param_ad (EXPERIMENTAL)
# ----------------------------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _fast_numerics(monkeypatch):
    """Every test here starts in the default (fast) numerics, whatever an earlier test of the process chose."""
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")


def test_param_grad_compiled_refuses_mynn_and_sas_under_strict_numerics(tmp_path, monkeypatch, opened):
    pytest.importorskip("cupy")  # imports the compiled kernels, which load CuPy
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "_mode", "strict")
    with pytest.raises(d.AdDoorError, match="mynn and sas are refused under strict numerics"):
        d.compiled_route(_param(tmp_path), "param-grad")
    assert d.compiled_route(_param(tmp_path, "--knobs", "oro,ngw"), "param-grad") is True


def _param(tmp_path: Path, *extra: str) -> argparse.Namespace:
    grid, init = tmp_path / "g.grid.nc", tmp_path / "init.nc"
    grid.write_bytes(b"")
    init.write_bytes(b"")
    return _parse("param-grad", "--out", str(tmp_path / "o"), "--reverse", "compiled", "--grid", str(grid),
                  "--init", str(init), *extra)


def test_param_grad_compiled_is_a_door_over_the_ten_constants(tmp_path, opened, monkeypatch):
    """param-grad --reverse compiled reaches the parameter evaluators: the ten constants of PARAM_SPECS but sas_pgcon.
    THE BREAKAGE (0.7.1): param_ad was a Python call only; param-grad had no --reverse word and stopped in argparse."""
    pytest.importorskip("cupy")  # imports the compiled kernels, which load CuPy
    from woof.hex.ad.compiled import param_door as pd
    from woof.hex.ad.compiled.param_ad import PARAM_SPECS
    assert set(pd.KNOBS) == set(PARAM_SPECS) - {"sas_pgcon"} and len(pd.KNOBS) == 10
    args = _param(tmp_path)
    assert pd.knobs_of(args) == pd.KNOBS
    assert pd.knobs_of(_param(tmp_path, "--knobs", "sas,ngw_amp")) == ("sas_c0_autoconv", "sas_c1_downdraft",
                                                                         "ngw_amp")
    assert d.compiled_route(args, "param-grad") is True
    assert pd.families_of(pd.knobs_of(_param(tmp_path, "--knobs", "oro"))) == ("oro",)
    assert _parse("param-grad", "--out", "x").reverse == "window"
    assert d.compiled_route(_parse("param-grad", "--out", "x"), "param-grad") is False
    text = argparse.ArgumentParser  # the help names the route experimental
    parser = text(prog="woof hex")
    sub = parser.add_subparsers(dest="command")
    d.add_ad_parsers(sub)
    assert "EXPERIMENTAL" in sub.choices["param-grad"].format_help()



def test_param_grad_knobs_help_refuses_only_what_the_door_refuses():
    """The --knobs help names as refused only the constants the door refuses. THE BREAKAGE (0.7.4 to 0.7.11): 0.7.4
    offered the two SAS constants again (their --check passed against gpuwm 3.0.9 at 120 km), but the help still said
    they were refused on gpuwm 3.0.9, and the hill-climb option catalogue copied that line."""
    from woof.hex.ad.compiled import param_door as pd
    parser = argparse.ArgumentParser(prog="woof hex")
    sub = parser.add_subparsers(dest="command")
    d.add_ad_parsers(sub)
    text = " ".join(sub.choices["param-grad"].format_help().split())
    start = text.rindex("--knobs NAMES")   # the option row, not the usage line
    knobs_help = text[start:text.index("--reverse-precision", start)]
    assert "refused on woof" not in knobs_help and "SAS constants are refused" not in knobs_help
    assert f"default: all {len(pd.KNOBS)}" in knobs_help
    for refused in pd.REFUSED_KNOBS:
        assert refused in knobs_help and refused not in pd.KNOBS
    assert {"sas_c0_autoconv", "sas_c1_downdraft"} <= set(pd.KNOBS)


PARAM_REFUSALS = [
    (["--knobs", "sas_pgcon"], "no constant with a gradient to report is left"),
    (["--knobs", "edmf_km_scale"], "not a constant of this route"),
    (["--cards", "0,1"], "the parameter evaluators run one card"),
    (["--plan", "p"], "--plan is refused"),
    (["--metric", "qv"], "--metric is refused"),
    (["--params", "t.json"], "--params is refused"),
    (["--columns", "0"], "at least one column"),
]


@pytest.mark.parametrize("words,said", PARAM_REFUSALS)
def test_param_grad_compiled_refuses_by_name_before_any_card(tmp_path, words, said, opened):
    with pytest.raises(d.AdDoorError) as caught:
        d.compiled_route(_param(tmp_path, *words), "param-grad")
    assert said in str(caught.value) and "Nothing ran" in str(caught.value)


def test_param_grad_compiled_words_need_the_route_and_a_start(tmp_path, opened):
    with pytest.raises(d.AdDoorError, match="run only with --reverse compiled"):
        d.compiled_route(_parse("param-grad", "--out", "x", "--knobs", "mynn"), "param-grad")
    args = _param(tmp_path)
    args.init = None
    with pytest.raises(d.AdDoorError, match="needs --init"):
        d.compiled_route(args, "param-grad")


def test_param_grad_compiled_names_the_orographic_constants_off_their_checked_cards(tmp_path, monkeypatch, opened, capsys):
    """0.7.4: the orographic evaluator's primal is checked equal to the released module on ORO_ARCHS_CHECKED; elsewhere
    its four constants run with one line naming that (no refusal), and sas_pgcon asked for beside other constants is
    one line and is left out (its gradient is 0)."""
    pytest.importorskip("cupy")  # imports the compiled kernels, which load CuPy
    from woof.hex.ad.compiled import param_door as pd
    from woof.hex.ad.compiled.param_ad import ORO_ARCHS_CHECKED
    monkeypatch.setattr(d, "compute_capability", lambda card: "7.5")
    assert "7.5" not in ORO_ARCHS_CHECKED
    assert d.compiled_route(_param(tmp_path), "param-grad") is True
    assert "sm_75 (card" in capsys.readouterr().out
    assert pd.knobs_of(_param(tmp_path, "--knobs", "sas_pgcon,ngw")) == ("ngw_amp",)
    assert "--knobs sas_pgcon: no output of the released SAS" in capsys.readouterr().out

def _mpas_init(path: Path, with_ice: bool) -> None:
    """A two-cell, three-level init of the variables param_door.load_start reads, as init_atmosphere writes them."""
    netCDF4 = pytest.importorskip("netCDF4")
    nc, ne, nz, me = 2, 3, 3, 3
    with netCDF4.Dataset(str(path), "w") as f:
        for name, n in (("Time", None), ("nCells", nc), ("nEdges", ne), ("nVertLevels", nz),
                        ("nVertLevelsP1", nz + 1), ("maxEdges", me), ("R3", 3), ("TWO", 2)):
            f.createDimension(name, n)
        three = {"theta": 300.0, "rho": 1.0, "qv": 0.01, "qc": 1e-5, "w": 0.0}
        if with_ice:
            three["qi"] = 2e-6
        for k, v in three.items():
            f.createVariable(k, "f4", ("Time", "nCells", "nVertLevels"))[0] = np.full((nc, nz), v)
        f.createVariable("u", "f4", ("Time", "nEdges", "nVertLevels"))[0] = np.ones((ne, nz))
        f.createVariable("zgrid", "f4", ("nCells", "nVertLevelsP1"))[:] = np.tile(np.arange(nz + 1) * 100.0, (nc, 1))
        for k in ("dzu", "rdzw"):
            f.createVariable(k, "f4", ("nVertLevels",))[:] = np.full(nz, 0.01)
        for k, v in (("skintemp", 290.0), ("surface_pressure", 1e5), ("xland", 1.0), ("snowh", 0.0), ("q2", 0.01)):
            f.createVariable(k, "f4", ("Time", "nCells"))[0] = np.full(nc, v)
        for k in ("latCell", "lonCell", "areaCell", "var2d", "con", "oa1", "oa2", "oa3", "oa4", "ol1", "ol2", "ol3",
                  "ol4"):
            f.createVariable(k, "f4", ("nCells",))[:] = np.ones(nc)
        f.createVariable("edgesOnCell", "i4", ("nCells", "maxEdges"))[:] = np.tile(np.arange(1, me + 1), (nc, 1))
        f.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = np.full(nc, me)
        f.createVariable("coeffs_reconstruct", "f8", ("nCells", "maxEdges", "R3"))[:] = np.full((nc, me, 3), 0.1)
        f.createVariable("cellTangentPlane", "f8", ("nCells", "TWO", "R3"))[:] = np.tile(np.eye(2, 3), (nc, 1, 1))


def test_param_grad_compiled_reads_an_init_without_ice_as_the_forecast_does(tmp_path):
    """THE BREAKAGE (8 Dec 2026): an init written by MPAS init_atmosphere from a GFS analysis holds qv, qc and qr and no
    qi; param-grad --reverse compiled stopped in KeyError: 'qi' on the 60 km x1.163842 start before any gradient. An
    absent qc or qi is taken as zero, as the forecast starts it, and named; one the init holds is read as it is."""
    from woof.hex.ad.compiled import param_door as pd
    _mpas_init(tmp_path / "noice.nc", with_ice=False)
    c = pd.load_start(tmp_path / "noice.nc")
    assert c["absent_as_zero"] == ["qi"]
    assert c["qi"].shape == c["qv"].shape == (3, 2) and not c["qi"].any()
    assert np.allclose(c["qc"], 1e-5)
    _mpas_init(tmp_path / "ice.nc", with_ice=True)
    c = pd.load_start(tmp_path / "ice.nc")
    assert c["absent_as_zero"] == [] and np.allclose(c["qi"], 2e-6)
    assert pd.subset(c, np.array([1]))["absent_as_zero"] == []


def test_param_grad_compiled_runs_before_the_window_route(tmp_path, monkeypatch, opened):
    from woof.hex.ad.compiled import param_door as pd
    monkeypatch.setattr(pd, "run", lambda args: 7)
    assert d.run_param_grad(_param(tmp_path, "--knobs", "mynn")) == 7


def test_the_orographic_evaluator_on_sm_89_names_its_measured_difference(tmp_path, monkeypatch, opened, capsys):
    """sm_89: the evaluator's primal equals the released module under strict numerics (0 of 145,491,696 B on all 60 km
    columns) and differs under the default numerics in the last bits (52,614 B; both compiled with contraction, which
    differs by architecture): under the default it runs with one line naming that; under strict it runs silent."""
    pytest.importorskip("cupy")  # imports the compiled kernels, which load CuPy
    from woof.hex import numerics
    from woof.hex.ad.compiled import param_ad as pa
    monkeypatch.setattr(d, "compute_capability", lambda card: "8.9")
    assert d.compiled_route(_param(tmp_path, "--knobs", "oro"), "param-grad") is True
    assert "52,614 of 145,491,696 B" in capsys.readouterr().out
    assert pa.oro_archs_checked() == ("12.0",)
    monkeypatch.setattr(numerics, "_mode", "strict")
    assert pa.oro_archs_checked() == ("12.0", "8.9")
    assert d.compiled_route(_param(tmp_path, "--knobs", "oro"), "param-grad") is True
    assert "orographic" not in capsys.readouterr().out
    pa.refuse_architecture("UgwpOroParamAD", pa.oro_archs_checked(), "8.9")
    pa.refuse_architecture("UgwpOroParamAD", pa.oro_archs_checked(), "8.6")
    assert "sm_86 is not among the architectures" in capsys.readouterr().out

def test_a_host_offloaded_argument_is_read_on_the_card_in_use(monkeypatch):
    """THE BREAKAGE: in host offload the reverse's arguments are engine tokens with no device attribute; the gather
    reverses' gradient-destination check read arr.device of each, so the compiled reverse at 120 km on a 24 GB card
    (host offload: the card tape needed about 19 GiB, 20 GiB free) stopped in its first gather reverse with
    AttributeError: '_BufToken' object has no attribute 'device' (RTX 4090, 3 Dec 2026)."""
    import types
    pytest.importorskip("cupy")
    from woof.hex.ad.compiled.kernels import mpas_v841_fast_gather as fg
    monkeypatch.setattr(fg.cp.cuda, "Device", lambda *a: types.SimpleNamespace(id=3))
    assert fg._device_of(types.SimpleNamespace(shape=(2,))) == 3
    assert fg._device_of(types.SimpleNamespace(device=types.SimpleNamespace(id=1))) == 1
    src = (PKG / "kernels" / "mpas_v841_fast_gather.py").read_text(encoding="utf-8")
    assert "int(gv.device.id) == int(arr.device.id)" not in src and "int(gv.device.id) == _device_of(arr)" in src


def test_every_parameter_evaluator_compiles_against_the_installed_engine():
    """THE BREAKAGE: gpuwm 3.0.9's gfs_sas names its kind_phys type sas_real; the SAS evaluator takes sections of
    that source but did not name the type, so it did not compile ('identifier "sas_real" is undefined', 57 errors)
    and param-grad --knobs sas and GfsSasParamAD stopped before any gradient (RTX 4090, 3 Dec 2026). Each
    evaluator's source is compiled here by NVRTC alone: no card is taken."""
    pytest.importorskip("cupy")
    nvrtc = pytest.importorskip("cupy_backends.cuda.libs.nvrtc")
    from woof.hex.ad.compiled.param_ad import GfsSasParamAD, MynnSurfaceParamAD, UgwpNgwParamAD, UgwpOroParamAD
    stub = ("typedef unsigned long long uint64_t; typedef long long int64_t; typedef unsigned int uint32_t; "
            "typedef int int32_t; typedef unsigned short uint16_t; typedef unsigned char uint8_t;")
    for evaluator in (MynnSurfaceParamAD(), UgwpOroParamAD(55), GfsSasParamAD(), UgwpNgwParamAD(55)):
        for precision in ("f64", "f32"):
            src = evaluator._build_source(precision).replace("#include <math.h>", "").replace("#include <stdint.h>", stub)
            prog = nvrtc.createProgram(src, "evaluator.cu", (), ())
            try:
                try:
                    nvrtc.compileProgram(prog, ["--std=c++17", "-arch=compute_89"])
                except Exception:
                    log = nvrtc.getProgramLog(prog)
                    pytest.fail(f"{type(evaluator).__name__} {precision}: "
                                + "; ".join([l for l in log.splitlines() if "error" in l][:3]))
            finally:
                nvrtc.destroyProgram(prog)


def test_the_sas_constants_are_offered_on_gpuwm_309(tmp_path, opened, monkeypatch):
    """THE BREAKAGE (0.7.2 before the slot fix): against gpuwm 3.0.9's SAS (the source that names its type sas_real) the
    SAS constants were refused by name and left out of the default, because the evaluator's workspace was two slots
    short and its reverse failed its checks. With the workspace at the installed slot count the door's --check passed
    on all 40,962 columns of a 120 km start (sm_120, 4 Dec 2026: primal 0 B differ, joint dot rel 5.7e-14), so on
    that source --knobs sas routes, the default offers all ten constants, and the Python evaluator compiles."""
    pytest.importorskip("cupy")  # imports the compiled kernels, which load CuPy
    from woof.core import kernels as gwk
    from woof.hex.ad.compiled import param_ad as pa
    from woof.hex.ad.compiled import param_door as pd
    real = gwk.module_source
    monkeypatch.setattr(gwk, "module_source", lambda name: "typedef double sas_real;" if name == "gfs_sas" else real(name))
    assert d.compiled_route(_param(tmp_path, "--knobs", "sas"), "param-grad") is True
    assert pd.knobs_of(_param(tmp_path)) == pd.KNOBS and len(pd.KNOBS) == 10
    assert not hasattr(pa, "refuse_sas_on_this_engine")


def test_the_sas_workspace_has_the_installed_schemes_slot_count():
    """THE BREAKAGE: the SAS evaluator allocated its column workspace for 54 slots; gpuwm 3.0.8 added two (S_CNVW,
    S_CNVC), so its kernels wrote past the workspace: at 120 km the reverse failed its checks (joint dot rel 1.45,
    zero test 0.0022; RTX 4090, 3 Dec 2026). The count is read from the installed scheme's slot enum."""
    pytest.importorskip("cupy")
    from woof.core import sas as engine_sas
    from woof.hex.ad.compiled.param_ad import GfsSasParamAD
    assert GfsSasParamAD.workspace_slots() == engine_sas.SAS_SLOTS
    assert "54 * kw" not in (PKG / "param_ad.py").read_text(encoding="utf-8")

