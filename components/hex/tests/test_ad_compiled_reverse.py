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


def test_the_compiled_route_is_open_and_every_unchecked_architecture_is_refused_by_name(tmp_path, monkeypatch):
    """--reverse compiled is offered on sm_120 only: sm_89 and every other compute capability (and a card whose
    capability cannot be read) are refused by name, before any card; the window route is untouched."""
    from woof.hex.ad.compiled import door as cd
    assert cd.COMPILED_REFUSED is None and cd.ARCHS_CHECKED == ("12.0",)
    grid, init = tmp_path / "g.nc", tmp_path / "i.nc"
    grid.write_bytes(b"")
    init.write_bytes(b"")
    covered = ["--reverse", "compiled", "--dycore-only", "--grid", str(grid), "--init", str(init)]
    for cc, sm in (("8.9", "sm_89"), ("9.0", "sm_90"), ("10.0", "sm_100"), ("12.1", "sm_121"), (None, "could not be read")):
        monkeypatch.setattr(d, "compute_capability", lambda card, cc=cc: cc)
        with pytest.raises(d.AdDoorError) as caught:
            d.compiled_route(_parse("adjoint-test", "--out", "o", *covered), "adjoint-test")
        assert "checked on sm_120 only in this release" in str(caught.value) and sm in str(caught.value)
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


def test_the_forecast_imports_nothing_of_the_compiled_reverse():
    """Only the adjoint doors, the session and the gfs_v17 derivative modules (the coupled step, its window, its
    door and the window's start, which builds the forecast's dycore on a kernel cache the derivative engine can
    observe; all adjoint modules) import woof.hex.ad.compiled, and no module outside the adjoint package imports any
    of those four gfs_v17 modules."""
    src = Path(woof.hex.__file__).resolve().parent
    users = sorted(p.relative_to(src).as_posix() for p in src.rglob("*.py")
                   if "ad/compiled" not in p.as_posix() and ("ad.compiled" in p.read_text(encoding="utf-8")
                                                         or "from .compiled" in p.read_text(encoding="utf-8")))
    assert users == ["ad/gfs_v17_coupled.py", "ad/gfs_v17_door.py", "ad/gfs_v17_forecast_start.py",
                     "ad/gfs_v17_window.py", "ad_doors.py", "ad_session.py"], users
    gfs_ad = re.compile(r"\bgfs_v17_(coupled|window|door|forecast_start)\b")
    coupled = sorted(p.relative_to(src).as_posix() for p in src.rglob("*.py")
                     if not p.relative_to(src).as_posix().startswith(("ad/", "ad_"))
                     and gfs_ad.search(p.read_text(encoding="utf-8")))
    assert coupled == [], coupled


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
    ("adjoint-test", ["--record-ranks", "2"], "one rank on one card"),
    ("sensitivity", ["--rank-plans", "p"], "one rank on one card"),
    ("adjoint-test", ["--cards", "0,1"], "one rank on one card"),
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
    with pytest.raises(d.AdDoorError, match="one rank on one card"):
        d.run_adjoint_test(_covered(tmp_path, "adjoint-test", "--cards", "0,1"))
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
    with pytest.raises(d.AdDoorError, match="one rank on one card"):
        SensitivitySession(tmp_path / "s", reverse="compiled", words=words + ["--cards", "0,1"])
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
    with pytest.raises(CompiledRefusal, match=r"^15 km does not fit one card: measured 100.26 GB.*offload is refused"):
        choose_mode(2621442, 55, 1, 96 * GIB, 1800 * GIB, False)                     # 15 km on a whole 97 GB card
    for spill in (False, True):                                                       # 60 km on a 32 GB card
        with pytest.raises(CompiledRefusal, match=r"^163,842 cells at 55 levels.*about 55 GiB.*host offload is "
                                                  r"refused above 60,000 cells.*32.42 GB"):
            choose_mode(163842, 55, 1, 31 * GIB, 64 * GIB, spill)
    with pytest.raises(CompiledRefusal, match=r"host offload is refused"):
        choose_mode(163842, 45, 4, 20 * GIB, 40 * GIB, True)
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
        with pytest.raises(cd.CompiledRefusal, match=r"about 55 GiB of card memory free .*51,532 MiB card peak"):
            cd.choose_mode(163842, 55, 1, short, 1800 * GIB, False)
    # a further step adds the measured growth, priced with the same margin
    two = (51_532 * mib + (72.9 - 65.272) * GIB) * 1.10
    assert cd.choose_mode(163842, 55, 2, int(two) + mib, 1800 * GIB, False)[0] is False
    with pytest.raises(cd.CompiledRefusal):
        cd.choose_mode(163842, 55, 2, int(two) - mib, 1800 * GIB, False)


@pytest.mark.parametrize("door", ["tangent", "adjoint-test", "sensitivity", "param-grad"])
def test_the_hrrrv5_switch_is_refused_for_whole_windows_by_name_before_any_card(door, monkeypatch):
    """A whole 3 km window with --hrrrv5-rules experimental failed the dot test's drift bar (2026-11-26): every door
    refuses the switch by name before the context, a card or a download; without it the doors run as before."""
    assert d.HRRRV5_RULES_REFUSED and "drift bar" in d.HRRRV5_RULES_REFUSED

    def boom(*a, **k):
        raise AssertionError("the door went past the refusal")
    monkeypatch.setattr(d, "Context", boom)
    monkeypatch.setattr(d, "plant_request", boom)
    run = {"tangent": d.run_tangent, "adjoint-test": d.run_adjoint_test, "sensitivity": d.run_sensitivity,
           "param-grad": d.run_param_grad}[door]
    with pytest.raises(d.AdDoorError) as caught:
        run(_parse(door, "--out", "x", "--hrrrv5-rules", "experimental"))
    assert "not offered for whole windows in this release" in str(caught.value) and "Nothing ran" in str(caught.value)
    d.refuse_hrrrv5_rules(_parse(door, "--out", "x"), door)   # the default (shipped) is not refused
    monkeypatch.setattr(d, "HRRRV5_RULES_REFUSED", None)
    d.refuse_hrrrv5_rules(_parse(door, "--out", "x", "--hrrrv5-rules", "experimental"), door)   # opened: one line


def test_the_session_refuses_the_hrrrv5_switch(tmp_path):
    from woof.hex.ad_session import SensitivitySession
    with pytest.raises(d.AdDoorError, match="not offered for whole windows"):
        SensitivitySession(tmp_path / "s", words=["--hrrrv5-rules", "experimental"])


def test_the_precision_word(tmp_path, opened):
    """--reverse-precision is a word of the compiled route (admitted with it, refused without it); f64 (the true-double
    step) is the default; the f64 dot bar is the release bar of a true-double step."""
    args = _covered(tmp_path, "adjoint-test", "--reverse-precision", "f32")
    assert d.compiled_route(args, "adjoint-test") is True and opened.precision_of(args) == "f32"
    assert opened.precision_of(_covered(tmp_path, "sensitivity")) == "f64"
    assert opened.DOT_BARS == {"f32": 1e-4, "f64": 1e-10}


def test_the_route_is_open_only_up_to_the_largest_checked_mesh(tmp_path, monkeypatch):
    """Sizes are one table (a cells limit): 120 km and 60 km are admitted, each by its whole-step run. THE BREAKAGE:
    above 60 km only the halo transpose has run (30 km R=2/R=4, 15 km R=4/R=8); the 30 km whole step stopped and was
    not rerun, so 30 km, the 210,178-cell variable mesh, 15 km at every rank count and every larger mesh are refused
    by name."""
    from woof.hex.ad.compiled import door as cd
    assert max(cd.SIZES_CHECKED)[0] == 163842
    monkeypatch.setattr(d, "compute_capability", lambda card: "12.0")
    grid, init = tmp_path / "g.nc", tmp_path / "i.nc"
    grid.write_bytes(b"")
    init.write_bytes(b"")
    covered = ["--reverse", "compiled", "--dycore-only", "--grid", str(grid), "--init", str(init)]
    for cells in (40962, 163842):
        monkeypatch.setattr(cd, "_grid_cells", lambda grid, c=cells: c)
        assert d.compiled_route(_parse("adjoint-test", "--out", "o", *covered), "adjoint-test") is True
    for cells, said in ((2621442, "15 km does not fit one card: measured 100.26 GB"),
                        (655362, "30 km is refused until its whole-step run has checked it"),
                        (210178, "a mesh of 210,178 cells is refused until its whole-step run"),
                        (3000000, "a mesh of 3,000,000 cells is refused until its whole-step run")):
        monkeypatch.setattr(cd, "_grid_cells", lambda grid, c=cells: c)
        with pytest.raises(d.AdDoorError, match=re.escape(said)):
            d.compiled_route(_parse("adjoint-test", "--out", "o", *covered), "adjoint-test")
    for ranks in (1, 2, 4, 8):
        with pytest.raises(cd.CompiledRefusal, match="refused at every rank count"):
            cd.refuse_size(2621442, n_ranks=ranks)
        with pytest.raises(cd.CompiledRefusal, match="30 km is refused"):
            cd.refuse_size(655362, n_ranks=ranks)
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
    with pytest.raises(pa.ParamADRefusal, match="sas_pgcon is refused"):
        pa.GfsSasParamAD().run_tl(None, {}, None, 60.0, pa.ParamTLContext(tangents={"sas_pgcon": 1.0}))
    assert "no output depends on it" in pa.PARAM_SPECS["sas_pgcon"].site_note
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    for evaluator in (pa.MynnSurfaceParamAD(), pa.GfsSasParamAD()):
        with pytest.raises(pa.ParamADRefusal, match="refused under strict numerics"):
            evaluator._mod("f64")
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    assert pa.ORO_ARCHS_CHECKED == ("12.0",)
    pa.refuse_architecture("UgwpOroParamAD", pa.ORO_ARCHS_CHECKED, "12.0")
    with pytest.raises(pa.ParamADRefusal, match="sm_89 is refused"):
        pa.refuse_architecture("UgwpOroParamAD", pa.ORO_ARCHS_CHECKED, "8.9")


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
