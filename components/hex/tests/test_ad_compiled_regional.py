# SPDX-License-Identifier: Apache-2.0
"""--reverse compiled --compiled-model regional-moist (EXPERIMENTAL, off by default): the word, what it refuses by name
before any card, its boundary series and masks, and that without it the compiled route and the default window route
are the ones the doors ran before. No GPU (the GPU check is test_ad_compiled_regional_gpu.py)."""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pytest

import woof.hex
from woof.hex import ad_doors as d

PKG = Path(woof.hex.__file__).resolve().parent / "ad" / "compiled"


def _parse(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="woof hex")
    d.add_ad_parsers(parser.add_subparsers(dest="command"))
    return parser.parse_args(list(argv))


def _mesh(path: Path, *, limited: bool = True, xtime: str | None = None) -> Path:
    """A tiny MPAS-like file: 4 cells, a lateral-boundary zone on the last two (or none)."""
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(str(path), "w") as ds:
        ds.createDimension("nCells", 4)
        ds.createDimension("maxEdges", 3)
        ds.createDimension("nEdges", 5)
        ds.createDimension("nVertLevels", 2)
        ds.createDimension("StrLen", 64)
        ds.createDimension("Time", None)
        coc = ds.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))
        coc[:] = np.array([[2, 3, 4], [1, 3, 4], [1, 2, 4], [1, 2, 3]])
        ne = ds.createVariable("nEdgesOnCell", "i4", ("nCells",))
        ne[:] = 3
        dc = ds.createVariable("dcEdge", "f8", ("nEdges",))
        dc[:] = 3000.0
        ds.sphere_radius = 6371229.0
        bm = ds.createVariable("bdyMaskCell", "i4", ("nCells",))
        bm[:] = np.array([0, 0, 1, 7]) if limited else 0
        if xtime is not None:
            xt = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
            xt[0, :len(xtime)] = np.array(list(xtime), dtype="S1")
    return path


@pytest.fixture
def opened(monkeypatch):
    from woof.hex.ad.compiled import door as cd
    monkeypatch.setattr(d, "compute_capability", lambda card: "12.0")
    return cd


def _regional(tmp_path: Path, door: str, *extra: str, limited: bool = True) -> argparse.Namespace:
    grid = _mesh(tmp_path / "r.grid.nc", limited=limited)
    init = _mesh(tmp_path / "init.nc", limited=limited)
    return _parse(door, "--out", str(tmp_path / "o"), "--reverse", "compiled", "--compiled-model", "regional-moist",
                  "--grid", str(grid), "--init", str(init), *extra)


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_the_word_is_off_by_default_and_the_compiled_route_is_unchanged_without_it(door):
    args = _parse(door, "--out", "x")
    assert args.compiled_model is None and args.compiled_start is None and args.reverse == "window"
    assert d.compiled_route(args, door) is False


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_a_regional_case_is_admitted_with_the_word(tmp_path, door, opened):
    assert d.compiled_route(_regional(tmp_path, door, "--steps", "50", "--dt", "18"), door) is True
    assert d.compiled_route(_regional(tmp_path, door, "--compiled-card-mib", "17000"), door) is True


@pytest.mark.parametrize("door", ["adjoint-test", "sensitivity"])
def test_without_the_word_a_limited_area_mesh_is_refused_as_before(tmp_path, door, opened, monkeypatch):
    monkeypatch.setattr(opened, "_grid_cells", lambda grid: 4)
    args = _regional(tmp_path, door)
    args.compiled_model = None
    args.dycore_only = True
    with pytest.raises(d.AdDoorError, match="is a limited-area mesh .* refused on a limited-area mesh"):
        d.compiled_route(args, door)


def test_the_words_run_only_with_the_compiled_route():
    for words in (["--compiled-model", "regional-moist"], ["--compiled-start", "s.nc"], ["--compiled-card-mib", "9000"]):
        with pytest.raises(d.AdDoorError, match="run only with --reverse compiled"):
            d.compiled_route(_parse("adjoint-test", "--out", "x", *words), "adjoint-test")


def test_compiled_start_is_refused_on_the_dry_route(tmp_path, opened, monkeypatch):
    monkeypatch.setattr(opened, "_grid_cells", lambda grid: 40962)
    grid, init = tmp_path / "g.nc", tmp_path / "i.nc"
    grid.write_bytes(b"")
    init.write_bytes(b"")
    args = _parse("adjoint-test", "--out", "x", "--reverse", "compiled", "--dycore-only", "--grid", str(grid),
                  "--init", str(init), "--compiled-start", str(init))
    with pytest.raises(d.AdDoorError, match="--compiled-start is a word of --compiled-model regional-moist"):
        d.compiled_route(args, "adjoint-test")
    args.compiled_start, args.compiled_card_mib = None, 9000
    with pytest.raises(d.AdDoorError, match="--compiled-card-mib is a word of --compiled-model regional-moist"):
        d.compiled_route(args, "adjoint-test")


REFUSED = [
    ("adjoint-test", ["--dycore-only"], "give one of them"),
    ("adjoint-test", ["--reverse-precision", "f64"], "binary32 throughout"),
    ("adjoint-test", ["--cards", "0,1"], "runs on one card"),
    ("adjoint-test", ["--seed", "2"], "no tangent-linear"),
    ("adjoint-test", ["--dot-directions", "8"], "no tangent-linear"),
    ("sensitivity", ["--dycore-levels", "30"], "the levels are the init file's"),
    ("adjoint-test", ["--spill-dir", "/x"], "nothing spills to disk"),
    ("sensitivity", ["--metric", "w"], "--metric w"),
    ("adjoint-test", ["--steps", "0"], "at least one step"),
    ("adjoint-test", ["--boundary-layer", "taped"], "--boundary-layer is refused: the compiled route runs no boundary"),
    ("sensitivity", ["--tempo-image", "f08"], "the woof engine's TEMPO v3.2.5 twin"),
    ("adjoint-test", ["--physics-mode", "exact"], "neither the exact nor the correct forecast"),
    ("adjoint-test", ["--cumulus", "cu_ntiedtke"], "runs no convection scheme"),
    ("sensitivity", ["--plan", "p"], "--plan is refused"),
    ("adjoint-test", ["--compiled-start", "/nonexistent/s.nc"], "no such file"),
    ("adjoint-test", ["--case", "/nonexistent/dir"], "not a folder"),
]


@pytest.mark.parametrize("door,words,said", REFUSED)
def test_refused_by_name_before_any_card(tmp_path, door, words, said, opened):
    with pytest.raises(d.AdDoorError) as caught:
        d.compiled_route(_regional(tmp_path, door, *words), door)
    text = str(caught.value)
    assert said in text and "Nothing ran" in text and "--compiled-model regional-moist" in text, text


def test_the_gradient_type_word(tmp_path, opened):
    """--ad-grad-prec: f32 by default (and for auto), f64 when asked; both admitted."""
    from woof.hex.ad.compiled import regional_moist_door as rd
    for word, want in ((None, "f32"), ("auto", "f32"), ("f32", "f32"), ("f64", "f64")):
        extra = ["--ad-grad-prec", word] if word else []
        args = _regional(tmp_path, "adjoint-test", *extra)
        assert d.compiled_route(args, "adjoint-test") is True and rd.grad_precision_of(args) == want


def test_a_global_mesh_is_refused_on_the_regional_model(tmp_path, opened):
    with pytest.raises(d.AdDoorError, match="is not a limited-area mesh"):
        d.compiled_route(_regional(tmp_path, "sensitivity", limited=False), "sensitivity")


def test_the_handlers_refuse_before_they_build(tmp_path, monkeypatch, opened):
    from woof.hex.ad.compiled import regional_moist_door as rd

    def boom(*a, **k):
        raise AssertionError("the model was built")
    monkeypatch.setattr(rd, "_build", boom)
    with pytest.raises(d.AdDoorError, match="runs on one card"):
        d.run_adjoint_test(_regional(tmp_path, "adjoint-test", "--cards", "0,1"))
    with pytest.raises(d.AdDoorError, match="--tempo-image is refused"):
        d.run_sensitivity(_regional(tmp_path, "sensitivity", "--tempo-image", "f08"))


def test_the_boundary_series_covers_the_window_or_is_refused_by_name(tmp_path):
    from woof.hex.ad.compiled import regional_moist_door as rd
    case = tmp_path / "case"
    case.mkdir()
    for hhmm in ("00.00", "00.15", "00.30", "01.00"):
        (case / f"history.2026-12-07_{hhmm}.00.nc").write_bytes(b"")
    (case / "diag.2026-12-07_00.15.00.nc").write_bytes(b"")
    t0 = 1796601600.0   # 2026-12-07 00:00:00 UTC
    got = rd.boundary_series(case, t0, 900.0)
    assert [(t, p.name) for t, p in got] == [(0.0, "history.2026-12-07_00.00.00.nc"),
                                            (900.0, "history.2026-12-07_00.15.00.nc")]
    got = rd.boundary_series(case, t0 + 300.0, 900.0)   # the window starts between two files
    assert [t for t, _ in got] == [-300.0, 600.0, 1500.0]
    with pytest.raises(rd.RegionalRefusal, match="does not cover the window"):
        rd.boundary_series(case, t0 + 1800.0, 3600.0)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(rd.RegionalRefusal, match="no history"):
        rd.boundary_series(empty, t0, 900.0)
    assert rd.boundary_series(None, t0, 900.0) == []


def test_the_file_time_is_read_from_xtime(tmp_path):
    from woof.hex.ad.compiled import regional_moist_door as rd
    p = _mesh(tmp_path / "h.nc", xtime="2026-12-07_00:15:00")
    assert rd._file_time(p) == 1796601600.0 + 900.0
    assert rd._file_time(_mesh(tmp_path / "n.nc")) is None


def test_the_default_timestep_is_the_driving_forecasts_else_six_seconds_per_km(tmp_path):
    from woof.hex.ad.compiled import regional_moist_door as rd
    grid = _mesh(tmp_path / "g.nc")
    assert rd.default_dt(grid) == 18.0
    case = tmp_path / "case"
    case.mkdir()
    assert rd.default_dt(grid, case) == 18.0
    (case / "namelist.atmosphere").write_text("&nhyd_model\n    config_dt=20.0\n/\n")
    assert rd.default_dt(grid, case) == 20.0


def test_a_block_is_judged_only_where_its_differences_are_resolved():
    """Measured rows: a wrong derivative fails (its differences agree with each other, not with it); differences
    below the forward's noise are named, not judged; one size within the bar passes."""
    from woof.hex.ad.compiled import regional_moist_door as rd
    ad = 8.179202e-05   # rho_u, 45 steps
    assert rd.judge_block(ad, [6.86e-05, 6.995e-05, 6.984e-05]) == "outside"
    ad = 6.484086e-09   # ni nr, 5 steps
    assert rd.judge_block(ad, [1.314135e-07, 1.055335e-08, 4.604939e-09]) == "not resolved"
    assert rd.judge_block(1.0, [0.5, 0.95, 2.0]) == "passed"
    assert rd.judge_block(0.0, [0.0, 0.0, 0.0]) == "not resolved"


def test_two_differences_below_the_measures_own_rounding_are_not_judged():
    """THE BREAKAGE IT PREVENTS (22 Dec 2026): the same command failed and passed by whether two differences of 9e-8 of a
    measure of 283.1 happened to agree."""
    from woof.hex.ad.compiled import regional_moist_door as rd
    rounding = rd.j_rounding(283.1128624, 8957 * 20)
    assert 3.5e-8 < rounding < 4.5e-8
    ad, first, second = 6.831934e-08, [-3.446124e-07, 4.390125e-08, 4.486978e-08], [-2.280231e-06, 4.350858e-08, 3.905206e-08]
    assert rd.judge_block(ad, first) == "outside"                               # what it read before
    assert {rd.judge_block(ad, fds, rounding=rounding) for fds in (first, second)} == {"not resolved"}
    # a gradient far too large on a block that hardly moves the measure: what it claims is far above the rounding
    for claim, fd in ((1e-4, 1e-9), (1e-6, 1e-8), (0.2, 0.0)):
        assert rd.judge_block(claim, [fd] * 3, rounding=rounding) == "outside"
    # a wrong derivative of a block that moves the measure still fails: rho_u, 1.7e-4 of it, 15 % off
    assert rd.judge_block(8.179202e-05, [6.86e-05, 6.995e-05, 6.984e-05], rounding=rounding) == "outside"


def test_the_card_price_is_the_measured_peak_plus_the_margin():
    from woof.hex.ad.compiled import regional_moist_door as rd
    assert rd.card_need(30120, 59) == int(24_564 * 2**20 * 1.10)
    assert rd.card_need(60240, 59) == 2 * rd.card_need(30120, 59) or abs(rd.card_need(60240, 59) - 2 * rd.card_need(30120, 59)) <= 2


def test_the_host_price_counts_two_states_and_the_heating_a_step():
    from woof.hex.ad.compiled import regional_moist_door as rd
    one = rd.host_need(30120, 91000, 59, 1)
    assert rd.host_need(30120, 91000, 59, 50) == 50 * one
    assert 150e6 < one < 260e6   # about two 100 MB states a step at 3 km, 30,120 cells, 59 levels


#: sha256 of _SALT + each word or two-word phrase of words that must not appear in public text
#: (lower case), so this public file does not carry them as text (the house rule of test_shipped_text_is_public.py).
#: THE BREAKAGE IT PREVENTS: a model written elsewhere came with a header and comments naming another system and
#: its tools, and an argument name of that system; one of them coming back in these files fails here.
_SALT = "woof hex regional-moist folded-text word:"
_PRIVATE_DIGESTS = frozenset({
    "78e3fd68f8360a4f08413062709541835e4c235d313509cd7e16ba7539d716d8",
    "2f03af80b799d2bf4c3a8ded04f8e97874ff43f57248f5a0aa523b2fa162ad76",
    "a7751331f243a838cb5c049bff82f9eff8f18ab487168ca18c368346c494cff8",
    "95f87108bafdf1a3e01134b7321c5ba0258d9924b2455e724839f532c612aca7",
    "d64d15e4a110dfaeebc29a3c39a13a79a7be47815e247683249b87498074b9ae",
    "5a7828019ce27470b5bfae723fc76dc9cdbab21f6207f98011cc7b723507c886",
    "def060b52891fd764333336a810b8e3868b04dce0a84a88e293945201a7021e5",
    "1cba10639a86703459dab13e2d7a98550dbc3203f51530482c85f9f1999c991b",
    "4ecf02a312a371b9fc8980b26131da4fd755d7f9b83e12237d823dd57360ce7a",
    "fe4cbafc4950ee5534554114a8bcad574ed7b587ed6a5d8eab3f1e03f88a9584",
    "1205b4b055bb94d2ff57bcac42f02bfe975fa71a0b32b63f122f15fe4e1bc550",
    "6c5ec68ca7732688b2f272ac7c81384d3a5acdefc06cba89a72c576784aa9831",
    "06a675f87b8fa5b68604585369d74adac204366cb820a6f30b29338e2110c0de",
    "7fd7e312b719c90cbdfff44ed91c21e2372a7a87ecd15e2c66c4467d1185fbb6",
    "fbc2ef0fce28c5a98a2e6f9b16f24db8688685190253b7528c83a6c062a5833e",
    "b48ae51b807d1d22fb1ff6ba9614960458582bd72a334e7b42735639743ab326",
    "7174f9e903f30bd096ff580a2f74390cf69c709708c287120ebef0c15d2826c9",
    "bc24e4de03aa3cd78ca93f18eb67a44a9c4a193456cde489af272d8a39213819",
    "4aa4f9dda7dc9f7e72d8a488b15e6625d86e9dd175e105d973429d0aecf763a3",
    "846db072e3ef83b006f047027cc08f6b7332be91cb5b48beaf906a23e31d24da",
    "ad9c9cafc86de4f2804296da281921af989d7ac8969e31457863b58ed47c5ccc",
})
#: machine paths and names the folded files must not carry either (not private, so plain)
_PLAIN_BANNED = re.compile(r"/workspace|/opt/|sys\.path|RRTMGP|MYNN-aligned", re.I)


def _digest(word: str) -> str:
    import hashlib
    return hashlib.sha256((_SALT + word).encode("utf-8")).hexdigest()


def _phrases(text: str):
    """Every word of the text (lower case), every run of the parts of a word joined by - or _, and every two
    neighbouring words joined by a space."""
    words = re.findall(r"[a-z0-9_]+(?:-[a-z0-9_]+)*", text.lower())
    for w in words:
        parts = re.split(r"([-_])", w)
        tokens, seps = parts[0::2], parts[1::2]
        for i in range(len(tokens)):
            for j in range(i, len(tokens)):
                yield "".join(tokens[k] + (seps[k] if k < j else "") for k in range(i, j + 1))
    for a, b in zip(words, words[1:]):
        yield f"{a} {b}"


def _private_hits(text: str, digests=_PRIVATE_DIGESTS) -> list[str]:
    return sorted({p for p in _phrases(text) if _digest(p) in digests})


def test_the_private_word_matcher_finds_words_parts_and_pairs():
    probe = frozenset({_digest("moist"), _digest("held zone"), _digest("by_step")})
    assert _private_hits("the Regional-Moist step, its HELD   zone; cotangents_by_step", probe) == [
        "by_step", "held zone", "moist"]
    assert _private_hits("held, then the zone", frozenset({_digest("held zone")})) == []


def test_no_private_words_in_the_folded_files():
    """The regional model is hex's: no listed private words, no machine paths."""
    for name in ("card_tape.py", "regional.py", "regional_moist_door.py"):
        text = (PKG / name).read_text(encoding="utf-8")
        hits = _private_hits(text) + _PLAIN_BANNED.findall(text)
        assert hits == [], (name, hits)


def test_the_help_labels_it_experimental_and_says_what_it_is_not():
    parser = argparse.ArgumentParser(prog="woof hex")
    sub = parser.add_subparsers(dest="command")
    d.add_ad_parsers(sub)
    for door in ("adjoint-test", "sensitivity"):
        text = " ".join(sub.choices[door].format_help().split())
        assert "--compiled-model {regional-moist}" in text
        i = text.rindex("--compiled-model {regional-moist}")
        said = text[i:i + 900]
        assert "EXPERIMENTAL, off by default" in said and "not hrrrv5's RRFS-fork TEMPO" in said
        assert "not MPAS's relaxation zone" in said and "no boundary layer, land, radiation or convection" in said


def test_only_explicit_derivative_entries_use_the_regional_model():
    """Only explicit derivative bindings may reach this model, never an ordinary forecast."""
    src = Path(woof.hex.__file__).resolve().parent
    pattern = re.compile(r"regional_moist_door|card_tape|CardTapeStepEngine|RegionalMoistCompiledModel|ad\.compiled\.regional")
    users = sorted(p.relative_to(src).as_posix() for p in src.rglob("*.py")
                   if not p.relative_to(src).as_posix().startswith("ad/compiled/")
                   and pattern.search(p.read_text(encoding="utf-8")))
    assert users == ["torch_bridge/pretrained.py", "torch_bridge/regional.py"], users
    # Importing those adapters must still be safe without opening a CUDA context.
    import ast
    for user in users:
        tree = ast.parse((src / user).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                assert not pattern.search(ast.unparse(node)), user


def test_the_engine_record_names_the_twin(monkeypatch):
    from woof.hex.ad.compiled import regional_moist_door as rd
    rec = rd.engine_record()
    assert rec["measured_with"].startswith("woof source 925a052cac")
    if all(rd._importable(m) for m in rd.TWIN_MODULES):
        assert all(len(rec[m]) == 64 for m in rd.TWIN_MODULES)
    assert os.environ.get("WOOF_GFS_V17_ANALYTICAL_AD") in (None, "0", "")   # never left set by an import
