"""Speed-scaled wind arrows (``--quivers``) and curved ones
(``--curved-quivers``) at the two Python doors to the Rust renderer.

The arrows replace barbs only when asked.  What these tests hold:

* the binary's contract names the three flags, in Python and in the Rust
  source, so a door can never hand them to a build that would refuse them;
* ``woof render`` passes the flags through both of its renderer calls
  (one file, and a series), and a render that never names them is the
  command it always was;
* a key with no arrows, a speed that is not positive, and arrows on the
  matplotlib engine are refused before any frame is read: each would
  otherwise draw barbs while the user asked for arrows.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import woof.cli as cli
from woof import rustwx

WIND_ARROWS_LINE = ("gpuwm-rw-wrfbatch-wind-arrows-v1\t--quivers\t"
                    "--curved-quivers\t--quiver-reference\t")


def test_the_contract_names_the_arrow_flags_in_python_and_in_the_binary():
    root = Path(__file__).resolve().parents[1]
    source = (root / "tools/rustwx/crates/rw-wrfbatch/src/main.rs").read_text(
        encoding="utf-8")
    assert WIND_ARROWS_LINE in rustwx.RENDERER_ABI_MARKER
    assert "gpuwm-rw-wrfbatch-wind-arrows-v1\\t--quivers\\t--curved-quivers\\t" \
           "--quiver-reference\\t" in source
    for flag in ('"--quivers"', '"--curved-quivers"', '"--quiver-reference"'):
        assert flag in source


def test_the_arrow_arguments_are_the_flags_or_nothing():
    assert rustwx.wind_arrow_arguments(None) == []
    assert rustwx.wind_arrow_arguments("quivers") == ["--quivers"]
    assert rustwx.wind_arrow_arguments("curved-quivers", 30) == [
        "--curved-quivers", "--quiver-reference", "30"]
    assert rustwx.wind_arrow_arguments("quivers", 12.5) == [
        "--quivers", "--quiver-reference", "12.5"]


@pytest.mark.parametrize("style, speed, words", [
    (None, 30.0, "name one of them"),
    ("arrows", None, "are not one of"),
    ("quivers", 0.0, "not a positive speed"),
    ("quivers", -5.0, "not a positive speed"),
    ("quivers", float("nan"), "not a positive speed"),
    ("quivers", float("inf"), "not a positive speed"),
])
def test_a_key_without_arrows_or_a_bad_speed_is_refused(style, speed, words):
    with pytest.raises(ValueError, match=words):
        rustwx.wind_arrow_arguments(style, speed)


def _renderer_spy(monkeypatch, tmp_path):
    import subprocess

    seen: list[list[str]] = []

    class Result:
        returncode = 0
        stdout = ""
        stderr = ""

    def spy(command, **kwargs):
        seen.append([str(part) for part in command])
        return Result()

    monkeypatch.setattr(subprocess, "run", spy)
    monkeypatch.setattr("woof.rustwx.find_renderer",
                        lambda: tmp_path / "rw_wrfbatch.exe")
    monkeypatch.setattr("woof.rustwx.probe_renderer",
                        lambda path: (True, "stubbed"))
    monkeypatch.setenv(rustwx.RENDERER_ENV,
                       str((tmp_path / "rw_wrfbatch.exe").resolve()))
    return seen


def test_gpuwm_render_hands_the_arrows_to_the_renderer(monkeypatch, tmp_path):
    from woof import render as render_module

    seen = _renderer_spy(monkeypatch, tmp_path)
    wrfout = tmp_path / "wrfout_d02_x.nc"

    render_module.render_wrfouts_rust(
        [wrfout], products="mslp_10m_winds", timeidx=0,
        outdir=tmp_path / "png", size=(800, 600))
    plain = seen[-1]
    assert not any("quiver" in part for part in plain)

    render_module.render_wrfouts_rust(
        [wrfout], products="mslp_10m_winds", timeidx=0,
        outdir=tmp_path / "png", size=(800, 600),
        quivers="curved-quivers", quiver_reference=30.0)
    curved = seen[-1]
    assert "--curved-quivers" in curved
    assert curved[curved.index("--quiver-reference") + 1] == "30"
    # Nothing else in the command moved (the store root is a fresh
    # temporary folder per render, so its name is set aside).
    def masked(command):
        return ["<store>" if index and command[index - 1] == "--store-root"
                else part for index, part in enumerate(command)]

    assert masked([part for part in curved
                   if part not in ("--curved-quivers", "--quiver-reference",
                                   "30")]) == masked(plain)

    render_module.render_wrfouts_rust(
        [wrfout], products="mslp_10m_winds", timeidx=0,
        outdir=tmp_path / "png", size=(800, 600), quivers="quivers")
    assert "--quivers" in seen[-1] and "--quiver-reference" not in seen[-1]


def test_a_series_render_hands_the_arrows_to_the_renderer(monkeypatch,
                                                         tmp_path):
    seen = _renderer_spy(monkeypatch, tmp_path)
    rustwx.run_renderer_series(
        tmp_path / "rw_wrfbatch.exe", [tmp_path / "a.nc", tmp_path / "b.nc"],
        store_root=tmp_path / "store", out_dir=tmp_path / "png",
        products="250mb_height_winds", frames="0,1",
        quivers="quivers", quiver_reference=50)
    command = seen[-1]
    assert "--quivers" in command
    assert command[command.index("--quiver-reference") + 1] == "50"


@pytest.mark.parametrize("render_only", [True, False])
def test_the_arrow_flags_are_on_both_render_parsers(render_only, tmp_path):
    parser = cli.build_parser(render_only=render_only)
    wrfout = str(tmp_path / "wrfout_d02_2026-08-19_00_00_00")
    args = parser.parse_args(["render", wrfout, "--curved-quivers",
                              "--quiver-reference", "30"])
    assert args.quivers == "curved-quivers" and args.quiver_reference == 30.0
    args = parser.parse_args(["render", wrfout, "--quivers"])
    assert args.quivers == "quivers" and args.quiver_reference is None
    args = parser.parse_args(["render", wrfout])
    assert args.quivers is None and args.quiver_reference is None
    # One wind layer per map: arrows beside streamlines or barbs are refused
    # by the parser, as the binary refuses them.
    for other in ("--streamlines", "--barbs", "--quivers"):
        with pytest.raises(SystemExit):
            parser.parse_args(["render", wrfout, "--curved-quivers", other])


@pytest.mark.parametrize("words, refusal", [
    (["--quiver-reference", "30"], "name one of them"),
    (["--quivers", "--quiver-reference", "0"], "not a positive speed"),
    (["--quivers", "--engine", "matplotlib"], "drawn by the Rust renderer"),
])
def test_gpuwm_render_refuses_arrows_it_could_not_draw(words, refusal,
                                                      monkeypatch, tmp_path,
                                                      capsys):
    seen = _renderer_spy(monkeypatch, tmp_path)
    wrfout = tmp_path / "wrfout_d02_2026-08-19_00_00_00"
    wrfout.write_bytes(b"")
    code = cli.main(["render", str(wrfout), "--out", str(tmp_path / "png"),
                     *words])
    assert code == 2
    assert refusal in capsys.readouterr().err
    assert not seen


def test_a_run_difference_hands_the_arrows_to_the_renderer(tmp_path,
                                                           monkeypatch):
    import subprocess

    calls = []

    def native(command, **kwargs):
        calls.append([str(part) for part in command])
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(rustwx.subprocess, "run", native)
    monkeypatch.setattr(rustwx, "renderer_env", lambda: {})
    for quivers, reference in ((None, None), ("curved-quivers", 40.0)):
        rustwx.run_renderer_difference(
            Path("rw_wrfbatch"), Path("a.nc"), Path("b.nc"),
            store_root=tmp_path / "store", out_dir=tmp_path / "pictures",
            products="850mb_height_winds", labels=("A", "B"),
            quivers=quivers, quiver_reference=reference)
    plain, arrows = calls
    assert not any("quiver" in part for part in plain)
    assert "--curved-quivers" in arrows
    assert arrows[arrows.index("--quiver-reference") + 1] == "40"
    # The runs stay the last words.
    assert arrows[-1] == "a.nc"
