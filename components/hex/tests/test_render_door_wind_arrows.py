"""Wind arrows on hex maps: `--quivers`, `--curved-quivers` and `--quiver-reference` on `render` and `products`.

THE BREAKAGE THESE PREVENT (19 Dec 2026): woof's maps could draw speed-scaled wind arrows and a hex run's could not: the
bundled renderer had no such flag and neither hex command offered one.
"""
from __future__ import annotations

import argparse
import inspect
import json

import pytest

from woof.hex import products_door, render_door
from woof.hex.render_door import RenderDoorError, wind_arrow_arguments


def parsers():
    """Each command's own parser, as a function of the words after the ones it cannot do without."""
    for add, needed in ((render_door.add_render_arguments, ["--out", "maps"]), (products_door.add_products_arguments, [])):
        parser = argparse.ArgumentParser()
        add(parser)
        yield lambda words, parser=parser, needed=needed: parser.parse_args([*needed, *words])


def stand_in(path, usage):
    """A program that prints `usage` for --help and otherwise writes its own arguments beside itself."""
    path.write_text("#!/usr/bin/env python3\nimport json, pathlib, sys\n"
                    f"if '--help' in sys.argv: print({usage!r}); sys.exit(0)\n"
                    "pathlib.Path(__file__).with_suffix('.argv').write_text(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_both_commands_take_the_arrows_and_draw_barbs_unless_asked():
    for parse in parsers():
        plain = parse([])
        assert (plain.wind_arrows, plain.quiver_reference) == (None, None)
        assert parse(["--quivers"]).wind_arrows == "quivers"
        asked = parse(["--curved-quivers", "--quiver-reference", "40"])
        assert (asked.wind_arrows, asked.quiver_reference) == ("curved-quivers", 40.0)


@pytest.mark.parametrize("words", [["--quivers", "--curved-quivers"], ["--quivers", "--quiver-reference", "0"],
                                   ["--quivers", "--quiver-reference", "-5"], ["--quivers", "--quiver-reference", "inf"],
                                   ["--quivers", "--quiver-reference", "nan"], ["--quivers", "--quiver-reference", "fast"]])
def test_two_styles_or_a_speed_that_is_not_one_are_refused(words, capsys):
    for parse in parsers():
        parse([])
        with pytest.raises(SystemExit):
            parse(words)
        assert "quiver" in capsys.readouterr().err


def test_the_flags_and_what_is_refused_by_name(tmp_path):
    new = stand_in(tmp_path / "new", "--barbs|--quivers|--curved-quivers] [--quiver-reference KT]")
    old = stand_in(tmp_path / "old", "--barbs]")
    half = stand_in(tmp_path / "half", "--curved-quivers]")
    ask = lambda style, knots=None: argparse.Namespace(wind_arrows=style, quiver_reference=knots)
    assert wind_arrow_arguments(argparse.Namespace(), old) == [] == wind_arrow_arguments(ask(None), old)
    assert wind_arrow_arguments(ask("quivers"), new) == ["--quivers"]
    assert wind_arrow_arguments(ask("curved-quivers", 37.5), new) == ["--curved-quivers", "--quiver-reference", "37.5"]
    for renderer in (old, half):
        with pytest.raises(RenderDoorError, match="draws no wind arrows"):
            wind_arrow_arguments(ask("quivers"), renderer)
    with pytest.raises(RenderDoorError, match="name one of them"):
        wind_arrow_arguments(ask(None, 40.0), new)
    with pytest.raises(RenderDoorError, match="not one of"):
        wind_arrow_arguments(ask("streaks"), new)


@pytest.mark.parametrize("arrows", [(), ("--quivers", "--quiver-reference", "40")])
def test_the_renderer_is_given_the_flags(tmp_path, arrows):
    program = stand_in(tmp_path / "renderer", "")
    render_door.render_frame(program, tmp_path / "frame.nc", scratch=tmp_path / "s", index=0, products="850mb_height_winds",
                             frames="all", width=1400, height=1000, heavy=False, wind_arrows=arrows)
    argv = json.loads(program.with_suffix(".argv").read_text(encoding="utf-8"))
    assert [a for a in argv if "quiver" in a or a == "40"] == list(arrows)
    assert argv[-1] == str(tmp_path / "frame.nc")


def test_every_draw_of_the_render_door_passes_them_on():
    source = inspect.getsource(render_door._run_render_inner)
    assert source.count("render_frame(") == source.count("wind_arrows=wind_arrows") == 4


def test_the_products_door_hands_them_to_every_view(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(render_door, "run_render", lambda args: seen.append(args) or 0)
    common = dict(histories=[tmp_path / "h.nc"], mesh=tmp_path / "m.nc", init=None, start=None, out_case=tmp_path / "o",
                  scratch_root=tmp_path / "s", view="region", window="mesh", products=["850mb_height_winds"], size="1400x1000",
                  model_label="hex", remap="auto", exes=(None, None), basemap_dir=None, keep_scratch=False)
    for extra in ({}, dict(wind_arrows="quivers", quiver_reference=40.0)):
        try:
            products_door._render_view(**common, **extra)
        except (OSError, ValueError, KeyError):
            pass  # no manifest was written: the arguments are what this test reads
    assert [(a.wind_arrows, a.quiver_reference) for a in seen] == [(None, None), ("quivers", 40.0)]
