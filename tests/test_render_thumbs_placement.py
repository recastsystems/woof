"""A renderer thumbnail (experimental RUSTWX_THUMBS) is filed beside its picture under the picture's delivered name.

The breakage this holds shut (10 Dec 2026, gpuwm 3.0.14 with the thumbnail renderer): rustwx-render writes
<name>.thumb.jpg beside each PNG it draws, and woof render then moved each picture to its delivered name under
<domain>/<product>/<day>/, leaving every thumbnail behind at the flat root under the engine's name. Without a
thumbnail (the default) placement is unchanged.
"""
from __future__ import annotations

from woof import render_layout
from woof.render import _place_engine_output


def test_deliver_carries_the_thumbnail_with_its_picture(tmp_path):
    root = tmp_path / "png"
    root.mkdir()
    source = root / "arwen_scratch_note.png"
    source.write_bytes(b"\x89PNG")
    thumb = root / "arwen_scratch_note.thumb.jpg"
    thumb.write_bytes(b"\xff\xd8")
    path, note = render_layout.deliver(root, source, domain="d02-3km", product="2m_temperature",
                                       day="1974-04-03", layout=render_layout.NESTED)
    assert path.is_file() and not source.exists() and note is None
    assert path.with_name(path.name[:-len(".png")] + ".thumb.jpg").read_bytes() == b"\xff\xd8"
    assert not thumb.exists()


def test_an_engine_map_and_its_thumbnail_are_placed_together(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    engine = nested / "rustwx_wrf_20261128_0z_f001_d01-3km_2m_temperature.png"
    engine.write_bytes(b"\x89PNG")
    (nested / "rustwx_wrf_20261128_0z_f001_d01-3km_2m_temperature.thumb.jpg").write_bytes(b"\xff\xd8")
    placed = _place_engine_output(engine, nested, "d01-3km", render_layout.NESTED)
    assert placed == nested / "d01-3km" / "2m_temperature" / "2026-11-28" / "arwen_wrf_20261128_00z_f001_2m_temperature.png"
    assert (placed.parent / "arwen_wrf_20261128_00z_f001_2m_temperature.thumb.jpg").read_bytes() == b"\xff\xd8"
    assert sorted(p.name for p in nested.iterdir()) == ["d01-3km"]


def test_without_a_thumbnail_placement_is_unchanged(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    engine = nested / "rustwx_wrf_20261128_0z_f001_d01-3km_2m_temperature.png"
    engine.write_bytes(b"\x89PNG")
    placed = _place_engine_output(engine, nested, "d01-3km", render_layout.NESTED)
    assert sorted(p.name for p in placed.parent.iterdir()) == ["arwen_wrf_20261128_00z_f001_2m_temperature.png"]
