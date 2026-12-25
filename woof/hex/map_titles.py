"""What a map is called on the products page, and the group its button sits in (data/map-titles.v1.json).

THE BREAKAGE THIS PREVENTS (row 750 of the 20 Dec 2026 list): the finished page listed about 50 buttons by the
renderer's names (``var_wrf_sst``, ``500mb_absolute_vorticity_height_winds``) in one alphabetical column."""
from __future__ import annotations

import functools
import json
import re
from pathlib import Path

TABLE = Path(__file__).with_name("data") / "map-titles.v1.json"
_LEVEL = re.compile(r"^(\d+)mb$")
_LAYER = re.compile(r"^(\d+)to(\d+)km$")
_WINDOW = re.compile(r"^(?P<base>.+?)_(?P<a>\d+)_(?P<b>\d+)h_(?P<which>max|min|range)$")
_HOURS = re.compile(r"^(?P<base>.+?)_(?P<n>\d+)h_max$")
_WHICH = {"max": "highest", "min": "lowest", "range": "range"}


@functools.lru_cache(maxsize=1)
def table() -> dict:
    return json.loads(TABLE.read_text(encoding="utf-8"))


def _slug(name: str) -> str:
    """The renderer's own name of a product folder: ``var_wrf_sst`` on disk is ``var:wrf_sst``."""
    return "var:" + name[len("var_"):] if name.startswith("var_wrf_") else name


def _words(name: str) -> str:
    words = table()["words"]
    out = []
    for token in name.replace("var:wrf_", "").split("_"):
        level, layer = _LEVEL.match(token), _LAYER.match(token)
        if level:
            out.append(f"{level.group(1)} hPa")
        elif layer:
            out.append(f"{layer.group(1)}-{layer.group(2)} km")
        else:
            out.append(words.get(token, token))
    return " ".join(word for word in out if word)


def _plain(name: str) -> str:
    titles = table()["titles"]
    if name in titles:
        return titles[name]
    window = _WINDOW.match(name)
    if window:
        return (f"{_plain(window.group('base'))}, {_WHICH[window.group('which')]} over hours "
                f"{window.group('a')}-{window.group('b')}")
    hours = _HOURS.match(name)
    if hours:
        return f"{_plain(hours.group('base'))}, highest over {hours.group('n')} h"
    if name.endswith("_run_max"):
        return f"{_plain(name[:-len('_run_max')])}, highest of the run"
    qpf = re.fullmatch(r"qpf_(\d+)h", name)
    if qpf:
        return f"{qpf.group(1)} h precipitation"
    if name.endswith("_height_winds"):
        level, _, fields = name[:-len("_height_winds")].partition("_")
        fields = _words(fields)
        return f"{_words(level)} {fields + ', ' if fields else ''}height and wind"
    if name.endswith("_height_wind_speed"):
        return f"{_words(name[:-len('_height_wind_speed')])} height and wind speed"
    pair = re.fullmatch(r"(composite_reflectivity|1km_reflectivity)_uh(\d)to(\d)km", name)
    if pair:
        return f"{titles[pair.group(1)]} and {pair.group(2)}-{pair.group(3)} km updraft helicity"
    if name.endswith("_column_max"):
        return f"{_words(name[:-len('_column_max')])}, highest in the column"
    return _words(name)


def title(name: str) -> str:
    """``var_wrf_sst`` -> ``Sea surface temperature``; a tiled entry (``total_qpf/west``) keeps its tile's name."""
    product, _, tile = name.partition("/")
    text = _plain(_slug(product))
    text = text[:1].upper() + text[1:]
    return f"{text} ({tile})" if tile else text


def group(name: str) -> str:
    """The products page's group for a map: the first whose pattern matches its renderer name."""
    product = _slug(name.partition("/")[0])
    for label, pattern in table()["groups"]:
        if re.search(pattern, product):
            return label
    return table()["other_group"]


def group_order() -> list[str]:
    return [label for label, _ in table()["groups"]] + [table()["other_group"]]
