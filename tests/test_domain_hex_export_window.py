"""`woof domain --source hex-global` prints the woof hex export line, and its window covers the root.

Breakage (HEX-ARWEN-CHAIN-2026-12-18, finding 6): the wizard printed the window a hex-global config needs as lat/lon
bounds (``36.78,-135.62,56.29,-106.88``), while ``woof hex export`` takes ``--window
region-latlon:CLAT,CLON,W_KM,H_KM``; the user converted it by hand.  Its 2-degree margin was also under four cells
of a 60 km parent, short of the land/water matching search the preparation runs from a root point.

The printed window is read back the way rw_mpas_convert reads it (tools/rustwx/crates/rw-mpas/src/window.rs,
``region_at_mesh_spacing``: H_KM of meridian and W_KM of the centre latitude's parallel on a 6370 km sphere) and
must hold the root's whole footprint, its staggered corners included, with the row's margin on every side.
"""

from __future__ import annotations

import json
import math
import shlex
import tomllib

import numpy as np
import pytest

from woof.cli import main as cli_main
from woof.domain_wizard import region_latlon_window
from woof.ingest.horiz import _MASKED_SEARCH_RADIUS
from woof.source_adapters import HEX_EXPORT_WINDOW_MARGIN_DEG, get_source_adapter
from woof.source_coverage import _root_grid

KM_PER_DEGREE = 6370.0 * math.pi / 180.0


def _converter_box(spec: str) -> tuple[float, float, float, float]:
    """(centre lat, centre lon, half lat span, half lon span) the converter's region-latlon grid covers."""
    kind, _, body = spec.partition(":")
    assert kind == "region-latlon", spec
    clat, clon, width_km, height_km = (float(value) for value in body.split(","))
    half_lat = 0.5 * height_km / KM_PER_DEGREE
    half_lon = 0.5 * width_km / (KM_PER_DEGREE * max(math.cos(math.radians(clat)), 1e-6))
    return clat, clon, half_lat, half_lon


def _holds(box, lat, lon, margin: float) -> bool:
    clat, clon, half_lat, half_lon = box
    dlon = (np.asarray(lon) - clon + 180.0) % 360.0 - 180.0
    return bool(np.all(np.abs(np.asarray(lat) - clat) <= half_lat - margin + 1e-9)
                and np.all(np.abs(dlon) <= half_lon - margin + 1e-9))


def test_the_margin_is_ten_cells_of_a_60_km_parent():
    # The land/water matching search's 8 cells and the sixteen-point stencil's 2: if the search widens, so must this.
    assert HEX_EXPORT_WINDOW_MARGIN_DEG == pytest.approx((_MASKED_SEARCH_RADIUS + 2) * 60.0 / KM_PER_DEGREE)
    assert get_source_adapter("hex-global").window_margin_deg == HEX_EXPORT_WINDOW_MARGIN_DEG


@pytest.mark.parametrize("area", [
    "36.78,-135.62,56.29,-106.88",     # the chain run's printed box (Pacific Northwest)
    "-47.10,160.20,-31.40,-171.30",    # southern hemisphere, across the antimeridian
    "58.00,170.00,72.40,-150.00",      # high latitude, across the antimeridian
    "-5.55,-60.05,5.55,-39.95",        # straddling the equator
])
def test_the_window_holds_the_area_it_is_cut_for(area):
    south, west, north, east = (float(value) for value in area.split(","))
    box = _converter_box(region_latlon_window(area))
    span = (east - west) % 360.0
    lats = np.array([south, south, north, north, 0.5 * (south + north)])
    lons = np.array([west, east, west, east, west + 0.5 * span])
    assert _holds(box, lats, lons, 0.0), (area, box)
    # and not much more: whole kilometres and the centre's rounding only
    clat, _, half_lat, half_lon = box
    assert 2.0 * half_lat - (north - south) < 0.05
    assert 2.0 * half_lon - span < 0.05 / max(math.cos(math.radians(clat)), 0.1)


def test_a_box_the_region_form_cannot_hold_takes_the_global_mesh_window():
    assert region_latlon_window("-89.80,-180.00,-60.00,180.00") == "global-mesh"
    assert region_latlon_window("-60.00,-179.00,60.00,179.00") == "global-mesh"


def _domain(tmp_path, capsys, *where):
    out = tmp_path / "area.toml"
    rc = cli_main(["domain", "--source", "hex-global", "--cadence", "3", "--card", "32gb",
                   "--cycle", "2026-12-18T00", "--hours", "12", "--out", str(out), *where])
    printed = capsys.readouterr().out
    assert rc == 0, printed
    config = tomllib.loads(out.read_text(encoding="utf-8"))
    root = config["domain"][0]
    lat, lon = _root_grid(config["projection"], int(root["nx"]), int(root["ny"]), float(root["dx"])).latlon_c()
    lines = [line.strip() for line in printed.splitlines()
             if line.strip().startswith("woof hex export")]
    assert len(lines) == 1, printed
    return shlex.split(lines[0]), np.asarray(lat), np.asarray(lon)


def _covers(tokens, lat, lon, out_dir):
    assert tokens[:4] == ["woof", "hex", "export", "RUN"], tokens
    assert tokens[tokens.index("--field-set") + 1] == "full"
    assert tokens[tokens.index("--out") + 1].endswith(out_dir)
    box = _converter_box(tokens[tokens.index("--window") + 1])
    assert _holds(box, lat, lon, HEX_EXPORT_WINDOW_MARGIN_DEG), box


def test_the_chain_west_case_prints_a_window_holding_both_grids(tmp_path, capsys):
    """The chain's West command: 12 km parent with a 3 km nest, 450 km of buffer round the nest polygon."""
    nest = tmp_path / "west-nest.geojson"
    nest.write_text(json.dumps({"type": "Polygon", "coordinates": [[
        [-125.5, 43.5], [-117.0, 43.5], [-117.0, 50.0], [-125.5, 50.0], [-125.5, 43.5]]]}), encoding="utf-8")
    tokens, lat, lon = _domain(tmp_path, capsys, "--root-dx", "12", "--chain", "4", f"--polygon={nest}",
                               "--buffer-km", "450,0", "--name", "west")
    _covers(tokens, lat, lon, "data/west")


@pytest.mark.parametrize("point", ["64.8,-147.7", "-41.3,174.8"])
def test_a_point_domain_prints_a_window_holding_its_root(tmp_path, capsys, point):
    tokens, lat, lon = _domain(tmp_path, capsys, f"--point={point}", "--root-dx", "12",
                               "--point-extent-km", "1500", "--name", "pt")
    _covers(tokens, lat, lon, "data/pt")
