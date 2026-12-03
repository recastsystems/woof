"""The GFS v17 vertical grid on MPAS: GFS's 127 hybrid layers placed at their heights, lid 79.3 km (gfs-v17-l127),
with the top sponge it ran 24 h at 60 km with.

GFS v17 runs 127 layers to about 80 km (NOAA fix file global_hyblev.l128.txt: 128 interfaces, top at 0.999 Pa).
hex's own 127-level grids are not GFS's (l127-v3: lid 66.3 km).  tools/gfs_l127_vertical_spec.py places each GFS
interface at the height of its pressure in the US Standard Atmosphere 1976 at 101325 Pa; this test rebuilds the
packaged declaration from NOAA's file and holds the pieces of that mapping.
"""
import json
import runpy
from pathlib import Path

import pytest

from woof.hex import init_sources
from woof.hex.vertical_spec import PACKAGED_SPECS, VerticalSpec, resolve_spec_path

ROOT = Path(__file__).resolve().parents[1]
SPEC = PACKAGED_SPECS / "gfs-v17-l127.json"
HYBLEV = Path(__file__).with_name("data") / "global_hyblev.l128.txt"
TOOL = runpy.run_path(str(ROOT / "tools" / "gfs_l127_vertical_spec.py"))


def test_the_packaged_grid_is_gfs_s_127_layers_to_79_km():
    spec = VerticalSpec.from_file(SPEC)
    z = spec.specified_interfaces_m
    assert spec.n_vert_levels == 127 and len(z) == 128 and z[0] == 0.0
    assert spec.ztop_m == z[-1] == pytest.approx(79308.4, abs=0.1)
    assert z[1] == pytest.approx(20.9, abs=0.05)                      # GFS's lowest layer at 101325 Pa
    # MPAS's own 30 km transition and no coordinate-surface smoothing: GFS's layers keep their depth over terrain
    assert spec.hybrid_transition_height_m == 30000.0 and spec.smooth_surfaces is False
    # cos^6 decay: the steepest thinning over the 60 km mesh's highest terrain (5,375 m, the Karakoram) stays above half
    assert 1.0 - 5375.0 * 2.44 / spec.hybrid_transition_height_m > 0.5
    thick = [b - a for a, b in zip(z, z[1:])]
    assert all(t > 0 for t in thick) and max(thick) < 2800
    assert (spec.rayleigh_xnutr, spec.rayleigh_damping_start_m) == (0.2, 22000.0)
    # the top sponge the 24 h 60 km run carried (CAM diffusion on 8 levels, Rayleigh u on 6 at 5 days)
    assert spec.sponge == {"cam_coefficient": 0.2, "cam_damping_levels": 8, "rayleigh_u": True,
                           "rayleigh_u_levels": 6, "rayleigh_u_timescale_days": 5.0}
    assert spec.forecast_arguments()[:6] == ["--cam-coefficient", "0.2", "--cam-damping-levels", "8",
                                             "--damping-start-m", "22000.0"]
    assert resolve_spec_path("gfs-v17-l127") == SPEC.resolve()
    # the lid is above 50 km: the init decodes every GFS level to 0.01 hPa (1 Pa)
    assert init_sources.met_pmin_for_vertical_spec("gfs-v17-l127") == 1.0


def test_the_packaged_grid_rebuilds_from_noaa_s_level_file():
    pairs = TOOL["read_hyblev"](HYBLEV.read_text())
    assert len(pairs) == 128 and pairs[0] == (0.0, 1.0) and pairs[-1] == (0.999, 0.0)
    assert TOOL["build"](pairs, sponge=True) == json.loads(SPEC.read_text())


@pytest.mark.parametrize("pressure,height", [(22632.06, 11000.0), (5474.889, 20000.0), (868.0187, 32000.0),
                                             (110.9063, 47000.0), (66.93887, 51000.0), (3.956420, 71000.0)])
def test_the_standard_atmosphere_layer_bases(pressure, height):
    # US Standard Atmosphere 1976, Table 1 pressures at its layer bases (geopotential height)
    assert TOOL["ussa_height_m"](pressure) == pytest.approx(height, abs=1.0)
