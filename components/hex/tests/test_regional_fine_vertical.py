"""The 59-level grid with HRRRv5's 18 m lowest layer (l59-v1) a region runs when it names it, to MPAS-A's 30 km lid.

A region runs MPAS-A's 55 levels (tc55-v1, 47 m at the ground) unless it names another grid; l59-v1 is experimental: on
a snow-covered New York night it made the night colder and the 10 m wind no weaker (docs/hex-point-hrrr.md).  CPU only:
the plan and the packaged grid, no card."""
from pathlib import Path

import pytest

from woof.hex import regional_door as door
from woof.hex.cli import build_parser
from woof.hex.vertical_spec import VerticalSpec, resolve_spec_path


def _plan(tmp_path, *extra):
    return door.plan(build_parser().parse_args([
        "regional", "--point", "45.75,-75.75", "--cycle", "2026-10-07T18", "--hours", "6", "--source", "gfs",
        "--work-dir", str(tmp_path / "run"), *extra]))


@pytest.mark.parametrize("extra, grid", [
    ((), "tc55-v1.json"), (("--fine-dx-m", "3000", "--radius-km", "300"), "tc55-v1.json"),
    (("--vertical-spec", "l59-v1"), "l59-v1.json"),
    (("--fine-dx-m", "3000", "--radius-km", "300", "--vertical-spec", "l59-v1"), "l59-v1.json")])
def test_a_region_runs_the_fine_grid_when_it_names_it(tmp_path, extra, grid):
    assert Path(_plan(tmp_path, *extra)["paths"]["vertical_spec"]).name == grid


def test_the_fine_grid_has_hrrrv5s_lowest_layers_under_the_same_lid():
    fine, coarse = (VerticalSpec.from_file(resolve_spec_path(name)) for name in ("l59-v1", "tc55-v1"))
    z = fine.specified_interfaces_m
    assert fine.n_vert_levels == len(z) - 1 == 59 and z[0] == 0.0 and z[1] == 18.0 and z[-1] == fine.ztop_m == coarse.ztop_m
    assert sum(1 for height in z[1:] if height < 2000.0) == 23
    assert all(b - a < 1700.0 for a, b in zip(z, z[1:])) and all((c - b) / (b - a) < 1.2 for a, b, c in zip(z, z[1:], z[2:]))
    for key in ("rayleigh_xnutr", "rayleigh_damping_start_m", "hybrid_transition_height_m", "minimum_layer_fraction"):
        assert getattr(fine, key) == getattr(coarse, key)

