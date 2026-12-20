"""Where ``--point`` and ``--strip-point`` put a child, and what a strip refusal says.

A 36 h outer run wrote its perimeter strip at the WPS nest origin (38, 42)
for a 366x408 child at ratio 3 (122 x 136 parent cells, both even).  The
planning ``woof downscale --point`` centred on the same point put the
child at (38, 43) and refused the strip with "parent grid, child
placement, width or physics mismatch".  Fixed here, each with a test that
fails on 3.0.15:

* the refusal names what differs, with the strip's and the request's
  values;
* ``--point`` and ``--strip-point`` centre an even span on the parent
  cell edge nearest the point, where WPS and WRF put a domain's centre
  (``e_we/2``), instead of on the high edge of the point's nearest cell;
* a strip written for the same point under another rounding is taken
  with its placement, and the door says so; a strip written for another
  place still refuses.
"""
import argparse
from dataclasses import asdict, replace
from datetime import datetime
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof import parent_strip as ps
from woof.cli import main as cli_main
from woof.downscale import (
    PLACEMENT_TIE_CELLS, _centered_placement, _derive_child_run_config, _nearest_parent_index,
    _render_child_toml)
from woof.offline_child import OfflineChildPlacement
from test_downscale_cli import (
    _PARENT_CONFIG, _SURFACE_PARENT_CONFIG, _controller_point_args,
    _named_checkpoint, _plan_document, needs_netcdf_bridge)
from test_offline_child import _history, _mp28_child_config

_START = datetime(1974, 4, 3, 12)


def _lambert_parent():
    """The proof parent: 201 x 223 at 9 km, Lambert, around 34.5 N 94 W.

    The settings ``woof domain --point 34.5243,-94.0197 --grid 201x223
    --root-dx 9`` writes.  The point 34.5 N 94.0 W sits 0.2 of a cell east
    and 0.3 of a cell south of its nearest mass point.
    """
    from woof.static.projection import projection_class

    return projection_class("lambert")(
        ref_lat=34.5243, ref_lon=-94.0197, truelat1=24.52, truelat2=44.52,
        stand_lon=-94.0197, dx=9000.0, dy=9000.0, e_we=202, e_sn=224)


def _fixture_point(j, i):
    """A point at 0-based parent position (j, i) of the 20 x 18 fixture.

    ``_give_the_parent_a_real_projection``: XLAT rises linearly from 38 to
    41 over the 18 rows, XLONG from -86 to -82 over the 20 columns.
    """
    return 38.0 + j * 3.0 / 17.0, -86.0 + i * 4.0 / 19.0


#: 0.3 of a cell south of mass point (j, i) = (9, 9) and 0.2 east of it.
#: A 12 x 10 child at ratio 1 (even spans) is centred nearest at parent
#: start (5, 5); the nearest-mass-point rule of 3.0.15 gave (5, 6).
_POINT = _fixture_point(8.7, 9.2)


def _write_strip(directory, placement, *, mp, moist=True, nz=2, dt=3,
                 stride=100, records=4, start=_START):
    """A sealed strip with ``records`` snapshots every ``dt * stride`` s."""
    cfg = SimpleNamespace(dt=dt, nz=nz, mp_physics=mp, use_theta_m=moist)
    writer = ps._Writer(directory, cfg, placement,
                        max(5, 2 * placement.parent_grid_ratio + 1),
                        start, 0, stride)
    ny, nx = placement.parent_ny, placement.parent_nx
    for k in range(records):
        fields = {name: np.full((levels, ny + (stagger == "y"),
                                 nx + (stagger == "x")), 1.0 + k, "f4")
                  for name, stagger, levels, _ in writer.layout}
        writer.capture(fields, k * stride)
    writer.close(True)
    return writer.path


def _point_door(tmp_path, *, strip=None):
    _named_checkpoint(
        tmp_path,
        dict(_SURFACE_PARENT_CONFIG, nx=20, ny=18, nz=2, grid_id=1,
             dt=3.0, run_seconds=7200.0, nested=False, specified=False))
    args = _controller_point_args(tmp_path, restart="latest",
                                  extra=["--child-size", "12,10"])
    args[args.index("--point") + 1] = f"{_POINT[0]:.9f},{_POINT[1]:.9f}"
    if strip is not None:
        args += ["--parent-strip", str(strip)]
    return args


# ---------------------------------------------------------------------------
# 1. The refusal names what differs
# ---------------------------------------------------------------------------

def _child_config_door(tmp_path):
    for index in range(3):
        _history(tmp_path / f"wrfout_d03_1974-04-03_{12 + index:02d}_00_00",
                 _START.replace(hour=12 + index), ny=18, nx=20)
    namelist = tmp_path / "namelist.input"
    namelist.write_text("&physics\n mp_physics = 8,\n/\n", encoding="utf-8")
    child_toml = tmp_path / "child.toml"
    merged = _derive_child_run_config(
        _PARENT_CONFIG, parent={"nx": 20, "ny": 18, "dx": 1000.0, "dy": 1000.0},
        ratio=1, child_nx=12, child_ny=10, run_seconds=600.0,
        output_interval_s=300.0)
    child_toml.write_text(_render_child_toml(merged), encoding="utf-8")
    return [
        "downscale", str(tmp_path), "--parent-domain", "3",
        "--parent-namelist", str(namelist),
        "--child-config", str(child_toml), "--ratio", "1",
        "--i-parent-start", "4", "--j-parent-start", "4",
        "--parent-terrain", "--accept-parent-cadence",
        "--out", str(tmp_path / "child-run"), "--dry-run"]


@needs_netcdf_bridge
def test_nested_route_refusal_names_the_placement_with_both_values(tmp_path, capsys):
    """The runner's real nested route: ``--child-config`` with explicit starts."""
    strip = _write_strip(tmp_path, OfflineChildPlacement(20, 18, 12, 10, 1, 4, 6), mp=8)
    rc = cli_main(_child_config_door(tmp_path) + ["--parent-strip", str(strip)])
    err = capsys.readouterr().err
    assert rc == 2
    assert (f"invalid parent strip {strip.resolve()}: child placement differs: "
            "strip i,j start 4,6, request 4,4") in err
    for agreed in ("parent grid differs", "child size differs", "ratio differs",
                   "vertical levels differ", "microphysics differs",
                   "width does not fit", "moisture differs"):
        assert agreed not in err
    assert "width or physics mismatch" not in err


@needs_netcdf_bridge
def test_point_refusal_names_every_difference(tmp_path, capsys):
    """A strip for another place and another microphysics: both are named."""
    strip = _write_strip(tmp_path, OfflineChildPlacement(20, 18, 12, 10, 1, 5, 3), mp=28)
    rc = cli_main(_point_door(tmp_path, strip=strip))
    err = capsys.readouterr().err
    assert rc == 2
    mp = int(_SURFACE_PARENT_CONFIG["mp_physics"])
    assert (f"invalid parent strip {strip.resolve()}: child placement differs: strip i,j start "
            f"5,3, request 5,5; microphysics differs: strip mp_physics 28, "
            f"parent history {mp}") in err


def test_every_difference_is_named_with_both_values(tmp_path):
    placement = OfflineChildPlacement(20, 18, 12, 10, 1, 4, 4)
    header = dict(placement=asdict(OfflineChildPlacement(22, 18, 6, 10, 2, 3, 4)),
                  nz=3, mp=28, width=12, moist=0)
    contract = SimpleNamespace(frames=[SimpleNamespace(dimensions={"bottom_top": 2})],
                               source_mp_physics=8)
    cfg = SimpleNamespace(spec_bdy_width=5, nx=12, ny=10, use_theta_m=True)
    assert ps.strip_differences(header, placement, contract, cfg) == [
        "parent grid differs: strip 22x18, request 20x18",
        "ratio differs: strip 2, request 1",
        "child size differs: strip 6x10, request 12x10",
        "child placement differs: strip i,j start 3,4, request 4,4",
        "vertical levels differ: strip 3, parent history 2",
        "microphysics differs: strip mp_physics 28, parent history 8",
        "width does not fit: strip 12 columns, child needs 5 to 10",
        "moisture differs: strip carries no moist theta (THM), child runs use_theta_m",
    ]
    same = dict(header, placement=asdict(placement), nz=2, mp=8, width=5, moist=1)
    assert ps.strip_differences(same, placement, contract, cfg) == []


# ---------------------------------------------------------------------------
# 2. --point centres an even span on the cell edge nearest the point (WPS)
# ---------------------------------------------------------------------------

@needs_netcdf_bridge
def test_point_centres_an_even_span_on_the_edge_nearest_the_point(tmp_path, capsys):
    assert cli_main(_point_door(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "parent start (5, 5)" in out
    plan = _plan_document(tmp_path)
    assert (plan["placement"]["i_parent_start"],
            plan["placement"]["j_parent_start"]) == (5, 5)
    assert "point_alone" not in plan["placement"]


def test_strip_point_on_the_user_shape_writes_the_wps_origin(tmp_path, monkeypatch):
    """366 x 408 at ratio 3 in a 9 km parent around 34.5 N 94 W."""
    monkeypatch.delenv(ps._ENV, raising=False)
    grid = _lambert_parent()
    lat2d, lon2d = (np.asarray(a, dtype=np.float32) for a in grid.latlon_mass())
    x, y = (float(v) for v in grid.latlon_to_ij(34.5, -94.0))
    # WPS's own position of the point (module_llxy), and the start that
    # puts a 122 x 136 cell child's centre (start - 1/2 + span/2) nearest it.
    assert (math.floor(x + 0.5 - 61 + 0.5), math.floor(y + 0.5 - 68 + 0.5)) == (41, 44)
    # The 3.0.15 rule: the nearest mass point, then the high edge.
    j0, i0 = _nearest_parent_index(lat2d, lon2d, 34.5, -94.0)
    assert (i0 + 2 - 61, j0 + 2 - 68) == (41, 45)
    parser = argparse.ArgumentParser()
    ps.add_strip_arguments(parser)
    args = parser.parse_args(["--strip-point", "34.5,-94,366,408,3", "--strip-steps", "1"])
    cfg = replace(_mp28_child_config(mp=8), nx=201, ny=223, dt=45., run_seconds=7200.)
    with ps.strip_scope(args):
        output = ps.strip_output(tmp_path, cfg, datetime(2026, 12, 14),
                                 lambda: (lat2d, lon2d), review=True)
        placement, = output.writers
    assert (placement.i_parent_start, placement.j_parent_start) == (41, 44)
    assert output.writers[placement].path.name == "perimeter-41-44-366-408-r3.gstrip"


@pytest.mark.parametrize("child", [(366, 408), (363, 405), (366, 405)])
def test_point_start_puts_the_centre_within_half_a_cell(child):
    """Anywhere in the cell, both span parities: WPS's nearest placement."""
    from woof.downscale import _fractional_parent_index

    grid = _lambert_parent()
    lat2d, lon2d = (np.asarray(a, dtype=np.float32) for a in grid.latlon_mass())
    rng = np.random.default_rng(1214)
    nx, ny = child
    for x, y in rng.uniform([90.0, 100.0], [112.0, 124.0], size=(80, 2)):
        lat, lon = (float(v) for v in grid.ij_to_latlon(x, y))
        j, i = _fractional_parent_index(lat2d, lon2d, lat, lon)
        assert abs(i + 1 - x) < 2e-4 and abs(j + 1 - y) < 2e-4
        p = _centered_placement({"nx": 201, "ny": 223}, j0=j, i0=i, ratio=3,
                                child_nx=nx, child_ny=ny)
        for start, span, where in ((p.i_parent_start, nx // 3, x),
                                   (p.j_parent_start, ny // 3, y)):
            assert abs(start - 0.5 + span / 2.0 - where) <= 0.5 + PLACEMENT_TIE_CELLS


def test_a_point_on_a_tie_rounds_up_as_before():
    """On a mass point (even span) or an edge (odd span), the higher start.

    WRF's own INT(x+.5).  Unchanged from 3.0.15 for a point exactly on a
    mass point, so a parent centred on its CEN_LAT/CEN_LON keeps its name.
    """
    from woof.downscale import _fractional_parent_index

    grid = _lambert_parent()
    lat2d, lon2d = (np.asarray(a, dtype=np.float32) for a in grid.latlon_mass())
    lat, lon = (float(v) for v in grid.ij_to_latlon(101.0, 112.0))
    j, i = _fractional_parent_index(lat2d, lon2d, lat, lon)
    even = _centered_placement({"nx": 201, "ny": 223}, j0=j, i0=i, ratio=3,
                               child_nx=366, child_ny=408)
    assert (even.i_parent_start, even.j_parent_start) == (41, 45)
    lat, lon = (float(v) for v in grid.ij_to_latlon(101.5, 112.5))
    j, i = _fractional_parent_index(lat2d, lon2d, lat, lon)
    odd = _centered_placement({"nx": 201, "ny": 223}, j0=j, i0=i, ratio=3,
                              child_nx=363, child_ny=405)
    assert (odd.i_parent_start, odd.j_parent_start) == (42, 46)


def test_cycle_children_are_placed_by_the_same_rule():
    """``woof.cycle.placement`` resolves through the same primitive."""
    from woof.cycle.placement import (PlacementRequest, parent_geometry_from_fields,
                                       resolve_placement)

    lat = 30.0 + 0.05 * np.arange(60, dtype=np.float64)[:, None]
    lon = -100.0 + 0.05 * np.arange(80, dtype=np.float64)[None, :]
    parent = parent_geometry_from_fields(
        lat_field=np.broadcast_to(lat, (60, 80)).copy(),
        lon_field=np.broadcast_to(lon, (60, 80)).copy(), dx_m=3000.0)

    def resolved(j, i):
        got = resolve_placement(
            PlacementRequest(lat=30.0 + 0.05 * j, lon=-100.0 + 0.05 * i, dx_m=1000.0,
                             nx=30, ny=30, source="tracker", strength=55.0,
                             evidence={}),
            parent_geometry=parent, grid_id=2)
        return got.j_parent_start, got.i_parent_start

    # 10 parent cells: centred on the edge nearest the point (3.0.15: (27, 37)).
    assert resolved(29.7, 40.2) == (26, 37)
    assert resolved(30.0, 40.0) == (27, 37)   # on a mass point: rounds up, as before


# ---------------------------------------------------------------------------
# 3. A strip written for the same point under another rounding is taken
# ---------------------------------------------------------------------------

def test_serves_point_is_the_childs_central_cells():
    even = OfflineChildPlacement(40, 40, 12, 10, 1, 5, 5)   # centre i 10.5, j 9.5
    assert ps.serves_point(even, (9.5 - 1 + 1.0, 10.5 - 1 - 1.0))
    assert not ps.serves_point(even, (9.5 - 1 + 1.02, 10.5 - 1))
    odd = OfflineChildPlacement(40, 40, 11, 9, 1, 5, 5)     # centre i 10, j 9
    assert ps.serves_point(odd, (9 - 1 + 0.5, 10 - 1 - 0.5))
    assert not ps.serves_point(odd, (9 - 1 + 0.52, 10 - 1))


@needs_netcdf_bridge
@pytest.mark.parametrize("choice", ["path", "auto"])
@pytest.mark.parametrize("start,announced", [((5, 5), False), ((5, 6), True)])
def test_point_runs_at_the_strip_written_for_it(tmp_path, capsys, choice, start,
                                                announced):
    """(5, 5) is WPS's origin for the point; (5, 6) is 3.0.15's rounding."""
    mp = int(_SURFACE_PARENT_CONFIG["mp_physics"])
    strip = _write_strip(tmp_path, OfflineChildPlacement(20, 18, 12, 10, 1, *start), mp=mp)
    rc = cli_main(_point_door(tmp_path, strip=strip if choice == "path" else None))
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert f"parent start ({start[0]}, {start[1]})" in captured.out
    statement = (f"parent strip {strip.name} was written at parent start "
                 f"({start[0]}, {start[1]}); --point")
    assert (statement in captured.out) is announced
    plan = _plan_document(tmp_path)
    assert (plan["placement"]["i_parent_start"],
            plan["placement"]["j_parent_start"]) == start
    assert Path(plan["parent_strip"]["path"]).resolve() == strip.resolve()
    if announced:
        assert "alone gives (5, 5)" in captured.out
        assert plan["placement"]["point_alone"]["j_parent_start"] == 5
    else:
        assert "point_alone" not in plan["placement"]


# ---------------------------------------------------------------------------
# 4. A planning point on a tie, the runner's safe point, an explicit corner
# ---------------------------------------------------------------------------

def _grid(kind, lat, dx_km, n=201):
    """A WPS-style parent of ``n`` x ``n`` cells centred at ``lat``, 94 W."""
    from woof.static.projection import projection_class

    common = dict(ref_lat=lat, ref_lon=-94.0, stand_lon=-94.0, dx=dx_km * 1000.0,
                  dy=dx_km * 1000.0, e_we=n + 1, e_sn=n + 1)
    if kind == "lambert":
        return projection_class("lambert")(truelat1=lat - 10.0, truelat2=lat + 10.0, **common)
    if kind == "polar":
        return projection_class("polar")(truelat1=lat, truelat2=lat, **common)
    return projection_class("mercator")(truelat1=lat, truelat2=lat, **common)


def _start_3015(lat2d, lon2d, lat, lon, span):
    """3.0.15's rule: the nearest mass point, then the old centring (1-based)."""
    j0, i0 = _nearest_parent_index(lat2d, lon2d, lat, lon)
    return (int(math.floor(i0 + 1 - (span - 1) / 2.0 + 0.5)),
            int(math.floor(j0 + 1 - (span - 1) / 2.0 + 0.5)))


def _start_now(lat2d, lon2d, lat, lon, ratio, nx, ny):
    from woof.downscale import _fractional_parent_index

    j, i = _fractional_parent_index(lat2d, lon2d, lat, lon)
    p = _centered_placement({"nx": lat2d.shape[1], "ny": lat2d.shape[0]}, j0=j, i0=i,
                            ratio=ratio, child_nx=nx, child_ny=ny)
    return p.i_parent_start, p.j_parent_start


_SHAPES = [("lambert", 34.5, 9.0), ("lambert", 47.0, 3.0), ("lambert", 34.5, 1.0),
           ("lambert", 40.0, 0.333), ("mercator", 12.0, 3.0), ("polar", 72.0, 3.0)]


@pytest.mark.parametrize("kind,lat,dx_km", _SHAPES)
def test_the_runners_planning_mass_point_keeps_its_start(kind, lat, dx_km):
    """The runner plans at mass point start + (span-1)//2, written with 5 decimals.

    Under an even span that point is exactly a tie of the WPS rule.  It must
    give the runner's start on every parent, as 3.0.15 did, whatever noise
    the 5 decimals and the parent's float32 coordinates add.
    """
    grid = _grid(kind, lat, dx_km)
    lat2d, lon2d = (np.asarray(a, dtype=np.float32) for a in grid.latlon_mass())
    rng = np.random.default_rng(1215)
    for _ in range(60):
        ratio = int(rng.choice([3, 5]))
        span_i, span_j = (int(v) for v in rng.integers(6, 60, size=2))
        i_start, j_start = (int(v) for v in rng.integers(10, 201 - 70, size=2))
        x = i_start + (span_i - 1) // 2
        y = j_start + (span_j - 1) // 2
        plat, plon = (round(float(v), 5) for v in grid.ij_to_latlon(x, y))
        nx, ny = span_i * ratio, span_j * ratio
        assert _start_3015(lat2d, lon2d, plat, plon, span_i)[0] == i_start
        assert _start_now(lat2d, lon2d, plat, plon, ratio, nx, ny) == (i_start, j_start), (
            ratio, span_i, span_j)


@pytest.mark.parametrize("kind,lat,dx_km", _SHAPES)
def test_the_quarter_cell_safe_point_gives_the_start_under_both_rules(kind, lat, dx_km):
    """The box centre moved a quarter parent cell to the low side, both axes."""
    grid = _grid(kind, lat, dx_km)
    lat2d, lon2d = (np.asarray(a, dtype=np.float32) for a in grid.latlon_mass())
    rng = np.random.default_rng(1216)
    for _ in range(60):
        ratio = int(rng.choice([3, 5]))
        span_i, span_j = (int(v) for v in rng.integers(6, 60, size=2))
        i_start, j_start = (int(v) for v in rng.integers(10, 201 - 70, size=2))
        x = i_start - 0.5 + span_i / 2.0 - 0.25
        y = j_start - 0.5 + span_j / 2.0 - 0.25
        plat, plon = (round(float(v), 5) for v in grid.ij_to_latlon(x, y))
        old_i, _ = _start_3015(lat2d, lon2d, plat, plon, span_i)
        _, old_j = _start_3015(lat2d, lon2d, plat, plon, span_j)
        assert (old_i, old_j) == (i_start, j_start)
        assert _start_now(lat2d, lon2d, plat, plon, ratio,
                          span_i * ratio, span_j * ratio) == (i_start, j_start)


def _corner_door(tmp_path, *, i=5, j=6, size="12,10", point=False, strip=None):
    """The fixture parent's door with an explicit corner (and ``--point`` kept if asked)."""
    args = _point_door(tmp_path, strip=strip)
    args[args.index("--child-size") + 1] = size
    if not point:
        at = args.index("--point")
        del args[at:at + 2]
    return args + ["--i-parent-start", str(i), "--j-parent-start", str(j)]


@needs_netcdf_bridge
def test_an_explicit_corner_derives_the_child_exactly_there(tmp_path, capsys):
    """No --point: the corner is the placement, as given (3.0.15 refused it)."""
    assert cli_main(_corner_door(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "parent start (5, 6) as given" in out
    plan = _plan_document(tmp_path)
    assert (plan["placement"]["i_parent_start"], plan["placement"]["j_parent_start"]) == (5, 6)


@needs_netcdf_bridge
def test_an_explicit_corner_takes_only_its_own_strip(tmp_path, capsys):
    mp = int(_SURFACE_PARENT_CONFIG["mp_physics"])
    own = _write_strip(tmp_path, OfflineChildPlacement(20, 18, 12, 10, 1, 5, 6), mp=mp)
    assert cli_main(_corner_door(tmp_path, strip=own)) == 0
    assert Path(_plan_document(tmp_path)["parent_strip"]["path"]).resolve() == own.resolve()
    capsys.readouterr()
    second = tmp_path / "second"
    second.mkdir()
    near = _write_strip(second, OfflineChildPlacement(20, 18, 12, 10, 1, 5, 5), mp=mp)
    rc = cli_main(_corner_door(second, strip=near))
    captured = capsys.readouterr()
    assert rc == 2
    assert "child placement differs: strip i,j start 5,5, request 5,6" in captured.err
    assert "was written at parent start" not in captured.out


@needs_netcdf_bridge
def test_point_with_an_explicit_corner_is_refused_by_name(tmp_path, capsys):
    """3.0.15 read --point and dropped the starts without a word."""
    rc = cli_main(_corner_door(tmp_path, point=True))
    err = capsys.readouterr().err
    assert rc == 2
    assert ("--point and the starts (--i-parent-start/--j-parent-start) both place the child"
            in " ".join(err.split()))


@needs_netcdf_bridge
def test_an_explicit_corner_needs_a_size(tmp_path, capsys):
    args = _corner_door(tmp_path)
    at = args.index("--child-size")
    del args[at:at + 2]
    assert cli_main(args) == 2
    assert "needs --i-parent-start, --j-parent-start and --child-size (missing --child-size)" in (
        capsys.readouterr().err)


#: What ``woof downscale --help`` says about each start, whitespace collapsed.
#: A controller detects the explicit corner by the phrase "explicit parent
#: origin" in these lines; changing them breaks that detection.
_START_HELP = {
    "--i-parent-start": (
        "1-based west-east parent index of the child's southwest corner (WPS "
        "i_parent_start). Required with --child-config. Without --child-config, with "
        "--j-parent-start and --child-size, it is the explicit parent origin: the child "
        "is derived at exactly this corner (placement, strip matching, terrain). "
        "Refused with --point"),
    "--j-parent-start": (
        "1-based south-north parent index of the child's southwest corner (WPS "
        "j_parent_start). Required with --child-config. Without --child-config, with "
        "--i-parent-start and --child-size, it is the explicit parent origin: the child "
        "is derived at exactly this corner (placement, strip matching, terrain). "
        "Refused with --point"),
}


def test_the_start_help_is_pinned():
    """The exact help of each start, as the parser holds it."""
    from woof.downscale import register_cli

    subparsers = argparse.ArgumentParser().add_subparsers()
    register_cli(subparsers)
    parser = subparsers.choices["downscale"]
    helps = {option: action.help for action in parser._actions
             for option in action.option_strings}
    for flag, line in _START_HELP.items():
        assert " ".join(helps[flag].split()) == line, flag


@pytest.mark.parametrize("columns", ["40", "60", "80", "120", "200"])
def test_help_names_the_explicit_parent_origin(capsys, monkeypatch, columns):
    """Each start's own --help entry carries the phrase at any terminal width.

    argparse wraps at spaces and after hyphens; the phrase has no hyphen, so
    it reads the same once whitespace is collapsed.
    """
    monkeypatch.setenv("COLUMNS", columns)
    with pytest.raises(SystemExit):
        cli_main(["downscale", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    for flag, following in (("--i-parent-start I_PARENT_START", "--j-parent-start J_PARENT_START"),
                            ("--j-parent-start J_PARENT_START", "--child-size NX[,NY]")):
        entry = text[text.index(flag + " 1-based"):]
        entry = entry[:entry.index(following)]
        assert "explicit parent origin" in entry, (columns, flag)
    assert text.count("explicit parent origin") == 2


def test_the_stencil_refusal_names_the_starts_that_fit():
    """The tiny-nest refusal says which starts fit and what margin to keep."""
    with pytest.raises(ValueError) as caught:
        OfflineChildPlacement(18, 18, 36, 36, 3, 2, 5)
    text = str(caught.value)
    low, high = OfflineChildPlacement(18, 18, 36, 36, 3, 4, 4).start_range("i")
    assert f"i_parent_start {low} to {high}" in text
    assert "parent cells between the child and the parent's edges" in text
    with pytest.raises(ValueError, match="needs a parent of at least"):
        OfflineChildPlacement(18, 18, 48, 48, 3, 3, 3)


@pytest.mark.parametrize("ratio", [1, 2, 3, 5])
def test_start_range_is_exactly_what_the_stencil_admits(ratio):
    rng = np.random.default_rng(ratio)
    for _ in range(40):
        parent = int(rng.integers(8, 40))
        span = int(rng.integers(1, parent))
        probe = OfflineChildPlacement.__new__(OfflineChildPlacement)
        object.__setattr__(probe, "parent_nx", parent)
        object.__setattr__(probe, "parent_ny", parent)
        object.__setattr__(probe, "child_nx", span * ratio)
        object.__setattr__(probe, "child_ny", span * ratio)
        object.__setattr__(probe, "parent_grid_ratio", ratio)
        low, high = probe.start_range("i")
        for start in range(-2, parent + 3):
            try:
                OfflineChildPlacement(parent, parent, span * ratio, span * ratio, ratio,
                                      start, max(low, 1) if low <= high else 1)
                fits = True
            except ValueError:
                fits = False
            if low <= high:
                assert fits == (low <= start <= high), (parent, span, start, low, high)
            else:
                assert not fits
