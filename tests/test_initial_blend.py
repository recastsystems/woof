"""The paired start (woof domain --initial-source / --boundary-cycle) and the blended start hrrr-gfs.

Real geometry throughout: the domains are 600 x 600 km 3 km grids at three kinds of place
(Oklahoma inside HRRR, Nova Scotia across HRRR's east edge, London outside), on HRRR's own declared Lambert window.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from woof.initial_blend import (BlendRefusal, blend_row, blend_weights, check_domain, clamped_grid, edge_factor,
                                 inside_distance_km, lid_factor, smoothstep)
from woof.initial_source import boundary_fetch_request, initial_fetch_request, initial_source_inside

ROW = blend_row("hrrr-gfs")
WIDTH = 5


def lambert_domain(lat, lon, side_km=600.0, dx_m=3000.0):
    from woof.static.lambert import LambertGrid
    n = int(round(side_km * 1000.0 / dx_m))
    return LambertGrid(ref_lat=lat, ref_lon=lon, truelat1=lat, truelat2=lat, stand_lon=lon,
                       dx=dx_m, dy=dx_m, e_we=n + 1, e_sn=n + 1)


def test_the_row_is_the_hex_rule():
    assert ROW["inside"] == "hrrr-native"
    assert (ROW["taper_km"], ROW["margin_km"], ROW["edge_rows"]) == (300, 30, 10)
    assert list(ROW["lid_taper_m"]) == [15000, 20000]
    assert initial_source_inside("hrrr-gfs") == "hrrr-native"
    assert initial_source_inside("hrrr-native") == "hrrr-native"
    assert blend_row("hrrr-native") is None


def test_edge_factor_is_zero_in_the_relaxation_zone_and_rises_over_ten_rows():
    f = edge_factor(60, 60, WIDTH, 10)
    for n in range(WIDTH):
        assert f[n, 30] == 0.0 and f[30, n] == 0.0 and f[59 - n, 30] == 0.0 and f[30, 59 - n] == 0.0
    ramp = f[WIDTH:WIDTH + 10, 30]
    assert np.all(np.diff(ramp) > 0) and 0.0 < ramp[0] < 0.05 and ramp[-1] == 1.0
    assert np.all(f[WIDTH + 9:60 - WIDTH - 9, WIDTH + 9:60 - WIDTH - 9] == 1.0)


def test_a_domain_wholly_inside_hrrr_takes_full_weight_away_from_its_edges():
    grid = lambert_domain(35.5, -97.5)
    w = blend_weights(ROW, grid, spec_bdy_width=WIDTH)
    inner = w.mass[WIDTH + 10:-(WIDTH + 10), WIDTH + 10:-(WIDTH + 10)]
    assert np.all(inner == 1.0)
    assert np.all(w.mass[:WIDTH] == 0.0) and np.all(w.mass[:, -WIDTH:] == 0.0)
    assert w.u.shape == (w.mass.shape[0], w.mass.shape[1] + 1)
    assert w.v.shape == (w.mass.shape[0] + 1, w.mass.shape[1])
    receipt = w.receipt()
    n = w.mass.shape[0]
    assert receipt["cells_full_weight"] == (n - 2 * (WIDTH + 9)) ** 2           # 0 in 5 rows, the ramp over 10
    assert receipt["cells_outside_alone"] == n * n - (n - 2 * WIDTH) ** 2


def test_a_domain_across_hrrrs_edge_tapers_to_the_boundary_source():
    grid = lambert_domain(45.0, -63.5)
    w = blend_weights(ROW, grid, spec_bdy_width=WIDTH)
    lat, lon = grid.latlon_mass()
    d = inside_distance_km(ROW, lat, lon)
    assert np.all(w.mass[d <= 0.0] == 0.0)                       # beyond HRRR less 30 km: GFS alone
    deep = (d > 0) & (edge_factor(*lat.shape, WIDTH, 10) == 1.0)
    expected = smoothstep(np.clip(d[deep] / 300.0, 0, 1))
    assert np.allclose(w.mass[deep], expected)                  # the taper is the smoothstep of the distance in
    assert 0.1 < float(w.mass.mean()) < 0.5
    assert check_domain(ROW, grid, spec_bdy_width=WIDTH) is not None


def test_a_domain_outside_hrrr_is_refused_by_name():
    grid = lambert_domain(51.5, -0.1)
    with pytest.raises(BlendRefusal, match="outside hrrr-native's grid"):
        check_domain(ROW, grid, spec_bdy_width=WIDTH)


def test_the_lid_gives_hrrr_full_weight_below_15_km_and_none_above_20_km():
    z = np.array([0.0, 14999.0, 15000.0, 17500.0, 20000.0, 25000.0])
    f = lid_factor(z, ROW["lid_taper_m"])
    assert f[0] == 1.0 and f[1] == 1.0 and f[2] == 1.0 and f[4] == 0.0 and f[5] == 0.0
    assert math.isclose(f[3], 0.5)


def test_the_inside_source_is_read_at_its_own_place_wherever_it_weighs():
    grid = lambert_domain(45.0, -63.5)
    proxy, moved = clamped_grid(ROW, grid)
    assert moved > 0
    w = blend_weights(ROW, grid, spec_bdy_width=WIDTH)
    lat, lon = grid.latlon_mass()
    plat, plon = proxy.latlon_mass()
    weighed = w.mass > 0
    assert np.array_equal(plat[weighed], np.asarray(lat)[weighed])
    assert np.array_equal(plon[weighed], np.asarray(lon)[weighed])
    # every clamped point lies on HRRR's lattice, inside its 30 km margin
    from woof.source_adapters import source_coverage_window
    window = source_coverage_window("hrrr-native")
    assert not window.outside(plat, plon).any()
    assert proxy.mapfac_m() is not None and type(proxy) is type(grid)


def test_a_named_boundary_run_is_the_run_used():
    table = {"source": "gfs-pressure", "cycle": "2026-12-10T17", "hours": 12,
             "boundary_cycle_offset_hours": -5, "boundary_lead_offset_hours": 5,
             "boundary_cycle_fixed": True, "initial_source": "hrrr-native"}
    request = boundary_fetch_request(table)
    assert (request["cycle"], request["forecast_start_hour"]) == ("2026-12-10T12", 5)
    assert "initial_source" not in request and "boundary_cycle_fixed" not in request
    initial = initial_fetch_request(table)
    assert initial == {"source": "hrrr-native", "cycle": "2026-12-10T17", "hours": 0, "as_posted": False}
    blended = initial_fetch_request({**table, "initial_source": "hrrr-gfs"})
    assert blended["source"] == "hrrr-native"


def test_the_covering_lag_search_does_not_move_a_named_run():
    table = {"source": "gfs-pressure", "cycle": "2026-12-08T06", "hours": 12,
             "boundary_cycle_offset_hours": -6, "boundary_lead_offset_hours": 6}
    assert boundary_fetch_request(table)["cycle"] == "2026-12-08T06"          # the search: 06Z itself reaches
    fixed = boundary_fetch_request({**table, "boundary_cycle_fixed": True})
    assert (fixed["cycle"], fixed["forecast_start_hour"]) == ("2026-12-08T00", 6)


def test_a_named_run_that_does_not_reach_the_end_is_refused_by_name():
    table = {"source": "gfs-pressure", "cycle": "2026-12-10T17", "hours": 384,
             "boundary_cycle_offset_hours": -5, "boundary_lead_offset_hours": 5,
             "boundary_cycle_fixed": True, "initial_source": "hrrr-native"}
    with pytest.raises(ValueError, match="named boundary run 2026-12-10T12Z of gfs-pressure reaches f384"):
        boundary_fetch_request(table)


def test_a_table_with_no_pairing_resolves_as_before():
    table = {"source": "gfs", "cycle": "2026-12-08T06", "hours": 12, "area": "30,-100,40,-90"}
    assert boundary_fetch_request(table) == table
    assert initial_fetch_request(table) is None


def test_gfs_pressure_keeps_its_spacing_from_an_off_grid_start_where_gfs_publishes_it():
    from woof.domain_wizard import _fetch_cadence_h
    assert _fetch_cadence_h("gfs-pressure", 5, 12) == 3      # f005..f017 every 3 h: published hourly to f120
    assert _fetch_cadence_h("gfs-pressure", 0, 12) == 3
    assert _fetch_cadence_h("gfs", 5, 12) == 1               # the legacy GFS route: unchanged


def test_the_domain_door_takes_the_pairing_flags():
    import argparse
    from woof.domain_wizard import register_cli
    top = argparse.ArgumentParser()
    sub = top.add_subparsers(dest="command")
    register_cli(sub)
    args = top.parse_args(["domain", "--point", "35.5,-97.5", "--source", "gfs-pressure", "--cycle", "2026-12-10T17",
                           "--initial-source", "hrrr-gfs", "--boundary-cycle", "2026-12-10T12", "--out", "x.toml"])
    assert (args.initial_source, args.boundary_cycle) == ("hrrr-gfs", "2026-12-10T12")
    from woof.domain_wizard import _paired_fetch_hints, _paired_start
    _paired_start(args)
    assert (args.cycle, args.forecast_start_hour) == ("2026-12-10T12", 5)
    hints = _paired_fetch_hints(args, {"source": "gfs-pressure", "cycle": "2026-12-10T12", "hours": 12,
                                       "forecast_start_hour": 5, "cadence": 3})
    assert hints == {"source": "gfs-pressure", "cycle": "2026-12-10T17", "hours": 12, "cadence": 3,
                     "boundary_cycle_offset_hours": -5, "boundary_lead_offset_hours": 5,
                     "boundary_cycle_fixed": True, "initial_source": "hrrr-gfs"}
    assert boundary_fetch_request(hints)["cycle"] == "2026-12-10T12"


def test_the_domain_door_refuses_a_pairing_it_cannot_read():
    import argparse
    from woof.domain_wizard import _paired_start
    base = dict(cycle="2026-12-10T17", forecast_start_hour=None, source="gfs-pressure")
    with pytest.raises(ValueError, match="give the start with --initial-source"):
        _paired_start(argparse.Namespace(**base, initial_source=None, boundary_cycle="2026-12-10T12"))
    with pytest.raises(ValueError, match="staged"):
        _paired_start(argparse.Namespace(**{**base, "source": "gfs"}, initial_source="hrrr-native",
                                         boundary_cycle="2026-12-10T12"))
    with pytest.raises(ValueError, match="not latest"):
        _paired_start(argparse.Namespace(**{**base, "cycle": "latest"}, initial_source="hrrr-native",
                                         boundary_cycle="2026-12-10T12"))
    with pytest.raises(ValueError, match="at or before the start"):
        _paired_start(argparse.Namespace(**base, initial_source="hrrr-native", boundary_cycle="2026-12-10T18"))
    plain = argparse.Namespace(**base, initial_source=None, boundary_cycle=None)
    _paired_start(plain)
    assert plain._paired is None and plain.cycle == "2026-12-10T17"


def test_flags_switch_and_amounts_blend():
    from woof.initial_blend import _Blender
    grid = lambert_domain(45.0, -63.5)
    w = blend_weights(ROW, grid, spec_bdy_width=WIDTH)
    blender = _Blender(w, None, ROW["lid_taper_m"])
    shape = w.mass.shape
    half = (w.mass > 0.3) & (w.mass < 0.7)
    assert half.any()
    xland = blender.array("met.fields['XLAND']", np.ones(shape, np.float32), np.full(shape, 2.0, np.float32))
    assert set(np.unique(xland[half]).tolist()) <= {1.0, 2.0}             # a flag is never averaged
    nwfa = blender.array("state.nwfa", np.full(shape, 1.0e8, np.float32), np.full(shape, 3.0e8, np.float32))
    assert np.all((nwfa[half] > 1.0e8) & (nwfa[half] < 3.0e8))             # an amount is blended
    assert blender.switched == ["met.fields['XLAND']"] and blender.blended == ["state.nwfa"]


def test_a_plain_initial_source_off_its_grid_is_refused_before_any_download():
    from woof.initial_blend import check_initial_source_domain
    assert check_initial_source_domain("hrrr-native", lambert_domain(35.5, -97.5), spec_bdy_width=WIDTH) is None
    with pytest.raises(BlendRefusal, match="lie off hrrr-native's grid"):
        check_initial_source_domain("hrrr-native", lambert_domain(51.5, -0.1), spec_bdy_width=WIDTH)
    with pytest.raises(BlendRefusal, match="lie off hrrr-native's grid"):
        check_initial_source_domain("hrrr-native", lambert_domain(45.0, -63.5), spec_bdy_width=WIDTH)
    assert check_initial_source_domain("hrrr-gfs", lambert_domain(45.0, -63.5), spec_bdy_width=WIDTH) is not None


def test_a_state_blends_its_arrays_side_by_side_to_the_same_bytes(monkeypatch):
    # Named breakage: blending a 518 x 380 x 49 start into its outside took 29.3 s of a 96.4 s start state on
    # one core (storm-scale member, 2026-12-11, start_blend).  The arrays are now blended several at
    # once; each is still outside + w * (inside - outside) in float64, cast back, so the bytes are the formula's.
    import threading
    from types import SimpleNamespace
    from woof import initial_blend
    from woof.initial_blend import _Blender, blend_state_in_place
    monkeypatch.setattr(initial_blend, "_BLEND_WORKERS", 3)
    grid = lambert_domain(45.0, -63.5)
    w = blend_weights(ROW, grid, spec_bdy_width=WIDTH)
    blender = _Blender(w, None, ROW["lid_taper_m"])
    shape = w.mass.shape
    rng = np.random.default_rng(11)
    names = ("t", "qv", "p")
    outside = SimpleNamespace(**{n: rng.random(shape, dtype=np.float32) * 300 for n in names})
    inside = SimpleNamespace(**{n: rng.random(shape, dtype=np.float32) * 300 for n in names})
    want = {n: (getattr(outside, n).astype(np.float64) + w.mass * (getattr(inside, n).astype(np.float64)
                - getattr(outside, n).astype(np.float64))).astype(np.float32) for n in names}
    together = threading.Barrier(3)
    blend = _Blender.array

    def side_by_side(self, name, out, ins):
        together.wait(timeout=10)      # all three arrays are in flight at once
        return blend(self, name, out, ins)
    monkeypatch.setattr(_Blender, "array", side_by_side)
    blend_state_in_place(blender, "state", outside, inside)
    for n in names:
        assert getattr(outside, n).tobytes() == want[n].tobytes(), n
    assert sorted(blender.blended) == [f"state.{n}" for n in sorted(names)]


def test_arrays_that_share_memory_are_blended_one_after_another(monkeypatch):
    from types import SimpleNamespace
    from woof import initial_blend
    from woof.initial_blend import _Blender, blend_state_in_place
    monkeypatch.setattr(initial_blend, "_BLEND_WORKERS", 3)
    grid = lambert_domain(45.0, -63.5)
    w = blend_weights(ROW, grid, spec_bdy_width=WIDTH)
    shape = w.mass.shape
    shared = np.full(shape, 1.25, np.float32)
    outside = SimpleNamespace(a=shared, b=shared)
    inside = SimpleNamespace(a=np.full(shape, 2.75, np.float32), b=np.full(shape, 3.5, np.float32))
    once = (1.25 + w.mass * (2.75 - 1.25)).astype(np.float32)
    twice = (once.astype(np.float64) + w.mass * (3.5 - once.astype(np.float64))).astype(np.float32)
    blend_state_in_place(_Blender(w, None, ROW["lid_taper_m"]), "state", outside, inside)
    assert shared.tobytes() == twice.tobytes()      # b read what a wrote, as the one-by-one loop does
