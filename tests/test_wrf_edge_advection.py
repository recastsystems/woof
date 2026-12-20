"""Tangential transport of WRF forcing between supplied records."""
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("command", ["run", "go", "worker"])
def test_edge_advection_is_explicit(command):
    if command == "worker":
        from woof.wrfinput_forecast import build_parser
        flags = []
    else:
        from woof.cli import build_parser
        flags = [command]
    p = build_parser()
    flags += ["--wrfinput", "inputs", "--outdir", "out"]
    assert p.parse_args(flags).edge_advect_minutes is None
    assert p.parse_args(flags + ["--edge-advect-minutes", "5"]).edge_advect_minutes == 5
    with pytest.raises(SystemExit):
        p.parse_args(flags + ["--edge-advect-minutes", "0"])


def test_refined_clock_requires_whole_subintervals():
    from woof.wrfinput_door import edge_advection_step
    origin = datetime(2026, 1, 1)
    coverage = SimpleNamespace(times=(origin, origin + timedelta(hours=1)),
                               end=origin + timedelta(hours=2),
                               forcing_interval_seconds=3600)
    assert edge_advection_step(coverage, 15) == 900
    for value in (7, 60, 0, -1, True, 1.5):
        with pytest.raises(ValueError, match="--edge-advect-minutes"):
            edge_advection_step(coverage, value)
    coverage.times = (origin + timedelta(minutes=20), coverage.times[1])
    with pytest.raises(ValueError, match="--edge-advect-minutes"):
        edge_advection_step(coverage, 15)


def forcing():
    from woof.ingest.lateral_bc import (
        BoundaryInterval, FieldBoundary, LateralBoundaries, SideBoundary)
    from woof.ingest.wrfinput import _boundary_strip
    n, w = 32, 3
    yy, xx = np.indices((n, n))
    # Physical wind times map factor gives ±1 m/s in grid coordinates.
    # Coupling divides by map factor, so the tables contain ±mass/map².
    raw = dict(C1H=np.ones(1), C2H=np.zeros(1),
               MUB=80000. + 100 * xx + 50 * yy,
               MAPFAC_U=np.full((n, n+1), 2.),
               MAPFAC_V=np.full((n+1, n), .5))
    fields = {k: {} for k in ("qv", "theta", "u", "v", "mu", "phi")}
    for side in ("west", "east", "south", "north"):
        def strip(v):
            return _boundary_strip(v[None], side, w)
        def series(start, end):
            return SideBoundary(start, (end - start)/3600.)
        def sample(t):
            mu = np.full((n, n), 300.*t)
            m = raw["MUB"] + mu
            u = np.pad(m, ((0, 0), (1, 1)), mode="edge")
            v = np.pad(m, ((1, 1), (0, 0)), mode="edge")
            pulse = (xx == 12+4*t) | (yy == 18-4*t)
            return dict(qv=strip(.01*m*pulse), theta=strip(m*(1 + pulse)),
                        u=strip(.125*(u[:, 1:]+u[:, :-1])),
                        v=strip(-2.*(v[1:]+v[:-1])),
                        mu=strip(mu), phi=strip(m*3))
        start, end = sample(0), sample(1)
        for k, f in fields.items():
            f[side] = series(start[k], end[k])
    iv = BoundaryInterval(0., 3600., {k: FieldBoundary(**v) for k, v in fields.items()})
    return LateralBoundaries((iv,), w, 1, 2), raw


@pytest.mark.gpu
def test_motion_in_grid_coordinates_and_coupled_endpoints():
    from woof.ingest.wrfinput import advect_wrf_boundaries, _boundary_strip
    from conftest import HAS_GPU
    if not HAS_GPU:
        pytest.skip("requires CUDA")
    source, raw = forcing()
    dense = advect_wrf_boundaries(source, raw, dx=900., dy=900., seconds=900)
    assert [i.start_seconds for i in dense.intervals] == [0, 900, 1800, 2700]
    assert dense.intervals[-1].end_seconds == 3600
    for side in ("west", "east", "south", "north"):
        def field(iv, k):
            return getattr(iv.fields[k], side)
        for k in source.intervals[0].fields:
            original = field(source.intervals[0], k)
            first, last = (field(dense.intervals[i], k) for i in (0, -1))
            np.testing.assert_array_equal(first.value, original.value)
            np.testing.assert_allclose(last.value + 900*last.tendency,
                                       original.value + 3600*original.tendency, atol=1e-9)
            for a, b in zip(dense.intervals, dense.intervals[1:]):
                np.testing.assert_allclose(field(a, k).value + 900*field(a, k).tendency,
                                           field(b, k).value, atol=1e-9)
        for step, iv in enumerate(dense.intervals):
            mass = _boundary_strip(raw["MUB"][None]+75*step, side, 3)
            for k, base, height in (("qv", 0., .01), ("theta", 1., 1.)):
                part = field(iv, k).value/mass
                along = part[0, :, 0] if side in ("west", "east") else part[0, 0]
                target = np.full(32, base)
                target[18-step if side in ("west", "east") else 12+step] += height
                np.testing.assert_allclose(along, target, atol=1e-12)
            np.testing.assert_allclose(field(iv, "phi").value, 3*mass)


def test_nonlinear_conversion_cannot_be_silently_split():
    from dataclasses import replace
    from woof.ingest.lateral_bc import RationalTimeLaw
    from woof.ingest.wrfinput import advect_wrf_boundaries
    source, raw = forcing()
    iv = source.intervals[0]
    theta = iv.fields["theta"]
    zeros = np.zeros_like(theta.east.value)
    theta = replace(theta, east=replace(
        theta.east, time_law=RationalTimeLaw(zeros, zeros)))
    iv = replace(iv, fields={**iv.fields, "theta": theta})
    with pytest.raises(ValueError, match="nonlinear"):
        advect_wrf_boundaries(replace(source, intervals=(iv,)), raw,
                              dx=900., dy=900., seconds=900)
