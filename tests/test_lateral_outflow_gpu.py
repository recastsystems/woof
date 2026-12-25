"""The outflow edge of a specified domain on the card (woof/ingest/lateral_outflow.py).

A frame that has cooled at an edge the wind leaves by used to hold a cold strip there: the strip sank,
spread and lifted the outgoing air on the first row the relaxation does not touch (``lbc_outflow =
"forcing"``, WRF's zone).  The default passes the model's own air out.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]

RD, CP, P0 = 287.0, 1004.5, 1.0e5


@pytest.fixture(autouse=True)
def _fast_paths(monkeypatch):
    """The default (fast numerics) boundary path; the suite's process compiles strict kernels."""
    from woof import numerics
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    monkeypatch.setattr(numerics, "peek", lambda: "fast")


def _hydrostatic(state, theta):
    """Geopotential perturbation of a dry column of ``theta`` under the state's own mass."""
    import cupy as cp
    get = lambda name: cp.asnumpy(getattr(state, name)).astype("f8")
    mu = get("mub2d") + get("mup")
    layer = -get("dnw")[:, None, None]*(get("c1h")[:, None, None]*mu + get("c2h")[:, None, None])
    below = np.cumsum(layer[::-1], 0)[::-1]
    p = float(state.p_top) + below - 0.5*layer
    phi = np.zeros((len(layer) + 1, *mu.shape))
    phi[1:] = np.cumsum(layer*RD/P0*theta*(p/P0)**(RD/CP - 1.0), 0)
    phb = get("phb")
    phb = phb if phb.ndim == 3 else phb[:, None, None]
    return phi + phb[:1] - phb


def _case(wind, cooling, *, nx=60, ny=20, nz=30, frame_wind=None):
    """A steady flow whose forcing cools by ``cooling`` K in the lowest 2 km over the first hour
    (``frame_wind(height)``: the frames' own wind profile, where it is not the model's)."""
    import cupy as cp
    from woof.config import RunConfig
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.state import init_at_rest
    from woof.ingest.lateral_bc import attach_lateral_boundaries, build_state_lateral_boundaries

    cfg = RunConfig(nx=nx, ny=ny, nz=nz, dx=3000.0, dy=3000.0, ztop=16000.0, dt=15.0, run_seconds=3600.0,
                    specified=True, spec_bdy_width=5, spec_zone=1, relax_zone=4)
    coord = make_vertical_coord(nz, stretch=1.2)
    base = make_base_state(coord, lambda z: 295.0 + 0.004*z, cfg.p_surf, cfg.ztop)
    states = [init_at_rest(cfg, coord, base) for _ in range(2)]
    zbase = cp.asnumpy(states[0].phb).astype("f8")/9.81
    height = 0.5*(zbase[1:] + zbase[:-1]).reshape(nz, -1)[:, :1, None]
    for index, state in enumerate(states):
        thb = cp.asnumpy(state.thb).astype("f8").reshape(nz, *(state.thb.shape[1:] or (1, 1)))
        shift = -cooling*index*np.clip((2500.0 - height)/1000.0, 0.0, 1.0)*np.ones((nz, ny, nx))
        state.thp[...] = cp.asarray(shift, cp.float32)
        state.php[...] = cp.asarray(_hydrostatic(state, thb + shift), cp.float32)
        state.u[...] = (cp.float32(wind) if frame_wind is None
                        else cp.asarray(frame_wind(height[:, 0, 0]), cp.float32)[:, None, None])
    boundaries = build_state_lateral_boundaries(states, [0.0, 3600.0], spec_bdy_width=5, spec_zone=1, relax_zone=4)
    state = states[0]
    state.u[...] = cp.float32(wind)
    attach_lateral_boundaries(state, boundaries)
    clock = SimpleNamespace(elapsed_seconds=0.0, dt_fp32=np.float32(cfg.dt), dtbc_launch_fp32=np.float32(cfg.dt))
    state._lateral_boundary_device.clock = clock
    return cfg, state, clock, height[:, 0, 0]


def _run(cfg, state, clock, minutes):
    import cupy as cp
    from woof.core.dycore import step
    for n in range(int(minutes*60/cfg.dt)):
        clock.elapsed_seconds = n*cfg.dt
        clock.dtbc_launch_fp32 = np.float32((n + 1)*cfg.dt)
        step(state, cfg)
    return cp.asnumpy(state.w)


def _edge_circulation(w, height):
    """Largest row-mean vertical motion between 0.5 and 2 km over the forced and first free rows, west."""
    rows = w[1:][(height > 500.0) & (height < 2000.0)][:, 6:-6, :8].mean(1)
    return float(np.abs(rows).max())


def test_a_cooling_frame_lifts_no_line_where_the_wind_leaves():
    """Named breakage: the first free row of an outflow edge rose at 17 cm/s beside a held cold strip and
    rained where the source had nothing."""
    cfg, state, clock, height = _case(wind=-10.0, cooling=3.0)
    held = _edge_circulation(_run(replace(cfg, lbc_outflow="forcing"), state, clock, 40), height)
    cfg, state, clock, height = _case(wind=-10.0, cooling=3.0)
    free = _edge_circulation(_run(cfg, state, clock, 40), height)
    print(f"west edge, largest row-mean |w| 0.5-2 km: forcing {100*held:.2f} cm/s, model {100*free:.2f} cm/s")
    assert held > 0.02
    assert free < 0.35*held


def test_inflow_columns_take_the_frames_values():
    """Where the wind enters, the edge is the forcing's: the east side's served tables are the packed ones."""
    import cupy as cp
    from woof.ingest import lateral_bc
    cfg, state, clock, _ = _case(wind=-10.0, cooling=3.0)
    lateral_bc.lateral_outflow.new_step(state)
    clock.elapsed_seconds, clock.dtbc_launch_fp32 = 600.0, np.float32(615.0)
    interval, dtbc, _, _ = lateral_bc._active_device_interval(state, cfg)
    packed = state._lateral_boundary_device.intervals[0]
    assert dtbc == 0.0
    for name in ("theta", "phi", "mu"):
        east, frame = interval.fields[name].east, packed.fields[name].east
        inner = (slice(None), slice(6, -6))
        np.testing.assert_allclose(cp.asnumpy(east.value)[inner],       # one rounding or two
                                   cp.asnumpy(frame.value + cp.float32(615.0)*frame.tendency)[inner], rtol=2e-7)
        np.testing.assert_array_equal(cp.asnumpy(east.tendency)[inner], cp.asnumpy(frame.tendency)[inner])
        west, frame = interval.fields[name].west, packed.fields[name].west
        held = cp.asnumpy(frame.value + cp.float32(615.0)*frame.tendency)[inner]
        assert not np.allclose(cp.asnumpy(west.value)[inner], held, rtol=1e-6)


def test_the_served_column_is_hydrostatic_under_the_frames_lid():
    import cupy as cp
    from woof.ingest import lateral_bc
    cfg, state, clock, _ = _case(wind=-10.0, cooling=3.0)
    clock.elapsed_seconds, clock.dtbc_launch_fp32 = 3000.0, np.float32(3015.0)
    interval, _, _, _ = lateral_bc._active_device_interval(state, cfg)
    packed = state._lateral_boundary_device.intervals[0]
    get = lambda x: cp.asnumpy(x).astype("f8")
    j, d = cfg.ny//2, 1
    mub, phb = get(state.mub2d)[j, d], get(state.phb)
    phb = phb[:, j, d] if phb.ndim == 3 else phb
    c1h, c2h, c1f, c2f, dnw = (get(getattr(state, name)) for name in ("c1h", "c2h", "c1f", "c2f", "dnw"))

    def column(fields, dtbc):
        take = lambda name: (get(getattr(fields[name], "west").value)
                             + dtbc*get(getattr(fields[name], "west").tendency))[:, j, d]
        mu = mub + take("mu")[0]
        return mu, take("theta")/(c1h*mu + c2h) + 300.0, take("phi")/(c1f*mu + c2f) + phb

    mu, theta, phi = column(interval.fields, 0.0)
    mu_frame, theta_frame, phi_frame = column(packed.fields, 3015.0)
    layer = -dnw*(c1h*mu + c2h)
    p = float(state.p_top) + np.cumsum(layer[::-1])[::-1] - 0.5*layer
    rebuilt = phi[0] + np.concatenate([[0.0], np.cumsum(layer*RD/P0*theta*(p/P0)**(RD/CP - 1.0))])
    assert np.abs(rebuilt - phi).max() < 2.0                 # m2/s2, 0.2 m
    assert abs(phi[-1] - phi_frame[-1]) < 1.0                # the lid stays where the frame has it
    assert theta[0] - theta_frame[0] > 2.0                   # the model's air, not the frame's colder one
    assert mu < mu_frame - 20.0                              # and the lighter column that goes with it


def test_a_species_that_joins_the_series_later_is_served():
    """Named breakage: tables cut for the first interval's fields had no row for a species a later one adds."""
    import cupy as cp
    from woof.ingest import lateral_bc
    cfg, state, clock, _ = _case(wind=-10.0, cooling=3.0)
    series = state.lateral_boundaries
    first = series.intervals[0]
    later = lateral_bc.BoundaryInterval(3600.0, 7200.0, {**first.fields, "qc": first.fields["theta"]})
    lateral_bc.attach_lateral_boundaries(state, replace(series, intervals=(first, later)))
    state._lateral_boundary_device.clock = clock
    for elapsed, names in ((600.0, set(first.fields)), (3900.0, {*first.fields, "qc"})):
        clock.elapsed_seconds, clock.dtbc_launch_fp32 = elapsed, np.float32(elapsed % 3600.0 + cfg.dt)
        lateral_bc.lateral_outflow.new_step(state)
        interval, _, _, _ = lateral_bc._active_device_interval(state, cfg)
        assert set(interval.fields) == names
    frame = state._lateral_boundary_device.intervals[1].fields["qc"].east       # the side the wind enters by
    inner = (slice(None), slice(6, -6))         # a corner belongs to the south or north side's rule as well
    held = cp.asnumpy(frame.value + cp.float32(315.0)*frame.tendency)[inner]
    assert np.abs(held).max() > 0.0
    np.testing.assert_allclose(cp.asnumpy(interval.fields["qc"].east.value)[inner], held, rtol=1e-6, atol=0.1)


def _served(state, cfg, clock, seconds=3000.0):
    """The tables served at ``seconds`` and the frames' own values then, both on the host."""
    import cupy as cp
    from woof.ingest import lateral_bc
    clock.elapsed_seconds, clock.dtbc_launch_fp32 = seconds, np.float32(seconds + cfg.dt)
    lateral_bc.lateral_outflow.new_step(state)
    interval, _, _, _ = lateral_bc._active_device_interval(state, cfg)
    packed = state._lateral_boundary_device.intervals[0]
    return (lambda name, side: cp.asnumpy(getattr(interval.fields[name], side).value),
            lambda name, side: cp.asnumpy(getattr(packed.fields[name], side).value
                                          + cp.float32(seconds + cfg.dt)*getattr(packed.fields[name], side).tendency))


def test_ground_that_steps_up_to_the_edge_keeps_the_frames_air():
    """Named breakage: the cold air of a valley, set on the ridge the edge ran along, drained back into the valley
    and came round colder every step: 5 K and a 23 m/s wind in one corner of a run over the Alps."""
    import cupy as cp
    cfg, state, clock, _ = _case(wind=-10.0, cooling=3.0)
    inner = (slice(None), slice(6, -6))
    served, frame = _served(state, cfg, clock)
    assert np.abs(served("theta", "west") - frame("theta", "west"))[inner].max() > 1.0e5      # level ground: 2 K
    state.mub2d[:, :3] -= cp.float32(5000.0)                                                  # about 450 m higher
    served, frame = _served(state, cfg, clock)
    ridge = (slice(None), slice(6, -6), slice(0, 3))
    np.testing.assert_allclose(served("theta", "west")[ridge], frame("theta", "west")[ridge], rtol=2e-7)
    assert np.abs(served("theta", "west") - frame("theta", "west"))[6:-6, :, 3].max() > 0.0


def test_air_the_model_brings_in_is_the_frames():
    """The frame says the wind leaves, the model's own wind enters: what comes in is the forcing's."""
    import cupy as cp
    cfg, state, clock, _ = _case(wind=-10.0, cooling=3.0)
    state.u[...] = cp.float32(5.0)
    served, frame = _served(state, cfg, clock)
    inner = (slice(None), slice(6, -6))
    np.testing.assert_allclose(served("theta", "west")[inner], frame("theta", "west")[inner], rtol=2e-7)


@pytest.mark.parametrize("side", ("west", "east"))
def test_the_lowest_wind_is_spread_over_its_layer_as_the_model_spreads_it(side):
    """Named breakage: frames from pressure levels draw a straight line up from their 10 m wind, and the 10 m
    wind map had a calm border on every side with a faster stripe inside it."""
    import cupy as cp
    from woof.ingest.lateral_outflow import SHAPE_ETA, SHAPE_LIMIT
    line = lambda height: -20.0*np.clip(0.3 + 0.7*height/1500.0, 0.3, 1.0)      # noqa: E731
    cfg, state, clock, height = _case(wind=-10.0, cooling=0.0, frame_wind=line)
    served, frame = _served(state, cfg, clock, 600.0)
    j, d = cfg.ny//2, 1
    wind, held = served("u", side)[:, j, d], frame("u", side)[:, j, d]
    dnw = cp.asnumpy(state.dnw).astype("f8")
    eta = 1.0 + np.cumsum(dnw) - 0.5*dnw
    low, layer = eta > SHAPE_ETA[1], eta > SHAPE_ETA[0]
    assert held[0]/held[low][-1] < 0.6                                          # the frame's line
    assert 0.85 < wind[0]/wind[low][-1] < 1.1                                   # the model's mixed layer
    assert abs(np.sum(-dnw[layer]*(wind - held)[layer])/np.sum(-dnw[layer]*held[layer])) < 0.05
    np.testing.assert_allclose(wind[~layer], held[~layer], rtol=1e-5)
    # However far the model's wind runs where it comes in, the edge's stays within a factor of the frame's.
    if side == "west":
        return
    state.u[:4] *= cp.float32(8.0)
    served, frame = _served(state, cfg, clock, 600.0)
    ratio = served("u", side)[:, j, d]/frame("u", side)[:, j, d]
    assert ratio.max() <= SHAPE_LIMIT*1.0001 and ratio.min() >= 0.9999/SHAPE_LIMIT


def test_the_wind_profile_is_read_beyond_the_edges_own_wind():
    """Named breakage: the factor read the first free row, where the wind is the edge's own come back; on a night with
    ECMWF edges it fed on itself, and the outer cells' 10 m wind ran 1 to 2 m/s over both ECMWF's and HRRR's analysis
    in a stripe along the side (Oklahoma, 16 Dec 2026)."""
    import cupy as cp
    from woof.ingest.lateral_outflow import SHAPE_DEPTH
    line = lambda height: -10.0*np.clip(0.3 + 0.7*height/1500.0, 0.3, 1.0)      # noqa: E731
    cfg, state, clock, height = _case(wind=-2.0, cooling=0.0, frame_wind=line)
    deep = SHAPE_DEPTH*5
    # Near the edge the model's wind is still (the edge's own, fed back); further in it has the frame's profile.
    state.u[:, :, deep - 2:] = cp.asarray(line(height), cp.float32)[:, None, None]
    served, frame = _served(state, cfg, clock, 600.0)
    j = cfg.ny//2
    for d in range(4):
        np.testing.assert_allclose(served("u", "west")[:, j, d], frame("u", "west")[:, j, d], rtol=0.02)


def test_air_on_its_way_out_is_let_out():
    """Named breakage: where the frame's lowest wind left by an edge more slowly than the model's night jet came to it,
    the edge held the air back; it piled into a ridge of surface pressure along the side that turned and slowed the
    night's wind 3 to 15 cells in, to half of both ECMWF's and HRRR's 10 m wind, and the still air cooled (Oklahoma,
    16 Dec 2026, ECMWF edges, north side)."""
    import cupy as cp
    from woof.ingest.lateral_outflow import REACH_ETA
    cfg, state, clock, height = _case(wind=-10.0, cooling=0.0, frame_wind=lambda height: -5.0 + 0.0*height)
    # By day, in a mixed layer, the frame's wind stands.
    mixed = cp.asnumpy(state.thb).astype("f8").reshape(cfg.nz, -1)[:, :1, None]
    state.thp[...] = cp.asarray(np.where(height[:, None, None] < 1000.0, mixed[np.argmax(height >= 1000.0)] - mixed, 0.0)
                                + 0.0*cp.asnumpy(state.thp), cp.float32)
    served, frame = _served(state, cfg, clock, 600.0)
    j = cfg.ny//2
    np.testing.assert_allclose(served("u", "west")[:, j, :4], frame("u", "west")[:, j, :4], rtol=5e-3)
    # At night the lowest 300 m are 8 K colder than the air above.
    state.thp[...] = cp.asarray(np.where(height[:, None, None] < 300.0, -8.0, 0.0)
                                + 0.0*cp.asnumpy(state.thp), cp.float32)
    served, frame = _served(state, cfg, clock, 600.0)
    j = cfg.ny//2
    dnw = cp.asnumpy(state.dnw).astype("f8")
    eta = 1.0 + np.cumsum(dnw) - 0.5*dnw
    low, high = eta > REACH_ETA[1], eta < REACH_ETA[0]
    for d in range(4):
        wind, held = served("u", "west")[:, j, d], frame("u", "west")[:, j, d]
        np.testing.assert_allclose(wind[low]/held[low], 2.0, rtol=0.02)      # the model's 10 m/s, not the frame's 5
        np.testing.assert_allclose(wind[high], held[high], rtol=2e-3)      # the colder air weighs more
    # Where the frame takes more out than the model sends, the frame's wind stands.
    cfg, state, clock, _ = _case(wind=-5.0, cooling=0.0, frame_wind=lambda height: -10.0 + 0.0*height)
    served, frame = _served(state, cfg, clock, 600.0)
    np.testing.assert_allclose(served("u", "west")[:, j, :4], frame("u", "west")[:, j, :4], rtol=1e-5)


def _spun(turned, across=-6.0):
    """Square domain, the model's night wind twice the frames': (u, v) = (-10, ``across``) m/s, leaving by the
    south-west corner at -6; ``turned`` exchanges x and y."""
    import cupy as cp
    n = 24
    cfg, state, clock, height = _case(wind=-10.0, cooling=0.0, nx=n, ny=n, frame_wind=lambda height: -5.0 + 0.0*height)
    state.thp[...] = cp.asarray(np.where(height[:, None, None] < 300.0, -8.0, 0.0) + 0.0*cp.asnumpy(state.thp), cp.float32)
    tables = state._lateral_boundary_device.intervals[0].fields
    along = np.float32(1.0) + cp.arange(n, dtype=cp.float32)*np.float32(0.01)          # not the same on both axes
    state.v[...] = (np.float32(across)*along)[None, None, :]
    for side in ("west", "east", "south", "north"):
        u, v = getattr(tables["u"], side), getattr(tables["v"], side)
        other = getattr(tables["u"], {"west": "south", "east": "north", "south": "west", "north": "east"}[side])
        v.value[...] = np.float32(-0.1*across)*other.value.transpose(0, 2, 1)
        v.tendency[...] = np.float32(-0.1*across)*other.tendency.transpose(0, 2, 1)
    if turned:
        u, v = state.u.copy(), state.v.copy()
        state.u[...], state.v[...] = v.transpose(0, 2, 1), u.transpose(0, 2, 1)
        for x, y in (("west", "south"), ("east", "north")):
            keep = {(q, side): [w.copy() for w in (getattr(tables[q], side).value, getattr(tables[q], side).tendency)]
                    for q in ("u", "v") for side in (x, y)}
            for q, r in (("u", "v"), ("v", "u")):
                for side, from_side in ((x, y), (y, x)):
                    table = getattr(tables[q], side)
                    for out, words in zip((table.value, table.tendency), keep[r, from_side]):
                        out[...] = words.transpose(0, 2, 1)
    return cfg, state, clock


def test_each_wind_leaves_by_the_side_it_crosses_as_far_as_the_corner():
    """Named breakage: the y sides own the corners, so v took the model's outflow as far as the corner row and u, on
    the x sides, stopped one row short of it: the corner face held the frame's wind beside a face with the model's
    (1.7 m/s apart on the four corners of a 3 km Cascades run, for its whole two hours), and a domain with x and y
    exchanged forecast another corner."""
    import cupy as cp
    from woof.ingest import lateral_bc

    def served(turned):
        cfg, state, clock = _spun(turned)
        lateral_bc.lateral_outflow.new_step(state)
        clock.elapsed_seconds, clock.dtbc_launch_fp32 = 600.0, np.float32(615.0)
        fields = lateral_bc._active_device_interval(state, cfg)[0].fields
        return {(q, side, item): cp.asnumpy(getattr(getattr(fields[q], side), item)).astype("f8")
                for q in ("u", "v") for side in ("west", "east", "south", "north") for item in ("value", "tendency")}

    base, turned = served(False), served(True)
    exchange = {"west": "south", "south": "west", "east": "north", "north": "east"}
    for (q, side, item), words in base.items():
        other = turned["v" if q == "u" else "u", exchange[side], item].transpose(0, 2, 1)
        np.testing.assert_allclose(words, other, atol=2e-5*np.abs(words).max(), err_msg=f"{q} {side} {item}")
    # Both tables of a corner hold one wind, and the outflow through the west side reaches its last row.
    width = base["u", "west", "value"].shape[-1]
    for q in ("u", "v"):
        west, south = base[q, "west", "value"], base[q, "south", "value"]
        for d in range(width - 1):
            for s in range(width - 1):
                np.testing.assert_allclose(west[:, s, d], south[:, s, d], rtol=1e-6)
    low = base["u", "west", "value"][0]
    assert abs(low[0, 0]/low[1, 0] - 1.0) < 0.02 and abs(low[0, 0]/low[8, 0] - 1.0) < 0.05


def test_the_square_two_sides_share_has_one_column():
    """Named breakage: with the wind leaving by one side of a corner and entering by the other, the two sides' tables
    held two temperatures, masses and vapours for one column (weights 1, 1, 1 against 0.75, 0.50, 0.25 along the
    diagonal), and the zone read the one or the other by the row it stood in: a domain with x and y exchanged
    forecast another surface pressure there.  The product of the two weights gave one value and a step: a 3 km run
    over Iowa had 40 Pa between two cells where the leaving side's strip met the square."""
    names = ("mu", "theta", "phi", "qv")

    def tables(turned):
        cfg, state, clock = _spun(turned, across=2.0)      # out by the west and the north, in by the east and the south
        served, frame = _served(state, cfg, clock, 600.0)
        have = [q for q in names if q in state._lateral_boundary_device.intervals[0].fields]
        return ({(q, side): served(q, side).astype("f8") for q in have for side in ("west", "east", "south", "north")},
                {(q, side): frame(q, side).astype("f8") for q in have for side in ("west", "east", "south", "north")})

    (base, frame), (turned, _) = tables(False), tables(True)
    width = base["theta", "west"].shape[-1]
    donor = width - 1
    past = np.ones((width, width), bool)                      # the square and the donor rows the relaxation reads beside it
    past[donor, donor] = False
    for q in {q for q, _ in base}:
        for x in ("west", "east"):
            for y in ("south", "north"):
                xs, ys = base[q, x], base[q, y]
                xs = xs[:, ::-1] if y == "north" else xs           # both as (level, from the y side, from the x side)
                ys = ys[:, :, ::-1] if x == "east" else ys
                xs, ys = xs[:, :width, :width], ys[:, :width, :width]
                np.testing.assert_array_equal(xs[:, past], ys[:, past], err_msg=f"{q} {x} {y}")
        for side, other in (("west", "south"), ("east", "north"), ("south", "west"), ("north", "east")):
            words = base[q, side]
            np.testing.assert_allclose(words, turned[q, other].transpose(0, 2, 1), atol=2e-6*np.abs(words).max(),
                                       err_msg=f"{q} {side}")
    # The west lets out, the south lets in: the model's share of the outermost column falls from the west's own to
    # the mean of the two sides' at the corner, a part at each cell; along the south it rises the same way.
    share = lambda q, side: (base[q, side] - frame[q, side])[0]
    west, south = share("mu", "west")[:, 0], share("mu", "south")[0]
    assert abs(west[12]) > 10.0
    west, south = west/west[12], south/west[12]
    assert abs(west[0] - south[0]) < 1e-6 and 0.5 < west[0] < 0.75
    for line in (west[:12], south[:12]):
        assert np.abs(np.diff(line)).max() < 0.2
    assert np.all(np.diff(west[:donor + 1]) > 0.0) and np.all(np.diff(south[:donor + 1]) < 0.0)


def test_a_cold_spot_on_the_first_free_row_does_not_heat_the_edge():
    """Named breakage: a 12 km run from GFS over the Gulf states (27 May 2026 00Z).  GFS had air of 296.5 K on the first
    free row of the north-west corner, 304.6 K on the edge; the forecast had 303.7 K on that row.  The edge took the
    7 K between them on top of its own 304.6 K and stood at 311.8 K, 2 m air 5 C too warm in one row of cells."""
    cfg, state, clock, _ = _case(wind=-10.0, cooling=0.0)
    import cupy as cp
    packed = state._lateral_boundary_device.intervals[0].fields
    mass = lambda d: state.c1h[:, None]*state.mub2d[None, :, d] + state.c2h[:, None]
    donor = cfg.relax_zone
    before, _ = _served(state, cfg, clock)
    held = before("theta", "west")
    packed["theta"].west.value[:, :, donor] -= cp.float32(8.0)*mass(donor)          # the frame's cold spot, on that row alone
    served, frame = _served(state, cfg, clock)
    kelvin = lambda table: table[0, 6:-6, 0]/cp.asnumpy(mass(0))[0, 6:-6] + 300.0
    edge, driving = kelvin(served("theta", "west")), kelvin(frame("theta", "west"))
    own = cp.asnumpy(state.thb.reshape(cfg.nz, -1)[0, 0] + state.thp[0, 6:-6, donor])
    print(f"edge {edge.max():.2f} K, driving data {driving.max():.2f} K, model on the first free row {own.max():.2f} K")
    assert np.all(edge <= np.maximum(driving, own) + 1.02)
    assert np.all(edge >= np.minimum(driving, own) - 1.02)
    assert np.all(edge > driving + 0.9)                       # the model's warmer air still leaves
    # Where the frame changes little between the edge and that row the whole departure is taken, as before.
    packed["theta"].west.value[:, :, donor] += cp.float32(7.5)*mass(donor)
    served, frame = _served(state, cfg, clock)
    np.testing.assert_allclose(kelvin(served("theta", "west")) - kelvin(frame("theta", "west")), 0.5, atol=0.02)
    assert np.abs(kelvin(held) - driving).max() < 0.02        # and none where the two agree


@pytest.mark.parametrize("members", (1, 4))
@pytest.mark.parametrize("mapped", (False, True))
@pytest.mark.parametrize("nonlinear", (False, True))
def test_packed_members_take_the_single_runs_words(members, mapped, nonlinear, monkeypatch):
    import cupy as cp
    from test_ensemble_batch_boundaries_gpu import _setup, _words
    from woof.ensemble.batch_boundaries import (
        MemberBoundaryTables, prepare_dry_boundary_values, prepare_dry_lateral_tendencies)
    from woof.ingest import lateral_bc as scalar

    # The batch relaxes in the held two-call form; the single run's one-pass form rounds differently.
    monkeypatch.setattr(scalar, "fused_relaxation_enabled", lambda: False)
    state, references, cfg, sources, clock = _setup(members, mapped, "specified", nonlinear=nonlinear)
    for member in range(members):               # both signs of outflow on every side
        for name in ("u", "v"):
            getattr(state, name)[member] *= cp.float32(60.0)
            getattr(references[member], name)[...] *= cp.float32(60.0)
    tables = MemberBoundaryTables.from_prepared(sources, cfg, array_module=cp, available_bytes=2**30)
    tendencies = ("ru_t", "rv_t", "rw_t", "rth_t", "rph_t", "rmu_t")
    served = 0
    for stage in range(3):
        for name in tendencies:
            for owner in (state, *references):
                getattr(owner, name).fill(np.float32(0.0))
        prepare_dry_lateral_tendencies(state, cfg, tables, clock, rk_stage=stage)()
        for member, reference in enumerate(references):
            scalar.apply_state_lateral_boundaries(reference, cfg, rk_stage=stage)
            served += reference._lateral_boundary_device.outflow_key is not None
            for name in tendencies:
                _words(cp, state.member_view(name, member), getattr(reference, name))
        for name in ("u", "v", "thp", "php", "mup"):
            for owner in (state, *references):
                getattr(owner, name)[:] += np.float32(0.001*(stage + 1))
    assert served == 3*members
    prepare_dry_boundary_values(state, cfg, tables, clock)()
    for member, reference in enumerate(references):
        scalar.apply_state_boundary_values(reference, cfg)
        for name in ("u", "v", "w", "thp", "php", "mup"):
            _words(cp, state.member_view(name, member), getattr(reference, name))


def test_strict_numerics_and_the_forcing_key_keep_wrfs_zone(monkeypatch):
    from woof import numerics
    from woof.ingest import lateral_bc
    cfg, state, clock, _ = _case(wind=-10.0, cooling=3.0)
    packed = state._lateral_boundary_device.intervals[0]
    interval, dtbc, _, _ = lateral_bc._active_device_interval(state, replace(cfg, lbc_outflow="forcing"))
    assert interval is packed and dtbc == clock.dtbc_launch_fp32
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    interval, dtbc, _, _ = lateral_bc._active_device_interval(state, cfg)
    assert interval is packed and dtbc == clock.dtbc_launch_fp32
