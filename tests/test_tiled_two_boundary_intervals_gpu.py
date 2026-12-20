"""A ``[tiles]`` run is its resident twin word for word ACROSS boundary intervals.

The finding this pins (15 Dec 2026, an early 3.0.16 tree): on a 3 km HRRR
case a tiled forecast matched its resident twin through the first hourly
boundary interval and then differed in 221 of 299 history variables from the
first frame of the second interval on.  Every streamed gate before this file
ran inside ONE forcing interval (``tilestream/test_join.py`` and
``tests/test_streaming_clock_bind.py`` force over 21,600 s and step a few
minutes), so nothing a tile does only when the forcing moves to its next
interval had a test: the reload of each buffer's packed slot from its own
windowed tables, the interval search over the domain's times, the hold of
the hydrometeor ring on the new interval, the seam reset of the bound clock.

Here the forcing is four states three intervals apart (three steps each) and
both arms step past two seams on the production clock, with HRRR's wide
boundary (``spec_bdy_width`` 10, ``relax_zone`` 9).  Two tilings: buffers
that change tiles every sweep, and one buffer per tile, which reloads its slot
only when the interval changes.  ``test_second_interval_reaches_the_answer``
is the tripwire: a second interval scaled by one part in a million must move
the resident answer, or the forcing never reached the compared state and the
positives here would pass for the wrong reason.
"""

from __future__ import annotations

from dataclasses import replace
import warnings

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from conftest import requires_gpu
from woof.core import streaming
from woof.ingest.lateral_bc import bind_lateral_boundary_clock
from tilestream import physics_inventory as physinv
from tilestream import test_join as join

pytestmark = requires_gpu

NZ = 33
#: (nx, ny, tile): 3 x 2 tiles of 32 x 32 that divide the domain, and 3 x 2
#: tiles of 48 x 48 over 128 x 96, whose last column is RAGGED (32 wide), so
#: its compute window slides inward over its neighbour's interior, as the
#: 98-wide plan over a 292-wide HRRR domain does (98 + 98 + 96).
GEOMETRIES = {"dividing": (96, 64, 32), "ragged": (128, 96, 48)}
NTILES = 6
#: Three intervals of three steps each, eight steps: two seams are crossed
#: and two steps of the third interval follow the second.
INTERVALS = 3
INTERVAL_STEPS = 3
NSTEPS = 8
#: HRRR's specified boundary: a 10-row table, the zone relaxed over 9 rows.
WIDE = dict(spec_bdy_width=10, spec_zone=1, relax_zone=9)


def _cfg(rung, geometry="dividing"):
    nx, ny, _tile = GEOMETRIES[geometry]
    return join.join_cfg(nx, ny, nz=NZ, rung=rung, **WIDE)


def _interval_seconds(cfg):
    return float(INTERVAL_STEPS) * float(cfg.dt)


def _boundaries(cfg):
    """INTERVALS + 1 coupled states, INTERVAL_STEPS steps apart: intervals
    whose tendencies differ, so each seam changes what the edge is forced to."""
    from woof.ingest.lateral_bc import build_state_lateral_boundaries

    states = [join.build_domain(cfg, seed=join.SEED + k, warmup=0)[0]
              for k in range(INTERVALS + 1)]
    span = _interval_seconds(cfg)
    bnd = build_state_lateral_boundaries(
        states, [k * span for k in range(INTERVALS + 1)],
        spec_bdy_width=int(cfg.spec_bdy_width),
        spec_zone=int(cfg.spec_zone), relax_zone=int(cfg.relax_zone))
    del states
    cp.get_default_memory_pool().free_all_blocks()
    assert len(bnd.intervals) == INTERVALS
    return bnd


def _clock(cfg):
    return join.bound_lbc_clock(cfg, nsteps=NSTEPS,
                                lbc_interval_seconds=_interval_seconds(cfg))


def _resident(cfg, bnd):
    from woof.core.dycore import step as dycore_step

    state, _ = join.build_domain(cfg, seed=join.SEED, boundaries=bnd, warmup=0)
    clock = _clock(cfg)
    bind_lateral_boundary_clock(state, clock)
    join._drive(dycore_step, state, cfg, clock, NSTEPS)
    cp.cuda.runtime.deviceSynchronize()
    assert clock.elapsed_seconds > 2 * _interval_seconds(cfg) - 1e-9
    out = {name: join._as_numpy(arr) for name, arr in
           physinv.carrier_inventory(state, None).items()}
    bad = sum(int(np.count_nonzero(~np.isfinite(v))) for v in out.values()
              if v.dtype.kind == "f")
    assert bad == 0, f"the resident reference has {bad} non-finite cells"
    return out


def _streamed(cfg, bnd, nbuffers, tile):
    state, _ = join.build_domain(cfg, seed=join.SEED, boundaries=bnd, warmup=0)
    clock = _clock(cfg)
    bind_lateral_boundary_clock(state, clock)
    options = streaming.StreamingOptions(
        mode="on", tile_nx=tile, tile_ny=tile, nbuffers=nbuffers, halo=None,
        store="host")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        stepper = streaming.make_stepper(
            state, cfg, options,
            build=streaming.standalone_domain_builder(grid_id=int(cfg.grid_id)))
    assert streaming.is_streaming(stepper)
    join._drive(stepper, state, cfg, clock, NSTEPS)
    cp.cuda.runtime.deviceSynchronize()
    return stepper


@pytest.mark.parametrize("geometry", sorted(GEOMETRIES))
@pytest.mark.parametrize("nbuffers", [2, NTILES], ids=["buffers-change-tiles", "one-buffer-per-tile"])
@pytest.mark.parametrize("rung", ["dry", "mp10"])
def test_tiled_matches_resident_across_two_boundary_intervals(rung, nbuffers, geometry):
    cfg = _cfg(rung, geometry)
    bnd = _boundaries(cfg)
    expected = _resident(cfg, bnd)
    stepper = _streamed(cfg, bnd, nbuffers, GEOMETRIES[geometry][2])
    result = join.compare(expected, dict(stepper.store))
    assert result["nonfinite"] == 0
    assert result["bitexact"], (
        f"{rung}, {geometry}, {nbuffers} buffers for {NTILES} tiles: the tiled run left its "
        f"resident twin across the boundary seams on {result['ndiff']} of "
        f"{result['ntotal']} carriers (max |d| {result['max_abs']:.6g}, first "
        f"{result['differing']})")


def test_second_interval_reaches_the_answer():
    """The tripwire: the second interval's tables scaled by 1 + 1e-6 must move
    the resident answer, so the positives above compare a state the second
    interval's forcing actually reached."""
    cfg = _cfg("dry")
    bnd = _boundaries(cfg)
    first, second, *rest = bnd.intervals
    scaled = {}
    for name, field in second.fields.items():
        sides = {side: replace(getattr(field, side),
                               value=getattr(field, side).value * (1.0 + 1e-6))
                 for side in ("west", "east", "south", "north")}
        scaled[name] = replace(field, **sides)
    moved = replace(bnd, intervals=(first, replace(second, fields=scaled), *rest))
    result = join.compare(_resident(cfg, bnd), _resident(cfg, moved))
    assert not result["bitexact"], (
        "scaling the second interval changed nothing: its forcing never "
        "reached the compared state, so the positives above are void")
