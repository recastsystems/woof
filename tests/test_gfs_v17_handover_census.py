# SPDX-License-Identifier: Apache-2.0
"""Every step-start field the forecast's GFS host sets is set by the column hand-over too.

The forecast's host forms the GFS pool's step-start atmosphere in ``GfsV17Host._atmosphere``; the coupled gfs_v17 step
(the derivative doors' forward) forms it in ``woof.core.gfs_state.from_column_state`` and then takes every other
field from the carried pool.  A name the host sets and the hand-over does not, and that is not a slice of a field the
hand-over does set, stays at whatever the carried pool holds.

THE BREAKAGE THIS PREVENTS (2 Dec 2026, the window's forward against the forecast door's own step, 60 km from GFS
2024-05-21 00Z): ``physics_timestep_initial_specific_humidity_at_surface_adjacent_layer`` was such a name.  The
coupled step ran its surface layer, NSST and Noah-MP on a lowest-layer specific humidity of 0 in every column; the
surface moisture flux was 3.1 times the forecast's in the mean, and an open-ocean column ran away within four steps.

Read from the two functions' source text (no CuPy, no card): this is a census of names, the numbers are the
hand-over's own tests."""
from __future__ import annotations

import re
from pathlib import Path

from woof.core import gfs_v17_bind as B

CORE = Path(B.__file__).resolve().parent
#: the column state's species names (keys of the seam's inputs, not GFS pool fields)
SPECIES = {"qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "tke_edmf", "o3mr"}


def _body(path: Path, header: str) -> str:
    text = path.read_text(encoding="utf-8")
    start = text.index(header)
    rest = text[start + len(header):]
    stop = re.search(r"\n(?:    def |def |class )", rest)
    return rest[: stop.start()] if stop else rest


def _names(body: str) -> set:
    return set(re.findall(r'"([A-Za-z0-9_]+)"', body))


def host_sets() -> set:
    return _names(_body(CORE / "gfs_v17_host.py", "    def _atmosphere(")) - SPECIES


def handover_sets() -> set:
    names = _names(_body(CORE / "gfs_state.py", "def from_column_state("))
    # the names the hand-over builds from a prefix in its loops
    names |= {prefix + name for prefix in ("physics_timestep_initial_", "process_split_cumulative_tendency_of_")
              for name in ("air_temperature", "x_wind", "y_wind")}
    return names


def test_the_host_sets_the_lowest_layers_humidity_and_so_does_the_hand_over():
    name = "physics_timestep_initial_specific_humidity_at_surface_adjacent_layer"
    assert name in host_sets()
    assert name in handover_sets()
    assert name not in B._SLICES and name not in B._TRACER_SLICES     # no slice stands in for it


def test_every_field_the_host_sets_at_the_step_start_is_set_by_the_hand_over_or_is_a_slice_of_one():
    made = handover_sets()
    missing = []
    for name in sorted(host_sets()):
        if name in made:
            continue
        base = B._SLICES.get(name) or B._TRACER_SLICES.get(name)
        if base is not None and base[0] in made:
            continue
        missing.append(name)
    assert not missing, ("the forecast's host sets these at every step's start and the column hand-over does not: "
                         + ", ".join(missing))


def test_the_census_reads_real_names():
    host = host_sets()
    assert {"air_pressure", "geopotential", "surface_air_pressure", "lagrangian_tendency_of_air_pressure",
            "tracer_concentration"} <= host
    assert len(host) >= 20
