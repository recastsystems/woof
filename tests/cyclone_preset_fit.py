"""Whether a source's declared window can hold the cyclone preset's root.

Shared by the cyclone door tests that walk every source.  A regional source
smaller than the 200x160 root at 12 km (ICON-D2 covers about 1,200 by
1,500 km) cannot carry it anywhere: the door refuses it by name at every
centre and lists the sources that can, so no configuration is emitted for
the other checks to read.  Both walks decide that from the row's own
window, never from a source name.
"""
from __future__ import annotations

import math

from woof import cyclone_setup as tc
from woof.source_adapters import get_source_adapter
from woof.source_coverage import window_centre

KM_PER_DEGREE = 111.2


def center(source):
    """The middle of the source's declared window, or the global test point."""
    window = get_source_adapter(source).coverage_window
    return window_centre(window) if window is not None else (18., -65.)


def holds_the_preset_root(source):
    """Whether the source's declared window is as large as the preset root."""
    window = get_source_adapter(source).coverage_window
    if window is None:
        return True
    south, west, north, east = window.envelope()
    across = ((east - west) * KM_PER_DEGREE
              * math.cos(math.radians(0.5 * (south + north))))
    along = (north - south) * KM_PER_DEGREE
    return (across >= tc.ROOT_DIMS[0] * tc.ROOT_DX_M / 1000.
            and along >= tc.ROOT_DIMS[1] * tc.ROOT_DX_M / 1000.)


#: The cycle every cyclone door walk authors on unless a source cannot
#: serve it.
WALK_CYCLE = "2026090900"


def cycle_for(source, default=WALK_CYCLE):
    """A cycle the source can serve: ``default``, or one inside its archive.

    A historical archive row (woof.cf_archive_fetch) declares the first
    and last analysis it holds; a walk that authored every source on one
    recent cycle met that row's own, correct coverage refusal and read it
    as a failure of the door.  Decided from the row's declared coverage,
    never from a source name.
    """
    from datetime import datetime

    from woof import cf_archive_fetch, fetch_routes

    try:
        metadata = cf_archive_fetch.row(source)
    except KeyError:
        # A table route with dated publication eras (the GEFS v11 archives end
        # in 2020) refuses the walk cycle by name; ask it about a cycle it
        # publishes, at the walk cycle's hour.
        route = fetch_routes.table_route(source)
        if route is None or not route.publication_eras:
            return default
        wanted = datetime.strptime(default, "%Y%m%d%H")
        try:
            fetch_routes.publication_era(route, wanted)
            return default
        except ValueError:
            pass
        from route_fixture_windows import route_cycle
        return route_cycle(source, wanted.hour).strftime("%Y%m%d%H")
    first = datetime.fromisoformat(metadata["coverage_start"])
    last = datetime.fromisoformat(metadata["coverage_end"])
    wanted = datetime.strptime(default, "%Y%m%d%H")
    if first <= wanted <= last:
        return default
    # The same month, day and hour in the last full year the archive holds.
    return wanted.replace(year=last.year - 1).strftime("%Y%m%d%H")


def source_licence(source):
    """Explicitly accept only the swept row's licence for configuration checks."""
    from woof.earth2_licensing import licence_scope, model_row
    adapter = get_source_adapter(source)
    found = model_row(adapter.source_id) if adapter.acquisition_owner else None
    return licence_scope([found[1]["weights"]["licence"]] if found else [])
