"""The stretch of time each running maximum of a member's frame covers, so its maps can name it.

THE BREAKAGE THIS CLOSES (science check, 23 Dec 2026): a map of "2-5 km updraft helicity" was the largest value of
15 minutes, of an hour or of three, by how often the run wrote its output, and nothing on the map said which. The
renderer (rw-wrfbatch ensemble_products) writes "1 h max 2-5 km updraft helicity" from the start named here.
"""
from __future__ import annotations

import json
from datetime import timedelta

#: The fields that hold the largest value since something: rotation, hail, lightning.
ROTATION = ("uh", "uh01", "uh02", "uh03")
FIELDS = (*ROTATION, "hail", "ltg3")

#: The aggregate's attribute: a JSON object, field to time stamp.
ATTRIBUTE = "maxima_since"


def windows(names, valid_time, *, previous, start_time, clock=None, on_the_hour=None):
    """{field: when its window began}, for the ``names`` that are running maxima.

    ``previous`` is the member's frame before this one: the model starts these maxima again after each frame. ``None``
    (a domain's first frame) names nothing, for nothing has passed. ``clock`` is the run's own clock under
    ``gsd_diagnostics = 1`` (:func:`woof.core.gsd_diagnostics.window_clock`): rotation and lightning start again on
    its marks, whenever the frames come. Hail starts again after each frame with it too, and the ensemble keeps it to
    the full hour (batch_product_output ``_hour_hail``): its window begins at ``on_the_hour``, the member's last earlier
    frame on a full hour of the run, the start among them (``None``: there is none, so hail names no time: a nest born
    between two hours). THE BREAKAGE THIS PREVENTS (24 Dec 2026): with 45 min frames the full hour comes every third one,
    and a map of three hours' hail was called "1 h max".
    """
    if previous is None:
        return {}
    marked = previous
    if clock is not None:
        seconds, origin = clock
        elapsed = (valid_time - start_time).total_seconds() - origin
        # A frame on a mark closes the window that ends there.
        marked = start_time + timedelta(seconds=origin + ((elapsed - 1e-3) // seconds) * seconds)
        marked = max(marked, start_time + timedelta(seconds=origin))
    began = {name: on_the_hour if name == "hail" else marked for name in names if name in FIELDS}
    return {name: since for name, since in began.items() if since is not None}


def closed_before(times, names, valid_time):
    """{field: the last of its ``times`` before ``valid_time``}, for a model that says itself when it starts them again."""
    began = {name: max((at for at in (times or {}).get(name, ()) if at < valid_time), default=None)
             for name in names if name in FIELDS}
    return {name: since for name, since in began.items() if since is not None}


def merged(held, more):
    """The windows of a frame's members together: a field whose members differ names none (``None``)."""
    held = dict(held or {})
    for name, since in (more or {}).items():
        held[name] = since if held.get(name, since) == since else None
    return held


def attribute(held, names=None):
    """{ATTRIBUTE: text} for the aggregate's global attributes, empty when no field has one window."""
    named = {name: since for name, since in (held or {}).items() if since and (names is None or name in names)}
    return {ATTRIBUTE: json.dumps(named, sort_keys=True)} if named else {}
