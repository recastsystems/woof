"""A history view of a gfs_v17 seam exports no checkpoint of the GFS physics state; the live seam keeps it.

THE BREAKAGE THIS PREVENTS (gfs_v17, 1 Dec 2026): the selective and resident history views are shallow copies of the
seam, so their export_state also copied the whole GFS host pool to the CPU for a restart payload no history reads, every
frame, and with the opt-in coupled ocean it refused at the first frame.
"""
from __future__ import annotations

import pytest

from woof.hex.diagnostic_export import diagnostic_export


class _Seam:
    def __init__(self):
        self._gfs_host = object()
        self._cp = None
        self.host_exports = 0

    def _restart_manifest(self):
        return {"fields/t2": 1, "diag/olr": 2, "fields/u": 3}

    def export_state(self):
        arrays = dict(self._restart_manifest())
        scalars = {}
        if self._gfs_host is not None:
            scalars["gfs_v17_host"] = "pool"
        return {"arrays": arrays, "scalars": scalars}


@pytest.mark.parametrize("kind", [{"selective": True}, {"resident": True}])
def test_history_views_skip_the_gfs_host_checkpoint_and_leave_the_seam(kind):
    seam = _Seam()
    host = seam._gfs_host
    exported, inventory = diagnostic_export(seam, ("t2", "olr"), **kind)
    assert exported["scalars"] == {} and set(exported["arrays"]) == {"fields/t2", "diag/olr"}
    assert set(inventory) == {"fields/t2", "diag/olr", "fields/u"}
    assert seam._gfs_host is host


def test_the_complete_export_keeps_the_gfs_host(monkeypatch):
    monkeypatch.setenv("WOOF_HEX_SELECTIVE_DIAGNOSTICS", "0")
    exported, _ = diagnostic_export(_Seam(), ("t2",))
    assert exported["scalars"] == {"gfs_v17_host": "pool"}
