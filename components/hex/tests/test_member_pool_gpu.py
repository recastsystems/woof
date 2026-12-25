"""A hex member's pooled hours through woof's own member diagnostics, on a card.

tests/test_member_pool.py answers the diagnostics with a stand-in; here they are woof's, on three synthetic hours of one
member: the fields a pooled map needs are there, the rain windows are counted, and the ground outside the core is blank.
THE BREAKAGE THIS PREVENTS: a field the collector makes only when asked (gust), or refuses where a hex frame has no value
(the rain counters off the mesh), missing from every hex pool and so from every map of a mixed ensemble."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

cupy = pytest.importorskip("cupy")
pytest.importorskip("woof.ensemble.pool", reason="a member pool needs woof 3.0.15 or later")

from woof.hex import ensemble_products, member_pool as mp

pytestmark = pytest.mark.gpu


def test_three_hours_of_a_hex_member_hold_every_field_a_pooled_map_reads(tmp_path, monkeypatch):
    from woof.ensemble.pool import MemberPool

    doc = {"cycle": "2026-05-06T18", "regional": {"domain": {"lat": 36.0, "lon": -97.0, "widthKm": 150,
                                                             "heightKm": 120}, "dxKm": 3}}
    lattice = mp.lattice_from_roster(doc)
    ny, nx = lattice.shape
    inside = mp.core_mask(lattice.latitude, lattice.longitude, (36.0, -97.0), 60.0)
    off_mesh = ~mp.core_mask(lattice.latitude, lattice.longitude, (36.0, -97.0), 80.0)

    def frame(hour):
        def plane(value):
            values = np.full((ny, nx), value, np.float32)
            values[off_mesh] = np.nan           # a converted hex frame has no value off its mesh
            return values
        levels = np.arange(4, dtype=np.float32)[:, None, None]
        fields = {"U10": plane(3.0), "V10": plane(4.0), "T2": plane(295.0), "Q2": plane(0.012), "PSFC": plane(98000.0),
                  "RAINNC": plane(5.0 + [0.0, 2.0, 12.0][hour]), "REFL_10CM": np.stack([plane(v) for v in (20, 45, 30)]),
                  "UP_HELI_MAX": plane(80.0), "UP_HELI_MAX03": plane(30.0),
                  "U": np.full((3, ny, nx + 1), 12.0, np.float32), "V": np.full((3, ny + 1, nx), 5.0, np.float32),
                  "PH": np.zeros((4, ny, nx), np.float32), "HGT": plane(0.0),
                  "PHB": np.broadcast_to(levels * 500.0 * 9.80665, (4, ny, nx)).astype(np.float32),
                  # a mixed layer of 1 km as warm as the air at 2 m, 10 K warmer air above it, no heat from the ground
                  "T": np.broadcast_to(np.float32([-3.3, -3.3, 6.7])[:, None, None], (3, ny, nx)).copy(),
                  "QVAPOR": np.full((3, ny, nx), 0.012, np.float32), "UST": plane(0.5), "HFX": plane(0.0),
                  "QFX": plane(0.0)}
        return fields, lattice.latitude, lattice.longitude
    hours = iter(range(3))
    from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector
    monkeypatch.setattr(ensemble_products, "read_frame", lambda path, extra=(), skip=(): frame(next(hours)))
    plan = {"run": str(tmp_path), "cycle": doc["cycle"]}
    member = mp.MemberHours(plan, {"id": "m5", "index": 4}, lattice, inside, HeadlineDiagnosticCollector, cupy)
    for hour in (18, 19, 20):
        member.submit(f"2026-05-06_{hour}:00:00", tmp_path / "frame")
    member.close()
    pool = MemberPool(tmp_path / "members" / "m5" / "pool")
    times = sorted(pool.frames)
    assert [when.hour for when in times] == [18, 19, 20] and pool.index["member_index"] == 4
    last = pool.frames[times[2]]["fields"]
    assert {"refl", "rain_total", "qpf_1h", "wind10", "gust", "temperature2", "dewpoint2", "uh"} <= set(last)
    assert "qpf_1h" not in pool.frames[times[0]]["fields"]
    got = pool.read(times[2], sorted(last))
    middle = (ny // 2, nx // 2)
    assert got["wind10"][middle] == 5.0 and got["refl"][middle] == 45.0 and got["uh"][middle] == 80.0
    # 12 mm since the roster's cycle (the member held 5 mm before it), 10 of them in the last hour.
    assert got["rain_total"][middle] == 12.0 and got["qpf_1h"][middle] == 10.0
    # The 10 m wind and 7.71 times the surface layer's turbulent wind, which without heat is the friction velocity, 0.5.
    assert got["gust"][middle] == pytest.approx(5.0 + 7.71 * 0.5, abs=1e-4)
    for name, values in got.items():
        assert np.isnan(values[~inside]).all(), name            # blank outside the 3 km core, rain included
        assert np.isfinite(values[inside]).all(), name
    assert all(when.tzinfo == dt.timezone.utc for when in times)
