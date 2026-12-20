"""An ensemble member's composite reflectivity is the frame's own, at the start and at every hour (3.0.16).

REFD_MAX is the lowest level's maximum since the last frame: zero before the first step, and at every frame without
nwp_diagnostics. THE BREAKAGE THIS PREVENTS: the collector took it before the frame's own volume. With
nwp_diagnostics = 0 every member's maps and pool held no echo at any hour; and a member stepped in tiles, which hands
it over, held no echo at the start and about half its 35 dBZ cells later, where the same member on the card drew its
composite.
"""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.ensemble import pool as P
from woof.ensemble.batch_products import FieldProducts

pytestmark = [pytest.mark.gpu, requires_gpu]
START = datetime(2026, 10, 2)
SHAPE = (3, 4, 5)


def _renderer():
    from woof import rustwx
    renderer = rustwx.find_renderer()
    if renderer is None:
        pytest.fail("the ensemble reflectivity gate needs the built native ensemble renderer")
    return renderer


def _volume(peak, floor=-35.0):
    volume = np.full(SHAPE, floor, np.float32)
    volume[1, 2, 3], volume[0, 0, 0] = peak, 12.5
    return volume


def _run(tmp_path, frames, *, streamed):
    """One member over ``frames`` of (REFD_MAX, REFL_10CM); returns each frame's pooled reflectivity."""
    import cupy as cp
    from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector
    latitude = np.broadcast_to(np.linspace(35, 35.1, 4, dtype=np.float32)[:, None], SHAPE[1:]).copy()
    longitude = np.broadcast_to(np.linspace(-99, -98.9, 5, dtype=np.float32), SHAPE[1:]).copy()
    collector = HeadlineDiagnosticCollector(tmp_path, members=1, renderer=_renderer(), start_time=START,
        requests=(FieldProducts("refl", "dBZ", (35,)),), available_bytes=1 << 27, render_products=("prob",),
        member_pool=tmp_path / "member-pool")
    for hour, (window, volume) in enumerate(frames):
        planes = {} if window is None else {"REFD_MAX": window}
        if streamed:
            planes = {**planes, **({} if volume is None else {"REFL_10CM": volume})}
            source = dict(state=None, streamed=SimpleNamespace(history_fields=lambda held=planes: held), refl_field=None)
        else:
            held = {name: cp.asarray(value) for name, value in planes.items()}
            source = dict(state=SimpleNamespace(physics=SimpleNamespace(output_fields=lambda held=held: held)),
                          streamed=None, refl_field=None if volume is None else cp.asarray(volume))
        collector(metadata={"XLAT": latitude, "XLONG": longitude}, valid_time=START + timedelta(hours=hour),
                  grid_id=1, episode=0, member_id=0, **source)
    collector.finish_run()
    member = P.MemberPool(tmp_path / "member-pool" / "d01" / "000")
    return [member.read(START.replace(tzinfo=timezone.utc) + timedelta(hours=hour), ["refl"])["refl"]
            for hour in range(len(frames))]


def test_a_tiled_member_and_the_same_member_on_the_card_pool_the_same_reflectivity(tmp_path):
    empty = np.zeros(SHAPE[1:], np.float32)
    window = empty.copy()
    window[2, 3], window[3, 4] = 51.25, 38.0
    volumes = (_volume(47.5), _volume(44.0))
    # On the card the window is not among the fields a member hands over; in tiles it is.
    card = _run(tmp_path / "card", [(None, volumes[0]), (None, volumes[1])], streamed=False)
    tiled = _run(tmp_path / "tiled", [(empty, volumes[0]), (window, volumes[1])], streamed=True)
    for hour, volume in enumerate(volumes):
        np.testing.assert_array_equal(card[hour], volume.max(axis=0))
        np.testing.assert_array_equal(tiled[hour], card[hour])


def test_a_run_without_nwp_diagnostics_keeps_its_echo_and_a_frame_with_no_volume_its_maximum(tmp_path):
    empty = np.zeros(SHAPE[1:], np.float32)
    window = empty + np.float32(38.0)
    start, hour, alone = _run(tmp_path, [(empty, _volume(47.5)), (empty, _volume(40.0)), (window, None)],
                              streamed=False)
    assert start[2, 3] == 47.5 and hour[2, 3] == 40.0
    np.testing.assert_array_equal(alone, window)


def test_pooled_neighbourhood_chances_are_the_direct_reduction(tmp_path):
    import cupy as cp
    import netCDF4
    from woof.ensemble.batch_products import reduce_neighbourhood
    start = START.replace(tzinfo=timezone.utc)
    ny, nx = 40, 50
    latitude = 35.0 + np.arange(ny)[:, None] * 0.027 * np.ones((1, nx))
    longitude = -98.0 + np.arange(nx)[None, :] * 0.033 * np.ones((ny, 1))
    refl = np.random.default_rng(16).uniform(0, 41, (3, ny, nx)).astype(np.float32)
    refl[0, 5, 5] = np.nan                               # one member with no value there: the cell is masked
    for member in range(3):
        P.write_member_frames(tmp_path / "pools", {"refl": refl[member:member + 1]}, member_ids=(member,),
                              valid_time="2026-10-02_00:00:00", requests=(SimpleNamespace(field="refl", units="dBZ"),),
                              latitude=latitude, longitude=longitude)
    members = [P.MemberPool(tmp_path / "pools" / f"{member:03d}", identity=f"m{member + 1}") for member in range(3)]
    receipt = P.collect(members, tmp_path / "out", start=start, hours=0, renderer=_renderer(),
                        render_products=("prob",), neighbourhood=(9.0, 18.52))
    assert receipt["neighbourhood"]["radii_km"] == [9.0, 18.52]
    spacing = receipt["neighbourhood"]["grid_spacing_m"]
    assert spacing == pytest.approx(3000.0, rel=0.01)
    request = FieldProducts("refl", "dBZ", (20.0, 35.0, 40.0, 50.0), nmep_km=(9.0, 18.52), grid_spacing_m=spacing)
    want = reduce_neighbourhood(cp.asarray(refl), request, cp)["refl:nmep"].get()
    (product,) = (tmp_path / "out" / "d01" / "ensemble" / "products").glob("ensemble_*.nc")
    with netCDF4.Dataset(product) as data:
        data.set_auto_mask(False)
        np.testing.assert_array_equal(np.asarray(data["refl_nmep"][:]), want)
        assert np.isnan(data["refl_nmep"][0, 0, 5, 5]) and np.nanmax(data["refl_nmep"][1, 1]) == 1.0
    drawn = {path.parent.parent.name for path in (tmp_path / "out" / "maps").rglob("*.png")}
    assert {"ens_nmep_refl_ge_35_r9km", "ens_nmep_refl_ge_35_r18.52km"} <= drawn
