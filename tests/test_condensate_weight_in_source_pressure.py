"""A start weighs the source's cloud and rain once.

THE BREAKAGE THIS PREVENTS: HRRR's surface pressure holds the weight of its cloud and rain.  WRF's real.exe takes the
vapour alone out of it to get the dry air and then loads all the water, so the cloud weighed twice: 214 Pa too much surface
pressure on average, 519 Pa at most, in HRRR's 1,000 wettest columns of 21 May 2024 12Z f01.  Strict numerics and
physics.mode = "exact" keep WRF's form.
"""
from dataclasses import replace

import numpy as np
import pytest

import test_start_lowest_levels as column
from woof import correct_mode, numerics
from woof.config import RunConfig
from woof.core.grid import make_vertical_coord
from woof.ingest.real import initialize_real
from woof.ingest.source_cloud import CONDENSATE_IN_PRESSURE

WATER = ("QC", "QR", "QI", "QS", "QG")


def _snapshot(rain, holds):
    snapshot = column._snapshot(True)
    fields = {**snapshot.fields, **{name: np.zeros_like(snapshot.fields[name]) for name in WATER}}
    fields["QR"][4:8] = rain
    return replace(snapshot, fields=fields, condensate_in_pressure=holds)


def _weight(rain, holds, *, mode="correct", **options):
    """The start's surface pressure: the weight of its dry air and all of its water."""
    nz = column.ETA.size - 1
    cfg = RunConfig(nx=column.NX, ny=column.NY, nz=nz, dx=3000.0, dy=3000.0, ztop=16000.0, dt=15.0, run_seconds=60.0,
                    hybrid_opt=2, etac=0.2, moist=True, terrain_opt=1, mp_physics=8, **correct_mode.resolve(mode).settings)
    coord = make_vertical_coord(nz, hybrid_opt=2, etac=0.2, eta_levels=column.ETA)
    terrain = np.zeros((column.NY, column.NX))
    state = initialize_real(
        _snapshot(rain, holds), cfg, coord, terrain, source_orography=terrain, p_top=column.SOURCE_TOP_PA, use_sh_qv=True,
        landmask=np.ones((column.NY, column.NX), dtype=np.float32),
        preprocess_backend=column._ReferencePreprocessBackend(), state_backend="cpu", **options).state
    dry = column._host(state.mub2d) + column._host(state.mup)
    layer = -(column._host(coord.dnw)[:, None, None]) * (
        column._host(coord.c1h)[:nz, None, None] * dry + column._host(coord.c2h)[:nz, None, None])
    water = sum(column._host(getattr(state, name)) for name in ("qv", "qc", "qr", "qi", "qs", "qg"))
    return (layer * (1.0 + water)).sum(axis=0), (layer * column._host(state.qr)).sum(axis=0)


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(numerics, "is_strict", lambda *_a, **_k: False)


@pytest.mark.parametrize("options", ({}, {"boundary_only": True}))
def test_the_rain_of_a_source_that_weighs_it_is_weighed_once(fast, options):
    clear, _ = _weight(0.0, True, **options)
    rainy, rain = _weight(0.003, True, **options)
    assert rain.min() > 50.0
    np.testing.assert_allclose(rainy, clear, atol=0.12 * rain.min())


def test_a_source_that_does_not_weigh_its_rain_keeps_its_dry_air(fast):
    clear, _ = _weight(0.0, False)
    rainy, rain = _weight(0.003, False)
    np.testing.assert_allclose(rainy - clear, rain, rtol=0.01)


@pytest.mark.parametrize("strict,mode", ((True, "correct"), (False, "exact")))
def test_wrfs_form_stays_under_strict_numerics_and_exact_physics(monkeypatch, strict, mode):
    monkeypatch.setattr(numerics, "is_strict", lambda *_a, **_k: strict)
    held, _ = _weight(0.003, True, mode=mode)
    plain, _ = _weight(0.003, False, mode=mode)
    np.testing.assert_array_equal(held, plain)


def test_the_table_names_packaged_mappings_that_publish_cloud_and_the_strips_carry_it():
    import inspect
    import json
    from pathlib import Path

    import woof
    from tools import hrrr_single_domain_benchmark as runner

    names = {}
    for path in (Path(woof.__file__).parent / "authorities").glob("*.mapping.json"):
        mapping = json.loads(path.read_text(encoding="utf-8"))
        names[mapping["name"]] = mapping["fields"]
    for name in CONDENSATE_IN_PRESSURE:
        assert "cloud_water_mixing_ratio" in names[name], name
    snapshot = column._snapshot(True)
    assert not runner._detach_mapped_snapshot(snapshot).condensate_in_pressure
    assert runner._detach_mapped_snapshot(replace(snapshot, condensate_in_pressure=True)).condensate_in_pressure
    assert "condensate_in_pressure" in inspect.getsource(runner).split("def _crop_boundary_static")[0].rsplit("def ", 1)[1]
