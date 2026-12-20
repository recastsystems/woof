"""A composition source and an ensemble donor on model levels keep their
lowest levels (3.0.16).

The start keeps a model-level source's lowest levels since
tests/test_start_lowest_levels.py's fix.  Two more call sites assembled their
columns with real.exe's rule for isobaric input, which drops every source
level within 500 Pa of the surface (HRRR's levels 1 and 2):

* woof.chem_boundary_remap, the chemistry start and lateral boundary: the
  second smoke level never reached the model;
* woof.ensemble.physical_recenter, which aligns a donor member onto the base's
  pressure levels: a native HRRR donor's two lowest levels were replaced by a
  line from its 2 m value.

The columns below have HRRR's geometry: levels 120, 450 and 900 Pa above the
ground.
"""
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from woof import correct_mode
from woof.config import RunConfig

ABOVE_GROUND_PA = np.array([120.0, 450.0, 900.0, 5000.0, 15000.0, 30000.0,
                            50000.0], np.float32)
SMOKE = np.array([20.0, 60.0, 20.0, 10.0, 5.0, 1.0, 0.0], np.float32)   # ug/kg


def _cfg(mode):
    return RunConfig(nx=12, ny=10, nz=6, dx=3000.0, dy=3000.0, ztop=12000.0,
                     dt=15.0, run_seconds=60.0, moist=True, mp_physics=28,
                     **correct_mode.resolve(mode).settings)


# --------------------------------------------------------------- chemistry

def _smoke(mode, *, terrain_following=True):
    from woof.chem_boundary_remap import (
        SourceFrames, TargetGrid, boundary_fields_for_grid)
    from woof.chem_table import load_sets
    from woof.ingest.cpu_backend import CpuPreprocessBackend
    from woof.ingest.hrrr import hrrr_source_grid
    from test_chem_hrrr_smoke_boundary import ROW, _hrrr_projection
    try:
        backend = CpuPreprocessBackend()
        backend.weighted_combination
    except Exception as error:   # pragma: no cover - a box without the bridge
        pytest.skip(f"CPU preprocessing bridge not loadable: {error}")
    nx, ny, nlev = 6, 5, ABOVE_GROUND_PA.size
    psfc = np.full((ny, nx), 100000.0, np.float32)
    if terrain_following:
        psfc -= 300.0 * np.arange(ny, dtype=np.float32)[:, None]
    pres = psfc[None] - ABOVE_GROUND_PA[:, None, None]
    tmp = np.full((nlev, ny, nx), 280.0, np.float32)
    density = pres / (np.float32(287.04) * tmp)
    massden = (SMOKE[:, None, None] * 1e-9 * density).astype(np.float32)

    def fld(values, levels):
        return SimpleNamespace(
            values=values, levels=levels, latitude=np.arange(ny, dtype=float),
            longitude=np.arange(nx, dtype=float), coordinate_values=(),
            projection=_hrrr_projection(nx, ny))
    when = datetime(2025, 12, 10, 14, tzinfo=timezone.utc)
    levels = tuple(float(k) for k in range(1, nlev + 1))
    frames = SourceFrames("hrrr-native-smoke", {when: {
        "MASSDEN": fld(massden, levels), "PRES": fld(pres.astype(np.float32), levels),
        "TMP": fld(tmp, levels), "PSFC": fld(psfc[None], (0.0,))}})
    lat, lon = hrrr_source_grid().ij_to_latlon(
        np.array([[2.0, 3.0]]), np.array([[2.0, 2.0]]))     # on source points
    ground = float(psfc[1, 0])
    target = TargetGrid(lat, lon, np.broadcast_to(
        (ground - np.array([110.0, 430.0, 900.0, 5000.0], np.float32))[:, None, None],
        (4, 1, 2)).astype(np.float32).copy())
    # Two points of one row: the target itself is level, and the source is
    # still on model levels.
    table = load_sets(["smoke"], ["rave-3km", "hrrr-native-smoke"])
    out, receipt = boundary_fields_for_grid(
        table, ROW, frames, target, when, backend=backend,
        available=("rave-3km", "hrrr-native-smoke"), cycle=when, cfg=_cfg(mode))
    return out["smoke"][:, 0, 0], receipt["vertical_column_assembly"]


def test_a_model_level_composition_source_keeps_its_lowest_levels():
    smoke, assembly = _smoke("correct")
    # The target's second level sits 20 Pa below the source's second, which
    # holds the 60 ug/kg layer; before, it was read off a 20-to-20 line.
    assert smoke[1] == pytest.approx(57.6, abs=1.0)
    assert smoke[0] == pytest.approx(20.0, abs=0.5)
    assert smoke[2] == pytest.approx(20.0, abs=0.5)
    assert assembly["source_levels"] == "model"
    assert assembly["zap_close_levels_pa"] == 0.0


def test_exact_mode_and_isobaric_composition_sources_keep_real_exes_rule():
    smoke, assembly = _smoke("exact")
    assert smoke[1] == pytest.approx(20.0, abs=0.5)
    assert assembly["zap_close_levels_pa"] == 500.0
    flat, flat_assembly = _smoke("correct", terrain_following=False)
    flat_exact, _ = _smoke("exact", terrain_following=False)
    assert flat_assembly["source_levels"] == "isobaric"
    assert flat.tobytes() == flat_exact.tobytes()


# -------------------------------------------------------- recentered donors

def _donor(model_levels, surface_shift=0.0):
    ny, nx = 3, 4
    psfc = np.full((ny, nx), 100000.0, np.float32)
    if model_levels:
        psfc -= 250.0 * np.arange(nx, dtype=np.float32)[None, :]
    pres = (psfc[None] - ABOVE_GROUND_PA[:, None, None]).astype(np.float32)
    level = np.arange(ABOVE_GROUND_PA.size, dtype=np.float32)
    temperature = np.array([287.0, 287.5, 287.0, 283.0, 275.0, 260.0, 235.0], np.float32)
    nlev = level.size

    def column(values, shape):
        return np.broadcast_to(np.asarray(values, np.float32)[:, None, None],
                               (nlev, *shape)).copy()
    fields = {
        "PRES": pres, "PSFC": psfc.copy(),
        "TT": column(temperature, (ny, nx)),
        "SPFH": column([8e-3, 7.8e-3, 7.5e-3, 5e-3, 2e-3, 5e-4, 1e-4], (ny, nx)),
        "UU": column(6.0 + level, (ny, nx + 1)),
        "VV": column(-3.0 - level, (ny + 1, nx)),
        "GHT": column(8.0 * ABOVE_GROUND_PA / 100.0, (ny, nx)),
        "T2": np.full((ny, nx), 284.0, np.float32),
        "Q2": np.full((ny, nx), 6e-3, np.float32),
        "U10": np.full((ny, nx + 1), 3.0, np.float32),
        "V10": np.full((ny + 1, nx), -1.0, np.float32),
        "SOURCE_OROGRAPHY": np.zeros((ny, nx), np.float32),
    }
    # One column over steep ground: its surface was mapped this far off.
    fields["PSFC"][1, 1] += np.float32(surface_shift)
    return SimpleNamespace(fields=fields, levels_hpa=np.arange(1.0, nlev + 1),
                           source_levels=None)


def _aligned(mode, model_levels, surface_shift=0.0):
    """A donor aligned onto its own pressure levels: every level is already
    there, so the alignment must give it back."""
    from woof.ensemble.native_preparation import NativeEnsemblePreparation
    from woof.ensemble.physical_recenter import (
        PHYSICAL_BOUNDS, _SURFACE, RecenteredPhysicalPreparation)
    from woof.ingest.preprocess_backend import ParallelCpuPreprocessBackend
    try:
        native = NativeEnsemblePreparation(None)
    except Exception as error:   # pragma: no cover - a box without the bridge
        pytest.skip(f"native ensemble preparation bridge not loadable: {error}")
    preparation = object.__new__(RecenteredPhysicalPreparation)
    preparation.native = native
    preparation.backend = ParallelCpuPreprocessBackend(workers=1)
    preparation.specific = True
    preparation.bounds = dict(PHYSICAL_BOUNDS)
    preparation.surface = dict(_SURFACE)
    preparation.physics_mode = mode
    preparation._model_level_donors = {}
    frame = _donor(model_levels, surface_shift)
    return frame.fields, preparation._align(
        frame, frame.fields["PRES"]), preparation


def test_a_model_level_donor_is_aligned_with_its_own_lowest_levels():
    own, aligned, preparation = _aligned("correct", True)
    for name in ("TT", "SPFH", "UU", "VV"):
        np.testing.assert_allclose(aligned[name], own[name], rtol=2e-6,
                                   atol=1e-6, err_msg=name)
    assert list(preparation._model_level_donors) == [None]


def test_exact_mode_and_isobaric_donors_keep_real_exes_rule():
    own, aligned, preparation = _aligned("exact", True)
    # The line from T2 (284 K) at the ground to the third level (287 K).
    assert float((own["TT"][0] - aligned["TT"][0]).min()) > 2.0
    assert preparation._model_level_donors == {}
    _, flat, preparation = _aligned("correct", False)
    _, flat_exact, _ = _aligned("exact", False)
    for name in flat:
        assert flat[name].tobytes() == flat_exact[name].tobytes(), name
    assert preparation._model_level_donors == {}


@pytest.mark.parametrize("above_lowest_pa", [2.0, -30.0])
def test_a_surface_mapped_onto_the_lowest_level_does_not_throw_the_donor(above_lowest_pa):
    """The start's own guard (real.assembled_surface_pressure): the surface
    level is held off the lowest one, so no level is thrown past its
    neighbours."""
    own, aligned, _ = _aligned("correct", True,
                               surface_shift=above_lowest_pa - 120.0)
    for name, slack in (("TT", 0.5), ("UU", 0.5), ("VV", 0.5)):
        assert float(np.abs(aligned[name] - own[name]).max()) < slack, name
