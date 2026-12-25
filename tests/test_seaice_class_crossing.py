"""Sea ice the prognostic ice model melts below the land surface's threshold turns into open water.

THE BREAKAGE THIS GUARDS: woof.ocean.seaice rewrites XICE every step and changed no surface class. A
sea-ice column on land categories (XLAND 1, ISICE, real.exe's adjust_for_seaice_post at the start) whose
XICE fell below the threshold was classified glacier by Noah-MP (XICE first, then XLAND, then
VEGTYP == ISICE) and ran NOAHMP_GLACIER over the ocean from a sea-ice column's state (SH2O 1, no glacier
snow), while the ice model went on writing the same column's SNOW and SNOWH every step. The glacier's water
balance failed (GlacierBalanceError, code 4) and stopped a global 30 km L127 tempo_edmf forecast at step 428
of 720.

WRF v4.6.1 turns such a point into water before the land surface (phys/module_surface_driver.F:1761-1781)
and never runs the land-ice column on it. The fixtures are real columns from one real 3 km forecast (GFS
start, Noah-MP, prognostic sea ice, the pack made to melt by two sea-ice options; data/seaice_class_crossing/
PROVENANCE.md): the 10 columns of the first ice step that took columns across the threshold (the state the
step found and the state it left), and the 2 glacier columns of that run's failing glacier call about a
hundred steps later, each with two glacier snow layers (17.8 and 20.5 kg m-2) under SNOW 0 written by the ice
model.
"""
from pathlib import Path
from types import SimpleNamespace
import os

import numpy as np
import pytest

FIXTURE = Path(__file__).resolve().parent / "data" / "seaice_class_crossing"
ICE = FIXTURE / "melt_crossing_columns.ice.npz"
GLACIER = FIXTURE / "glacier_gate_columns.npz"


@pytest.fixture
def cp():
    if os.environ.get("GPUWM_NO_LOCAL_GPU"):
        pytest.skip("GPU disabled by test farm")
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("no CUDA card")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA runtime")
    return cp


def _recorded_step(cp):
    """The recorded columns as a one-row grid, through the real ice step."""
    from woof.ocean.seaice import STATE, step
    rec = np.load(ICE)
    m = int(rec["cols"].size)
    fields = {}
    for key in rec.files:
        if not key.startswith("before_") or key in ("before__air", "before__qair"):
            continue
        name = key[len("before_"):]
        value = rec[key]
        shape = (value.shape[0], 1, m) if value.ndim == 2 else (1, m)
        fields[name] = cp.ascontiguousarray(cp.asarray(value).reshape(shape))
    assert set(STATE) <= set(fields)
    fields["grdflx"] = cp.zeros((1, m), cp.float32)   # written since the recording, never read
    land_use = SimpleNamespace(isice=int(rec["isice"]), iswater=int(rec["iswater"]))
    driver = SimpleNamespace(fields=fields, bldt_seconds=float(rec["bldt_seconds"]),
                             noahmp_params=SimpleNamespace(xice_threshold=float(rec["threshold"]),
                                                           land_use=land_use))
    cfg = SimpleNamespace(seaice_ocean_heat_flux=float(rec["seaice_ocean_heat_flux"]),
                          seaice_new_ice_thickness=float(rec["seaice_new_ice_thickness"]),
                          fractional_seaice=int(rec["fractional_seaice"]), sf_surface_physics=4)
    atmosphere = {"temperature": cp.asarray(rec["before__air"]).reshape(1, 1, m),
                  "qv": cp.asarray(rec["before__qair"]).reshape(1, 1, m)}
    step(driver, atmosphere, cfg)
    return rec, {k: cp.asnumpy(v).reshape(v.shape[0], m) if v.ndim == 3 else cp.asnumpy(v).reshape(m)
                 for k, v in fields.items()}


@pytest.mark.gpu
def test_recorded_columns_melted_across_the_threshold_become_open_water(cp):
    from woof.core.noahmp_runtime import classify_noahmp_surface
    rec, f = _recorded_step(cp)
    thr = np.float32(rec["threshold"])
    # The real ice step took every recorded column from sea ice on land categories to below the threshold.
    assert np.all(rec["before_xland"] < 1.5) and np.all(rec["before_xice"] >= thr)
    assert np.all(rec["before_ivgtyp"] == rec["isice"])
    assert np.all(f["xice"] < thr)
    masks = classify_noahmp_surface(f["xland"], f["xice"], f["ivgtyp"], xice_threshold=float(thr),
                                    isice=int(rec["isice"]))
    # Before the fix every column was classified glacier here.
    assert not masks["glacier"].any(), "a melted sea-ice column runs the land-ice column"
    assert masks["open_water"].all()
    # WRF's water point, module_surface_driver.F:1761-1781.
    sst = rec["before_sst"]
    assert np.all(f["xland"] == np.float32(2)) and np.all(f["ivgtyp"] == rec["iswater"])
    assert np.all(f["isltyp"] == 14) and np.all(f["vegfra"] == 0)
    for name in ("snow", "snowc", "snowh"):
        assert np.all(f[name] == 0), name
    assert np.array_equal(f["tmn"], sst)
    for name, value in (("albedo", .08), ("albbck", .08), ("emiss", .98), ("embck", .98)):
        assert np.all(f[name] == np.float32(value)), name
    assert np.array_equal(f["tslb"], np.broadcast_to(sst, f["tslb"].shape))
    assert np.all(f["smois"] == 1) and np.all(f["sh2o"] == 1)
    # The ice model's own state and XICE are what the ice step left in the recorded run.
    from woof.ocean.seaice import STATE
    for name in ("xice", *STATE):
        assert np.array_equal(f[name].view(np.uint32), rec["after_" + name].view(np.uint32)), name


@pytest.mark.gpu
def test_a_column_that_does_not_cross_is_left_alone(cp):
    """The same columns with XICE held well above the threshold: the step writes no class."""
    from woof.ocean.seaice import convert_melt_crossings
    rec = np.load(ICE)
    m = int(rec["cols"].size)
    names = ("xland", "vegfra", "tmn", "snow", "snowc", "snowh", "albedo", "albbck", "emiss", "embck",
             "sst", "tsk")
    f = {n: cp.asarray(rec["before_" + n]).reshape(1, m) for n in names}
    for n in ("ivgtyp", "isltyp"):
        f[n] = cp.asarray(rec["before_" + n]).reshape(1, m)
    for n in ("tslb", "smois", "sh2o"):
        f[n] = cp.ascontiguousarray(cp.asarray(rec["before_" + n]).reshape(-1, 1, m))
    f["xice"] = cp.full((1, m), np.float32(rec["threshold"]), cp.float32)   # at the threshold: still ice
    before = cp.ones((1, m), cp.float32)
    copy = {k: v.copy() for k, v in f.items()}
    driver = SimpleNamespace(fields=f)
    convert_melt_crossings(driver, (float(rec["threshold"]), int(rec["iswater"])), before)
    for k in f:
        assert cp.array_equal(f[k], copy[k]), k


@pytest.mark.gpu
def test_the_recorded_column_run_as_glacier_fails_its_water_balance(cp):
    """Why the class matters: two owners of one column's snow fail the glacier's water balance."""
    from woof.core.noahmp_glacier import GlacierBalanceError
    from woof.core.noahmp_glacier_slab import run_glacier_slab
    rec = np.load(GLACIER)
    m = int(rec["cols"].size)
    fields = {}
    for key in rec.files:
        if not key.startswith("f_"):
            continue
        value = rec[key]
        shape = (value.shape[0], 1, m) if value.ndim == 2 else (1, m)
        fields[key[2:]] = cp.ascontiguousarray(cp.asarray(value).reshape(shape))
    atmosphere = {key[2:]: cp.ascontiguousarray(cp.asarray(rec[key]).reshape(2, 1, m))
                  for key in rec.files if key.startswith("a_")}
    options = {k: int(rec[k]) for k in ("opt_alb", "opt_gla", "opt_stc", "opt_tbot", "opt_tksno")
               if k in rec.files}
    with pytest.raises(GlacierBalanceError, match="code 4"):
        run_glacier_slab(fields, atmosphere, cp.ones((1, m), dtype=cp.bool_),
                         coszen=cp.asarray(rec["coszen"]).reshape(1, m), zsoil=cp.asarray(rec["zsoil"]),
                         dt=float(rec["dt"]), noahmp_snow_age=str(rec["noahmp_snow_age"]), **options)
