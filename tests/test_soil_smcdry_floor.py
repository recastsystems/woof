"""The SMCDRY floor for sub-physical ERA5 land soil moisture.

The defect this pins: an ERA5 swvl value a hair below zero (GRIB packing,
interpolation undershoot) was admitted by the overshoot band and clipped
to EXACTLY 0.0 on a land point.  Noah's thermal conductivity divides by
SMC (TDFCND: ``xunfroz = sh2o/smc``, the ``ake`` divide,
``powf(smcmax/smc, bexp)``), so ONE such cell was NaN conductivity ->
NaN GRDFLX -> NaN HFX and the run died at step 0 blamed on the PBL
scheme.  The threshold was a hard zero: 1e-12 survived, 0.0 did not.

The fix floors each land layer below the soil category's SMCDRY (air-dry,
SOILPARM.TBL DRYSMC) to that SMCDRY.  WRF v4.6.1 real.exe instead resets
the whole column to the constant 0.005 when the TOP layer is below 0.005
(dyn_em/module_initialize_real.F:3363-3395); the divergence ledger lives
on woof.ingest.soil._floor_land_moisture_at_smcdry.
"""

from __future__ import annotations

import numpy as np
import pytest

from woof.core.noah import (
    SOIL_COLS, load_tables, pack_params, sh2o_init)
from woof.ingest.soil import (
    ERA5_LAYER_MIDPOINTS_M, NOAH_LAYER_MIDPOINTS_M, _interp_nodes)
from woof.ingest.soil import (
    preprocess_noah_soil as _preprocess_noah_soil)


# These fixtures hand the soil router the raw SST/SKINTEMP pair on purpose:
# what they pin is WRF's OWN per-cell water-skin fallback
# (module_initialize_real.F:2844-2866), which is exactly what
# `water_temperature_policy = "wrf_compat"` names.  The router refuses that
# pair when nobody declares a decision, so the declaration is made once here
# instead of at every call site below, and the tests keep asserting the
# historical numbers they were written for.
def preprocess_noah_soil(fields, **kwargs):
    kwargs.setdefault("water_temperature_policy", "wrf_compat")
    return _preprocess_noah_soil(fields, **kwargs)

from woof.verify.npref import np_noah_column

DT = 30.0
DZS = (0.10, 0.30, 0.60, 1.00)

_TEMP_NAMES = ("ST000007", "ST007028", "ST028100", "ST100289")
_MOIST_NAMES = ("SM000007", "SM007028", "SM028100", "SM100289")


@pytest.fixture(scope="module")
def params():
    return pack_params(load_tables())


def _smcdry(params, category: int) -> float:
    return float(params.soil[category - 1, SOIL_COLS.index("smcdry")])


def _era5_fields(shape, *, tslb=285.0, smois=0.30):
    """A warm land ERA5 layer-form input, uniform unless overridden."""
    fields = {
        "LANDSEA": np.ones(shape),
        "SKINTEMP": np.full(shape, tslb),
        "TMN": np.full(shape, tslb),
    }
    fields.update({name: np.full(shape, tslb) for name in _TEMP_NAMES})
    fields.update({name: np.full(shape, smois) for name in _MOIST_NAMES})
    return fields


def _driver_column(smois, tslb, sh2o, *, veg=10, soil=6):
    """One land column for the WRF v4.6.1 driver mirror, moderate forcing."""
    sfctmp = 287.0
    sfcprs = 96000.0
    es = 611.2 * np.exp(17.67 * (sfctmp - 273.15) / (sfctmp - 29.65))
    qgh = 0.622 * es / (sfcprs - es)
    return dict(
        psfc=96500.0, sfcprs=sfcprs, sfctmp=sfctmp,
        qv1=0.5 * qgh, qgh=qgh, dz8w1=60.0,
        glw=0.85 * 5.67051e-8 * sfctmp ** 4, swdown=500.0,
        rainbl=0.0, sr=0.0,
        chs=0.01, cqs2=0.02, chs2=0.01, rib=0.0,
        ivgtyp=veg, isltyp=soil, vegfra=60.0,
        shdmin=10.0, shdmax=90.0, tmn=283.0,
        xland=1.0, xice=0.0, snoalb=0.65, embck=0.95,
        tsk=288.0, canwat=0.0, snow=0.0, snowh=0.0, snowc=0.0,
        smois=np.asarray(smois, np.float64),
        tslb=np.asarray(tslb, np.float64),
        sh2o=np.asarray(sh2o, np.float64),
        albedo=0.19, albbck=0.19, emiss=0.95,
        z0=0.1, znt=0.1, snotime=0.0, lai=2.0,
        sfcrunoff=0.0, udrunoff=0.0, acsnow=0.0, acsnom=0.0,
        snopcx=0.0, potevp=0.0,
        hfx=0.0, qfx=0.0, lh=0.0, grdflx=0.0, qsfc=0.0,
    )


# ---------------------------------------------------------------------------
# the user's failure mode, and the perturbed control that keeps it accurate
# ---------------------------------------------------------------------------

def test_smois_exact_zero_column_is_nan_when_the_floor_is_bypassed(params):
    """Perturbed control: raw SMOIS=SH2O=0 through the WRF v4.6.1 driver
    mirror IS the reported failure chain.  TDFCND divides ``sh2o/smc``:
    the CUDA kernel's float 0/0 is NaN (NaN conductivity -> NaN GRDFLX ->
    NaN HFX); the float64 mirror images the same divide as
    ZeroDivisionError.  Either way the step does not produce a finite
    flux.  If Noah ever stops dividing by SMC this control fails and the
    floor's justification must be re-read."""
    col = _driver_column(np.zeros(4), np.full(4, 285.0), np.zeros(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        try:
            out = np_noah_column(col, params, DT, DZS)
        except ZeroDivisionError:
            return  # the mirror's image of the kernel's 0/0 NaN
    assert out["skip"] == 0  # a land run, not a masked column
    assert not np.isfinite(out["hfx"]) or not np.isfinite(out["grdflx"])


def test_smois_zero_single_column_through_ingest_runs_clean(params):
    """The user's exact failure mode: SMOIS=0.0 on one land column, through
    ingest and then the real driver path.  Before the floor the driver
    produced NaN HFX at step 0; now the column leaves ingest AT the soil
    type's SMCDRY and integrates finite."""
    soil_cat = 6  # LOAM, SMCDRY = 0.066
    state = preprocess_noah_soil(
        _era5_fields((1, 1), smois=0.0),
        soil_type=np.full((1, 1), soil_cat))
    expected = _smcdry(params, soil_cat)
    assert state.soil_moisture.shape == (4, 1, 1)
    np.testing.assert_array_equal(
        state.soil_moisture[:, 0, 0], np.full(4, expected))
    # sibling: SH2O is derived AFTER the floor, so it carries the same
    # protection (warm column: wholly liquid, equal to SMOIS).
    np.testing.assert_array_equal(
        state.liquid_moisture[:, 0, 0], state.soil_moisture[:, 0, 0])

    out = np_noah_column(
        _driver_column(
            state.soil_moisture[:, 0, 0],
            state.soil_temperature[:, 0, 0],
            state.liquid_moisture[:, 0, 0],
            soil=soil_cat),
        params, DT, DZS)
    assert out["skip"] == 0
    for name in ("hfx", "qfx", "lh", "grdflx", "tsk"):
        assert np.isfinite(out[name]), name
    assert np.isfinite(np.asarray(out["smois"])).all()

    receipt = state.moisture_floor
    assert receipt["policy"] == "land-below-smcdry-floored-to-smcdry"
    assert receipt["total_floored_cells"] == 4
    assert receipt["min_pre_floor"] == 0.0
    assert sorted(receipt["fields"]) == [
        "SMOIS_L1", "SMOIS_L2", "SMOIS_L3", "SMOIS_L4"]
    for entry in receipt["fields"].values():
        assert entry["floored_cells"] == 1
        assert entry["min_pre_floor"] == 0.0
        assert entry["smcdry_applied_min"] == expected
    assert "module_initialize_real.F" in \
        receipt["wrf_reference"]["wrf_citation"]


def test_hard_zero_threshold_is_gone_positive_subphysical_also_floored(
        params):
    """1e-12 survived the old clip and 0.0 did not; both are sub-physical
    and both now leave ingest at SMCDRY."""
    state = preprocess_noah_soil(
        _era5_fields((1, 1), smois=1e-12),
        soil_type=np.full((1, 1), 6))
    np.testing.assert_array_equal(
        state.soil_moisture[:, 0, 0], np.full(4, _smcdry(params, 6)))
    assert state.moisture_floor["total_floored_cells"] == 4


# ---------------------------------------------------------------------------
# a negative-input ERA5 array is floored and counted
# ---------------------------------------------------------------------------

def test_negative_era5_values_floored_counted_and_healthy_cells_untouched(
        params):
    shape = (2, 3)
    fields = _era5_fields(shape, smois=0.30)
    # Cell (0,0): the whole ERA5 column undershoots to -1e-4 --
    # overshoot-band admissible, previously clipped to exactly 0.0 on
    # every Noah layer.  Cell (1,1): the shallow layer alone undershoots;
    # the vertical interpolation dilutes it to a POSITIVE sub-SMCDRY
    # value at Noah L1 (the other half of the ruling's mask).
    for name in _MOIST_NAMES:
        fields[name] = np.full(shape, 0.30)
        fields[name][0, 0] = -1e-4
    fields["SM000007"][1, 1] = -1e-4
    soil_type = np.full(shape, 3)  # SANDY LOAM, SMCDRY = 0.047
    state = preprocess_noah_soil(fields, soil_type=soil_type)

    smcdry = _smcdry(params, 3)
    receipt = state.moisture_floor
    # The vertical blend rounds each operation to float32 as real.exe does
    # (909d479fad, F22), so the undershoot each layer reports is the blend of
    # the all -1e-4 column in those words (within an ulp of -1e-4).
    zsource = np.concatenate(([0.0], ERA5_LAYER_MIDPOINTS_M, [3.0]))
    blended = _interp_nodes(np.full((6, 1), -1e-4), zsource,
                            NOAH_LAYER_MIDPOINTS_M)[:, 0]
    undershoot = [float(value) for value in blended]
    assert all(abs(value + 1e-4) < 2e-11 for value in undershoot)
    assert receipt["total_floored_cells"] == 5  # 4 layers + 1 diluted L1
    assert receipt["min_pre_floor"] == min(undershoot)  # pre-CLIP accuracy, not 0.0
    touched = receipt["fields"]
    assert sorted(touched) == [
        "SMOIS_L1", "SMOIS_L2", "SMOIS_L3", "SMOIS_L4"]
    assert touched["SMOIS_L1"]["floored_cells"] == 2
    assert touched["SMOIS_L1"]["min_pre_floor"] == undershoot[0]
    for layer, name in enumerate(("SMOIS_L2", "SMOIS_L3", "SMOIS_L4"), 1):
        assert touched[name]["floored_cells"] == 1
        assert touched[name]["min_pre_floor"] == undershoot[layer]
    np.testing.assert_array_equal(
        state.soil_moisture[:, 0, 0], np.full(4, smcdry))
    assert state.soil_moisture[0, 1, 1] == smcdry
    assert (state.soil_moisture >= 0.0).all()
    # Healthy land cells are byte-untouched by the floor.
    healthy = np.ones(shape, dtype=bool)
    healthy[0, 0] = False
    healthy[1, 1] = False
    reference = preprocess_noah_soil(
        _era5_fields(shape, smois=0.30), soil_type=soil_type)
    np.testing.assert_array_equal(
        state.soil_moisture[:, healthy], reference.soil_moisture[:, healthy])


# ---------------------------------------------------------------------------
# do no harm: a healthy array is byte-identical through ingest
# ---------------------------------------------------------------------------

def test_healthy_array_is_byte_identical_and_receiptless(params):
    shape = (3, 4)
    rng = np.random.default_rng(7)
    tslb = 284.0
    fields = _era5_fields(shape, tslb=tslb)
    moist = {}
    for name in _MOIST_NAMES:
        # Everything at or above the wettest SMCDRY in the table.
        moist[name] = 0.15 + 0.25 * rng.random(shape)
        fields[name] = moist[name]
    # One water column too: water handling must stay on its own path.
    fields["LANDSEA"][2, 3] = 0.0
    soil_type = np.full(shape, 6)
    state = preprocess_noah_soil(fields, soil_type=soil_type)

    # The receipt is EMPTY: zero floored cells means zero receipt noise.
    assert state.moisture_floor == {}

    # Byte-identity against the module's own unfloored pipeline: layer
    # values at ERA5 midpoints bracketed by the repeated shallow/deep
    # layer, interpolated to Noah's midpoints, clipped to 0..1. The blend
    # rounds to float32 as real.exe does (909d479fad, F22); the state holds
    # those words in float64, which is exact.
    moistures = [fields[name] for name in _MOIST_NAMES]
    zsource = np.concatenate(([0.0], ERA5_LAYER_MIDPOINTS_M, [3.0]))
    nodes = np.stack([moistures[0], *moistures, moistures[-1]])
    blended = _interp_nodes(nodes, zsource, NOAH_LAYER_MIDPOINTS_M)
    assert blended.dtype == np.float32
    expected = np.clip(blended, 0.0, 1.0).astype(np.float64)
    expected[:, 2, 3] = 1.0  # open water fill
    assert state.soil_moisture.dtype == np.float64
    assert state.soil_moisture.tobytes() == expected.tobytes()
    expected_sh2o = sh2o_init(
        expected, state.soil_temperature, soil_type, params)
    assert state.liquid_moisture.tobytes() == expected_sh2o.tobytes()


def test_water_and_sea_ice_columns_are_never_floored():
    shape = (1, 2)
    fields = _era5_fields(shape, tslb=274.0, smois=0.0)
    fields["LANDSEA"] = np.zeros(shape)      # all water...
    fields["SEAICE"] = np.array([[0.0, 1.0]])  # ...one cell iced over
    fields["SST"] = np.full(shape, 274.0)
    state = preprocess_noah_soil(fields, soil_type=np.full(shape, 6))
    assert state.moisture_floor == {}
    np.testing.assert_array_equal(
        state.soil_moisture, np.ones((4,) + shape))
    # sea-ice SH2O=0 (LSMSCHEME postprocessing) is untouched by the floor
    np.testing.assert_array_equal(
        state.liquid_moisture[:, 0, 1], np.zeros(4))


def test_healthy_land_cell_with_soilparm_water_category_is_left_alone():
    """SOILPARM row 14 (WATER) has SMCDRY=0, but a HEALTHY value on such a
    cell is still nobody's business to change: 0.20 is above every floor,
    so it passes through byte-untouched and earns no receipt."""
    state = preprocess_noah_soil(
        _era5_fields((1, 1), smois=0.20),
        soil_type=np.full((1, 1), 14))
    assert state.moisture_floor == {}
    np.testing.assert_allclose(state.soil_moisture[:, 0, 0], 0.20)


def test_zero_moisture_land_cell_with_water_soil_category_is_floored():
    """The hole that killed a user's run at step 0, twice.

    geogrid's landmask and its dominant soil category are independent
    fields and disagree along coastlines and around inland water, so a
    LAND cell carrying SOILPARM's WATER category (row 14, DRYSMC 0.0) is
    ordinary, not exotic.  The category-aware floor had nothing to floor
    such a cell at and skipped it, on the stated grounds that
    ``sh2o_init`` would refuse the category anyway.  It does not: that
    refusal fires only OUTSIDE the table (``category < 1 or category >
    slcats``) and WATER is inside it.  So SMOIS stayed EXACTLY 0.0,
    reached Noah's TDFCND divides, and produced a NaN heat flux that
    surfaced one step later as a PBL refusal -- the wrong scheme blamed,
    at step 0, on every date the domain was run.

    WRF has no such hole because its floor ignores the category entirely
    (module_initialize_real.F:3371-3376), so the defined answer is WRF's
    own 0.005 exactly where woof's SMCDRY has nothing to say.
    """
    state = preprocess_noah_soil(
        _era5_fields((1, 1), smois=0.0),
        soil_type=np.full((1, 1), 14))

    smois = np.asarray(state.soil_moisture)[:, 0, 0]
    assert np.all(smois > 0.0), (
        f"land cell kept SMOIS={smois} -- Noah's TDFCND divides by this")
    np.testing.assert_allclose(smois, 0.005)

    # The repair is on the receipt, and says which floor it had to use.
    receipt = state.moisture_floor
    assert receipt, "a silent repair is the other half of the same bug"
    assert receipt["wrf_constant_cells"] == 4        # one cell, four layers
    assert receipt["fields"]["SMOIS_L1"]["wrf_constant_cells"] == 1

    # And the derived liquid water is finite, so TDFCND's sh2o/smc is too.
    sh2o = np.asarray(state.liquid_moisture)[:, 0, 0]
    assert np.all(np.isfinite(sh2o))
    assert np.all(np.isfinite(sh2o / smois))


def test_real_land_category_still_floors_at_its_own_smcdry(params):
    """The WRF-constant fallback must not displace the category floor.

    A cell with a real soil category keeps the physically meaningful
    air-dry value; only category-less land falls back to 0.005.
    """
    state = preprocess_noah_soil(
        _era5_fields((1, 1), smois=0.0), soil_type=np.full((1, 1), 6))

    expected = _smcdry(params, 6)
    assert expected > 0.005, "fixture must distinguish the two floors"
    np.testing.assert_allclose(
        np.asarray(state.soil_moisture)[:, 0, 0], expected)
    assert state.moisture_floor["wrf_constant_cells"] == 0


def test_ingest_builds_the_column_with_the_category_noah_will_run(params):
    """One rulebook: SH2O and SMOIS must use the RECONCILED category.

    geogrid's LANDMASK and its dominant soil category are independent
    fields and disagree at shorelines, so a LAND cell carrying SOILPARM's
    WATER category (row 14) is ordinary.  real.exe gives exactly that
    column ISLTYP 8 and keeps its land-use category
    (module_initialize_real.F:3108-3131), and WRF's SH2O is derived
    afterwards, in LSMINIT -- so WRF's liquid water already reads the
    reconciled category.

    Ours read the RAW geogrid category, because the reconciliation lived
    inside initialize_landuse and that call consumes the ingest's own
    outputs.  The column was therefore BUILT as SOILPARM water (bexp 0,
    SMCMAX 1.0, SMCDRY 0) and INTEGRATED as silty clay loam (bexp 8.72,
    SMCMAX 0.464, SMCWLT 0.12) -- the initial soil state answering to a
    different soil than the land model it feeds, on precisely the
    shoreline cells where the reported dewpoint anomalies sat.

    Pinned here on the value that makes the divergence unmissable: the
    SMCDRY floor.  Under the raw category there is no positive SMCDRY, so
    a dry cell floors at WRF's constant 0.005 -- an order of magnitude
    BELOW the wilting point (0.12) of the category Noah actually uses.
    Under the reconciled category it floors at that category's own air-dry
    value instead.
    """
    from woof.core.landuse import reconciled_soil_category

    shape = (1, 1)
    water_category = np.full(shape, 14)

    reconciled = reconciled_soil_category(
        np.full(shape, 5),                      # a LAND vegetation category
        soil_type=water_category, xice=np.zeros(shape),
        iswater=17, islake=21, isice=15,
        soil_temperature=np.full(shape, 285.0), sst=None)
    assert int(reconciled[0, 0]) == 8, (
        "real.exe gives land-carrying-water-soil ISLTYP 8")

    state = preprocess_noah_soil(
        _era5_fields(shape, smois=0.0), soil_type=reconciled)
    smois = np.asarray(state.soil_moisture)[:, 0, 0]

    expected = _smcdry(params, 8)
    np.testing.assert_allclose(smois, expected)
    # The whole point: above the wilting point of the category Noah runs,
    # not stranded beneath it at WRF's category-blind constant.
    smcwlt = float(params.soil[7, SOIL_COLS.index("smcwlt")])
    assert smois.min() >= smcwlt, (
        f"SMOIS {smois.min()} is below ISLTYP 8 wilting point {smcwlt}: "
        "the land model sees bone-dry soil it can never transpire from")
    assert state.moisture_floor["wrf_constant_cells"] == 0, (
        "a reconciled column has a real SMCDRY and must not need WRF's "
        "category-blind fallback")


def test_land_deep_soil_repair_is_counted_and_water_stays_silent(capsys):
    """TMN = TSK on land is WRF-faithful, and now it is also counted.

    The substitution at ``preprocess_noah_soil`` is correct WRF behaviour
    (``module_initialize_real.F`` repairs an unreasonable land TMN from
    TSK).  What was missing is the count: a whole-domain deep-soil decode
    failure and one bad cell produced the same silence -- empty receipt,
    empty stderr -- while woof's own static builder manufactured the 0 K
    that triggers it.

    Both directions.  The water half of the same substitution runs on
    every water cell of every run and must stay silent, or the receipt
    becomes noise nobody reads.
    """
    shape = (3, 3)

    # Direction 1: a healthy domain with water in it.  The water cells
    # take TSK for their TMN exactly as before, and say nothing.
    landsea = np.ones(shape)
    landsea[0, :] = 0.0
    fields = _era5_fields(shape)
    fields["LANDSEA"] = landsea
    healthy = preprocess_noah_soil(
        fields, soil_type=np.full(shape, 6.0),
        deep_soil_temperature=np.where(landsea > 0.5, 284.0, 0.0),
        landmask=landsea)
    assert dict(healthy.deep_soil_repair) == {}
    assert capsys.readouterr().err == ""
    np.testing.assert_allclose(
        np.asarray(healthy.deep_soil_temperature)[landsea > 0.5], 284.0)

    # Direction 2: the whole domain's deep soil decoded to the geog fill.
    dead = preprocess_noah_soil(
        _era5_fields(shape), soil_type=np.full(shape, 6.0),
        deep_soil_temperature=np.zeros(shape), landmask=np.ones(shape))
    receipt = dict(dead.deep_soil_repair)
    assert receipt["repaired_land_cells"] == 9
    assert receipt["land_cells"] == 9
    assert receipt["land_fraction_repaired"] == 1.0
    assert receipt["min_pre_repair"] == 0.0
    assert receipt["max_pre_repair"] == 0.0
    assert receipt["policy"] == "land-tmn-outside-170..400K-replaced-by-tsk"
    assert receipt["wrf_reference"]["wrf_version"] == "v4.6.1"
    stderr = capsys.readouterr().err
    assert "deep soil temperature repair: 9 of 9 land cell(s)" in stderr
    assert "EVERY land cell in the domain" in stderr
    # The repair itself is unchanged: TMN takes TSK.
    np.testing.assert_allclose(
        np.asarray(dead.deep_soil_temperature), 285.0)

    # One bad cell is one bad cell, not a domain failure.
    one = np.full(shape, 284.0)
    one[1, 1] = np.nan
    single = preprocess_noah_soil(
        _era5_fields(shape), soil_type=np.full(shape, 6.0),
        deep_soil_temperature=one, landmask=np.ones(shape))
    assert single.deep_soil_repair["repaired_land_cells"] == 1
    assert single.deep_soil_repair["non_finite_cells"] == 1
    assert single.deep_soil_repair["min_pre_repair"] is None
    assert "EVERY land cell" not in capsys.readouterr().err
