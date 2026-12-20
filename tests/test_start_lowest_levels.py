"""A start from a source on model levels keeps the source's own lowest levels.

Defect (3.0.16, start-lowest-levels): a native HRRR start began with its three
lowest model levels too cool (0.29/0.26/0.18 K over the sea and
0.82/0.63/0.35 K over land against HRRR's own column, medians, 14 Dec 2026
15Z on a 3 km, 1,200 x 960 km Pacific Northwest domain).
real.exe's column assembly (zap_close_levels = 500 Pa, force_sfc_in_vinterp
= 1) removed HRRR's model levels 1 and 2, both within 500 Pa of the surface,
and drew the target's lowest levels on a straight line from the 2 m value up
to HRRR's level 3.  The column below is that geometry: source levels 120, 450
and 900 Pa above the surface, a warm moist layer at the first two, and target
levels between them.
"""
from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest

from conftest import requires_gpu
from woof import correct_mode
from woof.config import RunConfig
from woof.core import constants as c
from woof.core.grid import make_vertical_coord
from woof.ingest import real
from woof.ingest.horiz import HorizontalSnapshot
from woof.ingest.real import initialize_real
from test_real_init_dry_slot import _ReferencePreprocessBackend

NY, NX = 2, 3
#: Native-HRRR-like terrain-following source: sigma between the surface and
#: 90 hPa, the lowest three 120, 450 and 900 Pa above the ground.
SIGMA = np.array([0.99868, 0.99505, 0.9901, 0.9824, 0.967, 0.934, 0.868,
                  0.725, 0.505, 0.285, 0.0])
SOURCE_TOP_PA = 9000.0
#: The target: half levels near 110, 430 and 900 Pa above the surface.
ETA = np.array([1.0, 0.99755, 0.9929, 0.987, 0.978, 0.96, 0.92, 0.84, 0.65,
                0.35, 0.0])
T2_K = 285.0
#: A warm, moist layer at the source's two lowest levels: what HRRR's own
#: column holds there and real.exe's assembly removed.
LOW_T_K = (287.0, 287.5, 287.0)
Q2 = 0.006
LOW_Q = (0.0080, 0.0078, 0.0075)


def _surface_pressure(model_levels):
    psfc = np.full((NY, NX), 100000.0, dtype=np.float64)
    if model_levels:
        psfc -= (400.0 * np.arange(NY)[:, None] + 150.0 * np.arange(NX)[None, :])
    return psfc


def _snapshot(model_levels):
    psfc = _surface_pressure(model_levels)
    if model_levels:
        pressure = (SIGMA[:, None, None] * (psfc - SOURCE_TOP_PA)
                    + SOURCE_TOP_PA)
    else:
        # The same levels on fixed pressures: an isobaric source.
        pressure = np.broadcast_to(
            (SIGMA * (100000.0 - SOURCE_TOP_PA) + SOURCE_TOP_PA)[:, None, None],
            (SIGMA.size, NY, NX)).copy()
    nlev = SIGMA.size
    temperature = np.empty_like(pressure)
    specific = np.empty_like(pressure)
    for k in range(nlev):
        if k < 3:
            temperature[k] = LOW_T_K[k]
            specific[k] = LOW_Q[k]
        else:
            ratio = pressure[k] / pressure[2]
            temperature[k] = np.maximum(LOW_T_K[2] * ratio ** 0.19, 205.0)
            specific[k] = np.maximum(LOW_Q[2] * ratio ** 3, 1.0e-6)
    height = -7900.0 * np.log(pressure / psfc[None])
    level = np.arange(nlev, dtype=np.float32)[:, None, None]
    analyzed = {}
    for index, name in enumerate(("QC", "QR", "QI", "QS", "QG"), 1):
        value = np.broadcast_to(np.asarray(
            index * 1.0e-6 * (1.0 + level), dtype=np.float32),
            (nlev, NY, NX)).copy()
        value[0, 0, 0] = np.float32(0.0)
        analyzed[name] = value
    fields = {
        "PRES": pressure.astype(np.float32),
        "SPFH": specific.astype(np.float32),
        "TT": temperature.astype(np.float32),
        "GHT": height.astype(np.float32),
        "UU": np.full((nlev, NY, NX + 1), 8.0, dtype=np.float32),
        "VV": np.full((nlev, NY + 1, NX), -2.0, dtype=np.float32),
        "PSFC": psfc.astype(np.float32),
        "T2": np.full((NY, NX), T2_K, dtype=np.float32),
        "Q2": np.full((NY, NX), Q2, dtype=np.float32),
        "U10": np.full((NY, NX + 1), 4.0, dtype=np.float32),
        "V10": np.full((NY + 1, NX), -1.0, dtype=np.float32),
        **analyzed,
    }
    # A hybrid snapshot carries its model index in the levels slot.
    levels = (np.arange(1, nlev + 1, dtype=np.float64) if model_levels
              else pressure[:, 0, 0] / 100.0)
    return HorizontalSnapshot(valid_time=datetime(2026, 12, 14, 15),
                              levels_hpa=levels, fields=fields)


def _start(model_levels, mode, *, preprocess_backend=None,
           state_backend="cpu"):
    nz = ETA.size - 1
    cfg = RunConfig(
        nx=NX, ny=NY, nz=nz, dx=3000.0, dy=3000.0, ztop=16000.0, dt=15.0,
        run_seconds=60.0, hybrid_opt=2, etac=0.2, moist=True, terrain_opt=1,
        mp_physics=8, **correct_mode.resolve(mode).settings)
    terrain = np.zeros((NY, NX), dtype=np.float64)
    result = initialize_real(
        _snapshot(model_levels), cfg,
        make_vertical_coord(nz, hybrid_opt=2, etac=0.2, eta_levels=ETA),
        terrain, source_orography=terrain, p_top=SOURCE_TOP_PA,
        use_sh_qv=True, landmask=np.ones((NY, NX), dtype=np.float32),
        preprocess_backend=(_ReferencePreprocessBackend()
                            if preprocess_backend is None
                            else preprocess_backend),
        state_backend=state_backend)
    return result, cfg


def _host(value):
    return np.asarray(real._host(value), dtype=np.float64)


def _temperature(result):
    state = result.state
    theta = _host(state.thb) + _host(state.thp)
    if theta.ndim == 1:
        theta = theta[:, None, None]
    pressure = _host(result.total_pressure)
    return theta * (pressure / c.P0) ** c.RCP


def _lowest_target_heights(result):
    pressure = _host(result.total_pressure)
    psfc = _host(result.surface_pressure)
    return psfc[None] - pressure[:3]


def test_a_model_level_start_keeps_the_sources_lowest_levels():
    """The default (correct) start draws its lowest levels from the source's
    own lowest levels; before the fix they were a line from T2 to level 3."""
    result, _ = _start(True, "correct")
    separation = _lowest_target_heights(result)
    assert float(separation[0].max()) < 200.0  # the lowest level is ~10 m
    temperature = _temperature(result)
    # Between T2 (285 K at the surface) and the source's 287 K 120 Pa up.
    assert float(temperature[0].min()) > 286.5
    assert float(temperature[1].min()) > 287.0
    qv = _host(result.state.qv)
    q_low = LOW_Q[0] / (1.0 - LOW_Q[0])
    assert float(qv[0].min()) > 0.9 * q_low
    assembly = result.vertical_column_assembly
    assert assembly["schema"] == real.COLUMN_ASSEMBLY_SCHEMA
    assert assembly["source_levels"] == "model"
    assert assembly["physics_mode"] == "correct"
    assert assembly["zap_close_levels_pa"] == 0.0
    assert assembly["force_sfc_in_vinterp"] == 0


def test_exact_mode_keeps_real_exe_assembly_on_a_model_level_source():
    exact, _ = _start(True, "exact")
    correct, _ = _start(True, "correct")
    t_exact = _temperature(exact)
    t_correct = _temperature(correct)
    # real.exe's line from T2 at the surface up to the source's level 3.
    assert float(t_exact[0].max()) < 285.6
    assert float((t_correct[0] - t_exact[0]).min()) > 1.0
    assembly = exact.vertical_column_assembly
    assert assembly["source_levels"] == "model"
    assert assembly["physics_mode"] == "exact"
    assert assembly["zap_close_levels_pa"] == 500.0
    assert assembly["force_sfc_in_vinterp"] == 1
    # Above the assembly's reach the two starts are the same column.
    np.testing.assert_allclose(t_exact[6:], t_correct[6:], atol=0.02)


def test_an_isobaric_start_is_unchanged_by_the_mode():
    exact, _ = _start(False, "exact")
    correct, _ = _start(False, "correct")
    for name in ("thp", "qv", "u", "v", "qc", "qr", "qi", "qs", "qg"):
        np.testing.assert_array_equal(
            _host(getattr(correct.state, name)),
            _host(getattr(exact.state, name)), err_msg=name)
    assert correct.vertical_column_assembly["source_levels"] == "isobaric"
    assert correct.vertical_column_assembly["zap_close_levels_pa"] == 500.0


#: Target levels between the source's first two (119 and 448 Pa up), where
#: the fifth and later ones take WRF's parabolas (vboundb 4 keeps four linear).
LOW_ETA = np.array([1.0, 0.9996, 0.9992, 0.9988, 0.9984, 0.998, 0.9974, 0.9966,
                    0.9952, 0.992, 0.985, 0.97, 0.93, 0.84, 0.65, 0.35, 0.0])


def _start_with_a_surface_on_the_lowest_level(offset_pa, preprocess_backend, state_backend):
    """The model-level start with one column's PSFC ``offset_pa`` below its
    lowest level's pressure level, the other five as the source has them."""

    snapshot = _snapshot(True)
    fields = {name: value.copy() for name, value in snapshot.fields.items()}
    if offset_pa is not None:
        fields["PSFC"][1, 1] = fields["PRES"][0, 1, 1] + np.float32(offset_pa)
    nz = LOW_ETA.size - 1
    terrain = np.zeros((NY, NX), dtype=np.float64)
    return initialize_real(
        replace(snapshot, fields=fields), replace(_start(True, "correct")[1], nz=nz),
        make_vertical_coord(nz, hybrid_opt=2, etac=0.2, eta_levels=LOW_ETA),
        terrain, source_orography=terrain, p_top=SOURCE_TOP_PA,
        use_sh_qv=True, landmask=np.ones((NY, NX), dtype=np.float32),
        preprocess_backend=preprocess_backend, state_backend=state_backend)


def _assert_the_column_holds(offset_pa, preprocess_backend, state_backend):
    whole = _start_with_a_surface_on_the_lowest_level(None, preprocess_backend, state_backend)
    broken = _start_with_a_surface_on_the_lowest_level(offset_pa, preprocess_backend, state_backend)
    low = _temperature(broken)[:8, 1, 1]
    # The source holds 285 K at 2 m and 287 to 287.5 K at its lowest levels.
    assert low.min() > 284.5 and low.max() < 288.5, low
    # 4 m/s at 10 m under 8 m/s: no more overshoot than the source's own gap makes.
    for name in ("u", "v"):
        ours, theirs = (np.abs(_host(getattr(start.state, name))).max()
                        for start in (broken, whole))
        assert ours < theirs + 0.2, name
    qv = _host(broken.state.qv)
    assert qv.min() > 0.0 and qv.max() < 0.009
    for name in ("qc", "qr", "qi", "qs", "qg"):
        assert _host(getattr(broken.state, name)).min() >= 0.0, name
    # Columns whose surface sits where the source put it are untouched.
    for name in ("thp", "qv", "qc"):
        ours = _host(getattr(broken.state, name))
        theirs = _host(getattr(whole.state, name))
        for j, i in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2)):
            np.testing.assert_array_equal(ours[..., j, i], theirs[..., j, i], err_msg=name)


@pytest.mark.parametrize("backend", ["reference", "cpu"])
@pytest.mark.parametrize("offset_pa", [20.0, 5.0, 2.0, 0.9, 0.5, -30.0])
def test_a_surface_mapped_onto_the_lowest_level_does_not_break_the_column(offset_pa, backend):
    """PSFC and the level pressures reach the target by different horizontal
    operators, so over steep ground one column's surface can land a few Pa
    from the source's lowest level, or above it.  Breakage it prevents: the
    parabolas through the two nearly coincident points overshot, here by 4 K
    at 20 Pa, 67 K at 2 Pa and 10,000 K at 0.8 Pa.  On real starts: RAP's
    hybrid levels over Scotland held potential temperature 127 to 678 K and
    175 m/s wind at levels 4 to 6, and rap-native over the Cascades was
    refused at the cold start."""

    _assert_the_column_holds(
        offset_pa, _ReferencePreprocessBackend() if backend == "reference" else backend, "cpu")


@requires_gpu
@pytest.mark.parametrize("offset_pa", [20.0, 2.0, 0.5, -30.0])
def test_the_cuda_preparation_holds_the_same_column(offset_pa):
    _assert_the_column_holds(offset_pa, "cuda", "cuda")


def test_the_surface_level_s_gap_is_the_source_s_own_and_exact_mode_has_none():
    correct, _ = _start(True, "correct")
    fraction = correct.vertical_column_assembly["lowest_level_gap_fraction"]
    psfc = _surface_pressure(True)
    lowest = SIGMA[0] * (psfc - SOURCE_TOP_PA) + SOURCE_TOP_PA
    assert fraction == pytest.approx(float(np.median((psfc - lowest) / lowest)), rel=1e-3)
    for model_levels, mode in ((True, "exact"), (False, "correct")):
        assert "lowest_level_gap_fraction" not in _start(
            model_levels, mode)[0].vertical_column_assembly
    # A column already clear of its lowest level keeps the mapped surface.
    surface = psfc.copy()
    kept = real.assembled_surface_pressure(
        surface, lowest, correct.vertical_column_assembly)
    assert kept is surface


def _scaled_isobaric_snapshot(source_levels):
    """The isobaric source after a roster member's anomaly: its surface moved
    by up to 600 Pa and its PRES scaled with it, as
    woof.ensemble.roster_anomaly does, so no level is flat any more."""
    snapshot = _snapshot(False)
    fields = dict(snapshot.fields)
    ratio = 1.0 + (200.0 * np.arange(NY)[:, None]
                   + 200.0 * np.arange(NX)[None, :]) / 100000.0
    for name in ("PRES", "PSFC"):
        fields[name] = (fields[name].astype(np.float64)
                        * ratio).astype(np.float32)
    return replace(snapshot, fields=fields, source_levels=source_levels)


def test_an_isobaric_source_scaled_by_a_member_anomaly_keeps_real_exe_assembly():
    """The snapshot's own word decides: read off the scaled PRES alone the
    source would take the model-level assembly, which refuses a real RRFS
    roster member's start (the cold-start moment closure's non-finite nc)."""
    snapshot = _scaled_isobaric_snapshot("isobaric")
    spread = max(float(plane.max() - plane.min())
                 for plane in snapshot.fields["PRES"])
    assert spread > real.COLUMN_ASSEMBLY_ISOBARIC_TOLERANCE_PA
    cfg = _start(False, "correct")[1]
    unmarked = real.source_column_assembly(snapshot.fields["PRES"], cfg)
    assert unmarked["source_levels"] == "model"
    assert unmarked["zap_close_levels_pa"] == 0.0
    marked = real.source_column_assembly(snapshot.fields["PRES"], cfg,
                                         source_levels="isobaric")
    assert marked["source_levels"] == "isobaric"
    assert marked["zap_close_levels_pa"] == 500.0
    assert marked["force_sfc_in_vinterp"] == 1
    with pytest.raises(ValueError, match="source_levels"):
        real.source_column_assembly(snapshot.fields["PRES"], cfg,
                                    source_levels="hybrid")
    with pytest.raises(ValueError, match="source_levels"):
        replace(snapshot, source_levels="hybrid")


def test_the_marked_start_is_real_exe_assembly_end_to_end():
    nz = ETA.size - 1
    terrain = np.zeros((NY, NX), dtype=np.float64)
    starts = {}
    for marker, mode in ((None, "correct"), ("isobaric", "correct"),
                         ("isobaric", "exact")):
        cfg = RunConfig(
            nx=NX, ny=NY, nz=nz, dx=3000.0, dy=3000.0, ztop=16000.0,
            dt=15.0, run_seconds=60.0, hybrid_opt=2, etac=0.2, moist=True,
            terrain_opt=1, mp_physics=8,
            **correct_mode.resolve(mode).settings)
        starts[marker, mode] = initialize_real(
            _scaled_isobaric_snapshot(marker), cfg,
            make_vertical_coord(nz, hybrid_opt=2, etac=0.2, eta_levels=ETA),
            terrain, source_orography=terrain, p_top=SOURCE_TOP_PA,
            use_sh_qv=True, landmask=np.ones((NY, NX), dtype=np.float32),
            preprocess_backend=_ReferencePreprocessBackend(),
            state_backend="cpu")
    marked = starts["isobaric", "correct"]
    assert marked.vertical_column_assembly["source_levels"] == "isobaric"
    assert starts[None, "correct"].vertical_column_assembly[
        "source_levels"] == "model"
    # The marker is what keeps it: unmarked, the lowest source level (120 Pa
    # above the surface) is assembled and the start differs.
    assert not np.array_equal(_host(starts[None, "correct"].state.thp),
                              _host(marked.state.thp))
    for name in ("thp", "qv", "u", "v", "qc", "qr", "qi", "qs", "qg"):
        np.testing.assert_array_equal(
            _host(getattr(marked.state, name)),
            _host(getattr(starts["isobaric", "exact"].state, name)),
            err_msg=name)


@pytest.mark.parametrize("mode", ["correct", "exact"])
def test_the_hydrometeor_receipt_names_the_assembly_that_ran(mode):
    result, _ = _start(True, mode)
    disposition = result.hydrometeor_initialization["vertical_disposition"]
    operator = disposition["operator"]
    expected = (real._HRRR_DISPOSITION_OPERATOR if mode == "exact"
                else real._HRRR_DISPOSITION_OPERATOR_MODEL_LEVELS)
    assert operator == expected
    receipt = result.hydrometeor_initialization
    pairs = receipt["retained_correspondence"]
    real.validate_hrrr_hydrometeor_vertical_disposition(
        {source: receipt["decoded_source_species"][source] for source in pairs},
        {source: receipt["initialized_state_species"][state]
         for source, state in pairs.items()}, disposition)
    labels = disposition["species"]["QC"]["class_counts"]
    zap = labels.get("WRF_ZAP_CLOSE_EXCLUDED", 0)
    if mode == "exact":
        assert zap > 0
    else:
        assert zap == 0


def test_the_native_cpu_bridge_assembles_alike():
    """The packaged CPU bridge runs the same assembly as the reference."""
    reference, _ = _start(True, "correct")
    bridge, _ = _start(True, "correct", preprocess_backend="cpu")
    np.testing.assert_allclose(_temperature(bridge)[:3],
                               _temperature(reference)[:3], atol=1.0e-3)
    assert bridge.vertical_column_assembly == reference.vertical_column_assembly


@requires_gpu
def test_the_cuda_preparation_assembles_alike():
    reference, _ = _start(True, "correct")
    device, _ = _start(True, "correct", preprocess_backend="cuda",
                       state_backend="cuda")
    np.testing.assert_allclose(_temperature(device)[:3],
                               _temperature(reference)[:3], atol=1.0e-3)
    assert device.vertical_column_assembly == reference.vertical_column_assembly
