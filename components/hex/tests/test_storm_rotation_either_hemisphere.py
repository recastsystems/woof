"""Updraft helicity and storm-relative helicity of a storm and of its mirror image across the equator.

Reflected in the equator the equations of motion hold with the Coriolis parameter, the meridional wind and the
vorticity negated.  A supercell and its reflection are the same storm, so both diagnostics must be the same number.
MPAS-A (mpas_convective_diagnostics.F:99-198 and 227-487) keeps max(vorticity, 0) and moves the storm to the right of
the shear everywhere, so the southern one of the pair wrote 0 in updraft_helicity_max.  Device kernels, no mocks.
"""
import numpy as np
import pytest

NL = 40


@pytest.fixture(scope="module")
def gpu():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("needs a card")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("needs a card")
    return cp


def storm(cp):
    """Two northern columns (a veering supercell hodograph over 20 m/s of shear, a weaker one) and their reflections."""
    zi = np.linspace(0.0, 1.0, NL + 1) ** 1.4 * 16000.0
    z = 0.5 * (zi[1:] + zi[:-1])
    turn = np.clip(z / 3000.0, 0.0, 1.0) * np.pi / 2
    rise = np.clip((z - 3000.0) / 3000.0, 0.0, 1.0)
    u = np.stack([7.0 * (1.0 - np.cos(turn)) + 18.0 * rise, 4.0 * (1.0 - np.cos(turn)) + 8.0 * rise])
    v = np.stack([7.0 * np.sin(turn) - 2.0, 4.0 * np.sin(turn) + 1.0])
    w = np.stack([25.0 * np.sin(np.pi * np.clip(zi / 12000.0, 0, 1)), 4.0 * np.sin(np.pi * np.clip(zi / 9000.0, 0, 1))])
    spin = np.stack([0.012 * np.exp(-((z - 4000.0) / 2500.0) ** 2), 0.002 * np.exp(-((z - 3000.0) / 2000.0) ** 2)])
    pair = lambda x, s: np.concatenate((x, s * x)).astype(np.float32)
    f32 = lambda x: cp.asarray(np.ascontiguousarray(x, dtype=np.float32))
    p = 1.0e5 * np.exp(-z / 8000.0)
    theta = np.tile(300.0 + 4.0e-3 * z, (4, 1))
    qv = np.tile(0.016 * np.exp(-z / 2500.0), (4, 1))
    # One vertex a cell, its other two cells the mesh's sentinel (nCells + 1): the cell's circulation is kite * vorticity.
    cov = np.full((3, 4), 5, np.int32)
    cov[0] = np.arange(1, 5)
    kite = np.zeros((3, 4), np.float32)
    kite[0] = 7.8e6
    mesh = dict(zgrid=f32(np.tile(zi, (4, 1)).T), areaCell=cp.full(4, 7.8e6, np.float32), cellsOnVertex=cp.asarray(cov),
                kiteAreasOnVertex=cp.asarray(kite), latCell=f32(np.radians([40.0, 33.0, -40.0, -33.0])),
                nCells=4, nCellsSolve=4, nVertLevels=NL, nVertices=4, vertexDegree=3)
    state = dict(theta_m=f32((theta * (1 + 1.61 * qv)).T), w=f32(pair(w, 1).T), index_qv=1, scalars=f32(qv.T)[None])
    diag = dict(uReconstructZonal=f32(pair(u, 1).T), uReconstructMeridional=f32(pair(v, -1).T),
                exner=f32(np.tile((p / 1e5) ** 0.2857, (4, 1)).T), pressure_base=f32(np.tile(p, (4, 1)).T),
                pressure_p=cp.zeros((NL, 4), np.float32), vorticity=f32(pair(spin, -1).T))
    return mesh, state, diag


def diagnose(cp, either):
    from woof.hex.mpasdiag.convective_v842 import FIELDS, ConvectiveDiagnosticsModule
    from woof.hex.mpasdiag.utils import DiagnosticsUtils, Direction, StreamView
    mesh, state, diag = storm(cp)
    diag.update({name: cp.zeros(4, np.float32) for name in FIELDS})
    utils = DiagnosticsUtils()
    utils.init(lambda: [StreamView("diagnostics", Direction.OUTPUT, True, True, {name: True for name in FIELDS},
                                   output_interval="01:00:00")])
    module = ConvectiveDiagnosticsModule()
    module.either_hemisphere = either
    module.setup(dict(mesh=mesh, state=state, diag=diag), None, utils)
    module.update()
    module.compute()
    return {name: cp.asnumpy(diag[name]) for name in FIELDS}


@pytest.mark.gpu
def test_a_storm_and_its_reflection_have_the_same_helicity(gpu):
    out = diagnose(gpu, True)
    for name in ("updraft_helicity_max", "srh_0_1km", "srh_0_3km"):
        assert out[name][0] > 20.0
        assert np.array_equal(out[name][:2], out[name][2:]), (name, out[name])
    # the wind itself is not turned
    for name in ("umeridional_surface", "umeridional_1km", "umeridional_6km"):
        assert np.array_equal(out[name][:2], -out[name][2:]) and out[name][:2].any()


@pytest.mark.gpu
def test_the_rule_changes_no_northern_word_and_exact_keeps_the_reference(gpu):
    default, exact = diagnose(gpu, True), diagnose(gpu, False)
    for name in default:
        assert np.array_equal(default[name][:2], exact[name][:2]), name
        if not name.startswith(("srh_", "updraft_")):
            assert np.array_equal(default[name], exact[name]), name
    assert not exact["updraft_helicity_max"][2:].any()
    assert exact["srh_0_3km"][2] < 0.5 * default["srh_0_3km"][2]


@pytest.mark.gpu
def test_the_rrfs_route_moves_a_southern_storm_to_the_left_of_the_shear(gpu):
    from woof.hex.mpasdiag.convective_rrfs import FIELDS, ConvectiveDiagnosticsModule
    from woof.hex.mpasdiag.utils import DiagnosticsUtils, Direction, StreamView
    out = {}
    for either in (True, False):
        mesh, state, diag = storm(gpu)
        diag.update({name: gpu.zeros(4, np.float32) for name in FIELDS})
        wanted = ("srh_0_1km", "srh_0_3km", "umeridional_surface", "umeridional_6km")
        utils = DiagnosticsUtils()
        utils.init(lambda: [StreamView("diagnostics", Direction.OUTPUT, True, True, {name: True for name in wanted},
                                       output_interval="01:00:00")])
        module = ConvectiveDiagnosticsModule()
        module.either_hemisphere = either
        module.setup(dict(mesh=mesh, state=state, diag=diag, diag_physics=dict(do_diag_dbz=np.zeros((), np.int32))),
                     None, utils)
        module.compute()
        out[either] = {name: gpu.asnumpy(diag[name]) for name in wanted}
    for name in ("srh_0_1km", "srh_0_3km"):
        assert out[True][name][0] > 20.0 and np.array_equal(out[True][name][:2], out[True][name][2:]), (name, out[True])
        assert np.array_equal(out[True][name][:2], out[False][name][:2])
        assert out[False][name][2] < 0.5 * out[True][name][2]
    for name in ("umeridional_surface", "umeridional_6km"):
        assert np.array_equal(out[True][name], out[False][name]) and out[True][name].any()
