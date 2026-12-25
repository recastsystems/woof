"""GPU: GFS v17's TEMPO radiation radii (TempoRuntime.gfs_radii, the GFS_rrtmg_pre sequence).

Word-for-word proof against the Fortran sequence: tools/tempo_ref/gfs (4,042 real columns, 0 ULP).
Here the shape of the answer on one synthetic column: the top layer and absent species take Thompson's
minima, and over ocean (fewer droplets) the same cloud water makes larger drops than over land.
"""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu


def test_gfs_radii_shape_of_the_answer():
    from woof.core import tempo_runtime as tr
    from woof.tempo_assets import ensure_tempo_tables
    nz, ncol = 20, 2
    rt = tr.TempoRuntime(table_dir=ensure_tempo_tables(), nz_max=nz, hailaware=False, version="v3.2.5",
                         host_constants="gfs")
    z = np.linspace(0.0, 15000.0, nz)
    t = 288.0 - 0.0065 * z
    p = 101325.0 * np.exp(-z / 8000.0)
    qv = 0.010 * np.exp(-z / 2500.0)
    qc = np.where((z > 1000) & (z < 3000), 4.0e-4, 0.0)
    qi = np.where((z > 7000) & (z < 11000), 5.0e-5, 0.0)
    qs = np.where((z > 5000) & (z < 9000), 2.0e-4, 0.0)
    ni = np.where(qi > 0, 5.0e4, 0.0)
    host = {"t": t, "p": p, "qv": qv, "qc": qc, "qi": qi, "qs": qs, "ni": ni}
    fields = {}
    for name in tr.STATE_FIELDS:
        col = host.get(name, np.zeros(nz))
        fields[name] = cp.asarray(np.ascontiguousarray(np.repeat(col[:, None], ncol, axis=1)[:, None, :]))
    land = cp.asarray(np.array([[1.0, 0.0]], dtype=np.float32))
    out = cp.zeros((3, nz, 1, ncol), dtype=cp.float64)
    rt.gfs_radii(fields, land, out64=out)
    r = cp.asnumpy(out)[:, :, 0, :]
    assert np.all(r[0, -1] == 2.5) and np.all(r[1, -1] == 2.5) and np.all(r[2, -1] == 5.0)
    cloudy = (qc > 0)
    assert np.all(r[0, ~cloudy] == 2.5)
    assert np.all(r[2, qs == 0] == 5.0)
    assert np.all(r[0, cloudy, 1] > r[0, cloudy, 0])          # ocean (column 1) drops are larger
    assert np.all((r[0, cloudy] > 2.5) & (r[0, cloudy] <= 50.0))


def test_the_radii_module_gives_the_whole_columns_values_bit_for_bit(monkeypatch):
    """The radii module leaves out the kernels the call never starts (tempo_runtime.radii_text): same bits."""
    from woof.core import tempo_runtime as tr
    from woof.tempo_assets import ensure_tempo_tables
    monkeypatch.setattr(tr, "fast_float_selected", lambda version: version == "v3.2.5")
    nz, ncol = 40, 512
    rng = np.random.default_rng(20261223)
    z = np.linspace(0.0, 18000.0, nz)[:, None]
    some = lambda size, chance: np.where(rng.random((nz, ncol)) < chance, size * 10.0 ** rng.uniform(-4, 0.5, (nz, ncol)), 0.0)
    host = {"t": 290.0 - 0.0062 * z + rng.normal(0, 4, (nz, ncol)), "p": 101325.0 * np.exp(-z / 7800.0) * np.ones(ncol),
            "qv": 0.012 * np.exp(-z / 2500.0) * np.ones(ncol), "qc": some(1e-3, 0.5), "qi": some(1e-4, 0.5),
            "qs": some(1e-3, 0.5), "ni": some(1e5, 0.6)}
    fields = {name: cp.asarray(host.get(name, np.zeros((nz, ncol))), dtype=cp.float32).reshape(nz, 1, ncol)
              for name in tr.STATE_FIELDS}
    land = cp.asarray((rng.random((1, ncol)) < 0.5).astype(np.float32))
    answers = []
    for whole in (False, True):
        if whole:
            monkeypatch.setattr(tr, "radii_text", lambda code: code)
        rt = tr.TempoRuntime(table_dir=ensure_tempo_tables(), nz_max=nz, hailaware=False, version="v3.2.5",
                             host_constants="gfs")
        assert rt.tiled
        out = tuple(cp.zeros((nz, 1, ncol), dtype=cp.float32) for _ in range(3))
        rt.gfs_radii(fields, land, eff_out=out)
        answers.append([cp.asnumpy(part) for part in out])
    for ours, column in zip(*answers):
        assert len(np.unique(ours)) > 100 and ours.tobytes() == column.tobytes()
