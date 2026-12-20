# SPDX-License-Identifier: Apache-2.0
"""The forward routes' tendency assembly around the external-tendency slot, without a card.

Both resident routes (MPAS-A 8.4.2 and RRFS) hand the coupling a dictionary of tendencies. With no table and no
callback that dictionary is the one a run without the slot gets: the same arrays in the same order, a split run's
full-extent wind rates in their places, no copy made and no halo field changed. With a table on a split run each rank
adds its own columns to copies of the schemes' wind rates, and those copies are what the halo exchange carries, so an
edge on the split reads both ranks' corrections and the schemes' own rates stay as they were.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.ad import external_tendency as et
from test_ad_external_tendency import _Arr, _Cache, _FakeCP

NZ, OWNED, LOCAL, GLOBAL = 2, 3, 4, 6
NAMES = ("rthblten", "rqvblten", "rublten", "rvblten", "rucuten", "rvcuten", "rthratenlw", "rthratensw", "kpbl")
WINDS = ("rublten", "rvblten", "rucuten", "rvcuten")


class _CP(_FakeCP):
    @staticmethod
    def zeros_like(x):
        return np.zeros_like(np.asarray(x)).view(_Arr)

    @staticmethod
    def empty_like(x):
        return np.zeros_like(np.asarray(x)).view(_Arr)


def _routes():
    from woof.hex.mpasphys import resident_v842
    from woof.hex.mpasphys.rrfs import resident_rrfs
    return {"mpas-a": resident_v842.ResidentPhysicsGlue, "rrfs": resident_rrfs.ResidentPhysicsGlue}


class _Provider:
    """The Registry pools of one rank: the same array for the same name at every read."""

    def __init__(self, session):
        self.session, self.arrays, self.level = session, {}, 1
        rng = np.random.default_rng(7)
        for name in NAMES:
            self.arrays["tend_physics", name] = rng.normal(size=(NZ, OWNED)).astype(np.float32).view(_Arr)
        for pool, name in (("state", "rho_zz"), ("state", "theta_m"), ("diag", "rho_edge"), ("tend", "scalars_tend"),
                           ("state", "scalars")):
            self.arrays[pool, name] = np.ones((NZ, OWNED), np.float32).view(_Arr)

    def field(self, pool, name):
        return self.arrays[pool, name]

    def commit(self):
        pass

    def release_prepared(self):
        pass

    def adopt_tendency(self, name, value):
        pass


class _Assembler:
    selectors = {"config_pbl_scheme": "bl_mynn"}

    def get_tend(self, **kw):
        self.seen = kw["tendencies"]
        return SimpleNamespace(scalars=np.zeros((NZ, OWNED), np.float32), rho_theta=None, rho_u=None)


def _glue(cls, rank, split):
    """A glue with only what get_tend and exchange_group read."""
    g = object.__new__(cls)
    part = SimpleNamespace(cell_l2g=np.array([[0, 1, 2, 3], [3, 4, 5, 2]][rank]), n_owned_cells=OWNED)
    sent = []
    halo = SimpleNamespace(execution=SimpleNamespace(rank=rank, partition=part),
                           exchange=lambda group, fields: sent.append((group, fields))) if split else None
    layout = SimpleNamespace(fields=[{"pool": "tend_physics", "pool_name": n} for n in NAMES], dimensions={})
    native = SimpleNamespace(_groups={"physics:blten": (("rublten", "rvblten"), None),
                                      "physics:cuten": (("rucuten", "rvcuten"), None)})
    session = SimpleNamespace(layout=layout, native=native, resident_glue=g,
                              hooks=SimpleNamespace(external={}))
    g.session, g.provider, g.halo, g.cp, g.cache = session, _Provider(session), halo, _CP, _Cache()
    g.ncells, g.nlev, g.names, g.assembler = OWNED, NZ, ("qv", "qc"), _Assembler()
    g.dimensions, g.invalid = {"nEdgesSolve": 5}, 0
    g.local_rates = {n: np.zeros((NZ, LOCAL), np.float32).view(_Arr) for n in WINDS} if split else {}
    g.sent = sent
    return g


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(et.ENV_TABLE, raising=False)
    monkeypatch.delenv(et.ENV_RECEIPT, raising=False)
    et.uninstall()
    yield
    et.uninstall()


CALL = SimpleNamespace(pools={"rk_step": 1, "dynamics_substep": 1}, options={}, dt=150.0, time_seconds=0.0)


@pytest.mark.parametrize("split", (False, True))
@pytest.mark.parametrize("route", ("mpas-a", "rrfs"))
def test_without_a_table_the_coupling_reads_the_schemes_own_arrays(route, split):
    g = _glue(_routes()[route], 0, split)
    expected = {n: g.provider.field("tend_physics", n) for n in NAMES if n != "kpbl"}
    expected.update(g.local_rates)                              # 0.7.7's dictionary, in its order
    for _ in range(2):
        g.get_tend(CALL)
        assert list(g.assembler.seen) == list(expected)
        assert all(g.assembler.seen[n] is expected[n] for n in expected)
    assert g.cache.launches == [] and g._external_tendency_slot is None
    assert getattr(g, "_external_local_rates", None) is None    # no scratch is made
    if split:
        g.exchange_group("physics:blten")
        (group, fields), = g.sent
        assert group == "physics:blten" and [f[0] for f in fields] == ["physics/rublten", "physics/rvblten"]
        for (_, array, kind), name in zip(fields, ("rublten", "rvblten")):
            assert array is g.local_rates[name] and kind == "cell"
            assert np.array_equal(array[:, :OWNED], g.provider.field("tend_physics", name))


@pytest.mark.parametrize("route", ("mpas-a", "rrfs"))
def test_a_split_run_exchanges_the_winds_with_their_correction(route, tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: a split run given a table took the full-extent wind rates for its owned ones and
    stopped on the table's shape; with the correction added after the exchange an edge on the split would read one
    rank's only."""
    u = np.arange(GLOBAL * NZ, dtype=np.float32).reshape(1, NZ, GLOBAL) + 10.0
    np.savez(tmp_path / "t.npz", u=u, v=-u)
    monkeypatch.setenv(et.ENV_TABLE, str(tmp_path / "t.npz"))
    for rank, owned in enumerate(([0, 1, 2], [3, 4, 5])):
        g = _glue(_routes()[route], rank, True)
        before = {n: np.array(g.provider.field("tend_physics", n)) for n in NAMES}
        g.get_tend(CALL)
        g.exchange_group("physics:blten")
        g.exchange_group("physics:cuten")
        blten, cuten = g.sent
        for (_, array, _k), name, sign in zip(blten[1], ("rublten", "rvblten"), (1.0, -1.0)):
            assert array is g.assembler.seen[name] and array.shape == (NZ, LOCAL)
            assert np.array_equal(array[:, :OWNED], before[name] + np.float32(sign) * u[0][:, owned])
        for (_, array, _k), name in zip(cuten[1], ("rucuten", "rvcuten")):
            assert array is g.local_rates[name] and np.array_equal(array[:, :OWNED], before[name])
        assert all(np.array_equal(before[n], g.provider.field("tend_physics", n)) for n in NAMES)


def test_a_table_with_no_boundary_layer_scheme_is_refused_by_name(tmp_path, monkeypatch):
    """The coupling reads the boundary-layer rates only with a boundary-layer scheme: a table would do nothing."""
    np.savez(tmp_path / "t.npz", theta=np.zeros((1, NZ, OWNED), np.float32))
    for cls in _routes().values():
        g = _glue(cls, 0, False)
        g.assembler.selectors = {"config_pbl_scheme": "off"}
        g.get_tend(CALL)                                        # no table: nothing to refuse
        monkeypatch.setenv(et.ENV_TABLE, str(tmp_path / "t.npz"))
        g = _glue(cls, 0, False)
        g.assembler.selectors = {"config_pbl_scheme": "off"}
        with pytest.raises(ValueError, match="config_pbl_scheme off"):
            g.get_tend(CALL)
        monkeypatch.delenv(et.ENV_TABLE)
