# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Item #16 (external_tendency all 13 gfs_v17 tracers, column-route raw_physics_for,
compiled Axpy rule) and self_dot_dead --init plan fix."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np

from woof.hex import ad_doors
from woof.hex.ad import external_tendency as et
from woof.hex.ad.compiled.kernels import mpas_dycore_ad
from woof.hex.ad import gfs_v17_coupled as coupled


class _Arr(np.ndarray):
    @property
    def data(self):
        class _P:
            ptr = self.__array_interface__["data"][0]
        return _P()

    @property
    def device(self):
        class _D:
            id = 0
        return _D()


class _FakeCP:
    ndarray = _Arr
    float32 = np.float32

    @staticmethod
    def asarray(x):
        return np.ascontiguousarray(x).view(_Arr)

    @staticmethod
    def zeros(shape, dtype=np.float32):
        return np.zeros(shape, dtype).view(_Arr)


class _Cache:
    def __init__(self):
        self.launches = []

    def raw_kernel(self, name, source, *, module_key):
        def launch(grid, block, args):
            n, ext, tend = int(args[0]), np.asarray(args[1]).reshape(-1), np.asarray(args[2]).reshape(-1)
            self.launches.append((name, n))
            live = ext[:n] != 0
            tend[:n][live] = tend[:n][live] + ext[:n][live]
        return launch


def test_external_tendency_carries_all_13_gfsv17_fields(tmp_path, monkeypatch):
    expected = ("theta", "qv", "u", "v", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "sgs_tke", "o3mr")
    assert et.FIELDS == expected
    nz, nc, steps = 4, 6, 2
    arrays = {f: np.full((steps, nz, nc), float(i + 1) * 1e-4, dtype=np.float32) for i, f in enumerate(expected)}
    table = tmp_path / "gfs13.npz"
    np.savez(table, **arrays)
    monkeypatch.setenv(et.ENV_TABLE, str(table))
    et.uninstall()
    owner = SimpleNamespace()
    cache = _Cache()
    raw = et.raw_physics_for(
        owner, cp=_FakeCP, cache=cache, shape=(nz, nc),
        scalar_names=coupled.GFS_V17_SCALARS, time_seconds=0.0, dt=720.0,
    )
    assert raw is not None
    assert len(cache.launches) == 13
    assert np.allclose(raw.dtheta, 1e-4)
    assert np.allclose(raw.dscalars["o3mr"], 13e-4)
    assert np.allclose(raw.dscalars["sgs_tke"], 12e-4)
    assert set(raw.dscalars) == set(coupled.GFS_V17_SCALARS)


def test_table_from_gfs_tendencies_packs_all_fields():
    nz, nc = 3, 5
    step0 = {"d" + f: np.ones((nz, nc), dtype=np.float64) * (i + 1) for i, f in enumerate(et.FIELDS)}
    step1 = {"d" + f: np.ones((nz, nc), dtype=np.float64) * (i + 2) for i, f in enumerate(et.FIELDS)}
    tbl = et.table_from_gfs_tendencies([step0, step1])
    assert set(tbl) == set(et.FIELDS)
    assert tbl["o3mr"].shape == (2, nz, nc) and tbl["o3mr"].dtype == np.float32


def test_compiled_registry_contains_external_tendency_axpy_rule():
    reg = mpas_dycore_ad.load_registry()
    assert "external_tendency_f32" in reg
    entry = reg["external_tendency_f32"]
    assert entry.active_in_indices == [1, 2] and entry.active_out_indices == [2] and entry.inout_indices == [2]


def test_self_dot_dead_is_skipped_for_init_recorded_plans():
    dead = {"list": "prep/ad/lists/dead120-tail-s3.json", "recipe_proof": "x"}
    ctx_shipped = SimpleNamespace(row={"self_dot_dead": dead}, args=SimpleNamespace(init=None))
    got_s, why_s = ad_doors._self_dot_dead_for_ctx(ctx_shipped)
    assert got_s == dead and why_s is None

    ctx_init = SimpleNamespace(row={"self_dot_dead": dead}, args=SimpleNamespace(init="/tmp/my-init.nc"))
    got_i, why_i = ad_doors._self_dot_dead_for_ctx(ctx_init)
    assert got_i is None and "--init" in why_i


def test_coupled_step_operator_refuses_partial_slots_and_omitted_rad_or_mp_by_default():
    import pytest
    from woof.ad.gfs_v17.step import GfsV17TwinMissing

    with pytest.raises(GfsV17TwinMissing, match="refuses a partial slots subset"):
        coupled.StepPhysicsOperator(slots=("get_prs_fv3",))

    with pytest.raises(GfsV17TwinMissing, match="GFS_radiation"):
        coupled.StepPhysicsOperator(include_radiation=False)

    with pytest.raises(GfsV17TwinMissing, match="mp_tempo"):
        coupled.StepPhysicsOperator(include_microphysics=False)

    # Gate-only explicit opt-in is permitted and constructs real gfs_group.StepContext
    op = coupled.StepPhysicsOperator(
        slots=("get_prs_fv3",),
        include_radiation=False,
        include_microphysics=False,
        allow_partial_slots_for_gate=True,
    )
    ctx = op._step_context(k=2, dt=360.0)
    from woof.core import gfs_group as G
    assert isinstance(ctx, G.StepContext)
    assert ctx.kdt == 3 and ctx.dt == 360.0 and ctx.extra["dtf"] == 360.0


def test_coupled_step_runs_the_host_radiation_step_on_its_cadence():
    """THE BREAKAGE: the coupled step built GFS_radiation as rad_cls(st) on a twin with no record, so neither the
    forward radiation nor its derivative was in the step.  It now runs the host step through the twin's record (the
    clock, columns, data folder and TEMPO radii are fields of the operator) on the forecast's cadence."""
    import inspect
    src = inspect.getsource(coupled.StepPhysicsOperator.forward_step)
    assert "rad_cls.record(" in src and "rad_cls(st)" not in src
    op = coupled.StepPhysicsOperator()
    assert op.start_time is None and op.radii is None and op.cells is None
    assert op._is_radiation_step(0, 360.0) and not op._is_radiation_step(1, 360.0) and op._is_radiation_step(10, 360.0)


def test_coupled_step_refuses_the_binary64_word_by_the_names_of_the_rules_without_one():
    """PREVENTS: prec="f64" (the window's former default) stopping inside the first tangent with a TypeError from
    prep_mass_v841_f32's rule (120 km, 1 Dec 2026)."""
    import inspect
    import pytest
    from woof.hex.ad import gfs_v17_window as window

    missing = coupled.rules_without_binary64()
    # external_tendency_f32 left this list when its rule became the generated one (it takes the word)
    assert missing == ["couple_cells_v841_f32", "prep_mass_v841_f32", "recover_wsm6_v841_f32"]
    coupled.refuse_precision("f32")
    with pytest.raises(ValueError) as refusal:
        coupled.refuse_precision("f64")
    for name in missing:
        assert name in str(refusal.value)
    with pytest.raises(ValueError, match="one of"):
        coupled.refuse_precision("f16")
    # a registry whose hand-over rules all take the word is not refused
    reg = mpas_dycore_ad.load_registry()
    whole = {name: entry for name, entry in reg.items() if name not in missing}
    assert coupled.rules_without_binary64(whole) == []
    coupled.refuse_precision("f64", whole)
    # the constructors: refused before anything is read, and the window's default is the form that runs
    with pytest.raises(ValueError, match="prec='f64' is refused"):
        coupled.CoupledGfsV17Adjoint(None, None, None, (), None, dt=720.0, prec="f64")
    assert inspect.signature(window.Window.__init__).parameters["prec"].default == "f32"
