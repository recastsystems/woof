"""gfs_v17 checkpoint and resume: the opt-in binary32 pool's own state, the host the resume builds, and the seam's
microphysics hand-off to either host.  CPU only (NumPy stands in for CuPy)."""
import ast
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import gfs_v17_host, gfs_v17_pool_f32, mpas_column_suite


class _NumpyCP:
    float32, float64 = np.float32, np.float64

    @staticmethod
    def asnumpy(a):
        return np.asarray(a)

    @staticmethod
    def asarray(a, dtype=None):
        return np.asarray(a, dtype=dtype)

    @staticmethod
    def ascontiguousarray(a, dtype=None):
        return np.ascontiguousarray(a, dtype=dtype)


class _FastBinder:
    """Records the fast-forward caches a restore must drop (the binder's pointer tables and masks)."""

    def __init__(self):
        self.calls = []

    def invalidate_fast_caches(self, f=None):
        self.calls.append(("fast_caches", f))

    def invalidate_masks(self, f=None):
        self.calls.append(("masks", f))


def _pool(ncol=4, nlev=3, nsfc=6, fill=0.0, fast=False):
    """A GfsV17HostF32 without a card: its pool laid out as the constructor lays it out (surface fields as rows of
    the surface buffer, the diffused tracers an alias of the tracers, a slice view, a 0-d array, scalars), with
    the forward-speed attributes the constructor always sets (``fast`` mirrors GPUWM_FWD_SPEED on or off)."""
    h = gfs_v17_pool_f32.GfsV17HostF32.__new__(gfs_v17_pool_f32.GfsV17HostF32)
    h.cp = _NumpyCP()
    h.ncol, h.nlev, h.dt, h.kdt, h.radiation_ran = ncol, nlev, 360.0, 0, False
    h.olr = None
    h._fast_fwd = fast
    h._graph_runner = None
    h._mask_generation = 0
    h._extra_resets = []
    h._date_us_dev = None
    S = np.full((nsfc, ncol), fill, dtype=np.float32)
    h._sfc_f32 = SimpleNamespace(S=S)
    tr = np.full((10, nlev, ncol), fill, dtype=np.float32)
    h.f = {
        "tracer_concentration": tr,
        "vertically_diffused_tracer_concentration": tr,          # alias (nvdiff == ntrac)
        "specific_humidity": tr[0],                                # live slice view
        "surface_skin_temperature_over_land": S[2],                # unique surface field, a row of S
        "air_temperature": np.full((nlev, ncol), fill, dtype=np.float32),
        "sea_land_ice_mask": np.zeros(ncol, dtype=np.int32),
        "date_and_time_at_model_initialization_in_iso_order": np.zeros(8, dtype=np.int32),
        "zero_d": np.array(fill, dtype=np.float32),
        "index_of_timestep": 0,
        "timestep_for_physics": np.float32(360.0),
    }
    if fast:
        h.binder = _FastBinder()
        h._date_us_dev = np.zeros(8, dtype=np.int32)
        h.f["date_and_time_of_forecast_in_united_states_order"] = h._date_us_dev
        h.f["process_split_cumulative_tendency_of_tracers"] = np.zeros((10, nlev, ncol), dtype=np.float32)
    return h


@pytest.mark.parametrize("fast", [False, True], ids=["default", "fwd_speed"])
def test_binary32_pool_round_trip_keeps_values_dtypes_aliases_and_views(fast):
    # The breakage (3.0.9 candidate): restore_state read self._fast_fwd, which this card-less pool did not carry,
    # so the round trip stopped with AttributeError; the fast branch is checked here too.
    h1 = _pool(fast=fast)
    rng = np.random.default_rng(7)
    h1.f["tracer_concentration"][...] = rng.random(h1.f["tracer_concentration"].shape, dtype=np.float32)
    h1._sfc_f32.S[...] = rng.random(h1._sfc_f32.S.shape, dtype=np.float32)
    h1.f["air_temperature"][...] = 280.0 + rng.random((3, 4), dtype=np.float32)
    h1.f["sea_land_ice_mask"][...] = [0, 1, 2, 1]
    h1.f["date_and_time_at_model_initialization_in_iso_order"][...] = [2024, 5, 21, 0, 0, 0, 0, 0]
    h1.f["zero_d"][...] = 3.5
    h1.f["index_of_timestep"] = 15
    h1.kdt, h1.radiation_ran = 15, True
    h1.olr = np.linspace(200.0, 260.0, 4).astype(np.float32)
    payload = h1.export_state()
    assert payload["schema"] == gfs_v17_pool_f32.STATE_SCHEMA
    # each owner once; aliases and views by name only
    assert set(payload["views"]) == {"vertically_diffused_tracer_concentration", "specific_humidity",
                                     "surface_skin_temperature_over_land"}
    assert "vertically_diffused_tracer_concentration" not in payload["arrays"]

    h2 = _pool(fill=-1.0, fast=fast)
    h2.restore_state(payload)
    assert h2._mask_generation == 1 and h2._graph_warmed is False
    if fast:
        # the fast caches are dropped against the restored pool, the date buffer is still the bound one
        assert h2.binder.calls == [("fast_caches", h2.f), ("masks", h2.f)]
        assert h2._date_us_dev is h2.f["date_and_time_of_forecast_in_united_states_order"]
    assert h2.kdt == 15 and h2.radiation_ran is True
    assert np.array_equal(h2.olr, h1.olr) and h2.olr.dtype == np.float32
    for k, v in h1.f.items():
        w = h2.f[k]
        if isinstance(v, np.ndarray):
            assert w.dtype == v.dtype and w.shape == v.shape and np.array_equal(w, v), k
        else:
            assert w == v and type(w) is type(v), k
    assert np.array_equal(h2._sfc_f32.S, h1._sfc_f32.S)
    # the aliases and views are still bound to the restored arrays
    assert h2.f["vertically_diffused_tracer_concentration"] is h2.f["tracer_concentration"]
    h2.f["tracer_concentration"][0, 0, 0] = 0.25
    assert h2.f["specific_humidity"][0, 0] == np.float32(0.25)
    h2._sfc_f32.S[2, 1] = 301.0
    assert h2.f["surface_skin_temperature_over_land"][1] == np.float32(301.0)


def test_binary32_pool_refuses_a_binary64_checkpoint_and_another_shape():
    h = _pool()
    with pytest.raises(ValueError, match="binary32 pool resumes only from its own checkpoint"):
        h.restore_state({"schema": "gpuwm.gfs_v17_host/v1", "ncol": 4, "nlev": 3})
    payload = _pool(ncol=5).export_state()
    with pytest.raises(ValueError, match="restart shape"):
        h.restore_state(payload)


def _seam_call_keywords():
    """The keywords MpasColumnPhysics.run_phase2 hands the GFS host's after_microphysics."""
    tree = ast.parse(inspect.getsource(mpas_column_suite))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "after_microphysics":
            return {k.arg for k in node.keywords}
    raise AssertionError("the seam no longer calls after_microphysics")


@pytest.mark.parametrize("host", [gfs_v17_host.GfsV17Host, gfs_v17_pool_f32.GfsV17HostF32])
def test_both_hosts_take_every_keyword_the_seam_hands_after_microphysics(host):
    # The breakage: the binary32 pool's after_microphysics took rain_m and frozen_fraction only, so the seam's
    # snow_m / graupel_m stopped every WOOF_GFS_V17_FP32_POOL=1 forecast at its first microphysics call.
    accepted = set(inspect.signature(host.after_microphysics).parameters) - {"self"}
    assert _seam_call_keywords() <= accepted


def _seam(monkeypatch, *, pool: bool):
    monkeypatch.setattr(mpas_column_suite.MpasColumnBatchPhysics, "restore_state", lambda self, payload: None)
    from woof import numerics
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    if pool:
        monkeypatch.setenv("WOOF_GFS_V17_FP32_POOL", "1")
    else:
        monkeypatch.delenv("WOOF_GFS_V17_FP32_POOL", raising=False)
    seam = mpas_column_suite.MpasColumnPhysics.__new__(mpas_column_suite.MpasColumnPhysics)
    seam._gfs_group, seam._gfs_host, seam._step_index = True, None, 15
    seam._ncol, seam._nz, seam._dt, seam._gfs_args = 4, 3, 360.0, {}
    return seam


@pytest.mark.parametrize("pool,schema", [(True, "gpuwm.gfs_v17_host/v1"), (False, "gpuwm.gfs_v17_host_f32/v1")])
def test_resume_refuses_a_checkpoint_of_the_other_host(monkeypatch, pool, schema):
    seam = _seam(monkeypatch, pool=pool)
    with pytest.raises(ValueError, match="gfs_v17 resume: the checkpoint holds the"):
        seam.restore_state({"scalars": {"gfs_v17_host": {"schema": schema}}})


@pytest.mark.parametrize("pool", [True, False])
def test_resume_builds_the_host_the_checkpoint_was_written_by(monkeypatch, pool):
    seam = _seam(monkeypatch, pool=pool)
    built = []

    class _Fake:
        def __init__(self, **kw):
            built.append(type(self).__name__)

        def restore_state(self, payload):
            built.append(payload["schema"])

    monkeypatch.setattr(gfs_v17_pool_f32, "GfsV17HostF32", type("GfsV17HostF32", (_Fake,), {}))
    monkeypatch.setattr(gfs_v17_host, "GfsV17Host", type("GfsV17Host", (_Fake,), {}))
    schema = gfs_v17_pool_f32.STATE_SCHEMA if pool else "gpuwm.gfs_v17_host/v1"
    seam.restore_state({"scalars": {"gfs_v17_host": {"schema": schema}}})
    assert built == [("GfsV17HostF32" if pool else "GfsV17Host"), schema]
