"""CPU tests for GFS v17 host/binding fixes (Items #2, #3, #5, #6)."""
import inspect
import pytest

from woof.core import gfs_group, gfs_radiation, gfs_v17_bind, gfs_v17_host


def test_all_52_gfs_v17_slots_are_bound():
    b = gfs_v17_bind.GfsV17Bindings(4, 5).bindings_full()
    all_slots = {s for s, _ in gfs_group.physics_schedule()} | set(gfs_group.MICROPHYSICS) | set(gfs_group.STOCHASTICS)
    missing = sorted(all_slots - set(b))
    assert missing == [], f"unbound GFS v17 slots: {missing}"


def test_mp_tempo_post_noop_when_ttendlim_negative():
    b = gfs_v17_bind.GfsV17Bindings(4, 5)
    class _St:
        fields = {"max_tendency_of_air_potential_temperature_due_to_large_scale_precipitation": -999.0}
    # Must return immediately without touching tendency arrays
    b.mp_tempo_post(_St(), None)


def test_gfs_stochastics_and_physics_post_noop_in_v17_and_refuse_enabled():
    b = gfs_v17_bind.GfsV17Bindings(4, 5)
    class _St:
        fields = {
            "flag_for_stochastic_physics_perturbations": 0,
            "flag_for_stochastic_microphysics_perturbations": 0,
            "flag_for_stochastic_shum_option": 0,
            "flag_for_stochastic_skeb_option": 0,
            "flag_for_diagnostics_3D": 0,
            "control_for_deep_convection_scheme": 2,
            "identifier_for_new_tiedtke_deep_convection": 4,
        }
    b.gfs_stochastics(_St(), None)
    b.gfs_physics_post(_St(), None)

    _St.fields["flag_for_stochastic_physics_perturbations"] = 1
    with pytest.raises(NotImplementedError):
        b.gfs_stochastics(_St(), None)
    _St.fields["flag_for_stochastic_physics_perturbations"] = 0
    _St.fields["flag_for_diagnostics_3D"] = 1
    with pytest.raises(NotImplementedError):
        b.gfs_physics_post(_St(), None)


def test_gfs_radiation_single_pass_via_host_prep_only():
    import ast, textwrap
    assert callable(getattr(gfs_v17_host, "_rad_prep_only", None))
    tree = ast.parse(textwrap.dedent(inspect.getsource(gfs_v17_host.GfsV17Host._radiation)))
    calls = [
        (node.func.id if isinstance(node.func, ast.Name)
         else f"{getattr(node.func.value, 'id', '')}.{node.func.attr}" if isinstance(node.func, ast.Attribute) else "")
        for node in ast.walk(tree) if isinstance(node, ast.Call)
    ]
    assert "_rad_prep_only" in calls
    assert calls.count("rad.run") == 1


def test_gfs_v17_host_has_export_and_restore_state():
    assert hasattr(gfs_v17_host.GfsV17Host, "export_state")
    assert hasattr(gfs_v17_host.GfsV17Host, "restore_state")



def test_gfs_v17_host_restore_preserves_dtypes_and_olr():
    import numpy as np

    class _FakeCP:
        @staticmethod
        def asnumpy(a):
            return np.asarray(a)

        @staticmethod
        def asarray(a, dtype=None):
            return np.asarray(a, dtype=dtype)

        @staticmethod
        def ascontiguousarray(a):
            return np.ascontiguousarray(a)

    h1 = gfs_v17_host.GfsV17Host.__new__(gfs_v17_host.GfsV17Host)
    h1.cp = _FakeCP()
    h1.ncol, h1.nlev, h1.dt, h1.kdt, h1.radiation_ran = 4, 3, 360.0, 2, False
    h1.olr = np.array([240.0, 250.0, 260.0, 270.0], dtype=np.float64)
    h1.f = {
        "tendency_of_air_temperature": np.ones((3, 4), dtype=np.float32),
        "surface_skin_temperature": np.full((4,), 290.0, dtype=np.float64),
        "index_of_timestep": 2,
    }
    payload = h1.export_state()

    h2 = gfs_v17_host.GfsV17Host.__new__(gfs_v17_host.GfsV17Host)
    h2.cp = _FakeCP()
    h2.ncol, h2.nlev, h2.dt, h2.kdt, h2.radiation_ran = 4, 3, 360.0, 0, True
    h2.olr = None
    # Simulate fresh init where tendency_of_air_temperature starts as float64
    h2.f = {
        "tendency_of_air_temperature": np.zeros((3, 4), dtype=np.float64),
        "surface_skin_temperature": np.zeros((4,), dtype=np.float64),
        "index_of_timestep": 0,
    }
    h2.restore_state(payload)
    assert h2.kdt == 2
    assert h2.radiation_ran is False
    assert h2.f["tendency_of_air_temperature"].dtype == np.float32
    assert h2.f["surface_skin_temperature"].dtype == np.float64
    assert np.array_equal(h2.olr, h1.olr)



def test_gfs_v17_host_restore_preserves_live_slice_views():
    import numpy as np

    class _FakeCP:
        @staticmethod
        def asnumpy(a):
            return np.asarray(a)

        @staticmethod
        def asarray(a, dtype=None):
            return np.asarray(a, dtype=dtype)

        @staticmethod
        def ascontiguousarray(a):
            return np.ascontiguousarray(a)

    h1 = gfs_v17_host.GfsV17Host.__new__(gfs_v17_host.GfsV17Host)
    h1.cp = _FakeCP()
    h1.ncol, h1.nlev, h1.dt, h1.kdt, h1.radiation_ran = 4, 3, 360.0, 2, False
    tr = np.full((10, 3, 4), 0.005, dtype=np.float64)
    h1.f = {"tracer_concentration": tr, "specific_humidity": tr[0]}
    payload = h1.export_state()
    assert "specific_humidity" in payload["views"]
    assert "specific_humidity" not in payload["arrays"]

    h2 = gfs_v17_host.GfsV17Host.__new__(gfs_v17_host.GfsV17Host)
    h2.cp = _FakeCP()
    h2.ncol, h2.nlev, h2.dt, h2.kdt, h2.radiation_ran = 4, 3, 360.0, 0, False
    h2.f = {"tracer_concentration": np.zeros((10, 3, 4), dtype=np.float64)}
    h2.restore_state(payload)
    # Updating tracer_concentration[0] must immediately reflect in specific_humidity (live view, not detached copy!)
    h2.f["tracer_concentration"][0, 0, 0] = 0.0123
    assert h2.f["specific_humidity"][0, 0] == 0.0123
