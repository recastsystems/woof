"""Generic physics selections must honor the inherited resident-history interface."""
from types import SimpleNamespace
import sys
import numpy as np
import pytest
from woof.hex import cuda_suite_physics_v841 as suite

@pytest.mark.parametrize('nsoil',[0,2,4])
def test_history_capture_matches_host_bytes_without_export_roundtrip(monkeypatch,nsoil):
    backend=object.__new__(suite.PersistentSuiteCudaPhysicsBackendV841)
    backend._phase='boundary'
    backend._constructor=SimpleNamespace(n_levels=2,n_columns=3,n_soil_levels=nsoil,physics={})
    backend._profile={'microphysics':'wsm6'}
    backend._private_binding_guard=lambda:None
    backend._validate_surface_classification=lambda:{}
    backend._validate_noahmp_census=lambda require:None
    values={'fields/q2':np.array([0x80000000,0xb6000000,0x7fc00042],dtype=np.uint32).view(np.float32)[None,None,:],
            'fields/tslb':np.arange(max(nsoil,4)*3,dtype=np.float32).reshape(max(nsoil,4),1,3)[:nsoil or 4],
            'diag/olr':np.full((1,3),240.,dtype=np.float32)}
    copies=[]
    class Seam:
        pending=False
        step_index=0
        elapsed_seconds=0.
        call_counts={}
        _cp=SimpleNamespace(asnumpy=lambda v:(copies.append(v),np.array(v,copy=True))[1])
        def _restart_manifest(self):return dict(values)
        def export_state(self):return {'identity':{},'arrays':{k:self._cp.asnumpy(v) for k,v in values.items()},'scalars':{}}
        def accumulated_precipitation(self):return {'RAINC':np.zeros(3,dtype=np.float32)}
    backend._seam=Seam()
    monkeypatch.setitem(sys.modules,'cupy',SimpleNamespace(asarray=np.asarray,ascontiguousarray=np.ascontiguousarray,array=np.array,zeros=np.zeros,float32=np.float32))
    monkeypatch.setattr(suite,'_REQUIRED_ARWEN_EXPORT_FIELDS',('q2',))
    monkeypatch.setattr(suite,'_OPTIONAL_ARWEN_EXPORT_FIELDS',('tslb','olr'))
    monkeypatch.setattr(suite,'require_resident_array',lambda *a,**k:None)
    monkeypatch.setattr(suite,'required_precipitation_keys',lambda **k:{'RAINC'})
    monkeypatch.delenv('WOOF_HEX_SELECTIVE_DIAGNOSTICS',raising=False)
    before={k:v.tobytes() for k,v in values.items()}
    host=backend.diagnostic_snapshot()
    copies.clear()
    history=backend.history_diagnostic_snapshot()
    assert not copies
    for group in ['surface','soil','precipitation','gwdo']:
        a,b=getattr(host,group),getattr(history,group)
        assert set(a)==set(b)
        for key in a:
            assert a[key].shape==b[key].shape
            assert a[key].dtype==b[key].dtype
            assert a[key].tobytes()==b[key].tobytes()
    assert history.receipt['selected_export_h2d_bytes']==0
    assert history.receipt['selected_export_hashes']=={}
    assert before=={k:v.tobytes() for k,v in values.items()}
    backend._phase='candidate'
    with pytest.raises(RuntimeError,match='committed boundary'):backend.history_diagnostic_snapshot()


def test_parent_history_call_binds_on_the_suite_seam():
    """The parent history path calls diagnostic_snapshot(selective=True, resident=True); the hex 0.4.4 suite
    seam took no keywords and every column-suite run died with a TypeError at its hour-0 frame. The keywords
    bind, and off a committed boundary the body refuses with its own RuntimeError, which proves the call bound."""
    import inspect
    inspect.signature(suite.PersistentSuiteCudaPhysicsBackendV841.diagnostic_snapshot).bind(
        object(), selective=True, resident=True)
    backend = object.__new__(suite.PersistentSuiteCudaPhysicsBackendV841)
    backend._phase = "phase1"
    with pytest.raises(RuntimeError, match="committed boundary"):
        backend.diagnostic_snapshot(selective=True, resident=True)


@pytest.mark.parametrize('frame', ['metadata', 'receipt'])
def test_a_surface_service_rides_the_suite_frame_after_ice_forms(monkeypatch, frame):
    """THE BREAKAGE THIS PREVENTS: the suite snapshot carried no surface service. With one attached (``--ocean-mode
    prognostic``, 60 km tempo_edmf, 28 Nov 2026) ice formed in 113 columns during the first hour and the 13:00 frame
    stopped the run: "metadata surface classification changed: ... sea_ice_columns: expected 8399, got 8512", the
    frame checked against the init classification instead of the service's. The frame now carries the service's
    receipt, and the SST, skin SST and deep-soil fields the frozen route writes."""
    from woof.hex.drivers import run_cuda_v841_full_physics_x4 as proof
    initial = dict(xland_source='native', sea_ice_columns=1, open_water_columns=2)
    formed = dict(xland_source='native', sea_ice_columns=2, open_water_columns=1)
    monkeypatch.setattr(proof, 'EXPECTED_SURFACE_CLASSIFICATION', initial)
    monkeypatch.setattr(proof, 'EXPECTED_NOAHMP_CENSUS', None)
    backend = object.__new__(suite.PersistentSuiteCudaPhysicsBackendV841)
    backend._phase = 'boundary'
    backend._constructor = SimpleNamespace(n_levels=2, n_columns=3, n_soil_levels=4, physics={})
    backend._profile = {'microphysics': 'wsm6'}
    backend._private_binding_guard = lambda: None
    backend._validate_surface_classification = lambda: dict(formed)
    land = {'land_surface_scheme': 'noahmp', 'land': 0, 'water': 1, 'sea_ice': 2, 'glacier': 0}
    backend._validate_noahmp_census = lambda require: dict(land)
    sst = np.array([271., 272., 280.], np.float32)
    backend._surface_updates = SimpleNamespace(
        owned={'sst': sst, 'sstsk': sst + 1}, ocean=None, waves=None,
        receipt=lambda: dict(enabled=True, classification=dict(formed), physics_classification=dict(formed)))
    values = {'fields/q2': np.zeros((1, 1, 3), np.float32), 'diag/olr': np.full((1, 3), 240., dtype=np.float32)}

    class Seam:
        pending = False
        step_index = 6
        elapsed_seconds = 3600.
        call_counts = {}
        _driver = SimpleNamespace(fields={'tmn': np.full((1, 3), 270., np.float32)})
        _cp = SimpleNamespace(asnumpy=lambda v: np.array(v, copy=True))
        def _restart_manifest(self): return dict(values)
        def export_state(self): return {'identity': {}, 'arrays': {k: self._cp.asnumpy(v) for k, v in values.items()}, 'scalars': {}}
        def accumulated_precipitation(self): return {'RAINC': np.zeros(3, dtype=np.float32)}
    backend._seam = Seam()
    monkeypatch.setitem(sys.modules, 'cupy', SimpleNamespace(asarray=np.asarray, ascontiguousarray=np.ascontiguousarray,
                                                             array=np.array, zeros=np.zeros, float32=np.float32))
    monkeypatch.setattr(suite, '_REQUIRED_ARWEN_EXPORT_FIELDS', ('q2',))
    monkeypatch.setattr(suite, '_OPTIONAL_ARWEN_EXPORT_FIELDS', ('olr',))
    monkeypatch.setattr(suite, 'require_resident_array', lambda *a, **k: None)
    monkeypatch.setattr(suite, 'required_precipitation_keys', lambda **k: {'RAINC'})
    monkeypatch.delenv('WOOF_HEX_SELECTIVE_DIAGNOSTICS', raising=False)
    snapshot = backend.diagnostic_snapshot()
    result = proof.require_arwen_v2_surface_execution(dict(getattr(snapshot, frame)), executed=True, label=frame)
    assert result['surface_classification'] == formed
    assert snapshot.surface['sst'].tobytes() == sst.tobytes()
    assert snapshot.surface['sstsk'].tobytes() == (sst + 1).tobytes()
    assert snapshot.surface['tmn'].tolist() == [270.] * 3
