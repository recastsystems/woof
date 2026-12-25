"""Admission failures seen on the six-hour combined-option release run."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
from woof.config import (RunConfig, ConfigurationRefused,
                          microphysics_lookup_table_precondition,
                          validate_radiation_driver_options)

def test_missing_ishmael_is_reported_before_preparation(tmp_path, monkeypatch):
    monkeypatch.setenv('WOOF_ISHMAEL_TABLE_ROOT', str(tmp_path))
    sentence = microphysics_lookup_table_precondition(SimpleNamespace(mp_physics=55))
    assert 'ishmael-qi-qr.bin' in sentence and 'fetch-tables --ishmael' in sentence
    assert microphysics_lookup_table_precondition(SimpleNamespace(mp_physics=10)) is None

def test_a_fresh_install_stages_ishmael_on_first_use(tmp_path, monkeypatch):
    # The 3.0.20 first-use door: a fresh install that chose ISHMAEL compiled
    # its kernels and stopped before its first step, asking for
    # `woof fetch-tables --ishmael`; the set is now staged on first use.
    from woof import table_assets
    from woof.core import ishmael
    monkeypatch.delenv(ishmael.TABLE_ROOT_ENV, raising=False)
    monkeypatch.setattr(ishmael, 'user_table_root', lambda: tmp_path / 'ishmael')
    assert microphysics_lookup_table_precondition(SimpleNamespace(mp_physics=55)) is None
    fetched = []
    def fetch(root, asset, url, **_):
        fetched.append(url)
        with open(root / asset.filename, 'wb') as stream:
            stream.truncate(asset.bytes)
        return root / asset.filename
    monkeypatch.setattr(table_assets, 'fetch_asset_from_url', fetch)
    assert ishmael.require_tables() == tmp_path / 'ishmael'
    assert ishmael.missing_tables() == []
    assert [url.rsplit('/', 1)[1] for url in fetched] == [a.filename for a in ishmael.ISHMAEL_TABLE_ASSETS]
    # A fetch that fails is still the refusal, with its reason.
    for asset in ishmael.ISHMAEL_TABLE_ASSETS:
        (tmp_path / 'ishmael' / asset.filename).unlink()
    def offline(root, asset, url, **_):
        raise OSError('no route to host')
    monkeypatch.setattr(table_assets, 'fetch_asset_from_url', offline)
    with pytest.raises(FileNotFoundError) as refusal:
        ishmael.require_tables()
    assert 'fetch-tables --ishmael' in str(refusal.value) and 'no route to host' in str(refusal.value)
    # A named root is the operator's mirror: asked, never filled.
    monkeypatch.setenv(ishmael.TABLE_ROOT_ENV, str(tmp_path / 'mirror'))
    fetched.clear()
    with pytest.raises(FileNotFoundError):
        ishmael.require_tables()
    assert fetched == []

def test_missing_rcon_stream_is_reported_before_preparation(tmp_path, monkeypatch):
    # RCON had no row here while its speed guard refused it first; with the
    # guard gone, `woof go` fetched and prepared a whole case and only the
    # forecast stage said the stream was missing.
    from woof.core.rcon import TABLE_BYTES, TABLE_FILENAME
    from woof.table_assets import MissingTableAssets
    from woof.tables import _ensure_for_load
    monkeypatch.setenv('WOOF_RCON_TABLE_ROOT', str(tmp_path))
    from woof import thompson_density_tables
    gap = 'GNU Fortran (gfortran) and dpkg-deb'
    monkeypatch.setattr(thompson_density_tables, 'linux_build_gap', lambda: gap)
    cfg = SimpleNamespace(mp_physics=29)
    sentence = microphysics_lookup_table_precondition(cfg)
    assert sentence is not None and gap in sentence
    assert str(tmp_path / TABLE_FILENAME) in sentence
    assert 'fetch-tables --schemes rcon' in sentence
    # One wording: it is the sentence the run's own table check raises.
    with pytest.raises(MissingTableAssets) as refusal:
        _ensure_for_load({'mp_physics': 29}, fetch=False)
    assert str(refusal.value) == sentence
    with open(tmp_path / TABLE_FILENAME, 'wb') as stream:
        stream.truncate(TABLE_BYTES)
    assert microphysics_lookup_table_precondition(cfg) is None
    # Where the stream can be built, the run builds it and nothing is refused.
    (tmp_path / TABLE_FILENAME).unlink()
    monkeypatch.setattr(thompson_density_tables, 'linux_build_gap', lambda: None)
    assert microphysics_lookup_table_precondition(cfg) is None

def test_hail_table_refusal_obeys_native_write_controls(tmp_path, monkeypatch):
    monkeypatch.setenv('WOOF_THOMPSON_HAIL_TABLE_ROOT', str(tmp_path))
    cfg = SimpleNamespace(mp_physics=38, force_read_thompson=False,
                          write_thompson_mp38table=False)
    assert 'write_thompson_mp38table=true' in microphysics_lookup_table_precondition(cfg)
    cfg.write_thompson_mp38table = True
    assert microphysics_lookup_table_precondition(cfg) is None
    cfg.force_read_thompson = True
    assert 'force_read_thompson=true' in microphysics_lookup_table_precondition(cfg)

def test_farms_is_admitted_after_its_native_port():
    cfg = RunConfig(nx=12, ny=12, nz=49, dx=12000, dy=12000, ztop=20000, dt=60, run_seconds=21600)
    validate_radiation_driver_options(replace(cfg, swint_opt=2))
    with pytest.raises(ConfigurationRefused, match='couple_farms requires swint_opt=2'):
        validate_radiation_driver_options(replace(cfg, swint_opt=1, couple_farms=True))

def test_split_goddard_selectors_price_the_local_frame():
    from woof.core.preflight import domain_kernel_modules, KERNEL_MAX_LOCAL_SIZE_BYTES
    cfg = RunConfig(nx=12, ny=12, nz=49, dx=12000, dy=12000, ztop=20000, dt=60, run_seconds=21600)
    for lw, sw in ((5,5), (5,7), (7,5)):
        d = SimpleNamespace(grid_id=1, run=replace(cfg, ra_physics=0, ra_lw_physics=lw, ra_sw_physics=sw))
        assert 'goddard' in domain_kernel_modules(d, prices_refl=False)
    assert KERNEL_MAX_LOCAL_SIZE_BYTES['goddard'] == 43664

def test_mp40_radius_band_uses_its_native_ice_size_limit():
    from woof.core.rrtmgp import effective_radius_bands
    assert effective_radius_bands('morrison_aero')['effi'] == (1.0,1200.0)
    assert effective_radius_bands('wsm6')['effi'] == (1.0,600.0)


def test_p3_two_category_native_rounded_endpoint_keeps_the_unit_guard():
    import numpy as np
    from woof.core.rrtmgp import effective_radius_bands
    single = effective_radius_bands("p3")["effi"][1]
    combined = effective_radius_bands("p3_2cat")["effi"][1]
    q = np.float32(2.3983697e-11)
    r = np.float32(0.021495)
    actual = np.float32(q / np.float32(q / r)) * np.float32(1e6)
    assert single < actual <= combined
    assert combined < single * 1.000001
    for scheme in ("p3", "p3_2cat"):
        bands = effective_radius_bands(scheme)
        for name in ("effi", "effs"):
            low, high = bands[name]
            assert not low <= np.float32(4.99) / 1000 <= high
            assert not low <= np.float32(25) * 1000 <= high
