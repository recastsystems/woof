"""doctor names what the first hrrrv5 forecast downloads (woof hex 0.7.6, 9 Dec 2026).

THE BREAKAGE: doctor said "Every check passed" while the first hrrrv5 forecast then downloaded about 1 GB of RRFS
tables and the 148 MB aerosol table, holding the card."""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

from woof.hex import doctor
from woof.hex.mpasphys import native_library_build, resources_build


def _wif(monkeypatch, resolved):
    module = ModuleType("woof.ingest.wif_climatology")
    module.resolve_wif_climatology = lambda explicit: SimpleNamespace(resolved=resolved)
    monkeypatch.setitem(sys.modules, "woof.ingest.wif_climatology", module)


def test_an_unstaged_hrrrv5_install_is_told_both_downloads(tmp_path, monkeypatch):
    monkeypatch.setattr(resources_build, "default_cache", lambda: tmp_path)
    monkeypatch.setattr(native_library_build, "source_manifest",
                        lambda pin: {"tables": {"TBL": {"sha256": "a" * 64, "bytes": 999_000_000}}})
    _wif(monkeypatch, None)
    found = {f.subject: f for f in doctor.check_hrrrv5_downloads()}
    tables = found["RRFS physics tables (hrrrv5)"]
    assert tables.status == doctor.INFO and "999 MB" in tables.detail
    assert tables.remedy == "woof hex physics-resources fetch --pin-set rrfs-44c0849"
    assert found["TEMPO aerosol climatology (hrrrv5)"].remedy == "woof fetch-tables --wif --wif-only"


def test_a_staged_hrrrv5_install_is_verified(tmp_path, monkeypatch):
    staged = tmp_path / "rrfs-tables" / ("a" * 64)
    staged.mkdir(parents=True)
    (staged / "TBL").write_bytes(b"x")
    monkeypatch.setattr(resources_build, "default_cache", lambda: tmp_path)
    monkeypatch.setattr(native_library_build, "source_manifest",
                        lambda pin: {"tables": {"TBL": {"sha256": "a" * 64, "bytes": 1}}})
    _wif(monkeypatch, tmp_path / "QNWFA_QNIFA_SIGMA_MONTHLY.dat")
    statuses = {f.subject: f.status for f in doctor.check_hrrrv5_downloads()}
    assert set(statuses.values()) == {doctor.VERIFIED}
