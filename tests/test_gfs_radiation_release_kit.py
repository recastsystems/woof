"""Release-kit contract for GFS v17 fetched-tier NOAA fix files (PyPI <100 MB cap)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from woof.core import gfs_photochem as gp
from woof.core import gfs_radiation_fix as grf

# Re-pinned at the GFS v17 fold (1 Dec 2026): record_module beside the compile (kernel manifest) moved the
# file; the radiation twin is re-pinned to the same bytes (woof/ad/gfs_v17/radiation/twin.py).
# 3.0.18: the two table readers take the process-wide netCDF4 lock; the arithmetic is unchanged.
PINNED_GFS_RADIATION_PY_SHA256 = "db34e6db5c8f55eaf6f833ae7e98dde4430601c1abec44b8efc40be388e0bd35"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_gfs_radiation_py_stays_byte_identical_for_int_ad_twin():
    rad_py = Path(__file__).resolve().parents[1] / "woof" / "core" / "gfs_radiation.py"
    assert _sha256(rad_py) == PINNED_GFS_RADIATION_PY_SHA256


def test_no_gfs_v17_noaa_data_files_remain_in_wheels_and_manifest_pins_all_31():
    repo_root = Path(__file__).resolve().parents[1]
    rad_pkg_dir = repo_root / "recast-woof-data" / "woof_data" / "data" / "rrtmgp" / "gfs_v17"
    pc_pkg_dir = repo_root / "woof" / "data" / "gfs_photochem"
    # PROVENANCE.md stays; zero .nc/.txt/.dat/.f77 data files shipped in wheels
    assert [p.name for p in rad_pkg_dir.iterdir()] == ["PROVENANCE.md"]
    assert [p.name for p in pc_pkg_dir.iterdir()] == ["PROVENANCE.md"]

    # physics_tables.v1.json has zero gfs-radiation rows
    pt = json.loads((repo_root / "woof" / "data" / "physics_tables.v1.json").read_text(encoding="utf-8"))
    assert [r for r in pt["files"] if r.get("family") == "gfs-radiation"] == []

    manifest = grf.load_radiation_fix_manifest()
    assert manifest["schema"] == grf.GFS_RADIATION_MANIFEST_SCHEMA
    assert manifest["wheel_files"] == []
    assert len(manifest["radiation_files"]) == 17
    assert len(manifest["photochem_files"]) == 2
    assert len(manifest["merra2_files"]) == 12
    for e in manifest["radiation_files"] + manifest["photochem_files"]:
        assert e["tier"] == "fetched"
        assert e["url"].startswith("https://noaa-nws-global-pds.s3.amazonaws.com/")
        assert e["bytes"] > 0 and len(e["sha256"]) == 64
    pc_by_name = {e["runtime_name"]: e["sha256"] for e in manifest["photochem_files"]}
    assert pc_by_name == gp.FORCING_SHA256


def test_one_call_stages_19_small_files_plus_merra2_and_offline_refuses_with_all_4_fields(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    monkeypatch.setenv("WOOF_CACHE_DIR", str(cache_root))
    for k in ("WOOF_GFS_RADIATION_DATA", "WOOF_GFS_PHOTOCHEM_DIR", "WOOF_GFS_MERRA2_DIR",
              "WOOF_GFS_FIX_DIR", "WOOF_GFS_RADIATION_URL_BASE", "WOOF_GFS_RADIATION_AUTO_FETCH",
              "WOOF_OFFLINE"):
        monkeypatch.delenv(k, raising=False)

    def mk_entry(name, noaa_key, payload, month=None):
        (mirror / name).write_bytes(payload)
        row = {"runtime_name": name, "aliases": [], "tier": "fetched", "bytes": len(payload),
               "sha256": hashlib.sha256(payload).hexdigest(), "noaa_key": noaa_key,
               "url": f"https://noaa-nws-global-pds.s3.amazonaws.com/{noaa_key}"}
        if month is not None:
            row["month"] = month
        return row

    fake_manifest = {
        "schema": grf.GFS_RADIATION_MANIFEST_SCHEMA,
        "wheel_files": [],
        "radiation_files": [mk_entry("rrtmgp-data-lw-g128-210809.nc", "fix/am/20220805/rrtmgp-data-lw-g128-210809.nc", b"lw-mock")],
        "photochem_files": [mk_entry(gp.OZONE_FORCING, f"fix/am/20220805/{gp.OZONE_FORCING}", b"oz-mock")],
        "merra2_files": [mk_entry("merra2.aerclim.2003-2014.m05.nc", "fix/aer/20220805/merra2.aerclim.2003-2014.m05.nc", b"m05-mock", month=5)],
    }
    monkeypatch.setattr(grf, "load_radiation_fix_manifest", lambda path=None: fake_manifest)

    # WOOF_OFFLINE=1 never fetches and names file, URL, cache path, and env var
    monkeypatch.setenv("WOOF_OFFLINE", "1")
    with pytest.raises(FileNotFoundError) as exc:
        grf.stage_gfs_v17_fix_files(months=(5,))
    msg = str(exc.value)
    assert "rrtmgp-data-lw-g128-210809.nc" in msg
    assert "https://noaa-nws-global-pds.s3.amazonaws.com/" in msg
    assert str(cache_root / "gfs_v17") in msg
    assert "WOOF_GFS_RADIATION_DATA" in msg

    # Photochem offline refusal names file, URL, cache path, and WOOF_GFS_PHOTOCHEM_DIR
    with pytest.raises(FileNotFoundError) as pexc:
        grf.resolve_photochem_file(gp.OZONE_FORCING)
    pmsg = str(pexc.value)
    assert gp.OZONE_FORCING in pmsg and "https://noaa-nws-global-pds.s3.amazonaws.com/" in pmsg
    assert str(cache_root / "gfs_v17") in pmsg and "WOOF_GFS_PHOTOCHEM_DIR" in pmsg

    # Staging from local mirror populates ~/.cache/woof/gfs_v17/ cleanly
    monkeypatch.delenv("WOOF_OFFLINE")
    staged = grf.stage_gfs_v17_fix_files(months=(5,), url_base=str(mirror))
    assert staged["radiation"][0] == cache_root / "gfs_v17" / "rrtmgp-data-lw-g128-210809.nc"
    assert staged["photochem"][0] == cache_root / "gfs_v17" / gp.OZONE_FORCING
    assert staged["merra2"][0] == cache_root / "gfs_v17" / "merra2.aerclim.2003-2014.m05.nc"

    # Bad SHA-256 refuses with file, URL, cache path, and env var
    staged["photochem"][0].write_bytes(b"BAD-OZO")
    with pytest.raises(ValueError) as bad:
        grf.resolve_photochem_file(gp.OZONE_FORCING, auto_fetch=False)
    bmsg = str(bad.value)
    assert gp.OZONE_FORCING in bmsg and "https://noaa-nws-global-pds.s3.amazonaws.com/" in bmsg
    assert str(cache_root / "gfs_v17") in bmsg and "WOOF_GFS_PHOTOCHEM_DIR" in bmsg


def test_partial_local_override_dir_with_only_2024_co2_succeeds_offline(tmp_path, monkeypatch):
    """Regression guard (1 Dec 2026): WOOF_GFS_RADIATION_DATA pointing at a partial folder (for example a run's own folder
    with CO2 2023-2025 or only 2024, no 2020-2022) must succeed without demanding unused historical CO2 years."""
    override = tmp_path / "partial_raddata"
    override.mkdir()
    monkeypatch.setenv("WOOF_GFS_RADIATION_DATA", str(override))
    monkeypatch.setenv("WOOF_CACHE_DIR", str(tmp_path / "empty_cache"))
    monkeypatch.setenv("WOOF_OFFLINE", "1")
    for k in ("WOOF_GFS_FIX_DIR", "WOOF_GFS_RADIATION_URL_BASE"):
        monkeypatch.delenv(k, raising=False)

    manifest = grf.load_radiation_fix_manifest()
    needed = set(grf._CORE_RADIATION_FILES) | {"co2historicaldata_2024.txt"}
    fake_rad = []
    for e in manifest["radiation_files"]:
        row = dict(e)
        if row["runtime_name"] in needed:
            payload = f"mock-{row['runtime_name']}".encode()
            (override / row["runtime_name"]).write_bytes(payload)
            row["bytes"] = len(payload)
            row["sha256"] = hashlib.sha256(payload).hexdigest()
        fake_rad.append(row)
    fake_manifest = dict(manifest, radiation_files=fake_rad, photochem_files=[], merra2_files=[])
    monkeypatch.setattr(grf, "load_radiation_fix_manifest", lambda path=None: fake_manifest)

    # Succeeds offline even though co2historicaldata_2020..2023, 2025, and co2monthlycyc.txt are absent!
    resolved = grf.ensure_radiation_data_dir(year=2024)
    assert Path(resolved) == override.resolve()

    staged = grf.stage_gfs_v17_fix_files(months=(), year=2024, include_photochem=False)
    assert {p.name for p in staged["radiation"]} == needed

    # Corruption of a present file inside the partial override is still refused naming file, URL, cache, env var
    (override / "co2historicaldata_2024.txt").write_bytes(b"corrupt")
    with pytest.raises(ValueError) as bad:
        grf.ensure_radiation_data_dir(year=2024)
    msg = str(bad.value)
    assert "co2historicaldata_2024.txt" in msg and "WOOF_GFS_RADIATION_DATA" in msg


def test_gfs_v17_bindings_radiation_never_passes_none_or_packaged_dir_to_gfs_radiation(tmp_path, monkeypatch):
    """Regression guard (07:27Z G-f7b): once tables leave recast-woof-data, GfsV17Bindings.radiation() must pass
    the resolved fetch-cache (or override) dir into GfsRadiation so gfs_radiation._pinned() never calls
    table_path('gfs-radiation', ...)."""
    from woof import data_assets, tables
    from woof.core import gfs_radiation as gr
    from woof.core import gfs_v17_bind

    cache_dir = tmp_path / "cache" / "gfs_v17"
    cache_dir.mkdir(parents=True)
    (cache_dir / "rrtmgp-data-lw-g128-210809.nc").write_bytes(b"placeholder")   # _pinned resolves what is there
    monkeypatch.setenv("WOOF_GFS_RADIATION_SKIP_VERIFY", "1")
    monkeypatch.setattr(grf, "ensure_radiation_data_dir", lambda explicit=None, **k: str(cache_dir))
    monkeypatch.setattr(tables, "table_path", lambda *a, **k: pytest.fail("table_path must not be called"))

    seen = []

    class FakeGfsRadiation:
        def __init__(self, nlay, precision="double", data_dir=None):
            seen.append(data_dir)
            assert data_dir is not None
            assert Path(data_dir).resolve() != Path(str(data_assets.data_path("rrtmgp/gfs_v17"))).resolve()
            # Prove untouched gfs_radiation._pinned() takes the explicit-folder branch cleanly
            assert Path(gr._pinned(data_dir, "rrtmgp-data-lw-g128-210809.nc")).parent == Path(data_dir)

    monkeypatch.setattr(gr, "GfsRadiation", FakeGfsRadiation)
    b = gfs_v17_bind.GfsV17Bindings(ncol=4, nlev=10, numerics="fast", radiation_data=None)
    b.radiation()
    assert seen == [str(cache_dir)]
