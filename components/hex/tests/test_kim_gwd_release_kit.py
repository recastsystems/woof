"""Release-kit manifest & deterministic staging tests for kim-gwd static (Item #8b)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from woof.hex import kim_gwd_static as kim


def test_kim_gwd_manifest_pins_standard_global_meshes():
    m = kim.load_manifest()
    assert m["schema"] == kim.MANIFEST_SCHEMA
    assert m["recipe"] == "kim2026"
    by_name = {row["mesh_name"]: row for row in m["meshes"]}
    assert set(by_name) >= {"x1.40962", "x1.163842", "x1.2621442"}
    for row in by_name.values():
        assert len(row["mesh_sha256"]) == 64
        assert len(row["output_sha256"]) == 64
        assert row["bytes"] > 0
        assert row["filename"] == f"mesh-{row['mesh_sha256'][:24]}.gwd-kim2026.nc"


def test_ensure_finds_pinned_static_in_env_dir_without_receipt_or_builder(tmp_path, monkeypatch):
    mesh = tmp_path / "x1.test.grid.nc"
    mesh.write_bytes(b"mock-mesh-bytes")
    digest = kim.mesh_digest(mesh)
    payload = b"mock-kim2026-static-netcdf"
    out_sha = hashlib.sha256(payload).hexdigest()
    filename = f"mesh-{digest[:24]}.gwd-kim2026.nc"

    fake_manifest = {
        "schema": kim.MANIFEST_SCHEMA,
        "meshes": [{
            "mesh_name": "x1.test",
            "mesh_sha256": digest,
            "filename": filename,
            "bytes": len(payload),
            "output_sha256": out_sha,
        }],
    }
    monkeypatch.setattr(kim, "load_manifest", lambda path=None: fake_manifest)
    monkeypatch.setattr(kim, "build", lambda *a, **k: pytest.fail("build should not run when pinned static exists"))

    env_dir = tmp_path / "staged-kim"
    env_dir.mkdir()
    (env_dir / filename).write_bytes(payload)
    monkeypatch.setenv(kim.STATIC_DIR_ENV, str(env_dir))
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.delenv(kim.URL_BASE_ENV, raising=False)

    found = kim.ensure(mesh)
    assert found == env_dir / filename


def test_ensure_stages_from_url_base_and_writes_receipt(tmp_path, monkeypatch):
    mesh = tmp_path / "x1.test.grid.nc"
    mesh.write_bytes(b"mock-mesh-bytes-2")
    digest = kim.mesh_digest(mesh)
    payload = b"mock-kim2026-static-from-mirror"
    out_sha = hashlib.sha256(payload).hexdigest()
    filename = f"mesh-{digest[:24]}.gwd-kim2026.nc"

    fake_manifest = {
        "schema": kim.MANIFEST_SCHEMA,
        "meshes": [{
            "mesh_name": "x1.test",
            "mesh_sha256": digest,
            "filename": filename,
            "bytes": len(payload),
            "output_sha256": out_sha,
        }],
    }
    monkeypatch.setattr(kim, "load_manifest", lambda path=None: fake_manifest)
    monkeypatch.setattr(kim, "build", lambda *a, **k: pytest.fail("build should not run when URL base stages"))

    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / filename).write_bytes(payload)
    cache_root = tmp_path / "cache"
    monkeypatch.delenv(kim.STATIC_DIR_ENV, raising=False)
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(cache_root))
    monkeypatch.setenv(kim.URL_BASE_ENV, str(mirror))

    staged = kim.ensure(mesh)
    assert staged == cache_root / "kim-gwd" / filename
    assert staged.read_bytes() == payload
    receipt = json.loads(staged.with_name(staged.name + ".json").read_text(encoding="utf-8"))
    assert receipt["output_sha256"] == out_sha
    assert receipt["mesh_sha256"] == digest


def test_forecast_args_select_kim_includes_gfs_v17():
    assert kim.forecast_args_select_kim(["--physics-suite", "gfs_v17"]) is True
    assert kim.forecast_args_select_kim(["--physics-suite=gfs_v17"]) is True


def test_gfs_v17_start_stages_all_fix_files_and_merra2_into_gpuwm_cache(tmp_path, monkeypatch):
    from woof.core import gfs_radiation_fix as grf
    from woof.hex import gfs_v17_start as gs

    cache_root = tmp_path / "empty-gpuwm-cache"
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    monkeypatch.setenv("WOOF_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path / "empty-hex-cache"))
    for k in ("WOOF_GFS_RADIATION_DATA", "WOOF_GFS_PHOTOCHEM_DIR", "WOOF_GFS_MERRA2_DIR",
              "WOOF_GFS_FIX_DIR", "WOOF_OFFLINE"):
        monkeypatch.delenv(k, raising=False)

    def mk(name, payload, month=None):
        (mirror / name).write_bytes(payload)
        row = {"runtime_name": name, "aliases": [], "tier": "fetched", "bytes": len(payload),
               "sha256": hashlib.sha256(payload).hexdigest(), "noaa_key": name,
               "url": f"https://noaa-nws-global-pds.s3.amazonaws.com/{name}"}
        if month is not None:
            row["month"] = month
        return row

    fake_manifest = {
        "schema": grf.GFS_RADIATION_MANIFEST_SCHEMA,
        "wheel_files": [],
        "radiation_files": [mk("rrtmgp-data-lw-g128-210809.nc", b"lw")],
        "photochem_files": [mk("ozprdlos_2015_new_sbuvO3_tclm15_nuchem.f77", b"oz")],
        "merra2_files": [mk("merra2.aerclim.2003-2014.m05.nc", b"m5", 5),
                         mk("merra2.aerclim.2003-2014.m06.nc", b"m6", 6)],
    }
    monkeypatch.setattr(grf, "load_radiation_fix_manifest", lambda path=None: fake_manifest)
    monkeypatch.setenv("WOOF_GFS_RADIATION_URL_BASE", str(mirror))

    paths = gs.stage_gfs_v17_fix_files("2024-05-21T00:00:00Z")
    assert [p.name for p in paths] == [
        "rrtmgp-data-lw-g128-210809.nc",
        "ozprdlos_2015_new_sbuvO3_tclm15_nuchem.f77",
        "merra2.aerclim.2003-2014.m05.nc",
        "merra2.aerclim.2003-2014.m06.nc",
    ]
    assert all(p.parent == cache_root / "gfs_v17" for p in paths)


def test_kim_build_fetches_engine_rw_mpas_static_on_demand_when_bundled_lacks_recipe(tmp_path, monkeypatch):
    import os
    import stat
    from woof import bridges as gpuwm_bridges
    from woof.hex import engines

    if os.name != "posix":
        pytest.skip("shell stubs")
    old = tmp_path / "bundled_rw_mpas_static"
    old.write_text("#!/bin/sh\necho '--grid --out'\n", encoding="utf-8")
    old.chmod(old.stat().st_mode | stat.S_IXUSR)

    staged_holder: list[Path] = []

    def fake_fetch_on_demand(name: str) -> bool:
        assert name == "rw_mpas_static"
        new = tmp_path / "fetched_rw_mpas_static"
        new.write_text("#!/bin/sh\necho '--grid --out --gwd-recipe kim2026 --gwd-only'\n", encoding="utf-8")
        new.chmod(new.stat().st_mode | stat.S_IXUSR)
        staged_holder.append(new)
        return True

    monkeypatch.setattr(engines, "resolve", lambda spec, explicit=None: old)
    monkeypatch.setattr(engines, "gpuwm_candidates", lambda spec: tuple(staged_holder) if staged_holder else (old,))
    monkeypatch.setattr(engines, "_directory_candidates", lambda spec: tuple(staged_holder))
    monkeypatch.setattr(gpuwm_bridges, "fetch_on_demand", fake_fetch_on_demand)
    monkeypatch.setattr(gpuwm_bridges, "find_artifact", lambda env, name, **k: staged_holder[0] if staged_holder else None)

    seen_argv = []
    real_run = kim.subprocess.run

    def fake_run(argv, *args, **kwargs):
        if "--help" in argv:
            return real_run(argv, *args, **kwargs)
        seen_argv.append(list(map(str, argv)))
        return type("R", (), {"returncode": 9, "stdout": "", "stderr": "stub"})()

    monkeypatch.setattr(kim.subprocess, "run", fake_run)
    with pytest.raises(kim.KimGwdStaticError, match="exited 9"):
        kim.build(tmp_path / "grid.nc", tmp_path / "out.nc")
    assert staged_holder and seen_argv and seen_argv[-1][0] == str(staged_holder[0])
    assert "--gwd-recipe" in seen_argv[-1]


def test_kim_build_does_not_swallow_fetch_on_demand_exceptions(tmp_path, monkeypatch):
    import os
    import stat
    from woof import bridges as gpuwm_bridges
    from woof.hex import engines

    if os.name != "posix":
        pytest.skip("shell stubs")
    old = tmp_path / "bundled_rw_mpas_static"
    old.write_text("#!/bin/sh\necho '--grid --out'\n", encoding="utf-8")
    old.chmod(old.stat().st_mode | stat.S_IXUSR)

    monkeypatch.setattr(engines, "resolve", lambda spec, explicit=None: old)
    monkeypatch.setattr(engines, "gpuwm_candidates", lambda spec: (old,))

    def boom(name: str) -> bool:
        raise RuntimeError("bridge fetch exploded loudly")

    monkeypatch.setattr(gpuwm_bridges, "fetch_on_demand", boom)
    with pytest.raises(RuntimeError, match="bridge fetch exploded loudly"):
        kim.build(tmp_path / "grid.nc", tmp_path / "out.nc")


def test_kim_build_reports_exact_cause_when_fetch_on_demand_returns_false(tmp_path, monkeypatch):
    import os
    import stat
    from woof import bridges as gpuwm_bridges
    from woof.hex import engines

    if os.name != "posix":
        pytest.skip("shell stubs")
    old = tmp_path / "bundled_rw_mpas_static"
    old.write_text("#!/bin/sh\necho '--grid --out'\n", encoding="utf-8")
    old.chmod(old.stat().st_mode | stat.S_IXUSR)

    monkeypatch.setattr(engines, "resolve", lambda spec, explicit=None: old)
    monkeypatch.setattr(engines, "gpuwm_candidates", lambda spec: (old,))
    monkeypatch.setattr(gpuwm_bridges, "fetch_on_demand", lambda name: False)

    # Case 1: fetch attempted and failed with HTTP 404 URL recorded in on_demand_failure
    url = "https://bridges.example.invalid/releases/download/v3.0.8/gpuwm-bridges-v3.0.8-linux-x86_64.zip"
    monkeypatch.setattr(
        gpuwm_bridges,
        "on_demand_failure",
        lambda name: f"staging it from this release's bundle failed (HTTP 404 for {url})",
    )
    with pytest.raises(kim.KimGwdStaticError) as exc_404:
        kim.build(tmp_path / "grid.nc", tmp_path / "out.nc")
    msg_404 = str(exc_404.value)
    assert "has no --gwd-recipe" in msg_404
    assert "HTTP 404" in msg_404 and url in msg_404

    # Case 2: fetch not attempted (on_demand_failure is None, e.g. git checkout with tools/rustwx + release=null)
    monkeypatch.setattr(gpuwm_bridges, "on_demand_failure", lambda name: None)
    monkeypatch.setattr(gpuwm_bridges, "sources_present", lambda crate="tools/rustwx": True)
    with pytest.raises(kim.KimGwdStaticError) as exc_none:
        kim.build(tmp_path / "grid.nc", tmp_path / "out.nc")
    msg_none = str(exc_none.value)
    assert "has no --gwd-recipe" in msg_none
    assert "on-demand bridge fetch not attempted" in msg_none
    assert "on_demand_fetch_offered=False" in msg_none


def _old_builder(tmp_path):
    import stat
    old = tmp_path / "bundled_rw_mpas_static"
    old.write_text("#!/bin/sh\necho '--grid --out'\n", encoding="utf-8")
    old.chmod(old.stat().st_mode | stat.S_IXUSR)
    return old


def test_fresh_install_refusal_names_the_file_and_the_fetch_command(tmp_path, monkeypatch):
    """A fresh install (no builder with the recipe, the release bundle not reachable) stops with the file's name,
    the one command that fetches its builder, and that command's offline form."""
    import os
    from woof import bridges as gpuwm_bridges
    from woof.hex import engines

    if os.name != "posix":
        pytest.skip("shell stubs")
    old = _old_builder(tmp_path)
    monkeypatch.setattr(engines, "resolve", lambda spec, explicit=None: old)
    monkeypatch.setattr(engines, "gpuwm_candidates", lambda spec: (old,))
    monkeypatch.setattr(gpuwm_bridges, "fetch_on_demand", lambda name: False)
    monkeypatch.setattr(gpuwm_bridges, "on_demand_failure", lambda name: "staging it failed (HTTP Error 404)")
    out = tmp_path / "cache" / "kim-gwd" / "mesh-0123456789abcdef01234567.gwd-kim2026.nc"
    with pytest.raises(kim.KimGwdStaticError) as refused:
        kim.build(tmp_path / "grid.nc", out)
    text = str(refused.value)
    assert out.name in text and str(out.parent) in text
    assert "woof fetch-bridges --partial --artifact rw_mpas_static\n" in text
    assert "woof fetch-bridges --partial --artifact rw_mpas_static --from DIR" in text
    assert "gpuwm-bridges-v" in text and ".zip" in text
    assert kim.STATIC_DIR_ENV in text and "WOOF_HEX_RW_MPAS_STATIC" in text
    assert "HTTP Error 404" in text
    assert not out.exists()


def test_no_builder_anywhere_still_tries_the_fetch_and_names_the_file(tmp_path, monkeypatch):
    """With no rw_mpas_static on the ladder at all the door used to stop on the ladder's text before the fetch was
    tried; now the fetch is tried and the refusal is the same one, with the ladder beneath it."""
    from woof import bridges as gpuwm_bridges
    from woof.hex import engines

    tried = []

    def refuse(spec, explicit=None):
        raise engines.EngineRefusal("rw_mpas_static: not found on the ladder")

    monkeypatch.setattr(engines, "resolve", refuse)
    monkeypatch.setattr(engines, "gpuwm_candidates", lambda spec: ())
    monkeypatch.setattr(gpuwm_bridges, "fetch_on_demand", lambda name: tried.append(name) or False)
    monkeypatch.setattr(gpuwm_bridges, "on_demand_failure", lambda name: "offline")
    out = tmp_path / "mesh-x.gwd-kim2026.nc"
    with pytest.raises(kim.KimGwdStaticError) as refused:
        kim.build(tmp_path / "grid.nc", out)
    text = str(refused.value)
    assert tried == ["rw_mpas_static"]
    assert "no rw_mpas_static was found" in text and out.name in text
    assert "woof fetch-bridges --partial --artifact rw_mpas_static" in text
    assert "not found on the ladder" in text


def test_a_set_cache_root_never_reads_the_home_cache(tmp_path, monkeypatch):
    """WOOF_HEX_CACHE_ROOT says where the file lives; a verified copy in the home cache is not read behind it
    (a prebuilt copy elsewhere is named by WOOF_HEX_KIM_GWD_DIR)."""
    mesh = tmp_path / "x1.test.grid.nc"
    mesh.write_bytes(b"mock-mesh-bytes-3")
    digest = kim.mesh_digest(mesh)
    payload = b"mock-kim2026-static-in-home"
    filename = f"mesh-{digest[:24]}.gwd-kim2026.nc"
    fake_manifest = {"schema": kim.MANIFEST_SCHEMA, "meshes": [{
        "mesh_name": "x1.test", "mesh_sha256": digest, "filename": filename, "bytes": len(payload),
        "output_sha256": hashlib.sha256(payload).hexdigest()}]}
    monkeypatch.setattr(kim, "load_manifest", lambda path=None: fake_manifest)
    home = tmp_path / "home"
    (home / ".cache" / "woof hex" / "kim-gwd").mkdir(parents=True)
    (home / ".cache" / "woof hex" / "kim-gwd" / filename).write_bytes(payload)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("WOOF_HEX_CACHE_ROOT", str(tmp_path / "cache"))
    for name in (kim.STATIC_DIR_ENV, kim.URL_BASE_ENV):
        monkeypatch.delenv(name, raising=False)

    def refuse(mesh_file, out, geog=None, *, log=None):
        raise kim.KimGwdStaticError(kim.missing_builder_text(out, None))

    monkeypatch.setattr(kim, "build", refuse)
    with pytest.raises(kim.KimGwdStaticError, match="no rw_mpas_static was found"):
        kim.ensure(mesh, tmp_path)
    assert not (tmp_path / "cache" / "kim-gwd" / filename).exists()


def test_the_stop_is_a_door_refusal_printed_without_a_traceback(tmp_path, monkeypatch, capsys):
    """The console door prints a refusal's sentence and exits 2; a bare RuntimeError reached a fresh install's
    user as a traceback, recorded by the global door as failed instead of refused."""
    from woof.hex.errors import MpasPortError

    assert issubclass(kim.KimGwdStaticError, MpasPortError)
    mesh = tmp_path / "x1.test.grid.nc"
    mesh.write_bytes(b"mock-mesh-bytes-4")

    def refuse(mesh_file, geog=None, *, log=None):
        raise kim.KimGwdStaticError(kim.missing_builder_text(tmp_path / "mesh-x.gwd-kim2026.nc", None))

    monkeypatch.setattr(kim, "ensure", refuse)
    assert kim.main(["--mesh", str(mesh)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("woof hex: the KIM drag") and "Traceback" not in err
    assert "woof fetch-bridges --partial --artifact rw_mpas_static" in err


def test_a_netcdf_mesh_whose_read_fails_is_refused_naming_the_read_error(tmp_path, monkeypatch):
    """A full temp folder made the grid read raise NetcdfDecodeError; mesh_digest keyed the grid by its bytes, and the
    statistics beside it were refused as another mesh's ('Move that file away') while the read error never showed."""
    import tempfile

    import woof.netcdf_bridge as bridge
    from woof.hex.errors import MpasPortError
    from woof.hex.ugwp_oro import UgwpOroError

    mesh = tmp_path / "x1.40962.grid.nc"
    mesh.write_bytes(b"CDF\x02" + b"\0" * 64)

    def full(path, *a, **k):
        raise bridge.NetcdfDecodeError("write /tmp/rw_netcdf-1: No space left on device")

    monkeypatch.setattr(bridge, "open_dataset", full)
    with pytest.raises(kim.KimGwdStaticError, match="No space left on device") as caught:
        kim.mesh_digest(mesh)
    assert tempfile.gettempdir() in str(caught.value) and str(mesh) in str(caught.value)
    other = tmp_path / "not-netcdf.bin"
    other.write_bytes(b"mock-mesh-bytes")
    assert kim.mesh_digest(other) == hashlib.sha256(b"mock-mesh-bytes").hexdigest()
    # the console prints an MpasPortError's sentence and exits 2 (no traceback)
    assert issubclass(UgwpOroError, MpasPortError) and issubclass(kim.KimGwdStaticError, MpasPortError)


def test_two_runs_that_build_the_same_mesh_file_at_once_both_finish(tmp_path, monkeypatch):
    """Two first runs on one machine build the same cached file together: one temporary name between them made the
    second stop with "No such file or directory" when the first had moved the file into place."""
    import os
    import stat
    import threading
    from woof.hex import engines

    if os.name != "posix":
        pytest.skip("shell stubs")
    exe = tmp_path / "rw_mpas_static"
    exe.write_text("""#!/bin/sh
case "$1" in --help) echo "--gwd-recipe"; exit 0;; esac
while [ $# -gt 0 ]; do case "$1" in --out) out=$2; shift;; --receipt) rec=$2; shift;; esac; shift; done
: > "$STARTED/$$"
n=0; while [ "$(ls "$STARTED" | wc -l)" -lt 2 ] && [ $n -lt 200 ]; do sleep 0.05; n=$((n+1)); done
echo field > "$out"; echo "{}" > "$rec"; sleep 0.3
""", encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    (tmp_path / "started").mkdir()
    monkeypatch.setenv("STARTED", str(tmp_path / "started"))
    monkeypatch.setattr(engines, "resolve", lambda spec, explicit=None: exe)
    monkeypatch.setattr(kim, "mesh_digest", lambda mesh: "0" * 64)
    out, ends = tmp_path / "cache" / "mesh-x.gwd-kim2026.nc", []

    def run():
        try:
            ends.append(kim.build(tmp_path / "grid.nc", out, log=lambda text: None)["output_sha256"])
        except Exception as error:
            ends.append(error)

    both = [threading.Thread(target=run) for _ in range(2)]
    for thread in both:
        thread.start()
    for thread in both:
        thread.join()
    assert ends == [hashlib.sha256(b"field\n").hexdigest()] * 2, ends
    assert sorted(f.name for f in out.parent.iterdir()) == [out.name, out.name + ".json"]
