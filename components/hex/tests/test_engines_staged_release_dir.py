"""0.7.6 walk: `woof fetch-bridges` staged rw_soundings where the hex ladder never read it."""

from __future__ import annotations

import pytest

from woof.hex import engines

bridges = pytest.importorskip("woof.bridges")


def test_a_bundled_artifact_is_found_in_the_installed_release_staging_folder(tmp_path, monkeypatch):
    staged = tmp_path / "bridges" / "v3.0.14-abcdef"
    monkeypatch.setattr(bridges, "default_bridge_dir", lambda: staged)
    monkeypatch.setattr(engines, "gpuwm_bundles", lambda spec: True)
    candidates = engines.gpuwm_candidates(engines.SOUNDINGS)
    assert staged / engines.executable_name("rw_soundings") in candidates
    assert str(staged) in engines.remedy(engines.SOUNDINGS)


def test_an_artifact_the_release_does_not_bundle_is_not_looked_for_there(tmp_path, monkeypatch):
    staged = tmp_path / "bridges" / "v3.0.14-abcdef"
    monkeypatch.setattr(bridges, "default_bridge_dir", lambda: staged)
    monkeypatch.setattr(engines, "gpuwm_bundles", lambda spec: False)
    assert not any(staged in path.parents for path in engines.gpuwm_candidates(engines.SOUNDINGS))


@pytest.mark.parametrize("spec", [engines.MESH, engines.STATIC], ids=lambda s: s.name)
@pytest.mark.parametrize("place", ["woof", "PATH"])
def test_an_older_mesh_program_is_refused_by_name_not_used(tmp_path, monkeypatch, spec, place):
    """gpuwm 3.0.19's programs would run, and make the old mesh or the old terrain without a word."""
    import json
    from pathlib import Path
    pins = json.loads((Path(engines.__file__).parent / "data/engine-bridges.json").read_text(encoding="utf-8"))
    words = pins["bridges"][spec.name]["required_markers"]
    program = tmp_path / engines.executable_name(spec.name)
    program.write_bytes(b"\\x7fELF " + words[0].encode())                  # what the older builds already hold
    program.chmod(0o755)
    for name in (*spec.env_names, spec.gpuwm_env):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(engines, "bundled_candidate", lambda _, **__: tmp_path / "none")
    monkeypatch.setattr(engines, "gpuwm_candidates", lambda _, **__: (program,) if place == "woof" else ())
    monkeypatch.setattr(engines, "_fetch_on_demand", lambda _, **__: False)
    monkeypatch.setattr(engines.shutil, "which", lambda _: str(program) if place == "PATH" else None)
    with pytest.raises(engines.EngineRefusal) as refusal:
        engines._find(spec)
    assert spec.name in str(refusal.value) and "older build" in str(refusal.value) and str(program) in str(refusal.value)
    assert engines.locate(spec)[0] is None and "older build" in engines.locate(spec)[1]
    program.write_bytes(b"\\x7fELF " + " ".join(words).encode())           # this release's build is used
    assert engines._find(spec) == program and engines.locate(spec)[0] == program
    program.write_bytes(b"\\x7fELF")
    monkeypatch.setenv(spec.env_names[0], str(program))                    # a build the user names is the user's choice
    assert engines._find(spec) == program
