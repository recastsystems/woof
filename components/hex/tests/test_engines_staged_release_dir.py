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
