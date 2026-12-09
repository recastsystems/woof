"""Phase-one step receipts name the woof tree the run imports, not the 10 Aug pin.

THE BREAKAGE THIS PREVENTS (woof hex 0.7.1 seal, 3 Dec 2026, the WOOF-ArWen route on gpuwm 3.0.9 from PyPI): all 60 step
receipts stated arwen_commit fa35bfbd and the static source manifest (gf.py 4e4e200c, gf.cu bc8b3014, ...), none of
which were the files that ran; the run's own arwen_pre_kernel_cache_pin recorded the 3.0.9 bytes.  CPU tier.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from woof.hex import config_v841, engine_pin
from woof.hex.config_v841 import (
    V841_ARWEN_PINNED_BUILD_COMMIT as V841_ARWEN_BUILD_COMMIT,
    V841_ARWEN_PINNED_SOURCE_MANIFEST as V841_ARWEN_SOURCE_MANIFEST,
    V841MpasColumnPhysicsConfig,
)
from woof.hex.cuda_physics_v841 import CudaPhaseOneExecutionProvenanceV841


@pytest.fixture
def moved_tree(tmp_path, monkeypatch):
    for relative, _pinned in V841_ARWEN_SOURCE_MANIFEST:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"bytes of {relative} in a newer engine\n")
    config_v841._phase_one_identity_at.cache_clear()
    monkeypatch.setattr(config_v841, "_gpuwm_root", lambda: tmp_path)
    yield tmp_path
    config_v841._phase_one_identity_at.cache_clear()


def test_the_identity_is_the_bytes_found_and_the_commit_the_engine_pin_records(moved_tree):
    commit, manifest = config_v841.arwen_phase_one_identity()
    assert commit == engine_pin.UNMEASURED_BUILD_COMMIT != V841_ARWEN_BUILD_COMMIT
    assert manifest == tuple(
        (relative, hashlib.sha256((moved_tree / relative).read_bytes()).hexdigest())
        for relative, _pinned in V841_ARWEN_SOURCE_MANIFEST)
    assert manifest != V841_ARWEN_SOURCE_MANIFEST


def test_config_and_step_provenance_carry_the_found_identity_and_agree(moved_tree):
    commit, manifest = config_v841.arwen_phase_one_identity()
    config = V841MpasColumnPhysicsConfig()
    assert (config.phase1_arwen_commit, config.phase1_source_manifest) == (commit, manifest)
    config.validate()
    provenance = CudaPhaseOneExecutionProvenanceV841.arwen_gwd_off(aggregate_executed=True)
    assert (provenance.arwen_commit, provenance.source_manifest) == (commit, manifest)


def test_a_receipt_naming_the_old_pin_on_moved_bytes_is_refused(moved_tree):
    good = CudaPhaseOneExecutionProvenanceV841.arwen_gwd_off(aggregate_executed=True)
    from dataclasses import replace
    with pytest.raises(ValueError, match="arwen_commit changed"):
        replace(good, arwen_commit=V841_ARWEN_BUILD_COMMIT)


def test_with_no_gpuwm_tree_the_measured_pin_is_named(monkeypatch):
    monkeypatch.setattr(config_v841, "_gpuwm_root", lambda: None)
    assert config_v841.arwen_phase_one_identity() == (V841_ARWEN_BUILD_COMMIT, V841_ARWEN_SOURCE_MANIFEST)


def test_the_names_the_step_provenance_imports_resolve_to_the_found_identity(moved_tree):
    """cuda_physics_v841 imports V841_ARWEN_BUILD_COMMIT and V841_ARWEN_SOURCE_MANIFEST where it builds and checks
    a step's provenance; the engine pins that file's bytes, so the names resolve here instead."""
    from woof.hex.config_v841 import V841_ARWEN_BUILD_COMMIT as found_commit
    from woof.hex.config_v841 import V841_ARWEN_SOURCE_MANIFEST as found_manifest
    assert (found_commit, found_manifest) == config_v841.arwen_phase_one_identity()
