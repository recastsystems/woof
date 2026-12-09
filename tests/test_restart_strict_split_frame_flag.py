"""The strict-numerics split frame flag is classified for the restart manifest.

Under GPUWM_WRF_EXACT=1 a streamed (split) domain's state carries
``_wrf_history_has_children``, set from the tree before every history frame
(woof/core/model.py) and read by that frame.  It was in no class of
``woof.io.restart.classify_state_attr``, so every strict split forecast of
the 3 km case on 3.0.11 ended in RestartManifestError ("DomainState attribute
'_wrf_history_has_children' is not classified") at its final full-state
health check, after its history was written.

THE BREAKAGE THIS PINS: that refusal.  It is a host flag rebuilt before each
frame, so it is infrastructure, never a checkpoint member.

With the flag classified, the same runs reached the end-of-run seal and
stopped there ("the sealed prepared cache records a different setup
fingerprint than the streamed boundaries reproduce"): the ranked builder never
bound the preparation's base theta, so the setup fingerprint hashed the strict
T carrier's 300 K.  The last two tests pin that binding on both store-built
roads.
"""
from types import SimpleNamespace

import numpy as np


def test_the_frame_flag_is_infrastructure():
    from woof.io.restart import classify_state_attr

    assert classify_state_attr("_wrf_history_has_children") == "infra"


def test_a_store_built_domain_binds_the_preparations_base_theta():
    from woof.core.streaming import bind_original_setup_thb

    base = SimpleNamespace(thb=np.full((3, 2, 2), 301.5, np.float64))
    strict = SimpleNamespace(template=SimpleNamespace(_setup_thb=np.zeros(3)), base=base)
    owner = SimpleNamespace()
    bind_original_setup_thb(owner, strict)
    assert owner._original_setup_thb.dtype == np.float32
    assert np.array_equal(owner._original_setup_thb, base.thb.astype(np.float32))
    plain = SimpleNamespace(template=SimpleNamespace(), base=base)
    other = SimpleNamespace()
    bind_original_setup_thb(other, plain)
    assert not hasattr(other, "_original_setup_thb")
    no_base = SimpleNamespace(template=SimpleNamespace(_setup_thb=np.zeros(3)))
    bind_original_setup_thb(other, no_base)
    assert not hasattr(other, "_original_setup_thb")


def test_both_store_built_roads_bind_it():
    """The resident-slab road and the ranked (split) road both hand their domain the
    preparation's base theta; the ranked road did not, and every strict split run stopped at
    the seal."""
    import inspect
    from woof.core import streaming
    for builder in (streaming.store_domain_builder, streaming.ranked_domain_builder):
        assert "bind_original_setup_thb(" in inspect.getsource(builder), builder.__name__


def test_a_state_carrying_the_flag_has_a_manifest_without_it():
    from woof.io.restart import state_manifest

    state = SimpleNamespace(u=np.zeros((2, 3, 4), np.float32),
                            _wrf_history_has_children=False)
    manifest = state_manifest(state)
    assert "state/u" in manifest
    assert not any("_wrf_history_has_children" in key for key in manifest)
