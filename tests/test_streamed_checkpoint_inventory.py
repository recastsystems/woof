"""Output scratch cannot prevent a production streamed checkpoint."""
import numpy as np
import pytest

from woof.io import restart
from tilestream import physics_inventory, restart_stream


class ReachedValidatedHeader(Exception):
    pass


@pytest.mark.parametrize("mode", ["complete", "output_scratch", "missing_state", "unknown_scratch"])
def test_streamed_checkpoint_classifies_extra_output_without_dropping_state(monkeypatch, tmp_path, mode):
    value = np.zeros((2, 2), dtype=np.float32)
    arrays = {"state/thp": value}
    if mode == "output_scratch":
        arrays["scratch/refl_10cm"] = value.copy()
    elif mode == "missing_state":
        arrays = {"scratch/refl_10cm": value.copy()}
    elif mode == "unknown_scratch":
        arrays["scratch/unclassified_future_carrier"] = value.copy()
    monkeypatch.setattr(physics_inventory, "carrier_manifest", lambda state: {"state/thp": value})

    # The held reflectivity is checkpointed beside the state: the REFD_MAX
    # windows read it on the first step after a frame
    # (restart.HELD_OUTPUT_SCRATCH_SLOTS).  An unknown slot still refuses.
    members = ({"state/thp", "scratch/refl_10cm"} if mode == "output_scratch"
               else {"state/thp"})

    def inspect_header(setup, template, stored, elapsed):
        assert set(stored) == members
        raise ReachedValidatedHeader

    monkeypatch.setattr(restart_stream, "domain_header_view", inspect_header)
    expected = (restart_stream.RestartRefused if mode == "missing_state"
                else restart.RestartManifestError if mode == "unknown_scratch"
                else ReachedValidatedHeader)
    with pytest.raises(expected):
        restart_stream.write_streamed_restart(
            tmp_path / "restart.npz", arrays, object(), setup=object(),
            template_state=object(), scalars={"elapsed_seconds": 0.0}, check_pinned=False)
    assert not (tmp_path / "restart.npz").exists()


def test_streamed_checkpoint_uses_domain_lightning_ratio(monkeypatch, tmp_path):
    from woof.core.gsd_diagnostics import domain_lightning_threat_host

    ltg1 = np.array([[2., 40.], [1., 1.]], dtype=np.float32)
    ltg2 = np.array([[80., 2.], [1., 20.]], dtype=np.float32)
    local_threat = np.column_stack([
        domain_lightning_threat_host(ltg1[:, i], ltg2[:, i]) for i in range(2)
    ])
    arrays = {"scratch/ltg1_max": ltg1, "scratch/ltg2_max": ltg2,
              "scratch/ltg3_max": local_threat.copy()}
    expected = domain_lightning_threat_host(ltg1, ltg2)
    assert not np.array_equal(local_threat, expected)
    monkeypatch.setattr(physics_inventory, "carrier_manifest", lambda state: arrays)

    def inspect_header(setup, template, stored, elapsed):
        np.testing.assert_array_equal(stored["scratch/ltg3_max"], expected)
        raise ReachedValidatedHeader

    monkeypatch.setattr(restart_stream, "domain_header_view", inspect_header)
    with pytest.raises(ReachedValidatedHeader):
        restart_stream.write_streamed_restart(
            tmp_path / "restart.npz", arrays, object(), setup=object(),
            template_state=object(), scalars={"elapsed_seconds": 0.0}, check_pinned=False)
    np.testing.assert_array_equal(arrays["scratch/ltg3_max"], local_threat)
