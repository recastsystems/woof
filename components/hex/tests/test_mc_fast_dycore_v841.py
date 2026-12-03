"""Unit tests for multi-card fast dycore eligibility gates and edge-case preflights."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from woof.hex.cuda_driver_fast_v841 import (
    _fast_halo_exchanger_admitted,
    _fast_transport_preflight_ok,
)
from woof.hex.cuda_acoustic_fast_v841 import advance_acoustic_stage_fast_v841
from woof.hex.cuda_transport_fast_v841 import _stage12_target_weight
from woof.hex.partition_executor_v841 import HaloExchanger
from woof.hex.partition_samehost_v841 import SameHostHaloExchanger


class _FakeLtsExchanger(HaloExchanger):
    pass


class _FakeObservingExchanger:
    def round_acoustic(self, acoustic, *, interior_work=None):
        pass


def test_halo_exchanger_admission_only_admits_none_or_exact_ordinary_classes():
    assert _fast_halo_exchanger_admitted(None) is True
    assert _fast_halo_exchanger_admitted(object.__new__(HaloExchanger)) is True
    assert _fast_halo_exchanger_admitted(object.__new__(SameHostHaloExchanger)) is True
    assert _fast_halo_exchanger_admitted(object.__new__(_FakeLtsExchanger)) is False
    assert _fast_halo_exchanger_admitted(_FakeObservingExchanger()) is False


def _dummy_driver(*, hx=None, order=3, monotonic=True, pd=False, regional=None):
    return SimpleNamespace(
        regional_v841=regional,
        halo_exchanger_v841=hx,
        config=SimpleNamespace(
            config_monotonic=monotonic,
            config_positive_definite=pd,
            config_time_integration_order=order,
        ),
    )


def _dummy_schedule(n=3):
    return SimpleNamespace(stages=[SimpleNamespace(large_timestep=60.0) for _ in range(n)])


def test_fast_transport_preflight_single_and_multicard():
    scalars = np.zeros((10, 55, 8), dtype=np.float32)
    sched = _dummy_schedule(3)

    # Single card accepted
    assert _fast_transport_preflight_ok(
        _dummy_driver(hx=None), scalar_schedule=sched, outer_scalars=scalars, scalar_source=None
    )

    # Single tracer (<2) rejected cleanly to baseline
    assert not _fast_transport_preflight_ok(
        _dummy_driver(hx=None), scalar_schedule=sched, outer_scalars=scalars[:1], scalar_source=None
    )

    # Scalar source shape/dtype/strided mismatch rejected cleanly before D1
    bad_src = np.zeros((10, 55, 8), dtype=np.float64)
    assert not _fast_transport_preflight_ok(
        _dummy_driver(hx=None), scalar_schedule=sched, outer_scalars=scalars, scalar_source=bad_src
    )
    assert not _fast_transport_preflight_ok(
        _dummy_driver(hx=None), scalar_schedule=sched, outer_scalars=scalars.astype(np.float64), scalar_source=None
    )
    strided = np.zeros((10, 55, 16), dtype=np.float32)[:, :, ::2]
    assert not _fast_transport_preflight_ok(
        _dummy_driver(hx=None), scalar_schedule=sched, outer_scalars=strided, scalar_source=None
    )
    assert not _fast_transport_preflight_ok(
        _dummy_driver(hx=None), scalar_schedule=sched, outer_scalars=scalars, scalar_source=strided
    )

    # Ordinary SameHostHaloExchanger with valid fct_scale_parts (1, 2, 3 -> 10 / 5,5 / 4,4,2)
    for parts in (1, 2, 3, 5, 10):
        hx = object.__new__(SameHostHaloExchanger)
        hx.fct_scale_parts = parts
        assert _fast_transport_preflight_ok(
            _dummy_driver(hx=hx), scalar_schedule=sched, outer_scalars=scalars, scalar_source=None
        )

    # Invalid fct_scale_parts (0, None, unrealizable 4 for 10 species) refused before D1
    for bad_parts in (0, None, 6, 7, True):
        hx = object.__new__(SameHostHaloExchanger)
        hx.fct_scale_parts = bad_parts
        assert not _fast_transport_preflight_ok(
            _dummy_driver(hx=hx), scalar_schedule=sched, outer_scalars=scalars, scalar_source=None
        )

    # Exchanger with begin_species_pass hook refused
    hx_hook = object.__new__(SameHostHaloExchanger)
    hx_hook.fct_scale_parts = 2
    hx_hook.begin_species_pass = lambda a, b: None
    assert not _fast_transport_preflight_ok(
        _dummy_driver(hx=hx_hook), scalar_schedule=sched, outer_scalars=scalars, scalar_source=None
    )

    # Subclass (LTS) refused
    hx_lts = object.__new__(_FakeLtsExchanger)
    hx_lts.fct_scale_parts = 2
    assert not _fast_transport_preflight_ok(
        _dummy_driver(hx=hx_lts), scalar_schedule=sched, outer_scalars=scalars, scalar_source=None
    )

    # per_pass > 16 refused before D1
    big_scalars = np.zeros((20, 55, 8), dtype=np.float32)
    hx_big = object.__new__(SameHostHaloExchanger)
    hx_big.fct_scale_parts = 1
    assert not _fast_transport_preflight_ok(
        _dummy_driver(hx=hx_big), scalar_schedule=sched, outer_scalars=big_scalars, scalar_source=None
    )


def test_stage12_target_weights_match_mpas_v841():
    assert _stage12_target_weight(1, 3) == np.float32(1.0 / 3.0)
    assert _stage12_target_weight(1, 2) == np.float32(0.5)
    assert _stage12_target_weight(2, 3) == np.float32(0.5)
    assert _stage12_target_weight(2, 2) == np.float32(0.5)


def test_fast_acoustic_rejects_nonpositive_steps():
    with pytest.raises(ValueError, match="acoustic_steps must be positive"):
        advance_acoustic_stage_fast_v841(
            None, None, None, None,
            edge_pack=(None, None), acoustic_steps=0,
            dts=30.0, damp_coeff=1.0, fzm=None, fzp=None, rdzw=None,
        )

