"""WOOF_THOMPSON_F32's 3.0.12 reach: the aerosol-aware scheme's binary32 units, graph-replayed
calls, and the cloud booking's binary32 kernels.

THE BREAKAGE THIS PREVENTS
--------------------------
* A binary32 Thompson kernel replayed by a graph with the step it was captured with: every kernel
  of the binary32 units that takes ``float dt`` reads the graph's step word first, and with no
  graph (the word's flag 0) takes the step it is passed.
* A binary64 word left in an aerosol unit's binary32 form (outside comments).
* The cloud booking's fast kernel booking the specified-zone ring: its interior box is exactly
  the cells the ordinary booking leaves non-zero.
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import kernels

KDIR = Path(kernels.__file__).resolve().parent


def _kernels_with_dt(source):
    headers = re.findall(r'extern\s+"C"\s+__global__[^{]*\{', source)
    return headers


def test_every_binary32_thompson_kernel_taking_dt_reads_the_graph_step():
    from woof.core import thompson_f32
    for source in (thompson_f32.rewrite_source(kernels.module_source("thompson")),
                   thompson_f32.rewrite_aerosol_source("thompson_aerosol_cold", KDIR),
                   thompson_f32.rewrite_aerosol_source("thompson_aerosol_sed", KDIR)):
        guarded = source.count("if (thompson_graph_dt_active) dt = thompson_graph_dt;")
        spelled = sum(1 for h in _kernels_with_dt(source) if re.search(r"\bfloat\s+dt\b", h))
        assert guarded >= spelled > 0
        body = source.split("// WOOF_THOMPSON_F32=1", 1)[-1]
        code = re.sub(r"//[^\n]*|/\*.*?\*/", "", body, flags=re.S)
        assert re.search(r"\bdouble\b", code) is None


def test_the_classic_unit_without_a_graph_takes_the_passed_step():
    from woof.core import thompson_f32
    source = thompson_f32.rewrite_source(kernels.module_source("thompson"))
    assert "__device__ int thompson_graph_dt_active = 0;" in source


# --- the cloud booking's fast kernel -------------------------------------------------------------


@pytest.mark.parametrize("specified,spec_zone", [(True, 1), (True, 3), (False, 1)])
def test_fast_booking_box_is_the_ordinary_booking_interior(specified, spec_zone):
    from woof.core.microphysics import _ring_guard_slices
    from woof.core.thompson_cloud_booking import _interior_box
    ny, nx = 13, 17
    state = SimpleNamespace(p=np.zeros((4, ny, nx), np.float32))
    cfg = SimpleNamespace(specified=specified, nested=False, spec_zone=spec_zone)
    ordinary = np.ones((ny, nx), np.float32)
    for slc in _ring_guard_slices(state, cfg) or ():
        ordinary[slc] = 0
    j0, j1, i0, i1 = _interior_box(state, cfg, ny, nx)
    fast = np.zeros((ny, nx), np.float32)
    fast[j0:j1, i0:i1] = 1
    assert np.array_equal(fast, ordinary)


def test_cloud_booking_fast_switch_refused_under_strict_numerics(monkeypatch):
    from woof import numerics
    from woof.core import thompson_cloud_booking
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    monkeypatch.setenv("WOOF_THOMPSON_F32", "1")
    with pytest.raises(ValueError, match="WOOF_THOMPSON_F32"):
        thompson_cloud_booking._fast_booking()
