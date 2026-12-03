# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the gfs_v17 TEMPO slot twins (woof.ad.tempo_gfs.slots) against the bound slot they differentiate.

THE BREAKAGE THIS PREVENTS: the mp_tempo twin was an adapter of another function (it fed GFS's moist fractions to
TEMPO as mixing ratios, overwrote the state where the slot writes tendencies, built its runtime without the TEMPO
tables, so it stopped at construction, and wrote a precipitation rate the slot never writes); nothing compared its
inputs and outputs with what the slot reads and writes.
"""
from __future__ import annotations

import inspect
import re

from woof.ad.gfs_v17 import pins as P
from woof.ad.tempo_gfs import slots as S
from woof.core import gfs_v17_bind as B


def _written(method) -> set[str]:
    src = inspect.getsource(method)
    names = set(re.findall(r'put\(f, "([a-z_0-9]+)"', src))
    names |= set(S.SPECIES_TENDENCY.values())        # written through the species_std map
    return names


def test_mp_tempo_twin_writes_what_the_slot_writes():
    written = _written(B.GfsV17Bindings.mp_tempo)
    written.discard("radar_reflectivity_10cm")        # only with lradar, which gfs_v17 leaves off; no derivative
    assert written <= set(S.MpTempo.outputs), sorted(written - set(S.MpTempo.outputs))
    assert set(S.MpTempo.outputs) <= written | {"tendency_of_tracer_concentration"}


def test_mp_tempo_twin_reads_what_the_slot_reads():
    src = inspect.getsource(B.GfsV17Bindings.mp_tempo)
    read = set(re.findall(r'need\(f, "([a-z_0-9]+)"', src))
    accumulations = {a for a, _ in S.ACCUMULATIONS}
    assert read - accumulations <= set(S.MpTempo.reads), sorted(read - accumulations - set(S.MpTempo.reads))
    assert accumulations <= set(S.MpTempo.inputs)


def test_mp_tempo_twin_is_pinned_to_the_bound_slot_and_the_tempo_sources():
    assert "GfsV17Bindings.mp_tempo" in S.MpTempo.forward
    for f in ("tempo_common.cuh", "tempo_processes.cuh", "tempo_column.cuh", "tempo_diags.cuh"):
        assert f"file:core/kernels/tempo325/{f}" in S.MpTempo.forward
    assert not P.stale(S.MpTempo), P.stale(S.MpTempo)
    assert not P.stale(S.MpTempoPost), P.stale(S.MpTempoPost)


def test_mp_tempo_twin_builds_the_slots_runtime():
    src = inspect.getsource(S.MpTempo._get_twin)
    for word in ("ensure_tempo_tables()", 'host_constants="gfs"', "hailaware=False", 'version="v3.2.5"'):
        assert word in src
