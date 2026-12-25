"""A companion composition inside `woof go` composes one valid time per engine process.

`woof go --source rrfs-ens` composed every lead of the member in one engine
process with every core, holding the deterministic companion's whole grid for
each lead: 47.5 GB on a 200 x 160 3 km domain, and a 30 GB host stopped it
(exit -9).  The preparation now composes one valid time per engine process,
as `woof source-intermediate` does, with the workers the host's memory holds.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from woof import mapped_direct
from woof.mapped_direct import (
    COMPANION_TIME_BASE_BYTES, COMPANION_WORKER_BYTES,
    _companion_lead_batches, companion_compose_plan, companion_compose_workers)

GiB = 1024**3


def test_explicit_workers_win():
    assert companion_compose_workers(3, available_bytes=1, cpus=64) == 3


def test_workers_are_bounded_by_host_memory():
    from woof.ingest.preparation_workers import WORKER_MEMORY_SHARE

    cpus = 192
    for available in (20 * GiB, 30 * GiB, 64 * GiB, 123 * GiB):
        workers = companion_compose_workers(None, available_bytes=available, cpus=cpus)
        held = COMPANION_TIME_BASE_BYTES + workers * COMPANION_WORKER_BYTES
        assert 1 <= workers <= cpus
        assert held <= available * WORKER_MEMORY_SHARE or workers == 1
        # one more worker would not fit, unless the cores are the bound
        assert workers == cpus or (
            COMPANION_TIME_BASE_BYTES + (workers + 1) * COMPANION_WORKER_BYTES
            > available * WORKER_MEMORY_SHARE)
    # a small host still composes, one worker at a time
    assert companion_compose_workers(None, available_bytes=8 * GiB, cpus=cpus) == 1
    # a large host is held to its cores
    assert companion_compose_workers(None, available_bytes=4096 * GiB, cpus=24) == 24


def test_a_valid_time_is_priced_over_the_domain_it_is_read_over():
    """The engine reads the companion over the domain: 3 km 200 x 160 held 1.6 GB, the whole US 11.3 GB."""
    from types import SimpleNamespace

    from woof.mapped_direct import companion_time_bytes, grids_ground_km2

    grid = SimpleNamespace(e_we=201, e_sn=161, dx=3000.0, dy=3000.0)
    small = grids_ground_km2((grid, SimpleNamespace(e_we=101, e_sn=101, dx=1000.0, dy=1000.0)))
    assert small == pytest.approx(291249.0)
    # What was measured fits in the price, and the whole-US price is its ceiling.
    for ground, held in ((0.09e6, 1.56e9), (0.47e6, 1.59e9), (2.2e6, 2.59e9), (6.5e6, 5.61e9), (12.1e6, 10.31e9)):
        assert held < companion_time_bytes(ground) <= COMPANION_TIME_BASE_BYTES
    assert companion_time_bytes(None) == companion_time_bytes(30e6) == COMPANION_TIME_BASE_BYTES
    # Files read without a domain are read whole.
    assert grids_ground_km2(None) is None and grids_ground_km2((object(),)) is None
    # A 30 GB host composes several valid times of that domain at once, where it held one.
    host = dict(available_bytes=25 * GiB, cpus=24)
    assert companion_compose_plan(8, **host)[0] == 1
    assert companion_compose_plan(8, ground_km2=small, **host)[0] >= 4


def test_the_go_door_reads_the_host_headroom(monkeypatch):
    from woof.ingest import preparation_workers

    monkeypatch.setattr(preparation_workers, "host_available_bytes", lambda: 20 * GiB)
    monkeypatch.setattr(preparation_workers, "cpu_budget",
                        lambda: {"available_cpus": 24})
    assert companion_compose_workers(None) == companion_compose_workers(
        None, available_bytes=20 * GiB, cpus=24) < 24


def _fetch(tmp_path, *, companion=True, leads=(0, 1, 2, 3), member_tree=False):
    """A fetch folder as `woof fetch --source rrfs-ens` lays it out, and the run's input manifest."""
    import hashlib
    import shutil

    root = tmp_path / "fetch"
    files = []
    for lead in leads:
        for kind in ("prslev", "2dfld", "companion_prslev", "companion_2dfld"):
            path = root / "upstream" / f"{kind}.f{lead:03d}.grib2"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"{kind} {lead}".encode())
            files.append({"relpath": str(path.relative_to(root)), "lead": lead,
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (root / "fetch-manifest.json").write_text(json.dumps(
        {"request": {"cycle": "2026-12-07T00Z", "member": "m001"}, "files": files}))
    composition = tmp_path / "composition.json"
    binding = {"companion": "deterministic_companion"} if companion else {}
    composition.write_text(json.dumps({"field_sources": {"air_temperature": binding}}))
    up = root / "upstream"
    primary = [up / f"prslev.f{lead:03d}.grib2" for lead in leads]
    if member_tree:
        # the verified member copies the preparation reads, beside the fetch
        tree = root / "members" / "f000-f003" / "m001"
        tree.mkdir(parents=True)
        primary = [Path(shutil.copyfile(path, tree / path.name)) for path in primary]
    supplements = {
        "in_band_surface": [up / f"2dfld.f{lead:03d}.grib2" for lead in leads],
        "companion": [up / f"companion_{kind}.f{lead:03d}.grib2"
                      for lead in leads for kind in ("prslev", "2dfld")],
    }
    # the run's own input manifest sits beside the preparation, not the fetch
    manifest = tmp_path / "chain" / "inputs.json"
    manifest.parent.mkdir(parents=True)

    def row(path):
        return {"path": os.path.relpath(path, manifest.parent),
                "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    manifest.write_text(json.dumps({
        "primary_files": [row(path) for path in primary],
        "supplements": {role: [row(path) for path in paths]
                        for role, paths in supplements.items()}}))
    return composition, primary, supplements, manifest


@pytest.mark.parametrize("member_tree", [False, True])
def test_a_companion_composition_is_split_by_lead(tmp_path, member_tree):
    composition, primary, supplements, manifest = _fetch(tmp_path, member_tree=member_tree)
    batches = _companion_lead_batches(composition, primary, supplements, manifest)
    assert [lead for lead, _, _ in batches] == [0, 1, 2, 3]
    for lead, lead_primary, lead_supplements in batches:
        assert [path.name for path in lead_primary] == [f"prslev.f{lead:03d}.grib2"]
        assert [path.name for path in lead_supplements["in_band_surface"]] == [
            f"2dfld.f{lead:03d}.grib2"]
        assert sorted(path.name for path in lead_supplements["companion"]) == [
            f"companion_2dfld.f{lead:03d}.grib2", f"companion_prslev.f{lead:03d}.grib2"]


def test_other_compositions_keep_one_decode(tmp_path):
    composition, primary, supplements, manifest = _fetch(tmp_path / "plain", companion=False)
    assert _companion_lead_batches(composition, primary, supplements, manifest) is None
    composition, primary, supplements, manifest = _fetch(tmp_path / "one", leads=(0,))
    assert _companion_lead_batches(composition, primary, supplements, manifest) is None
    composition, primary, supplements, manifest = _fetch(tmp_path / "loose")
    (primary[0].parents[1] / "fetch-manifest.json").unlink()
    assert _companion_lead_batches(composition, primary, supplements, manifest) is None


def test_the_preparation_takes_the_lead_batched_decode():
    """The decode stage calls the lead-batched path with the memory-bounded workers."""
    import inspect

    source = inspect.getsource(mapped_direct)
    stage = source[source.index('label=("Initialize member from shared source"'):]
    stage = stage[:stage.index("decode_seconds = time.perf_counter() - decode_started")]
    assert "_companion_lead_batches(" in stage
    assert "companion_compose_plan(" in stage
    assert "len(lead_batches), preprocess_workers, ground_km2=grids_ground_km2(grids))" in stage


def test_valid_times_run_side_by_side_only_as_memory_holds():
    from woof.ingest.preparation_workers import WORKER_MEMORY_SHARE

    one_time = COMPANION_TIME_BASE_BYTES + COMPANION_WORKER_BYTES
    # a 30 GB host composes one valid time at a time
    assert companion_compose_plan(4, available_bytes=25 * GiB, cpus=24)[0] == 1
    for available in (64 * GiB, 123 * GiB, 2048 * GiB):
        concurrent, workers = companion_compose_plan(4, available_bytes=available, cpus=24)
        assert 1 <= concurrent <= 4
        assert concurrent * one_time <= available * WORKER_MEMORY_SHARE
        assert concurrent == 4 or (concurrent + 1) * one_time > available * WORKER_MEMORY_SHARE
        assert 1 <= workers <= 24 // concurrent
    # never more side by side than the leads, nor than the cores
    assert companion_compose_plan(2, available_bytes=2048 * GiB, cpus=24)[0] == 2
    assert companion_compose_plan(8, available_bytes=2048 * GiB, cpus=3)[0] == 3
    # --preprocess-workers names each engine's workers
    assert companion_compose_plan(4, 5, available_bytes=123 * GiB, cpus=24)[1] == 5


def test_companion_receipts_merge_on_their_first_time_digests():
    """The engine hashes each stacked slab at the first valid time only, so the window's digest is the first batch's."""
    from woof.mapped_composition import PostedCompositionRefusal, merge_batch_alignment

    def receipt(time, digest, levels=(200.0, 500.0)):
        return {"companion": {"companion_levels": list(levels),
                              "companion_slab_sha256": {"air_temperature": digest}},
                "matched_primary_valid_times": [time]}

    first = receipt("2026-12-08T06:00:00", "a")
    merged = merge_batch_alignment(
        [first, receipt("2026-12-08T07:00:00", "b")], label="deterministic_companion binding")
    assert merged["companion"] == first["companion"]
    assert merged["matched_primary_valid_times"] == ["2026-12-08T06:00:00", "2026-12-08T07:00:00"]
    with pytest.raises(PostedCompositionRefusal, match="disagree on 'companion'"):
        merge_batch_alignment(
            [first, receipt("2026-12-08T07:00:00", "b", levels=(200.0,))],
            label="deterministic_companion binding")


# ---------------------------------------------------------------------------
# As posted (`woof prep --as-posted`, an ensemble's posted member capture).
# ---------------------------------------------------------------------------


def _posted_companion(tmp_path, leads=(0, 1, 2)):
    """A posted member window as the fetch plans it: the member's prslev and in-band surface files of each lead are
    its primary (the surface role is drawn from them), the companion's two files per lead its extra supplements."""
    from woof.mapped_direct import _FETCH_MANIFEST_NAME, _PostedMappedSource

    root = tmp_path.resolve()
    prslev = [root / f"prslev.f{lead:03d}.grib2" for lead in leads]
    surface = [root / f"2dfld.f{lead:03d}.grib2" for lead in leads]
    member = [path for pair in zip(prslev, surface) for path in pair]
    companion = [root / f"companion_{kind}.f{lead:03d}.grib2" for lead in leads for kind in ("prslev", "2dfld")]
    (root / _FETCH_MANIFEST_NAME).write_text(json.dumps({"prep": {
        "primary_files": [path.name for path in member],
        "supplement_files": [path.name for path in surface],
        "extra_supplements": [{"role": "companion", "files": [path.name for path in companion]}]}}))
    composition = root / "member.composition.json"
    composition.write_text(json.dumps({"field_sources": {
        "air_temperature": {"data_role": "companion", "companion": {"levels": [200.0]}},
        "surface_pressure": {"data_role": "in_band_surface"}}}))
    posted = object.__new__(_PostedMappedSource)
    posted.__dict__.update(
        fetch_root=root, leads=tuple(leads), markers={}, lead_of={}, expected={}, role_of={}, parts_of={},
        carried_any=False, grids=None, source_format="grib2", primary=tuple(member),
        supplements={"in_band_surface": tuple(surface), "companion": tuple(companion)},
        companion_roles=mapped_direct._companion_roles(composition))
    posted._read_plan()
    return posted, prslev, surface, companion


def _post(posted, lead, *paths):
    posted._read_marker(lead, {"objects": [
        {"name": path.name, "lead": lead, "bytes": 1, "sha256": "a" * 64} for path in paths]})


def test_an_as_posted_companion_follows_its_lead(tmp_path):
    """Read whole, every lead batch decoded the companion's whole window in its engine (about 11 GB a lead on the
    RRFS grid) and asked for the companion files of leads not posted yet."""
    posted, prslev, surface, companion = _posted_companion(tmp_path)
    assert posted.companion_roles == {"companion"}
    _post(posted, 0, prslev[0], surface[0], *companion[:2])
    primary, supplements = posted._batch_inventory({0})
    assert [path.name for path in primary] == ["prslev.f000.grib2", "2dfld.f000.grib2"]
    assert [path.name for path in supplements["in_band_surface"]] == ["2dfld.f000.grib2"]
    assert sorted(path.name for path in supplements["companion"]) == [
        "companion_2dfld.f000.grib2", "companion_prslev.f000.grib2"]
    _post(posted, 1, prslev[1], surface[1], *companion[2:4])
    _, supplements = posted._batch_inventory({1})
    assert sorted(path.name for path in supplements["companion"]) == [
        "companion_2dfld.f001.grib2", "companion_prslev.f001.grib2"]


def test_an_as_posted_companion_batch_composes_one_lead_per_engine(tmp_path, monkeypatch):
    posted, *_ = _posted_companion(tmp_path, leads=(0, 1, 2, 3))
    posted.workers, posted.decode_memory_budget_bytes, posted.batches = None, None, []
    posted.decode_seconds = 0.0
    calls, kept = [], []
    monkeypatch.setattr(mapped_direct, "companion_compose_plan", lambda leads, requested=None, **_: (2, 3))
    posted._decode_leads = lambda start, end, ordinal, workers: calls.append((start, end, ordinal, workers)) or (
        start, end)
    posted._keep_batch = kept.append
    posted._decode_batch(1, 3)
    assert sorted(calls) == [(1, 1, 0, 3), (2, 2, 1, 3), (3, 3, 2, 3)]
    assert kept == [(1, 1), (2, 2), (3, 3)]
    # A decode under a forecast's reserved price runs one engine at a time.
    calls.clear(), kept.clear()
    posted.decode_memory_budget_bytes = 8 * GiB
    seen = []
    monkeypatch.setattr(mapped_direct, "_side_by_side", lambda made, concurrent, discard: seen.append(concurrent) or [
        call() for call in made])
    posted._decode_batch(0, 1)
    assert seen == [1] and kept == [(0, 0), (1, 1)]
