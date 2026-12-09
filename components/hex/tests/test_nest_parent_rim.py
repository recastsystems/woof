"""A regional parent only a little wider than its nest: the parent cut is skipped, not the run refused."""
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex import nest_boundary

RIM = ("rw_mpas_mesh: the region and its 7 boundary rings reach this regional parent's own outermost ring at "
       "371 cell(s), the first at 33.9446 N 272.8932 E. The parent holds no cells beyond that ring, so the rings "
       "there would not be the rings a cull of the whole sphere grows. Cut the parent from a wider region, or "
       "narrow this one\n")


def _args(tmp_path):
    return SimpleNamespace(target_grid=tmp_path / 't.grid.nc', parent_subset_margin_km=120.0,
                           source_grid=tmp_path / 'p.grid.nc', source_static=tmp_path / 'p.static.nc',
                           analysis=tmp_path / 'p.analysis.nc')


def _fake(monkeypatch, returncode, stderr):
    monkeypatch.setattr(nest_boundary, 'target_cap', lambda grid, margin: dict(kind='cap', center_deg=[0, 0],
                                                                               radius_km=1.0))
    monkeypatch.setattr('woof.hex.engines.resolve', lambda *a, **k: Path('/bin/true'))
    monkeypatch.setattr(subprocess, 'run', lambda argv, **k: subprocess.CompletedProcess(argv, returncode, None,
                                                                                          stderr))


def test_rim_refusal_is_named_so_the_boundaries_can_come_from_the_whole_parent(tmp_path, monkeypatch):
    _fake(monkeypatch, 1, RIM)
    with pytest.raises(nest_boundary.SubsetReachesParentRim, match='outermost ring'):
        nest_boundary.parent_subset(_args(tmp_path), [], tmp_path / 'cut', 1)


def test_other_cut_failures_still_stop(tmp_path, monkeypatch):
    _fake(monkeypatch, 1, 'rw_mpas_mesh: cannot open parent\n')
    with pytest.raises(subprocess.CalledProcessError):
        nest_boundary.parent_subset(_args(tmp_path), [], tmp_path / 'cut', 1)


def test_produce_skips_the_cut_at_the_rim(tmp_path, monkeypatch):
    """produce() goes on with the uncut parent; it stops later only because these test files do not exist."""
    seen = {}

    def refuse(args, histories, workdir, jobs):
        raise nest_boundary.SubsetReachesParentRim(RIM.strip())

    def clock(path):
        seen.setdefault('timed', []).append(Path(path))
        raise RuntimeError('stop after the subset decision')

    monkeypatch.setattr(nest_boundary, 'parent_subset', refuse)
    args = SimpleNamespace(output=tmp_path / 'lbc', analysis=tmp_path / 'p.analysis.nc', history=[tmp_path / 'h1.nc'],
                           parent_manifest=None, parent_subset='auto', parent_subset_margin_km=120.0, jobs=1,
                           source_grid=tmp_path / 'p.grid.nc', source_static=tmp_path / 'p.static.nc')
    monkeypatch.setattr(nest_boundary, 'valid_time', lambda path: clock(path) if Path(path).name == 'h1.nc'
                        else __import__('datetime').datetime(2012, 3, 2, 13))
    with pytest.raises(RuntimeError, match='stop after the subset decision'):
        nest_boundary.produce(args)
    assert seen['timed'] == [tmp_path / 'h1.nc']          # the original parent history, not a cut copy
    assert args.source_grid == tmp_path / 'p.grid.nc'
