"""Negative controls for native projection and owner reconstruction."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
try:
    import split_layout_probe as probe
    import split_mass_probe as mass
finally:
    sys.path.pop(0)


def check(first=1, second=1):
    layout = SimpleNamespace(dimensions={"nCells": 2})
    maps = [{"nCells": (np.array([0, 1]), first, None)},
            {"nCells": (np.array([1, 0]), second, None)}]
    values = np.array([[[0., -0.], [1., 2.]]], dtype="f4")
    return probe.roundtrip("p", values, ("Time", "nCells", "levels"), layout, [0, 1], maps)


def test_halo_corruption_ignored():
    assert check() == dict(values=4, poisoned=4, different=0)


@pytest.mark.parametrize("owners", [(0, 1), (2, 1)])
def test_missing_or_duplicate_owner_fails(owners):
    with pytest.raises(ValueError, match="owners|cover"):
        check(*owners)


def test_signed_zero_changed_by_bad_projection(monkeypatch):
    original = probe._project_buffer

    def flip_sign(*args):
        out = original(*args)
        out[0, 0, 1] *= -1
        return out

    monkeypatch.setattr(probe, "_project_buffer", flip_sign)
    with pytest.raises(AssertionError, match="2 unequal words"):
        check()


@pytest.mark.parametrize("dim", ["nCells", "nEdges", "nVertices"])
def test_column_assembly_preserves_owners_and_signed_zero(monkeypatch, dim):
    from test_fullstep_lts_blocks import RATES, block_plan
    _, blocks, _ = block_plan(RATES, (0, 1), (2, 1, 2))
    layouts = [b.layout for b in blocks.blocks]
    data = np.zeros((1, len(RATES), 2), dtype=np.float32)
    data[0, :, 1] = np.arange(len(RATES))
    dims = ("Time", dim, "nVertLevels")
    result = probe.column_roundtrip("p", data, dims, layouts)
    assert result["values"] == data.size and result["poisoned"] > 0
    assert not result["different"]
    assemble = probe.assemble_owned_arrays

    def damage(parts, rows, **kwargs):
        rows[-1]["p"][0, 0, 0] = -0.
        return assemble(parts, rows, **kwargs)

    monkeypatch.setattr(probe, "assemble_owned_arrays", damage)
    with pytest.raises(AssertionError, match="1 unequal column"):
        probe.column_roundtrip("p", data, dims, layouts)


@pytest.mark.parametrize("ranks", [2, 3, 4])
def test_diagnostic_mass_does_not_round_at_partition_cuts(ranks):
    rng = np.random.default_rng(844)
    cells, levels = 509, 55
    rho = rng.uniform(.01, 1.25, (levels, cells)).astype("f4")
    area = rng.uniform(1.e7, 9.e9, cells).astype("f4")
    rdzw = rng.uniform(.0005, .03, levels).astype("f4")
    parts = np.array_split(rng.permutation(cells), ranks)
    theta = rho * rng.uniform(240, 410, rho.shape).astype("f4")
    qv = rng.uniform(0., .005, rho.shape).astype("f4")
    result = mass.run(rho, area, rdzw, theta, qv, [parts])
    assert not any(result["splits"][0]["different"].values()), result


def test_diagnostic_mass_retains_a_rounded_away_column():
    from woof.hex.drivers.run_cuda_v841_forecast import dry_mass_summary

    # A column of 1 kg is below half an ulp of its rank's mass, but
    # makes the difference at the next rank's rounding boundary.
    rows = [[dict(step=1, dry_mass_kg=2.**53, dry_mass_residual_kg=[1.]),
             dict(step=1, dry_mass_kg=1.)]]
    assert dry_mass_summary(rows)["first"]["dry_mass_kg"] == 2.**53 + 2.


def test_diagnostic_mass_of_strided_owned_columns():
    from woof.hex.drivers.run_cuda_v841_forecast import _owned_dry_mass
    state = SimpleNamespace(rho=np.ones((2, 6), dtype="f4")[:, ::2])
    atmosphere = SimpleNamespace(mesh=SimpleNamespace(area_cell=np.array([2.**52, .5, 100.])),
                                 vertical=SimpleNamespace(rdzw=np.ones(2)))
    row = {}
    value, note = _owned_dry_mass(atmosphere, state, lambda _: 2, mass.HostArrays, receipt=row)
    assert note is None
    assert value == 2.**53
    assert row["dry_mass_residual_kg"] == [1.]
