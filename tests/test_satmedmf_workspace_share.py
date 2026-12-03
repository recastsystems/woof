"""SA-TKE-EDMF's launch workspace share: a quarter of free card memory on every route of 3.0.7, 0.15 for GFS v17.

Breakage this prevents: the share was lowered to 0.15 for every route to fit GFS v17's 127-level grid on a 32 GB
card, so a default suite's launch width (memory held and launch count) moved with no word set: with
WOOF_SATMEDMF_WORK_BYTES unset and 8 GiB free, the sealed policy gives 2,147,483,648 bytes and the lowered one
1,288,490,188.  The values below are the sealed policy's own, read at 4, 8, 16 and 32 GiB free.
"""
import ast
import inspect
import textwrap
from pathlib import Path

import pytest

import woof.core.satmedmf as satmedmf
from conftest import requires_gpu

GIB = 1024**3
#: free GiB -> (sealed budget, every route; GFS v17 budget)
EXPECTED = {
    4: (1_073_741_824, 644_245_094),
    8: (2_147_483_648, 1_288_490_188),
    16: (4_294_967_296, 2_576_980_377),
    32: (4_294_967_296, 4_294_967_296),
}


@pytest.fixture(autouse=True)
def _no_override(monkeypatch):
    monkeypatch.delenv("WOOF_SATMEDMF_WORK_BYTES", raising=False)


@pytest.mark.parametrize("free_gib", sorted(EXPECTED))
def test_every_existing_route_keeps_the_sealed_budget(free_gib):
    sealed, _ = EXPECTED[free_gib]
    assert satmedmf._workspace_budget_bytes(free_bytes=free_gib * GIB) == sealed
    assert satmedmf._workspace_budget_bytes(free_bytes=free_gib * GIB, options="hr4") == sealed


@pytest.mark.parametrize("options", ["gfs_v17", "gfs_v17_tempo"])
@pytest.mark.parametrize("free_gib", sorted(EXPECTED))
def test_gfs_v17_takes_the_smaller_share(free_gib, options):
    _, gfs = EXPECTED[free_gib]
    assert satmedmf._workspace_budget_bytes(free_bytes=free_gib * GIB, options=options) == gfs


def test_the_share_is_read_from_the_option_and_an_unknown_option_is_refused():
    assert satmedmf.workspace_free_fraction() == satmedmf.WORKSPACE_FREE_FRACTION == 0.25
    assert satmedmf.workspace_free_fraction("gfs_v17") == satmedmf.GFS_V17_WORKSPACE_FREE_FRACTION == 0.15
    with pytest.raises(ValueError, match="satmedmf_options"):
        satmedmf.workspace_free_fraction("hr5")


def test_the_override_still_wins_on_every_option(monkeypatch):
    monkeypatch.setenv("WOOF_SATMEDMF_WORK_BYTES", str(2 * GIB))
    for options in ("hr4", "gfs_v17", "gfs_v17_tempo"):
        assert satmedmf._workspace_budget_bytes(free_bytes=8 * GIB, options=options) == 2 * GIB


def _budget_calls(function):
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    return [node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_workspace_budget_bytes"]


@pytest.mark.parametrize("function", ["run_device", "run_physics_fused"])
def test_each_launch_path_sizes_its_launch_by_its_own_option(function):
    """Both launchers (the packed run_device, which GFS v17's group calls with "gfs_v17_tempo", and the forecast's
    fused route, which reads RunConfig.satmedmf_options) hand their option to the budget."""
    calls = _budget_calls(getattr(satmedmf, function))
    assert calls, f"{function} no longer sizes its launch through _workspace_budget_bytes"
    for call in calls:
        given = {keyword.arg: keyword.value for keyword in call.keywords}
        assert isinstance(given.get("options"), ast.Name) and given["options"].id == "options", (
            f"{function} sizes its launch without its satmedmf option")
    if function == "run_physics_fused":
        source = inspect.getsource(satmedmf.run_physics_fused)
        assert 'options = getattr(cfg, "satmedmf_options", "hr4")' in source


def test_the_gfs_v17_column_check_sizes_as_the_forecast_does():
    tool = Path(__file__).resolve().parents[1] / "tools" / "satmedmf_ccpp_oracle" / "gfsv17_check.py"
    if not tool.is_file():
        pytest.skip("the column check ships in the source tree only")
    assert "_workspace_budget_bytes(options=options)" in tool.read_text(encoding="utf-8")


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("options", ["hr4", "gfs_v17"])
def test_run_device_launch_width_follows_its_option(monkeypatch, options):
    """The real launcher on a card, 8 GiB free as the budget reads it: the launch width it asks for."""
    from tools.satmedmf_ccpp_oracle.check import columns
    import cupy as cp

    host = columns(ncolumns=64, nlevels=64, ntrac=7)
    device = {key: cp.asarray(value, order="F") for key, value in host.items()}
    monkeypatch.setattr(satmedmf, "_free_device_bytes", lambda: 8 * GIB)
    asked = []

    class Stop(Exception):
        pass

    def record(n, chunk, capacity, dtype=None):
        asked.append(chunk)
        raise Stop

    monkeypatch.setattr(satmedmf, "_allocate_workspace", record)
    with pytest.raises(Stop):
        satmedmf.run_device(device, dt=60.0, options=options)
    k, nt = 64, 7
    per_column = satmedmf.workspace_capacity(k, nt) * 8 + ((20 + 2 * nt) * k + 23) * 8
    budget = EXPECTED[8][0 if options == "hr4" else 1]
    assert asked == [max(32, (budget // per_column) // 32 * 32)]
