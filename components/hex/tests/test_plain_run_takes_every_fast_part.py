"""A plain run takes every fast part, and a part it cannot take is named: on the screen and in the run's receipt.

THE BREAKAGE THIS PREVENTS (0.7.3): a run whose switches named the fast path took a slow one without a word, so its
time and precision were not the ones it claimed."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from woof.hex import turbo_controls as tc

#: Folders of prepared starts (a regional work folder whose init, boundaries and contract are made), one per suite.
CASES = [part for part in os.environ.get("WOOF_HEX_PLAIN_RUN_CASES", "").split(os.pathsep) if part]


def test_a_part_left_out_is_one_line_and_a_receipt_row(monkeypatch, capsys):
    from woof.hex import forecast_door as door
    monkeypatch.setattr(tc, "_NOT_TAKEN", {})
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert door.fast_parts_receipt() == {}
    tc.fast_part_not_taken("the example part", "the example reason")
    tc.fast_part_not_taken("the example part", "again")
    assert capsys.readouterr().err == "fast mode: the example part not taken: the example reason\n"
    assert door.fast_parts_receipt() == {"fast_parts_not_taken": {"the example part": "the example reason"}}


def test_a_run_outside_fast_mode_says_nothing(monkeypatch, capsys):
    monkeypatch.setattr(tc, "_NOT_TAKEN", {})
    monkeypatch.delenv("GPUWM_FWD_SPEED", raising=False)
    tc.fast_part_not_taken("the example part", "the example reason")
    assert capsys.readouterr().err == "" and tc.fast_parts_not_taken() == {}


def test_a_part_that_never_ran_is_named_at_the_end(monkeypatch, capsys):
    """THE BREAKAGE THIS PREVENTS (0.7.1 to 0.7.13): two fast parts never ran in a limited-area run and nothing said so:
    only a branch that knew it refused could speak."""
    for name in ("_NOT_TAKEN", "_EXPECTED", "_TAKEN"):
        monkeypatch.setattr(tc, name, type(getattr(tc, name))())
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.setenv("WOOF_HEX_FAST_DYCORE", "1")
    monkeypatch.setattr(tc, "fast_dycore_enabled", lambda: True)
    for part in tc.FAST_PARTS_OF_EVERY_RUN[1:]:
        tc.fast_part_taken(part)
    tc.fast_part_expected("the example part")
    assert tc.close_fast_parts() == {
        "fast_parts_taken": sorted(tc.FAST_PARTS_OF_EVERY_RUN[1:]),
        "fast_parts_not_taken": {tc.FAST_PARTS_OF_EVERY_RUN[0]: "the run never reached it",
                                 "the example part": "the run never reached it"}}
    assert capsys.readouterr().err.count("not taken: the run never reached it") == 2


def test_the_dynamics_of_the_noaa_fork_stay_its_own(monkeypatch, capsys):
    """THE BREAKAGE THIS PREVENTS (0.7.15's candidate): a plain run bound MPAS 8.4's fast dynamics over the 8.3.1 fork
    of the two rrfs_* reference suites, and each stopped in its first step for want of 8.4's deformation weights."""
    from types import SimpleNamespace
    from woof.hex import numerics
    from woof.hex.config_rrfs import RRFSDryDycoreConfig
    from woof.hex.cuda_regional_forecast_fast_v841 import install_fast_native_dycore
    for name in ("_NOT_TAKEN", "_EXPECTED", "_TAKEN"):
        monkeypatch.setattr(tc, name, type(getattr(tc, name))())
    monkeypatch.setattr(numerics, "_mode", "fast")       # the suite itself runs strict
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.setattr(tc, "fast_dycore_enabled", lambda: True)
    from woof.hex import cuda_driver
    from woof.hex.cuda_driver_fast_v841 import install_fast_driver_methods

    class Cache:
        seen = []

        def raw_kernel(self, name, source, *, module_key, options=()):
            self.seen.append(module_key)
    horizontal = SimpleNamespace()
    driver = SimpleNamespace(config=RRFSDryDycoreConfig(), horizontal=horizontal, regional=SimpleNamespace(), cache=Cache())
    install_fast_native_dycore(driver)
    install_fast_driver_methods(driver)                 # the global and multi-card routes come here directly
    assert not vars(horizontal) and not vars(driver.regional)
    assert set(vars(driver)) == {"config", "horizontal", "regional", "cache", "_fast_driver_v841_attached"}
    driver.cache.raw_kernel("recover_cells_f32", cuda_driver._CUDA_SOURCE, module_key="hexcore.cuda_driver")
    assert Cache.seen == ["hexcore.cuda_driver.binary32"]      # its GNU powf compiles in binary32
    assert list(tc.close_fast_parts()["fast_parts_not_taken"]) == ["the fast dynamics"]
    assert capsys.readouterr().err.count("fast mode: ") == 1


def test_the_parts_a_run_should_take_are_marked_where_they_run():
    """Every part's name is spoken by the code that runs it; a renamed or dropped mark would report a part that ran."""
    import re
    source = Path(tc.__file__).resolve().parent
    text = "\n".join(path.read_text() for path in source.rglob("*.py") if path.name != "turbo_controls.py")
    said = set(re.findall(r'fast_part_taken\(\s*"([^"]+)"', text))
    wanted = set(re.findall(r'fast_part_expected\(\s*"([^"]+)"', text)) | set(tc.FAST_PARTS_OF_EVERY_RUN)
    assert len(wanted) >= 7 and wanted <= said


def test_the_boundary_ring_finds_its_copy_kernels():
    """THE BREAKAGE THIS PREVENTS (0.7.1 to 0.7.13): the lookup asked for an attribute the regional kernels do not have,
    so no regional run ever used the fast copies, without a word."""
    from types import SimpleNamespace
    from woof.hex.cuda_regional_forecast_fast_v841 import _get_ring_kernels
    from woof.hex.cuda_regional_v841 import CudaRegionalKernels

    class Cache:
        def raw_kernel(self, name, source, *, module_key):
            return name

    region = SimpleNamespace(kernels=CudaRegionalKernels(Cache()))
    assert _get_ring_kernels(region) == ("regional_ring_gather_f32", "regional_ring_scatter_f32")


def test_a_capture_reads_the_tables_of_the_stream_that_warmed_them():
    from types import SimpleNamespace
    from woof.hex import cuda_subcycle_graphs as graphs
    cp = SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda: SimpleNamespace(ptr=9)))
    assert graphs.table_stream(cp) == 9
    with graphs._tables_made_on(7):
        assert graphs.table_stream(cp) == 7
    assert graphs.table_stream(cp) == 9


@pytest.mark.gpu
@pytest.mark.skipif(not CASES, reason="WOOF_HEX_PLAIN_RUN_CASES names no prepared start")
@pytest.mark.parametrize("folder", CASES)
def test_a_plain_forecast_leaves_no_fast_part_out(folder):
    """One forecast through the front door with no switch set, from the command its folder records (command.json)."""
    environ = {name: value for name, value in os.environ.items() if not name.startswith(("WOOF_FWD", "WOOF_HEX_"))}
    command = json.loads((Path(folder) / "command.json").read_text())
    done = subprocess.run([sys.executable, "-m", "woof.hex.cli", *command], env=environ, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "not taken:" not in done.stderr + done.stdout and "fast mode: off" not in done.stderr
    receipts = [json.loads(path.read_text()) for path in Path(folder).rglob("*receipt*.json")]
    left = [row["fast_parts_not_taken"] for row in receipts if isinstance(row, dict) and "fast_parts_not_taken" in row]
    assert left and not any(left)
    ran = {part for row in receipts if isinstance(row, dict) for part in row.get("fast_parts_taken", ())}
    assert set(tc.FAST_PARTS_OF_EVERY_RUN) <= ran


def _parts(folder):
    """The fast-part rows of a run's receipts, one for each rank (one row on one card)."""
    def rows(value):
        if isinstance(value, dict):
            if "fast_parts_taken" in value:
                yield value
            else:
                for inner in value.values():
                    yield from rows(inner)
        elif isinstance(value, list):
            for inner in value:
                yield from rows(inner)

    # The MPAS route writes a receipt for each rank; the ArWen route lists its ranks in the run's receipt, which the
    # door's receipt may hold again.
    found = {path.name: list(rows(json.loads(path.read_text()))) for path in sorted(Path(folder).rglob("*receipt*.json"))}
    ranks = [row for name, held in found.items() if ".rank" in name for row in held]
    return ranks or max(found.values(), key=len, default=[])


@pytest.mark.gpu
@pytest.mark.skipif(not CASES, reason="WOOF_HEX_PLAIN_RUN_CASES names no prepared start")
@pytest.mark.parametrize("folder", CASES)
def test_every_rank_takes_what_one_card_takes(folder, tmp_path):
    """THE BREAKAGE THIS PREVENTS (0.7.1 to 0.7.14): a run over several cards left out the replayed dynamics and, in a
    region, the fast scalar transport, both of which one card takes by default. Two ranks on one card, no switch set."""
    environ = {name: value for name, value in os.environ.items() if not name.startswith(("WOOF_FWD", "WOOF_HEX_"))}
    command = json.loads((Path(folder) / "command.json").read_text())
    ran = []
    for name, more in (("one", ()), ("two", ("--devices", "0,0"))):
        out = tmp_path / name
        words = [*command, *more]
        for option in ("--out", "--scratch"):
            if option in words:
                words[words.index(option) + 1] = str(out / option.strip("-"))
        done = subprocess.run([sys.executable, "-m", "woof.hex.cli", *words], env=environ, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
        assert "not taken:" not in done.stderr + done.stdout
        ran.append(_parts(out))
    one, ranks = ran
    assert len(one) == 1 and len(ranks) == 2
    for row in ranks:
        assert set(one[0]["fast_parts_taken"]) <= set(row["fast_parts_taken"]) and not row.get("fast_parts_not_taken")


def test_no_part_gives_several_cards_as_its_reason(monkeypatch):
    """The two parts ranks left out said so: "a run over several cards ...". No part has that reason any more, and a
    partition's own exchangers are admitted to both."""
    from woof.hex import cuda_subcycle_graphs as graphs
    from woof.hex.cuda_driver_fast_v841 import _fast_transport_rounds_ok
    from woof.hex.partition_executor_v841 import HaloExchanger
    from woof.hex.partition_samehost_v841 import SameHostHaloExchanger
    source = Path(tc.__file__).resolve().parent
    for path in set(source.rglob("*.py")) - {Path(tc.__file__).resolve()}:
        text = path.read_text(encoding="utf-8")
        for call in text.split("fast_part_not_taken(")[1:]:
            assert "several cards" not in call[:500], path
    for kind in (SameHostHaloExchanger, HaloExchanger):
        exchanger = object.__new__(kind)
        exchanger.fct_scale_parts = 2
        assert graphs._replays_its_rounds(exchanger) and _fast_transport_rounds_ok(exchanger, 13)


def test_every_route_that_takes_the_fast_driver_takes_the_fast_boundary_of_a_region():
    """The route of the WOOF-ArWen column suites attached the driver alone, and its regions left the boundary parts out."""
    import re
    from pathlib import Path
    import woof.hex
    root = Path(woof.hex.__file__).parent
    missed = []
    for path in sorted(root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if (re.search(r"^\s+install_fast_driver_methods\(", text, re.M)
                and not re.search(r"^\s+install_fast_regional_methods\(", text, re.M)):
            missed.append(path.relative_to(root).as_posix())
    assert not missed
