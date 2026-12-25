"""woof.ad's step tape and the launch-observer slot, on the CPU.

Breakages these prevent:
- the archive's tape library swallowed a bad snapshot id (the C call returned
  -1, its Python wrapper raised nothing) and let a tape run past its arena;
- an observer slot that is not inert would change every forecast: with the
  slot empty, the loaders must hand out the very same handle object;
- the forecast path must not import woof.ad.
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pytest

from woof.ad.tape import SnapshotError, StepTape, TapeOverflow
from woof.core import launch_observer

ROOT = Path(__file__).resolve().parents[1]


def test_tape_is_lifo_and_copies():
    t = StepTape()
    a = np.arange(4.0)
    s0 = t.push(0, {"x": a})
    a[:] = -1
    t.push(1, {"x": a})
    assert t.pop()[0] == 1
    step, arrays = t.get(s0)
    assert step == 0 and arrays["x"].tolist() == [0.0, 1.0, 2.0, 3.0]
    target = {"x": np.zeros(4)}
    assert t.restore(s0, target) == 0 and target["x"].tolist() == [0.0, 1.0, 2.0, 3.0]


def test_tape_overflow_raises_instead_of_dropping():
    t = StepTape(max_bytes=64)
    t.push(0, {"x": np.zeros(4)})          # 32 bytes
    t.push(1, {"x": np.zeros(4)})          # 64 bytes
    with pytest.raises(TapeOverflow):
        t.push(2, {"x": np.zeros(4)})
    assert len(t) == 2 and t.peak_bytes == 64


def test_bad_snapshot_raises():
    t = StepTape()
    with pytest.raises(SnapshotError):
        t.get(7)
    with pytest.raises(SnapshotError):
        t.pop()
    sid = t.push(0, {"x": np.zeros(3)})
    with pytest.raises(SnapshotError):
        t.restore(sid, {"x": np.zeros(4)})      # shape mismatch
    with pytest.raises(SnapshotError):
        t.restore(sid, {})                      # missing array


def test_observer_slot_is_empty_and_inert_by_default():
    assert launch_observer.OBSERVER is None
    handle = object()
    assert launch_observer.observed(handle, "m", "k") is handle
    from woof.core import kernels
    assert kernels._watch(handle, "m", "k") is handle


def test_observer_sees_launches_and_passes_results_through():
    seen = []

    def calls(*args, **kwargs):
        return ("ran", args)

    launch_observer.OBSERVER = lambda phase, k, a, kw: seen.append((phase, k.name, a))
    try:
        watched = launch_observer.observed(calls, "woof.core.kernels:m", "kern")
        assert watched("g", "b", (1, 2)) == ("ran", ("g", "b", (1, 2)))
        assert [s[0] for s in seen] == ["before", "after"] and seen[0][1] == "kern"
    finally:
        launch_observer.OBSERVER = None
    seen.clear()
    assert watched("g", "b", ()) == ("ran", ("g", "b", ()))   # detached: no calls
    assert seen == []


def test_attach_refuses_a_second_observer():
    from woof.ad import observer
    first = lambda *a: None
    observer.attach(first)
    try:
        with pytest.raises(RuntimeError):
            observer.attach(lambda *a: None)
    finally:
        observer.detach()
    assert launch_observer.OBSERVER is None


def test_loaders_pass_handles_through_the_slot():
    """Every loader that hands out a function handle goes through the slot."""
    src = (ROOT / "woof" / "core" / "kernels" / "__init__.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    funcs = {n.name: ast.get_source_segment(src, n) for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    for name in ("get_kernel", "get_kernel_int_defines", "get_kernel_unflushed"):
        assert "_watch(" in funcs[name], name
    assert "_watch(" in funcs["_DriverModule"]
    ieee = (ROOT / "woof" / "core" / "ieee_module.py").read_text(encoding="utf-8")
    assert "launch_observer.observed(" in ieee


def test_nothing_outside_gpuwm_ad_imports_it():
    """The forecast path never loads woof.ad; only the CLI names it, lazily.

    An import inside one of the CLI's functions runs when that word is typed, so it counts as lazy; one at the top of
    any module, or in a module the forecast loads, does not.
    """
    imports, lazy = [], []
    for path in (ROOT / "woof").rglob("*.py"):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith("woof/ad/"):
            continue
        if rel.startswith("woof/hex/ad/"):
            # Recast WOOF: the hex model's own adjoint (hexcore.ad of the hex distribution, which depends on the
            # engine's woof.ad) is folded in here.  Its livetape door imports woof.ad inside the functions that
            # door runs (capture.py, kernels.py), never on a forecast path.
            continue
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        inside = {id(n) for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                  for n in ast.walk(f)} if rel == "woof/cli.py" else set()
        for node in ast.walk(tree):
            if id(node) in inside and isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(node, ast.ImportFrom) and node.module and (
                    node.module == "woof.ad" or node.module.startswith("woof.ad.")
                    or (node.module == "woof" and any(a.name == "ad" for a in node.names))):
                imports.append(rel)
            elif isinstance(node, ast.Import) and any(
                    a.name == "woof.ad" or a.name.startswith("woof.ad.") for a in node.names):
                imports.append(rel)
            elif (isinstance(node, ast.Constant) and isinstance(node.value, str)
                  and (node.value == "woof.ad" or node.value.startswith("woof.ad."))):
                lazy.append(rel)
    assert imports == []
    assert lazy == ["woof/cli.py"]


def test_importing_the_package_loads_no_piece():
    before = set(sys.modules)
    import importlib
    import woof.ad  # noqa: F401
    importlib.reload(woof.ad)
    loaded = {m for m in set(sys.modules) - before if m.startswith("woof.ad.")}
    assert not (loaded - {"woof.ad.tape"}), loaded   # tape is imported by this test module


def test_adjoint_test_door_parses_and_asks_for_kernels(capsys):
    import argparse
    from woof.ad import cli
    parser = argparse.ArgumentParser(prog="woof")
    sub = parser.add_subparsers(dest="command")
    cli.register_cli(sub)
    args = parser.parse_args(["adjoint-test"])
    assert args.func(args) == 2
    assert "--kernels" in capsys.readouterr().out
    args = parser.parse_args(["adjoint-test", "--kernels", "--grid", "32"])
    assert args.func(args) == 2          # --grid belongs to --strict


def test_forward_options_are_the_engines_own_in_wrf_exact_mode(monkeypatch):
    """Breakage: under GPUWM_WRF_EXACT=1 forward_options returned the default
    options while the engine compiled with woof.wrf_exact.effective_options,
    so "the forward kernel's own compiler options" was false in that mode."""
    from woof import wrf_exact
    from woof.ad.kernels import forward_options
    from woof.core import kernels
    assert forward_options("coriolis_map") == tuple(kernels.module_options("coriolis_map"))
    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    assert forward_options("coriolis_map") == wrf_exact.effective_options(
        kernels.module_options("coriolis_map"))
    assert forward_options("diffusion") == wrf_exact.effective_options(kernels.DIFFUSION_OPTIONS)


def test_wrf_exact_mode_is_refused_by_name(monkeypatch):
    """Breakage: GPUWM_WRF_EXACT=1 woof adjoint-test --kernels stopped with a
    raw NVRTC trace (the WRF-exact branch of coriolis_map.cu reads a tendency
    after writing it, which the generated in-out views do not follow)."""
    from woof import wrf_exact
    from woof.ad import kernels as adk
    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    with pytest.raises(adk.RefusedKernel, match="GPUWM_WRF_EXACT=1"):
        adk.DerivativeKernels("coriolis_map", options=("-std=c++17",))
    with pytest.raises(adk.RefusedKernel, match="GPUWM_WRF_EXACT=1"):
        from woof.ad import selftest
        selftest.run()
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    adk.DerivativeKernels("coriolis_map", options=("-std=c++17",))   # default mode builds


def test_adjoint_test_door_refuses_wrf_exact_mode():
    """The real door, in a process that selects WRF-exact mode: exit 2, one named line."""
    import os
    import subprocess
    env = dict(os.environ, GPUWM_WRF_EXACT="1", PYTHONSAFEPATH="1")
    done = subprocess.run([sys.executable, "-m", "woof", "adjoint-test", "--kernels"],
                          cwd=ROOT / "tests", env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 2, done.stdout + done.stderr
    assert "GPUWM_WRF_EXACT=1 is set" in done.stdout
    assert "Traceback" not in done.stdout + done.stderr


def test_door_help_and_docs_give_the_same_card_memory():
    """Breakage: the door's help said "under 1 GB" while the measured peak was
    1,096 MiB and docs/ad.md said 1.1 GB."""
    import re
    from woof.ad import cli
    door = re.findall(r"([\d.]+) GB", cli.__doc__)
    docs = re.findall(r"--kernels\s+# about \d+ s and ([\d.]+) GB",
                      (ROOT / "docs" / "ad.md").read_text(encoding="utf-8"))
    assert door and door == docs, (door, docs)
