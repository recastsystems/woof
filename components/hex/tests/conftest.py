"""Tier gates for the woof hex test battery.

Three things in this tree cannot run everywhere, and each one used to fail in
a way that told the reader nothing:

* **CUDA tests** compiled and ran kernels on whatever card was present, even
  on a box whose owner had asked that no GPU work happen there.
* **The x4.163842 full-physics tier** needs the re-derived free-memory
  floor (about 20.5 GiB: the measured x4 peak plus headroom).  On a
  smaller card it does not print "this card is too small"; it dies inside a
  CuPy allocation with an out-of-memory traceback several frames below
  anything a reader recognises.
* **The byte-pinned authority tier** (mesh, static, init, native history)
  needs about 6.9 GiB of files that ship with no fetch path and live on
  the reference node.  Without them four tests raise ``FileNotFoundError`` naming
  a path inside this checkout that has never existed on this machine, which
  reads as a broken checkout rather than a missing asset.

So each tier gets a gate that names the concrete breakage, and each gate
fails closed.  The marker discipline is woof's, deliberately: a convention
that depends on every author remembering a decorator fails open, and woof
measured what that costs -- 34 CUDA gates once compiled and ran on a machine
that had been declared off limits, because an unmarked test is not excluded
by ``-m "not gpu"``.  Detection here is by AST, and an explicit marker is
additive rather than the only route in.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
from typing import Iterable

import pytest

# Kernel numerics for the battery (fast is the door default, strict is the opt-in).
# The battery's compile-option, oracle and replay tests pin the strict route, the one that is bitwise to
# native MPAS, so the battery names strict, and so does every subprocess it starts.  Tests of the fast
# default select it themselves (test_numerics.py).
os.environ["WOOF_HEX_NUMERICS"] = "strict"
os.environ["GPUWM_NUMERICS"] = "strict"
# The mesh cache (woof.hex.mesh_cache, on by default under the cache root) is off for the battery: a test's stand-in
# for the mesh stage must never store an entry in the runner's own cache. Its tests name a folder of their own.
os.environ["WOOF_HEX_MESH_CACHE"] = "off"
# No test downloads geography: a door run on a stand-in stage would fetch 2.7 GB on a machine that has none.
os.environ["WOOF_GEOG_FETCH"] = "off"
# A test machine's own setting that no part of the package reads: a command says so in one line (woof.hex.switches), which
# would stand in front of the lines the help tests count.
os.environ.pop("WOOF_HEX_NO_PROGRESS_BAR", None)

# A bash started without a terminal first reads the file BASH_ENV names. THE BREAKAGE THIS PREVENTS (22 Dec 2026, the
# release battery on a rented machine): that file set PATH, so the scripts under test ran the machine's own programs, or
# none, in place of the stand-ins their tests had put first on PATH. 17 tests failed, and the OpenMP guard test asked
# the machine's ldd about a file that is no program.
os.environ.pop("BASH_ENV", None)


ROOT = Path(__file__).resolve().parents[1]

import importlib.abc
import importlib.util
import sys

# This tree's own src comes first, in this process and in every subprocess a test starts.
# THE BREAKAGE THIS PREVENTS: an installed woof hex (0.4.x in a shared venv) shadowed the tree's hexcore, and
# tests that start `python -m woof.hex.ad.record` (or any `-m hexcore...`) in a subprocess could not find the
# package at all, because sys.path does not travel to a child; test_ad_record_cpu.py failed 5 times on that alone.
_SRC = str(ROOT / "src")
while _SRC in sys.path:
    sys.path.remove(_SRC)
sys.path.insert(0, _SRC)
_inherited = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != _SRC]
os.environ["PYTHONPATH"] = os.pathsep.join([_SRC, *_inherited])

# The engine this tree declares must be the one installed.
# THE BREAKAGE THIS PREVENTS: run on an interpreter with no woof, or an older gpuwm 2.9.12 build without
# woof.backend / woof.hip_backend / woof.gpu_smi, 308 door tests failed on ModuleNotFoundError and hid the
# failures that are real.  One refusal that names the fix replaces those hundreds of tracebacks.
_MISSING_ENGINE = [name for name in ("woof", "woof.backend", "woof.hip_backend", "woof.gpu_smi")
                   if importlib.util.find_spec(name.split(".")[0]) is None
                   or importlib.util.find_spec(name) is None]
if _MISSING_ENGINE:
    raise pytest.UsageError(
        f"this interpreter ({sys.executable}) lacks {', '.join(_MISSING_ENGINE)}: it does not carry the woof "
        "engine this tree declares in pyproject.toml.  Build the test environment with "
        "`sh tools/battery/test_env.sh <venv-dir>` and run pytest with <venv-dir>/bin/python")

# The x4 runner in the layout this tree runs in (tests/_layout.py).
from _layout import RUNNER_PATH  # noqa: E402

import woof.hex  # noqa: E402

if Path(woof.hex.__file__).resolve().parent != (ROOT / ".." / ".." / "woof" / "hex").resolve():
    raise pytest.UsageError(
        f"hexcore resolves to {Path(woof.hex.__file__).resolve().parent}, not this tree's src/hexcore: an "
        "installed woof hex is shadowing the code under test")

from woof.hex.device_admission import native_device_floor_bytes  # noqa: E402

#: Free device memory the x4.163842 full-physics tier requires: the same
#: measured floor the driver admits on (the merged-tip x4 peak plus the
#: shared headroom), read from the one admission
#: surface so this gate cannot drift from the gate the run itself applies.
X4_FULL_PHYSICS_BYTES = native_device_floor_bytes()

#: Honoured under both spellings.  A box configured for the engine sets
#: GPUWM_NO_LOCAL_GPU; the port must not quietly ignore that and light up the
#: same card from a different distribution.
_GPU_BAN_VARIABLES = ("WOOF_HEX_NO_LOCAL_GPU", "GPUWM_NO_LOCAL_GPU")

NO_LOCAL_GPU = any(
    os.environ.get(name, "") not in ("", "0") for name in _GPU_BAN_VARIABLES
)

#: The one switch for every card test: HEX_TEST_CUDA=1 says "this card is held for these tests".
CARD_SWITCH = "HEX_TEST_CUDA"


def _card_switches() -> dict[str, str]:
    """HEX_TEST_CUDA and the switches single families of tests read for the same thing (the referee tools' list)."""
    path = ROOT / "tools" / "hx11_referee" / "grants.txt"
    rows = {CARD_SWITCH: "1"}
    if path.is_file():
        rows.update(line.strip().split("=", 1) for line in path.read_text(encoding="utf-8").splitlines()
                    if "=" in line and not line.lstrip().startswith("#"))
    return rows


# THE BREAKAGE THIS PREVENTS (20 Dec 2026): the documented card command sets HEX_TEST_CUDA, and 20 families of card
# tests each read a switch of their own. 801 NOAA physics comparisons had such a switch and no card mark, so the card
# run left them out without a word and was green. HEX_TEST_CUDA=1 now turns on every one, and a test behind any of
# these switches carries the card mark (_cupy_scope).
CARD_SWITCHES = _card_switches()
if os.environ.get(CARD_SWITCH) == "1" and not NO_LOCAL_GPU:
    for _name, _value in CARD_SWITCHES.items():
        os.environ.setdefault(_name, _value)

if NO_LOCAL_GPU:
    # Planted where every route converges.  The marker automation cannot see
    # transitive device contact -- a helper three imports deep that allocates
    # -- and the CUDA runtime can.  An import-level ban was considered and
    # rejected: importing cupy is not the crime, opening the device is.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


# The host-preparation cache (woof.hex.prep_cache) is off for the battery unless
# a test turns it on for itself.  THE BREAKAGE THIS PREVENTS: a test that
# monkeypatches a helper inside a cached function to provoke a refusal would
# be served the earlier test's stored result for the same mesh, and the
# battery would also write cache entries into the runner's home directory.
# tests/test_prep_cache.py enables it explicitly against a temporary root.
os.environ.setdefault("WOOF_HEX_PREP_CACHE", "off")
# Kernel caching has its own switch. Keep test compiles out of the user's
# cache as well; cache tests opt in with an isolated directory.
os.environ.setdefault("WOOF_HEX_KERNEL_PREWARM", "off")
# The host-memory budget keeps its holders host-wide (first_look.budget_holders, /dev/shm): a test session
# keeps its own, so its steps neither wait for nor count another session's.
if "WOOF_HEX_HOST_BUDGET_DIR" not in os.environ:   # removed at the end: every run left one in the temporary folder
    os.environ["WOOF_HEX_HOST_BUDGET_DIR"] = __import__("tempfile").mkdtemp(prefix="gpuwm-hex-budget-")
    __import__("atexit").register(__import__("shutil").rmtree, os.environ["WOOF_HEX_HOST_BUDGET_DIR"], True)

# The MPAS route's first-use physics-resources build is off for the battery.
# THE BREAKAGE THIS PREVENTS: a test that registers hex-cuda slots without a
# packet would fetch upstream tables and run gfortran for minutes, writing into
# the runner's home cache.  Tests that exercise first use replace
# woof.hex.mpasphys.resources_build.ensure_packet themselves.
os.environ.setdefault("WOOF_HEX_PHYSICS_RESOURCES_FIRST_USE", "off")

# A copied checkout can carry another host's queue settings. Tests that
# exercise site configuration supply their own file explicitly.
os.environ.setdefault("HEX_SITE_FILE", os.devnull)


# Process-wide state a door or the physics resolver sets for the rest of ITS process is put back after every test.
# A door sets its run knobs in os.environ for the drivers and rank processes it starts (the forecast door's
# WOOF_HEX_STORE_HISTORY, a joined host's WOOF_HEX_PROCESS_TRANSPORT=nccl), and the resolver registers the species
# rows it derives from the engine's plan (woof.hex.species_row._ENGINE_ROWS, mp_tempo@900 for tempo_edmf): right for one
# forecast per process, a leak in a battery that runs fourteen thousand tests in one.
# THE BREAKAGE THIS PREVENTS (hex 0.7.0 rehearsal, the installed pair's G0 in one serial process, 27 Nov 2026): seven
# tests that pass alone failed after earlier ones. test_forecast_door left the store-history knob on, so the plain
# default output stream carried swdnb and the ArWen history snapshot asked its stub for a cloud selection;
# test_engine_route_multihost left the halo transport on nccl, so a shared-memory rank test took the NCCL bootstrap;
# test_derived_species_row left mp_tempo@900 registered, so the selector lookup and the frame labels met a row their
# tests never made. tests/test_run_state_restored.py pins the restore.
# The compiles' memory budget is the same kind of state (20 Dec 2026): a gfs_v17 door test left its run's price in
# woof.hex.compile_memory, and the compile pool's default read 2 workers where 8 were due.
# (WOOF) "WOOF_" too: the rename spells the hex knobs WOOF_HEX_*, and with GPUWM_ alone a door's
# WOOF_HEX_PROCESS_TRANSPORT=nccl outlived its test (tests/test_run_state_restored.py)
_RUN_KNOB_PREFIXES = ("GPUWM_", "WOOF_", "NCCL_", "BINDER_", "HEX_")
_RUN_KNOB_NAMES = ("CUDA_VISIBLE_DEVICES",)
_DOOR_HISTORY_KNOBS = ("WOOF_HEX_STORE_HISTORY", "WOOF_HEX_HISTORY_FIELDS")


def _run_knobs() -> dict[str, str]:
    return {name: value for name, value in os.environ.items()
            if name.startswith(_RUN_KNOB_PREFIXES) or name in _RUN_KNOB_NAMES}


@pytest.fixture(autouse=True)
def _roomy_host(monkeypatch):
    """The doors read this computer's free memory (woof.hex.host_need): a test's answer must not follow what else runs
    on the machine. A test of that check sets its own figure."""
    from woof.hex import host_need
    monkeypatch.setattr(host_need, "available_mib", lambda: 1 << 20)


@pytest.fixture(autouse=True)
def _process_run_state_restored():
    knobs = _run_knobs()
    # Each test also starts without the history knobs the forecast door writes for its route (woof.hex.store_history),
    # whatever the runner's environment holds; they come back after it with the rest.
    for name in _DOOR_HISTORY_KNOBS:
        os.environ.pop(name, None)
    from woof.hex import species_row
    engine_rows = dict(species_row._ENGINE_ROWS)
    from woof.hex import compile_memory
    compile_state = [(held, dict(held)) for held in (compile_memory._held_for_run, compile_memory._shared_by)]
    numerics_state = _numerics_state()
    yield
    for held, before in compile_state:
        held.update(before)
    for name in set(_run_knobs()) - set(knobs):
        os.environ.pop(name, None)
    for name, value in knobs.items():
        if os.environ.get(name) != value:
            os.environ[name] = value
    if species_row._ENGINE_ROWS != engine_rows:
        species_row._ENGINE_ROWS.clear()
        species_row._ENGINE_ROWS.update(engine_rows)
    _restore_numerics_state(numerics_state)


# The process numerics mode of woof.hex.numerics and of the engine (woof.numerics) is module state, not environment:
# THE BREAKAGE THIS PREVENTS (hex 0.7.7 fold, G0 on the installed pair): since hex asks the engine to agree on one
# mode per process (numerics._check_engine -> woof.numerics.select), the engine mode bound strict by the battery's
# first compile (GPUWM_NUMERICS=strict above) refused every later fast test in the same worker with "process numerics
# is already strict; requested fast needs a fresh process" (shortwave dispatch, GF compile cache, FCT replay, the fast
# front door), and the global door priced a gfs_v17 card under the wrong mode, depending only on test order. Each
# test starts with the engine mode unbound, as in a fresh process (it is read from the environment at the first
# compile), and ends with the numerics state it found. The mode of hex starts unbound too: a module's own fixture that
# bound it strict left the price of a gfs_v17 card strict for the next module on that worker (21 Dec 2026).
def _numerics_state():
    from woof.hex import numerics as hex_numerics
    try:
        from woof import numerics as engine_numerics
    except ModuleNotFoundError:
        engine_numerics = None
    state = (hex_numerics._mode, hex_numerics._bound,
             engine_numerics, None if engine_numerics is None else getattr(engine_numerics, "_mode", None))
    if engine_numerics is not None and hasattr(engine_numerics, "_mode"):
        engine_numerics._mode = None
    hex_numerics._mode, hex_numerics._bound = None, False
    return state


def _restore_numerics_state(state):
    from woof.hex import numerics as hex_numerics
    hex_numerics._mode, hex_numerics._bound = state[0], state[1]
    if state[2] is not None and hasattr(state[2], "_mode"):
        state[2]._mode = state[3]


@pytest.fixture
def cpu_physics_phase_release(monkeypatch):
    """Keep CPU transaction fakes independent of CuPy device allocation.

    The phase allocator has its own stand-in-device tests. These callers
    exercise the physics transaction with NumPy arrays and no device.
    """
    from contextlib import nullcontext
    from woof.hex import device_memory_release

    monkeypatch.setattr(device_memory_release, "phase_release", lambda name: nullcontext())


# ---------------------------------------------------------------------------
# a test that reaches for CuPy on a machine without it
# ---------------------------------------------------------------------------
#: THE BREAKAGE THIS PREVENTS (21 Dec 2026): the public battery runs without CuPy.  Planning a physics selection asks
#: the engine's column seam, which imports CuPy, so about 160 tests of the doors and of the default physics failed
#: there on its absence (an import error, a door's refusal, or a description that came back empty) and buried every
#: other result.  On a machine without CuPy, a test that tried to import it and then failed is reported as skipped,
#: with the reason; a test that fails without reaching for CuPy still fails.  Where CuPy is installed (every node and
#: card run) nothing here acts.
_CUPY_MISSING = importlib.util.find_spec("cupy") is None
_CUPY_WORDS = ("No module named 'cupy", "column seam could not be imported")


class _CupyReach(importlib.abc.MetaPathFinder):
    """Notes that the running test asked for CuPy; it finds nothing itself."""

    reached = False

    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in ("cupy", "cupyx", "cupy_backends"):
            type(self).reached = True
        return None


if _CUPY_MISSING:
    sys.meta_path.insert(0, _CupyReach())


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None):
    _CupyReach.reached = False
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    report = yield
    if (_CUPY_MISSING and report.failed and call.when in ("setup", "call")
            and (_CupyReach.reached or any(word in report.longreprtext for word in _CUPY_WORDS))):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), (item.location[1] or 0) + 1,
                           "Skipped: needs the CuPy package, which this machine does not have (every card run has it)")
    return report


@pytest.fixture(autouse=True)
def _a_tests_door_gives_the_signals_back():
    """THE BREAKAGE THIS PREVENTS (one process over 339 test files, 24 Dec 2026): a test that calls the forecast door in
    this process leaves the door's SIGTERM and Ctrl-C handlers in place (woof.hex.stop_signal.install). A SIGTERM another
    program sent to the test run was then taken as a forecast's stop: the run went on, and every step loop of a later test
    ended with ``Stopped: 143`` (eight tests of tests/test_mpasphys_runtime_execution_v842.py, which pass without it).
    A forecast is one process; a test is not, and a test run that is told to stop stops."""
    import signal
    before = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)}
    yield
    module = sys.modules.get("woof.hex.stop_signal")
    if module is None:
        return
    for number, handler in before.items():
        if signal.getsignal(number) is module._handler and handler is not module._handler:
            signal.signal(number, handler)
    if module.requested() or module._state.door_pid is not None:
        module.reset()


@pytest.fixture(autouse=True)
def _recovery_on_ranks_is_one_tests():
    """THE BREAKAGE THIS PREVENTS (public battery, 21 Dec 2026): a test that drives the ranks' step loop marks the
    process as on ranks (woof.hex.forecast_resume.on_ranks: a recovery there keeps its shorter step to the end), and in a
    serial run every recovery test after it ran as on ranks: six of tests/test_forecast_resume.py failed there and
    passed alone.  A forecast is one process; a test is not."""
    yield
    module = sys.modules.get("woof.hex.forecast_resume")
    if module is not None:
        module._on_ranks = False


def pytest_configure(config: pytest.Config) -> None:
    for line in (
        "gpu: needs a CUDA device and cupy; auto-applied to any test whose "
        "module or function imports cupy",
        "bigcard: needs the x4.163842 full-physics free-memory floor "
        f"({X4_FULL_PHYSICS_BYTES / 1024**3:.1f} GiB, the re-derived "
        "measured requirement)",
        "assets: needs the byte-pinned mesh/static/init/native-authority "
        "files, which ship with no fetch path",
        "slow: minutes rather than seconds",
    ):
        config.addinivalue_line("markers", line)
    _link_held_out_receipts()


def pytest_unconfigure(config: pytest.Config) -> None:
    if not hasattr(config, "workerinput"):   # the controller, or a run without workers
        _unlink_held_out_receipts()


# ---------------------------------------------------------------------------
# tier 1: the GPU marker, detected rather than declared
# ---------------------------------------------------------------------------
#: The words a test skips with when the host has no card.
_NO_CARD = re.compile(r"\b(no|needs?|requires?)\b[^.;]{0,40}\b(CUDA|GPU)\b")


#: A parameter that names the host's case of a test that also has a card case.
_HOST_CASE = re.compile(r"(^|-)(host|cpu)(-|]|$)")


def _skip_words(node: ast.AST, *, own: bool = False) -> str | None:
    """The text of the skip in ``node`` (with ``own``, of the call itself), "" when it is not a literal, else None."""
    for call in ([node] if own else ast.walk(node)):
        if isinstance(call, ast.Call) and getattr(call.func, "attr", None) in ("skip", "skipif"):
            words = [*call.args, *(key.value for key in call.keywords if key.arg == "reason")]
            return " ".join(part.value for word in words for part in ast.walk(word)
                            if isinstance(part, ast.Constant) and isinstance(part.value, str))
    return None


def _cupy_scope(source: str) -> tuple[bool, frozenset[str], frozenset[str]]:
    """Return ``(whole_module, {functions that reach cupy}, {names that ask for a card another way})``.

    Per-function rather than per-file because one file in woof carried a
    single cupy import at line 1548 while its other two hundred tests
    deliberately stubbed cupy out; marking the whole module would have
    excluded them all from every CPU run.
    """

    try:
        tree = ast.parse(source)
    except SyntaxError:  # pragma: no cover - a broken test file fails louder
        return False, frozenset(), frozenset()

    def _touches(node: ast.AST) -> bool:
        for child in ast.walk(node):
            if isinstance(child, ast.Import):
                if any(alias.name.split(".")[0] == "cupy" for alias in child.names):
                    return True
            elif isinstance(child, ast.ImportFrom):
                if (child.module or "").split(".")[0] == "cupy":
                    return True
            elif isinstance(child, ast.Call):
                function = child.func
                name = getattr(function, "attr", None) or getattr(function, "id", None)
                if name == "importorskip" and child.args:
                    first = child.args[0]
                    if isinstance(first, ast.Constant) and first.value == "cupy":
                        return True
        return False

    module_level: list[ast.AST] = [
        node
        for node in tree.body
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    whole_module = any(_touches(node) for node in module_level)

    # What asks for a card in this module: a mark bound to a card switch (`GPU = skipif(environ.get(SWITCH) ...)`), a
    # helper or fixture that skips without one, and whatever uses either.
    asks: set[str] = set()
    for node in module_level:   # the same, taken from a neighbouring test module
        beside = ROOT / "tests" / f"{getattr(node, 'module', None)}.py"
        if isinstance(node, ast.ImportFrom) and not node.level and beside.is_file() and beside.name != "conftest.py":
            theirs = _cupy_scope(beside.read_text(encoding="utf-8"))[2]
            asks |= {alias.asname or alias.name for alias in node.names if alias.name in theirs}

    def _switched(node: ast.AST) -> bool:
        return any(isinstance(part, ast.Constant) and part.value in CARD_SWITCHES for part in ast.walk(node))

    def _asks(node: ast.AST) -> bool:
        for part in ast.walk(node):
            if isinstance(part, ast.Name) and part.id in asks:
                return True
            if isinstance(part, ast.If) and _switched(part.test) and _skip_words(part) is not None:
                return True
            if isinstance(part, ast.Call) and _NO_CARD.search(_skip_words(part, own=True) or ""):
                return True
        return False

    named = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    before = -1
    while before != len(asks):
        before = len(asks)
        for node in module_level:
            if isinstance(node, ast.Assign) and (_asks(node.value) or _switched(node.value)):
                asks |= {target.id for target in node.targets if isinstance(target, ast.Name)}
        for node in named:
            parameters = {argument.arg for argument in (*node.args.args, *node.args.kwonlyargs)}
            if (_asks(node) or parameters & asks or any(_switched(mark) for mark in node.decorator_list)):
                asks.add(node.name)
    whole_module = whole_module or "pytestmark" in asks
    functions = {node.name for node in named if _touches(node) or any(
        isinstance(part, ast.Attribute) and part.attr == "gpu" for mark in node.decorator_list for part in ast.walk(mark))}
    return whole_module, frozenset(functions), frozenset(asks)


# ---------------------------------------------------------------------------
# tier 4: the measurement receipts under evidence/
#
# A shipped number in this tree is checked against the receipt that produced
# it -- the ledger a footprint row was fitted from, the contract run an
# admission anchor was earned by.  Those receipts live under `evidence/`, and
# `evidence/` is deliberately HELD OUT of every published surface: it carries
# home-directory paths and node labels.  The assembled public tree drops it,
# and the sdist packs exactly one member of it.
#
# THE BREAKAGE THIS GATE PREVENTS, measured 2026-08-27 on two independent
# surfaces: 30 of these tests failed on an assembled public tree
# (evidence/assembly-rehearsal-20260827/) and about 28 in a fresh-venv run of
# the sdist a user unpacks (evidence/xmachine-20260827/).  `ci.yml` runs on
# push, so the first public act would have gone red on the release commit --
# every one of them raising FileNotFoundError on a path inside the checkout
# that never existed on the reader's machine, which reads as a broken
# distribution rather than a record that does not travel.
#
# THE DISCRIMINATOR IS THE DISTRIBUTION, NOT THE FILE, and that is the whole
# design.  "This tree does not carry its receipts" is a skip.  "This tree
# carries its receipts and the one this row names is not among them" is a
# FAILURE, and it is exactly the defect the anchor gates were written to
# catch: a row citing a measurement nobody can check.  A per-file existence
# test would collapse the two into one answer and retire a real gate while
# looking like it fixed a packaging problem.
# ---------------------------------------------------------------------------
RECEIPTS = ROOT / "evidence"

#: The one member of `evidence/` that travels.  MANIFEST.in packs it by name
#: because README.md and docs/source-matrix.md link it: it is what tells a
#: reader that an `evidence/...` reference names the IDENTITY of a
#: measurement rather than a file they are missing.  Its presence therefore
#: says nothing about whether the receipts themselves are here, which is why
#: it is excluded from the question below rather than answering it.
RECEIPT_POINTER = "EVIDENCE.md"


#: A folder of receipts held out of this tree, for a gate that runs the receipt checks on a tree that does not carry
#: them (the public export, a wheel's sdist): ``WOOF_HEX_EVIDENCE=/path/to/evidence pytest ...``.  Each of its
#: entries is linked into ``evidence/`` for the session, and the links are removed when the session ends; an entry
#: the tree carries itself is never replaced.  THE BREAKAGE THIS PREVENTS (the 0.7.14 gate): the gate tested the
#: public export, which leaves the receipts out on purpose, so 60 checks of the card-type, card-memory, time-step and
#: regional tables against their measurements skipped, and a wrong number in a table that decides whether a forecast
#: fits a card would have reached a release unchecked.
RECEIPTS_ENVIRONMENT = "WOOF_HEX_EVIDENCE"


def _link_held_out_receipts() -> None:
    folder = os.environ.get(RECEIPTS_ENVIRONMENT, "").strip()
    if not folder:
        return
    source = Path(folder).expanduser().resolve()
    if not source.is_dir():
        raise pytest.UsageError(f"{RECEIPTS_ENVIRONMENT}={folder} is not a folder of receipts")
    RECEIPTS.mkdir(exist_ok=True)
    for entry in sorted(source.iterdir()):
        if entry.name == RECEIPT_POINTER:
            continue
        link = RECEIPTS / entry.name
        try:
            link.symlink_to(entry, target_is_directory=entry.is_dir())
        except FileExistsError:   # the tree's own, or a worker linked it first
            continue


def _unlink_held_out_receipts() -> None:
    folder = os.environ.get(RECEIPTS_ENVIRONMENT, "").strip()
    if not folder:
        return
    source = Path(folder).expanduser().resolve()
    for link in RECEIPTS.iterdir() if RECEIPTS.is_dir() else ():
        if link.is_symlink() and Path(os.readlink(link)).parent == source:
            link.unlink()


def receipts_carried() -> bool:
    """Does THIS tree carry the measurement receipts at all?"""

    if not RECEIPTS.is_dir():
        return False
    return any(entry.name != RECEIPT_POINTER for entry in RECEIPTS.iterdir())


RECEIPTS_ABSENT_REASON = (
    "this tree does not carry the measurement receipts under evidence/ (a gate names the folder that holds them "
    f"with {RECEIPTS_ENVIRONMENT}).  "
    "They are held out of every published surface on purpose -- the receipts "
    "carry home-directory paths and node labels -- so the assembled public "
    "tree drops the directory and the sdist packs only "
    f"evidence/{RECEIPT_POINTER}, the pointer that explains the convention.  "
    "This test reads a receipt to check a shipped number against the "
    "measurement that produced it, and with the receipt absent there is "
    "nothing to check.  A HELD-OUT RECORD, NOT A BROKEN CHECKOUT: in a tree "
    "that does carry its receipts this same test fails rather than skips "
    "when the one it names is missing"
)


@pytest.fixture
def receipts() -> Path:
    """The receipt tree, or a skip that says why it is not here.

    Requesting this fixture is how a test declares "I read a receipt".  It is
    a fixture rather than a marker so that the gate travels with the test
    function that needs it and cannot be applied to a whole module by
    accident -- three of the six files involved have members that must keep
    running on a published tree, including the negative controls that assert
    the anchor gates refuse a receipt path which does not exist.
    """

    if not receipts_carried():
        pytest.skip(RECEIPTS_ABSENT_REASON)
    return RECEIPTS


# ---------------------------------------------------------------------------
# tier 2: the byte-pinned authority assets
# ---------------------------------------------------------------------------
_AUTHORITY_LITERAL = re.compile(
    r"^AUTHORITY_PINS[^=]*=\s*(?P<body>\{.*?^\})", re.DOTALL | re.MULTILINE
)


def _authority_relative_paths() -> tuple[str, ...]:
    """The pinned authority paths, read without importing the runner.

    The runner is 163 KB and pulls numpy and netCDF4 at import; paying that
    on every collection to learn nine filenames is not a trade worth making,
    and a conftest that imports the module under test is its own hazard.
    """

    try:
        source = RUNNER_PATH.read_text(encoding="utf-8")
    except OSError:  # pragma: no cover - only outside a checkout
        return ()
    match = _AUTHORITY_LITERAL.search(source)
    if match is None:  # pragma: no cover - the literal moved; fail open loudly
        return ()
    try:
        pins = ast.literal_eval(match.group("body"))
    except (ValueError, SyntaxError):  # pragma: no cover
        return ()
    return tuple(
        str(pin["relative_path"])
        for pin in pins.values()
        if isinstance(pin, dict) and "relative_path" in pin
    )


def _missing_authorities() -> tuple[str, ...]:
    return tuple(
        relative
        for relative in _authority_relative_paths()
        if not (ROOT / relative).is_file()
    )


def _authority_touching_functions(source: str) -> frozenset[str]:
    """Test functions that open a byte-pinned authority file.

    Detected on ``default_authority_paths``, the one accessor that turns a
    pin into a path on disk.  Reading ``AUTHORITY_PINS`` itself is not
    detected and must not be: several tests assert on the pin metadata --
    byte counts, digest shapes -- and those are exactly the tests that should
    keep running on a box with no assets, because they are what proves the
    pins are well formed before anyone spends 6.9 GiB fetching files.
    """

    try:
        tree = ast.parse(source)
    except SyntaxError:  # pragma: no cover
        return frozenset()
    functions: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for child in ast.walk(node):
            if (
                isinstance(child, ast.Attribute)
                and child.attr == "default_authority_paths"
            ) or (isinstance(child, ast.Name) and child.id == "default_authority_paths"):
                functions.add(node.name)
                break
    return frozenset(functions)


# ---------------------------------------------------------------------------
# tier 3: device capacity
# ---------------------------------------------------------------------------
def free_device_bytes() -> int | None:
    """Free memory on device 0, or ``None`` when there is no usable device.

    Answers ``None`` under the ban WITHOUT importing cupy, because importing
    it and asking for a device count is itself device contact and used to
    happen on every pytest invocation on this box.
    """

    if NO_LOCAL_GPU:
        return None
    try:
        import cupy
    except Exception:
        return None
    try:
        if cupy.cuda.runtime.getDeviceCount() < 1:
            return None
        free, _total = cupy.cuda.runtime.memGetInfo()
        return int(free)
    except Exception:  # pragma: no cover - driver present but unusable
        return None


def _bigcard_reason() -> str | None:
    if NO_LOCAL_GPU:
        return (
            "GPU work is banned on this box by "
            f"{'/'.join(_GPU_BAN_VARIABLES)}; the x4.163842 full-physics tier "
            "belongs on the dedicated device"
        )
    free = free_device_bytes()
    if free is None:
        return (
            "no CUDA device with a working cupy is reachable, and the "
            "x4.163842 full-physics tier needs "
            f"{X4_FULL_PHYSICS_BYTES / 1024**3:.1f} GiB of free device "
            "memory (the re-derived measured floor) -- there is nothing "
            "here to hold it"
        )
    if free < X4_FULL_PHYSICS_BYTES:
        return (
            "this card has "
            f"{free / 1024**3:.1f} GiB free and the x4.163842 full-physics "
            "tier needs "
            f"{X4_FULL_PHYSICS_BYTES / 1024**3:.1f} GiB (the measured "
            "floor: the x4 peak plus shared headroom).  It "
            "would not fail a check, it would die inside a CuPy allocation "
            "part-way through a run.  In practice that is a 32 GiB device"
        )
    return None


def pytest_collection_modifyitems(
    config: pytest.Config, items: Iterable[pytest.Item]
) -> None:
    missing = _missing_authorities()
    assets_skip = pytest.mark.skip(
        reason=(
            "byte-pinned authority assets are absent from this checkout "
            f"({len(missing)} of {len(_authority_relative_paths())} missing, "
            f"first: {missing[0] if missing else '-'}).  They are about "
            "6.9 GiB of mesh, static, init and native-history files that "
            "woof hex ships with no fetch path; they live on the dedicated "
            "node.  This is a missing asset, not a broken checkout"
        )
    )
    gpu_ban_skip = pytest.mark.skip(
        reason=(
            f"{'/'.join(_GPU_BAN_VARIABLES)} is set: GPU work belongs on the "
            "dedicated device"
        )
    )
    bigcard_reason = _bigcard_reason()
    bigcard_skip = (
        pytest.mark.skip(reason=bigcard_reason) if bigcard_reason else None
    )

    # Parametrized tests share source. Parse each module once per collection,
    # rather than once per item in every xdist worker. Keep this cache local:
    # another pytest.main() call may collect edited sources in the same process.
    scopes: dict[Path, tuple[bool, frozenset[str], frozenset[str], frozenset[str]]] = {}
    for item in items:
        path = Path(str(getattr(item, "fspath", "")))
        if path not in scopes:
            try:
                source = path.read_text(encoding="utf-8")
            except OSError:  # pragma: no cover
                source = ""
            scopes[path] = (*_cupy_scope(source),
                            _authority_touching_functions(source))
        whole_module, cupy_functions, card_functions, authority_functions = scopes[path]
        name, _, case = item.name.partition("[")
        # `test[host]` and `test[cuda]` are one function: its host case stays a CPU test
        if whole_module or name in cupy_functions or (name in card_functions and not _HOST_CASE.search(case)):
            item.add_marker(pytest.mark.gpu)

        if item.name.split("[")[0] in authority_functions:
            item.add_marker(pytest.mark.assets)

        if NO_LOCAL_GPU and item.get_closest_marker("gpu") is not None:
            item.add_marker(gpu_ban_skip)
        if missing and item.get_closest_marker("assets") is not None:
            item.add_marker(assets_skip)
        if bigcard_skip is not None and item.get_closest_marker("bigcard") is not None:
            item.add_marker(bigcard_skip)
        not_carried = _not_carried_folded(item)
        if not_carried is not None:
            item.add_marker(pytest.mark.skip(reason=not_carried))


# (WOOF) Checks of gpuwm-hex's own distribution and repository, which a tree that folds this package in under
# another import name does not carry: gpuwm-hex's pyproject.toml, setup.py, MANIFEST.in, NOTICE,
# THIRD-PARTY-NOTICES.txt and engine-patches/, its wheel layout, its Rust crates (rust/) and vendored METIS
# sources (third_party/), and its release tooling on its own repository layout.  The folding tree declares and
# checks its own distribution, and ships the helpers those crates build prebuilt.  Each row names what is not
# carried; nothing here skips in this repository's own layout.
_NOT_CARRIED_FILES = {
    "test_packaging_declaration.py": "gpuwm-hex's pyproject.toml, MANIFEST.in and sdist",
    "test_wheel_platform_check.py": "gpuwm-hex's wheel layout and publish workflow",
    "test_licence_notices.py": "gpuwm-hex's NOTICE, THIRD-PARTY-NOTICES.txt and licenses/ "
                               "(the folding tree's NOTICE carries this NOTICE under its own heading)",
    "test_s2s_renderer_packaging.py": "gpuwm-hex's setup.py",
    "test_gpmetis_bundled.py": "gpuwm-hex's vendored METIS sources (third_party/); hex_gpmetis ships prebuilt",
    "test_repin_source_tables.py": "gpuwm-hex's repository layout, where its repin tool runs",
    "test_no_woof_module_imports.py": "a rule of gpuwm-hex's own package, which must not import WOOF; here it is WOOF's",
}
_NOT_CARRIED_TESTS = {
    "test_engine_bridges_bundled.py::test_source_prebuilts_match_this_tree_so_publish_can_build":
        "gpuwm-hex's engine-patches/",
    "test_engine_bridges_bundled.py::test_pinned_chemistry_converter_provenance_is_the_trees":
        "gpuwm-hex's engine-patches/ (the converter's provenance hashes its chemistry, HAILCAST, globe-line and "
        "levels-winds patches)",
    "test_engine_bridges_bundled.py::test_the_surface_series_lock_follows_the_gpuwm_the_map_programs_come_from":
        "gpuwm-hex's engine-patches/",
    "test_wind_max.py::test_the_converter_passes_the_maximum_to_the_maps": "gpuwm-hex's engine-patches/",
    "test_ugwp_oro.py::test_a_builder_of_another_method_is_refused": "gpuwm-hex's rust/ugwp-oro crate",
    "test_netcdf_copy_packaged.py::test_the_sdist_carries_the_copier_crate_and_not_its_build_output":
        "gpuwm-hex's MANIFEST.in and rust/netcdf-copy",
    "test_netcdf_copy_packaged.py::test_the_wheel_build_installs_the_copier_into_libexec": "gpuwm-hex's setup.py",
    "test_obs_scorer_optional.py::test_setup_builds_the_scorer_only_from_a_source_checkout": "gpuwm-hex's setup.py",
    "test_static_coordinate_precision.py::test_the_wheel_bundles_a_static_builder_that_holds_binary64":
        "gpuwm-hex's setup.py",
    "test_physics_resources_build.py::test_the_crate_builds_every_decoder_the_builder_binds":
        "gpuwm-hex's rust/physics-tables crate",
    "test_physics_route_resources.py::test_the_pool_reader_is_gpuwm_24b6f08_byte_for_byte":
        "gpuwm-hex's rust/physics-pool crate",
    "test_physics_route_resources.py::test_the_pool_reader_is_gpuwm_24b6f08_plus_the_field_parallel_transport":
        "gpuwm-hex's rust/physics-pool crate",
    "test_physics_route_resources.py::test_the_pool_transport_takes_the_cpus_it_may_use":
        "gpuwm-hex's rust/physics-pool crate",
    "test_libm_batch_packaged.py::test_setup_names_the_bridge_by_the_runtime_source_key": "gpuwm-hex's setup.py",
    "test_engine_support.py::test_the_minimum_the_range_and_the_list_agree": "gpuwm-hex's dependency on a gpuwm package",
    "test_engine_support.py::test_the_pages_quote_the_sentence": "gpuwm-hex's dependency on a gpuwm package",
    "test_engine_support.py::test_the_manual_quotes_the_feature_table": "gpuwm-hex's dependency on a gpuwm package",
}
#: a fixture that loads gpuwm-hex's setup.py
_NOT_CARRIED_FIXTURES = {"hexsetup": "gpuwm-hex's setup.py"}


def _not_carried_folded(item: pytest.Item) -> str | None:
    from _layout import FOLDED, NOT_CARRIED_FOLDED

    if not FOLDED:
        return None
    module = Path(str(getattr(item, "fspath", ""))).name
    what = (_NOT_CARRIED_FILES.get(module)
            or _NOT_CARRIED_TESTS.get(f"{module}::{item.name.split('[')[0]}")
            or next((why for name, why in _NOT_CARRIED_FIXTURES.items()
                     if name in getattr(item, "fixturenames", ())), None))
    return None if what is None else f"{NOT_CARRIED_FOLDED}: {what}"


def _holds_a_stand_in(module, real) -> bool:
    held = [vars(module).get(name) for name in ("cp", "cupy", "xp")]
    return any(isinstance(value, type(sys)) and value is not real and value.__name__ in ("cupy", "numpy")
               and vars(module).get("np") is not value for value in held)


@pytest.fixture(autouse=True)
def _no_module_keeps_a_stand_in_cupy():
    """A module first imported while a test had put its own ``cupy`` in sys.modules is imported again by the next.

    THE BREAKAGE THIS PREVENTS (22 Dec 2026): test_gfs_v17_history_qfx.py puts a stand-in of eight NumPy functions in
    place of cupy; woof.core.state was first imported under it and kept it after the test had put cupy back, so eight
    tests of the global door's memory check, in the same process, stopped on "module 'cupy' has no attribute
    'ndarray'". Alone they pass: which tests failed hung on how the files were dealt to processes.
    """
    before = set(sys.modules)
    yield
    if len(sys.modules) == len(before):
        return
    late = [name for name in set(sys.modules) - before if name.partition(".")[0] in ("woof", "hexcore")]
    real = sys.modules.get("cupy")
    if not any(_holds_a_stand_in(sys.modules[name], real) for name in late):
        return
    for name in sorted(late, reverse=True):
        module = sys.modules.pop(name)
        parent, _, key = name.rpartition(".")
        package = sys.modules.get(parent)
        if package is not None and vars(package).get(key) is module:
            delattr(package, key)


@pytest.fixture(scope="module")
def cpu_adjoint_imports():
    """Permit the CPU adjoint doubles to load before replacing the array backend.

    The gather and tape modules import CuPy even on the CPU leg. Do not
    let this import (or modules retaining it) survive into another test.
    """
    import importlib.util
    import sys
    import numpy as np

    if importlib.util.find_spec("cupy") is not None:
        yield
        return

    before = set(sys.modules)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "cupy", np)
        try:
            yield
        finally:
            for name in sorted(set(sys.modules) - before, reverse=True):
                if not name.startswith("woof.hex."):
                    continue
                module = sys.modules.pop(name)
                parent, _, key = name.rpartition(".")
                package = sys.modules.get(parent)
                if package and vars(package).get(key) is module:
                    delattr(package, key)
