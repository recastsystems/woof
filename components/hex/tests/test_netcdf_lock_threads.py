"""Every netCDF4 call a resident moving process makes beside another thread holds the one process lock.

THE BREAKAGE THIS PREVENTS (E4 6 h storm-following case, 17 and 18 Dec 2026): a resident moving forecast process died
rc -11 "in libhdf5" at the 0.5 h move, both times the second its preparation thread (moving_resident_v842,
``moving-resident-prepare``) began reading the next member's files.  The forecast thread was closing its segment with
netCDF4 outside woof.hex.netcdf_lock.NETCDF: on 18 Dec, with the tracker frame already locked, the run's vertical-grid
file (run_vertical.write_vertical_file, written after the products launch).  netCDF4-python releases the GIL inside
netCDF-C, and netCDF-C and HDF5 are not thread-safe, so every side must hold the lock.

The maps too (19 Dec 2026, a 120 km global run): two views read their converted frames' sizes at once for the host
budget (first_look.frame_points) without the lock, and both threads ran without end inside HDF5.

Two pins.  Every netCDF4 / h5py open in the modules such a run executes sits inside a ``with NETCDF`` block (an AST
scan: a new reader or writer there that skips the lock fails here, not in a forecast).  And the 18 Dec sequence, run
on two threads with every netCDF4 open recorded, opens nothing without the lock, while the preparation's stages,
which compute, run without it, so they never hold the forecast's own netCDF calls back.  The preparation's readers
here are the ones an audit of every netCDF4 open in the E4 case's processes saw on its thread: the warm-land manifest
of its pool decode, the reference winds and the remap cells.
"""
import ast
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import woof.hex

ROOT = Path(woof.hex.__file__).resolve().parent

#: The modules whose netCDF4 calls run on a thread beside another thread of the same process that can have a file open,
#: and why each is here: a resident moving run and its member builds, the products pass, a start and its boundaries, and
#: hillclimb's bench.  A module such a thread reaches with a new netCDF4 call belongs on this list.
MODULES = {
    "run_vertical.py": "the forecast door writes the run's vertical-grid file as each segment closes (the 18 Dec crash)",
    "mpasphys/moving_v842.py": "the forecast's tracker frame at every frame (the 17 Dec crash)",
    "mpasphys/moving_resident_v842.py": "the preparation thread itself",
    "mpasphys/pool_v842.py": "the preparation's pool decode (decode_registry_pools)",
    "cycle/land_state.py": "the preparation's pool decode reads the next member's warm-land manifest (warm_land_fields)",
    "kim_gwd_static.py": "the preparation's drag statistics of a moved mesh",
    "mpasphys/moving_lts_prepare_v842.py": "the preparation's rate-class inputs",
    "mpasphys/moving_class_gpu_v842.py": "the preparation's rate-class inputs",
    "fullstep_lts_classes.py": "the preparation's rate-class plan",
    "fullstep_lts_admission.py": "the preparation's rate-class plan",
    "mpasphys/runtime_v842.py": "the preparation's dycore inputs (native_state_sources; the IAU increments)",
    "mesh.py": "the preparation's mesh (Mesh.from_netcdf and its lineage check)",
    "driver.py": "the preparation's vertical grid and initial state",
    "dynamics_v841.py": "the preparation's reference wind profiles",
    "moving_remap.py": "the preparation's remap cells (SphericalCells.read)",
    "forecast_door.py": "each segment's forecast door in the resident process",
    "mpasphys/forecast_v842.py": "each segment's native route in the resident process",
    "mpasphys/profiles_v842.py": "each segment's physics-profile check of its init",
    "mpasphys/memory_admission.py": "each segment's card admission of its init",
    "mesh_rows.py": "each segment's admission dimensions, and the member builds' mesh rows",
    "fullstep_lts_census.py": "each segment's rate-class census of its grid",
    "mpasphys/lts_v842.py": "each segment's rate classes and the full-step shadow",
    "moving_members.py": "the member builds",
    "moving_zone.py": "the member builds and the carry map",
    "moving_run.py": "the controller's tracker reads",
    "moving_mesh.py": "the member mesh rotation",
    "moving_jolt_check.py": "the jolt check's mesh family",
    "products_door.py": "the products pass: its views, parts, opening scan and store each run on a thread",
    "render_door.py": "each view's render, on the products pass's view threads",
    "moving_totals.py": "the rain and tracks of a moving run's views, on the same threads (22 Dec, 3 km over four moves)",
    "first_look.py": "the host budget prices each view's import from its frame (the 19 Dec stall)",
    "tc_products.py": "the cyclone finder, beside the views",
    "store_record.py": "the kept store, beside the views",
    "globe_store.py": "the kept store's globe tiles",
    "column_store.py": "each view's column store, beside its render",
    "storm_tracker.py": "the cyclone finder's reader",
    "blend_start.py": "a blended start: the outside source's start runs on a thread beside the inside half",
    "cull_door.py": "a blended start's cut templates, on a thread beside the inside source's intermediate",
    "init_sources.py": "the outside source's start",
    "zoom_roster.py": "zoom ensemble starts, derived and checked on the preparation threads",
    "global_ensemble.py": "the door those preparation threads run beside",
    "init_door.py": "the init of either half; a region's init beside its orographic statistics",
    "init_balance.py": "the balance of either half's init",
    "mpasphys/rrfs/cold_start_rrfs.py": "a producer suite's init of either half",
    "hrrr_surface_carry.py": "the inside half's surface carry",
    "hrrr_intermediate.py": "a split start's two intermediates side by side; a streamed boundary series' own check",
    "cycle/soil_wetness.py": "the soil remap of either half's init",
    "ugwp_oro.py": "the orographic statistics, on a thread beside the init",
    "regional_door.py": "a split start's two window checks side by side",
    "country_door.py": "the window check beside the boundary endpoints",
    "hillclimb/bench_common.py": "two finished cases are digested side by side",
    "hillclimb/bench_fields.py": "two finished cases are reduced side by side",
    "hillclimb/bench_truth.py": "truth packs are built side by side",
    "hillclimb/bench_starts.py": "a case's start, beside two cases being reduced",
    "hillclimb/bench_correction.py": "a case's corrected start, beside two cases being reduced",
    "hillclimb/climb.py": "the search's reads beside its bench",
    "hillclimb/investigate_steps.py": "a question's steps beside its bench",
    "drivers/run_cuda_v841_full_physics_x4.py": "the history frame written in process when its writer process is gone",
    "gfs_history.py": "the gfs-sfcf file written on the pump thread when its writer process is gone",
    "history_encode.py": "the encoder's cache probe, inside a frame's write",
    "history_deflate.py": "the encoder's layout probe, inside a frame's write",
    "drivers/run_cuda_v841_forecast.py": "the forecast thread's reads, beside the GFS pump thread",
    "drivers/samehost_forecast_v841.py": "the several-rank forecast thread's reads, beside its writers",
    "drivers/samehost_column_costs.py": "the several-rank split's reads",
    "drivers/mpas_mesh_binding.py": "the forecast thread's mesh reads",
    "iau_forcing.py": "the forecast thread's increment reads",
    "lts_v841.py": "the forecast thread's rate-class reads",
    "mpasphys/rrfs/tempo_refl_v303.py": "the start's reflectivity, on a thread of its own",
    "init_physics.py": "the start's physics fields, on the preparation threads of an ensemble",
    "init_clock.py": "a start's clock, beside them",
}

#: netCDF4.Dataset / MFDataset and h5py.File.
OPENERS = {"Dataset", "MFDataset", "File"}


def _is_lock(expression) -> bool:
    return ((isinstance(expression, ast.Name) and expression.id == "NETCDF")
            or (isinstance(expression, ast.Attribute) and expression.attr == "NETCDF"))


def _unlocked_opens(path: Path, root: Path = ROOT) -> list[str]:
    """Each netCDF4 / h5py open in ``path`` not inside a ``with`` whose earlier item (or whose block) holds NETCDF."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules, names = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.asname or alias.name for alias in node.names if alias.name in ("netCDF4", "h5py"))
        elif isinstance(node, ast.ImportFrom) and node.module in ("netCDF4", "h5py"):
            names.update(alias.asname or alias.name for alias in node.names if alias.name in OPENERS)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def opens(call) -> bool:
        target = call.func
        return ((isinstance(target, ast.Name) and target.id in names)
                or (isinstance(target, ast.Attribute) and target.attr in OPENERS
                    and isinstance(target.value, ast.Name) and target.value.id in modules))

    def locked(call) -> bool:
        node = call
        while node in parents:
            parent = parents[node]
            if isinstance(parent, (ast.With, ast.AsyncWith)):
                items = parent.items
                before = items[:items.index(node)] if isinstance(node, ast.withitem) else items
                if any(_is_lock(item.context_expr) for item in before):
                    return True
            node = parent
        return False

    def where(call) -> str:
        node, scope = call, []
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                scope.append(node.name)
        return f"{path.relative_to(root).as_posix()}:{call.lineno} {'.'.join(reversed(scope)) or '<module>'}"

    return [where(node) for node in ast.walk(tree)
            if isinstance(node, ast.Call) and opens(node) and not locked(node)]


def test_every_netcdf_open_of_the_moving_run_holds_the_process_lock():
    unlocked = [site for module in MODULES for site in _unlocked_opens(ROOT / module)]
    assert not unlocked, ("netCDF4 opened outside woof.hex.netcdf_lock.NETCDF in a module a resident moving run "
                          f"executes beside other threads: {unlocked}")


def test_the_scan_sees_an_unlocked_open(tmp_path):
    """The scan itself: a bare open, an open after the lock in one ``with``, and one inside a locked block."""
    (tmp_path / "pkg").mkdir()
    sample = tmp_path / "pkg" / "sample.py"
    sample.write_text(
        "import netCDF4 as nc\n"
        "from netCDF4 import Dataset\n"
        "from x import NETCDF\n"
        "def bare(p):\n    with Dataset(p) as d:\n        return d\n"
        "def after(p):\n    with NETCDF, nc.Dataset(p) as d:\n        return d\n"
        "def before(p):\n    with nc.Dataset(p) as d, NETCDF:\n        return d\n"
        "def inside(p):\n    with NETCDF:\n        d = Dataset(p)\n        d.close()\n", encoding="utf-8")
    assert _unlocked_opens(sample, tmp_path) == ["pkg/sample.py:5 bare", "pkg/sample.py:11 before"]


def _held() -> bool:
    """Whether the calling thread itself holds the process-wide netCDF lock (not merely some other thread)."""
    from woof.hex.netcdf_lock import NETCDF
    return NETCDF._is_owned()


@pytest.fixture
def files(tmp_path):
    return _files(tmp_path)


class UnlockedOpen(AssertionError):
    """A netCDF4 open without the lock, refused before it reaches HDF5."""


@pytest.fixture
def opens(monkeypatch, files):
    """netCDF4.Dataset, recording for each open (after ``files`` are written) its thread, its file and whether that
    thread held the lock.  An unlocked open is refused, not made: made, it races the other thread inside HDF5, and
    the test process itself dies (on a tree whose pool decode read the warm-land manifest unlocked, two runs in three
    ended "Fatal Python error: Segmentation fault" in cycle/land_state.warm_land_fields)."""
    import netCDF4
    from woof.hex import dynamics_v841
    real = netCDF4.Dataset
    rows = []

    def dataset(filename, *args, **kwargs):
        locked = _held()
        rows.append(dict(thread=threading.current_thread().name, file=Path(str(filename)).name, locked=locked))
        if not locked:
            raise UnlockedOpen(f"netCDF4 opened {filename} without woof.hex.netcdf_lock.NETCDF")
        return real(filename, *args, **kwargs)
    monkeypatch.setattr(netCDF4, "Dataset", dataset)
    monkeypatch.setattr(dynamics_v841, "Dataset", dataset)   # bound at import
    return rows


def _files(folder: Path) -> tuple[Path, Path, Path]:
    """A small init (vertical grid, land fields, reference winds), a history frame and a grid with cell geometry."""
    import netCDF4
    cells, levels, edges = 4, 3, 6
    init, frame, grid = folder / "init.nc", folder / "history.2026-12-09_00.30.00.nc", folder / "grid.nc"
    with netCDF4.Dataset(init, "w", format="NETCDF4_CLASSIC") as d:
        d.createDimension("Time", None)
        d.createDimension("nCells", cells)
        d.createDimension("nVertLevels", levels)
        d.createDimension("nVertLevelsP1", levels + 1)
        d.createVariable("zgrid", "f4", ("nCells", "nVertLevelsP1"))[:] = np.arange(16, dtype=np.float32).reshape(4, 4)
        d.createVariable("ter", "f4", ("nCells",))[:] = np.arange(cells, dtype=np.float32)
        d.createVariable("landmask", "i4", ("nCells",))[:] = [1, 0, 1, 0]
        d.createVariable("ivgtyp", "i4", ("nCells",))[:] = [7, 17, 7, 17]
        for name in ("rdzw", "fzm", "fzp", "dzu", "u_init", "v_init"):
            d.createVariable(name, "f4", ("nVertLevels",))[:] = np.linspace(1, 2, levels, dtype=np.float32)
    with netCDF4.Dataset(frame, "w", format="NETCDF4_CLASSIC") as d:
        d.createDimension("Time", None)
        d.createDimension("nCells", cells)
        d.createVariable("ter", "f4", ("Time", "nCells"))[0] = np.full(cells, 5, np.float32)
    with netCDF4.Dataset(grid, "w", format="NETCDF4_CLASSIC") as d:
        d.createDimension("nCells", cells)
        d.createDimension("nVertices", edges)
        d.createDimension("maxEdges", 3)
        for suffix, count in (("Cell", cells), ("Vertex", edges)):
            for axis, values in zip("xyz", np.random.default_rng(1).normal(size=(3, count)) + 2):
                d.createVariable(axis + suffix, "f8", ("n" + ("Cells" if suffix == "Cell" else "Vertices"),))[:] = values
        d.createVariable("verticesOnCell", "i4", ("nCells", "maxEdges"))[:] = (np.arange(12).reshape(4, 3) % edges) + 1
        d.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = 3
        d.createVariable("areaCell", "f8", ("nCells",))[:] = 1.0
    return init, frame, grid


def test_the_segment_close_and_the_move_preparation_open_nothing_without_the_lock(tmp_path, monkeypatch, files,
                                                                                    opens):
    """The 18 Dec sequence on two threads: the move's preparation reads the next member's files on its own thread
    while the forecast thread closes its segment (the run's vertical-grid file).  Every open on either thread holds
    the lock, and no preparation stage holds it across its own work."""
    from woof.hex import physics_suites, run_vertical
    from woof.hex.dynamics_v841 import load_v841_reference_wind_profiles
    from woof.hex.moving_remap import SphericalCells
    from woof.hex.mpasphys import moving_lts_prepare_v842, moving_resident_v842 as resident, moving_v842, pool_v842
    from woof.hex.mpasphys import runtime_v842
    monkeypatch.setattr(resident, "_R", resident._Resident())
    monkeypatch.setenv(resident.RESIDENT_ENV, "1")
    init, frame, grid = files
    args = SimpleNamespace(scratch=tmp_path / "scratch", out=tmp_path / "fc", grid=grid, init=init)
    layout = SimpleNamespace(configs={})
    mesh = SimpleNamespace(arrays={"areaCell": np.ones(2)})
    vertical = SimpleNamespace(zgrid=np.ones((3, 2)))
    loaded = (mesh, SimpleNamespace(vertical_grid=vertical, terrain_metrics=None))
    stages, reading = {}, threading.Event()

    def stage(name, value, read=None):
        def call(*_, **__):
            stages[name] = _held()
            if read is not None:
                reading.set()
                read()
            return value
        return call
    resident._R.current = dict(mesh=mesh, vertical=vertical, decode=dict(
        sources=[], config=SimpleNamespace(table_key="test"), reader="reader", source="source", text="",
        initial_state=None))
    monkeypatch.setattr(resident, "_parse", lambda argv: args)
    monkeypatch.setattr(resident, "_decode_key", lambda call: "key")
    # The stages' own readers, on the preparation thread: the warm-land manifest of the next member's files (read by
    # decode_registry_pools before the Rust transport), the reference winds and the remap cells.
    from woof.hex.cycle.land_state import warm_land_fields
    monkeypatch.setattr(pool_v842, "decode_registry_pools", stage(
        "pool-decode", layout, lambda: warm_land_fields([init, grid])))
    monkeypatch.setattr(physics_suites, "load_table", lambda: {"test": {}})
    monkeypatch.setattr(runtime_v842, "keeps_initialized_deformation", lambda row: False)
    monkeypatch.setattr(runtime_v842, "load_native_dynamics_inputs", stage(
        "dycore-inputs", loaded, lambda: load_v841_reference_wind_profiles(init, n_vert_levels=3)))
    monkeypatch.setattr(moving_v842, "build_weights", stage(
        "remap-geometry", SimpleNamespace(backend="cpu"), lambda: SphericalCells.read(grid)))
    monkeypatch.setattr(moving_v842, "largest_donors", lambda weights: None)
    monkeypatch.setattr(moving_lts_prepare_v842, "predict", stage("lts-class-inputs", None))
    spec = dict(argv=[], index=1, member="next", env=dict(
        WOOF_HEX_MOVING_OPERATOR=str(tmp_path / "operator"), WOOF_HEX_MOVING_SOURCE_GRID=str(grid)))
    preparation = threading.Thread(target=resident._prepare_safely, args=(spec,), name="moving-resident-prepare")
    preparation.start()
    assert reading.wait(120)
    # The forecast thread closes its segment as the door does after the products launch (forecast_door.run_forecast).
    written = run_vertical.write_vertical_file(tmp_path / "fc", init=init, history=frame)
    preparation.join(60)
    assert not preparation.is_alive()
    assert [row["stage"] for row in resident._R.prep_rows] == [
        "pool-decode", "dycore-inputs", "remap-geometry", "largest-donors", "lts-class-inputs"]
    by_thread = {row["thread"] for row in opens}
    assert {"moving-resident-prepare", threading.current_thread().name} <= by_thread
    assert [row for row in opens if not row["locked"]] == []
    # The stages compute without the lock; only their reads hold it.
    assert stages == {"pool-decode": False, "dycore-inputs": False, "remap-geometry": False,
                      "lts-class-inputs": False}
    assert not _held()
    import netCDF4
    from woof.hex.netcdf_lock import NETCDF
    with NETCDF, netCDF4.Dataset(written) as d:
        assert d["zgrid"][:].tolist() == np.arange(16).reshape(4, 4).tolist()
        assert d["ter"][:].tolist() == [5, 5, 5, 5]   # the frame's own terrain wins


def test_views_pricing_their_imports_at_once_open_nothing_without_the_lock(tmp_path, opens):
    """The 19 Dec sequence: several views price their catalog imports at once, each reading its own converted frame's
    size.  Every open holds the lock and every frame gets its size (an unlocked open is refused here, and the size
    reader answers None to any refusal)."""
    from concurrent.futures import ThreadPoolExecutor

    import netCDF4
    from woof.hex import first_look
    from woof.hex.netcdf_lock import NETCDF
    frames = [tmp_path / f"view{i}" / "wrfout_d01_2026-12-16_12_00_00" for i in range(4)]
    for i, frame in enumerate(frames):
        frame.parent.mkdir()
        with NETCDF, netCDF4.Dataset(frame, "w", format="NETCDF4_CLASSIC") as d:
            for name in first_look.FRAME_DIMENSIONS:
                d.createDimension(name, i + 2)
    opens.clear()
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="view") as pool:
        points = list(pool.map(first_look.frame_points, frames))
    assert points == [(i + 2) ** 3 for i in range(4)]
    assert len(opens) == 4 and all(row["locked"] for row in opens)


#: Run by the test below in a process of its own: a netCDF-C race ends a process with a signal or never ends it.
_RACE = """
import faulthandler, sys, threading
faulthandler.dump_traceback_later(float(sys.argv[1]), exit=True)
import netCDF4
from woof.hex import first_look
from woof.hex.netcdf_lock import NETCDF
rounds, frames = int(sys.argv[2]), sys.argv[3:]
start, failed = threading.Barrier(2 * len(frames)), []

def size(frame):
    start.wait()
    for _ in range(rounds):
        first_look._FRAME_POINTS.clear()
        if not first_look.frame_points(frame):
            failed.append("no size for " + frame)

def read(frame):
    start.wait()
    for _ in range(rounds // 4):
        with NETCDF, netCDF4.Dataset(frame) as dataset:
            if float(dataset.variables["T2"][:].sum()) != 64.0 * 64.0:
                failed.append("wrong values in " + frame)

threads = [threading.Thread(target=work, args=(frame,)) for frame in frames for work in (size, read)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print("failed:", failed[:3])
sys.exit(1 if failed else 0)
"""


def test_views_sizing_frames_beside_views_reading_them_neither_crash_nor_hang(tmp_path):
    """The stall itself, many times over: four views size their frames while four read theirs.  Without the lock in
    frame_points this process ended with a segmentation fault, a wrong answer or the time limit, whose thread dump it
    prints; the test reports it and never hangs."""
    import os
    import subprocess
    import sys

    import netCDF4
    from woof.hex import first_look
    from woof.hex.netcdf_lock import NETCDF
    frames = []
    for i in range(4):
        frame = tmp_path / f"view{i}" / "wrfout_d01_2026-12-16_12_00_00"
        frame.parent.mkdir()
        with NETCDF, netCDF4.Dataset(frame, "w", format="NETCDF4_CLASSIC") as d:
            for name in (*first_look.FRAME_DIMENSIONS, "y", "x"):
                d.createDimension(name, 64)
            d.createVariable("T2", "f4", ("y", "x"), zlib=True)[:] = np.ones((64, 64), np.float32)
        frames.append(str(frame))
    paths = [str(ROOT.parent), *filter(None, [os.environ.get("PYTHONPATH")])]
    done = subprocess.run([sys.executable, "-X", "faulthandler", "-c", _RACE, "90", "400", *frames],
                          capture_output=True, text=True, timeout=150,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)})
    assert done.returncode == 0, f"exit {done.returncode}\n{done.stdout[-500:]}\n{done.stderr[-4000:]}"


def _gfs_job(folder: Path, name: str) -> tuple[dict, dict]:
    """One gfs-sfcf job of the shipped table on three cells, and the static it needs."""
    from woof.hex import gfs_history
    table = gfs_history.load_table()
    cells = np.zeros(3)
    job = dict(step=1, path=str(folder / name), rows={"tmp2m": np.full(3, 290.0, np.float32)}, arrays={},
               xtime="2026-12-19_00:00:00", lead_hours=0.0, found={}, settings=table["settings"])
    return job, {"geometry": dict(zgrid=None, lat=cells, lon=cells, ter=cells), "table": table}


def test_a_gfs_file_written_in_process_waits_for_a_thread_that_reads(tmp_path, monkeypatch):
    """The writer process is gone and the pump thread writes the gfs-sfcf file itself: it opens the file holding the
    lock, so not while another thread is inside netCDF4."""
    import netCDF4
    from woof.hex import gfs_history
    real, seen, reading, opened = netCDF4.Dataset, [], threading.Event(), threading.Event()

    def dataset(filename, *args, **kwargs):
        seen.append(_held())
        opened.set()
        return real(filename, *args, **kwargs)
    monkeypatch.setattr(netCDF4, "Dataset", dataset)
    from woof.hex.netcdf_lock import NETCDF
    job, static = _gfs_job(tmp_path, "gfs-sfcf.nc")

    def pump():
        reading.wait(30)
        gfs_history.write_job(job, static, encode=False)
    thread = threading.Thread(target=pump, name="hex-gfs-writer")
    thread.start()
    with NETCDF:
        reading.set()
        assert not opened.wait(0.5)      # another thread holds the lock: the pump has not entered netCDF4
    thread.join(60)
    assert not thread.is_alive() and seen == [True] and (tmp_path / "gfs-sfcf.nc").is_file()


def test_a_history_frame_written_in_process_holds_the_lock(tmp_path, monkeypatch):
    """history_writer's fallback writes the frame on the forecast thread through write_snapshot_netcdf itself."""
    import netCDF4
    from woof.hex import history_writer
    from woof.hex.drivers import run_cuda_v841_full_physics_x4 as proof
    real, seen = netCDF4.Dataset, []

    class Stop(RuntimeError):
        pass

    def dataset(filename, *args, **kwargs):
        seen.append(_held())
        raise Stop
    monkeypatch.setattr(netCDF4, "Dataset", dataset)
    writer = history_writer.BackgroundWriter(proof.write_snapshot_netcdf)
    writer.module_file = "/nowhere/else.py"                # the child refuses a different module file
    try:
        with pytest.raises(Stop):
            writer.result(writer.submit(tmp_path / "a.nc", {"arrays": {}}, {}))
    finally:
        writer.close()
    assert seen == [True] and netCDF4.Dataset is dataset and real is not dataset


def test_a_roster_shares_the_process_lock(tmp_path):
    """Two members and a thread that holds NETCDF: one lock keeps all three apart, and a member that takes NETCDF
    while it holds a file does not wait for a thread that opens one under NETCDF."""
    import netCDF4
    from woof.hex import multi_member
    from woof.hex.netcdf_lock import NETCDF
    path = tmp_path / "a.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as d:
        d.createDimension("cell", 2)
    with multi_member.serial_netcdf():
        dataset = netCDF4.Dataset(path)
        assert _held()
        free = []
        other = threading.Thread(target=lambda: free.append(NETCDF.acquire(timeout=0.2)))
        other.start()
        other.join()
        assert free == [False]
        dataset.close()
        assert not _held()

    def member(barrier):
        barrier.wait(30)
        for _ in range(50):
            d = netCDF4.Dataset(path)
            with NETCDF:
                len(d.dimensions)
            d.close()

    def reader(barrier):
        barrier.wait(30)
        for _ in range(50):
            with NETCDF, netCDF4.Dataset(path) as d:
                len(d.dimensions)
    with multi_member.serial_netcdf():
        barrier = threading.Barrier(2)
        threads = [threading.Thread(target=work, args=(barrier,), daemon=True) for work in (member, reader)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        assert not any(thread.is_alive() for thread in threads)
