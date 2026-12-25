"""Every module that DECODES NetCDF does it in Rust, and none quietly doesn't.

The first pass converted one module and left a dozen. This pins the
result of finishing the sweep, and it pins it by PARSING rather than by
grepping -- a grep counts the comment that explains an absence, which is
how a removal can look like a no-op.

Four lists, and the point is that all four are explicit:

* :data:`_DECODERS` must not import a Python NetCDF library. These read
  meteorological field arrays, so they go through ``rw_netcdf``.
* :data:`_PLUMBING_OR_BLOCKED` may. Each entry carries the reason in the
  table below.
* :data:`_WORKAROUND_ENGINE` may, and has to prove the netCDF4 half is an
  ESCAPE: the default engine is the project's Rust writer and the environment
  variable that reaches netCDF4 is named in the module.
* :data:`_OPEN_FINDINGS` may, and is the accurate one: a data path that has
  NOT been converted, named with the finding against it.  F1
  (wrfinput/wrfbdy) and F2 (`woof spectral score`) of the 2026-08-18
  hidden-scope audit were both closed, by separate lanes, and each module
  moved to the list its new state belongs in.  An unconverted read needs
  somewhere to be DECLARED rather than excused.

A module may not join any of them silently: the test fails if a module
appears in none, so a new ``import netCDF4`` anywhere in the package has
to be argued for here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from woof import netcdf_bridge

_PACKAGE = Path(netcdf_bridge.__file__).resolve().parent

#: Modules that decode meteorological data. None may import netCDF4.
_DECODERS = {
    "woof/mapped_source.py",
    "woof/era5_direct.py",
    "woof/obs/goes_grid.py",
    "woof/ingest/nest_init.py",
    "woof/ingest/water_overlay.py",
    "woof/obs/target_grid.py",
    "woof/verify/field_metrics.py",
    "woof/verify/profiles.py",
    "woof/verify/spectral_io.py",
    "woof/verify/t0_state_digest.py",
    # Converted in the 3.0.8 unlisted sweep: the setup-target frame read
    # (P, PB, T, QVAPOR, winds, PSFC, T2, Q2 ...) and the packaged-profile
    # variant's layer-coordinate read both went onto netCDF4 after the
    # 2026-08-18 sweep without joining any list.
    "woof/setup_targets.py",
    "woof/source_authorities.py",
}

#: Modules that may still import netCDF4, each with the reason.
#:
#: "plumbing"  -- reads only attributes/dimensions/identity.
#:
#: "writes" is NOT a reason here.  It used to be -- the estate said
#: "writing is not decoding" -- and the law says "NetCDF read/write", both
#: words.  A module that WRITES gridded NetCDF belongs in
#: :data:`_WORKAROUND_ENGINE` below, which demands the Rust writer be the
#: default and the netCDF4 one be a named escape.
#: "char"      -- needs character/string data; netcrust exposes no
#:                character read at all (upstream gap 3).
#: "char+attrs" -- "char", plus the file's global attributes, because the
#:                bridge cannot see an HDF5 attribute that landed in an
#:                object-header continuation block and answers None for one
#:                instead of failing (upstream gap 4, measured 2026-08-18:
#:                seven global attributes with one large among them is
#:                enough to spill).  Metadata only; every VALUE still
#:                decodes on the bridge.
#: "bytes"     -- needs the STORED representation; the bridge promotes
#:                every numeric type to f64, so a byte-identity or FP32
#:                digest cannot round-trip through it.
#: "tables"    -- sweeps a STATIC asset table variable by variable (the
#:                RRTMGP k-distribution and cloud-optics files) for a
#:                finiteness screen.  Not meteorological data, and the
#:                bridge costs one process launch plus one full f64 temp
#:                file PER VARIABLE, on a door a user runs before a run.
#: "independent-oracle" -- verification-only field reads of the external
#:                reference, kept independent of the production decoder so
#:                a shared decoder defect cannot validate itself.
#: "attrs"     -- needs each attribute's STORED type (an NC_INT stays an
#:                int) to write a file back as its source was; rw_netcdf's
#:                inventory hands attribute values back untyped.
#: "foreign-runtime" -- a runner executed by the Earth2Studio interpreter
#:                (WOOF_EARTH2_PYTHON), never imported by woof: woof and
#:                its Rust bridge are not installed there, and xarray is
#:                that framework's own data API (InferenceOutputSource).
_PLUMBING_OR_BLOCKED = {
    "woof/certify/pins.py": "plumbing",
    "woof/downscale.py": "plumbing",
    # Earth-2 member identity: two integer global attributes
    # (earth2_member, earth2_generation_seed) checked against the receipt
    # before a generated trajectory is reused or handed on.  No field data.
    "woof/earth2_members.py": "plumbing",
    "woof/earth2_run.py": "plumbing",
    # `woof earth2-diagnose` and the Earth-2 diagnostic door's runners
    # (see "foreign-runtime"); woof's side reads their output on the bridge.
    "woof/earth2_diagnose_runner.py": "foreign-runtime",
    "woof/earth2_diagnostic_runner.py": "foreign-runtime",
    # Fields are read and written in Rust (open_parent_history, the classic
    # writer); netCDF4 reads only the global and per-variable attributes
    # with their stored types, for the cropped frame to carry them as the
    # parent wrote them (the same reader gap as wrf_boundary_extension).
    "woof/moving_downscale.py": "attrs",
    "woof/ensemble/wrfout_inventory.py": "char",
    # The source-orography FIELD read moved to the bridge (audit HIT-5);
    # what is left on netCDF4 here is the RRTMGP asset-table sweep.
    "woof/ingest/preflight.py": "tables",
    # Writes on the Rust classic writer since the 2026-08-18 audit.  What
    # is left is ONE netCDF4 open for the file's metadata: `radar_id` /
    # `radar_valid_time`, and the global attributes, which the bridge
    # silently drops from a legacy HDF5 product (see "char+attrs").
    "woof/obs/radar_grid.py": "char+attrs",
    # The process-wide netCDF4 session lock and the deferred import every
    # other user here takes since 0b680cac1 (D-10): it opens no dataset.
    "woof/io/netcdf_serialization.py": "plumbing",
    # merge_boundary rewrites a wrfbdy_d01 with a longer forcing tail
    # (2.9.2, the forcing-extension door).  Blocked on the reader, not
    # the writer: rw_netcdf's inventory hands attribute values back
    # untyped (an NC_INT FieldType of 104 arrives as the float 104.0),
    # and the rebuilt file must carry WRF's int/float attribute types
    # as the source did.  Converts once the inventory names each
    # attribute's stored type (named gap; owner: the NetCDF bridge).
    "woof/io/wrf_boundary_extension.py": "attrs",
    "woof/offline_child.py": "plumbing",
    "woof/offline_child_run.py": "plumbing",
    "woof/render.py": "plumbing",
    # woof/run_stamp.py and woof/core/rrtmgp.py left this list at D-10
    # (2.8.8: 0b680cac1 and 1a90daab3): both read through the Rust bridge
    # now.
    "woof/verify/cases/real74_d01.py": "plumbing",
    "woof/verify/cases/real74_d02.py": "bytes",
    "woof/verify/cases/real74_n5b.py": "plumbing",
    "woof/verify/cases/real74_n5s.py": "char",
    "woof/verify/obs/cross_reader.py": "char",
    "woof/verify/metem_differential.py": "independent-oracle",
    "woof/wrf_backend_parity.py": "bytes",
    # Static asset tables of the GFS v17 radiation: the k-distribution and
    # cloud-optics files, and the MERRA-2 aerosol climatology months.
    "woof/core/gfs_radiation.py": "tables",
    "woof/core/gfs_radiation_inputs.py": "tables",
    "woof/ad/gfs_v17/radiation/step.py": "tables",
    # `python -m woof.ad.gfs_v17.columns`: the reference harness's column
    # pool, read beside it to gate the twins.
    "woof/ad/gfs_v17/columns.py": "independent-oracle",
    # Byte comparison of two runs of one LES batch member.
    "woof/ensemble/les_batch.py": "bytes",
    # Whether a history file holds the 3-D state: names of variables only.
    "woof/soundings.py": "plumbing",
    # One global attribute, DT.
    "woof/ncep_suite/hiresw.py": "plumbing",
    # `python -m woof.io.frame_check`: finds frames written as zeros in runs
    # already made, read by a library other than the one that wrote them.
    "woof/io/frame_check.py": "independent-oracle",
}

#: Modules whose netCDF4 import IS an announced workaround engine: the
#: DEFAULT writes through the project's Rust classic writer, and netCDF4 is
#: reachable only by naming an environment variable.
#:
#: This is the category "plumbing" was hiding.  ``module -> the env var
#: that selects the netCDF4 engine``.
_WORKAROUND_ENGINE = {
    "woof/io/wrfout.py": "WOOF_WRFOUT_WRITER",
    "woof/obs/grid_product.py": "WOOF_OBS_GRID_WRITER",
    "woof/wrf_direct.py": "WOOF_WRFINPUT_WRITER",
}

#: Modules with an OPEN, named finding against them: a real data path that
#: has not been converted yet.  Listed so the module is declared as
#: UNCONVERTED rather than excused, and so this suite fails loudly if one
#: appears that nobody has named.
#: As of 2026-08-18 it was empty: `woof/wrf_direct.py`
#: (audit F1) now writes every wrfinput and wrfbdy field on the Rust
#: classic writer and sits in :data:`_WORKAROUND_ENGINE`, and
#: `woof/verify/spectral_io.py` (audit F2) reads its planes through
#: :mod:`woof.netcdf_bridge` and sits in :data:`_DECODERS`.
#:
#: Since 3.0.18 it names the field reads that came in between 2.9 and 3.0.17
#: while this file ran on no release gate.  Each reads the values it should;
#: each is to move onto the bridge.
_OPEN_FINDINGS: dict[str, str] = {
    "woof/ad/regional/door.py": "latitude and longitude of a sensitivity's case, and its start date",
    "woof/ad/regional/maps.py": "the small CF file of a sensitivity's change maps, written and listed",
    "woof/core/gfs_v17_host.py": "gfs_v17 start fields on the mesh's own cells",
    "woof/core/gfs_v17_pool_f32.py": "gfs_v17 start fields on the mesh's own cells",
    "woof/core/mpas_column_suite.py": "gfs_v17 start fields in the 0 h history frame",
    "woof/gfs_v17_start.py": "the gfs_v17 start builder: GFS surface analysis, fix tiles, init",
    "woof/cf_archive_fetch.py": "20CRv3 mirror boxes by HTTP byte range, which the bridge cannot read",
    "woof/ensemble/pool.py": "pool frames on the product lattice",
    "woof/verify/ensemble/members.py": "member histories and pool frames for ensemble scores",
    "woof/verify/ensemble/obs.py": "GLM flash files read from memory",
}

_BANNED = {"netCDF4", "xarray", "h5py", "h5netcdf"}


#: The deferred netCDF4 proxy 0b680cac1 (2.8.8, D-10) made the one
#: spelling for a module that uses netCDF4: ``from
#: woof.io.netcdf_serialization import netCDF4``.  Its call sites still read
#: ``netCDF4.Dataset(...)``, so importing the proxy IS importing netCDF4 for
#: this sweep; read as an import of ``woof`` alone, every user of the
#: library went invisible to it at once.
_DEFERRED_PROXY = ("woof.io.netcdf_serialization", "netCDF4")


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
            if node.module == _DEFERRED_PROXY[0] and any(
                    alias.name == _DEFERRED_PROXY[1] for alias in node.names):
                found.add(_DEFERRED_PROXY[1])
    return found


def _relative(path: Path) -> str:
    return path.relative_to(_PACKAGE.parent).as_posix()


def _python_netcdf_importers() -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for path in sorted(_PACKAGE.rglob("*.py")):
        hits = _imports(path) & _BANNED
        if hits:
            result[_relative(path)] = hits
    return result


def test_no_decoder_module_imports_a_python_netcdf_library():
    """The conversions are real: these modules decode through Rust only."""

    offenders = {
        name: sorted(hits)
        for name, hits in _python_netcdf_importers().items()
        if name in _DECODERS
    }
    assert not offenders, (
        "module(s) that decode meteorological NetCDF still import a Python "
        f"NetCDF library: {offenders}")


def test_every_python_netcdf_importer_is_declared_with_a_reason():
    """A new netCDF4 import has to be argued for, not just added."""

    importers = set(_python_netcdf_importers())
    undeclared = sorted(importers - _DECODERS - set(_PLUMBING_OR_BLOCKED)
                        - set(_WORKAROUND_ENGINE)
                        - set(_OPEN_FINDINGS))
    assert not undeclared, (
        f"{len(undeclared)} module(s) import a Python NetCDF library and are "
        f"in none of the lists; classify each as a decoder (convert it), an "
        f"announced workaround engine, or give it a reason in "
        f"_PLUMBING_OR_BLOCKED: {undeclared}")


def test_the_declared_exemptions_have_not_gone_stale():
    """An exemption must not outlive the import it excuses."""

    importers = set(_python_netcdf_importers())
    stale = sorted((set(_PLUMBING_OR_BLOCKED) | set(_WORKAROUND_ENGINE)
                    | set(_OPEN_FINDINGS)) - importers)
    assert not stale, (
        f"{len(stale)} module(s) are exempted but no longer import a Python "
        f"NetCDF library; drop them from _PLUMBING_OR_BLOCKED: {stale}")


def test_the_sweep_actually_converted_something():
    """Counts, not a boolean: no importer beyond the ones named above.

    A fixed ceiling (the 29 importers of v2.3.3) stood here too.  It counted
    attribute reads, asset tables and tools beside the field reads the sweep
    is about; those field reads are named one by one in _OPEN_FINDINGS.
    """

    importers = _python_netcdf_importers()
    declared = (len(_PLUMBING_OR_BLOCKED) + len(_WORKAROUND_ENGINE)
                + len(_OPEN_FINDINGS))
    assert len(importers) <= declared, (
        f"{len(importers)} modules import a Python NetCDF library; only "
        f"{declared} are declared exempt")


#: Names that hold the process-wide netCDF4 lock around a session
#: (woof.io.netcdf_serialization); the two module spellings ARE that lock.
_SESSION_LOCKS = {"netcdf4_session", "NETCDF4_IO_LOCK", "_HDF5_LOCK", "_NETCDF_LOCK"}

#: Opens outside a visible lock, each with why no second thread is in HDF5.
_UNLOCKED_OPENS = {
    "woof/io/wrfout.py": "the writer: every caller holds the lock around the whole session",
    "woof/obs/grid_product.py": "the named escape writer of a one-threaded observation tool",
    "woof/wrf_direct.py": "the named escape writer of the one-threaded preparation",
    "woof/io/wrf_boundary_extension.py": "a one-threaded door of its own process",
    "woof/soundings.py": "_netcdf_locks() enters netcdf4_session, behind the hex engine's lock",
    "woof/verify/ensemble/members.py": "WrfoutMember._open, called only by methods that hold the lock",
    "woof/verify/cases/real74_d01.py": "a one-threaded verification case",
    "woof/verify/cases/real74_d02.py": "a one-threaded verification case",
    "woof/verify/cases/real74_n5b.py": "a one-threaded verification case",
    "woof/verify/cases/real74_n5s.py": "a one-threaded verification case",
    "woof/verify/metem_differential.py": "a one-threaded verification tool",
    "woof/verify/obs/cross_reader.py": "a one-threaded verification tool",
    "woof/wrf_backend_parity.py": "a one-threaded verification tool",
}


def _unlocked_opens(path: Path) -> list[int]:
    """Lines that open a netCDF4 ``Dataset`` outside a lock the source shows."""
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    library, classes = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            library |= {a.asname or a.name for a in node.names if a.name == "netCDF4"}
        elif isinstance(node, ast.ImportFrom) and node.module in ("netCDF4", _DEFERRED_PROXY[0]):
            classes |= {a.asname or a.name for a in node.names
                        if node.module == "netCDF4" and a.name == "Dataset"}
            library |= {a.asname or a.name for a in node.names if a.name == "netCDF4"}

    def locks(expression) -> bool:
        return any((isinstance(n, ast.Name) and n.id in _SESSION_LOCKS)
                   or (isinstance(n, ast.Attribute) and n.attr in _SESSION_LOCKS)
                   for n in ast.walk(expression))

    found = []

    def walk(node, held):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            held = held or any(locks(d) for d in node.decorator_list)
        elif isinstance(node, ast.With):
            held = held or any(locks(i.context_expr) for i in node.items)
        elif isinstance(node, ast.Call) and not held:
            f = node.func
            if ((isinstance(f, ast.Name) and f.id in classes)
                    or (isinstance(f, ast.Attribute) and f.attr == "Dataset"
                        and isinstance(f.value, ast.Name) and f.value.id in library)):
                found.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            walk(child, held)

    walk(tree, False)
    return found


def test_every_netcdf4_reader_takes_the_process_wide_lock():
    """One thread in HDF5 at a time, in every module that opens a file.

    The breakage (woof.io.netcdf_serialization): a table opened on the main
    thread while a history writer thread was inside HDF5 ended the run with
    SIGSEGV or SIGBUS and no message.  Until 3.0.18 eleven modules opened
    files with no lock, among them the GFS v17 radiation, which reads the
    next month of its aerosol climatology in mid forecast
    (tests/test_gfs_aerosol_month_change_lock.py).
    """

    opens = {name: _unlocked_opens(_PACKAGE.parent / name)
             for name in _python_netcdf_importers()
             if _PLUMBING_OR_BLOCKED.get(name) != "foreign-runtime"}
    unlocked = {name: lines for name, lines in opens.items()
                if lines and name not in _UNLOCKED_OPENS}
    assert not unlocked, (
        "netCDF4 file(s) opened outside woof.io.netcdf_serialization."
        f"netcdf4_session: {unlocked}")
    stale = sorted(name for name in _UNLOCKED_OPENS if not opens.get(name))
    assert not stale, f"_UNLOCKED_OPENS names modules with no such open: {stale}"


@pytest.mark.parametrize("module", sorted(_DECODERS))
def test_each_decoder_reaches_the_bridge(module):
    """Each converted module actually references the Rust front door.

    Absence of ``netCDF4`` is only half the claim -- a module that decodes
    nothing at all would also pass that. This asserts the positive.
    """

    path = _PACKAGE.parent / module
    source = path.read_text(encoding="utf-8", errors="replace")
    assert "netcdf_bridge" in source, (
        f"{module} imports no Python NetCDF library, but does not reach "
        f"woof.netcdf_bridge either")


@pytest.mark.parametrize("module", sorted(_WORKAROUND_ENGINE))
def test_a_workaround_engine_module_proves_the_rust_default(module):
    """Its netCDF4 import must be an ESCAPE, not the shipped path.

    "It writes, so it is plumbing" is the sentence that kept two gridded
    observation writers on the C library through a whole release line.  A
    module in this list has to name the environment variable that selects
    netCDF4, resolve to the Rust engine with nothing set, and actually
    reach the Rust writer seam -- otherwise the exemption is just the old
    sentence with a new label.
    """

    path = _PACKAGE.parent / module
    source = path.read_text(encoding="utf-8", errors="replace")
    env = _WORKAROUND_ENGINE[module]
    assert f'"{env}"' in source, (
        f"{module} is exempted as a workaround engine but never names "
        f"{env}, so nothing tells a reader how the netCDF4 half is reached")
    assert '"rust"' in source, (
        f"{module} does not name a 'rust' engine, so it cannot be defaulting "
        f"to one")
    assert "nc_writer_bridge" in source, (
        f"{module} never reaches woof.io.nc_writer_bridge, so its default "
        f"is not the Rust writer at all")


@pytest.mark.parametrize("module,env", sorted(_WORKAROUND_ENGINE.items()))
def test_a_workaround_engine_resolves_to_rust_with_nothing_set(module, env):
    """The default is proved by RUNNING the resolver, not by reading it.

    The test above reads the source; a module can name "rust", name its
    environment variable and still resolve to netCDF4 with nothing set --
    that is a default-on defect a grep cannot see, and "fixed means
    default" is the ruling it would break.  This one imports the module
    and asks its own resolver, with the escape hatch removed from the
    environment.
    """

    import importlib
    import os

    loaded = importlib.import_module(module[:-3].replace("/", "."))
    resolvers = [value for key, value in vars(loaded).items()
                 if key.startswith("resolve_") and key.endswith("_engine")]
    assert resolvers, (
        f"{module} declares {env} but exposes no resolve_*_engine, so "
        f"nothing here can ask it what a bare default does")
    previous = os.environ.pop(env, None)
    try:
        for resolve in resolvers:
            assert resolve() == "rust", (
                f"{module}: with {env} unset the engine must be rust")
    finally:
        if previous is not None:
            os.environ[env] = previous
