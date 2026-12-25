"""Resolve initialization metadata and invoke the native producers."""
from __future__ import annotations
import json
import subprocess
import shutil
import sys
from argparse import Namespace
from pathlib import Path
from .netcdf_lock import NETCDF


SUITE_INIT_FLAG = "--aerosol-status"


def engine_has_suite_init(engine) -> bool:
    """Whether this rw_mpas_init carries the suite-aware entries
    (``--aerosol-status``, ``--augment-init``) that gpuwm 2.9.0's init brings.

    An older binary has no such entry and answers either flag with its usage
    ("--met was not given"), exit 1, which reached the user as an unnamed
    ``Command [...] returned non-zero exit status 1``.  Its usage text does
    not list the flag; a suite-aware binary's does.
    """

    probe = subprocess.run([str(engine), "--help"], capture_output=True, text=True)
    return SUITE_INIT_FLAG in (probe.stdout or "") + (probe.stderr or "")


def aerosol_status(engine, init):
    """The engine's ``--aerosol-status`` record for ``init``, or ``None`` when
    the binary predates the suite-aware entries.  Only a failed call probes
    the usage, so a working engine is asked once; a suite-aware engine that
    fails is reported with its own error, as before."""

    completed = subprocess.run([str(engine), "--aerosol-status", str(init)],
                               capture_output=True, text=True)
    if completed.returncode == 0:
        return json.loads(completed.stdout)
    if not engine_has_suite_init(engine):
        return None
    raise subprocess.CalledProcessError(completed.returncode, completed.args,
                                        completed.stdout, completed.stderr)


def _engine_requirement() -> str:
    from .engine_pin import gpuwm_requirement

    return gpuwm_requirement()


def _predates_suite_init(engine, need: str) -> str:
    return (f"{need} needs gpuwm 2.9.0's suite-aware native initializer, and the installed "
            f"rw_mpas_init ({engine}) predates it (its usage lists no {SUITE_INIT_FLAG}). "
            f"Install an engine inside this release's range (pip install '{_engine_requirement()}') or build the init for the suite "
            "with an engine that carries it")


def unknown_suite_refusal(suite, known):
    """The sentence for a --physics-suite no init route serves.

    THE BREAKAGE THIS PREVENTS (hex 0.4.0 recut, 2026-10-16): ``woof hex init --physics-suite <name>`` stopped
    with a bare ``KeyError`` traceback for a suite the door did not know.  Every RRFS-MPAS suite now has its
    producer row (data/profiles/init-producers.v1.json) and every MPAS-A v8.4.2 suite runs from the plain init,
    so only a name no table carries reaches this sentence."""
    from .mpasphys.rrfs.cold_start_rrfs import producer_suites
    return (f"--physics-suite {suite} is not a suite the init door initializes; it knows "
            f"{', '.join(sorted(set(known) | producer_suites()))} and every MPAS-A v8.4.2 suite")


def producer_selection(suite, land_surface, *, pin_set=None, overrides=()):
    """``init --physics-suite`` for a suite whose model initializes with its own producer (RRFS-MPAS).

    The producer row of data/profiles/init-producers.v1.json carries the whole recipe: the fork's case-7 init with
    RUC's nine soil nodes, the v8.3.1 L60 grid, TEMPO aerosols and first-guess hydrometeors, its static and its
    boundaries.  RETIRES (2026-10-28, RRFS native-free item C): "hex does not make RRFS initial conditions in this
    release", which sent every RRFS user to the fork's own Fortran init_atmosphere.

    A run that takes Noah in place of RUC (``--physics config_lsm_scheme=sf_noah``, or ``--land-surface noah``) starts
    from the same recipe with Noah's four soil layers."""
    from .mpasphys.rrfs.cold_start_rrfs import producer_for_suite
    picks = dict(item.split("=", 1) for item in overrides if "=" in item)
    land_scheme = picks.get("config_lsm_scheme") or (f"sf_{land_surface}" if land_surface else None)
    key, row = producer_for_suite(suite, pin_set=pin_set, land_scheme=land_scheme)
    return {"land_surface": land_surface or row["soil"]["land_surface"], "scalar_names": (),
            "producer": (key, row),
            "physics_initialization": {"suite": suite, "route": row["title"], "source_pin": row["source_pin"]}}


def mpas_v842_selection(suite, land_surface):
    """``init --physics-suite`` for an MPAS-A v8.4.2 suite: the init this door writes with no suite.

    MPAS-A v8.4.2 runs its suites from init_atmosphere's case-7 fields with Noah's four soil levels, and the
    forecast allocates every other species its suite selects with the Registry defaults
    (mpas_atmphys_init_microphysics.F), so the suite needs nothing more from the init. The suite is still named
    in the receipt, as it is for an ArWen-route suite.
    THE BREAKAGE THIS RETIRES (hex parity run group 7, #28): the door refused the flag ("drop the flag"), so a
    caller that names the suite for both the init and the forecast, as it does on the WOOF-ArWen route, stopped.
    """
    from .errors import MpasPortError
    if land_surface == "ruc":
        # THE BREAKAGE THIS PREVENTS: RUC's nine soil levels in an init whose suite's land model reads four.
        raise MpasPortError(f"--physics-suite {suite} is an MPAS-A v8.4.2 suite, whose land models (Noah, Noah-MP) "
                            "read four soil levels, and --land-surface ruc writes nine; drop --land-surface ruc")
    return {"land_surface": land_surface or "noah", "scalar_names": (),
            "physics_initialization": {
                "suite": suite, "route": "mpas-suite (MPAS-A v8.4.2)",
                "init": "case-7 fields with the land model's four soil levels, the init written with no suite",
                "species": "allocated by the forecast with the Registry defaults (mpas_atmphys_init_microphysics.F)"}}


def source_absent_fill(names, mp_physics, assignments=None):
    """The start value of each species in ``names`` that no analysis supplies and that does not start at zero.

    The engine's own cold-start contract (``woof.ingest.microphysics_cold_start.source_absent_microphysics``, the
    values a WOOF-ArWen regional run starts the same scheme from), read under the engine's default settings and the
    run's own assignments.  NSSL two-moment's CCN number ``qnn`` starts at WRF's ``ccn_conc`` (start_em.F's fill);
    every other absent moment of the schemes hex runs starts at the allocation zero and is not listed.  A scheme
    the contract does not know starts every absent species at zero, as before this function existed.
    """
    import dataclasses
    try:
        from woof.config import RunConfig
        from woof.ingest.microphysics_cold_start import source_absent_microphysics
    except ImportError:
        return {}
    settings = {field.name: field.default for field in dataclasses.fields(RunConfig)
                if field.default is not dataclasses.MISSING}
    known = set(settings)
    settings.update({key: value for key, value in dict(assignments or {}).items() if key in known})
    settings["mp_physics"] = int(mp_physics)
    try:
        from types import SimpleNamespace
        _, values = source_absent_microphysics(SimpleNamespace(**settings))
    except ValueError:
        return {}
    values = dict(values)
    # A boundary layer that advects its own scalar (SA-TKE-EDMF's tke_edmf) starts it where the engine's own state
    # does (woof.core.physics_inventory.PBL_ADVECTED_SCALARS).  THE BREAKAGE: started at the allocation zero, the
    # column would open on no turbulence at all, a start the engine never makes.  Only a name the run's block
    # carries is filled, so a selection without such a PBL is unchanged.
    try:
        from woof.core.physics_inventory import PBL_ADVECTED_SCALARS
    except ImportError:
        PBL_ADVECTED_SCALARS = {}
    for name, start in PBL_ADVECTED_SCALARS.get(int(settings.get("bl_pbl_physics", 0) or 0), ()):
        values.setdefault(name, start)
    return {name: float(value) for name, value in values.items() if name in names and float(value) != 0.0}


def _forecast_row(physics, selectors):
    """The species row the forecast's column seam checks its scalar block against.

    The resolved column profile names it (column_profile['microphysics']): a declared row by the microphysics
    selector, or the row derived from the engine's plan when the selection transports more than the declared row
    (a boundary layer's own scalar).  THE BREAKAGE: the block was sized from the microphysics selector's declared
    row, so a selection whose plan adds a scalar stopped at its first step ("the selection's species row
    'mp_tempo@900' carries [...] not the scalar block [...]").  Without a column profile, the selector's row.
    """
    from .species_row import species_row_for_scheme
    profile = physics.get("column_profile") if isinstance(physics, dict) else None
    if isinstance(profile, str):
        # The resolution receipt names the profile by id; the profile itself is registered in this process.
        try:
            from .cuda_suite_physics_v841 import physics_suite
            profile = physics_suite(profile)
        except Exception:
            profile = None
    name = (profile or {}).get("microphysics") if hasattr(profile, "get") else None
    if name:
        try:
            return species_row_for_scheme(str(name))
        except Exception:
            pass
    return species_row_for_scheme(selectors["config_microp_scheme"])


def _scheme_start(selectors, engine_physics=None):
    """``(species names, nonzero start values)`` of the microphysics a selector block names."""
    from .species_row import species_row_for_scheme
    row = species_row_for_scheme(selectors["config_microp_scheme"])
    names = row.names()
    return names, source_absent_fill(names, row.mp_physics, engine_physics)


def init_selection(suite, land_surface, *, profile=None, pin_set=None, overrides=None):
    from .errors import MpasPortError
    from .physics_suites import DEFAULT_SUITE, load_table, suite_row
    from .species_row import species_row_for_scheme
    table = load_table()
    overrides = [str(item) for item in overrides or ()]
    if overrides and suite is None and profile is None:
        suite = DEFAULT_SUITE  # the suite the forecast door gives choices named with no suite
    if profile is not None:
        row = table.get("experimental_profiles", {}).get(profile)
        if row is None or "initialization" not in row:
            raise MpasPortError(f"physics profile {profile!r} has no initialization row")
        if suite not in (None, row["base_suite"]):
            raise MpasPortError("physics profile and initialization suite differ")
        selection = mpas_v842_selection(row["base_suite"], land_surface)
        selection.update(row["initialization"], scalar_names=tuple(row["required_init_fields"]), profile=profile)
        return selection
    if suite is None:
        return {"land_surface": land_surface or "noah", "scalar_names": ()}
    from .mpasphys.rrfs.cold_start_rrfs import producer_for_suite
    known = [row["name"] for row in table["suites"]]
    if suite not in known and producer_for_suite(suite, pin_set=pin_set) is not None:
        return producer_selection(suite, land_surface, pin_set=pin_set, overrides=overrides)
    if suite not in known and suite in set(table.get("mpasphys_v842", {}).get("suite_routes", {})):
        return mpas_v842_selection(suite, land_surface)
    if suite not in known:
        raise MpasPortError(unknown_suite_refusal(suite, known))
    selectors = suite_row(suite)["selectors"]
    from .errors import ConfigurationRefusal
    try:
        species_row_for_scheme(selectors["config_microp_scheme"])
        declared = True
    except ConfigurationRefusal:
        declared = False
    if overrides or not declared:
        # The run's single scheme choices over the suite, resolved exactly as the forecast door resolves them, so
        # the init carries the species and the soil levels of the schemes the forecast will run.  A suite whose
        # microphysics no declared species row names (held_suarez: microphysics off) is resolved the same way,
        # and its start carries the engine's own row.  THE BREAKAGE THIS PREVENTS: held_suarez stopped every
        # regional start ("no species row declares 'off'", once the land row below was read).
        from .physics_suites import parse_override, resolve_physics
        resolved = resolve_physics(suite, [parse_override(item) for item in overrides])
        selectors = resolved.selectors
        carried = table["options"]["config_lsm_scheme"][selectors["config_lsm_scheme"]].get("carried") or {}
        names, fill = _scheme_start(selectors, resolved.engine_physics)
        required = table["options"]["config_microp_scheme"][selectors["config_microp_scheme"]].get("carried", {}).get("requires_aerosol_climatology", False)
        return {"land_surface": land_surface or carried.get("land_surface_scheme", "noah"), "scalar_names": names,
                "requires_climatology": required, "scalar_fill": fill,
                "choices": {"suite": suite, "overrides": dict(resolved.overrides),
                            "config_microp_scheme": selectors["config_microp_scheme"],
                            "config_lsm_scheme": selectors["config_lsm_scheme"]}}
    # A land-surface row may carry no scheme name (sf_noah names none), and the start is then made with Noah's soil, as
    # the resolved branch above does.  THE BREAKAGE THIS PREVENTS: KeyError 'carried' at the start.
    land = (table["options"]["config_lsm_scheme"][selectors["config_lsm_scheme"]].get("carried") or {}).get(
        "land_surface_scheme", "noah")
    names = species_row_for_scheme(selectors["config_microp_scheme"]).names()
    required = table["options"]["config_microp_scheme"][selectors["config_microp_scheme"]].get("carried", {}).get("requires_aerosol_climatology", False)
    return {"land_surface": land_surface or land, "scalar_names": names, "requires_climatology": required}



def profile_init_matches(output, flags):
    """A cached cold init must name the requested profile's verified preparation."""
    from .global_door import forecast_arg_physics
    profile = forecast_arg_physics(flags or ()).get("profile")
    if not profile:
        return True
    path = Path(output).with_name(Path(output).name + ".provenance.json")
    if not path.is_file():
        return False
    fields = json.loads(path.read_text()).get("physics_initialization") or {}
    return (fields.get("profile") == profile
            and (fields.get("resolution") or {}).get("matches_wrf_471_reference") is True)


def complete_profile_start(init, flags, start_time):
    """Give a start cut from a parent run's own state the fields the named physics profile reads (nc, nifa, nwfa).

    The parent's frames carry an aerosol only when it ran the same microphysics; a coarse parent's do not, and the
    profile refuses a start without them.  What the parent handed on is kept, and the aerosol climatology of the start's
    month fills the rest, as it does for every analysis start.  Returns what was added, or None when nothing was."""
    from .global_door import forecast_arg_physics
    profile = forecast_arg_physics(flags or ()).get("profile")
    if not profile:
        return None
    from netCDF4 import Dataset
    from .init_door import resolve_engine
    from .netcdf_lock import NETCDF
    selection = {**init_selection(None, None, profile=profile), "force_climatology": False}
    with NETCDF, Dataset(str(init)) as start:
        missing = sorted(set(selection["scalar_names"]) - set(start.variables))
    if not missing:
        return None
    return {"added": missing, **initialize_species(resolve_engine(None), Path(init), selection,
                                                   Namespace(start_time=start_time, wif_climatology=None))}


def _synthetic_source(path):
    receipt = Path(path).with_name(Path(path).name + ".provenance.json")
    if not receipt.is_file():
        return False
    document = json.loads(receipt.read_text())
    fields = document.get("physics_initialization") or document
    return fields.get("source") == "synthetic"


def initialize_species(engine, output, selection, arguments):
    names = selection["scalar_names"]
    argv = [str(engine), "--augment-init", str(output), "--scalar-names", ",".join(names)]
    argv.extend(("--land-surface", selection["land_surface"]))
    fill = selection.get("scalar_fill") or {}
    if fill:
        # Species the analysis cannot supply that do not start at zero (source_absent_fill): the engine creates
        # each at its value where the init has no variable for it, and never touches one the init carries.
        argv.extend(("--scalar-fill", ",".join(f"{name}={value!r}" for name, value in sorted(fill.items()))))
    fields_path = None
    resolution_receipt = None
    if "nwfa" in names:
        from woof.ingest.wif_climatology import (
            resolve_wif_climatology, describe_wif_source, load_wif_climatology,
            wif_fields_for_grid,
        )
        status = aerosol_status(engine, output)
        if status is None:
            raise ValueError(_predates_suite_init(engine, "Initializing aerosol-aware microphysics (nwfa, nifa)"))
        supplied = status["analysis_pair"]
        if selection.get("requires_climatology") and (selection.get("force_climatology") or _synthetic_source(output)):
            supplied = False
        if not supplied:
            resolution = resolve_wif_climatology(getattr(arguments, "wif_climatology", None))
            if not resolution.resolved and selection.get("requires_climatology"):
                from woof.table_assets import stage_wif_dataset
                from woof.ingest.wif_dataset import resolve_wif_data_root, WIF_DATASET_FILE
                if stage_wif_dataset() != 0:
                    raise ValueError("selected microphysics requires analyzed aerosols or the verified monthly WIF dataset; acquisition failed")
                resolution = resolve_wif_climatology(resolve_wif_data_root() / WIF_DATASET_FILE)
            resolution_receipt = describe_wif_source(resolution)
            if not resolution.resolved and selection.get("requires_climatology"):
                # TEMPO's backend refuses invented aerosols at step 0
                # (woof/core/mpas_column_batch.py); a synthetic profile here
                # would only move that refusal onto a mislabelled file.
                raise ValueError("selected microphysics requires analyzed aerosols or the monthly WIF "
                                 "climatology, and neither resolved: " + json.dumps(resolution_receipt, default=str))
            if resolution.resolved:
                # Transport the target geometry to the existing Rust-seeded
                # WRF climatology pipeline as raw float32, never as text: a
                # 3 km mesh carries 2.4 million columns.
                import numpy as np
                transport = Path(output).with_name(Path(output).name + ".aerosol-transport")
                if transport.exists():
                    shutil.rmtree(transport)
                fields_path = transport
                try:
                    target_run = subprocess.run([str(engine), "--aerosol-target", str(output),
                        "--target-dir", str(transport)], capture_output=True, text=True)
                    if target_run.returncode:
                        raise ValueError("native aerosol target geometry failed: " + target_run.stderr)
                    target = json.loads(target_run.stdout)
                    cells, levels = int(target["cells"]), int(target["levels"])

                    def column(name, count):
                        values = np.fromfile(transport / target["files"][name], dtype="<f4")
                        if values.size != count:
                            raise ValueError(f"aerosol target {name} has {values.size} values, {count} expected")
                        return values

                    lat = column("latitude", cells).reshape(1, cells)
                    lon = column("longitude", cells).reshape(1, cells)
                    pressure = column("pressure", cells * levels).reshape(cells, levels).T[:, None, :]
                    phb = column("phb", cells * (levels + 1)).reshape(cells, levels + 1).T[:, None, :]
                    # A level above the climatology's top (a lid above about 70 km) takes the column's
                    # top-level value, as levels below its bottom take the bottom value; a grid inside it is
                    # interpolated as before.  The GFS v17 127-level grid's top layer sits at 1.2 Pa.
                    fields, _ = wif_fields_for_grid(load_wif_climatology(resolution.path), lat, lon,
                        arguments.start_time, np.ascontiguousarray(pressure), np.ascontiguousarray(phb),
                        backend="rust", above_top="constant")
                    for name in ("nwfa", "nifa"):
                        values = np.ascontiguousarray(np.asarray(fields[name], dtype=np.float32)[:, 0, :].T)
                        if values.shape != (cells, levels):
                            raise ValueError(f"climatology {name} came back {values.shape}, not {(cells, levels)}")
                        values.astype("<f4").tofile(transport / f"{name}.f32le")
                except BaseException:
                    shutil.rmtree(transport, ignore_errors=True)
                    raise
                argv.extend(("--aerosol-fields", str(fields_path)))
    try:
        completed = subprocess.run(argv, capture_output=True, text=True)
    finally:
        if fields_path is not None:
            shutil.rmtree(fields_path, ignore_errors=True)
    if completed.returncode:
        hint = ""
        if "no variable for" in completed.stderr:
            # An rw_mpas_init from before scheme-pick inits (gpuwm 2.9.13 and earlier) creates only the species of
            # the suites it knew, and refuses every other name in --scalar-names with this sentence.
            hint = (f"  The installed rw_mpas_init ({engine}) predates inits for a microphysics picked over a "
                    "suite: it creates only the species of the suites it shipped with.  Update woof to a release "
                    "whose rw_mpas_init takes --scalar-fill")
        raise ValueError("native physics initialization failed: " + completed.stderr.rstrip() + hint)
    receipt = json.loads(completed.stdout)
    receipt["resolution"] = resolution_receipt
    receipt["argv"] = argv
    if selection.get("profile"):
        receipt["profile"] = selection["profile"]
    if selection.get("choices"):
        receipt["choices"] = selection["choices"]
    return receipt


def _give_working_name(start, working) -> None:
    """Give the start file a private name for ``rw_mpas_init --augment-init``, without copying its bytes.

    The tool writes a whole new file and renames it over the name it was handed, so the start itself is never written.
    Copying it first moved every byte twice: 1.74 GB for a 60 km globe of 55 levels, on every forecast whose
    microphysics or land needs fields the start lacks. Where a hard link cannot be made (another disk, another
    owner's file) the start is copied."""
    import os
    try:
        os.link(os.path.realpath(start), working)
    except OSError:
        shutil.copyfile(start, working)


def _own_file(start, working) -> None:
    """A working name the tool left untouched is still the start's own file: give it bytes of its own."""
    import os
    if os.path.samefile(start, working):
        os.unlink(working)
        shutil.copyfile(start, working)


def prepare_forecast_init(init, destination, physics, start_time, mesh=None):
    """Complete selected physics from source analysis before opening the driver.

    The point chain selects physics at forecast time. A legacy four-layer
    initializer therefore needs replay from its recorded MET, not padding.
    The caller's input stays intact; the derived file has its own receipt.
    ``mesh`` is the forecast's mesh name; the gfs_v17 start reads the drag statistics its forecast reads.
    """
    if physics is None:
        return init, None
    from .gfs_v17_start import is_gfs_v17
    if is_gfs_v17(physics):
        # gfs_v17 (experimental, opt-in): the GFS v17 start and fixed fields beside the ordinary physics init,
        # which the suite's species row needs as every suite does (tke_edmf, o3mr planes).  No other suite
        # reaches this line, so every other start is unchanged.
        from .gfs_v17_start import prepare_gfs_v17_init
        return prepare_gfs_v17_init(init, destination, physics, start_time, ordinary=_prepare_ordinary_init,
                                    mesh=mesh)
    return _prepare_ordinary_init(init, destination, physics, start_time)


def _replay_keeps_its_source_clock(replayed, source_init, start_time) -> None:
    """Give a soil replay the start time of the init it replays.

    rw_mpas_init copies the capsule's global attributes and stamps no clock of its own, and the constructed route's
    capsule is the vertical artifact shared by every init on the mesh (``~/.cache/gpuwm-hex/vertical``), whose
    ``config_start_time`` is restamped by each init.  THE BREAKAGE THIS PREVENTS (60 km, rrfs_v2_tempo_candidate,
    1 Dec 2026): a 22 May init staged on the mesh after the 21 May one moved the capsule's clock to 22 May; the
    21 May forecast's RUC soil replay copied it, and the forecast refused "--start-time '2024-05-21_00:00:00'
    disagrees with the init's config_start_time '2024-05-22_00:00:00'".  The replay now carries its source init's
    clock (``start_time`` when the source names none); the text is the same 19 characters, so the classic header is
    rewritten in place at constant size. The source's level counts are stamped into the shared file the same way and go
    the same way."""
    from netCDF4 import Dataset
    with NETCDF, Dataset(source_init) as source:
        clock = (str(source.getncattr("config_start_time")).strip()
                 if "config_start_time" in source.ncattrs() else (str(start_time).strip() if start_time else None))
        counts = {name: source.getncattr(name) for name in ("config_nfglevels", "config_nfgsoillevels")
                  if name in source.ncattrs()}
    with NETCDF, Dataset(replayed, "r+") as dataset:
        held = (str(dataset.getncattr("config_start_time")).strip()
                if "config_start_time" in dataset.ncattrs() else None)
        if clock and held != clock:
            dataset.setncattr("config_start_time", clock)
        for name, count in counts.items():
            if name in dataset.ncattrs() and dataset.getncattr(name) != count:
                dataset.setncattr(name, count)


def _prepare_ordinary_init(init, destination, physics, start_time, *, in_place=False, source_init=None):
    """prepare_forecast_init's body for every suite (gfs_v17 calls it after its own start).

    When ``in_place=True``, ``init`` is already a private writable working copy of ``source_init``
    owned by the caller; augmentation runs directly on that working file and promotes it atomically
    to ``destination``, avoiding a second full-file copy of multi-GB init files.
    """
    from netCDF4 import Dataset
    from .physics_suites import load_table
    from .species_row import species_row_for_scheme
    from .init_door import resolve_engine
    selectors = physics["selectors"]
    # A selector the generic column seam runs straight from the engine's
    # registry (``lin-mp2``, ``ssib``: its registry option id) has no row in
    # the suite table at all.  THE BREAKAGE (hex 0.6.1; found by the option
    # matrix of fork jacobbieker/woof PR 379): every such microphysics, and
    # SSiB, stopped here with a bare KeyError before the forecast opened.  An
    # absent row is an engine-only row, the same as a table row without a
    # carried block.
    options = load_table()["options"]
    land = options["config_lsm_scheme"].get(selectors["config_lsm_scheme"], {}).get("carried")
    if land is None:
        return init, None
    names = _forecast_row(physics, selectors).names()
    # Engine-only rows (including non-aerosol Thompson) have no legacy
    # carried block. Aerosol requirements remain explicit metadata, as for TEMPO.
    required = (options["config_microp_scheme"].get(selectors["config_microp_scheme"], {})
                .get("carried", {}).get("requires_aerosol_climatology", False))
    provenance_source = Path(source_init) if source_init is not None else Path(init)
    synthetic_source = required and _synthetic_source(provenance_source)
    with NETCDF, Dataset(init) as ds:
        soil = len(ds.dimensions["nSoilLevels"])
        missing = set(names) - set(ds.variables)
        if start_time is None:
            if "config_start_time" in ds.ncattrs():
                start_time = str(ds.getncattr("config_start_time"))
            elif "xtime" in ds.variables:
                start_time = ds.variables["xtime"][0].tobytes().decode("ascii").strip(" \0")
    if "o3mr" in missing:
        # THE BREAKAGE THIS PREVENTS: oz_phys_2015's prognostic ozone started at the allocation zero gives the
        # radiation an ozone-free stratosphere (the tracer replaces the climatology) and leaves the photochemistry
        # to build the layer up from nothing over weeks.  The start is the analysis ozone or nothing.
        raise ValueError(
            f"oz_phys_2015 carries the prognostic ozone o3mr, which starts from the analysis; {init} has no o3mr. "
            "Put the GFS O3MR analysis on the init first (python -m woof.hex.ozone_start INIT O3MR.nc)")
    soil_change = soil != land["n_soil_levels"]
    engine = None
    aerosol_change = False
    category_change = False
    if "nwfa" in names or land["land_surface_scheme"] != "noah":
        engine = resolve_engine(None)
        state = aerosol_status(engine, init)
        if state is None:
            # THE BREAKAGE THIS PREVENTS (golden 0.4.0 round 2, install
            # gate on the gpuwm 2.9.0 candidate b32d6fa48): every --physics
            # selection with a non-Noah land model, convection off included,
            # stopped at the door with an unnamed "Command [... rw_mpas_init
            # --aerosol-status ...] returned non-zero exit status 1"; the same
            # row ran at 64104cd, before this road existed.  Aerosols and a
            # soil-level change cannot be done without the suite-aware engine
            # and are refused by name; the shoreline soil-category check alone
            # is skipped, as the bare default run does, and said so.
            if "nwfa" in names:
                raise ValueError(_predates_suite_init(engine, f"{selectors['config_microp_scheme']} (nwfa, nifa)"))
            if soil_change:
                raise ValueError(_predates_suite_init(
                    engine, f"{land['land_surface_scheme']} with {land['n_soil_levels']} soil levels"))
            if missing:
                raise ValueError(_predates_suite_init(
                    engine, f"missing physics species ({', '.join(sorted(missing))})"))
            print(f"PHYSICS-INIT shoreline soil-category check not run: the installed rw_mpas_init ({engine}) "
                  f"predates {SUITE_INIT_FLAG} (gpuwm 2.9.0's suite-aware init); the init's categories are "
                  "used as written, as a bare default run uses them", flush=True)
            if in_place:
                work, dst = Path(init), Path(destination)
                if dst.exists():
                    raise ValueError(f"physics initialization destination already exists: {dst}")
                work.replace(dst)
                return dst, None
            return init, None
        aerosol_change = "nwfa" in names and (bool(missing) or not state["analysis_pair"] or synthetic_source)
        category_change = land["land_surface_scheme"] != "noah" and state.get("soil_category_mismatches", 0) > 0
    if not missing and not soil_change and not aerosol_change and not category_change:
        if in_place:
            work, dst = Path(init), Path(destination)
            if dst.exists():
                raise ValueError(f"physics initialization destination already exists: {dst}")
            work.replace(dst)
            return dst, None
        return init, None
    if not start_time:
        raise ValueError("physics initialization needs the initial state's valid time for source analysis and monthly climatology")
    engine = engine or resolve_engine(None)
    init, destination = Path(init), Path(destination)
    provenance_source = Path(source_init) if source_init is not None else init
    if destination.exists():
        raise ValueError(f"physics initialization destination already exists: {destination}")

    again = None
    import os as _os, uuid as _uuid
    private_target = private_folder = None
    if soil_change:
        from . import start_again
        from .file_digest import sha256_file
        source_receipt = provenance_source.with_name(provenance_source.name + ".provenance.json")
        if not source_receipt.is_file():
            raise ValueError(start_again.refusal(provenance_source, soil, land, physics,
                                                 "it has no source-analysis provenance beside it"))
        source = json.loads(source_receipt.read_text())
        if (source.get("output") or {}).get("sha256") != sha256_file(provenance_source):
            raise ValueError(start_again.refusal(provenance_source, soil, land, physics,
                                                 "it was changed after it was made, and its record does not say how"))
        private_folder = destination.with_name(f".{destination.name}.{_os.getpid()}.{_uuid.uuid4().hex[:8]}.again")
    elif in_place:
        target = init
    else:
        private_target = destination.with_name(f"{destination.name}.{_os.getpid()}.{_uuid.uuid4().hex[:8]}.part.nc")
        target = private_target

    try:
        if soil_change:
            private_folder.mkdir()
            try:
                asked = start_again.words(source, land["land_surface_scheme"], physics)
                print(f"START  {provenance_source.name}: made again for {land['land_surface_scheme']}'s "
                      f"{land['n_soil_levels']} soil levels (it has {soil}) from {asked[asked.index('--met') + 1]}; a start "
                      f"made with {start_again.directly(physics, land['land_surface_scheme'])} saves this step",
                      file=sys.stderr, flush=True)
                target, again = start_again.make(source, asked, private_folder, start_time=start_time, engine=engine)
            except start_again.NotWhole as error:
                raise ValueError(start_again.refusal(provenance_source, soil, land, physics, str(error))) from None
            _replay_keeps_its_source_clock(target, provenance_source, start_time)
            if in_place and init != provenance_source:
                with NETCDF, Dataset(init) as src_o3, Dataset(target, "a") as dst_o3:
                    if "o3mr" in src_o3.variables:
                        o3 = src_o3.variables["o3mr"]
                        if "o3mr" not in dst_o3.variables:
                            var = dst_o3.createVariable("o3mr", o3.dtype, o3.dimensions)
                            var.setncatts({k: o3.getncattr(k) for k in o3.ncattrs() if k != "_FillValue"})
                        else:
                            var = dst_o3.variables["o3mr"]
                        var[...] = o3[...]
        elif not in_place:
            _give_working_name(init, target)
        selection = {"land_surface": land["land_surface_scheme"], "scalar_names": names, "requires_climatology": required,
                     "force_climatology": synthetic_source,
                     "scalar_fill": source_absent_fill(
                         names, _forecast_row(physics, selectors).mp_physics,
                         physics.get("engine_physics"))}
        receipt = initialize_species(engine, target, selection,
            Namespace(start_time=start_time, wif_climatology=None))
        _own_file(provenance_source, target)
        receipt.update(source_init=str(provenance_source), soil_levels=land["n_soil_levels"],
                       replay_argv=None if again is None else again["engine_argv"])
        if again is not None:
            # What the readers of a start's record ask of it (init_balance, published_static), and the whole of it.
            receipt.update({key: again[key] for key in ("published_static", "condensate_balance") if again.get(key)},
                           start_again=again)
        prov_path = destination.with_name(destination.name + ".provenance.json")
        prov_tmp = destination.with_name(f"{destination.name}.{_os.getpid()}.{_uuid.uuid4().hex[:8]}.provenance.tmp")
        try:
            prov_tmp.write_text(json.dumps(receipt, indent=2) + "\n")
            if target != destination:
                target.replace(destination)
            from .start_two_metre import carry
            carry(provenance_source if again is None else target, destination)
            prov_tmp.replace(prov_path)
        finally:
            prov_tmp.unlink(missing_ok=True)
    finally:
        if private_target is not None:
            private_target.unlink(missing_ok=True)
        if private_folder is not None:
            shutil.rmtree(private_folder, ignore_errors=True)
    return destination, receipt
