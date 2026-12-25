"""Wheel-time CUDA driver orchestration. No CUDA arithmetic lives here."""
from __future__ import annotations
from woof.hex import numerics as _hex_numerics

import ast
import base64
import hashlib
import importlib
import itertools
import json
import lzma
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import os
from pathlib import Path
import re
import threading

from .aot import (ARCHITECTURES, OLDER_ARCHITECTURES, DIRECT_ROUTE, RAW_ROUTE, compiler_identity, local_options,
                  portable_options, preserve_final_options, recipe, source_hash)



#: The compiler recipe catalogs are kept as JSON in the tree; the wheel carries each as ``<name>.xz`` (setup.py
#: BuildHex).  THE BREAKAGE THIS PREVENTS (woof hex 0.7.0 with gfs_v17, 1 Dec 2026): deflated in the wheel the two
#: catalogs took 10.9 MB and the wheel came to 99,998,996 B, 1,004 B under the index's 100,000,000 B cap; as xz they
#: take about 1.9 MB.  Nothing is dropped: the rows read back byte for byte.
CATALOG_GLOB = "compiler-recipes*.json"
#: The fast transport's units, one per chunk width (cuda_transport_fast_v841.pack_modules).
TRANSPORT_WIDTH_FAMILY = "transport_width"


def catalog_path(data: Path, name: str) -> Path:
    """``data/name`` as the tree keeps it, else its ``.xz`` as the wheel carries it (``data/name`` when neither)."""
    for candidate in (data / name, data / (name + ".xz")):
        if candidate.is_file():
            return candidate
    return data / name


def recipe_catalogs(data: Path) -> list[Path]:
    """Every compiler recipe catalog under ``data``, one path per catalog name, plain JSON before its ``.xz``."""
    names = {path.name for path in data.glob(CATALOG_GLOB)}
    names |= {path.name[:-3] for path in data.glob(CATALOG_GLOB + ".xz")}
    return [catalog_path(data, name) for name in sorted(names)]


def read_catalog(path: Path):
    """A catalog's rows, from its JSON or its ``.xz``."""
    if path.name.endswith(".xz"):
        import lzma
        return json.loads(lzma.decompress(path.read_bytes()).decode("utf-8"))
    return json.loads(path.read_text(encoding="utf-8"))


_ENGINE_LOCK = threading.RLock()


@contextmanager
def _engine_as(numerics, words):
    """The engine as a run of ``numerics`` has it, with the binary32 words a fast hex run sets (``words``) or without them.

    For a release tool, which lists both numerics in one process. A run never comes here: it lists its own mode."""
    from woof import numerics as engine
    names = ("GPUWM_NUMERICS", "WOOF_BINARY32", "WOOF_FAST_DEFAULTS", "GPUWM_WRF_EXACT")
    with _ENGINE_LOCK:
        kept, mode = {name: os.environ.get(name) for name in names}, engine._mode
        try:
            os.environ.update(GPUWM_NUMERICS=numerics, WOOF_BINARY32=words, WOOF_FAST_DEFAULTS=words, GPUWM_WRF_EXACT="0")
            engine._mode = numerics
            yield
        finally:
            engine._mode = mode
            for name, value in kept.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def _as_compiled(rows, numerics=None):
    """``rows`` in the text the engine compiles for each: the pack and the disk stores are asked for that text.

    THE BREAKAGE THIS PREVENTS (0.7.15, 22 Dec 2026): 25 declared units of a plain run stood here as hex wrote them, while a
    run asked for them with the engine's repairs (:func:`aot.compiled_text`). Every one of them compiled on first use, and the
    checks that read this list stayed green.
    With ``numerics`` named, a unit the engine words of a fast run change is listed in both forms."""
    try:
        from woof.fp32 import source_for
    except ImportError:              # an engine without rewrites
        return list(rows)
    rows = list(rows)
    asked = [i for i, row in enumerate(rows) if row.get("compiler_route") != RAW_ROUTE]      # the raw route is not rewritten
    texts = {i: [] for i in asked}
    if numerics is None:
        states = [None]
    else:
        chosen = _hex_numerics.normalise(numerics)
        states = [(chosen, "0")] if chosen == "strict" else [(chosen, "1"), (chosen, "0")]
    for state in states:
        with (nullcontext() if state is None else _engine_as(*state)):
            for i in asked:
                text = source_for(rows[i]["source"], tuple(rows[i].get("options") or ()))
                if text not in texts[i]:
                    texts[i].append(text)
    made = []
    for i, row in enumerate(rows):
        for text in texts.get(i, [row["source"]]):
            old, new = source_hash(row["source"]), source_hash(text)
            made.append(row if text == row["source"] else {
                **row, "source": text, "source_sha256": new, "module_key": row["module_key"].replace(old, new)})
    return made


def inventory(package_root=None, numerics=None, compiler_family=None, *, compiler=None, catalogs=True):
    """Read production KernelCache declarations, using their source bindings.

    ``numerics`` names the kernel numerics the rows compile with (``fast`` or ``strict``,
    :mod:`woof.hex.numerics`); ``None`` is this process's mode.
    ``compiler`` binds the recorded CuPy header layout to its CUDA family.
    ``compiler_family`` selects that family's recorded include paths; ``None``
    retains all catalogs for inspection. The legacy catalog belongs to CUDA 13.

    Proof instruments have local source variables and are excluded. Production
    declarations that cannot be resolved fail the build rather than disappear.
    ``catalogs=False`` returns the declared rows only (no recorded recipes).
    """
    root = Path(package_root or Path(__file__).resolve().parents[1])
    result = {}
    excluded = {"cuda_ftz.py", "cuda_ftz_v841.py", "cuda_dualrun.py"}
    for path in sorted(root.rglob("*.py")):
        if path.name in excluded or "drivers" in path.parts:
            continue
        # Shape resolution forwards runtime source/key arguments. Its generic
        # carriers remain declared at the callers; concrete shapes are recorded
        # by first-use discovery, rather than evaluated from this forwarding ABI.
        if path.name in {"runtime.py", "aot.py", "aot_build.py", "cuda_shape.py"}:
            continue
        text = path.read_text(encoding="utf-8-sig")
        # Only a file whose text names raw_kernel can hold a raw_kernel(s) call, so the rest are not parsed:
        # the same rows.  THE COST THIS REMOVES (eight-card system, 2026-10-29): parsing and walking all ~500 files was
        # 10 of the 15 s the cold catalog took on one thread before the compile pool could start.
        if "raw_kernel" not in text:
            continue
        # A module whose kernels exist only as first-use families (opt-in paths whose source is completed at the first
        # launch, as cuda_shape's are) says so with a module-level AOT_FIRST_USE_ONLY = "<reason>": it is left out by
        # name, never by a failed parse. THE BREAKAGE THIS PREVENTS (hex 0.7.0 fold of the forward-speed bundle): the
        # fast transport names its pack width only at run time, the inventory stopped on it, and every wheel inventory
        # (and four G0 tests) failed with it.
        if re.search(r"(?m)^AOT_FIRST_USE_ONLY\s*=\s*['\"].+['\"]", text):
            continue
        # A module whose sources are completed in code (the fast transport's chunk width) lists every module it can ask
        # for in pack_modules(). They run under fast numerics only. THE BREAKAGE THIS ENDS (hex 0.7.6 to 0.7.13): the
        # fast dynamics, transport and acoustic modules were marked AOT_FIRST_USE_ONLY, no pack held them, and every
        # plain gfs_v17 run on a new install compiled them before its first step; the pack check reads this same
        # inventory, so it stayed green.
        if re.search(r"(?m)^def pack_modules\(\)", text):
            module_name = "woof.hex." + ".".join(path.relative_to(root).with_suffix("").parts)
            if _hex_numerics.normalise(numerics or _hex_numerics.mode()) == "fast":
                for key, source in importlib.import_module(module_name).pack_modules():
                    row = {"module_key": key, "source": source, "options": [*_hex_numerics.kernel_base(numerics)],
                           "source_sha256": source_hash(source)}
                    if re.search(r"\.nt\d+$", key):
                        # A run asks for one or two of the widths: with no pack the rest compile after every other row.
                        row["physics_family"] = TRANSPORT_WIDTH_FAMILY
                    result[hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()] = row
            continue
        tree = ast.parse(text)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)
                 and n.func.attr in ("raw_kernel", "raw_kernels") and len(n.args) >= 2]
        if not calls:
            continue
        module_name = "woof.hex." + ".".join(path.relative_to(root).with_suffix("").parts)
        namespace = vars(importlib.import_module(module_name))
        # The resident launcher takes a unit and source as arguments. Resolve
        # its two production bindings using the same source providers, without
        # constructing a session or querying a GPU during wheel discovery.
        bindings = [namespace]
        if module_name == "woof.hex.mpasphys.resident_v842":
            bindings = [dict(namespace, unit="latitude", source=namespace["_LATITUDE"]),
                        dict(namespace, unit="preparation", source=namespace["preparation_source"]())]
        for call in calls:
            keywords = {k.arg: k.value for k in call.keywords}
            if "module_key" not in keywords:
                raise ValueError(f"{path}:{call.lineno}: missing module_key")
            for binding in bindings:
                def value(node):
                    return eval(compile(ast.Expression(node), str(path), "eval"), binding)
                try:
                    key = value(keywords["module_key"])
                    source = value(call.args[1])
                    extra = value(keywords["options"]) if "options" in keywords else ()
                except Exception as error:
                    raise ValueError(f"{path}:{call.lineno}: unresolved kernel declaration: {error}") from error
                row = {"module_key": key, "source": source,
                       "options": [*_hex_numerics.kernel_base(numerics), *extra],
                       "source_sha256": source_hash(source)}
                if module_name == "woof.hex.mpasphys.resident_v842":
                    # These calls use MpasPhysicsKernelCache, whose carrier
                    # route appends these flags and bypasses RawModule's FTZ
                    # override. Record that actual compile request.
                    carrier = (*row["options"], "--fmad=false", "--ftz=false",
                               "--prec-div=true", "--prec-sqrt=true")
                    row = recipe({"source": source,
                                  "options": _hex_numerics.options(carrier, numerics=numerics),
                                  "route": "direct-nvrtc", "filename": "kern.cu"})
                digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
                result[digest] = row
    # Direct-NVRTC regional declarations retain native subnormal words.
    from woof.hex.cuda_regional_v841 import (
        MODULE_KEY, CUDA_REGIONAL_SOURCE, REGIONAL_CUDA_OPTIONS,
    )
    regional = {"module_key": MODULE_KEY, "source": CUDA_REGIONAL_SOURCE,
                "options": list(_hex_numerics.options(REGIONAL_CUDA_OPTIONS, numerics=numerics)),
                "source_sha256": source_hash(CUDA_REGIONAL_SOURCE),
                "compiler_route": "direct-nvrtc"}
    digest = hashlib.sha256(json.dumps(regional, sort_keys=True).encode()).hexdigest()
    result[digest] = regional
    for row in _physics_rows(numerics):
        digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        result[digest] = row
    for row in shape_inventory(numerics):
        digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        result[digest] = row
    from . import arch_admission
    from woof.hex.cuda_fp32 import CUDA_FTZ_HELPERS
    probe = recipe({"source": CUDA_FTZ_HELPERS + arch_admission._PROBE_KERNEL,
                    "options": list(_hex_numerics.kernel_base(numerics))})
    result[probe["module_key"]] = probe
    result = {hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest(): row
              for row in _as_compiled(result.values(), numerics)}
    # Preserve each compiler family's exact include layout. A CUDA 13
    # recording has nvidia/cu13, while CUDA 12 requests cuda_runtime; treating
    # those options as aliases would weaken the loader's compile contract.
    # Only source-bound KernelCache declarations suppress recorded copies.
    # Earlier catalogs must not suppress a later family's different options.
    if not catalogs:
        return list(result.values())
    declared = {row["source_sha256"] for row in result.values()}
    selections = {selection(row) for row in result.values()}
    catalogs = recipe_catalogs(root / "data")
    if compiler_family is not None:
        family_catalog = catalog_path(root / "data", f"compiler-recipes-cuda{int(compiler_family)}.json")
        if not family_catalog.is_file() and int(compiler_family) == 13:
            family_catalog = catalog_path(root / "data", "compiler-recipes.json")
        if not family_catalog.is_file():
            raise ValueError(f"no compiler recipe catalog for CUDA {compiler_family}: {family_catalog}")
        catalogs = [family_catalog]
    for catalog in catalogs:
        entries = read_catalog(catalog)
        if not isinstance(entries, list) or len(entries) > 4000:
            raise ValueError("compiler recipe inventory is malformed or oversized")
        # A KernelCache module is served under its own module key before
        # CuPy is asked, so the same source recorded through CuPy is skipped.
        for entry in entries:
            row = catalog_recipe(entry, compiler)
            # A direct or raw NVRTC recording is its own request (its own key,
            # options and program name) even when a KernelCache declares the
            # same source.  THE BREAKAGE (VRFS, 0.4.9, 2026-10-28): the output
            # diagnostics, number carriers, resident latitude and v841 physics
            # prep were recorded on the direct route and dropped here, so every
            # fresh box compiled them at first use in both numerics.
            if (row["source_sha256"] in declared
                    and row.get("compiler_route") not in (DIRECT_ROUTE, RAW_ROUTE)):
                continue
            if selection(row) in selections:
                continue
            selections.add(selection(row))
            digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
            result[digest] = row
    if not result:
        raise ValueError("empty CUDA module inventory cannot produce an AOT wheel")
    return list(result.values())


#: The documented rows' shape-specialised module requests (see :func:`shape_inventory`).
SHAPE_CENSUS = "kernel-shapes.v1.json"


def shape_inventory(numerics=None):
    """The shape-specialised modules the documented rows request, as declared pack rows.

    ``woof.hex.cuda_shape`` bakes a mesh's dimensions into a few hot dycore kernels and names each module by the
    specialised source, so no generic declaration serves them and the recipe merge drops them as specific to one
    mesh.  The documented rows run on fixed published meshes, so every user of a row asks for the same modules:
    ``data/kernel-shapes.v1.json`` lists each row's requests (kernel and dimension values) and this specialises
    each from the current source, with the options its module's generic declaration compiles with.  THE BREAKAGE
    THIS PREVENTS (woof hex 0.6.2): the README's global-120km forecast compiled six such modules on the card on
    first use (6.2 s) after loading 117 from kernel-packs-v0.6.2.  The census is this package's own, as the
    physics rows are (:func:`physics_inventory`), whatever ``package_root`` an inventory walks."""
    from woof.hex.cuda_shape import specialize

    census = json.loads((Path(__file__).resolve().parents[1] / "data" / SHAPE_CENSUS).read_text(encoding="utf-8"))
    rows, held = [], set()
    for request in [asked for documented in census["rows"] for asked in documented["requests"]] + moving_shapes(census):
        generic = getattr(importlib.import_module(request["module"]), request.get("source", "_CUDA_SOURCE"))
        dimensions = tuple((str(name), int(value)) for name, value in request["dimensions"])
        source, suffix = specialize(generic, request["kernel"], dimensions)
        if (key := request["module"] + suffix) in held:
            continue
        held.add(key)
        if dict(dimensions)["nlev"] in census.get("moving", {}).get("carrier_levels", ()):
            # A suite of NOAA's fork compiles its dynamics through the physics carrier's cache, a request of its own.
            carrier = (*_hex_numerics.kernel_base(numerics), "--fmad=false", "--ftz=false", "--prec-div=true",
                       "--prec-sqrt=true")
            rows.append(recipe({"source": source, "options": _hex_numerics.options(carrier, numerics=numerics),
                                "route": DIRECT_ROUTE, "filename": "kern.cu", "cache_in_memory": True}))
            continue
        rows.append({"module_key": key, "source": source,
                     "options": list(_hex_numerics.kernel_base(numerics)), "source_sha256": source_hash(source)})
    return rows


def moving_shapes(census):
    """The shape requests of a run whose region moves, one for each combination of the census's values.

    Its texts hold no mesh size (:func:`woof.hex.cuda_shape.resolve`), only the levels, the tracers of one transport call
    and the slots of an edge or a cell, so one small table serves every region.  THE BREAKAGE THIS PREVENTS (0.7.15's
    candidate): the first moving run compiled fourteen of them on the card, about 50 s in all, spread over the run."""
    requests = []
    for asked in census.get("moving", {}).get("requests", ()):
        names = [name for name, _ in asked["dimensions"]]
        for values in itertools.product(*(options for _, options in asked["dimensions"])):
            requests.append({**asked, "dimensions": list(zip(names, values))})
    return requests


def selection(row):
    """What a pack row is selected by: module key, exact options and compile request."""
    return (row["module_key"], tuple(row.get("options", ())),
            json.dumps(row.get("compile_request"), sort_keys=True))


def declared_requests(package_root=None):
    """What the declared inventory already serves, under either numerics.

    Returns the declared source digests (a CuPy-route recording of one is served
    by its declared module key before CuPy is asked, and :func:`inventory` skips
    it) and the declared selections (a direct recording identical to a declared
    physics row adds nothing), so a recipe catalog need not carry either.
    """
    rows = [row for mode in ("strict", "fast")
            for row in inventory(package_root, numerics=mode, catalogs=False)]
    return {row["source_sha256"] for row in rows}, {selection(row) for row in rows}


_GLOBAL_NAME = re.compile(r'__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?void\s+'
                          r'(?:__launch_bounds__\s*\([^)]*\)\s*)?([A-Za-z_][A-Za-z_0-9]*)\s*\(')


def recipe_numerics(options):
    """``fast``, ``strict`` or ``neutral`` (a unit whose options name no hex numerics flag)."""
    options = [str(option) for option in options]
    if "-DHEX_NUMERICS_FAST=1" in options or "--fmad=true" in options:
        return "fast"
    if "--fmad=false" in options:
        return "strict"
    return "neutral"


def _recorded_unit(entry):
    """(file name, entry points) of a direct or raw NVRTC row, catalog or recipe form."""
    route = entry.get("route") or entry.get("compiler_route")
    if route not in (DIRECT_ROUTE, RAW_ROUTE):
        return None
    filename = entry.get("filename") or (entry.get("compile_request") or {}).get("filename")
    names = frozenset(_GLOBAL_NAME.findall(entry.get("source") or ""))
    return (str(filename), names) if names else None


def numerics_gaps(entries, fast_only=(), strict_only=()):
    """Direct-NVRTC units held under one numerics mode only.

    THE BREAKAGE THIS NAMES (VRFS, woof hex 0.4.9, 2026-10-28): the catalog's
    MPAS-route units (RRTMG SW, YSU GWDO, the cloud fraction, sea-ice and
    surface units, the RRFS schemes) were recorded from fast runs only, so the
    pack held no strict image and a fresh box's first strict step compiled them
    on one core: 547 s on one card, one module 519 s.  A unit is its file name
    and its ``__global__`` entry points; two rows of one file sharing an entry
    point are the same unit.  Pass the catalog rows and
    the declared direct rows (:func:`physics_inventory`, both modes).  A unit
    held with hex fast flags needs a strict row; a strict unit needs a fast or
    flag-free row (the engine's own units carry no hex flag in fast numerics).
    Returns ``(missing mode, file name, entry points)``, empty when complete.
    ``fast_only`` names units strict numerics never launches (:data:`FAST_ONLY_FAMILIES`); a fast unit
    whose entry points all lie in one of them needs no strict row.  ``strict_only`` names units fast numerics never
    launches; a strict unit whose entry points all lie in one of them needs no fast row.
    """
    held = {"fast": set(), "strict": set(), "neutral": set()}
    for entry in entries:
        unit = _recorded_unit(entry)
        if unit is not None:
            held[recipe_numerics(entry.get("options", ()))].add(unit)
    def paired(unit, others):
        # Same file and a shared entry point: a unit whose fast source adds or
        # splits kernels (Thompson's level-parallel phases) still pairs.
        return any(unit[0] == other[0] and unit[1] & other[1] for other in others)
    def fast_only_unit(unit):
        return any(unit[0] == other[0] and unit[1] <= other[1] for other in fast_only)
    gaps = [("strict", unit) for unit in held["fast"]
            if not paired(unit, held["strict"]) and not fast_only_unit(unit)]
    gaps += [("fast", unit) for unit in held["strict"]
             if not paired(unit, held["fast"] | held["neutral"])
             and not any(unit[0] == other[0] and unit[1] <= other[1] for other in strict_only)]
    return sorted((mode, filename, tuple(sorted(names))) for mode, (filename, names) in gaps)


#: Physics families compiled under fast numerics only.  Strict never launches them, so a strict image
#: cannot exist and :func:`numerics_gaps` does not ask for one: TEMPO's phase module P
#: (tempo_phase_v303.phase_source, kernels tempo_phase_a..e; rrfs/tempo-yolo 0a09dec9), because strict
#: TEMPO is the warp-per-column module, bitwise to native RRFS-MPAS.  Module S (tempo_rrfs_tail) carries
#: the warp fallback, so it pairs with the strict warp module and is not listed.  The binary32 MYNN-EDMF and
#: orographic drag entries (:func:`_fast_column_rows`) have entry points of their own as well.
FAST_ONLY_FAMILIES = frozenset({"tempo_rrfs_phase", "tempo_rrfs_phase_v325", "rrfs_mynnedmf_fast", "ugwp_oro_fast"})


#: The dycore and glue kernels each numerics mode launches by itself, read from recordings of the same suites under both
#: (woof hex 0.7.15, 21 Dec 2026: regional hrrrv5, the HRRR start, mesoscale_reference and the two RRFS suites, CUDA 12
#: and 13, with every door's fast run).  Fast numerics takes the fused, hybrid and binary32 variants
#: (acoustic_coefficients_fast_v841, the hybrid transport and FCT kernels, the f32 ring gather and scatter,
#: rrfs_post_transport_copy_fast); strict takes the plain ones (acoustic_coefficients_v841, rrfs_post_transport_copy).
#: THE BREAKAGE :func:`numerics_gaps` names cannot happen for them: the other mode never asks for the unit, so it needs no
#: image of it.  A kernel that is added here must be one the other mode's recorded runs did not launch.
FAST_ONLY_DYCORE_ENTRIES = frozenset({
    "acoustic_coefficients_fast_v841", "acoustic_column_fused_indirect_v841", "acoustic_column_fused_smem_v841",
    "acoustic_column_solve_l59_s1_avg", "acoustic_column_solve_l59_s1_noavg", "acoustic_column_solve_l59_sn_avg",
    "acoustic_column_solve_l59_sn_noavg", "acoustic_column_solve_smem_v841", "acoustic_damp_and_ru_fast_v841",
    "acoustic_damp_and_ru_indexed_fast_v841", "acoustic_damp_and_ru_indexed_indirect_v841",
    "acoustic_damp_and_ru_indirect_v841", "acoustic_edge_pack_v841", "acoustic_final_damp_fast_v841",
    "acoustic_final_damp_indirect_v841", "acoustic_rs_ts_fast_v841", "acoustic_ru_step1_fast_v841",
    "acoustic_ru_step1_indirect_v841", "add_diabatic_and_pair_f32", "build_kite_cell_sm_v841",
    "cell_diag_pv_massdiv_fast_v841", "check_scalars_finite_v841", "density_tendency_pair_fast_v841",
    "fct_finish_hvlimit_hybrid_v841", "fct_minmax_from_source_hybrid_v841", "fct_mono_edge_and_residual_hybrid_v841",
    "fct_source_old_hybrid_v841", "fct_vh_low_order_scale_hybrid_v841", "laplacian_divergence_hoist_fast_v841",
    "laplacian_vorticity_hoist_fast_v841", "momentum_filter_lap4_fast_v841", "momentum_filter_seed_fast_v841",
    "pack_adv_pair_sm_v841", "pack_theta_w_v841", "pack_zb_pair_sm_v841", "precompute_ref_coriolis_v841",
    "pressure_gradient_fast_v841", "pv_edge_apvm_fast_v841", "reconstruct_winds_fast_v841_f32",
    "recover_cells_fast_v841", "recover_edges_and_u_fast_v841", "recover_interfaces_and_w_fast_v841",
    "regional_ring_gather_f32", "regional_ring_scatter_f32", "rho_edge_fast_v841", "rrfs_post_transport_copy_fast",
    "smagorinsky_hoist_fast_v841", "solve_region_scrub_inline8_v841", "tangential_velocity_fast_v841",
    "theta_finish_vflux_fast_v841", "theta_w_edge_flux_fast_v841", "theta_w_filter_lap2_hoist_fast_v841",
    "theta_w_filter_lap4_hoist_fast_v841", "theta_w_filter_lap4_packed_hoist_fast_v841",
    "transport_edge_values_hybrid_v841", "transport_pack_skc_to_kcs_v841", "transport_standard_finish_hybrid_v841",
    "transport_target_density_fast_v841", "vector_momentum_fast_v841", "vertex_diagnostics_hoist_fast_v841",
    "vorticity_only_fast_v841", "w_tend_and_omega_fast_v841"})
STRICT_ONLY_DYCORE_ENTRIES = frozenset({
    "acoustic_cell_fused_global_v841", "acoustic_coefficients_v841", "acoustic_cofrz_v841",
    "acoustic_column_post_rt_v841", "acoustic_column_post_w_v841", "acoustic_column_pre_v841",
    "acoustic_column_solve_fused_v841", "acoustic_column_solve_v841", "acoustic_column_sweep_v841",
    "acoustic_damp_and_ru_chunk_v841", "acoustic_prepare_v841", "acoustic_rs_ts_chunk_v841",
    "acoustic_rs_ts_elem_v841", "acoustic_rs_ts_v841", "acoustic_ru_chunk_v841", "acoustic_ru_v841",
    "rrfs_post_transport_copy"})
#: The GFS v17 photochemistry unit strict numerics compiles by file name. Fast numerics compiles the scheme as another unit, by
#: CuPy's cached route, and never asks for this one (recorded first starts of gfs_v17 under both, CUDA 12 and 13, 22 Dec 2026).
STRICT_ONLY_PHOTOCHEMISTRY = ("gfs_photochem.cu", frozenset({"NAME"}))


def catalog_numerics_gaps(catalog_rows):
    """:func:`numerics_gaps` of a recipe catalog beside the declared direct physics rows."""
    declared = [row for mode in ("strict", "fast") for row in physics_inventory(mode)]
    fast_only = {unit for row in declared if row.get("physics_family") in FAST_ONLY_FAMILIES
                 for unit in (_recorded_unit(row),) if unit is not None}
    fast_only.add(("kern.cu", FAST_ONLY_DYCORE_ENTRIES))
    return numerics_gaps([*catalog_rows, *declared], fast_only=fast_only,
                         strict_only={("kern.cu", STRICT_ONLY_DYCORE_ENTRIES), STRICT_ONLY_PHOTOCHEMISTRY})


_PIP_CUDA_INCLUDE = "-I@SITE@/nvidia/"


def toolkit_includes():
    """The CUDA header ``-I`` options this CuPy appends, when they name a toolkit outside site-packages.

    CuPy adds its CUDA include directory from the NVRTC it loaded: the pip
    headers (``<site-packages>/nvidia/cu13/include``) or, when a system toolkit
    shadows the pip wheel, ``/usr/local/cuda/include``.  ``None`` for the pip
    layout or without CuPy, so the recorded layout stands.
    """
    try:
        from .cupy_compat import cupy_include_options
        assembled = cupy_include_options()  # CuPy 14.3 adds them outside assemble_cupy_compiler_options
    except Exception:
        return None
    portable = portable_options([option for option in assembled if str(option).startswith("-I")])
    toolkit = [option for option in portable if not option.startswith("-I@SITE@/")]
    return toolkit or None


def catalog_recipe(entry, compiler=None):
    """Bind recorded CuPy include roots to the compiler the rows are formed for.

    CUDA 12 and 13 pip runtimes put headers in different directories. Keep
    those paths exact in the pack so production selection needs no aliases.
    With ``compiler`` (this process's compiler) and a system toolkit's headers
    in CuPy's own options, the recorded pip include becomes that toolkit's.
    THE BREAKAGE THIS ENDS (CUDA 13.0 driver 580, 2026-10-24): CuPy
    loaded the system libnvrtc and compiled with ``-I/usr/local/cuda/include``,
    so 150 of 217 first-run requests matched neither the pack nor the
    ahead-of-time pool and compiled in the foreground on one core.
    """
    options = portable_options(entry.get("options", ()))
    version = (compiler or {}).get("nvrtc") or ()
    if version and version[0] == 12:
        options = ["-I@SITE@/nvidia/cuda_runtime/include"
                   if option == "-I@SITE@/nvidia/cu13/include" else option
                   for option in options]
    toolkit = toolkit_includes() if compiler is not None else None
    if toolkit and any(option.startswith(_PIP_CUDA_INCLUDE) for option in options):
        bound = []
        for option in options:
            if option.startswith(_PIP_CUDA_INCLUDE):
                bound.extend(toolkit)
                toolkit = []
            else:
                bound.append(option)
        options = bound
    if compiler is not None and entry.get("extra_source") is not None and _adds_headers_itself():
        # Recorded under CuPy 14.2: the request the loaded CuPy makes for the same kernel.
        from .cupy_compat import source_for_14_3
        entry = {key: value for key, value in entry.items() if key != "extra_source"}
        entry["source"] = source_for_14_3(entry["source"])
        entry["use_bundled_headers"] = entry["use_toolkit_headers"] = True
        from .cupy_compat import bare_options
        options = portable_options(bare_options(local_options(options))[0])
    return recipe({**entry, "options": options})


def _adds_headers_itself():
    from .cupy_compat import adds_headers_itself
    try:
        return adds_headers_itself()
    except ImportError:
        return False


def physics_inventory(numerics=None, *, mynn_math_source=None):
    """:func:`_physics_rows`, each in the text the engine compiles for it (:func:`_as_compiled`)."""
    return _as_compiled(_physics_rows(numerics, mynn_math_source=mynn_math_source), numerics)


def _physics_rows(numerics=None, *, mynn_math_source=None):
    """Direct MYNN, MYNN-EDMF and sfclay images, in exact and corrected forms.

    Raw NVRTC call sites are not KernelCache declarations and were absent from
    every wheel inventory, leaving minutes of serial compilation on a new box.
    Assemble these with the production source providers and the same flags.
    """
    from woof.hex.mpasphys import bl_mynn_v842 as bl, sf_mynn_v842 as sf, sfclay_mm5_v842 as mm5
    from woof.hex.mpasphys import resources_build as resources
    from woof.hex.mpasphys import noah_v842 as noah, rrtmg_lw_v842 as lw
    from woof.hex.mpasphys import gf_mpas_v842 as gf, thompson_v842 as thompson
    from woof.hex.mpasphys import thompson_aero_v842 as thompson_aero
    from woof.hex.mpasphys import thompson_low_reflectivity as thompson_low
    from woof.hex.mpasphys import thompson_start_sizes as start_sizes
    from woof.hex.mpasphys import ntiedtke_v842 as ntiedtke
    from woof.hex.mpasphys import ysu_v842 as ysu
    from woof.hex.mpasphys import ysu_gwdo_v842 as ysu_gwdo
    from woof.hex.mpasphys import kim_gwdo_2026 as kim_gwdo
    from woof.hex.mpasphys.rrfs import sfclay_mm5 as rrfs_mm5
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_c942418 as edmf
    from woof.hex.mpasphys.rrfs import smoke_9652bbf as smoke, smoke_resident
    from woof.hex.cuda_fp32 import CUDA_FTZ_HELPERS
    from woof.hex.mynn_glibc_math import mynn_glibc_source

    # A pinned replay deck may supply a historical math header. Its source
    # remains distinct from the default header and needs its own pack rows.
    mynn_maths = (resources.mynn_maths(resources._vendored_maths())
                  if mynn_math_source is None else mynn_math_source)

    mode = _hex_numerics.mode() if numerics is None else _hex_numerics.normalise(numerics)
    # The columns with a binary32 form keep their earlier fast text too (binary32_source.form): a run takes it under
    # WOOF_HEX_FAST_DEFAULT=0 or WOOF_HEX_FAST_PHYSICS=0, and would compile it on first use.
    forms = ("fast", "fast64") if mode == "fast" else (mode,)
    declarations = [
        ("ntiedtke", ntiedtke.cuda_source(), ntiedtke.CUDA_OPTIONS, "kern.cu"),
        ("ysu", ysu.cuda_source(ysu.shared_device_math_header()), ysu.COMPILER_OPTIONS, "kern.cu"),
        # MMM-physics 550b5b4 (WRF v4.8.0's YSU top-down cap, mmm_version.py): the correct-mode default.
        ("ysu", ysu.cuda_source(ysu.shared_device_math_header(), "550b5b4"), ysu.COMPILER_OPTIONS, "kern.cu"),
        *(("bl_mynn_adapter", bl.adapter_source(form), bl.MYNN_CUDA_OPTIONS, "kern.cu") for form in forms),
    ]
    # The limited-area boundary module (cuda_regional_v841._direct_regional_module) asks the direct bridge for
    # "nvrtc.direct.<source digest>"; the inventory held it only under its module name, which that bridge never
    # asks for.  THE BREAKAGE THIS ENDS (hex 0.5.0 gate, 2026-11-09): every limited-area run compiled it in each
    # rank and worker process (1.8 s in each of 8 processes of a fresh-install regional run, every run: its
    # request is not cached on disk).
    from woof.hex import cuda_regional_v841 as regional
    declarations.append(("regional_lbc", regional.CUDA_REGIONAL_SOURCE, regional.REGIONAL_CUDA_OPTIONS, "kern.cu"))
    # One MYNN-EDMF image per RRFS pin the route table names (resources_build.rrfs_mynnedmf_images), so the
    # pack carries the hrrrv5 default pin's image, not only the 1d6e370e one.
    import importlib
    for _key, module in resources.rrfs_mynnedmf_images():
        edmf = importlib.import_module("woof.hex.mpasphys." + module)
        texts = [edmf.MODULE_CUDA]
        if module.endswith("bl_mynnedmf_v611"):
            # The version hrrrv5 runs, with the repairs correct mode puts in its text. THE BREAKAGE THIS PREVENTS: with only the
            # text as it stands listed, the first strict hrrrv5 run on a machine compiled the repaired one itself, for minutes
            # on one core and in more than 20 GB of main memory.
            texts.append(edmf.module_cuda(edmf.CORRECTIONS))
        declarations.extend(("bl_mynnedmf", CUDA_FTZ_HELPERS + mynn_glibc_source() + edmf.ARRAY_SUPPORT + text,
                             edmf.CUDA_OPTIONS, "rrfs_mynnedmf.cu") for text in texts)
    # The forecast applies RP7 before selecting the fast column scheduler.
    # A recorded fast run cannot supply strict/correct's different source:
    # 0.4.9 omitted that image and its first MYNN call compiled for ~499 s.
    # Assemble every supported request with the production transformations,
    # without changing either the kernel text or the process's numerics mode.
    # The exact text and every subset of the correct-mode text corrections (RP7 always in correct mode; RP8 with
    # mixlength 1; either can be skipped by config_physics_correct_skip), so no correct-mode run compiles MYNN at its
    # first call.
    from itertools import combinations
    # PB3 to PB7 come together with each of them, not as subsets of their own (a hundred and twenty-eight texts of this size): a run
    # that skips one of the five alone compiles at its first call.
    _together = {"PB3", "PB4", "PB5", "PB6", "PB7"}
    _ids = sorted(set(bl.MYNN_TEXT_CORRECTIONS) - _together)
    for corrections in (frozenset(), *(_together.union(c) for n in range(len(_ids) + 1)
                                       for c in combinations(_ids, n))):
        declarations.extend(("bl_mynn", bl.module_source(mynn_maths, corrections, numerics=form),
                             bl.MYNN_CUDA_OPTIONS, "kern.cu") for form in forms)
    for corrections in ((), ("RP3",)):
        # sf_mynn: the exact text, and correct mode's, which has the limit on z/L in stable air too (RP11).
        declarations.extend([
            ("sf_mynn", sf._cuda_source(frozenset(corrections), stable="gfs" if corrections else "mynn"), sf.CUDA_OPTIONS, "kern.cu"),
            ("sfclay_mm5", mm5._shared_math_source() + mm5._cuda_text(corrections),
             mm5.COMPILE_OPTIONS, "sfclay_mm5_v842.cu"),
        ])
    # A plain rrfs_convection_permitting run: that limit, with part ice in a kernel of its own (rrfs/part_ice_skin).
    declarations.append(("sf_mynn", sf._cuda_source(frozenset(), stable="gfs"), sf.CUDA_OPTIONS, "kern.cu"))
    declarations.append(("rrfs_sfclay_mm5", rrfs_mm5.cuda_source(),
                         mm5.COMPILE_OPTIONS, "rrfs_mm5.cu"))
    # Both supported MYNN-SFC pins call NVRTC directly, outside the AST inventory.
    # hrrrv5 selects v6.1; its source must be present even when no recorded recipe
    # has exercised that suite. Wave feedback changes the source as well.
    from woof.hex.mpasphys.rrfs import sf_mynnsfc_v600, sf_mynnsfc_v610
    for surface in (sf_mynnsfc_v600, sf_mynnsfc_v610):
        for waves in (False, True):
            declarations.append(("rrfs_sf_mynnsfc", surface.cuda_source(waves=waves, stable="mynn"),
                                 ("--std=c++17", "--fmad=false", "--ftz=false",
                                  "--prec-div=true", "--prec-sqrt=true"), "kern.cu"))
    # Noah: the exact text, and correct mode's with every correction of its own (noah_ground), which a plain run loads; a plain
    # run on NOAA's RRFS suites has the one the fork table names.
    from woof.hex.mpasphys.noah_ground import CORRECT_MODE_SOURCE as noah_corrections
    noah_sources = [noah._shared_tables_source(noah.cuda_source(tuple(chosen), numerics))
                    for chosen in ((), sorted(noah_corrections))]
    from woof.hex.mpasphys import rrtmg_sw_v842 as sw
    for form in forms:
        declarations.append(("rrtmg_lw", lw.module_source(0, form),
                             ("-std=c++17", "--ftz=false", "--fmad=false",
                              "--prec-div=true", "--prec-sqrt=true"), "mpas_rrtmg_lw_v842.cu"))
        declarations.append(("rrtmg_sw", shortwave_source(form), sw.COMPILE_OPTIONS,
                             "mpas_rrtmg_sw_v842.cu"))
    rows = [{**recipe({"source": source,
                       "options": list(_hex_numerics.options(options, numerics=numerics)),
                       **({"cache_in_memory": True} if family in {"ysu", "rrfs_sf_mynnsfc"} else {}),
                       "route": "direct-nvrtc", "filename": filename}), "physics_family": family}
            for family, source, options, filename in declarations]
    # One image per ported SMOKE pin: 9652bbf (1d6e370e row) and 5d2c71e2 (the shipping 44c0849 row).
    from woof.hex.mpasphys.rrfs import smoke_5d2c71e2
    for pinned in (smoke, smoke_5d2c71e2):
        rows.append({**recipe({"source": pinned.cuda_source(smoke_resident.math_source(pinned), columns=True,
                                                    numerics=numerics),
                               "options": list(_hex_numerics.options(pinned.cuda_options(columns=True),
                                                                     numerics=numerics)),
                               "route": "raw-nvrtc", "filename": "rrfs_smoke.cu"}),
                     "physics_family": "rrfs_smoke"})
    for noah_source in noah_sources:
        rows.append({**recipe({"source": noah_source,
                               "options": list(_hex_numerics.options(noah.CUDA_OPTIONS,
                                               keep_ftz=True, numerics=numerics)),
                               "route": "direct-nvrtc", "filename": "kern.cu"}),
                     "physics_family": "noah_shared_tables"})
    for gf_corrections in ((), ("WB6", "WB7", "CU2")):
        rows.append({**recipe({"source": gf.cuda_source(gf_corrections),
                               "options": list(_hex_numerics.options(gf.COMPILER_OPTIONS, numerics=numerics)),
                               "route": "raw-nvrtc", "filename": "gf_mpas_v842.cu"}),
                     "physics_family": "gf_mpas"})
    # RRFS GF-Li ("hrrrv5 + storm scheme" on the zoom globe). THE BREAKAGE THIS ENDS: absent here, a fresh box compiled
    # it at its first convection call, about 2 min on one core while the card waited (cold canary, 2026-10-31).
    from woof.hex.mpasphys.rrfs import cu_gfl_bf6a4b0 as gfl
    for gfl_corrections in ((), ("GL2", "WB6")):
        rows.append({**recipe({"source": gfl.cuda_source(gfl_corrections),
                               "options": list(_hex_numerics.options(gfl.COMPILER_OPTIONS, numerics=numerics)),
                               "route": "raw-nvrtc", "filename": "cu_gfl_bf6a4b0.cu"}),
                     "physics_family": "rrfs_cu_gfl_bf6a4b0"})
    from woof.hex.mpasphys import seaice_v842 as seaice
    from woof.hex.mpasphys.rrfs import noah_seaice as rrfs_seaice, part_ice_skin
    rows.append({**recipe({"source": part_ice_skin.CUDA_SOURCE,
                           "options": list(_hex_numerics.options(part_ice_skin.CUDA_OPTIONS, numerics=numerics)),
                           "route": "direct-nvrtc", "filename": part_ice_skin.FILENAME}),
                 "physics_family": "rrfs_part_ice_skin"})
    for family, source, filename in (
            ("noah_seaice", seaice.cuda_source(4), "kern.cu"),
            ("noah_seaice", seaice.cuda_source(4, ("LB2", "SD2")), "kern.cu"),
            ("noah_seaice", seaice.cuda_source(4, ("LB2", "RP3", "SD2")), "kern.cu"),
            ("rrfs_noah_seaice", rrfs_seaice.cuda_source(4), "rrfs_noah_seaice.cu")):
        rows.append({**recipe({"source": source,
                               "options": list(_hex_numerics.options(("--std=c++11", "--fmad=false",
                                   "--ftz=false", "--prec-div=true", "--prec-sqrt=true"),
                                   keep_ftz=True, numerics=numerics)),
                               "route": "direct-nvrtc", "filename": filename}),
                     "physics_family": family})
    # RUC land surface (ruc_lsm_8c9f1a8._module: the hrrrv5 land model and its sea-ice entry context), compiled
    # in memory at every run.  THE BREAKAGE THIS ENDS (hex 0.5.0 gate, 2026-11-09): absent here, every hrrrv5 run
    # compiled it on one core beside its set-up, 7.3 s of a 1 h forecast's 61 s on a fresh install.
    from woof.hex.mpasphys.rrfs import (ruc_ground_cover, ruc_ground_step, ruc_lsm_8c9f1a8 as ruc, ruc_heat, ruc_snow_hrrr,
                                         ruc_transpiration, ruc_water)
    land = ruc.forecast_source(numerics, ruc_snow_hrrr.form("ruclsm" if numerics == "strict" else "hrrr"),
                               ruc_transpiration.form("ruclsm" if numerics == "strict" else "leaf"),
                               ruc_water.form("ruclsm" if numerics == "strict" else "whole"),
                               ruc_heat.form("ruclsm"),
                               ruc_ground_cover.form("ruclsm" if numerics == "strict" else "plants"),
                               ruc_ground_step.form("ruclsm" if numerics == "strict" else "corrected"))
    for context in ((), ("-DRUC_ICE_ENTRY_CONTEXT",)):
        rows.append({**recipe({"source": ruc.shared_math_source() + land,
                               "options": [*_hex_numerics.options(ruc.CUDA_OPTIONS, keep_ftz=True, numerics=numerics),
                                           *context],
                               "cache_in_memory": True,
                               "route": "direct-nvrtc", "filename": "kern.cu"}),
                     "physics_family": "rrfs_ruc_lsm"})
    if mode == "fast":
        rows.extend(_fast_column_rows())
    # MPAS and RRFS standard vertical grids, with production workspace storage.
    for levels in (55, 59):
        for native_dx in (False, True):
            rows.append({**recipe({"source": ysu_gwdo.kernel_source(levels, native_dx, numerics=numerics),
                                   "options": list(_hex_numerics.options(ysu_gwdo.COMPILE_OPTIONS, numerics=numerics)),
                                   "cache_in_memory": True,
                                   "route": "direct-nvrtc", "filename": "ysu_gwdo_v842.cu"}),
                         "physics_family": "ysu_gwdo"})
            # The KIM drag (MMM 63c806d + MPAS PR #1409, kim_gwdo_2026._module): the correct-mode default drag.
            rows.append({**recipe({"source": kim_gwdo.kernel_source(levels, native_dx),
                                   "options": list(_hex_numerics.options(kim_gwdo.COMPILE_OPTIONS, numerics=numerics)),
                                   "cache_in_memory": True,
                                   "route": "direct-nvrtc", "filename": "kim_gwdo_2026.cu"}),
                         "physics_family": "kim_gwdo"})
        for form in forms:
            for corrections in ((), ("WB3", "WB8", "WB9", "WB10", "WB11", "WB14", "WB15"), ("WB1", "WB3", "WB8", "WB9", "WB10", "WB11", "WB14", "WB15")):
                source = thompson.cuda_source(device_math_source=resources.thompson_maths(resources._vendored_maths()),
                                              max_levels=levels, corrections=corrections, workspace=True, numerics=form)
                rows.append({**recipe({"source": source,
                                       "options": list(_hex_numerics.options(thompson.COMPILE_OPTIONS, numerics=mode)),
                                       "route": "direct-nvrtc", "filename": "kern.cu"}),
                             "physics_family": "thompson_workspace"})
            # The same column module without the per-column workspace (thompson_v842._module workspace=False, exact
            # text). THE BREAKAGE THIS ENDS: absent here, a cold convection_permitting run compiled it on one core at
            # its first radar/history output, 12.3-13.5 s after step 1 (eight-card system, 64 -> 2 km zoom globe, 2026-10-29).
            source = thompson.cuda_source(device_math_source=resources.thompson_maths(resources._vendored_maths()),
                                          max_levels=levels, corrections=(), workspace=False, numerics=form)
            rows.append({**recipe({"source": source,
                                   "options": list(_hex_numerics.options(thompson.COMPILE_OPTIONS, numerics=mode)),
                                   "route": "direct-nvrtc", "filename": "kern.cu"}),
                         "physics_family": "thompson"})
            # Thompson-aerosol (mp_thompson_aerosols: the hrrr-like-aerosol profile, the regional GFS cold-start
            # default since 0.4.10) on the same shared driver build, as launch_driver compiles it.
            # THE BREAKAGE THIS ENDS: absent here, every pack missed the default's microphysics
            # (direct lookup module_missing at 55 and 59 levels, both numerics, every arch, while mp_thompson
            # hit), so a fresh box compiled the whole Thompson column on one core at the first microphysics step.
            for corrections in ((), ("WB1", "WB3", "WB8", "WB9", "WB10", "WB11", "WB14", "WB15")):
                source = thompson_aero.cuda_source(device_math_source=resources.thompson_maths(resources._vendored_maths()),
                                                   max_levels=levels, corrections=corrections, workspace=True, numerics=form)
                rows.append({**recipe({"source": source,
                                       "options": list(_hex_numerics.options(thompson.COMPILE_OPTIONS, numerics=mode)),
                                       "route": "direct-nvrtc", "filename": "kern.cu"}),
                             "physics_family": "thompson_aero_workspace"})
            # The start state's particle sizes (RP16), launched once before the first radiation call of both schemes.
            # THE BREAKAGE THIS ENDS: absent here, every start compiled this text on one core.
            for aerosol in (False, True):
                source = start_sizes.cuda_source(resources.thompson_maths(resources._vendored_maths()), levels,
                                                 aerosol=aerosol, numerics=form)
                rows.append({**recipe({"source": source,
                                       "options": list(_hex_numerics.options(thompson.COMPILE_OPTIONS, numerics=mode)),
                                       "route": "direct-nvrtc", "filename": "kern.cu"}),
                             "physics_family": "thompson_start_sizes"})
    # The sizes correct mode hands RRTMG (RP17, SW4, LW2): one text for every suite and level count.
    from woof.hex.mpasphys import ice_size_v842 as ice_size
    rows.append({**recipe({"source": ice_size.SOURCE,
                           "options": list(_hex_numerics.options(ice_size.OPTIONS, numerics=mode)),
                           "route": "direct-nvrtc", "filename": ice_size.FILENAME}),
                 "physics_family": "rrtmg_cloud_sizes"})
    # The 1 km reflectivity both Thompson schemes sample on every step (one text for every level count).
    for form in forms:
        source = thompson_low.cuda_source(resources.thompson_maths(resources._vendored_maths()), numerics=form)
        rows.append({**recipe({"source": source,
                               "options": list(_hex_numerics.options(thompson.COMPILE_OPTIONS, numerics=mode)),
                               "route": "direct-nvrtc", "filename": "kern.cu"}),
                     "physics_family": "thompson_low_reflectivity"})
    from woof.hex.mpasphys import wsm6_v842 as wsm6
    from woof.hex.mpasphys.rrfs import wsm6 as rrfs_wsm6
    from woof.hex.rkind_libm import wsm6_device_math_header
    header = wsm6_device_math_header()
    rows.append({**recipe({"source": rrfs_wsm6.relative_humidity_source(),
                           "options": list(wsm6.compiler_options(numerics)),
                           "route": "direct-nvrtc", "filename": "kern.cu"}),
                 "physics_family": "rrfs_wsm6_relhum"})
    # The 1 km reflectivity WSM6 samples on every step (one text for every level count).
    from woof.hex.mpasphys import wsm6_low_reflectivity as wsm6_low
    from woof.hex.mpasphys.binary32_source import default_text
    for form in forms:
        rows.append({**recipe({"source": default_text(wsm6_low.cuda_source(header, numerics=mode), form),
                               "options": list(wsm6.compiler_options(mode)),
                               "route": "direct-nvrtc", "filename": "kern.cu"}),
                     "physics_family": "wsm6_low_reflectivity"})
    for levels in (55, 59):
        # Correct mode (the MPAS-suite door default) compiles WSM6 with its applied findings (WB3, WB5, WB13) beside
        # the exact text. THE BREAKAGE THIS ENDS: absent here, every default-mode mesoscale_reference run
        # NVRTC-compiled the corrected WSM6 unit on one core before its first microphysics step.
        # cuda_entry passes slot_corrections(call, CORRECT_MODE_SOURCE): every finding WSM6 has text for, sorted.
        corrected = tuple(sorted(wsm6.CORRECT_MODE_SOURCE))
        rows.append({**recipe({"source": wsm6.cuda_source(header, max_levels=levels, corrections=corrected,
                                                          numerics=numerics),
                               "options": list(wsm6.compiler_options(numerics)),
                               "route": "direct-nvrtc", "filename": "kern.cu"}),
                     "physics_family": "wsm6"})
        for family, source in (
                ("wsm6", wsm6.cuda_source(header, max_levels=levels, numerics=numerics)),
                ("wsm6_workspace", wsm6.workspace_size_source(header, levels, numerics=numerics)),
                ("rrfs_wsm6_radar", rrfs_wsm6.radar_source(header, levels, numerics=numerics))):
            rows.append({**recipe({"source": source,
                                   "options": list(wsm6.compiler_options(numerics)),
                                   "route": "direct-nvrtc", "filename": "kern.cu"}),
                         "physics_family": family})
    # RRFS TEMPO (hrrrv5 and every mp_tempo suite) at the RRFS init door's L60 grid (59 layers): the
    # warp-per-column module tempo_v303.launch_mpas compiles. THE BREAKAGE THIS ENDS: absent here, a
    # fresh box compiled it on one core at the first microphysics step (27-29 s on an RTX 5090 host, both numerics).
    from woof.hex.mpasphys.rrfs import tempo_v303 as tempo
    rows.append({**recipe({"source": tempo.warp_source(resources.tempo_maths(resources._vendored_maths()),
                                                        max_levels=TEMPO_RRFS_LEVELS, numerics=numerics),
                           "options": list(_hex_numerics.options(tempo.COMPILE_OPTIONS, numerics=numerics)),
                           "route": "direct-nvrtc", "filename": "kern.cu"}),
                 "physics_family": "tempo_rrfs"})
    # The default TEMPO, tempo_v3.2.5 (tempo_v325.launch_mpas: the warp module in both numerics). THE BREAKAGE
    # THIS ENDS: absent here, every default hrrrv5 run NVRTC-compiled it on one core at the first microphysics
    # step (78 s strict, verification host RTX 5090 host, 2026-11-09).
    from woof.hex.mpasphys.rrfs import tempo_v325
    rows.append({**recipe({"source": tempo_v325.warp_source(resources.tempo_maths(resources._vendored_maths()),
                                                             max_levels=TEMPO_RRFS_LEVELS, numerics=numerics),
                           "options": list(_hex_numerics.options(tempo_v325.COMPILE_OPTIONS, numerics=numerics)),
                           "route": "direct-nvrtc", "filename": "kern.cu"}),
                 "physics_family": "tempo_rrfs_v325"})
    # The same module as correct mode (the default) compiles it: with the fork corrections tempo_v325 applies as
    # text (fork_corrections; TP4).  THE BREAKAGE THIS ENDS: the row above is the uncorrected text, which only a
    # run that skips TP4 asks for, so every default strict hrrrv5 run compiled the corrected module on one core at
    # its first microphysics step.
    rows.append({**recipe({"source": tempo_v325.warp_source(resources.tempo_maths(resources._vendored_maths()),
                                                             max_levels=TEMPO_RRFS_LEVELS, numerics=numerics,
                                                             corrections=tempo_v325.CORRECTIONS),
                           "options": list(_hex_numerics.options(tempo_v325.COMPILE_OPTIONS, numerics=numerics)),
                           "route": "direct-nvrtc", "filename": "kern.cu"}),
                 "physics_family": "tempo_rrfs_v325"})
    # TEMPO's particle sizes of the start state, once before the first radiation call of a correct-mode run (RC3).
    from woof.hex.mpasphys.rrfs import tempo_start_sizes
    rows.append({**recipe({"source": tempo_start_sizes.cuda_source(resources.tempo_maths(resources._vendored_maths()),
                                                                   version="v3.2.5", numerics=numerics,
                                                                   corrections=tempo_v325.CORRECTIONS),
                           "options": list(_hex_numerics.options(tempo_v325.COMPILE_OPTIONS, numerics=numerics)),
                           "route": "direct-nvrtc", "filename": "kern.cu"}),
                 "physics_family": "tempo_rrfs_start_sizes"})
    # MYNN's cloud cover of the air a run begins with, once before its first radiation call (RC4).
    from woof.hex.mpasphys.rrfs import mynn_start_cover
    rows.append({**recipe({"source": mynn_start_cover.cuda_source(numerics),
                           "options": list(mynn_start_cover.compile_options(numerics)),
                           "route": "direct-nvrtc", "filename": "kern.cu"}),
                 "physics_family": "mynn_rrfs_start_cover"})
    # NSSL's, of the same call; Thompson's are the MPAS suites' own rows (thompson_start_sizes).
    from woof.hex.mpasphys.rrfs import nssl_start_sizes
    rows.append({**recipe({"source": nssl_start_sizes.cuda_source(),
                           "options": list(_hex_numerics.options(nssl_start_sizes.OPTIONS, numerics=numerics)),
                           "route": "direct-nvrtc", "filename": nssl_start_sizes.FILENAME}),
                 "physics_family": "nssl_rrfs_start_sizes"})
    # TEMPO's reflectivity of a given state (tempo_refl_v303: the f000 frame of a correct-mode TEMPO forecast
    # and the state analysis posterior observers). It asks for the same text and strict options under both
    # numerics, but the engine drops --fmad=false from every compile of a fast process (woof.numerics
    # effective_options), and the pack is selected by those final options: a fast run asks for the row without it.
    # THE BREAKAGE THIS ENDS: absent here, every correct-mode TEMPO forecast compiled it on one core beside its
    # set-up; with only the strict row, every FAST one still did (options_mismatch, 2.2 s of a fresh-install
    # hrrrv5 run, hex 0.5.0 gate, 2026-11-09).
    from woof.hex.mpasphys.rrfs import tempo_refl_v303 as tempo_refl
    refl_options = [option for option in tempo_refl.module_options()
                    if (numerics or _hex_numerics.mode()) == "strict" or option != "--fmad=false"]
    rows.append({**recipe({"source": tempo_refl.module_source(TEMPO_RRFS_LEVELS),
                           "options": refl_options,
                           "route": "direct-nvrtc", "filename": "kern.cu", "cache_in_memory": True}),
                 "physics_family": "tempo_rrfs_refl"})
    rows.append({**recipe({"source": tempo_refl.module_source(TEMPO_RRFS_LEVELS, "v3.2.5"),
                           "options": refl_options,
                           "route": "direct-nvrtc", "filename": "kern.cu", "cache_in_memory": True}),
                 "physics_family": "tempo_rrfs_refl_v325"})
    # The same two modules as a default (correct mode) run compiles them: with the snow-moments correction
    # (TP5, tempo_refl.REFL_CORRECTIONS).  THE BREAKAGE THIS ENDS: with only the two rows above, every default
    # TEMPO forecast compiled its f000 reflectivity module on one core beside its set-up.
    for version, family in (("v3.0.3", "tempo_rrfs_refl"), ("v3.2.5", "tempo_rrfs_refl_v325")):
        rows.append({**recipe({"source": tempo_refl.module_source(TEMPO_RRFS_LEVELS, version,
                                                                  tempo_refl.REFL_CORRECTIONS),
                               "options": refl_options,
                               "route": "direct-nvrtc", "filename": "kern.cu", "cache_in_memory": True}),
                     "physics_family": family})
    # The same NGW image contains initialization, column execution and writeback.
    # RRFS L60 otherwise compiled it for 599.7 s at first use on NVRTC 13.4.
    from woof.hex.mpasphys import ugwp_ngw_v842 as ngw
    rows.append({**recipe({"source": ngw.cuda_source(TEMPO_RRFS_LEVELS),
                           "options": list(_hex_numerics.options(ngw.COMPILE_OPTIONS, numerics=numerics)),
                           "route": "direct-nvrtc", "filename": "ugwp_ngw_v842.cu"}),
                 "physics_family": "ugwp_ngw"})
    # Fast numerics runs TEMPO as the (level, cell) phase kernels (module P) plus the warp tail (module S,
    # which also carries the first-call warp fallback and the driver slice kernels): tempo_phase_v303._modules
    # compiles both through direct_image. THE BREAKAGE THIS ENDS: absent here, every fast run NVRTC-compiled
    # both modules on one core at the first microphysics step (33.2 s vs 5.6 s, tempo-yolo 0a09dec9).
    if (numerics or _hex_numerics.mode()) == "fast":
        from woof.hex.mpasphys.rrfs import tempo_phase_v303 as tempo_phase
        maths = resources.tempo_maths(resources._vendored_maths())
        inline = tempo_phase.DEFAULT_INLINE
        for family, source in (("tempo_rrfs_phase", tempo_phase.phase_source(maths, TEMPO_RRFS_LEVELS, inline)),
                               ("tempo_rrfs_tail", tempo_phase.tail_source(maths, TEMPO_RRFS_LEVELS, inline))):
            rows.append({**recipe({"source": source,
                                   "options": list(_hex_numerics.options(tempo.COMPILE_OPTIONS, numerics="fast")),
                                   "route": "direct-nvrtc", "filename": "kern.cu"}),
                         "physics_family": family})
        # The same two modules for the default TEMPO, v3.2.5 (tempo_phase_v325._modules).
        from woof.hex.mpasphys.rrfs import tempo_phase_v325
        # Each twice: as correct mode (the default) compiles it, with tempo_v325's fork corrections (TP4), and the
        # uncorrected text a run that skips TP4 asks for.
        fixed = tuple(tempo_v325.CORRECTIONS)
        for family, source in (("tempo_rrfs_phase_v325", tempo_phase_v325.phase_source(maths, TEMPO_RRFS_LEVELS, inline)),
                               ("tempo_rrfs_tail_v325", tempo_phase_v325.tail_source(maths, TEMPO_RRFS_LEVELS, inline)),
                               ("tempo_rrfs_phase_v325", tempo_phase_v325.phase_source(maths, TEMPO_RRFS_LEVELS, inline, fixed)),
                               ("tempo_rrfs_tail_v325", tempo_phase_v325.tail_source(maths, TEMPO_RRFS_LEVELS, inline, fixed))):
            rows.append({**recipe({"source": source,
                                   "options": list(_hex_numerics.options(tempo_v325.COMPILE_OPTIONS, numerics="fast")),
                                   "route": "direct-nvrtc", "filename": "kern.cu"}),
                         "physics_family": family})
    from woof.hex.mpasphys.rrfs import mp_nssl2m as nssl, nssl_math
    # As exact mode compiles it, and with the fork corrections correct mode (the default) applies.
    for fixes in ((), nssl.CORRECTIONS):
        rows.append({**recipe({"source": nssl.cuda_source(shared_math_source=nssl_math.source(), numerics=numerics,
                                                          corrections=fixes),
                               "options": list(_hex_numerics.options(nssl.CUDA_OPTIONS, numerics=numerics)),
                               "route": "raw-nvrtc", "filename": "nssl.cu"}),
                     "physics_family": "nssl_rrfs"})
    if mode == "fast":
        rows.extend(_binary32_rows(rows))
    return rows


#: Families whose text above is already the form a default run compiles (tests/test_default_is_binary32.py OWN_FORM), or
#: that a run hands to the compiler as it is.  Every other column scheme passes ``binary32_source.default_text`` first.
OWN_FORM_FAMILIES = frozenset({
    "bl_mynn", "bl_mynn_adapter", "regional_lbc", "gf_mpas", "rrtmg_lw", "rrtmg_sw", "thompson", "thompson_workspace",
    "thompson_aero_workspace", "thompson_low_reflectivity", "tempo_rrfs", "tempo_rrfs_v325", "tempo_rrfs_phase",
    "tempo_rrfs_tail", "tempo_rrfs_phase_v325", "tempo_rrfs_tail_v325", "nssl_rrfs", "rrfs_mynnedmf_fast",
    "wsm6_low_reflectivity"})


def _binary32_rows(rows):
    """The text a default run compiles for each scheme of ``rows`` that composes it at the compile call.

    The rows as they stand serve a run with the binary32 part off (``WOOF_HEX_FAST_PHYSICS=0``).  THE BREAKAGE THIS
    PREVENTS: with those alone, every column scheme of a default run compiles on first use."""
    from woof.hex.mpasphys.binary32_source import default_text
    made = []
    for row in rows:
        text = row["source"] if row.get("physics_family") in OWN_FORM_FAMILIES else default_text(row["source"], "fast")
        if text != row["source"]:
            made.append({**row, "source": text, "source_sha256": source_hash(text),
                         "module_key": row["module_key"].replace(row["source_sha256"], source_hash(text))})
    return made


def _fast_column_rows():
    """The binary32 column images of the hrrrv5 suite, each with the options and program name its own call gives.

    THE BREAKAGE THIS ENDS: these four schemes compiled on first use under GPUWM_FWD_SPEED=1, each into a cache folder of
    its own, and no pack held them."""
    from woof.hex.mpasphys import ugwp_oro_v842 as oro
    from woof.hex.mpasphys.rrfs import mynn_fast_v611 as mynn, ruc_ground_cover, ruc_ground_step, ruc_lsm_8c9f1a8 as ruc, ruc_heat, ruc_snow_hrrr, ruc_transpiration, ruc_water, sf_mynnsfc_v610 as surface

    def direct(family, source, options, filename="kern.cu", **request):
        return {**recipe({"source": source, "options": list(options), "route": "direct-nvrtc", "filename": filename,
                          **request}), "physics_family": family}

    land = ruc.fast_cuda_source("fast", ruc_snow_hrrr.form("hrrr"), ruc_transpiration.form("leaf"), ruc_water.form("whole"),
                                ruc_heat.form("ruclsm"), ruc_ground_cover.form("plants"),
                                ruc_ground_step.form("corrected"))
    rows = [direct("rrfs_ruc_lsm_fast", land, (*ruc.FAST_CUDA_OPTIONS, *context), cache_in_memory=True)
            for context in ((), ("-DRUC_ICE_ENTRY_CONTEXT",))]
    rows += [direct("rrfs_sf_mynnsfc_fast", surface.fast_cuda_source(waves=waves, stable="mynn"),
                    surface.FAST_CUDA_OPTIONS, cache_in_memory=True) for waves in (False, True)]
    # The default run's text (correct mode, UG1) and exact mode's.
    rows += [direct("ugwp_oro_fast", oro.fast_cuda_source(TEMPO_RRFS_LEVELS, corrections=repairs),
                    oro.FAST_COMPILE_OPTIONS, oro.FAST_PROGRAM_NAME) for repairs in ((oro.SMALL_SCALE_SECONDS,), ())]
    from woof.hex.mpasphys.rrfs.bl_mynnedmf_v611 import CORRECTIONS as mynn_repairs
    for repairs in (mynn_repairs, ()):          # the default run's text (correct mode) and exact mode's
        for hrrrv5_only in (True, False):
            source, options, filename = mynn.image_request(hrrrv5_only, repairs)
            rows.append({**recipe({"source": source, "options": list(options), "route": "raw-nvrtc", "filename": filename}),
                         "physics_family": "rrfs_mynnedmf_fast"})
    return rows


@lru_cache(maxsize=1)
def _shortwave_table_defines():
    """The certified table layout, without any recorded implementation text.

    The table offsets are fixed by the verified MPAS table set. Kernel code
    and math headers come from their live providers in shortwave_source.
    A different layout still has a different exact compiler request and
    follows the normal foreground path; no cache key is relaxed.
    """
    catalog = catalog_path(Path(__file__).resolve().parents[1] / "data", "compiler-recipes.json")
    for entry in read_catalog(catalog):
        if entry.get("filename") != "mpas_rrtmg_sw_v842.cu":
            continue
        match = re.match(r"\A(?:#define RSW_[TC]_[^\n]*\n)+", entry["source"])
        if match is not None and "#define RSW_T_EXP_TBL " in match[0]:
            return match[0]
    raise ValueError("the MPAS shortwave catalog has no certified raw-table layout")


def shortwave_source(numerics=None):
    """Assemble today's SW implementation, exactly as MPASShortwave does.

    The old recorded recipe missed the three aerosol passes added to the
    live module, so a cold new-mesh forecast compiled SW for 28 s on its
    foreground thread despite the parallel catalog. Bind source at use time
    as the existing LW/Noah/Thompson inventory does.
    """
    import woof.core.rrtmg_sw as legacy
    from woof.hex.mpasphys import rrtmg_sw_v842 as sw

    kernels = Path(legacy.__file__).parent / "kernels"
    return sw.module_source(_shortwave_table_defines(), kernels, numerics)


#: Layers of the RRFS init door's L60 vertical grid (the hrrrv5 deck's nVertLevels).
TEMPO_RRFS_LEVELS = 59


def pack_inventory(package_root=None, compiler_family=None, *, compiler=None):
    """Every row the shipped pack holds: each declared module under strict AND fast numerics.

    THE BREAKAGE THIS PREVENTS: the pack selects on the exact options, so a pack of strict rows
    alone misses every hex kernel of a default (fast) run, and a fresh box JITs them all on one
    core before step 1. Rows both modes share (recorded CuPy recipes) are held once."""
    rows = {}
    for mode in ("strict", "fast"):
        for row in inventory(package_root, numerics=mode, compiler_family=compiler_family, compiler=compiler):
            # One image per selection: a declared physics row and its recorded
            # twin differ only in bookkeeping keys and must not compile twice.
            rows.setdefault(selection(row), row)
    return list(rows.values())


def cached_program_filename(row, options, target):
    """Reproduce CuPy's program name, including headers used only in its key.

    CUB embeds assertion filenames in its images. A placeholder filename
    produces different bytes despite identical source and arithmetic flags.
    """
    from woof.hex.kernel_plan import _cupy_entry, _cupy_extra_sources
    metadata = row.get("compile_request") or {}
    if _adds_headers_itself():
        return _cupy_entry(dict(source=row["source"], options=options,
                                name_expressions=metadata.get("name_expressions")), target) + ".cu"
    expected = metadata.get("extra_source")
    extra = None
    if expected is not None:
        candidates = [value for value in _cupy_extra_sources()
                      if value is not None and "sha256:" + source_hash(value) == expected]
        if not candidates:
            raise ValueError("compiler recipe headers differ from the installed CuPy headers")
        extra = candidates[0]
    return _cupy_entry(dict(source=row["source"], options=options,
                            name_expressions=metadata.get("name_expressions")), target, extra) + ".cu"


def compile_entry(row, arch):
    """Use CuPy's exact RawModule NVRTC route with an explicit Blackwell SM.

    CuPy chooses a cubin for both certified SMs. The driver is unnecessary for
    this step. --ftz and execution-space options match _compile_with_cache_cuda.
    """
    from cupy.cuda import compiler
    from cupy_backends.cuda.libs import nvrtc
    from .compile_contract import NvrtcCompileCapture
    target = arch.removeprefix("sm_")
    if compiler._use_ptx or int(target) not in nvrtc.getSupportedArchs():
        raise ValueError(f"{arch}: compiler cannot reproduce the default cubin route")
    options = tuple(local_options(row["options"]))
    raw = row.get("compiler_route") == "raw-nvrtc"
    if row.get("compiler_route") not in ("direct-nvrtc", "raw-nvrtc"):
        options += ("-ftz=true",)
    if not raw and compiler._get_bool_env_variable("CUPY_CUDA_COMPILE_WITH_DEBUG", False):
        options += ("--device-debug", "--generate-line-info")
    request = row.get("compile_request") or {}
    if request and row.get("compiler_route") not in ("direct-nvrtc", "raw-nvrtc") and _adds_headers_itself():
        from .cupy_compat import final_options
        options = final_options(options, bundled=request.get("use_bundled_headers") or None,
                                toolkit=request.get("use_toolkit_headers") or None)
    # CuPy's target selector is decorated with per-device memoization. The
    # decorator queries a GPU even for an explicit target. Supply the explicit
    # admitted target during this CPU-only build, keeping the actual compiler
    # entry and all option processing intact. Never install this in a forecast.
    selector = compiler._get_arch_for_options_for_nvrtc
    def explicit(selected=None):
        if str(selected) != target:
            raise ValueError("AOT compiler changed the explicitly requested SM")
        return "-arch=" + arch, "cubin"
    raw_evidence = None
    with NvrtcCompileCapture() as capture, preserve_final_options():
        compiler._get_arch_for_options_for_nvrtc = explicit
        try:
            # The direct route keeps the unit's own file name, as woof passes it.
            filename = (row.get("compile_request") or {}).get("filename") or "hex-aot.cu"
            if row.get("compile_request") and row.get("compiler_route") not in ("direct-nvrtc", "raw-nvrtc"):
                filename = cached_program_filename(row, options, target)
            if raw:
                program = nvrtc.createProgram(row["source"], filename, (), ())
                try:
                    raw_options = options + ("--gpu-architecture=" + arch,)
                    nvrtc.compileProgram(program, raw_options)
                    blob, mapping = nvrtc.getCUBIN(program), None
                    from .compile_contract import NvrtcObservation, _object_record
                    flags = tuple(option for option in raw_options if not str(option).startswith("-I"))
                    raw_evidence = {
                        "status": "resolved", "method": "raw nvrtc.compileProgram with explicit options",
                        "observations": [NvrtcObservation(row["source_sha256"], flags, len(raw_options) - len(flags),
                                                           _object_record(blob)).as_dict()]}
                except Exception as error:
                    raise RuntimeError(nvrtc.getProgramLog(program)) from error
                finally:
                    nvrtc.destroyProgram(program)
            else:
                blob, mapping = compiler._compile_using_nvrtc_no_warning(
                    row["source"], options, target, filename,
                    name_expressions=row.get("compile_request", {}).get("name_expressions"),
                    **({"cache_in_memory": True} if row.get("compile_request", {}).get("cache_in_memory") else {}))
        finally:
            compiler._get_arch_for_options_for_nvrtc = selector
    if not isinstance(blob, bytes) or blob[:4] != b"\x7fELF":
        raise ValueError(f"{row['module_key']} {arch}: expected cubin, received non-ELF compiler output")
    shipped = {key: value for key, value in row.items() if key != "source"}
    return {**shipped, "arch": arch, "cubin_sha256": hashlib.sha256(blob).hexdigest(),
            # Cubins are mostly zero padding and relocation tables: LZMA
            # stores the four architectures' images in about a twentieth.
            "cubin_xz_base64": base64.b64encode(
                lzma.compress(blob, preset=9 | lzma.PRESET_EXTREME)).decode("ascii"),
            "name_mapping": mapping,
            "effective_compile": raw_evidence or capture.evidence(row["source_sha256"])}


def _compile_job(job):
    import sys
    import time
    started = time.perf_counter()
    result = compile_entry(*job)
    print(json.dumps({"module_key": job[0]["module_key"], "arch": job[1],
                      "compile_seconds": time.perf_counter() - started}),
          file=sys.stderr, flush=True)
    return result


def _memory_room():
    """Bytes this process may still allocate: MemAvailable, bounded by every enclosing cgroup memory limit."""
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if value.split():
            info[key] = int(value.split()[0]) * 1024
    room = info.get("MemAvailable", 0)
    try:
        relative = Path("/proc/self/cgroup").read_text().splitlines()[0].split("::", 1)[1]
        top = Path("/sys/fs/cgroup")
        directory = top / relative.lstrip("/")
        while True:
            limit_file = directory / "memory.max"
            limit = limit_file.read_text().strip() if limit_file.is_file() else "max"
            if limit != "max":
                stat = dict(line.split() for line in (directory / "memory.stat").read_text().splitlines())
                used = int((directory / "memory.current").read_text()) - int(stat.get("inactive_file", 0))
                room = min(room, int(limit) - used)
            if directory == top or top not in directory.parents:
                break
            directory = directory.parent
    except (OSError, ValueError, IndexError):
        pass
    return room


def _rss(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _prior_bytes(row):
    """Peak compiler memory assumed for a module before one of its images is measured.

    Most images take 0.5-1.5 GiB; a few physics units (MYNN, MYNN-EDMF) take tens of GiB.  THE
    BREAKAGE THIS BALANCES (verification host, 2026-11-02 and 2026-11-06): a pool that started several of
    the heavy units at once was OOM-killed, and a 48 GiB prior for every large source let one
    compile run at a time on a 24-core machine.  The prior is modest; the live room (running
    jobs' measured RSS), at most six unmeasured large units at once (WOOF_HEX_AOT_LARGE_AT_ONCE),
    and an OOM requeue with the measured peak do the rest."""
    size = len(row["source"])
    if size >= 300_000:
        return 6 << 30
    if size >= 100_000:
        return 3 << 30
    return 2 << 30


class _Ledger:
    """Expected growth of compile jobs started by other builders on this machine.

    Two schedulers (two NVRTC families built at once) each read the same free memory; without
    sharing what they have just started, both admit a heavy compile into the same room.  Each
    builder writes its running jobs' expected peaks to ``<directory>/<pid>.json`` under a lock."""

    def __init__(self, directory):
        self.directory = Path(directory) if directory else None
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        if self.directory:
            import fcntl
            self._lock = open(self.directory / ".lock", "w")
            fcntl.flock(self._lock, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        if self.directory:
            self._lock.close()

    def forget(self):
        """In a forked compile: drop the inherited lock descriptor, so the lock ends with the parent's."""
        if self.directory:
            self._lock.close()

    def others(self):
        """(expected growth in bytes, number of compiles) of the other builders' running jobs."""
        import os
        if not self.directory:
            return 0, 0
        total = count = 0
        for path in self.directory.glob("*.json"):
            if path.stem == str(os.getpid()):
                continue
            try:
                os.kill(int(path.stem), 0)
                running = json.loads(path.read_text())
            except (ValueError, OSError):
                continue
            alive = {pid: estimate for pid, estimate in running.items() if Path(f"/proc/{pid}").exists()}
            total += sum(max(0, estimate - _rss(int(pid))) for pid, estimate in alive.items())
            count += len(alive)
        return total, count

    def publish(self, running):
        import os
        if self.directory:
            path = self.directory / f"{os.getpid()}.json"
            if running:
                path.write_text(json.dumps({str(pid): estimate for pid, (_, estimate, _) in running.items()}))
            else:
                path.unlink(missing_ok=True)


def _job_digest(identity, row, arch):
    return hashlib.sha256(json.dumps([identity, list(selection(row)), row["source_sha256"], arch],
                                     sort_keys=True, default=list).encode("utf-8")).hexdigest()


def _compile_jobs(jobs, *, workers, identity, job_dir, reserve_bytes):
    """Compile ``(row, arch)`` jobs, one forked process per image, admitted by measured memory.

    Each finished image is kept in ``job_dir``, so an interrupted or OOM-killed build resumes where
    it stopped, and every job logs its compile seconds and peak RSS.  A job starts only when the
    room left after the running jobs' expected growth covers its expected peak plus
    ``reserve_bytes``.  A module's expected peak is its largest measured image once one has
    finished; light jobs fill the remaining cores."""
    import os
    import signal
    import sys
    import time
    import traceback
    from .aot import Pack
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    targets = [job_dir / (_job_digest(identity, row, arch) + ".json") for row, arch in jobs]
    results = {}
    for index, target in enumerate(targets):
        if not target.is_file():
            continue
        try:
            kept = json.loads(target.read_text())
        except ValueError:
            continue
        row, arch = jobs[index]
        if (kept.get("arch") == arch and kept.get("module_key") == row["module_key"]
                and kept.get("source_sha256") == row["source_sha256"] and Pack.image(kept) is not None):
            results[index] = kept
    print(json.dumps({"jobs": len(jobs), "resumed": len(results), "workers": workers,
                      "reserve_gib": round(reserve_bytes / 2**30, 1)}), file=sys.stderr, flush=True)
    # Largest first by default.  A helper machine compiling into a synchronised copy of ``job_dir``
    # takes the other end (WOOF_HEX_AOT_ORDER=small-first) and leaves images over its memory
    # (WOOF_HEX_AOT_MAX_JOB_GIB) to this one; each builder absorbs images the other finished.
    small_first = os.environ.get("WOOF_HEX_AOT_ORDER") == "small-first"
    ceiling = float(os.environ.get("WOOF_HEX_AOT_MAX_JOB_GIB") or "inf") * 2**30
    pending = sorted((i for i in range(len(jobs)) if i not in results),
                     key=lambda i: ((1 if small_first else -1) * len(jobs[i][0]["source"]), i))

    def absorbed(index):
        target = targets[index]
        if not target.is_file():
            return False
        try:
            kept = json.loads(target.read_text())
        except ValueError:
            return False
        row, arch = jobs[index]
        if (kept.get("arch") == arch and kept.get("module_key") == row["module_key"]
                and kept.get("source_sha256") == row["source_sha256"] and Pack.image(kept) is not None):
            results[index] = kept
            return True
        return False
    learned, attempts, running = {}, {}, {}
    light = 4 << 30
    # Unmeasured large units admitted together (each assumed at its prior until its first image is measured).
    large_at_once = int(os.environ.get("WOOF_HEX_AOT_LARGE_AT_ONCE") or 6)
    ledger = _Ledger(os.environ.get("WOOF_HEX_AOT_LEDGER"))
    while pending or running:
        for pid in list(running):
            # Only the compiles started here: any other child of this process is its starter's to wait for.
            ended, status, usage = os.wait4(pid, os.WNOHANG)
            if ended == 0:
                continue
            index, estimate, started = running.pop(pid)
            row, arch = jobs[index]
            module = selection(row)
            peak = usage.ru_maxrss * 1024
            ok = os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
            print(json.dumps({"module_key": row["module_key"], "arch": arch, "ok": ok,
                              "compile_seconds": round(time.perf_counter() - started, 2),
                              "peak_rss_gib": round(peak / 2**30, 2),
                              "signal": os.WTERMSIG(status) if os.WIFSIGNALED(status) else None}),
                  file=sys.stderr, flush=True)
            if ok:
                learned[module] = max(learned.get(module, 0), peak)
                results[index] = json.loads(targets[index].read_text())
                continue
            attempts[index] = attempts.get(index, 0) + 1
            error = targets[index].with_suffix(".err")
            if os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL and attempts[index] < 4:
                # The OOM killer: requeue with a larger expected peak, so it waits for room.
                learned[module] = max(learned.get(module, 0), int(estimate * 1.5), peak)
                pending.insert(0, index)
                continue
            for other in running:
                os.kill(other, signal.SIGTERM)
            raise RuntimeError(f"{row['module_key']} {arch}: compile failed: "
                               + (error.read_text()[-4000:] if error.is_file() else f"status {status}"))
        ledger.__enter__()
        room = _memory_room()
        other_bytes, other_jobs = ledger.others()
        committed = other_bytes + sum(max(0, estimate - _rss(pid)) for pid, (_, estimate, _) in running.items())
        blocked_heavy = False
        for index in list(pending):
            # ``workers`` bounds every builder sharing the ledger together: one compile per core.
            if len(running) + other_jobs >= workers:
                break
            row, arch = jobs[index]
            module = selection(row)
            if absorbed(index):
                pending.remove(index)
                continue
            large = len(row["source"]) >= 300_000 and module not in learned
            if large and sum(1 for i, _, _ in running.values() if len(jobs[i][0]["source"]) >= 300_000
                             and selection(jobs[i][0]) not in learned) >= large_at_once:
                continue
            estimate = int(learned[module] * 1.15) + (1 << 29) if module in learned else _prior_bytes(row)
            if estimate > ceiling:
                continue
            # A heavy job waiting for room holds back later heavy jobs, never light ones.
            if (running or other_jobs) and ((blocked_heavy and estimate > light)
                            or room - committed - estimate < reserve_bytes):
                blocked_heavy = blocked_heavy or estimate > light
                continue
            pending.remove(index)
            target = targets[index]
            started = time.perf_counter()
            pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    ledger.forget()
                    result = compile_entry(row, arch)
                    partial = target.with_suffix(".partial")
                    partial.write_text(json.dumps(result, sort_keys=True))
                    os.replace(partial, target)
                    code = 0
                except BaseException:
                    try:
                        target.with_suffix(".err").write_text(traceback.format_exc())
                    except OSError:
                        pass
                finally:
                    os._exit(code)
            running[pid] = (index, estimate, started)
            committed += estimate
            ledger.publish(running)
        ledger.publish(running)
        ledger.__exit__()
        time.sleep(0.5)
    ledger.publish({})
    return [results[i] for i in range(len(jobs))]


def without_include_paths(row):
    """A pack row whose compile evidence names no folder of the machine that built it.

    THE BREAKAGE THIS PREVENTS (0.6.2's check): the raw-route rows recorded every ``-I`` option with the builder's
    own folders in ``effective_compile`` (``-I/home/<builder>/.../site-packages/cupy/_core/include``), so the
    published packs, and every run receipt that copies a row's evidence, named the build machine's home folder.
    Evidence keeps the flags without the include folders and counts them, as the NVRTC capture does
    (``compile_contract._observation``); rows reused from an earlier pack are rewritten the same way.
    """
    evidence = row.get("effective_compile")
    observations = evidence.get("observations") if isinstance(evidence, dict) else None
    if not isinstance(observations, list) or not any(
            isinstance(o, dict) and any(str(f).startswith("-I") for f in o.get("effective_flags") or ())
            for o in observations):
        return row
    cleaned = []
    for observation in observations:
        if isinstance(observation, dict) and isinstance(observation.get("effective_flags"), list):
            flags = [f for f in observation["effective_flags"] if not str(f).startswith("-I")]
            observation = {**observation, "effective_flags": flags,
                           "include_path_count": int(observation.get("include_path_count") or 0)
                           + len(observation["effective_flags"]) - len(flags)}
        cleaned.append(observation)
    return {**row, "effective_compile": {**evidence, "observations": cleaned}}


def build(output, *, entries=None, architectures=ARCHITECTURES, base_pack=None, workers=None,
          prune=False, job_dir=None, reserve_bytes=8 << 30):
    """Build requested images, optionally extending a verified shared pack.

    Existing selections are reused only with the exact compiler, source,
    options and compile request. Unrelated images remain in the shared pack,
    unless ``prune`` keeps only the base images this inventory selects, so a
    release pack holds exactly its kernel sources.  ``job_dir`` compiles through
    the memory-admitted, resumable scheduler (:func:`_compile_jobs`).
    """
    from .aot import Pack
    from woof.hex.kernel_pack import write
    architectures = tuple(architectures)
    if architectures != ARCHITECTURES and not (len(architectures) == 1 and architectures[0] in OLDER_ARCHITECTURES):
        raise ValueError(f"the shipped pack covers exactly {', '.join(ARCHITECTURES)}, and a file for older cards one "
                         f"of {', '.join(OLDER_ARCHITECTURES)}")
    if workers is not None and workers < 1:
        raise ValueError("workers must be positive")
    identity = compiler_identity()
    if entries is None and architectures != ARCHITECTURES:
        # A file for older cards holds what a default (fast) run asks for. The proof mode's few largest units take over
        # 40 GB and half an hour each for these families; a strict run there compiles, as it does without a file.
        entries = inventory(numerics="fast", compiler_family=identity["nvrtc"][0], compiler=identity)
    rows = list(pack_inventory(compiler_family=identity["nvrtc"][0], compiler=identity) if entries is None else entries)
    retained = []
    selected = None
    if base_pack is not None:
        selected = Pack(base_pack, identity=identity)
        if selected.reason:
            raise ValueError(f"base pack cannot be reused: {selected.reason}")
        retained = list(selected.rows)
    # One NVRTC compile per (module, architecture), across worker processes: the
    # explicit-target hook in compile_entry is process-global, so each worker
    # is a process running one compile at a time.
    import concurrent.futures
    import multiprocessing
    import os
    jobs = []
    reused = []
    queued = set()
    for row in rows:
        if selection(row) in queued:
            continue
        queued.add(selection(row))
        for arch in architectures:
            existing = None
            if selected is not None:
                existing, _ = selected.select(row["module_key"], row["source"],
                                              row["options"], arch,
                                              metadata=row.get("compile_request"))
            if existing is None:
                jobs.append((row, arch))
            else:
                reused.append(existing)
    if reused:
        # Every reused image's bytes are verified (LZMA and SHA-256 release the GIL), on all cores.
        with concurrent.futures.ThreadPoolExecutor(max(1, os.cpu_count() or 1)) as verifier:
            for existing, blob in zip(reused, verifier.map(selected.image, reused)):
                if blob is None:
                    raise ValueError(f"base pack has a corrupt image: {existing['module_key']} {existing['arch']}")
    if prune:
        kept = {id(row) for row in reused}
        retained = [row for row in retained if id(row) in kept]
    compiled = []
    if jobs and job_dir is not None:
        compiled = _compile_jobs(jobs, workers=workers or max(1, os.cpu_count() or 1), identity=identity,
                                 job_dir=job_dir, reserve_bytes=reserve_bytes)
    elif jobs:
        context = multiprocessing.get_context("fork")
        count = min(len(jobs), workers or max(1, os.cpu_count() or 1))
        with concurrent.futures.ProcessPoolExecutor(count, mp_context=context) as pool:
            compiled = list(pool.map(_compile_job, jobs, chunksize=1))
    from woof.certify.compile_platform import nvrtc_banner, nvrtc_build, nvrtc_build_id
    from .compile_contract import build_id_accepted
    banner = nvrtc_banner()
    if nvrtc_build(banner) == "unavailable" or not build_id_accepted(nvrtc_build_id(banner)):
        raise ValueError("NVRTC build banner could not be measured for the wheel")
    compiled = [{**row, "nvrtc_banner": banner} for row in compiled]
    write(output, identity, [without_include_paths(row) for row in (*retained, *compiled)])
    return {"modules": len(rows), "entries": len(retained) + len(compiled),
            "compiled": len(compiled), "reused": len(reused), "retained": len(retained),
            "architectures": list(architectures)}
