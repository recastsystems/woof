"""Build the shared source-bound kernel pack from real engine compiler requests.

Set ``WOOF_AOT_RECORD=recipes.json`` for a real forecast or warm-kernels
worker under each compiler family and numerics mode. Build in that family's
pinned environment, then stage kernel-pack-cuda12.json beside cuda13.
This module uses CPU compiler processes only, never a CUDA context.
"""
from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import lzma
import multiprocessing
import time

from woof.kernel_aot import (ARCHITECTURES, Pack, compiler_identity, local_options,
                              portable_options, recipe, source_hash)
from woof.kernel_pack import binding, holds_image, read, write

_HEADER_SNAPSHOTS = {}


def cached_program_filename(row, options, target):
    """Reproduce CuPy's program name, including headers used only in its key.

    CUB embeds assertion filenames in its images. A placeholder filename
    produces different bytes despite identical source and arithmetic flags.
    """
    from woof.kernel_plan import _cupy_entry, _cupy_extra_sources
    metadata = row.get("compile_request") or {}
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
    from cupy.cuda import compiler
    from woof.certify.compile_platform import nvrtc_banner
    from woof.kernel_compile_worker import compile_request

    target = str(arch).removeprefix("sm_")
    options = tuple(local_options(row["options"]))
    cached = row.get("compiler_route") not in ("direct-nvrtc", "raw-nvrtc")
    if cached:
        options += ("-ftz=true",)
    if (row.get("compiler_route") != "raw-nvrtc"
            and compiler._get_bool_env_variable("CUPY_CUDA_COMPILE_WITH_DEBUG", False)):
        options += ("--device-debug", "--generate-line-info")
    metadata = row.get("compile_request") or {}
    filename = metadata.get("filename", "kern.cu")
    if cached:
        # CuPy's memoized selector queries the current device even with an
        # explicit arch. The pack builder must also name its program without
        # creating a context, before entering compile_request's own selector.
        selector = compiler._get_arch_for_options_for_nvrtc
        def explicit(selected=None):
            if str(selected) != target:
                raise ValueError("AOT filename target changed")
            return "-arch=sm_" + target, "cubin"
        compiler._get_arch_for_options_for_nvrtc = explicit
        # A unit marked to keep subnormals (woof.cuda_subnormals) is named as
        # the hooked run-time route names it: CuPy's key preprocesses an empty
        # program with the same options, which NVRTC 12 refuses unhooked
        # ("--ftz (-ftz) defined more than once").
        from woof.cuda_subnormals import install, retained
        install(compiler)
        try:
            with retained(row["source"]):
                filename = cached_program_filename(row, options, target)
        finally:
            compiler._get_arch_for_options_for_nvrtc = selector
    # The final options NVRTC gets at run time: a marked unit has CuPy's appended
    # -ftz=true replaced there, as the compile plan's workers do; without it no
    # image of the regional adjoint's diff6/Smagorinsky units could be built.
    from woof.kernel_plan import _retain_subnormals
    options = _retain_subnormals(row["source"], options)
    arguments = dict(source=row["source"], options=options, arch=target, filename=filename,
                     name_expressions=metadata.get("name_expressions"),
                     cache_in_memory=False, method=None)
    (blob, mapping), timing = compile_request(arguments, target, compiler_identity())
    if not isinstance(blob, bytes) or blob[:4] != b"\x7fELF":
        raise ValueError("AOT worker did not produce an ELF cubin")
    shipped = {key: value for key, value in row.items() if key != "source"}
    from woof.kernel_dependencies import include_roots, include_tree_dependencies
    if include_roots(options):
        # What this compile can open (the source and the headers it may name),
        # so the image also applies beside unnamed CUDA library headers.
        shipped["include_trees"] = include_tree_dependencies(options, _HEADER_SNAPSHOTS,
                                                             source=row["source"])
    return {**shipped, "arch": arch, "cubin_sha256": hashlib.sha256(blob).hexdigest(),
            "cubin_xz_base64": base64.b64encode(lzma.compress(blob)).decode("ascii"),
            "name_mapping": mapping, "nvrtc_banner": nvrtc_banner(),
            # The diagnostic copy of the final options names the site-packages
            # root by token, as the image inputs do: written raw, it shipped the
            # build venv's absolute path (a home directory) inside the wheel.
            "effective_compile": {"options": portable_options(options), "filename": filename},
            "compile_seconds": timing["seconds"]}


def _compile_job(job):
    return compile_entry(*job)


def _request_identity(row):
    """A request on one architecture, the same whatever order its compile metadata's keys come in.

    A base pack's rows are read back from JSON written with sorted keys, while a fresh recipe's metadata keeps the order it
    was built in, so str() of the two never matched: a request recompiled because its headers changed (the regional
    adjoint's ysu, noah and sfclay column units after item 30, 3.0.16) kept its stale base row beside the new one, the
    loader took the first, refused it on its header tree, and the run compiled the unit."""
    return (row["module_key"], tuple(row["options"]), row["arch"], json.dumps(row.get("compile_request"), sort_keys=True))


def build(output, recipes, *, architectures=ARCHITECTURES, workers=None, base_pack=None):
    identity = compiler_identity()
    rows = {}
    for catalog in recipes:
        # Recipes are compiler-bound: include layouts from CUDA 13 cannot
        # silently stand in for CUDA 12. Record both families separately.
        for entry in read(catalog, identity):
            row = recipe(entry)
            key = (row["module_key"], tuple(row["options"]),
                   str(row.get("compile_request")))
            rows.setdefault(key, row)
    if not rows:
        raise ValueError("the compiler recipe inventory is empty")
    selected = Pack(base_pack, identity=identity) if base_pack else None
    if selected is not None and selected.reason:
        raise ValueError(f"base pack cannot be reused: {selected.reason}")
    retained = [] if selected is None else list(selected.rows)
    jobs = []
    reused = 0
    for row in rows.values():
        for arch in architectures:
            existing = None
            if selected is not None:
                # As the run asks: the recipe's options are portable (@SITE@), and a header tree is read
                # under the local roots.  With the portable spelling every request with include roots
                # missed its base image and compiled again beside it (3.0.8: 264 duplicate rows).
                existing, _ = selected.select(row["module_key"], row["source"], local_options(row["options"]),
                                              arch, metadata=row.get("compile_request"))
            if existing is None:
                jobs.append((row, arch))
            else:
                # A row naming a shipped pack's image (SHARED_IMAGE) is checked where that pack is loaded beside it.
                if holds_image(existing) and selected.image(existing) is None:
                    raise ValueError("base pack image failed its digest")
                reused += 1
    from woof.ingest.preparation_workers import cpu_budget

    # Affinity capped by the cgroup CPU quota (U-E5: nproc 256, quota 61.44).
    cores = cpu_budget()["available_cpus"]
    count = min(len(jobs), workers or max(1, cores))
    if workers is not None and workers < 1:
        raise ValueError("workers must be positive")
    compiled = []
    started = time.perf_counter()
    if jobs:
        with concurrent.futures.ProcessPoolExecutor(
                count, mp_context=multiprocessing.get_context("spawn")) as pool:
            compiled = list(pool.map(_compile_job, jobs, chunksize=1))
    # A request compiled here replaces any base row of the same request (its image no longer selects).
    fresh = {_request_identity(row) for row in compiled}
    retained = [row for row in retained if _request_identity(row) not in fresh]
    # Bound to the NVRTC build, not the CuPy release (woof.kernel_pack.binding): one file holds the rows of both.
    write(output, binding(identity), [*retained, *compiled])
    return {"modules": len(rows), "entries": len(retained) + len(compiled),
            "compiled": len(compiled), "reused": reused, "architectures": list(architectures),
            "workers": count, "wall_seconds": time.perf_counter() - started}
