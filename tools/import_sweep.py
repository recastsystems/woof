"""Import every module the wheel ships, and refuse an undeclared absence.

    python -m tools.import_sweep

THE BREAKAGE THIS PREVENTS
--------------------------
xc-06-01 of the 2026-09 audit measured what this repository's automated gates
actually execute.  `.github/workflows/` held one file, `publish.yml`, whose
`test` job names 17 test files by hand -- 452 of the tree's 14,711 test
functions, 3.1%.  Resolving every `woof.*` import in those 17 files reaches
51 of 525 package modules directly; the module-scope transitive closure
reaches 221 modules, 209,243 lines, 48.3% of the package.  The other half --
`woof/da/`, most of `woof/core/`, the whole verify tree -- was not IMPORTED
by anything CI ran.  A SyntaxError, a bad module-scope constant or a broken
internal import there produced a green check on the pull request.

This sweep is the cheapest complete answer to that half of the finding.  It
imports every module of the packages the wheel ships, in seconds, with no GPU,
no fixtures and no network, and it fails on anything that is not a DECLARED
optional dependency.  It checks module initialization; it does not execute every function body.

WHAT COUNTS AS A PASS
---------------------
A module that imports.  A module that raises `ModuleNotFoundError` naming one
of `OPTIONAL_MODULES` is tolerated and REPORTED BY NAME, because those are the
extras a CPU runner deliberately does not install.

Everything else fails, including `ModuleNotFoundError` for a `woof.*` or
`tilestream.*` name: that is a broken internal import, not a missing extra,
and the distinction is the reason this tool does not simply swallow
`ImportError` the way an opportunistic walk would.  Measured at a70ade37 on a
CPU box with the base dependencies installed: 524 `woof` modules and 131
`tilestream` modules walked, 0 failures, and the only absent names were
`cupy` (29 modules once the five programs below are set aside) and `netCDF4`
-- and netCDF4 is a BASE dependency, so on a runner that ran
`pip install -e .` cupy is the only legitimate absence.

A module that calls `sys.exit()` at import scope is a FAILURE, named like any
other.  It used to be the end of the sweep: the walk caught `Exception`, and
`SystemExit` is not one, so the whole gate exited with that module's status
and printed no report at all.  On a box with a visible CUDA device that is
what `python -m tools.import_sweep` did -- exit 2, no verdict -- because
`tilestream/attack_real12gb.py` refuses at import scope when the card is not
idle.  A gate a module can terminate says nothing about the modules after it.

WHY NOT `tools`
---------------
`tools/` ships, but several of its top-level modules print a report at import
(`tools/perf_survey.py` and neighbours write their tables to stdout) and some
open files beside them.  Importing them is a side effect, not a check, so the
sweep covers the two packages whose modules are libraries.

The former tilestream attack and digest programs have been retired.
`SCRIPT_MODULES` is an explicit inventory of the shipped modules that are not
libraries (today `tilestream.conftest`, which needs a checkout): the sweep
reports each exclusion and tests forbid library imports from depending on it.
"""

from __future__ import annotations

import argparse
import importlib
import pkgutil
import os
import sys
import traceback

#: Third-party names a shipped module may fail to import without failing the
#: sweep, each with the extra that provides it.  An absence NOT on this list
#: is a failure -- that is the whole point, and it is why this is a table and
#: not an `except ImportError: continue`.
OPTIONAL_MODULES: dict[str, str] = {
    # The CUDA stack.  One wheel per CUDA major and no environment marker can
    # choose between them, so a CPU runner has neither.
    "cupy": "recast-woof[gpu-cu12] / recast-woof[gpu-cu13]",
    "cupyx": "recast-woof[gpu-cu12] / recast-woof[gpu-cu13]",
    # Rendering, terrain and the agent surface: extras by declaration.
    "rasterio": "recast-woof[geog]",
    "pyproj": "recast-woof[geog]",
    "affine": "recast-woof[geog]",
    "huggingface_hub": "recast-woof[publish]",
    # (WOOF 1.1.7 round 4) gpuwm-hex 0.6.2's torch bridge (the learned correction and its trainer)
    "torch": "recast-woof[torch]",
    "h5py": "recast-woof[publish]",
    # The PyTorch front for the native adjoints (woof.ad.torch): an extra per CUDA major.
    "torch": "recast-woof[gpu-cu13,regional-torch] / recast-woof[gpu-cu12,regional-torch-cu12]",
    # (1.2.10) gpuwm-hex 0.7.12: woof.hex.torch_bridge.huggingface registers the hex model with Transformers
    # on request; nothing else imports it, and no extra of this package installs it.
    "transformers": "pip install transformers",
    # The Rust extension modules, which are built rather than pip-installed.
    "rw_odim": "cargo build --release (tools/rustwx)",
    "rw_wps": "cargo build --release (tools/rw_wps)",
}

#: Modules that are not libraries are enumerated and reported without
#: importing their bodies. tests/test_import_sweep.py exercises this contract
#: with a synthetic program, checks that every exclusion exists and has no
#: library callers, and runs the sweep over an installed layout.
SCRIPT_MODULES: dict[str, str] = {
    # The wheel carries tilestream/ whole, so it carries this conftest; it
    # loads the checkout's tests/conftest.py and raises ImportError by design
    # where there is none, which is every installed wheel.  Importing it made
    # the sweep fail on every install.
    "tilestream.conftest": "pytest's conftest for the tilestream suites; it needs the "
                           "repository checkout's tests/conftest.py",
    # (WOOF 1.1.7) gpuwm-hex 0.6.0 ships its differentiable recorder's command
    # line and its audit and observation tools inside the package, as its own
    # wheel does: the tools import their siblings by bare name and read their
    # arguments at import, so importing one is running it.
    "woof.hex.ad.record.tools.audit_cublas_geam": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.audit_library_bindings": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.audit_library_calls": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.audit_lw_global_candidates": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.audit_module_global_launches": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.catalog_v10": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.classify_d2h_checked": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.classify_r2_r3": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.correlate_v10": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.d2h_pystack_sites": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.finalize_package": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.frame_snapshot": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.gen_immutable": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.host_inventory": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.host_inventory_v2": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.make_alloc_map": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.make_frame_states": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.make_layout_source": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.make_partial_plan": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.module_initializers": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.object_graph_inventory": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_callbacks": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_callbacks_v2": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_compiler_sources": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_copy_plans": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_cupti_host": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_cupti_outer": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_deep_census": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_frames": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_host_asarray": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_launch_sites": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_layer_groups": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_module_globals": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_owner_binding": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_ruc_pointers": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_seaice_pointers": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_slotted_census": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_species_pointers": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_stack_pointers": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.observe_tempo_pointers": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.p1fix_package": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.propose_library_replacements": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.prove_cindexer_pairs": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.record_observer": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.residue_witness": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.seal_phys_stage2": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.seal_phys_stage3": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.seed_payloads": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.tools.source_signatures": "hex recorder tool: a script run from its own folder",
    # (WOOF 1.1.7 round 4) hex 0.6.2's recorder observer: it reads its arguments at import and reaches
    # observe_cupti_outer by bare name from its own folder
    "woof.hex.ad.record.tools.mdev_observer": "hex recorder tool: a script run from its own folder",
    "woof.hex.ad.record.__main__": "the hex recorder command line",
}

#: The packages the wheel ships that are libraries rather than scripts.
PACKAGES = ("woof", "tilestream")


class Failure:
    """One module that did not import, and why."""

    def __init__(self, module: str, error: BaseException) -> None:
        self.module = module
        self.error = error
        self.detail = "".join(traceback.format_exception_only(
            type(error), error)).strip()

    def __str__(self) -> str:
        return f"{self.module}: {self.detail}"


def tolerated(error: BaseException) -> str | None:
    """The extra that would supply this absence, or ``None`` if it is a fault.
    # (WOOF 1.2.0) a module that catches the absence of a declared optional module and raises its own ImportError
    # naming the extra (``raise ImportError(...) from exc``: woof.ad.torch.bridge, without PyTorch) is the same
    # absence, read from the error it chains. THE BREAKAGE: without this the sweep failed every install without the
    # torch extra on woof.ad.torch.bridge (round 1's suite), though the module says exactly which extra it needs.
    cause = error.__cause__
    if (not isinstance(error, ModuleNotFoundError) and type(error) is ImportError
            and isinstance(cause, ModuleNotFoundError) and cause.name in OPTIONAL_MODULES):
        error.name = cause.name
        return OPTIONAL_MODULES[cause.name]

    Only a `ModuleNotFoundError` naming a declared optional TOP-LEVEL module
    is tolerated.  `ImportError` is not: a module that imports and then fails
    to find a name inside it is a broken import, and a `ModuleNotFoundError`
    for a submodule of this project is a broken import wearing the same
    exception class.
    """

    name = missing_module(error)
    return OPTIONAL_MODULES.get(name) if name else None


def missing_module(error: BaseException) -> str | None:
    """The module whose absence raised ``error``, or ``None``.

    A `ModuleNotFoundError` names it.  A module that refuses with its own
    ImportError raised FROM the missing module (woof.ad.torch: "needs
    PyTorch ...") names it on its cause; that ImportError's own ``name`` is
    None.  Anything else names no absence.  :func:`tolerated` and the report
    in :func:`sweep` both read the name here: the report once read
    ``error.name`` and crashed (AttributeError on None) on every install
    without PyTorch, after the refusal had been tolerated.
    """

    if isinstance(error, ModuleNotFoundError):
        return error.name or None
    cause = error.__cause__
    if type(error) is ImportError and isinstance(cause, ModuleNotFoundError):
        return cause.name or None
    return None


#: What one module's import is allowed to do to the sweep.  `SystemExit` is
#: here because a module that calls `sys.exit()` at import scope is a module
#: that does not import, and the sweep must be able to SAY so -- before this,
#: it inherited the exit status and printed nothing.  `KeyboardInterrupt` is
#: deliberately NOT here: Ctrl-C must still stop the walk rather than be
#: recorded as one more broken module, which is why this is a named pair and
#: not `BaseException`.
CAUGHT = (Exception, SystemExit)


def _module_infos(paths, *, prefix):
    paths = list(paths)
    for info in pkgutil.iter_modules(paths, prefix=prefix):
        yield info
        if info.ispkg:
            leaf = info.name.rsplit(".", 1)[-1]
            yield from _module_infos([os.path.join(path, leaf) for path in paths],
                                     prefix=info.name + ".")


def sweep(packages=PACKAGES):
    """``(walked, absences, failures)`` over every module in ``packages``.

    ``absences`` is ``{optional module: [importer, ...]}`` and is reported,
    never hidden.  ``failures`` is a list of :class:`Failure`.  A module named
    in :data:`SCRIPT_MODULES` is walked and left unimported; :func:`main`
    names it in the report.
    """

    walked: list[str] = []
    absences: dict[str, list[str]] = {}
    failures: list[Failure] = []
    for name in packages:
        try:
            package = importlib.import_module(name)
        except CAUGHT as error:                      # the package itself
            failures.append(Failure(name, error))
            continue
        walked.append(name)
        # Enumerate without importing package __init__ files: walk_packages
        # executes them outside the protected import below, so SystemExit
        # from a nested package could otherwise terminate the whole report.
        for info in _module_infos(package.__path__, prefix=f"{name}."):
            walked.append(info.name)
            if info.name in SCRIPT_MODULES:
                continue
            try:
                importlib.import_module(info.name)
            except CAUGHT as error:
                extra = tolerated(error)
                if extra is None:
                    failures.append(Failure(info.name, error))
                else:
                    absences.setdefault(missing_module(error).split(".")[0],
                                        []).append(info.name)
    return walked, absences, failures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("packages", nargs="*", default=None,
                        help=f"packages to sweep (default: {' '.join(PACKAGES)})")
    args = parser.parse_args(argv)
    packages = tuple(args.packages) if args.packages else PACKAGES

    walked, absences, failures = sweep(packages)
    print(f"import sweep: {len(walked)} modules across {', '.join(packages)}")
    for name in sorted(absences):
        print(f"  absent, declared optional: {name} "
              f"({len(absences[name])} modules; {OPTIONAL_MODULES[name]})")
    for name in sorted(set(walked) & set(SCRIPT_MODULES)):
        print(f"  not imported, not a library module: {name} "
              f"({SCRIPT_MODULES[name]})")
    if not failures:
        print("import sweep: OK")
        return 0
    print()
    print(f"IMPORT SWEEP FAILED -- {len(failures)} module(s) the wheel ships "
          "do not import:")
    for failure in failures:
        print(f"  {failure}")
    print("An absence that belongs to an extra goes in "
          "tools/import_sweep.py::OPTIONAL_MODULES with the extra's name.  "
          "Anything else is a module this distribution ships broken.")
    return 1


if __name__ == "__main__":            # pragma: no cover
    sys.exit(main())
