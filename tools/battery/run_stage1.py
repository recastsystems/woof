"""Run the declared release Stage 1 and public publication controls.

The public snapshot excludes private campaign inputs. Collecting directories
there therefore runs suites whose inputs are absent. The release's maintained
Stage 1 manifest defines the public CPU leg, with its existing census guards.
Linux runs that complete list with its native artifacts. Windows partitions
only the annotated native-dependent files into Linux, while retaining the
publication workflow's parsed files and these selection controls. The separate
Windows native Rust job still runs. No scientific suite list is copied into
the workflow, and no native-dependent file loses its Linux selection.

Paths are passed directly to pytest, avoiding Windows CRLF shell translation.
A missing or duplicate entry refuses before collection, naming lost coverage.

Windows refuses a command line longer than 32,767 characters (CreateProcess),
and the selected list is longer than that: the public Windows CPU job of 3.0.8
and 3.0.9 stopped with ``[WinError 206] The filename or extension is too long``
before pytest started, so it ran no test at all and reported only the launch
failure. A list whose command line would pass COMMAND_LINE_BUDGET characters is
written to a file and collected by folder: pytest gets the folders that hold
the files, and the plugin tools/battery/stage1_select.py ignores every test
module the list does not name and stops the run if a named one was not
collected. On Windows the tests named in KNOWN_WINDOWS, each with the reason it fails there, run as strict
expected failures (see stage1_select). (Handing pytest the 1,131 paths in an ``@FILE`` was tried first: on
Windows pytest 9.2 compares every file argument with every sibling through
samefile(), and each worker was still collecting after 24 minutes.)

A leg runs up to three pytest passes over disjoint parts of its selection, and its status is the worst of them:

1. the files named in BY_TEST, with ``--dist worksteal`` in place of ``--dist loadfile``: each of their tests is a
   unit of work, so one long file is spread over every worker instead of holding one worker to the end;
2. every other selected file, by file (``--dist loadfile``), as before;
3. the files named in SERIAL, in one pytest process with no xdist workers beside them. Each sizes its own
   process pool to the whole machine; on the hosted windows-2025 runner (16 GB, no memory overcommit) with
   three xdist siblings their pools ran out of memory: public ci 48102746724 on 3.0.13, numpy ArrayMemoryError
   for 496 MiB in tools/health_field_census.py and BrokenProcessPool in the composition pricing fixture, 6
   errors. The Linux leg runs four workers since 3.0.14 and takes the same pass.

Every selected file is in exactly one pass, so every test still runs; only the order and the company change.
Each pass writes its own JUnit file: ``X.xml`` for the by-file pass, ``X-by-test.xml`` and ``X-serial.xml``.
THE BREAKAGE THE SPLIT PREVENTS: public ci 48102746724 (3.0.13) cancelled the two-worker Linux cpu job at its
300-minute limit at [ 96%], and the four-worker Windows job took 262 of 300 minutes, because by-file
scheduling left the long files of the selection to a few workers at the end of the run.

``--shard K/N`` runs the K-th of N disjoint parts of the selection, each file whole and in the pass it would
have had: the files are dealt longest first onto the part with the least recorded time so far, by the seconds
in SECONDS (a file it does not name counts as the median), so N jobs together run every selected file once.
THE BREAKAGE THE SHARDS PREVENT: all 23 public ci runs from 3.0.12 (6 Dec 2026) through 3.0.19 (public ci
50659329589) cancelled the ubuntu cpu job at its 300-minute limit, late in the by-file pass with the serial
pass not started, so none reported its failures (3.0.19: the native build 38 min, the by-test pass 84, the
by-file pass past 168 at [ 99%]), and the Windows job took up to the same 300. One 4-vCPU job no longer
holds the selection, so the cpu job runs as three shards on each system.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools.battery import native_abi_preflight  # noqa: E402
from tools.battery import stage1_select  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
KNOWN_WINDOWS = "tools/battery/stage1_windows_known.txt"
SERIAL = "tools/battery/stage1_serial_files.txt"
BY_TEST = "tools/battery/stage1_by_test_files.txt"
#: Each Stage 1 file's summed test seconds on a 4-CPU Linux leg: the weights ``--shard`` deals by.
SECONDS = "tools/battery/stage1_file_seconds.json"
#: Added to every file's recorded seconds when it is dealt (its import and collection).
PER_FILE_SECONDS = 1.0
MANIFEST = "tools/battery/stage1_files.txt"
NATIVE_MANIFEST = "tools/battery/stage1_native_files.txt"
# These controls keep the public job coupled to the maintained release list.
# Recast WOOF ships none of the engine's CI workflows (its public tree carries only
# the publish workflows), so the two CI-contract files stay with the engine.
CONTRACT_FILES = (# CPU-only SASE budgeting must never import the CuPy launcher.
                  "tests/test_sase_preflight_no_cupy.py",)
#: Characters a pytest command line may take before the file list moves into an
#: argument file. Windows caps a whole command line at 32,767; this leaves room
#: for the interpreter path and the passthrough options.
COMMAND_LINE_BUDGET = 30_000


def listed_files(root: pathlib.Path = ROOT, manifest: str = MANIFEST) -> list[str]:
    manifest_path = pathlib.PurePosixPath(manifest)
    if manifest_path.is_absolute() or ".." in manifest_path.parts:
        raise ValueError("Stage 1 manifest must be inside the selected checkout: " + manifest)
    text = (root / manifest).read_text(encoding="utf-8")
    files = [line.strip() for line in text.splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    duplicates = sorted({name for name in files if files.count(name) > 1})
    if duplicates:
        raise ValueError("Stage 1 duplicates coverage entries: " + ", ".join(duplicates))
    for name in files:
        path = pathlib.PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not name.endswith(".py"):
            raise ValueError("Stage 1 names a non-repository test path: " + name)
    return files


def publication_files(root: pathlib.Path = ROOT) -> list[str]:
    if not (root / ".github/workflows/ci.yml").is_file():
        # Recast WOOF: no engine CI workflow, so no publication job to add; Stage 1 is the
        # maintained manifest and the contract file above.
        return []
    # Import only the existing workflow parser. Its replay entry point, which
    # provisions a checkout, is never called by this selection runner.
    import importlib.util
    spec = importlib.util.spec_from_file_location("stage1_publication_parser", ROOT / "tools/ci_test_replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Tag-time smoke is deliberately narrower. Keep R5 and the CI CPU lanes
    # on the full contract list, including carried-packet and native-input
    # guards that are not in stage1_files.txt.
    import yaml
    ci = yaml.safe_load((root / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    nightly = ci["jobs"]["publication_contracts"]
    script = "\n".join(step.get("run", "") for step in nightly["steps"])
    _marker, files = module.parse_test_job(script)
    return files


def native_files(root: pathlib.Path = ROOT, manifest: str = NATIVE_MANIFEST) -> dict[str, str]:
    """The explicit platform partition and each native artifact dependency."""
    path = pathlib.PurePosixPath(manifest)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("native partition must be inside the selected checkout: " + manifest)
    entries = {}
    for raw in (root / manifest).read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        filename, separator, reason = raw.partition("#")
        filename, reason = filename.strip(), reason.strip()
        path = pathlib.PurePosixPath(filename)
        if not separator or not reason:
            raise ValueError("native partition entry names no required artifact: " + filename)
        if path.is_absolute() or ".." in path.parts or not filename.endswith(".py"):
            raise ValueError("native partition names a non-repository test path: " + filename)
        if filename in entries:
            raise ValueError("native partition duplicates coverage entry: " + filename)
        entries[filename] = reason
    return entries


def serial_files(root: pathlib.Path = ROOT, manifest: str = SERIAL) -> dict[str, str]:
    """The ``file # why`` rows run after the parallel passes, alone (none when the list is absent)."""
    return _annotated(root, manifest, "serial")


def by_test_files(root: pathlib.Path = ROOT, manifest: str = BY_TEST) -> dict[str, str]:
    """The ``file # why`` rows whose tests are scheduled one by one (none when the list is absent)."""
    return _annotated(root, manifest, "by-test")


def _annotated(root: pathlib.Path, manifest: str, kind: str) -> dict[str, str]:
    path = pathlib.Path(root) / manifest
    if not path.is_file():
        return {}
    entries = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        filename, separator, reason = raw.partition("#")
        filename, reason = filename.strip(), reason.strip()
        name = pathlib.PurePosixPath(filename)
        if not separator or not reason:
            raise ValueError(f"{kind} entry names no reason: " + filename)
        if name.is_absolute() or ".." in name.parts or not filename.endswith(".py"):
            raise ValueError(f"{kind} entry names a non-repository test path: " + filename)
        if filename in entries:
            raise ValueError(f"{kind} entry duplicated: " + filename)
        entries[filename] = reason
    return entries


def serial_arguments(passthrough: list[str]) -> list[str]:
    """The passthrough options for the serial pass: no xdist workers, its own junit file."""
    out, skip = [], False
    for index, item in enumerate(passthrough):
        if skip:
            skip = False
            continue
        if item in ("-n", "--numprocesses", "--dist", "--maxprocesses"):
            skip = True
            continue
        if item.startswith(("--numprocesses=", "--dist=", "--maxprocesses=")) or (
                item.startswith("-n") and item[2:].isdigit()):
            continue
        if item.startswith("--junitxml="):
            item = "--junitxml=" + _serial_junit(item.split("=", 1)[1])
        elif index and passthrough[index - 1] == "--junitxml":
            item = _serial_junit(item)
        out.append(item)
    return out


def by_test_arguments(passthrough: list[str]) -> list[str]:
    """The passthrough options for the by-test pass: ``--dist worksteal``, its own junit file.

    Not ``--dist load``: it hands each worker a queue up front and never takes it back, and on a 24-core host one worker was
    left with most of tests/test_wrf461_compatibility.py's cases, 100 to 195 s each: that pass took 64.5 min while
    the other three workers were idle after 21 min (9 Dec 2026). worksteal lets an idle worker take queued tests.
    """
    out = []
    for index, item in enumerate(passthrough):
        previous = passthrough[index - 1] if index else None
        if previous == "--dist":
            item = "worksteal"
        elif item.startswith("--dist="):
            item = "--dist=worksteal"
        elif item.startswith("--junitxml="):
            item = "--junitxml=" + _pass_junit(item.split("=", 1)[1], "by-test")
        elif previous == "--junitxml":
            item = _pass_junit(item, "by-test")
        out.append(item)
    return out


def _serial_junit(path: str) -> str:
    return _pass_junit(path, "serial")


def _pass_junit(path: str, tag: str) -> str:
    stem, dot, suffix = path.rpartition(".")
    return f"{stem}-{tag}.{suffix}" if dot and "/" not in suffix and "\\" not in suffix else f"{path}-{tag}"


def recorded_seconds(root: pathlib.Path = ROOT, manifest: str = SECONDS) -> dict[str, float]:
    """The recorded seconds by file (none when the record is absent)."""
    path = pathlib.Path(root) / manifest
    if not path.is_file():
        return {}
    return {name: float(value) for name, value in json.loads(path.read_text(encoding="utf-8"))["seconds"].items()}


def parse_shard(text: str) -> tuple[int, int]:
    """``K/N`` as ``(K, N)``, with 1 <= K <= N."""
    part, separator, count = text.partition("/")
    if not (separator and part.isdigit() and count.isdigit() and 1 <= int(part) <= int(count)):
        raise ValueError(f"--shard takes K/N with 1 <= K <= N, not {text!r}")
    return int(part), int(count)


def shard_files(files: list[str], part: int, count: int, seconds: dict[str, float]) -> list[str]:
    """The files of part ``part`` of ``count``, in selection order.

    Longest first, each onto the part whose recorded total is least so far (ties to the lower part, then by
    name), so the parts are disjoint, cover ``files`` and come out the same on every runner.
    """
    known = sorted(seconds[name] for name in files if name in seconds)
    middle = known[len(known) // 2] if known else 1.0
    # A file costs its import and collection too, so the many files of a few hundredths of a second are
    # spread over the parts instead of falling to one.
    weight = {name: seconds.get(name, middle) + PER_FILE_SECONDS for name in files}
    loads = [0.0] * count
    owner = {}
    for name in sorted(files, key=lambda item: (-weight[item], item)):
        chosen = min(range(count), key=lambda index: (loads[index], index))
        owner[name] = chosen
        loads[chosen] += weight[name]
    return [name for name in files if owner[name] == part - 1]


def selected_files(root: pathlib.Path = ROOT, manifest: str = MANIFEST,
                   native_manifest: str = NATIVE_MANIFEST, platform: str = "linux") -> list[str]:
    stage1 = listed_files(root, manifest)
    native = native_files(root, native_manifest)
    outside = set(native) - set(stage1)
    if outside:
        raise ValueError("native partition removes files that have no maintained Linux Stage 1 coverage: "
                         + ", ".join(sorted(outside)))
    if platform not in ("linux", "windows"):
        raise ValueError("unknown Stage 1 platform: " + platform)
    selected = stage1 if platform == "linux" else [name for name in stage1 if name not in native]
    return list(dict.fromkeys([*selected, *publication_files(root), *CONTRACT_FILES]))


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = []
    if "--" in argv:
        split = argv.index("--")
        argv, passthrough = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    parser.add_argument("--manifest", default=MANIFEST, help="repository-relative release Stage 1 manifest")
    parser.add_argument("--native-manifest", default=NATIVE_MANIFEST,
                        help="annotated Stage 1 native dependency partition")
    parser.add_argument("--platform", choices=("linux", "windows"), default="linux", type=str.lower)
    parser.add_argument("--minimum", type=int, default=1)
    parser.add_argument("--shard", default="1/1", help="run the K-th of N disjoint parts: K/N")
    parser.add_argument("--skip-native-abi-check", action="store_true",
                        help="skip the Linux ELF glibc/CDLL native ABI preflight before pytest starts")
    args = parser.parse_args(argv)
    try:
        stage1 = listed_files(args.root, args.manifest)
        files = selected_files(args.root, args.manifest, args.native_manifest, args.platform)
        if len(stage1) < args.minimum:
            raise ValueError(f"Stage 1 lists {len(stage1)} files, fewer than the {args.minimum} this leg requires")
        missing = [name for name in files if not (args.root / name).is_file()]
        if missing:
            raise ValueError("Stage 1/publication coverage would run zero tests because files are missing: "
                             + ", ".join(missing))
        serial = list(serial_files(args.root))
        unselected = [name for name in serial if name not in files]
        if unselected:
            raise ValueError("the serial list names files this leg does not select: " + ", ".join(unselected))
        # A by-test row the leg does not select is a native file on Windows; a row in no Stage 1 list is a typo.
        by_test_rows = by_test_files(args.root)
        unknown = [name for name in by_test_rows if name not in stage1 and name not in files]
        if unknown:
            raise ValueError("the by-test list names files no Stage 1 list selects: " + ", ".join(unknown))
        both = sorted(set(by_test_rows) & set(serial))
        if both:
            raise ValueError("a file is on both the serial and the by-test list: " + ", ".join(both))
        by_test = [name for name in by_test_rows if name in files]
        part, count = parse_shard(args.shard)
        whole = len(files)
        if count > 1:
            seconds = recorded_seconds(args.root)
            mine = set(shard_files(files, part, count, seconds))
            files = [name for name in files if name in mine]
            serial = [name for name in serial if name in mine]
            by_test = [name for name in by_test if name in mine]
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(f"Stage 1: {len(stage1)} declared files; {whole} selected on {args.platform} "
          "with publication and CI controls", flush=True)
    if count > 1:
        print(f"Stage 1: shard {part} of {count}: {len(files)} of the {whole} selected files, dealt by {SECONDS}",
              flush=True)
    if args.platform == "linux" and sys.platform.startswith("linux"):
        skipped = ("--skip-native-abi-check" if args.skip_native_abi_check else
                   "WOOF_SKIP_NATIVE_ABI_PREFLIGHT=1" if os.environ.get("WOOF_SKIP_NATIVE_ABI_PREFLIGHT") == "1"
                   else None)
        if skipped:
            print(f"Stage 1: native ABI preflight SKIPPED by {skipped}; the natives this run loads are unchecked",
                  flush=True)
        else:
            # Zero natives found while native-dependent files are selected is the unbuilt-natives failure
            # (provision_stage1.sh, 3.0.8 candidate 034eb68f88: 365 of 382 reds), so it stops here too.
            native_selected = sorted(set(files) & set(native_files(args.root, args.native_manifest)))
            abi_report = native_abi_preflight.run_preflight(tree=args.root, check_env=True,
                                                            require_nonempty=bool(native_selected))
            if not abi_report.ok:
                print(native_abi_preflight.format_report(abi_report), file=sys.stderr, flush=True)
                return 2
            print(f"Stage 1: {native_abi_preflight.format_report(abi_report)}", flush=True)
    environment = dict(os.environ)
    plugin = []
    known = pathlib.Path(args.root) / KNOWN_WINDOWS
    if args.platform == "windows" and known.is_file():
        count = len(stage1_select.known_failures(known))
        environment[stage1_select.KNOWN_VARIABLE] = str(known.resolve())
        plugin = ["-p", stage1_select.PLUGIN]
        print(f"Stage 1: {count} tests named in {KNOWN_WINDOWS} fail on Windows for the reason given there; they run "
              "and are reported as expected failures, and one that passes fails the run", flush=True)
    if by_test:
        print(f"Stage 1: {len(by_test)} long files named in {BY_TEST} run first, scheduled test by test "
              "(--dist worksteal): " + ", ".join(by_test), flush=True)
    if serial:
        print(f"Stage 1: {len(serial)} files named in {SERIAL} run after the parallel passes with no xdist "
              "worker beside them: " + ", ".join(serial), flush=True)
    files = [name for name in files if name not in serial and name not in by_test]
    if not serial and not by_test:
        return _run(args.root, files, passthrough, plugin, environment)
    # Each pass carries only the known failures of its own files: the plugin stops a session in which a listed
    # test was not collected.
    rows = stage1_select.known_failures(known) if plugin else {}
    with tempfile.TemporaryDirectory(prefix="stage1-known-") as folder:
        def own(name, chosen):
            mine = {nodeid: reason for nodeid, reason in rows.items() if nodeid.split("::", 1)[0] in chosen}
            pass_environment = dict(environment)
            pass_environment.pop(stage1_select.KNOWN_VARIABLE, None)
            if not mine:
                return [], pass_environment
            listing = pathlib.Path(folder) / name
            listing.write_text("".join(f"{nodeid} | {reason}\n" for nodeid, reason in mine.items()),
                               encoding="utf-8")
            pass_environment[stage1_select.KNOWN_VARIABLE] = str(listing)
            return ["-p", stage1_select.PLUGIN], pass_environment

        statuses = []
        if by_test:
            by_test_plugin, by_test_environment = own("by-test.txt", set(by_test))
            statuses.append(_run(args.root, by_test, by_test_arguments(passthrough), by_test_plugin,
                                 by_test_environment))
        parallel_plugin, parallel_environment = own("parallel.txt", set(files))
        statuses.append(_run(args.root, files, passthrough, parallel_plugin, parallel_environment))
        if serial:
            serial_plugin, serial_environment = own("serial.txt", set(serial))
            command = [sys.executable, "-m", "pytest", *serial_plugin, *serial_arguments(passthrough), *serial]
            statuses.append(subprocess.call(command, cwd=args.root, env=serial_environment))
    return next((status for status in statuses if status), 0)


def _run(root: pathlib.Path, files: list[str], passthrough: list[str], plugin: list[str],
         environment: dict[str, str]) -> int:
    """One pytest process over ``files``, by argument or, past the command-line budget, by folder."""
    environment = dict(environment)
    command = [sys.executable, "-m", "pytest", *plugin, *passthrough, *files]
    if len(subprocess.list2cmdline(command)) <= COMMAND_LINE_BUDGET:
        if plugin:
            return subprocess.call(command, cwd=root, env=environment)
        return subprocess.call(command, cwd=root)
    folders = sorted({str(pathlib.PurePosixPath(name).parent) for name in files})
    with tempfile.TemporaryDirectory(prefix="stage1-files-") as folder:
        listing = pathlib.Path(folder) / "stage1-files.txt"
        listing.write_text("".join(name + "\n" for name in files), encoding="utf-8")
        print(f"Stage 1: the {len(files)} selected paths are collected from {', '.join(folders)} through {listing} "
              f"(as arguments the command line would pass {COMMAND_LINE_BUDGET:,} characters)", flush=True)
        environment.update({stage1_select.LIST_VARIABLE: str(listing),
                            stage1_select.ROOT_VARIABLE: str(pathlib.Path(root).resolve())})
        return subprocess.call([sys.executable, "-m", "pytest", "-p", stage1_select.PLUGIN, *passthrough, *folders],
                               cwd=root, env=environment)

if __name__ == "__main__":
    raise SystemExit(main())
