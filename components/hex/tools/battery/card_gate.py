"""Run every card test, and fail when a listed one did not run.

    python tools/battery/card_gate.py --out DIR [--references FILE ...] [--jobs N] [--junit-dir DIR ...] [FILE ...]

HEX_TEST_CUDA=1 is the one switch; tests/conftest.py turns on every family's own switch from it. The files are
gpu_gates.txt's, or the ones named. Each runs in a process of its own, --jobs at a time on the cards in
CUDA_VISIBLE_DEVICES, so a crash costs one file. --references names the shell files tools/hx11_referee writes
(WORK/ref-new/referee.env): the native MPAS and RRFS programs the word-for-word comparisons read. The whole list
does not start without them (exit 2, with the command that builds them); named files do.

THE BREAKAGE THIS PREVENTS (20 Dec 2026): the card command skipped 801 NOAA physics comparisons and was green. A
skip is red here unless card_skips.txt lists its reason, with what it waits for; so is a file that wrote no result.
--junit-dir judges results already written instead of running anything.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
#: The native programs the word-for-word comparisons read: the variables each family of tools/hx11_referee exports.
NATIVE = {
    "physics": ("MPAS_NATIVE_LIBRARY", "P25_NATIVE_DIR", "MPAS_NTIEDTKE_ORACLE", "MPAS_DIAGNOSTICS_REFERENCE",
                "MPAS_KF_ORACLE", "YSU_GWDO_ORACLE", "MPAS_CONVECTIVE_REFERENCE", "MPAS_PHYSICS_REFERENCE_DIR"),
    "radiation": ("MPAS_LW_ORACLE_DIR", "MPAS_RRTMG_SW_ORACLE"),
    "transport": ("WOOF_HEX_NATIVE_TRANSPORT_FIXTURE",),
    "rrfs": ("RRFS_ACOUSTIC_ORACLE", "RRFS_TRANSPORT_ORACLE", "RRFS_DYNAMICS_ORACLE", "RRFS_DAMPING_ORACLE",
             "RRFS_DEFORMATION_ORACLE", "RRFS_CONNECTIVITY_ORACLE", "RRFS_DRIVER_RECORD_LIBRARY",
             "RRFS_PHYSICS_REFERENCE_DIR", "RRFS_ALARM_REFERENCE_DIR"),
    "misc": ("KIM_GWDO_ORACLE", "WOOF_HEX_IAU_NATIVE", "MPAS_LES_NATIVE_REPLAY", "MPAS_REGIONAL_ORACLE",
             "MPAS_UGWP_ORACLE_WORK"),
    "columns": ("MPAS_MM5_ORACLE", "MPAS_OML_ORACLE", "MPAS_DIAG_REFERENCE"),
    "dycore": ("WOOF_HEX_NATIVE_D1_FIXTURE", "HX11_DYCORE_SETS"),
}
#: These files compare with one set of recorded native columns at a time: each runs once for every set the kit built.
SETS = {
    "tests/test_dycore_subnormal_v842.py": "env-subnormal.sh",
    "tests/test_dycore_real_columns_v842.py": "env-real-*.sh",
    "tests/test_dycore_real_columns_cuda_v842.py": "env-real-*.sh",
}
TREE = HERE.parents[1]
SELECT = "gpu and not bigcard and not network"


def listed(manifest: Path) -> list[str]:
    """The test files a tier list names."""
    lines = (line.split("#", 1)[0].strip() for line in Path(manifest).read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line.endswith(".py")]


def known_skips(path: Path = HERE / "card_skips.txt") -> list[tuple[re.Pattern, str]]:
    """``pattern | what it waits for``, one a line."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            pattern, _, why = line.partition(" | ")
            if not why.strip():
                raise ValueError(f"{Path(path).name}: {line!r} does not say what the test waits for")
            rows.append((re.compile(pattern.strip()), why.strip()))
    return rows


def unlisted(reasons: dict[str, int], known: list[tuple[re.Pattern, str]] | None = None) -> dict[str, int]:
    """The skip reasons no line of card_skips.txt covers, with their counts."""
    known = known_skips() if known is None else known
    return {reason: n for reason, n in reasons.items() if not any(pattern.search(reason) for pattern, _ in known)}


def outcomes(junit: Path) -> list[tuple[str, str, str]]:
    """(test, passed|failed|skipped, message) for each case of one result file; an unreadable file is one failure."""
    try:
        root = ET.parse(junit).getroot()
    except (OSError, ET.ParseError) as error:
        return [(f"{Path(junit).stem}", "failed", f"wrote no readable result: {error}")]
    rows = []
    for case in root.iter("testcase"):
        state, message = "passed", ""
        for kind, word in (("skipped", "skipped"), ("failure", "failed"), ("error", "failed")):
            found = case.find(kind)
            if found is not None:
                state, message = word, " ".join((found.get("message") or "").split())
                if message == "collection skipped":     # a whole file: pytest gives the reason in the text alone
                    message = " ".join((found.text or "").split()).partition("Skipped: ")[2].rstrip("')\"") or message
        rows.append((f"{case.get('classname')}::{case.get('name')}", state, message))
    return rows


def verdict(results: dict[str, list[tuple[str, str, str]]], known=None) -> dict:
    """One gate's verdict from ``{file: outcomes}``: red on a failure, on a listed file with no result, and on a skip
    that card_skips.txt does not explain."""
    known = known_skips() if known is None else known
    totals, skips, failed = collections.Counter(), collections.Counter(), {}
    for rows in results.values():
        for test, state, message in rows:
            totals[state] += 1
            if state == "failed":
                failed[test] = message[:300]
            elif state == "skipped":
                skips[message] += 1
    silent = sorted(name for name, rows in results.items() if not rows)
    stray = unlisted(skips, known)
    waits = collections.Counter()
    for reason, count in skips.items():
        why = next((why for pattern, why in known if pattern.search(reason)), None)
        if why:
            waits[why] += count
    reds = [f"{len(failed)} failed"] if failed else []
    if stray:
        reds.append(f"{sum(stray.values())} listed tests did not run and card_skips.txt does not say why")
    if silent:
        reds.append(f"{len(silent)} listed files ran no card test")
    if not totals["passed"]:
        reds.append("no card test passed")
    return {"verdict": "RED" if reds else "GREEN", "reds": reds, "totals": dict(totals), "failed": failed,
            "unlisted_skips": dict(collections.Counter(stray).most_common()), "waiting": dict(waits.most_common()),
            "files_without_a_card_test": silent}


def references(files: list[Path], base: dict[str, str]) -> dict[str, str]:
    """``base`` with the exports of the reference programs' shell files."""
    if not files:
        return dict(base)
    script = "set -a; for f in \"$@\"; do . \"$f\" || exit 1; done; env -0"
    base = {"VENV": sys.prefix, **base}   # rrfs/env.sh finds the wheel's own programs there
    done = subprocess.run(["bash", "-c", script, "references", *map(str, files)], env=base, capture_output=True, check=True)
    return dict(row.split("=", 1) for row in done.stdout.decode().split("\0") if "=" in row)


def without_native_programs(env: dict[str, str]) -> str | None:
    """Why the whole gate cannot start: the native programs that are not named or not there, and how to build them."""
    lacking = {family: [f"{name} is not set" if not env.get(name) else f"{name}={env[name]} does not exist"
                        for name in names if not env.get(name) or not Path(env[name]).exists()]
               for family, names in NATIVE.items()}
    lacking = {family: rows for family, rows in lacking.items() if rows}
    if not lacking:
        return None
    lines = [f"  {family}: {', '.join(rows)}" for family, rows in lacking.items()]
    return "\n".join([
        "CARD GATE not started: the native MPAS and RRFS programs its comparisons read are missing.", *lines,
        "Build them once on this machine (gfortran, make, cargo; about an hour on 16 processors, no card):",
        "  HX11_BUILD_ONLY=1 JOBS=16 HX11_INPUTS=<hx11-referee-inputs> bash tools/hx11_referee/hx11.sh WORK VENV TREE",
        "then start the gate with --references WORK/ref-new/referee.env.",
        "To run single test files without them, name the files."])


def runs(files: list[str], env: dict[str, str]) -> list[tuple[str, str, dict[str, str]]]:
    """(label, file, environment) of each run: one a file, and one a set of recorded columns for the files in SETS.

    THE BREAKAGE THIS PREVENTS (22 Dec 2026): the kit built nine sets and no reference file named them, so 1,298
    comparisons of the dynamics with the native columns never ran in the gate."""
    rows = []
    for name in files:
        sets = sorted(Path(env["HX11_DYCORE_SETS"]).glob(SETS[name])) if name in SETS and env.get("HX11_DYCORE_SETS") else []
        rows += [(f"{name} [{one.stem.removeprefix('env-')}]", name, references([one], env)) for one in sets] or [(name, name, env)]
    return rows


def run_file(name: str, out: Path, env: dict[str, str], timeout: int, label: str = "") -> list[tuple[str, str, str]]:
    slug = re.sub(r"[^\w.-]+", "_", label or name).strip("_")
    junit, log = out / "junit" / f"{slug}.xml", out / "logs" / f"{slug}.log"
    command = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "-m", SELECT,
               f"--junitxml={junit}", name]
    with open(log, "w", encoding="utf-8") as stream:
        try:
            code = subprocess.run(command, cwd=TREE, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            code = f"no end after {timeout} s"
    if code == 5:   # pytest: nothing selected
        return []
    rows = outcomes(junit)
    if code not in (0, 1) and all(state != "failed" for _, state, _ in rows):
        rows.append((name, "failed", f"the test process ended {code}; its log is {log.name}"))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", metavar="FILE", help="test files (default: every one gpu_gates.txt lists)")
    parser.add_argument("--out", type=Path, required=True, help="folder for the results, logs and card-gate.json")
    parser.add_argument("--references", type=Path, nargs="+", default=[], metavar="FILE",
                        help="shell files that export the native reference programs (tools/hx11_referee)")
    parser.add_argument("--jobs", type=int, default=1, help="test files at a time (default 1)")
    parser.add_argument("--file-timeout", type=int, default=3600, metavar="SECONDS")
    parser.add_argument("--junit-dir", type=Path, action="append", default=[], help="judge these results; run nothing")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out.resolve()
    if args.junit_dir:
        results = {path.stem: outcomes(path) for folder in args.junit_dir for path in sorted(folder.glob("*.xml"))}
    else:
        for name in ("junit", "logs"):
            (out / name).mkdir(exist_ok=True)
        env = references([path.resolve() for path in args.references], dict(os.environ))
        # A source tree holds no compiled programs: its forecasts write with the installed wheel's stream program.
        for program in Path(sys.prefix).glob("lib/python*/site-packages/hexcore/libexec/rw_mpas_stream"):
            env.setdefault("WOOF_HEX_RW_MPAS_STREAM", str(program))
        # THE BREAKAGE THIS PREVENTS (21 Dec 2026): a release battery started without --references; 127 tests failed on
        # an unset name, about 3,400 comparisons did not run, and three hours later the gate said so in one line.
        refusal = None if args.files else without_native_programs(env)
        if refusal:
            print(refusal)
            return 2
        env["HEX_TEST_CUDA"] = "1"
        env["PYTHONPATH"] = os.pathsep.join([str(TREE / "src"), str(TREE / "tools"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        files = args.files or listed(HERE / "gpu_gates.txt")

        def one(row: tuple[str, str, dict[str, str]]) -> tuple[str, list[tuple[str, str, str]]]:
            name, file, its = row
            rows = run_file(file, out, its, args.file_timeout, name)
            count = collections.Counter(state for _, state, _ in rows)
            print(f"{name}: " + (", ".join(f"{n} {state}" for state, n in sorted(count.items())) or "no card test"), flush=True)
            return name, rows

        with ThreadPoolExecutor(max(1, args.jobs)) as pool:
            results = dict(pool.map(one, runs(files, env)))
    found = verdict(results)
    (out / "card-gate.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    print(f"\nCARD GATE {found['verdict']}: " + ", ".join(f"{n} {state}" for state, n in sorted(found["totals"].items())))
    for line in found["reds"]:
        print(f"  RED {line}")
    for test, message in list(found["failed"].items())[:20]:
        print(f"  FAILED {test}: {message[:200]}")
    for reason, count in list(found["unlisted_skips"].items())[:20]:
        print(f"  NOT RUN {count}: {reason[:200]}")
    for name in found["files_without_a_card_test"][:20]:
        print(f"  NO CARD TEST in {name}")
    for why, count in found["waiting"].items():
        print(f"  waiting {count}: {why}")
    return 0 if found["verdict"] == "GREEN" else 1


if __name__ == "__main__":
    raise SystemExit(main())
