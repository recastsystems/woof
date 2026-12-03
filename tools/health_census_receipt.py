"""The full health-field census as a sealed receipt, for the scheduled sweep.

The full sweep checks every selectable mix of schemes (733,040 selections at 3.0.8) against the 1,024-field
health ceiling. It costs hundreds of core-hours, so it is not part of the per-release gate: it runs on its own
schedule on a machine sized for it, and its result is sealed to the sources it measured. The twelve full-sweep
tests of tests/test_health_field_census.py then read the sealed result through WOOF_HEALTH_CENSUS_RECEIPT.

    python tools/health_census_receipt.py run   TREE OUT.json [--workers N]   # the sweep; progress on stderr
    python tools/health_census_receipt.py seal  TREE OUT.json                 # writes OUT.json.seal.json
    python tools/health_census_receipt.py check TREE OUT.json                 # the fixture's acceptance, standalone

run: the same steps as ``tools/health_field_census.py --json configs/real74_4dom.toml`` (install the host array
backend, experiment_census over the whole selectable matrix, sampled_around None, the same JSON), from a foreign
working directory with GPUWM_NO_LOCAL_GPU=1 and GPUWM_WRF_EXACT=0, as the test fixture sets. It takes any worker
count (the tool's own command line stops at 16) and prints 'done/total selections' after every batch.
seal: the sha256 of OUT.json and of every git-tracked file under gpuwm/, the tool and the config, keyed by path
relative to TREE, plus the commit. Any change to one of those files voids the receipt.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(tree, out, workers):
    tree = Path(tree).resolve()
    out = Path(out).resolve()
    os.environ["GPUWM_NO_LOCAL_GPU"] = "1"
    os.environ["GPUWM_WRF_EXACT"] = "0"
    os.chdir(tempfile.mkdtemp(prefix="not-the-repository-"))
    sys.path.insert(0, str(tree / "tools"))
    sys.path.insert(0, str(tree))
    import health_field_census as census_tool
    assert Path(census_tool.__file__).resolve().parent == tree / "tools", census_tool.__file__
    import woof
    assert Path(woof.__file__).resolve().parent == tree / "woof", woof.__file__
    census_tool.install_host_array_backend()
    t0 = time.time()

    def progress(done, total, part):
        print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} {done}/{total} selections "
              f"{time.time() - t0:.0f} s", file=sys.stderr, flush=True)

    census = census_tool.experiment_census(tree / "configs" / "real74_4dom.toml", workers=workers,
                                           progress=progress)
    census["sampled_around"] = None
    with open(out, "w") as stream:
        json.dump(census, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(f"done {time.time() - t0:.0f} s over_ceiling {len(census['over_ceiling'])}", file=sys.stderr)


def producers(tree):
    tree = Path(tree).resolve()
    files = subprocess.run(["git", "-C", str(tree), "ls-files", "-z", "woof"], check=True,
                           capture_output=True).stdout.decode().split("\0")
    names = sorted(f for f in files if f) + ["tools/health_field_census.py", "configs/real74_4dom.toml"]
    return {name: sha(tree / name) for name in names if (tree / name).is_file()}


def seal(tree, out):
    record = {"result_sha256": sha(out), "sources": producers(tree),
              "commit": subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], check=True,
                                       capture_output=True, text=True).stdout.strip()}
    Path(str(out) + ".seal.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(f"sealed {len(record['sources'])} sources at {record['commit']}")


def check(tree, out):
    tree = Path(tree).resolve()
    record = json.loads(Path(str(out) + ".seal.json").read_text())
    if sha(out) != record["result_sha256"]:
        raise SystemExit("the result changed after it was sealed")
    bad = [name for name, digest in record["sources"].items()
           if not (tree / name).is_file() or sha(tree / name) != digest]
    if bad:
        raise SystemExit(f"{len(bad)} sealed sources differ from {tree}, first {bad[:5]}")
    result = json.loads(Path(out).read_text())
    if result["over_ceiling"]:
        raise SystemExit(f"over the ceiling: {result['over_ceiling'][:3]}")
    print(f"OK: {len(record['sources'])} sources equal at {tree}, over_ceiling empty, "
          f"rows {len(result['rows'])}, rejected {len(result['rejected'])}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 3 or argv[0] not in ("run", "seal", "check"):
        raise SystemExit(__doc__)
    mode, tree, out = argv[:3]
    if mode == "run":
        workers = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else 12
        run(tree, out, workers)
    elif mode == "seal":
        seal(tree, out)
    else:
        check(tree, out)


if __name__ == "__main__":
    main()
