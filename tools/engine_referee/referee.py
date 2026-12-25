"""Engine referee leg: build the native oracles the engine's parity tests read, from pinned public sources, on the
gate host, then run those tests with their inputs set, so they run instead of skipping.

    python tools/engine_referee/referee.py build OUT [--rows ID,ID]
    python tools/engine_referee/referee.py run OUT --python VENV/bin/python [--rows ID,ID]
    python tools/engine_referee/referee.py summary OUT

The families are rows of rows.json next to this file. A row with status "wired" has build steps and runs; every other
row says what input it still needs and is listed, never run. build fetches each source once into OUT/src (its sha256
checked before it is unpacked), runs the row's steps with their logs in OUT/logs, and writes OUT/env.sh. run sources
the row's variables and runs each test file in its own pytest with JUnit in OUT/junit. summary prints totals, skip
reasons and failures, and exits 1 if a wired row has a failure or a skip: a skip in this leg means the input did not
reach the test.

run tests this tree (its own packages first on PYTHONPATH) with the venv's dependencies, so the venv holds the
engine's requirements and the tree is a whole checkout. Needs gfortran, gcc, python3, curl and tar on the host; the
CUDA tests need a card and cupy in the venv.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = HERE.parent.parent


def table(path: Path = HERE / "rows.json") -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def chosen(rows: list[dict], ids: str | None) -> list[dict]:
    if not ids:
        return rows
    want = [i.strip() for i in ids.split(",") if i.strip()]
    known = {r["id"] for r in rows}
    unknown = [i for i in want if i not in known]
    if unknown:
        raise SystemExit(f"no such row: {', '.join(unknown)} (rows: {', '.join(sorted(known))})")
    return [r for r in rows if r["id"] in want]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _inside(member: tarfile.TarInfo, dest: str) -> tarfile.TarInfo | None:
    """tarfile's data filter, except that a link pointing outside the tree is left out instead of stopping the
    unpack (WRF's archive carries var/run/crtm_coeffs, a link to an absolute path on its authors' machine)."""
    try:
        return tarfile.data_filter(member, dest)
    except (tarfile.AbsoluteLinkError, tarfile.LinkOutsideDestinationError):
        return None


def fetch_source(name: str, spec: dict, out: Path) -> Path:
    """The unpacked source, fetched and checked against its pin on first use."""
    dest = out / "src" / name
    if (dest / ".pinned").is_file():
        return dest
    archive = out / "src" / f"{name}.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.is_file() or sha256(archive) != spec["sha256"]:
        subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-delay", "10", "-o", str(archive), spec["url"]],
                       check=True)
    got = sha256(archive)
    if got != spec["sha256"]:
        raise SystemExit(f"{name}: {spec['url']} gave sha256 {got}, pinned {spec['sha256']}")
    if dest.exists():
        shutil.rmtree(dest)
    tmp = out / "src" / f".{name}.unpack"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    with tarfile.open(archive) as tf:
        tf.extractall(tmp, filter=_inside)
    (tmp / spec["top"]).rename(dest)
    shutil.rmtree(tmp)
    (dest / ".pinned").write_text(spec["sha256"] + "\n")
    return dest


def fill(text: str, out: Path, sources: dict[str, Path]) -> str:
    text = text.replace("{out}", str(out)).replace("{tools}", str(TREE / "tools")).replace("{tree}", str(TREE))
    return re.sub(r"\{src:([\w.-]+)\}", lambda m: str(sources[m.group(1)]), text)


def build(out: Path, rows: list[dict], spec: dict) -> int:
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    built, bad = [], []
    for row in rows:
        if row["status"] != "wired":
            print(f"{row['id']:16s} not built: {row['needs']}")
            continue
        names = sorted(set(re.findall(r"\{src:([\w.-]+)\}", " ".join(row["build"]))))
        sources = {n: fetch_source(n, spec["sources"][n], out) for n in names}
        log = out / "logs" / f"{row['id']}-build.log"
        mark = out / row["id"] / "BUILT"
        mark.unlink(missing_ok=True)
        ok = True
        with open(log, "w") as fh:
            for step in row["build"]:
                cmd = fill(step, out, sources)
                fh.write(f"$ {cmd}\n")
                fh.flush()
                rc = subprocess.run(cmd, shell=True, cwd=TREE, stdout=fh, stderr=subprocess.STDOUT).returncode
                if rc:
                    fh.write(f"step ended rc={rc}\n")
                    ok = False
                    break
        if ok:
            mark.parent.mkdir(parents=True, exist_ok=True)
            mark.write_text(json.dumps({k: fill(v, out, sources) for k, v in row["env"].items()}) + "\n")
            built.append(row["id"])
            print(f"{row['id']:16s} built")
        else:
            bad.append(row["id"])
            print(f"{row['id']:16s} BUILD FAILED, see {log}")
    lines = ["# written by tools/engine_referee/referee.py build"]
    for row in spec["rows"]:
        mark = out / row["id"] / "BUILT"
        if mark.is_file():
            lines += [f"export {k}={v}" for k, v in json.loads(mark.read_text()).items()]
    (out / "env.sh").write_text("\n".join(lines) + "\n")
    return 1 if bad else 0


def run(out: Path, rows: list[dict], python: str) -> int:
    (out / "junit").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    for row in rows:
        mark = out / row["id"] / "BUILT"
        if row["status"] != "wired":
            continue
        if not mark.is_file():
            print(f"{row['id']:16s} not built in {out}; run build first")
            continue
        # the tree's own packages ahead of any installed copy: the suite refuses to test one checkout while
        # importing another (tests/conftest.py)
        env = dict(os.environ, **json.loads(mark.read_text()))
        env["PYTHONPATH"] = os.pathsep.join(p for p in (str(TREE), os.environ.get("PYTHONPATH", "")) if p)
        for test in row["tests"]:
            stem = Path(test).stem
            junit = out / "junit" / f"{row['id']}--{stem}.xml"
            with open(out / "logs" / f"{row['id']}--{stem}.log", "w") as fh:
                rc = subprocess.run([python, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
                                     f"--junitxml={junit}", test], cwd=TREE, env=env, stdout=fh,
                                    stderr=subprocess.STDOUT).returncode
            print(f"{row['id']:16s} {test}: pytest rc={rc}")
    return summary(out, rows)


def outcomes(out: Path) -> dict[str, dict[str, tuple[str, str]]]:
    by_row: dict[str, dict[str, tuple[str, str]]] = collections.defaultdict(dict)
    for path in sorted(glob.glob(str(out / "junit" / "*.xml"))):
        row = Path(path).stem.split("--", 1)[0]
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            by_row[row][Path(path).stem + "::<junit unreadable>"] = ("error", "unreadable junit")
            continue
        for case in root.iter("testcase"):
            state, msg = "passed", ""
            for kind in ("skipped", "failure", "error"):
                el = case.find(kind)
                if el is not None:
                    state, msg = kind, (el.get("message") or "").replace("\n", " ")
            by_row[row][f"{case.get('classname')}::{case.get('name')}"] = (state, msg)
    return by_row


def summary(out: Path, rows: list[dict]) -> int:
    got = outcomes(out)
    report = {"folder": str(out), "rows": {}, "not_built": {}}
    red = False
    for row in rows:
        if row["status"] != "wired":
            report["not_built"][row["id"]] = row["needs"]
            continue
        cases = got.get(row["id"], {})
        totals = dict(collections.Counter(s for s, _ in cases.values()))
        skips = dict(collections.Counter(m[:160] for s, m in cases.values() if s == "skipped"))
        failed = {t: m[:300] for t, (s, m) in sorted(cases.items()) if s in ("failure", "error")}
        report["rows"][row["id"]] = {"totals": totals, "skip_reasons": skips, "failed": failed}
        red = red or bool(failed) or bool(skips) or not cases
    report["verdict"] = "RED" if red else "GREEN"
    (out / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 1 if red else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=["build", "run", "summary"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--rows", help="comma-separated row ids (default: all)")
    ap.add_argument("--python", default=sys.executable, help="the venv's python for run (default: this one)")
    a = ap.parse_args(argv)
    spec = table()
    rows = chosen(spec["rows"], a.rows)
    out = a.out.resolve()
    if a.action == "build":
        return build(out, rows, spec)
    if a.action == "run":
        return run(out, rows, a.python)
    return summary(out, rows)


if __name__ == "__main__":
    sys.exit(main())
