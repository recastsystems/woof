"""The native MPAS and RRFS programs are built once per harness, kept, and named to the release's card run."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "tools" / "hx11_referee"
sys.path[:0] = [str(KIT), str(ROOT / "tools" / "battery")]
import card_gate  # noqa: E402
from references_key import key  # noqa: E402


def test_one_set_of_reference_programs_serves_releases_whose_harness_is_the_same(tmp_path):
    for name, text in {"tools/hx11_referee/pins.json": "a", "tools/hx11_referee/run.sh": "run", "tools/netcdf_fixture.rs": "r",
                       "tests/oracle/driver.F90": "f", "tests/test_x.py": "t"}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    first = key(tmp_path, tools=["gfortran 13"])
    (tmp_path / "tests/test_x.py").write_text("another test")
    (tmp_path / "tools/hx11_referee/run.sh").write_text("another run")
    assert key(tmp_path, tools=["gfortran 13"]) == first
    assert key(tmp_path, tools=["gfortran 14"]) != first
    (tmp_path / "tools/hx11_referee/pins.json").write_text("b")
    assert key(tmp_path, tools=["gfortran 13"]) != first


@pytest.mark.skipif(shutil.which("bash") is None or os.name == "nt", reason="the kit is a bash script")
@pytest.mark.parametrize("skip,green", [("needs two cards", True), ("explicit GPU/build slot allocation required", False)])
def test_a_release_reads_the_kept_programs_and_a_comparison_that_did_not_run_is_red(tmp_path, skip, green):
    """The kit with its builders and runs replaced: the second release builds nothing, and an unnamed skip is red."""
    kit, tree, venv = tmp_path / "tools/hx11_referee", tmp_path / "tree", tmp_path / "venv"
    shutil.copytree(KIT, kit)
    shutil.copytree(ROOT / "tools/battery", tree / "tools/battery")
    (tree / "tests").mkdir()
    (tree / "tools/netcdf_fixture.rs").write_text("")
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").symlink_to(sys.executable)
    built = tmp_path / "built.txt"
    script = '#!/bin/bash\n[ "$1" = --check ] && exit 0\n'
    for path in [*kit.glob("build_*.sh"), *kit.glob("fetch_*.sh"), kit / "sources.sh"]:
        path.write_text(script + f'echo {path.name} >> {built}\nout=${{!#}}; mkdir -p "$out"; echo "export A=1" > "$out/env.sh"\n')
    (kit / "radiation_exports.py").write_text("")
    case = f'<testsuites><testsuite><testcase classname="t" name="a"/><testcase classname="t" name="b"><skipped message="{skip}"/></testcase></testsuite></testsuites>'
    write = f"mkdir -p \"$OUT/junit\"; echo '{case}' > \"$OUT/junit/tests_a.xml\"\n"
    (kit / "run.sh").write_text("#!/bin/bash\nOUT=$4\n" + write)
    (kit / "run_dycore.sh").write_text('#!/bin/bash\nOUT=$4/x1; mkdir -p "$OUT/junit"\n')
    inputs = tmp_path / "inputs"
    (inputs / "dycore-carriers").mkdir(parents=True)
    (inputs / "lw-carriers").mkdir()
    (inputs / "MANIFEST.json").write_text(json.dumps({"files": {}}))
    env = {**os.environ, "HX11_INPUTS": str(inputs), "HX11_REFERENCES": str(tmp_path / "kept"), "MPAS_REF": "/m",
           "RRFS_MPAS_REF": "/r"}
    stand_ins = tmp_path / "bin"        # the kit asks for its build tools before it builds; nothing here uses them
    stand_ins.mkdir()
    for tool in ("gfortran", "gcc", "make", "patch", "unzip", "curl", "git", "cargo", "rustc"):
        (stand_ins / tool).write_text("#!/bin/sh\nexit 0\n")
        (stand_ins / tool).chmod(0o755)
    (venv / "bin/python3").write_text("#!/bin/sh\n[ \"$2\" = 'import numpy, pip' ] && exit 0\n"
                                      f"exec '{sys.executable}' \"$@\"\n")
    (venv / "bin/python3").chmod(0o755)
    env["PATH"] = f"{stand_ins}{os.pathsep}{env['PATH']}"
    counts = []
    for work in ("one", "two"):
        done = subprocess.run(["bash", str(kit / "hx11.sh"), str(tmp_path / work), str(venv), str(tree)], env=env,
                              capture_output=True, text=True)
        assert (done.returncode == 0) is green, done.stdout + done.stderr
        found = json.loads((tmp_path / work / "hx11.json").read_text())
        assert found["verdict"] == ("GREEN" if green else "RED") and found["old"] is None
        assert found["unlisted_skips"] == ({} if green else {skip: 1})
        counts.append(len(built.read_text().split()))
    assert counts[0] > 5 and counts[1] == counts[0], "the kept programs were built again"
    # HX11_BUILD_ONLY=1: no run, and one file that hands every program to the card gate.
    done = subprocess.run(["bash", str(kit / "hx11.sh"), str(tmp_path / "three"), str(venv), str(tree)],
                          env={**env, "HX11_BUILD_ONLY": "1"}, capture_output=True, text=True)
    named = Path(done.stdout.split()[-1])
    assert done.returncode == 0 and not (tmp_path / "three/hx11.json").exists(), done.stdout + done.stderr
    assert card_gate.references([named], {"PATH": os.environ["PATH"]})["A"] == "1"
