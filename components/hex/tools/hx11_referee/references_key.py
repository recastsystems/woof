"""Print the key of the native reference programs a tree's harness builds: the pins, the harness and the compilers.

usage: references_key.py TREE

Two releases with one key read the same programs, so hx11.sh builds them once and keeps them (HX11_REFERENCES). The
key leaves out what only runs or judges tests, and the release's own Python.
"""
import hashlib
import pathlib
import subprocess
import sys

BUILD_TOOLS = ("tools/hx11_referee", "tools/native_physics_reference", "tools/native_dry_reference")
NOT_BUILD = {"hx11.sh", "run.sh", "run_dycore.sh", "compose.py", "summarize.py", "grants.txt", "programs.txt",
             "references_key.py"}
NATIVE = {".f90", ".f", ".inc", ".c", ".h", ".rs", ".diff", ".patch", ".mk", ".sh", ".toml"}


def files(tree):
    for folder in BUILD_TOOLS:
        for path in sorted((tree / folder).rglob("*")):
            if path.is_file() and path.name not in NOT_BUILD and path.suffix != ".md" and "__pycache__" not in path.parts:
                yield path
    yield tree / "tools/netcdf_fixture.rs"
    for path in sorted((tree / "tests").rglob("*")):   # the oracles' own native sources and builders
        if path.is_file() and (path.suffix.lower() in NATIVE or path.name in ("prepare.py", "build.py", "Makefile")):
            yield path


def compilers():
    for tool in ("gfortran", "gcc", "rustc"):
        try:
            yield subprocess.run([tool, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
        except (OSError, subprocess.CalledProcessError, IndexError):
            yield f"no {tool}"


def key(tree, tools=None):
    tree, digest = pathlib.Path(tree), hashlib.sha256()
    for path in files(tree):
        digest.update(f"{path.relative_to(tree).as_posix()}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    for line in (compilers() if tools is None else tools):
        digest.update(line.encode() + b"\n")
    return digest.hexdigest()[:16]


if __name__ == "__main__":
    print(key(sys.argv[1]))
