"""Copy a woof source checkout's Rust workspace and apply this tree's patches to the copy.

    python3 tools/engine_copy.py ENGINE DEST PATCH...

The checkout is only read.  Every patch must apply exactly (no fuzz) or nothing is built: the patches are cut against the
woof commit their first lines name, and a later woof that moved the same lines needs them cut again.  THE BREAKAGE THIS
PREVENTS (22 Dec 2026): about 120 patches, each applied "unless the source has it already", stopped at the first one on
gpuwm 3.0.20, and over 90 of them had parts woof carries in another form.
"""
from pathlib import Path
import re
import shutil
import subprocess
import sys

#: What the rustwx workspace resolves: Cargo reads every member's path dependencies even for one program.
TREES = ("rustwx", "grib1_bridge", "region_global_dealias", "rw_wps")
EMBED = re.compile(r'include_(?:str|bytes)!\(\s*"([^"]+)"\s*\)')


def copy(engine: Path, dest: Path) -> None:
    for name in TREES:
        source = engine / "tools" / name

        def ignore(directory, names, source=source):
            ignored = shutil.ignore_patterns(".git", ".env", ".env.*")(directory, names)
            if Path(directory) == source:
                ignored.add("target")       # Cargo's output; a vendored crate's src/target is source
            return ignored

        shutil.copytree(source, dest / "tools" / name, dirs_exist_ok=True, symlinks=True, ignore=ignore)
    shutil.copy2(engine / "pyproject.toml", dest / "pyproject.toml")
    # The crates embed files from outside tools/ (include_str!, include_bytes!): exactly those are copied too.
    for rs in sorted((engine / "tools").rglob("*.rs")):
        if "target" in rs.relative_to(engine).parts:
            continue
        for relative in EMBED.findall(rs.read_text(errors="replace")):
            target = (rs.parent / relative).resolve()
            try:
                inside = target.relative_to(engine.resolve())
            except ValueError:
                continue
            if inside.parts[0] != "tools" and target.is_file():
                (dest / inside).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, dest / inside)


def apply(patch: Path, dest: Path, engine: Path) -> None:
    command = ["patch", "-p1", "--batch", "--forward", "--fuzz=0", "-i", str(patch.resolve())]
    trial = subprocess.run([*command, "--dry-run"], cwd=dest, capture_output=True, text=True)
    if trial.returncode:
        base = next((line for line in patch.read_text(errors="replace").splitlines() if line.startswith("Base: ")), "")
        misses = [line for line in trial.stdout.splitlines()
                  if any(word in line for word in ("FAILED", "can't find", "previously applied"))]
        raise SystemExit(f"{patch.name} does not apply to {engine} ({base or 'no base named'}); cut it again:\n  "
                         + "\n  ".join(misses[:20]))
    subprocess.run(command, cwd=dest, check=True, stdout=subprocess.DEVNULL)


def main(argv: list[str]) -> None:
    engine, dest, *patches = map(Path, argv)
    if dest.exists():
        shutil.rmtree(dest)                 # a half-patched copy of an earlier try takes no patch
    copy(engine, dest)
    for patch in patches:
        apply(patch, dest, engine)


if __name__ == "__main__":
    main(sys.argv[1:])
