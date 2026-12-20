"""Receipt for build_physics.sh: source pins, every upstream file the parts consumed, compiler, outputs."""
import hashlib
import json
import pathlib
import subprocess
import sys

out, mpas, tree = (pathlib.Path(p) for p in sys.argv[1:4])


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(path, *args):
    try:
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


phys = mpas / "src/core_atmosphere/physics"
receipt = {
    "schema": "gpuwm-hex.hx11-physics-referees/v1",
    "mpas": {"commit": git(mpas, "rev-parse", "HEAD"), "mmm_physics": git(phys / "physics_mmm", "rev-parse", "HEAD"),
             "ugwp": git(phys / "physics_noaa/UGWP", "rev-parse", "HEAD"),
             "physics_noahmp_present": (phys / "physics_noahmp").exists()},
    "hex_tree": {"commit": git(tree, "rev-parse", "HEAD") or None},
    "gfortran": subprocess.run(["gfortran", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
    "parts": [dict(zip(("part", "state", "seconds"), l.split("\t"))) for l in (out / "parts.tsv").read_text().splitlines()],
    "upstream_files": {},
    "outputs": {},
}
for rel in (out / "mpas-source").rglob("*"):
    if rel.is_file():
        receipt["upstream_files"][str(rel.relative_to(out / "mpas-source"))] = sha(rel)
for lic in out.rglob("*.json"):
    if "licence" in lic.name or lic.name == "build-receipt.json":
        try:
            data = json.loads(lic.read_text())
        except ValueError:
            continue
        receipt.setdefault("licence_and_build_records", {})[str(lic.relative_to(out))] = data.get("licence", data) if isinstance(data, dict) else data
for p in out.rglob("*.so"):
    if "mpas-source" not in p.parts:
        receipt["outputs"][str(p.relative_to(out))] = sha(p)
json.dump(receipt, sys.stdout, indent=1, sort_keys=True)
print()
