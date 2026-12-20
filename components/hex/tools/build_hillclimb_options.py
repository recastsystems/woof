"""Regenerate the hill-climb option catalogue and recipe schema: PYTHONPATH=src python tools/build_hillclimb_options.py

Writes src/hexcore/data/hillclimb/options.v1.json and recipe.schema.v1.json from the engine's own option tables
(woof.hex.hillclimb.options).  Run it after any change to a door's flags, the dycore configuration, a GPUWM_* word,
the gfs_v17 suite row, the derivative door's multipliers, the physics constants or woof's namelist contract;
tests/test_hillclimb_options.py fails until it is run.
"""

from pathlib import Path

from woof.hex.hillclimb.options import write_package_files

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    doc = write_package_files(root, root / "docs")
    counts = doc["counts"]
    print(f"{counts['options']} options ({', '.join(f'{k} {v}' for k, v in doc['sources'].items())}); "
          f"{counts['allowed']} allowed in a recipe; {counts['with_gradient']} with a gradient "
          f"({counts['allowed_with_gradient']} allowed)")
