"""mesh-run: scaled twins of mesh-spec rows for a 16 GB card (same fine spacing and rings, smaller zone,
coarser far globe). The planner is mesh-spec's own module; this only writes rows and saves what it returns."""
import json
import os
import sys

if os.environ.get("HEX_SRC"):   # a woof hex source tree; an installed woof hex needs nothing
    sys.path.insert(0, os.environ["HEX_SRC"])
from woof.hex import mesh_ask  # noqa: E402

ROWS = {
    "m2t": {"kind": mesh_ask.ROW_KIND, "background_km": 192, "zones": [{
        "name": "central-us", "fine_dx_m": 3000,
        "shape": {"kind": "ellipse", "center_deg": [38.0, -97.0], "semi_major_km": 110.0, "semi_minor_km": 60.0,
                  "azimuth_deg": 90.0}}]},
    "m1t": {"kind": mesh_ask.ROW_KIND, "background_km": 256, "zones": [{
        "name": "core", "fine_dx_m": 2000,
        "shape": {"kind": "cap", "center_deg": [38.0, -92.0], "radius_km": 40.0}}]},
}
only = sys.argv[1:]
for name, row in ROWS.items():
    if only and name not in only:
        continue
    out = mesh_ask.expand(row)
    with open(f"{name}.row.json", "w") as f:
        json.dump(row, f, indent=1)
    spec = out["spec"] if "spec" in out else out
    with open(f"{name}.spec.json", "w") as f:
        json.dump(spec, f, indent=1, sort_keys=True)
    print(name, sorted(out.keys()), "background", spec.get("background_km"),
          "regions", [(r["spacing_km"], r["shape"]["kind"]) for r in spec["regions"]], out.get("notes"))
