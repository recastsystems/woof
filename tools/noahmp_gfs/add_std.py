"""add_std.py LAYOUT META: add each noahmpdrv_run argument's CCPP standard name to the layout file."""
import json, sys
sys.path.insert(0, ".")
from run_gpu_noahmp import parse_meta
lay = json.load(open(sys.argv[1])); meta = parse_meta(sys.argv[2])
for f in lay["drv_args"]:
    f["std"] = meta.get(f["name"], {}).get("standard_name")
json.dump(lay, open(sys.argv[1], "w"), indent=1)
print(sum(1 for f in lay["drv_args"] if f["std"]), "of", len(lay["drv_args"]))
