"""HX11: build the strict native MPAS-A v8.4.2 physics library (libmpasphys_native.so) with every licence stub.

usage: native_library.py CACHE MPAS_SOURCE JOBS    (hexcore from the release's source tree on PYTHONPATH)

Calls the release's own referee builder (tools/native_dry_reference/native_library_build.py, through
woof.hex.mpasphys.native_library_build) exactly as `woof hex physics-resources build --build-native-library` does,
but without the physics packet: the packet path stops in tools/native_dry_reference/thompson_tables.py
(build_thompson_aero_auxiliary: `from .thompson_aero_v842 import ...` inside a module loaded without a parent
package), and the device tests need only the library. No licence opt-in is passed, so Noah-MP v5.0 and the
unlicensed NOAA-GSL components are compiled as their stubs; physics_noahmp need not exist in MPAS_SOURCE.
"""
import json
import sys
from pathlib import Path

from woof.hex.mpasphys import native_library_build as nlb
from woof.hex.mpasphys import resources_build as rb

cache, source, jobs = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3])
cache.mkdir(parents=True, exist_ok=True)
row = nlb.build_native_library(cache, fetch=rb.fetch_url, fetch_file=rb.fetch, mpas_source=source, mpich=None,
                               jobs=jobs, offline=False, licence_opt_in=[], log=lambda m: print(m, flush=True))
(cache / "hx11-native-library-row.json").write_text(json.dumps(row, indent=1, default=str) + "\n")
print(json.dumps(row, indent=1, default=str))
