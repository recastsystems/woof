"""Write woof/data/gfs_v17_pool_template.json from the reference harness's pool before the first physics slot
(R/bin/ref_gfsv17_pool's 00_pool_before_get_prs_fv3.nc): every GFS v17 setting (0-d), every small array, and the
dimensions of every column array.  usage: python tools/gfs_v17_bind/gen_template.py 00_POOL.nc"""
import json, os, sys
import numpy as np
import netCDF4
ENG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
p = netCDF4.Dataset(sys.argv[1]); p.set_auto_mask(False)
sc, arr, small = {}, {}, {}
for k, v in p.variables.items():
    if k in ("cell_index", "column_class"):
        continue
    if v.ndim == 0:
        sc[k] = v[...].item()
        continue
    arr[k] = [list(v.dimensions), str(v.dtype)]
    if "col" not in v.dimensions:
        small[k] = np.asarray(v[...]).tolist()
out = {"source": "reference-harness pool before get_prs_fv3 (ccpp-physics 8b1a0085, GFS v17 TEMPO, 60 km c55 set)",
       "scalars": sc, "arrays": arr, "small": small,
       "dims": {k: len(v) for k, v in p.dimensions.items()}}
json.dump(out, open(os.path.join(ENG, "woof", "data", "gfs_v17_pool_template.json"), "w"), indent=0)
print(len(sc), "settings,", len(arr), "arrays,", len(small), "small")
