"""make_fixture.py IN REF OUTPREFIX N_PER_CLASS: subset a columns file and its reference output by column."""
import sys
import numpy as np, netCDF4 as nc
inp, ref, outp, nper = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
I = nc.Dataset(inp)
cls = np.array(I["column_class"][:])
dry = np.array(I["flag_nonzero_land_surface_fraction"][:]).astype(bool)
sel = np.concatenate([np.flatnonzero((cls == c) & dry)[:nper] for c in range(1, 9)])
def sub(src, dst):
    S = nc.Dataset(src); D = nc.Dataset(dst, "w")
    for k, v in S.dimensions.items():
        D.createDimension(k, sel.size if k == "col" else v.size)
    for k in S.ncattrs():
        setattr(D, k, getattr(S, k))
    for k, v in S.variables.items():
        a = np.array(v[:])
        if v.dimensions and v.dimensions[-1] == "col":
            a = a[..., sel]
        x = D.createVariable(k, a.dtype if a.dtype != np.bool_ else np.int8, v.dimensions)
        if a.ndim == 0:
            x.assignValue(a)
        else:
            x[:] = a
    D.close()
sub(inp, outp + ".in.nc"); sub(ref, outp + ".ref1.nc")
print("columns", sel.size)
