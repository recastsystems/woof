"""make_seed_fixture.py OUT.npz NATIVE_DIR HOOK_PREFIX: three classic-Thompson columns (steps 10-12 at i=190, j=209 of
the 21 May 2024 3 km case) with the words WRF 4.6.1 wrote for them.  Inputs and outputs are WRF's (the diagnosis
copy's driver-level dump); only the geopotential faces come from the strict run, because WRF's dump holds dz, not
the faces; the check below shows they give WRF's dz word for word."""
import sys, numpy as np
out, nd, hp = sys.argv[1:4]
f32 = np.float32
SP = "qv qc qr qi qs qg ni nr".split()
cols = {k: [] for k in ["th", "p", "geop", "w"] + SP}
want = {k: [] for k in SP + ["t1d", "ppt"]}
steps = []
for s in (10, 11, 12):
    raw = open(f"{nd}/diag_mp_{s:04d}.bin", "rb").read()
    kts, kte, step = np.frombuffer(raw[:12], ">i4").astype(int)
    nz = kte - kts + 1
    arr = np.frombuffer(raw[16:16 + 22 * nz * 4], ">f4").astype(f32).reshape(22, nz)
    ppt = np.frombuffer(raw[16 + 22 * nz * 4:], ">f4").astype(f32)
    nat = dict(zip("th pii p w dz qv qc qr qi qs qg ni nr".split(), arr[:13]))
    natout = dict(zip("qv qc qr qi qs qg ni nr t1d".split(), arr[13:]))
    h = np.load(f"{hp}_{s:04d}.npz")
    geop = (h["in_phb"].astype(f32) + h["in_php"].astype(f32)).astype(f32)
    assert (h["in_w"][:nz].view(np.uint32) == nat["w"].view(np.uint32)).all()
    dz = ((geop[1:] / f32(9.81)).astype(f32) - (geop[:-1] / f32(9.81)).astype(f32)).astype(f32)
    print(f"step {step}: dz from faces equals WRF's dz8w words: {bool((dz.view(np.uint32) == nat['dz'].view(np.uint32)).all())}")
    steps.append(step)
    cols["th"].append(nat["th"]); cols["p"].append(nat["p"]); cols["geop"].append(geop)
    cols["w"].append(h["in_w"].astype(f32))
    for k in SP:
        cols[k].append(nat[k]); want[k].append(natout[k])
    want["t1d"].append(natout["t1d"]); want["ppt"].append(ppt)
z = {f"col_{k}": np.stack(v).astype(f32) for k, v in cols.items()}
z.update({f"wrf_{k}": np.stack(v).astype(f32) for k, v in want.items()})
z["dt"] = f32(15.0); z["mp_physics"] = np.int32(8); z["itimestep"] = np.array(steps, np.int32)
np.savez_compressed(out, **z)
print("wrote", out, {k: v.shape for k, v in z.items()})
