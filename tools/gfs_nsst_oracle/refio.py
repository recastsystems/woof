"""Reader for the NSST reference driver's record file."""
import numpy as np

INPUTS = ("ps", "u1", "v1", "t1", "q1", "cm", "ch", "fm", "fm10", "prsl1", "prslki", "prsik1",
          "prslk1", "stress", "sfcemis", "dlwflx", "sfcnsw", "rain", "wind", "tsfco", "flag_iter",
          "flag_guess", "wet", "oceanfrac", "xlon", "sinlat")
STATE = ("tsurf_wat", "tseal", "tsfc_wat", "tref", "xt", "xs", "xu", "xv", "xz", "zm", "xtts", "xzts",
         "dt_cool", "z_c", "c_0", "c_d", "w_0", "w_d", "d_conv", "ifd", "qrain", "qsurf", "gflux",
         "cmm", "chh", "evap", "hflx", "ep")


def read(path):
    raw = np.fromfile(path, dtype=np.uint8)
    ncol, nin, nst, nsteps, idt = np.frombuffer(raw[:20], dtype="<i4")
    assert nin == len(INPUTS) and nst == len(STATE)
    rec = 16 + 8 * ncol * (nin + 2 * nst + 1)
    ncall = (raw.size - 20) // rec
    body = raw[20:20 + ncall * rec].reshape(ncall, rec)
    head = body[:, :16]
    kdt = np.frombuffer(head[:, :4].tobytes(), dtype="<i4")
    it = np.frombuffer(head[:, 4:8].tobytes(), dtype="<i4")
    solhr = np.frombuffer(head[:, 8:16].tobytes(), dtype="<f8")
    data = np.frombuffer(body[:, 16:].tobytes(), dtype="<f8").reshape(ncall, nin + 2 * nst + 1, ncol)
    inputs = {k: data[:, i] for i, k in enumerate(INPUTS)}
    before = {k: data[:, nin + i] for i, k in enumerate(STATE)}
    after = {k: data[:, nin + nst + i] for i, k in enumerate(STATE)}
    after["dtzm"] = data[:, nin + 2 * nst]
    return dict(ncol=int(ncol), nsteps=int(nsteps), dt=float(idt), kdt=kdt, iter=it, solhr=solhr,
                inputs=inputs, before=before, after=after)
