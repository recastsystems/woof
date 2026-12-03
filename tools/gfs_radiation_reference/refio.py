"""Readers for the radiation-group test input (cols*.bin) and the Fortran reference output (ref*.bin)."""
import numpy as np

COL1 = ("lat", "lon", "tsfc", "semis", "alb_nir_dir", "alb_nir_dif", "alb_vis_dir", "alb_vis_dif", "lsmask", "dx")
LEV = ("p_lay", "t_lay", "q", "qc", "qi", "qr", "qs", "qg", "ni", "o3", "effc", "effi", "effs", "cnvw")


def read_input(path):
    with open(path, "rb") as f:
        hdr = np.fromfile(f, "<i4", 13)
        ncol, nlev = int(hdr[0]), int(hdr[1])
        d = {"hdr": hdr, "ncol": ncol, "nlev": nlev, "nmesh": int(hdr[12])}
        d["cells"] = np.fromfile(f, "<i4", ncol)
        d["dt"], d["fhswr"], d["sec"] = np.fromfile(f, "<f8", 3)
        for k in COL1:
            d[k] = np.fromfile(f, "<f8", ncol)
        for k in LEV:
            d[k] = np.fromfile(f, "<f8", ncol * nlev).reshape(nlev, ncol).T.copy()
        d["p_lev"] = np.fromfile(f, "<f8", ncol * (nlev + 1)).reshape(nlev + 1, ncol).T.copy()
    return d


def read_ref(path):
    with open(path, "rb") as f:
        ncol, nlev, nday, ngl, ngs, nbl, nbs, ipsd0 = (int(x) for x in np.fromfile(f, "<i4", 8))
        r = {"ncol": ncol, "nlev": nlev, "nday": nday, "ngl": ngl, "ngs": ngs, "nbl": nbl, "nbs": nbs, "ipsd0": ipsd0}
        for k, v in zip(("solcon", "slag", "sdec", "cdec", "solhr", "solhr2"), np.fromfile(f, "<f8", 6)):
            r[k] = float(v)

        def c(names):
            for k in names:
                r[k] = np.fromfile(f, "<f8", ncol)

        def l(names, n):
            for k in names:
                r[k] = np.fromfile(f, "<f8", ncol * n).reshape(n, ncol).T.copy()

        c(("icsdsw", "icsdlw", "coszen", "coszdg", "de_lgth", "tsfg", "tsfa", "cldfra2d"))
        c(("nirbm", "nirdf", "visbm", "visdf", "uvbfc", "uvbf0"))
        c(("xmu", "xcosz", "adjsfcdlw", "adjsfcdsw", "adjsfcnsw", "adjulw_lnd", "adjulw_ice", "adjulw_wat",
           "adjnirbmd", "adjvisdfd"))
        l(("p_lay", "t_lay", "vmr_h2o", "vmr_o3", "vmr_co2", "vmr_ch4", "vmr_n2o", "vmr_o2", "relhum", "qs_lay",
           "deltaZc"), nlev)
        l(("cld_frac", "cld_lwp", "cld_iwp", "cld_rwp", "cld_swp", "cld_reliq", "cld_reice", "cld_resnow",
           "overlap"), nlev)
        l(("htrlw", "htrsw", "ten_t", "cldtausw"), nlev)
        l(("t_lev", "p_lev", "flwu", "flwd", "flwuc", "flwdc", "fswu", "fswd", "fswuc", "fswdc"), nlev + 1)
    return r
