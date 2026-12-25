"""GFS v17 radiation group (gfs_v17, experimental): GPU kernels against the ccpp-physics Fortran.

The oracle is 112 real columns of the 60 km case (2024-05-21 12 UTC, 16 per class: sea, land,
high terrain, sea ice, tropical deep convection, polar night, anywhere) cut from the 2,048-column
reference run: ccpp-physics 8b1a008 + rte-rrtmgp v1.9.3 on the CPU with UFS's physics flags,
driving GFS_rrtmgp_setup/pre, GFS_rad_time_vary (MPAS), GFS_rrtmgp_cloud_mp, _cloud_overlap,
rrtmgp_sw_main, rrtmgp_lw_main, GFS_radiation_post (RRTMGP branch) and dcyc2t3
(tools/gfs_radiation_reference rebuilds it).
"""
import math
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

ORACLE = Path(__file__).parent / "data" / "oracles" / "gfs_radiation" / "columns-2024052112.npz"


def _oracle():
    return dict(np.load(ORACLE))


def _times(o):
    hdr = o["hdr"]
    idate4 = (int(hdr[11]), int(hdr[9]), int(hdr[10]), int(hdr[8]))
    jdate8 = (int(hdr[2]), int(hdr[3]), int(hdr[4]), 0, int(hdr[5]), int(hdr[6]), 0, 0)
    return idate4, jdate8


def test_time_scalars_are_the_fortrans():
    from woof.core import gfs_radiation as gr
    o = _oracle()
    idate4, jdate8 = _times(o)
    from woof.core import gfs_radiation_fix as grf
    d = grf.ensure_radiation_data_dir()
    solc0 = gr.solar_constant_noaa(gr._pinned(d, "solarconstant_noaa_an.txt"), jdate8[0])
    r1, sdec, cdec, slag = gr.solar_position(jdate8)
    assert solc0 / (r1 * r1) == float(o["ref_solcon"])
    assert (sdec, cdec, slag) == (float(o["ref_sdec"]), float(o["ref_cdec"]), float(o["ref_slag"]))
    ipseed, ipsd0 = gr.mcica_ipseed(float(o["sec"]), idate4)
    assert ipsd0 == int(o["ref_ipsd0"])
    assert math.fmod(float(o["sec"]) / 3600.0 + idate4[0], 24.0) == float(o["ref_solhr"])


def test_k_distribution_reduced_as_init_abs_coeffs_reduces_it():
    from woof.core import gfs_radiation as gr
    from woof.core import gfs_radiation_fix as grf
    d = grf.ensure_radiation_data_dir()
    lw = gr.load_gas_table(gr._pinned(d, "rrtmgp-data-lw-g128-210809.nc"), "lw")
    sw = gr.load_gas_table(gr._pinned(d, "rrtmgp-data-sw-g112-210809.nc"), "sw")
    assert (lw["ngpt"], lw["nbnd"], sw["ngpt"], sw["nbnd"]) == (128, 16, 112, 14)
    assert lw["gas_names"] == sw["gas_names"] == ["h2o", "co2", "o3", "n2o", "ch4", "o2"]
    assert lw["flavor"].tolist() == [[1, 0], [1, 2], [3, 2], [2, 2], [1, 3], [3, 0], [1, 5], [5, 0], [1, 4], [2, 0]]
    assert [m["idx"].size for m in lw["minors"]] == [41, 17]
    assert [m["idx"].size for m in sw["minors"]] == [31, 22]


def _run(prec):
    from woof.core.gfs_radiation import GfsRadiation
    o = _oracle()
    idate4, jdate8 = _times(o)
    L = o["in_p_lay"].shape[1]
    T = lambda a: np.ascontiguousarray(a.T)
    cols = dict(prsl=T(o["in_p_lay"]), tgrs=T(o["in_t_lay"]), prsi=T(o["in_p_lev"]), q=T(o["in_q"]),
                o3=T(o["in_o3"]), qc=T(o["in_qc"]), qi=T(o["in_qi"]), qr=T(o["in_qr"]), qs=T(o["in_qs"]),
                effc=T(o["in_effc"]), effi=T(o["in_effi"]), effs=T(o["in_effs"]), cnvw=T(o["in_cnvw"]),
                tsfc=o["in_tsfc"], semis=o["in_semis"], lat=o["in_lat"], lon=o["in_lon"],
                alb_nir_dir=o["in_alb_nir_dir"], alb_nir_dif=o["in_alb_nir_dif"],
                alb_vis_dir=o["in_alb_vis_dir"], alb_vis_dif=o["in_alb_vis_dif"])
    from woof.core import gfs_radiation_fix as grf
    rad = GfsRadiation(nlay=L, precision=prec, data_dir=grf.ensure_radiation_data_dir())
    ts = rad.time_scalars(idate4, jdate8, float(o["sec"]), float(o["dt"]))
    out = rad.run(cols, ts, o["cells"], int(o["nmesh"]))
    g = {k: v.get() for k, v in out.items()}
    lsm = np.rint(o["in_lsmask"]).astype(int)
    dc = rad.dcyc2t3(dict(
        coszen=o["ref_coszen"], lon=o["in_lon"], lat=o["in_lat"], tf=o["ref_t_lay"][:, 0] + 0.5, tsflw=o["ref_tsfa"],
        sfcdlw=o["ref_flwd"][:, 0], tsfc_lnd=o["in_tsfc"], tsfc_ice=o["in_tsfc"], tsfc_wat=o["in_tsfc"],
        emis_lnd=o["in_semis"], emis_ice=o["in_semis"], emis_wat=o["in_semis"],
        surf=np.where(lsm == 1, 1, np.where(lsm == 2, 2, 4)),
        sfcnsw=o["ref_fswd"][:, 0] - o["ref_fswu"][:, 0], sfcdsw=o["ref_fswd"][:, 0], sfcdswc=o["ref_fswdc"][:, 0],
        nirbmu=o["ref_nirbm"] * o["in_alb_nir_dir"], nirdfu=o["ref_nirdf"] * o["in_alb_nir_dif"],
        visbmu=o["ref_visbm"] * o["in_alb_vis_dir"], visdfu=o["ref_visdf"] * o["in_alb_vis_dif"],
        nirbmd=o["ref_nirbm"], nirdfd=o["ref_nirdf"], visbmd=o["ref_visbm"], visdfd=o["ref_visdf"],
        swh=T(o["ref_htrsw"]), hlw=T(o["ref_htrlw"])),
        float(o["ref_solhr2"]), float(o["ref_slag"]), float(o["ref_sdec"]), float(o["ref_cdec"]), float(o["dt"]))
    return o, g, {k: v.get() for k, v in dc.items()}


def _rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-30)))


@pytest.mark.gpu
@requires_gpu
def test_strict_reproduces_the_fortran_to_rounding():
    o, g, dc = _run("double")
    for k in ("flwu", "flwd", "flwuc", "flwdc"):
        assert _rel(g[k].T, o["ref_" + k]) < 1e-12, k
    for k in ("fswu", "fswd", "fswuc", "fswdc"):
        assert np.max(np.abs(g[k].T - o["ref_" + k])) < 1e-6, k
    assert np.max(np.abs(g["htrlw"].T - o["ref_htrlw"])) * 86400 < 1e-9
    assert np.max(np.abs(g["htrsw"].T - o["ref_htrsw"])) * 86400 < 1e-6
    for k, k2 in (("vmr_h2o", "vmr_h2o"), ("vmr_o3", "vmr_o3"), ("vmr_co2", "vmr_co2"), ("t_lay", "t_lay"),
                  ("reliq", "cld_reliq"), ("reice", "cld_reice")):
        np.testing.assert_array_equal(g[k].T, o["ref_" + k2], err_msg=k)
    for k, k2 in (("lwp", "cld_lwp"), ("iwp", "cld_iwp"), ("rwp", "cld_rwp"), ("swp", "cld_swp")):
        np.testing.assert_allclose(g[k].T, o["ref_" + k2], rtol=1e-14, atol=0, err_msg=k)
    # relhum reads the fpvs table, which the host builds with its C library's pow and exp, as the
    # Fortran's host did: bitwise on the reference's host, within an ulp or two elsewhere
    np.testing.assert_allclose(g["relhum"].T, o["ref_relhum"], rtol=1e-13, atol=0)
    assert np.max(np.abs(g["cf"].T - o["ref_cld_frac"])) < 1e-13
    np.testing.assert_array_equal(g["icsdsw"], o["ref_icsdsw"])
    np.testing.assert_array_equal(g["icsdlw"], o["ref_icsdlw"])
    for k in ("nirbm", "nirdf", "visbm", "visdf", "uvbfc", "uvbf0"):
        assert np.max(np.abs(g[k] - o["ref_" + k])) < 1e-7, k
    assert _rel(dc["xmu"], o["ref_xmu"]) < 1e-12
    assert np.max(np.abs(dc["ten_t"].T - o["ref_ten_t"])) * 86400 < 1e-11
    np.testing.assert_array_equal(dc["adjsfcdlw"], o["ref_adjsfcdlw"])


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("default_run", (False, True))
def test_fast_path_within_binary32_reach(default_run, monkeypatch):
    """The breakage (3.0.20's card tests): a default run turned the solver and the random numbers to binary32, and the
    sun at the ground was wrong by up to 74 W m-2, the longwave by 34."""
    if default_run:
        from woof import fp32
        monkeypatch.setattr(fp32, "active", lambda: True)
    o, g, dc = _run("single")
    for k in ("flwu", "flwd", "flwuc", "flwdc"):
        assert np.max(np.abs(g[k].T - o["ref_" + k])) < 0.05, k
    for k in ("fswu", "fswd", "fswuc", "fswdc"):
        assert np.max(np.abs(g[k].T - o["ref_" + k])) < 0.1, k
    assert np.max(np.abs(g["htrlw"].T - o["ref_htrlw"])) * 86400 < 0.01
    assert np.max(np.abs(g["htrsw"].T - o["ref_htrsw"])) * 86400 < 0.01
    np.testing.assert_array_equal(g["icsdlw"], o["ref_icsdlw"])
