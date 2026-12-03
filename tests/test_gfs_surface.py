"""GFS v17 surface group (woof.core.gfs_surface) against the pinned ccpp-physics Fortran.

The reference is tools/gfs_surface_ref: gfortran -O2 with the UFS 64-bit flags (-fdefault-real-8
-fdefault-double-8) on ufs-community/ccpp-physics 8b1a00854f
(GFS_surface_generic_pre/post, GFS_surface_composites_pre/inter/post, sfc_diff,
GFS_surface_loop_control_part1/2, sfc_ocean, sfc_sice, sfc_diag, sfc_diag_post), driven over the
same columns and dumped after every stage.  The binary64 kernels must give the same words in every
field at every stage; the binary32 path must stay inside its own precision.

The parity test needs a CUDA device, gfortran and the ccpp-physics source tree
(WOOF_CCPP_PHYSICS=<checkout>/physics); without them it is skipped, never faked.
Real columns: WOOF_GFS_SURFACE_COLUMNS=<file written by tools/gfs_surface_ref/make_columns.py>.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from woof.core import gfs_surface as gs

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "gfs_surface_ref"


def test_field_list_is_the_published_api():
    names = gs.FIELDS
    assert len(names) == len(set(names))
    for name in ("cm_wat", "ch_lnd", "tsurf_ice", "uustar_wat", "zorlo", "flag_iter", "flag_guess",
                 "dry", "wet", "icy", "tsfc_wat", "qss_wat", "cmm_wat", "chh_wat", "evap_wat",
                 "hflx_wat", "ep1d_wat", "gflx_wat", "t2mmp", "q2mp", "ffmm", "ffhh", "t2m", "q2m"):
        assert name in gs.INDEX


def test_settings_refuse_an_ocean_roughness_option_sfc_diff_lacks():
    with pytest.raises(ValueError, match="sfc_z0_type"):
        gs.GfsSurfaceSettings(sfc_z0_type=3)
    with pytest.raises(ValueError, match="precision"):
        gs.GfsSurfaceSettings(precision="half")


def test_gfs_v17_values():
    s = gs.GfsSurfaceSettings()
    assert (s.frac_grid, s.ivegsrc, s.sfc_z0_type, s.redrag, s.thsfc_loc, s.lseaspray) == (True, 1, 0, True, True, True)
    assert (s.nstf_name1, s.min_seaice, s.opt_diag, s.lsm_is_noahmp) == (2, 0.15, 2, True)


def _synthetic_columns(n: int, seed: int = 7) -> np.ndarray:
    """Columns spanning land, open sea, fractional and full sea ice, calm and strong wind."""
    rng = np.random.default_rng(seed)
    S = {k: np.zeros(n) for k in gs.FIELDS}
    kind = rng.integers(0, 4, n)                    # 0 land, 1 sea, 2 fractional ice, 3 full ice
    land = (kind == 0).astype(float)
    cice = np.where(kind == 2, rng.uniform(0.15, 0.95, n), np.where(kind == 3, 1.0, 0.0))
    t1 = np.where(kind >= 2, rng.uniform(235, 272, n), rng.uniform(260, 305, n))
    ps = rng.uniform(70000, 103000, n)
    p1 = ps - rng.uniform(300, 900, n)
    S.update(ps=ps, prsl1=p1, t1=t1, tgrs1=t1, q1=rng.uniform(1e-4, 0.02, n) * (t1 > 250) + 2e-5,
             z1=rng.uniform(15, 50, n), u1=rng.normal(0, 7, n), v1=rng.normal(0, 7, n),
             garea=np.full(n, 3.6e9), vfrac=rng.uniform(0, 1, n), shdmax=rng.uniform(0, 1, n),
             vegtype=rng.integers(1, 21, n).astype(float), landfrac=land, oceanfrac=1 - land,
             cice=cice, hice=np.where(cice > 0, rng.uniform(0.2, 3.0, n), 0.0),
             slmsk=np.where(land == 1, 1.0, np.where(cice >= 0.15, 2.0, 0.0)))
    calm = rng.random(n) < 0.2
    S["u1"] = np.where(calm, S["u1"] * 0.05, S["u1"]); S["v1"] = np.where(calm, S["v1"] * 0.05, S["v1"])
    S["prsik1"] = (S["ps"] / 1e5) ** (287.05 / 1004.6); S["prslk1"] = (S["prsl1"] / 1e5) ** (287.05 / 1004.6)
    S["prslki"] = S["prsik1"] / S["prslk1"]; S["phil1"] = 9.80665 * S["z1"]
    sst = np.where(cice > 0, 271.4, t1 + rng.normal(1, 2, n))
    tice = np.where(cice > 0, np.minimum(t1 + rng.normal(0, 3, n), 273.0), t1)
    S.update(tsfc=np.where(land == 1, t1 + rng.normal(2, 4, n), sst), tsfco=sst,
             tsfcl=t1 + rng.normal(2, 4, n), tisfc=tice)
    S["tiice1"] = np.where(cice > 0, tice + 0.25 * (271.2 - tice), 0.0)
    S["tiice2"] = np.where(cice > 0, tice + 0.75 * (271.2 - tice), 0.0)
    S.update(uustar=rng.uniform(0.03, 0.6, n), zorlo=rng.uniform(0.002, 0.3, n),
             zorll=rng.uniform(0.1, 150, n), zorli=np.full(n, 1.0), weasd=rng.uniform(0, 80, n),
             snowd=rng.uniform(0, 300, n), adjsfcdlw=rng.uniform(120, 420, n),
             adjsfcdsw=rng.uniform(0, 900, n), semis_wat=np.full(n, 0.97), semis_lnd=np.full(n, 0.95),
             semis_ice=np.full(n, 0.96), srflag=(t1 < 273.15).astype(float), tprcp=rng.uniform(0, 2e-3, n),
             u10m=rng.normal(0, 6, n), v10m=rng.normal(0, 6, n), tmpmin=np.full(n, 400.0),
             spfhmin=np.ones(n))
    S["adjsfcnsw"] = S["adjsfcdsw"] * rng.uniform(0.2, 0.94, n)
    S["weasd_lnd"] = land * S["weasd"]; S["snowd_lnd"] = land * S["snowd"]
    S.update(tsurf_lnd=S["tsfcl"], hflx_lnd=rng.normal(0.02, 0.05, n), evap_lnd=rng.uniform(-1e-6, 6e-5, n),
             qss_lnd=S["q1"] + 1e-3, gflx_lnd=rng.normal(0, 30, n), cmm_lnd=rng.uniform(0.005, 0.05, n),
             chh_lnd=rng.uniform(0.005, 0.05, n), t2mmp=t1 + 1, q2mp=S["q1"])
    S["ep1d_lnd"] = S["evap_lnd"] * 2.9e6
    return np.stack([S[k] for k in gs.FIELDS]).astype(np.float64)


def _write(path: Path, arr: np.ndarray) -> None:
    with open(path, "wb") as f:
        np.array([arr.shape[1], arr.shape[0]], dtype=np.int64).tofile(f)
        arr.tofile(f)


def _read(path: Path) -> np.ndarray:
    h = np.fromfile(path, dtype=np.int64, count=2)
    return np.fromfile(path, dtype=np.float64, offset=16).reshape(int(h[1]), int(h[0]))


_CONFIGS = {
    # GFS v17 (frac_grid, two-pass loop with a water model, sea spray, reduced drag)
    "v17": dict(frac_grid=1, ivegsrc=1, isot=1, sfc_z0_type=0, redrag=1, thsfc_loc=1, lseaspray=1,
                nstf_name1=2, kdt=2, lheatstrg=0, lssav=1, opt_diag=2, lsm_is_noahmp=1, nloop=2,
                delt=360, min_seaice=0.15, min_lakeice=0.15, h0facu=0.25, h0facs=0.25),
    # the other branches: masks, theta referenced to 1000 hPa, no spray, canopy heat storage
    "alt": dict(frac_grid=0, ivegsrc=1, isot=1, sfc_z0_type=0, redrag=0, thsfc_loc=0, lseaspray=0,
                nstf_name1=0, kdt=1, lheatstrg=1, lssav=1, opt_diag=2, lsm_is_noahmp=1, nloop=2,
                delt=360, min_seaice=0.15, min_lakeice=0.15, h0facu=0.25, h0facs=0.25),
}


def _gpu(columns: np.ndarray, cfg: dict, precision: str, dump: Path):
    cp = pytest.importorskip("cupy")
    st = gs.GfsSurfaceSettings(
        frac_grid=bool(cfg["frac_grid"]), ivegsrc=cfg["ivegsrc"], isot=cfg["isot"],
        sfc_z0_type=cfg["sfc_z0_type"], redrag=bool(cfg["redrag"]), thsfc_loc=bool(cfg["thsfc_loc"]),
        lseaspray=bool(cfg["lseaspray"]), nstf_name1=cfg["nstf_name1"], lheatstrg=bool(cfg["lheatstrg"]),
        h0facu=cfg["h0facu"], h0facs=cfg["h0facs"], min_seaice=cfg["min_seaice"],
        min_lakeice=cfg["min_lakeice"], opt_diag=cfg["opt_diag"], lsm_is_noahmp=bool(cfg["lsm_is_noahmp"]),
        precision=precision)
    n = columns.shape[1]
    g = gs.GfsSurface(n, st)
    g.S[...] = cp.asarray(columns, dtype=g.dtype)
    s0 = cp.asarray(columns, dtype=g.dtype)

    def land(surface, iteration):     # the reference's land stand-in: Noah-MP's answers, written in place
        m = (surface.view("dry") != 0) & (surface.view("flag_iter") != 0)
        for name in ("tsurf_lnd", "hflx_lnd", "evap_lnd", "ep1d_lnd", "qss_lnd", "gflx_lnd", "cmm_lnd", "chh_lnd"):
            v = surface.view(name); v[...] = cp.where(m, s0[gs.INDEX[name]], v)
        v = surface.view("tsfcl"); v[...] = cp.where(m, s0[gs.INDEX["tsurf_lnd"]], v)

    out = {}
    g.step(kdt=cfg["kdt"], delt=cfg["delt"], land=land,
           after_stage=lambda k: out.__setitem__(k, cp.asnumpy(g.S).astype(np.float64)))
    return out


def _reference(tmp: Path, columns: np.ndarray, cfg: dict) -> dict:
    if shutil.which("gfortran") is None or not os.environ.get("WOOF_CCPP_PHYSICS"):
        pytest.skip("needs gfortran and WOOF_CCPP_PHYSICS (the ccpp-physics 8b1a00854f physics tree)")
    exe = TOOL / "gs_ref_driver"
    if not exe.exists():
        subprocess.run(["bash", str(TOOL / "build.sh")], check=True, capture_output=True)
    _write(tmp / "in.bin", columns)
    (tmp / "cfg.txt").write_text("".join(f"{k} {v}\n" for k, v in cfg.items()))
    subprocess.run([str(exe), str(tmp / "in.bin"), str(tmp / "ref"), str(tmp / "cfg.txt")], check=True)
    return {k: _read(tmp / f"ref.{k:02d}.bin") for k in range(14)}


def _columns() -> np.ndarray:
    path = os.environ.get("WOOF_GFS_SURFACE_COLUMNS")
    return _read(Path(path)) if path else _synthetic_columns(2048)


@pytest.mark.parametrize("config", sorted(_CONFIGS))
def test_binary64_kernels_give_the_fortran_words_at_every_stage(tmp_path, config):
    pytest.importorskip("cupy")
    columns = _columns()
    ref = _reference(tmp_path, columns, _CONFIGS[config])
    gpu = _gpu(columns, _CONFIGS[config], "double", tmp_path)
    assert sorted(gpu) == sorted(ref)
    for k in sorted(ref):
        diff = [gs.FIELDS[f] for f in range(len(gs.FIELDS))
                if not np.array_equal(ref[k][f], gpu[k][f], equal_nan=True)]
        assert not diff, f"stage {k}: fields differ from the Fortran: {diff}"


def test_binary32_path_stays_inside_its_precision(tmp_path):
    pytest.importorskip("cupy")
    columns = _columns()
    cfg = _CONFIGS["v17"]
    ref = _reference(tmp_path, columns, cfg)[13]
    gpu = _gpu(columns, cfg, "single", tmp_path)[13]
    for name in ("dry", "wet", "icy", "islmsk", "flag_iter"):
        assert np.array_equal(ref[gs.INDEX[name]], gpu[gs.INDEX[name]]), name
    for name, tol in (("t2m", 1e-5), ("q2m", 1e-4), ("u10m", 1e-3), ("tsfc", 1e-5), ("hice", 1e-5),
                      ("tisfc", 1e-5), ("cd", 2e-3), ("cdq", 2e-3), ("uustar", 1e-3), ("ffmm", 1e-3)):
        r = ref[gs.INDEX[name]]; g = gpu[gs.INDEX[name]]
        ok = np.abs(r) < 1e30
        big = np.abs(r[ok]) > 1e-3 * np.abs(r[ok]).max()
        rel = np.abs(g[ok] - r[ok])[big] / np.abs(r[ok])[big]
        assert rel.max() < tol, (name, float(rel.max()))
