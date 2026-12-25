"""The analysis file and the corrected boundaries of a 4dvar cycle, written the same way on one card and on several.

A split run gathers its endpoint onto rank 0 and hands it to ``WholeMeshWriter``, which gives the one-card writers the
whole mesh. Both routes therefore apply the same limits on increments and hydrometeors, write graupel number and
volume that agree with the analysed graupel, and correct the same soil layers.
"""
from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any, Dict, Mapping, Optional

import cupy as cp
import netCDF4 as nc
import numpy as np

from ..surface_pressure import write_surface_pressure
from ..two_metre_record import write_two_metre_record
from .compiled_hrrrv5_model import (
    TEMPO_SCALARS,
    RegionalCompiledHrrrv5Model,
    load_earth_mesh,
    wind_projection_tables,
)
from .inner_physics_model import InnerPhysicsCompiledHrrrv5Model
from .obs_and_b_gpu import write_trajectory_endpoint_to_init_nc


def write_analysis(
    model: Any,
    endpoint_opt: Mapping[str, cp.ndarray],
    endpoint_bg: Mapping[str, cp.ndarray],
    *,
    init_nc: Path,
    bg_end_nc: Path,
    out_nc: Path,
    stamp: str,
    write_mode: str,
    use_mo_surface: bool,
    update_surface_diags: bool,
) -> Dict[str, Any]:
    """Write the analysis valid at the window's end. ``model`` is the one-card model or a ``WholeMeshWriter``."""
    out_nc = Path(out_nc)
    if write_mode != "direct":
        stats = model.write_incremental_analysis_to_nc(
            endpoint_opt, endpoint_bg, init_nc, bg_end_nc, out_nc, stamp, update_diagnostics=update_surface_diags
        )
        with nc.Dataset(str(out_nc), "r+") as da:
            write_surface_pressure(da)
        write_two_metre_record(out_nc)
        return stats
    tmp_t = out_nc.with_name(f"._tmp_dir_{out_nc.name}")
    shutil.copy2(init_nc, tmp_t)
    with nc.Dataset(str(bg_end_nc), "r") as dh, nc.Dataset(str(tmp_t), "r+") as di:
        for vn in dh.variables:
            if vn in di.variables and dh[vn].shape == di[vn].shape and "Time" in dh[vn].dimensions:
                di[vn][:] = dh[vn][:]
        for vn in ("ng", "qngraupel", "volg", "qvolg"):
            if vn in di.variables and vn not in dh.variables:
                di[vn][:] = 0.0                      # not the older start file's: the writer fills it
    stats = write_trajectory_endpoint_to_init_nc(model, endpoint_opt, tmp_t, out_nc, stamp)
    tmp_t.unlink(missing_ok=True)
    if use_mo_surface or update_surface_diags:
        stats.update(
            model.write_surface_soil_to_nc(
                out_nc, endpoint_opt, bg_state_pad=endpoint_bg, update_diagnostics=update_surface_diags
            )
        )
    with nc.Dataset(str(out_nc), "r+") as da:
        write_surface_pressure(da)
    write_two_metre_record(out_nc)
    return stats


def write_corrected_boundaries(
    lbc_dir: Path, out_dir: Path, du_edge: np.ndarray, dth: np.ndarray, dqv: np.ndarray, s1_cfg: Mapping[str, Any]
) -> Path:
    """Copy the boundary files with the synoptic correction of stage 1 added, fading with lead time.

    ``du_edge`` is (levels, edges); ``dth`` and ``dqv`` are (levels, cells).
    """
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    du_e_c = np.clip(du_edge.T, -s1_cfg["lbc_clip_u_ms"], s1_cfg["lbc_clip_u_ms"]).astype(np.float32)
    dth_c = np.clip(dth.T, -s1_cfg["lbc_clip_th_K"], s1_cfg["lbc_clip_th_K"]).astype(np.float32)
    dqv_c = np.clip(dqv.T, -s1_cfg["lbc_clip_qv_kgkg"], s1_cfg["lbc_clip_qv_kgkg"]).astype(np.float32)
    decays = list(s1_cfg.get("lbc_time_decay", [1.0, 0.85, 0.70, 0.55]))
    for idx, src_f in enumerate(sorted(Path(lbc_dir).glob("lbc.*.nc"))):
        dst_f = out_dir / src_f.name
        shutil.copy2(src_f, dst_f)
        dec = float(decays[min(idx, len(decays) - 1)]) if decays else 0.0
        if dec > 0.0:
            with nc.Dataset(str(dst_f), "r+") as dl:
                dl["lbc_u"][0] = np.asarray(dl["lbc_u"][0], np.float32) + np.float32(dec) * du_e_c
                dl["lbc_theta"][0] = np.asarray(dl["lbc_theta"][0], np.float32) + np.float32(dec) * dth_c
                dl["lbc_qv"][0] = np.clip(
                    np.asarray(dl["lbc_qv"][0], np.float32) + np.float32(dec) * dqv_c, 1e-7, 0.035
                )
    return out_dir


class WholeMeshWriter:
    """What the one-card analysis writers read from a model, for a whole-mesh state gathered from several cards."""

    write_incremental_analysis_to_nc = InnerPhysicsCompiledHrrrv5Model.write_incremental_analysis_to_nc
    write_surface_soil_to_nc = InnerPhysicsCompiledHrrrv5Model.write_surface_soil_to_nc
    _pad_state_dict = RegionalCompiledHrrrv5Model._pad_state_dict

    def __init__(self, grid_nc: Path, init_nc: Path, *, apply_lbcs: bool) -> None:
        from woof.hex.driver import load_mpas_vertical_grid

        self.init_template_nc = Path(init_nc)
        self.mesh = load_earth_mesh(grid_nc, init_nc)
        native = load_mpas_vertical_grid(self.init_template_nc, self.mesh, allow_regional_sentinels=True)
        self.vertical = native.vertical_grid
        self.terrain = native.terrain_metrics
        self.scalar_names = TEMPO_SCALARS
        self.n_scalars = len(TEMPO_SCALARS)
        self.n_cells = int(self.mesh.n_cells)
        self.n_edges = int(self.mesh.n_edges)
        self.n_cells_pad = self.n_cells + 1
        self.n_edges_pad = self.n_edges + 1
        self.nz = int(self.vertical.zz.shape[0])

        with nc.Dataset(str(init_nc), "r") as ds:
            ds.set_auto_maskandscale(False)
            env = np.asarray(ds["edgeNormalVectors"][:], np.float64) if "edgeNormalVectors" in ds.variables else None
            tables = wind_projection_tables(
                np.asarray(ds["latCell"][:], np.float64),
                np.asarray(ds["lonCell"][:], np.float64),
                np.asarray(ds["coeffs_reconstruct"][:], np.float64),
                np.asarray(ds["edgesOnCell"][:], np.int64),
                np.asarray(ds["nEdgesOnCell"][:], np.int64),
                np.asarray(ds["cellsOnEdge"][:], np.int64),
                env,
                self.n_edges,
                None if env is not None else self.mesh.arrays["angleEdge"],
            )
            land = np.asarray(ds["landmask"][:], np.float32).ravel() if "landmask" in ds.variables else None
            keep = {}
            for name, n in (("bdyMaskCell", self.n_cells), ("bdyMaskEdge", self.n_edges)):
                keep[name] = np.ones((n + 1,), dtype=np.float32)
                keep[name][n] = 0.0
                if apply_lbcs and name in ds.variables:
                    keep[name][:n] = np.asarray(ds[name][:], np.int32).ravel() == 0
        self._eoc, self._we, self._wn = tables["eoc"], tables["we"], tables["wn"]
        self.coe_c0_d, self.coe_c1_d = cp.asarray(tables["c0"]), cp.asarray(tables["c1"])
        self.w0_e_d, self.w1_e_d = cp.asarray(tables["w0"]), cp.asarray(tables["w1"])
        self.cell_keep_d = cp.asarray(keep["bdyMaskCell"])
        self.edge_keep_d = cp.asarray(keep["bdyMaskEdge"])
        self.landmask_d = cp.asarray(land if land is not None else np.ones((self.n_cells,), dtype=np.float32))

    def state(self, gathered: Mapping[str, np.ndarray], diagnosed: Optional[Mapping[str, np.ndarray]]) -> Dict[str, Any]:
        """A gathered endpoint in the layout the writers read, with its 2 m and 10 m fields."""
        out: Dict[str, Any] = self._pad_state_dict(gathered)
        for k in ("tskin", "tsoil"):
            out[k] = cp.asarray(np.asarray(gathered[k], dtype=np.float32))
        out["diagnosed"] = diagnosed
        return out

    def diagnose_surface_2m10m(self, state: Mapping[str, Any]):
        d = state["diagnosed"]
        return (*(cp.asarray(d[k]) for k in ("t2m", "q2m", "u10", "v10")), {})

    def edge_to_cell_uv(self, u_edge_pad: cp.ndarray):
        ue = cp.asnumpy(u_edge_pad)
        u = np.zeros((self.nz, self.n_cells), dtype=np.float32)
        v = np.zeros_like(u)
        for j in range(self._eoc.shape[1]):
            uj = ue[:, self._eoc[:, j]]
            u += self._we[:, j] * uj
            v += self._wn[:, j] * uj
        return u, v
