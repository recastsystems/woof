"""WOOF-RDA global_4dvar plan command.

It writes the execution plan of a global 4D-Var for the gfs_v17 suite (``execution_plan.json``, and in
``fullres_mgpu`` mode a partition manifest) and stops: this command runs no analysis, and WOOF has no run
command for the global engine in this release. Without ``--dry-run-plan`` it writes the plan and exits 3 with one
REFUSED line. The driver that runs a global analysis is ``woof_rda.engines.global_4dvar.native_15km_8gpu_4dvar``
(15 km, 8 cards; ran on the builder's 8 Dec build on 8x 96 GB cards; not yet rerun from the recast-woof-rda
wheel). The three planned modes, via ``--mode``:
  1. ``consumer_60km`` (1 card):
     ``global-60km`` (163,842 cells, dt=360s, 1h/3h/6h window) full coupled
     GFS v17 adjoint 4D-Var + multi-day GFS v17 forecast.
  2. ``fullres_mgpu`` (1|2|4|8 cards, NO incremental coarsening):
     Full-resolution GFS v17 coupled adjoint (e.g. 24 km / 30 km / 15 km)
     partitioned across ``--n-gpus`` via ``partition_mpas_mesh_for_da`` +
     ``ShmHaloExchanger`` around the MPAS-A dycore + strictly column-local
     GFS v17 physics (``WOOF_GFS_V17_ANALYTICAL_AD=1``).
  3. ``incremental_hybrid`` (8 cards):
     8-member ``60 km`` GFS v17 ensemble (1 GPU/member in parallel) ->
     ``60 km`` 3h-6h long-window coupled GFS v17 Hybrid 4D-Var
     (``B_static + B_ens``) -> spherical incremental projection onto ``15 km``
     or ``24 km`` outer globe -> 8-GPU GFS v17 multi-day forecast.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

from .gfs17_window_adapter import estimate_gfs17_window_memory

VALID_MODES = ("consumer_60km", "fullres_mgpu", "incremental_hybrid")

MESH_PRESETS: Dict[str, Dict[str, Any]] = {
    "global-60km": {"cells": 163842, "edges": 491520, "levels": 55, "dt_s": 360.0},
    "global-30km": {"cells": 655362, "edges": 1966080, "levels": 55, "dt_s": 180.0},
    "global-24km": {"cells": 1024002, "edges": 3072000, "levels": 55, "dt_s": 144.0},
    "global-15km": {"cells": 2621442, "edges": 7864320, "levels": 55, "dt_s": 90.0},
}


@dataclass
class GlobalGDAConfig:
    mode: str = "consumer_60km"
    n_gpus: int = 1
    inner_mesh: str = "global-60km"
    outer_mesh: str = "global-15km"
    grid_nc: Optional[str] = None
    init_nc: Optional[str] = None
    outer_grid_nc: Optional[str] = None
    outer_init_nc: Optional[str] = None
    obs_dir: Optional[str] = None
    out_dir: str = "./woof_gda_out"
    window_hours: float = 3.0
    dt_seconds: Optional[float] = None
    obs_interval_min: int = 30
    n_levels: int = 55
    chunk_cols: int = 2048
    max_iters: int = 8
    beta_ens: float = 0.5
    n_ens_members: int = 8
    L_h_km: float = 1000.0
    L_v_levels: float = 6.0
    huber_delta: float = 3.0
    analytical_ad: bool = True
    offload_ad: bool = False
    forecast_hours: int = 120
    dry_run_plan: bool = False


def build_execution_plan(cfg: GlobalGDAConfig) -> Dict[str, Any]:
    """Build a deterministic, CPU-only execution and memory plan for any of the 3 modes."""
    if cfg.mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {cfg.mode!r}; expected one of {VALID_MODES}")
    if cfg.n_gpus not in (1, 2, 4, 8):
        raise ValueError(f"--n-gpus must be one of 1, 2, 4, 8; got {cfg.n_gpus}")

    inner_preset = MESH_PRESETS.get(cfg.inner_mesh, MESH_PRESETS["global-60km"])
    outer_preset = MESH_PRESETS.get(cfg.outer_mesh, MESH_PRESETS["global-15km"])

    if cfg.mode == "consumer_60km":
        ad_mesh_name = cfg.inner_mesh
        ad_preset = inner_preset
        ad_gpus = 1
        uses_hybrid_ens = False
        uses_projector = False
        stages = [
            "stage1_load_60km_and_global_obs",
            "stage2_single_gpu_gfs_v17_4dvar_static_balanced_B",
            "stage3_write_60km_analysis_zero_shock",
            "stage4_single_gpu_gfs_v17_forecast",
        ]
    elif cfg.mode == "fullres_mgpu":
        ad_mesh_name = cfg.outer_mesh
        ad_preset = outer_preset
        ad_gpus = int(cfg.n_gpus)
        uses_hybrid_ens = False
        uses_projector = False
        stages = [
            f"stage1_partition_{ad_mesh_name}_across_{ad_gpus}_gpus_ring3",
            "stage2_mgpu_gfs_v17_4dvar_mpas_halo_plus_column_local_physics",
            "stage3_gather_owned_analysis_zero_shock",
            f"stage4_{ad_gpus}gpu_gfs_v17_forecast",
        ]
    else:  # incremental_hybrid
        ad_mesh_name = cfg.inner_mesh
        ad_preset = inner_preset
        ad_gpus = 1
        uses_hybrid_ens = True
        uses_projector = True
        stages = [
            f"stage1_parallel_{cfg.n_ens_members}x_{cfg.inner_mesh}_gfs_v17_ensemble_on_{cfg.n_gpus}_gpus",
            f"stage2_{cfg.inner_mesh}_long_window_gfs_v17_hybrid_4dvar_Bstatic_plus_Bens",
            f"stage3_spherical_incremental_projection_{cfg.inner_mesh}_to_{cfg.outer_mesh}_zero_shock",
            f"stage4_{cfg.n_gpus}gpu_{cfg.outer_mesh}_gfs_v17_forecast",
        ]

    dt_s = float(cfg.dt_seconds) if cfg.dt_seconds is not None else float(ad_preset["dt_s"])
    n_steps = max(1, int(round((float(cfg.window_hours) * 3600.0) / dt_s)))
    obs_stride = max(1, int(round((float(cfg.obs_interval_min) * 60.0) / dt_s)))
    obs_steps = list(range(0, n_steps + 1, obs_stride))
    if obs_steps[-1] != n_steps:
        obs_steps.append(n_steps)

    mem_est = estimate_gfs17_window_memory(
        cells=ad_preset["cells"],
        edges=ad_preset["edges"],
        levels=cfg.n_levels,
        nsteps=n_steps,
        chunk_cols=cfg.chunk_cols,
        analytical_ad=cfg.analytical_ad,
        offload=cfg.offload_ad,
        keep_ad_gpu=not cfg.offload_ad,
        n_gpus=ad_gpus,
    )

    return {
        "engine": "WOOF-RDA global_4dvar",
        "physics_suite": "gfs_v17",
        "analytical_ad_env": "WOOF_GFS_V17_ANALYTICAL_AD=1" if cfg.analytical_ad else "default",
        "mode": cfg.mode,
        "n_gpus_total": int(cfg.n_gpus),
        "ad_mesh": ad_mesh_name,
        "ad_gpus": ad_gpus,
        "outer_mesh": cfg.outer_mesh if uses_projector else ad_mesh_name,
        "window_hours": float(cfg.window_hours),
        "dt_seconds": dt_s,
        "n_steps": n_steps,
        "obs_steps": obs_steps,
        "uses_hybrid_ens": uses_hybrid_ens,
        "beta_ens": float(cfg.beta_ens) if uses_hybrid_ens else 0.0,
        "uses_incremental_projector": uses_projector,
        "stages": stages,
        "memory_estimate": mem_est,
        "config": asdict(cfg),
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> GlobalGDAConfig:
    p = argparse.ArgumentParser(
        prog="python -m woof_rda.engines.global_4dvar.cli",
        description="WOOF-RDA global_4dvar Inner-Physics GFS v17 Long-Window Global 4D-Var",
    )
    p.add_argument("--mode", choices=VALID_MODES, default="consumer_60km")
    p.add_argument("--n-gpus", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--inner-mesh", choices=tuple(MESH_PRESETS.keys()), default="global-60km")
    p.add_argument("--outer-mesh", choices=tuple(MESH_PRESETS.keys()), default="global-15km")
    p.add_argument("--grid-nc", type=str, default=None)
    p.add_argument("--init-nc", type=str, default=None)
    p.add_argument("--outer-grid-nc", type=str, default=None)
    p.add_argument("--outer-init-nc", type=str, default=None)
    p.add_argument("--obs-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, default="./woof_gda_out")
    p.add_argument("--window-hours", type=float, default=3.0)
    p.add_argument("--dt-seconds", type=float, default=None)
    p.add_argument("--obs-interval-min", type=int, default=30)
    p.add_argument("--n-levels", type=int, default=55)
    p.add_argument("--chunk-cols", type=int, default=2048)
    p.add_argument("--max-iters", type=int, default=8)
    p.add_argument("--beta-ens", type=float, default=0.5)
    p.add_argument("--n-ens-members", type=int, default=8)
    p.add_argument("--lh-km", type=float, default=1000.0)
    p.add_argument("--lv-levels", type=float, default=6.0)
    p.add_argument("--huber-delta", type=float, default=3.0)
    p.add_argument("--no-analytical-ad", action="store_true")
    p.add_argument("--offload-ad", action="store_true")
    p.add_argument("--forecast-hours", type=int, default=120)
    p.add_argument("--dry-run-plan", action="store_true", help="Print CPU-only execution and memory plan and exit")

    ns = p.parse_args(argv)
    return GlobalGDAConfig(
        mode=ns.mode,
        n_gpus=ns.n_gpus,
        inner_mesh=ns.inner_mesh,
        outer_mesh=ns.outer_mesh,
        grid_nc=ns.grid_nc,
        init_nc=ns.init_nc,
        outer_grid_nc=ns.outer_grid_nc,
        outer_init_nc=ns.outer_init_nc,
        obs_dir=ns.obs_dir,
        out_dir=ns.out_dir,
        window_hours=ns.window_hours,
        dt_seconds=ns.dt_seconds,
        obs_interval_min=ns.obs_interval_min,
        n_levels=ns.n_levels,
        chunk_cols=ns.chunk_cols,
        max_iters=ns.max_iters,
        beta_ens=ns.beta_ens,
        n_ens_members=ns.n_ens_members,
        L_h_km=ns.lh_km,
        L_v_levels=ns.lv_levels,
        huber_delta=ns.huber_delta,
        analytical_ad=not ns.no_analytical_ad,
        offload_ad=ns.offload_ad,
        forecast_hours=ns.forecast_hours,
        dry_run_plan=ns.dry_run_plan,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    cfg = _parse_args(argv)
    plan = build_execution_plan(cfg)

    if cfg.dry_run_plan:
        print(json.dumps(plan, indent=2))
        return 0

    if not cfg.grid_nc or not cfg.init_nc:
        print("ERROR: --grid-nc and --init-nc are required for live execution (or pass --dry-run-plan).", file=sys.stderr)
        return 2

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "execution_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    if cfg.analytical_ad:
        os.environ["WOOF_GFS_V17_ANALYTICAL_AD"] = "1"

    # Live GPU execution routing (strictly deferred so CPU-only --dry-run-plan & unit tests never touch CUDA)
    if cfg.mode == "fullres_mgpu" and cfg.n_gpus > 1:
        from woof_rda.engines.fourdvar.distributed_4dvar import partition_mpas_mesh_for_da
        part_info = partition_mpas_mesh_for_da(cfg.grid_nc, cfg.init_nc, cfg.n_gpus, ring_depth=3)
        (out_dir / "partition_manifest.json").write_text(
            json.dumps({"n_ranks": cfg.n_gpus, "keys": sorted(part_info.keys())}, indent=2),
            encoding="utf-8",
        )

    print(
        f"[WOOF-RDA global_4dvar] mode={cfg.mode} ad_mesh={plan['ad_mesh']} ad_gpus={plan['ad_gpus']} "
        f"window={cfg.window_hours}h ({plan['n_steps']} steps @ dt={plan['dt_seconds']}s) "
        f"est_peak_vram={plan['memory_estimate']['peak_vram_per_gpu_gib']} GiB/GPU"
    )
    print(f"REFUSED (rc=3): this command writes a plan only ({out_dir / 'execution_plan.json'}); "
          "the global engine has no run command in this release", file=sys.stderr)
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
