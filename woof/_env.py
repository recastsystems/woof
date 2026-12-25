"""Setting names: ``WOOF_*`` is the spelling, ``GPUWM_*`` still works.

The engine was published as ArWen, whose settings were spelled ``GPUWM_*``.
Every setting the Python side reads is spelled ``WOOF_*`` now.  So that no
existing script or shell profile breaks, :func:`apply` runs once when
``woof`` is imported and copies an old ``GPUWM_X`` onto ``WOOF_X`` when
``WOOF_X`` is not set.

A few names are read by the native (Rust) programs themselves, which keep
their spelling so their bytes do not change.  For those the direction is the
other way: a ``WOOF_X`` setting is copied onto the ``GPUWM_X`` name the
program reads, so both spellings reach it.
"""
from __future__ import annotations

import os

#: Settings a native program reads under its own name.
NATIVE_NAMES = frozenset({
    'GPUWM_ADVECTION_RECIPROCAL',
    'GPUWM_AD_MODE',
    'GPUWM_AEROSOL_GRID_THREADS',
    'GPUWM_BOULAC_COLUMN_HEAT',
    'GPUWM_BOUNDARY_ROWS',
    'GPUWM_CAM_FAST',
    'GPUWM_CAPTURE_DIR',
    'GPUWM_CAPTURE_STEPS',
    'GPUWM_CASE_DATA_ROOT',
    'GPUWM_COLUMN_R8_STRICT',
    'GPUWM_COMPANION_BANK',
    'GPUWM_COMPANION_BANK_READERS',
    'GPUWM_CUB_NAMESPACE',
    'GPUWM_DENG_FAST',
    'GPUWM_DYCORE_FAST_ACOUSTIC',
    'GPUWM_DYCORE_FAST_ADVECTION',
    'GPUWM_DYCORE_FAST_DEFORMATION',
    'GPUWM_DYCORE_FAST_SLOW',
    'GPUWM_EARTH2_TEST_PYTHON',
    'GPUWM_ENGINE_VERSION',
    'GPUWM_EXTREME_INTERVAL_SECONDS',
    'GPUWM_FETCH_LOCK_TIMEOUT_S',
    'GPUWM_FETCH_NO_IDLE_CONNECTIONS',
    'GPUWM_FIRE_INDICES_V1',
    'GPUWM_FIRE_OBSERVATIONS',
    'GPUWM_FWD_SPEED',
    'GPUWM_G4_CORE_LOG10',
    'GPUWM_G4_CORE_LOG10F',
    'GPUWM_GEOG_SEAM_REPAIR',
    'GPUWM_GFDLETA_GLIBC243',
    'GPUWM_GFDLETA_STRICT',
    'GPUWM_GFS_BRIDGE_THREADS',
    'GPUWM_GFS_CANOPY_WATER',
    'GPUWM_GFS_HYDROMETEORS',
    'GPUWM_GFS_ICE_THICKNESS',
    'GPUWM_GFS_SNOW_CONVENTION',
    'GPUWM_GLIBC_LIBM64_CUH',
    'GPUWM_GLIBC_TRIG_FLT32_CUH',
    'GPUWM_GLOBE_ZLIB',
    'GPUWM_GRIB1_BRIDGE_THREADS',
    'GPUWM_GRID_LABEL',
    'GPUWM_GRID_NAME',
    'GPUWM_HAIL_ORACLE_MUTATION',
    'GPUWM_HIGHRES_DEM_CACHE',
    'GPUWM_HIP_PORTABLE_H',
    'GPUWM_HISTORY_COMPRESSION',
    'GPUWM_HISTORY_COMPRESSION_LEVEL',
    'GPUWM_HISTORY_COMPRESSION_THREADS',
    'GPUWM_HISTORY_PRESET',
    'GPUWM_HORDER',
    'GPUWM_HOST_RATES',
    'GPUWM_HYDROFABRIC_REV',
    'GPUWM_HYDRO_WORLD_TILES',
    'GPUWM_INITIAL_CONDITION_CYCLE',
    'GPUWM_INITIAL_CONDITION_SOURCE',
    'GPUWM_INITIAL_FORECAST_LEAD_HOURS',
    'GPUWM_KEPS_COLUMN_HEAT',
    'GPUWM_KF_CLOSED_HEAT_CUH',
    'GPUWM_KF_OLD_STRICT',
    'GPUWM_LAKE_SUPPORT',
    'GPUWM_LAM_ORACLE_DIR',
    'GPUWM_LAUNCH_BOUNDS',
    'GPUWM_LOGICAL_WARP_SIZE',
    'GPUWM_MAPPED_ENGINE',
    'GPUWM_MAPPED_ENGINE_LANES',
    'GPUWM_MAPPED_ENGINE_MEMORY_BUDGET_BYTES',
    'GPUWM_MAPPED_ENGINE_THREADS',
    'GPUWM_MC_STRICT',
    'GPUWM_MESH_PROFILE',
    'GPUWM_MODEL_GAUNTLET_STAGING',
    'GPUWM_MODEL_LABEL',
    'GPUWM_MPAS_PUBLISHED_GRID',
    'GPUWM_MPAS_REBUILT_GRID',
    'GPUWM_MSKF_FAST',
    'GPUWM_MSKF_NO_AEROSOL',
    'GPUWM_MUTATE_MOIST_N2_FORCE_DRY',
    'GPUWM_MYNN_RADIATION_CLOUD',
    'GPUWM_NBM_NOW_UNIX',
    'GPUWM_NBM_SNOW_RATIO_DIR',
    'GPUWM_NBM_SNOW_RATIO_WAIT',
    'GPUWM_NEST_FAST_INTERP',
    'GPUWM_NEXTGEN_RESERVOIRS_CUH',
    'GPUWM_NEXTGEN_RESERVOIR_STRICT',
    'GPUWM_NOAHMP_ATAN_GLIBC243',
    'GPUWM_NOAHMP_MELT_RESET_ESAT',
    'GPUWM_NOAHMP_NIGHT_AGE',
    'GPUWM_NO_HADV',
    'GPUWM_NO_LOCAL_GPU',
    'GPUWM_NPMATH_SWEEP',
    'GPUWM_NUMERICS',
    'GPUWM_OPEN_PD_FCT',
    'GPUWM_OWN_WIDTHS',
    'GPUWM_PBL_AIR_DENSITY',
    'GPUWM_PBL_COLUMN_WATER',
    'GPUWM_PBL_SURFACE_FLUX',
    'GPUWM_PORTABLE_LIBM64_CUH',
    'GPUWM_PREPARATION_EOS',
    'GPUWM_PREP_THREADS',
    'GPUWM_QNSE_STRICT',
    'GPUWM_RAIN_RELOCATION_CARRY',
    'GPUWM_RAIN_RELOCATION_CARRY_000',
    'GPUWM_RAIN_RELOCATION_CARRY_0001',
    'GPUWM_REFC_NOTE',
    'GPUWM_REMAP_CACHE',
    'GPUWM_REMAP_CACHE_DIR',
    'GPUWM_RENDER_NETCDF4_DEFLATE',
    'GPUWM_RETAIN_SUBNORMALS',
    'GPUWM_RRTMGP_FAST_FLOAT',
    'GPUWM_RRTMG_FAST',
    'GPUWM_RUC_CANOPY_DRIP',
    'GPUWM_RUC_DRAINAGE',
    'GPUWM_RUC_GROUND_COVER',
    'GPUWM_RUC_GROUND_VAPOUR',
    'GPUWM_RUC_HEAT_BOOKS',
    'GPUWM_RUC_LEAF_TRANSPIRATION',
    'GPUWM_RUC_LEVEL_HEAT',
    'GPUWM_RUC_SNOW_BOOKS',
    'GPUWM_RUC_SNOW_CLOSURE',
    'GPUWM_RUC_SNOW_V461',
    'GPUWM_RUC_SOIL_BOOKS',
    'GPUWM_RUC_SPP',
    'GPUWM_RW_FETCH',
    'GPUWM_RW_ZARR_WHOLE_CHUNKS',
    'GPUWM_RW_ZARR_WORKERS',
    'GPUWM_SATMEDMF_HOST',
    'GPUWM_SEAICE_OPTIONS',
    'GPUWM_SFCLAY_DX2D',
    'GPUWM_SFCLAY_TOFD',
    'GPUWM_SFIRE_LIBM_CUH',
    'GPUWM_SFIRE_PHYS_CUH',
    'GPUWM_SFIRE_RENDERER_CONTROL_BIN',
    'GPUWM_SLAB_STRICT',
    'GPUWM_SMAG_DIRECT_W_REFERENCE',
    'GPUWM_SMAG_INDEX32',
    'GPUWM_SMAG_W_STRESS_CACHE',
    'GPUWM_SNOW_SINCE',
    'GPUWM_SNOW_WRF461',
    'GPUWM_SOILPROP_WRF461',
    'GPUWM_SOUNDINGS_RENDERER',
    'GPUWM_STATIC_LANE1_GOLDENS',
    'GPUWM_STATIC_PARITY_GEOG',
    'GPUWM_STATIC_SEAM_PANIC_CHILD',
    'GPUWM_STATIC_WPS32_OUTPUT',
    'GPUWM_STRICT',
    'GPUWM_TERRAIN_AUTHORITY',
    'GPUWM_TERRAIN_AUTHORITY_SHA256',
    'GPUWM_TERRAIN_POLICY',
    'GPUWM_THETA_M',
    'GPUWM_THETA_OFFSET',
    'GPUWM_THOMPSON_TABLES_CUH',
    'GPUWM_URBAN_GROUND_WATER_480',
    'GPUWM_URBAN_ROOT_UPTAKE_480',
    'GPUWM_USE_THETA_M',
    'GPUWM_VERSION',
    'GPUWM_W64_DEFINED',
    'GPUWM_WAVES_DATA_REV',
    'GPUWM_WDM_COMMON_CUH',
    'GPUWM_WDM_SHARED_CUH',
    'GPUWM_WENO_MOM',
    'GPUWM_WENO_SCALAR',
    'GPUWM_WIND480_FAST',
    'GPUWM_WIND_FAST',
    'GPUWM_WPS_GEOG',
    'GPUWM_WPS_SMOOTH_ORACLE',
    'GPUWM_WRF_CFL_PROBE',
    'GPUWM_WRF_EXACT',
    'GPUWM_WRF_EXACT_C_ADVECTION',
    'GPUWM_WRF_EXACT_C_BIGSTEP',
    'GPUWM_WRF_EXACT_C_DIFFUSION',
    'GPUWM_WRF_EXACT_DIFFUSION',
    'GPUWM_WRF_EXACT_D_DIAGNOSTICS',
    'GPUWM_WRF_GLIBC',
})

#: Settings hex's compiled helpers read under their GPUWM_HEX_ name, which the folded Python reads as WOOF_HEX_: the
#: history writer's O_DIRECT driver (libhex_history_deflate.so) and the physics pool reader (rw_mpas_physics_pool).
#: The helpers ship built in the hex helper archive, so the rename never read their sources and NATIVE_NAMES lacks
#: them.  THE BREAKAGE: WOOF_HEX_HISTORY_DIRECT_QUEUE_MIB=8 never reached the driver, which kept its 1024 MiB pool
#: (components/hex/tests/test_history_direct.py: a 92 MiB peak against the 8 MiB asked for).  apply() copies each
#: WOOF_HEX_ setting onto the name the helper reads; an old GPUWM_HEX_ spelling reaches the Python side as before.
#: The last five are read by ``woof hex hillclimb`` itself.
HEX_NATIVE_NAMES = frozenset({
    'GPUWM_HEX_HISTORY_DIRECT_EXTEND_MIB',
    'GPUWM_HEX_HISTORY_DIRECT_MIN_KIB',
    'GPUWM_HEX_HISTORY_DIRECT_QUEUE_MIB',
    'GPUWM_HEX_HISTORY_DIRECT_SMALL_MIB',
    'GPUWM_HEX_HISTORY_DIRECT_WRITES',
    'GPUWM_HEX_POOL_DIRECT_READS',
    'GPUWM_HEX_POOL_FIELD_THREADS',
    'GPUWM_HEX_HILLCLIMB_RDA_PYTHON',
    'GPUWM_HEX_HILLCLIMB_RDA_PYTHONPATH',
    'GPUWM_HEX_HILLCLIMB_TRAIN_POOL',
    'GPUWM_HEX_WOOF_RDA',
    'GPUWM_HEX_WOOF_RDA_PYTHON',
})

_OLD, _NEW = "GPUWM_", "WOOF_"


def apply(environ=None) -> None:
    env = os.environ if environ is None else environ
    for key in [k for k in env if k.startswith(_OLD)]:
        if key in NATIVE_NAMES:
            continue
        env.setdefault(_NEW + key[len(_OLD):], env[key])
    for key in [k for k in env if k.startswith("HEXCORE_")]:
        env.setdefault(_NEW + "HEX_" + key[len("HEXCORE_"):], env[key])
    for name in NATIVE_NAMES | HEX_NATIVE_NAMES:
        twin = _NEW + name[len(_OLD):]
        if twin in env:
            env[name] = env[twin]
    # A setting that kept its GPUWM_ spelling in the code is reached by its
    # WOOF_ spelling too.
    for key in [k for k in env if k.startswith(_NEW) and not k.startswith(_NEW + "HEX_")]:
        env.setdefault(_OLD + key[len(_NEW):], env[key])
