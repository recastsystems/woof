"""Compiled WRF dycore coverage required on the CPU and card battery legs."""

DYCORE_PARITY_FILES = {
    "tests/test_advect_wrf471_parity.py",
    # The HRRR fork (WRFV3.9) module_advect_em at vert_order 5: the same
    # compiled-routine comparison against the fork operational HRRR runs.
    "tests/test_advect_wrf_legacy_parity.py",
    "tests/test_smallstep_bookkeeping_wrf471_parity.py",
    "tests/test_smallstep_horizontal_wrf471_parity.py",
    "tests/test_smallstep_vertical_wrf471_parity.py",
    "tests/test_bigstep_coupling_wrf471_parity.py",
    "tests/test_bigstep_momentum_wrf471_parity.py",
    "tests/test_bigstep_prep_wrf471_parity.py",
    "tests/test_bigstep_rk_wrf471_parity.py",
    "tests/test_diff6_wrf471_parity.py",
    "tests/test_deformation_wrf471_parity.py",
    "tests/test_horizontal_diffusion_wrf471_parity.py",
    "tests/test_vertical_diffusion_wrf471_parity.py",
    "tests/test_constant_diffusion_wrf471_parity.py",
    "tests/test_diffusion_drivers_wrf471_parity.py",
}

DYCORE_CPU_FILES = DYCORE_PARITY_FILES | {"tests/test_smallstep_oracle_contract.py"}

# These tests reach CUDA through oracle launch adapters. Their own lazy
# imports preserve CPU fixture checks, so the shard gate verifies both the
# imported adapter and its CuPy use rather than requiring a device import
# in the test module itself.
DEVICE_ORACLE_IMPORTS = {
    "tests/test_advect_wrf471_parity.py": "woof.verify.advect_oracle",
    "tests/test_advect_wrf_legacy_parity.py": "woof.verify.advect_oracle",
    "tests/test_smallstep_bookkeeping_wrf471_parity.py": "woof.verify.smallstep_bookkeeping_oracle",
    "tests/test_smallstep_horizontal_wrf471_parity.py": "woof.verify.smallstep_horizontal_oracle",
    "tests/test_smallstep_vertical_wrf471_parity.py": "woof.verify.smallstep_vertical_oracle",
    "tests/test_bigstep_coupling_wrf471_parity.py": "woof.verify.bigstep_coupling_oracle",
    "tests/test_bigstep_momentum_wrf471_parity.py": "woof.verify.bigstep_momentum_oracle",
    "tests/test_bigstep_prep_wrf471_parity.py": "woof.verify.bigstep_prep_oracle",
    "tests/test_bigstep_rk_wrf471_parity.py": "woof.verify.bigstep_rk_oracle",
    "tests/test_diff6_wrf471_parity.py": "woof.verify.diffusion_oracle",
    "tests/test_constant_diffusion_wrf471_parity.py": "woof.verify.diffusion_oracle",
    "tests/test_deformation_wrf471_parity.py": "deformation_compare",
    "tests/test_horizontal_diffusion_wrf471_parity.py": "horizontal_compare",
    # gfs_v17 (3.0.8): the device members run the engine module on the card against the pinned
    # ccpp-physics Fortran; the module imports cupy at module scope.
    "tests/test_gfs_radiation.py": "woof.core.gfs_radiation",
    "tests/test_satmedmf_gfsv17.py": "woof.core.satmedmf",
    # the gfs_v17 whole-step twins on real columns (WOOF_GFS_V17_POOL): run_columns opens the card.
    "tests/test_ad_gfs_v17_step.py": "woof.ad.gfs_v17.columns",
}


def adapter_path(module: str) -> str:
    if module.startswith("woof."):
        return module.replace(".", "/") + ".py"
    return "tools/wrf_diffusion_oracle/" + module + ".py"
