"""Every hand-written fast or fused form in woof: what it replaces, when it runs, and which test proves it.

A fast form is a second copy of a scheme's arithmetic: a kernel that joins several, a binary32 rewrite, a text patch over a
kernel, a coarser math library.  THE BREAKAGE THIS PREVENTS (found 21 Dec 2026, before 3.0.20): the default fused MYNN plume
kernel left out two pieces of WRF's code (a boundary layer 4 to 11 m deeper after an hour), the fused longwave read one
wrong edge (up to 0.7 W/m2 of outgoing longwave), the fused shortwave dropped a thin-layer branch (the sun 0.004 W/m2 low
in seven columns of eight) and the packed scalars skipped a ring of cells.  Each had a test, and each test passed: its
columns never took the part that was missing, or its allowance was wider than the fault.

``tests/test_every_fast_form_is_proven.py`` finds the forms in the source by itself and holds this table to them.  To add
one: name it here with its proof.  A proof is one of

``words``    the test compares the two forms bit for bit on inputs that take its branches;
``columns``  the test runs both forms on ``tests/fast_form_columns.py``'s columns and judges the difference by size and by
             one-sided shift against what one bit in the inputs does (``faults``);
``native``   the test holds the fast form to numbers native WRF, UFS or the upstream code wrote.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Form:
    holds: tuple[str, ...]          # the files (from gpuwm/), kernels and switches this row answers for
    replaces: str
    runs: str                       # "plain": a run nobody told anything; "scheme": whenever its scheme runs; "asked"
    proof: tuple[tuple[str, str], ...] = ()     # (kind, "test_file.py::test_function")
    open: str = ""                  # what is not proven yet; only a form that must be asked for may have one


SUITE = ("columns", "test_suite_physics_fast_columns_gpu.py::test_the_fast_physics_is_the_ordinary_physics")
SCHEME = ("columns", "test_scheme_fast_columns_gpu.py::test_the_plain_form_is_the_form_it_replaces")
MICRO = ("columns", "test_microphysics_fast_columns_gpu.py::test_the_fast_form_is_the_ordinary_scheme")
#: The plain run against the strict one, process against process: everything the numerics mode chooses at once.
MODES = ("columns", "test_scheme_fast_columns_gpu.py::test_a_plain_run_is_the_strict_one")
MICRO_MODES = ("columns", "test_microphysics_fast_columns_gpu.py::test_a_plain_run_is_the_strict_one")
MYNN = ("columns", "test_mynn_fast_columns_gpu.py::test_the_fast_form_is_the_ordinary_scheme")
STEP = ("columns", "test_dynamics_fast_forms_gpu.py::test_the_fused_step_is_the_ordinary_step")
MIXING = ("columns", "test_dynamics_fast_forms_gpu.py::test_the_fused_mixing_is_the_ordinary_mixing")
LONGWAVE_SHORTWAVE = ("columns", "test_rrtmg_fast_columns_gpu.py::test_the_fast_kernels_give_the_ordinary_fluxes")
RRTMGP = ("columns", "test_rrtmgp_fast_columns_gpu.py::test_the_fused_kernels_give_the_ordinary_fluxes")
words = lambda *tests: tuple(("words", t) for t in tests)
native = lambda *tests: tuple(("native", t) for t in tests)

FORMS = {
    # -- the dynamics ----------------------------------------------------------------------------------------------
    "dycore kernels": Form(
        ("core/dycore_fast.py", "core/kernels/dycore_slow_fast.cu", "core/kernels/eos_fast.cu",
         "core/kernels/pd_advection_fast.cu", "core/kernels/smag_deform_fast.cu", "advance_mu_th_msf_fast",
         "advance_w_phi_msf_fast", "GPUWM_DYCORE_FAST_ACOUSTIC", "GPUWM_DYCORE_FAST_ADVECTION",
         "GPUWM_DYCORE_FAST_DEFORMATION", "GPUWM_DYCORE_FAST_SLOW", "WOOF_REGIONAL_DYCORE_FAST"),
        "advection.cu, acoustic.cu, dycore.cu and smag2d.cu, one operator a launch", "plain", (STEP, MIXING)),
    "WOOF-ArWen+ advection": Form(("core/arwen_plus_advection.py", "ARWEN_PLUS_ADVECTION"),
                             "the momentum and scalar flux divergences of advection.cu", "plain", (STEP,)),
    "WOOF-ArWen+ slow tendencies": Form(("core/arwen_plus_rk3_slow.py", "ARWEN_PLUS_RK3_SLOW"),
                                   "a Runge-Kutta stage's pressure gradient, buoyancy, curvature and Coriolis launches", "plain",
                                   (STEP,)),
    "WOOF-ArWen+ mixing": Form(("core/arwen_plus_mixing.py", "ARWEN_PLUS_MIXING"),
                          "smag2d.cu's Smagorinsky mixing and diff6.cu's sixth-order filter, a launch an operator and a field",
                          "plain", (MIXING,)),
    "WOOF-ArWen+ acoustic": Form(("core/arwen_plus_acoustic.py", "ARWEN_PLUS_ACOUSTIC"),
                            "acoustic.cu with its sine and constants in binary64 and the stage-mean fluxes in launches of their own",
                            "plain", (STEP,)),
    "WOOF-ArWen+ packed scalars": Form(("core/scalar_pack.py", "core/kernels/scalar_pack.cu", "ARWEN_PLUS_SCALARS"),
                                  "moist.py's transport of one scalar at a time", "plain", (STEP,)),
    "joined acoustic launches": Form(("core/acoustic_fusion.py",), "acoustic.cu's launches one by one", "plain",
                                     words("test_acoustic_fusion.py::test_joined_substeps_write_the_separate_words")),
    "nest boundary interpolation": Form(("GPUWM_NEST_FAST_INTERP",),
                                        "nest.cu's boundary kernels with a binary64 reciprocal of the step", "plain",
                                        (("columns", "test_small_fast_forms_gpu.py::test_the_nest_boundary_tables"),)),
    "large-eddy math library": Form(("WOOF_REGIONAL_LES_FAST_LIBM",),
                                    "the turbulence-energy and 3-D Smagorinsky units on the binary64 math library", "plain",
                                    (("columns", "test_small_fast_forms_gpu.py::test_the_large_eddy_mixing"),)),
    # -- radiation -------------------------------------------------------------------------------------------------
    "RTE+RRTMGP": Form(("core/kernels/fast/rrtmgp_rte_default.cu.diff", "core/kernels/fast/rrtmgp_mcica.cu.diff"),
                       "rrtmgp_rte_default.cu's band-by-band solvers and rrtmgp_mcica.cu", "plain", (RRTMGP,)),
    "legacy RRTMG": Form(("core/rrtmg_fast.py", "core/kernels/rrtmg_fast_sw.cu", "core/kernels/rrtmg_fast_lw.cu",
                          "GPUWM_RRTMG_FAST", "ARWEN_PLUS_RADIATION"),
                         "rrtmg_sw.cu's and rrtmg_lw.cu's solvers, tables and binary64 math", "plain", (LONGWAVE_SHORTWAVE,)),
    "CAM radiation": Form(("core/cam3_fast.py",), "the CAM radiation in REAL(R8)", "scheme", (SCHEME,)),
    "GSFC shortwave": Form(("core/kernels/gsfcsw_fast.cuh",), "gsfcsw.cu with a level-by-level workspace", "scheme",
                           (SCHEME, *native("test_gsfcsw_gpu.py::test_all_wrf_column_words"))),
    "FARMS": Form(("farms_column_fast",), "farms_column's ordered sums", "scheme",
                  words("test_farms_fast_gpu.py::test_fast_farms_partial_tile_matches_ordered_reduction")),
    "WRF's aerosol diagnostics": Form(("wrf_stock_aer3_diagnostics_fast",), "wrf_stock_aer3_diagnostics' ordered sums",
                                      "scheme", (("columns", "test_small_fast_forms_gpu.py::test_the_aerosol_diagnostics"),)),
    # -- microphysics ----------------------------------------------------------------------------------------------
    "Thompson in binary32": Form(("core/thompson_f32.py", "core/thompson_fast_pow.py", "WOOF_THOMPSON_F32",
                                  "WOOF_THOMPSON_FAST_POW"),
                                 "thompson*.cu with WRF's DOUBLE PRECISION accumulators and general powers", "plain", (MICRO,)),
    "Thompson's settled cloud": Form(("thompson_cloud_column_water_fast", "thompson_book_settled_cloud_fast"),
                                     "thompson_cloud_booking.py's binary64 column sums", "plain",
                                     (("columns", "test_small_fast_forms_gpu.py::test_the_settled_cloud_water"),)),
    "WSM6": Form(("core/kernels/fast/wsm6.cu.diff",), "wsm6.cu", "plain", (MICRO,)),
    "P3": Form(("core/kernels/fast/p3.cu.diff",), "p3.cu", "plain", (MICRO,)),
    "TEMPO in binary32": Form(("core/tempo_fast.py", "tempo_pack_f32", "tempo_unpack_f32", "WOOF_TEMPO_FAST_FLOAT"), "TEMPO's binary64 column",
                              "scheme", (MICRO,)),
    "WOOF-ArWen+ TEMPO": Form(("core/arwen_plus_tempo.py", "ARWEN_PLUS_TEMPO"), "TEMPO's preparation, column and return, a launch each",
                         "plain", (MICRO,)),
    "NSSL two-moment processes": Form(
        ("core/nssl2_fused_gs.py", "core/kernels/nssl2_fused_gs.cu", "core/kernels/nssl2_fused_gs_default.cu",
         "nssl2_fused_gs", "nssl2_prepare_fused_gs"),
        "nothing in a forecast: the separate process kernels are test slices of WRF's one routine", "scheme",
        native("test_nssl2_fused_gs.py::test_official_wrf_oracle_rows_reach_qiint_with_a_shifted_w_center")),
    "HAILCAST": Form(("core/hail_fast.py",), "hail.cu's launch over every column, on the binary64 library", "plain",
                     (("columns", "test_small_fast_forms_gpu.py::test_the_hailstones"),
                      *words("test_hail_diagnostic.py::test_one_stone_a_thread_gives_the_ordinary_launchs_bits"))),
    # -- land, boundary layer, convection --------------------------------------------------------------------------
    "MYNN": Form(("core/kernels/fast/mynn_pbl.cu.diff", "WOOF_REGIONAL_MYNN_SCRATCH"), "mynn_pbl.cu", "plain", (MYNN, SUITE)),
    "WOOF-ArWen+ MYNN": Form(("core/arwen_plus_mynn.py", "ARWEN_PLUS_MYNN"), "the HRRR recipes' MYNN, a launch a routine", "plain",
                        (MYNN, SUITE)),
    "fast math library": Form(("WOOF_REGIONAL_FAST_LIBM", "GPUWM_FWD_SPEED", "WOOF_FWD_SPEED_ALL", "WOOF_FAST_DEFAULTS",
                               "GPUWM_FAST_NUMERICS_DEFAULTS"),
                              "the units of regional_speed.FAST_LIBM_MODULES on the word-exact math library", "plain",
                              (SUITE, MICRO, MODES, MICRO_MODES)),
    "the binary32 rewrite": Form(("fp32.py", "fp32_named.py", "fp32_source.py", "WOOF_BINARY32"),
                                 "the binary64 words of the units woof/fp32_named.py names", "plain",
                                 (MODES, MICRO_MODES)),
    "ACM2": Form(("ACM2_FAST",), "acm2pbl.cu's word-exact arithmetic", "scheme", (SUITE, MODES)),
    "CAM's boundary layer and microphysics": Form(("GPUWM_CAM_FAST",), "uwpbl.cu and cammgmp.cu in REAL(R8)", "scheme",
                                                  (MODES, MICRO_MODES)),
    "Deng's shallow convection": Form(("GPUWM_DENG_FAST",), "deng.cu's word-exact arithmetic", "scheme", (MODES,)),
    "multi-scale Kain-Fritsch": Form(("GPUWM_MSKF_FAST",), "mskf.cu's word-exact arithmetic", "scheme", (MODES,)),
    "Ishmael": Form(("ISHMAEL_FAST_NUMERICS",), "ishmael.cu's word-exact arithmetic", "scheme", (MICRO_MODES,)),
    "column physics units": Form(("core/physics_fast.py", "core/kernels/fast/gf.cu.diff", "core/kernels/fast/tiedtke.cu.diff",
                                  "core/kernels/fast/tiedtke_support.cuh.diff"), "gf.cu and tiedtke.cu", "plain", (SUITE,)),
    "RUC": Form(("core/ruc_fused.py", "core/kernels/ruc_fused_driver.cuh", "core/kernels/ruc_fused_sfctmp.cuh",
                 "packed_ruc_bind_exner", "ARWEN_PLUS_LAND"), "RUC's launches one by one", "plain",
                (*words("test_ruc_lsm_fused.py::test_every_field_after_every_call"), SUITE)),
    "New Tiedtke": Form(("core/ntiedtke_fused.py",), "ntiedtke.cu's stages one by one", "scheme",
                        (*words("test_ntiedtke_fused.py::test_fused_group_preserves_full_fixture_workspace"), SCHEME)),
    "KIAPS SAS": Form(("core/kernels/sas_fast.cuh",), "sas.cu with WRF's own exp, log and power", "scheme", (SCHEME,)),
    "GBM boundary layer": Form(("core/gbmpbl_fast.py",), "gbmpbl.cu's two solves with one matrix", "scheme", (SCHEME,)),
    "phy_prep and YSU outputs reused": Form(
        ("WOOF_REGIONAL_PHY_PREP_REUSE", "WOOF_REGIONAL_YSU_REUSE"), "a second copy of the same arrays", "plain",
        words("test_phy_prep_fused.py::test_fused_phy_prep_equals_the_cupy_chain",
              "test_tendency_coupling_fused.py::test_reused_pbl_outputs_overwrite_composed_values")),
    # -- on request ------------------------------------------------------------------------------------------------
    "GFS SAS in binary32": Form(("SAS_FAST_F32", "WOOF_SAS_FAST_FLOAT"), "gfs_sas.cu in binary64", "asked", (SCHEME,)),
    "TKE-EDMF in binary32": Form(("core/satmedmf_fast.py", "satmedmf_column_physics_f32", "WOOF_SATMEDMF_FAST_FLOAT"),
                                 "satmedmf.cu in binary64", "asked", (SCHEME,)),
    "WOOF-ArWen+": Form(("core/arwen_plus.py", "ARWEN_PLUS"), "the switch of the WOOF-ArWen+ parts, which are named above", "plain",
                   (STEP, MIXING, MYNN, MICRO, SUITE)),
    "ocean waves' wind input": Form(("wave_wind_fused",), "the wave physics' wind source, a launch a term", "asked", (),
                                    "its two forms have not been run on the same waves"),
    "wind farms": Form(("GPUWM_WIND_FAST", "GPUWM_WIND480_FAST"), "wind_mav.cu's and wind_fitch_480.cu's word-exact arithmetic",
                       "asked", (), "test_wind_fast_quadrature_gpu.py bounds the wake's quadrature; the farms' drag has not been "
                       "run in both"),
    "near-surface sea temperature": Form(("gfs_nsst_pass_f32", "NSST_FAST"), "nsst.cu's pass in binary64", "asked", (),
                                         "the two widths have not been run on the same sea"),
    # -- the GFS v17 physics, the 500 m profile and the adjoints: none is in a ready-made suite -------------------------
    "GFS v17 radiation": Form(("core/gfs_radiation_fast.py", "core/kernels/gfs_rrtmgp_fast.cu",
                               "core/kernels/w30/gfs_rrtmgp_fast.cu.diff", "GPUWM_RRTMGP_FAST_FLOAT"),
                              "the GFS v17 RRTMGP in binary64", "asked", (),
                              "test_gfs_radiation_w30.py bounds the size on 2 suites of columns; the shift is not judged"),
    "GFS v17 land and surface layer": Form(("core/gfs_surface_f32.py",), "the GFS v17 surface in binary64", "asked", (),
                                           "test_gfs_surface_f32_generic_post_gpu.py bounds the size; the shift is not judged"),
    "GFS v17 step": Form(("core/gfs_v17_fast_graph.py", "core/gfs_v17_fast_kernels.py", "core/gfs_v17_pool_f32.py",
                          "core/gfs_v17_pbl_conv_gwd_fast.py", "WOOF_GFS_V17_FAST_FORWARD", "WOOF_GFS_V17_START_FAST"),
                         "the GFS v17 physics in binary64, a launch a routine", "asked", (),
                         "test_gfsv17_fast_physics_v2.py and test_gfs_v17_pbl_conv_gwd_fast_gpu.py bound the size; the shift is "
                         "not judged"),
    "GFS TEMPO": Form(("core/tempo_gfs_fast.py", "WOOF_TEMPO_GFS_FAST"), "TEMPO's GFS column in binary64", "asked", (MICRO,)),
    "500 m profile": Form(("core/storm_scale_fast.py", "core/kernels/w30/mynn_pbl_fast.cu.diff", "WOOF_STORM_SCALE_FAST"),
                          "the ordinary units the profile names", "asked", (),
                          "test_longstep_stormscale_gpu.py bounds the size; the shift is not judged"),
    "adjoints of GFS v17": Form(
        ("ad/gfs_v17/analytical/noahmp_ad_fast.py", "ad/gfs_v17/analytical/rrtmgp_ad_fast.py",
         "ad/gfs_v17/analytical/samf_ad_fast.py", "ad/gfs_v17/analytical/satmedmf_ad_fast.py",
         "ad/gfs_v17/analytical/tempo325_ad_fast.py", "ad/gfs_v17/analytical/ugwp_ad_fast.py",
         "ad/gfs_v17/radiation/gfs_rad_rev_f32.cuh", "ad/gfs_v17/radiation/gfs_rad_rev_kernels_f32.cuh",
         "ad/gfsv17/noahmp_fast.py", "ad/gfsv17_drag_photochem/drag_fast.py",
         "ad/gfsv17_drag_photochem/generated/gfs_photochem_fast_f32.cu", "ad/kernels/samf/samf_chain_f32_rev.cuh",
         "ad/kernels/samf/samf_cnvc90_f32_rev.cuh", "WOOF_GFS_V17_AD_F32", "SAMF_F32_TL", "AD_FAST_STORE_TABLE"),
        "the binary64 adjoints", "asked", (), "gradients, not forecasts: their own twin tests hold them, not this table"),
    "regional adjoints": Form(("ad/regional/families/les/fast_ad.cu", "couple_momentum_bwd_fused", "pd_fold_sources_bwd_fused",
                               "update_scalar_bwd_fused"),
                              "the regional adjoint's launches one by one", "asked", (),
                              "gradients, not forecasts: their own dot-product tests hold them, not this table"),
}

#: Names the search finds that are no second form of anything.
NOT_FORMS = {
    **dict.fromkeys(("core/fast_sbm_bulk_start.py", "core/fast_sbm_contract.py", "core/fast_sbm_cuda.py",
                     "core/fast_sbm_runtime.py", "core/kernels/fast_sbm.cu", "core/kernels/fast_sbm_aux.cuh",
                     "core/kernels/fast_sbm_coll.cuh", "core/kernels/fast_sbm_column.cuh", "core/kernels/fast_sbm_common.cuh",
                     "core/kernels/fast_sbm_core.cuh", "core/kernels/fast_sbm_driver.cuh", "core/kernels/fast_sbm_init.cuh",
                     "core/kernels/fast_sbm_nucl.cuh"), "WRF's scheme called Fast SBM (mp_physics=30)"),
    "core/kernels/wrf_atan_f32.cuh": "WRF's own binary32 arctangent",
    "core/fp32_ulp.py": "measures how far two binary32 texts part",
    "det_sum_f32": "a sum the adjoint's recorder checks itself with",
    "WOOF_COMPOSE_SCRATCH": "a folder", "WOOF_RENDER_SCRATCH_PREFIX": "a folder",
    "WOOF_FAST_ARENA_CAP_MIB": "a memory cap", "WOOF_FAST_ARENA_RELEASE_EVERY_STEP": "when memory is given back",
    "WOOF_IEVA_LONG_STEP_SOUND_SPEED": "a time-step rule",
    "WOOF_TEMPO_GFS_FAST_MAXRREG": "a compiler's register cap", "WOOF_TEMPO_GFS_FAST_TPB": "a launch's block size",
}

#: Sides of a condition no column takes and nobody has explained, by file, when the search ended (22 Dec 2026): settings no test
#: column switches (a map factor, a hail or aerosol flag, an output left out), guards on an index past the launch, inputs that
#: are not finite, and entries only an ensemble or a nest calls.  The receipt names each.  The number may fall, never rise.
UNEXPLAINED = {
    "core/arwen_plus_acoustic.py": 4, "core/arwen_plus_advection.py": 2, "core/arwen_plus_mixing.py": 29,
    "core/arwen_plus_mynn.py": 27, "core/arwen_plus_rk3_slow.py": 17, "core/arwen_plus_tempo.py": 43,
    "core/cam3_fast.py": 1, "core/kernels/dycore_slow_fast.cu": 18,
    "core/kernels/fast/gf.cu.diff": 54, "core/kernels/fast/mynn_pbl.cu.diff": 50,
    "core/kernels/fast/rrtmgp_mcica.cu.diff": 2, "core/kernels/fast/rrtmgp_rte_default.cu.diff": 63,
    "core/kernels/fast/tiedtke.cu.diff": 1, "core/kernels/gsfcsw_fast.cuh": 16, "core/kernels/nssl2_fused_gs.cu": 23,
    "core/kernels/nssl2_fused_gs_default.cu": 37, "core/kernels/pd_advection_fast.cu": 3,
    "core/kernels/rrtmg_fast_lw.cu": 2, "core/kernels/rrtmg_fast_sw.cu": 4, "core/kernels/ruc_fused_driver.cuh": 4,
    "core/kernels/ruc_fused_sfctmp.cuh": 3, "core/kernels/scalar_pack.cu": 6, "core/kernels/smag_deform_fast.cu": 8,
    "core/ruc_fused.py": 1, "core/tempo_fast.py": 26, "core/thompson_f32.py": 1,
}
