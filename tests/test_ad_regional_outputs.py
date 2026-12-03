"""Every kernel of the regional suite has its outputs written down, not guessed from changed bytes.

Breakage this prevents: finding a kernel's outputs by comparing bytes before
and after the launch, as an earlier version did.  A pooled scratch
buffer that already held the bytes a kernel writes (zero fluxes of an absent
species, a zero ice number) was then taken for an input and its old cotangent
was carried past the kernel to whatever wrote it before.  On storm32 that
alone moved the one-step hydrometeor gradients by factors of up to 4.5 while
the dynamics gradients stayed byte-identical.
The census below is the kernel list of one recorded window of storm32.
"""
from woof.ad.regional.recorder import (DEFAULT_OUT_INDICES, PASSIVE_KERNELS, POINTER_TABLE_KERNELS,
                                        _argument_outputs)

CENSUS = """
rk_copy_words calc_p_alpha rrtmgp_validate_call rrtmgp_append_lw_profile rrtmgp_clear_upper_layers
rrtmgp_solver_temperatures rrtmgp_interpolation_prepass rrtmgp_gas_vmr_fill rrtmgp_gas_optics
rrtmgp_cloud_optics rrtmgp_mcica_maxran rrtmgp_lw_noscat_pair rrtmgp_store_model_flux_pair rls_radconst
rls_calc_coszen_hrang rrtmgp_append_profile_fp32 rrtmgp_prepare_sw_inputs rrtmgp_sw_2stream_pair
couple_mass_rates sfclay_column noah_forcing noah_column noah_seaice_column noah_sfcdiags noah_rain_clear
ysu_column ysu_validate_outputs thompson_adapter_masks thompson_adapter_prepare thompson_adapter_entry
thompson_hydrometeor_column_mask thompson_frozen_vapor_cloud_network thompson_warm_frozen_source_network
thompson_cloud_saturation_adjust_with_presence thompson_rain_evaporation_with_density_history_and_presence
thompson_cloud_sediment_levels_64_with_density_and_masks thompson_ice_sediment_levels_64_with_density
thompson_snow_sediment_levels_64_with_rain_profile_and_presence
thompson_graupel_sediment_levels_64_with_density_and_column_mask_and_shadow
thompson_rain_sediment_levels_64_with_presence thompson_final_phase_cleanup_with_columns
thompson_classic_graupel_number_finalize thompson_effective_radius thompson_negative_vapour_fill
thompson_adapter_finish microphysics_validate_outputs mp_ring_copy hail_prepare hail_duration hail_psd
hailcast_columns_wrf39 couple_faces glue_add_arrays glue_total_theta add_held_heating average_mass_faces
coriolis_curvature diff6 diff6_seam_u diff6_seam_v wrf_smag2d_km wrf_smag_deform wrf_smag_flux_s wrf_smag_hd_s
wrf_smag_hd_u wrf_smag_hd_v wrf_smag_hd_w wrf_smag_km_bc slow_buoyancy slow_geopotential slow_pgf
small_step_init_column small_step_init_uv small_step_finish_column small_step_finish_uv calc_coefs calc_cq
zero_sumflux accumulate_sumflux finish_sumflux advance_mu_th advance_w_phi advance_frame_phi_w_ring
acoustic_uv_substep flux_div_scalar flux_div_u flux_div_v flux_div_w pd_fluxes pd_renorm_apply
state_specified_relaxation install_mu_boundary finalize_state_field flow_dependent_batch w_damp set_surface_w
rk_zero_words
""".split()


def test_every_kernel_of_the_suite_has_written_down_outputs():
    argument_dependent = {"couple_mass_rates", "rrtmgp_gas_optics", "flow_dependent_batch"}
    for name in CENSUS:
        assert (name in DEFAULT_OUT_INDICES or name in PASSIVE_KERNELS or name in POINTER_TABLE_KERNELS
                or name in argument_dependent), name


def test_outputs_that_follow_the_launch_arguments():
    args = [None] * 26
    args[17], args[18], args[24] = 0b000101, 3, 0     # wanted slots 0 and 2 of 3, no momentum
    assert _argument_outputs("couple_mass_rates", args) == {10, 12}
    args[24] = 1
    assert _argument_outputs("couple_mass_rates", args) == {10, 12, 22, 23}
    gas = [None] * 48
    gas[45] = 0
    assert _argument_outputs("rrtmgp_gas_optics", gas) == {32}
    gas[45] = 1
    assert _argument_outputs("rrtmgp_gas_optics", gas) == {32, 33}
    flow = [None] * 12
    flow[11] = 4
    assert _argument_outputs("flow_dependent_batch", flow) == {0, 1, 2, 3}


def test_real_domain_kernels_have_written_down_outputs():
    # launched on real-date runs (float64 solar zenith cosine) instead of rrtmgp_prepare_sw_inputs
    assert DEFAULT_OUT_INDICES["rrtmgp_prepare_sw_inputs_fp64"] == DEFAULT_OUT_INDICES["rrtmgp_prepare_sw_inputs"]
    # thompson_adapter_entry writes the graupel number (8) and sets the column flag (9)
    assert DEFAULT_OUT_INDICES["thompson_adapter_entry"] == {8, 9}
