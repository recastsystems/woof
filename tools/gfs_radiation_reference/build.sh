#!/bin/bash
# Builds the GFS RRTMGP radiation-group reference from ccpp-physics 8b1a008 (rte-rrtmgp v1.9.3) on the CPU.
# Flags: UFS physics build precision (default real 8), no FMA contraction, -O2.
set -e
S=../src/ccpp-physics/physics
R=$S/Radiation/RRTMGP/rte-rrtmgp
FC="gfortran -O2 -ffp-contract=off -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none -fno-range-check -I. $(nf-config --fflags)"
FILES="
stub_mpi_f08.F90 stub_ccpp_kinds.F90
$R/rte/kernels/mo_rte_kind.F90 $R/rte/frontend/mo_rte_config.F90 $R/rte/kernels/mo_rte_util_array.F90 $R/rte/frontend/mo_rte_util_array_validation.F90
$R/rte/kernels/mo_optical_props_kernels.F90 $R/rte/frontend/mo_optical_props.F90 $R/rte/frontend/mo_source_functions.F90
$R/rte/kernels/mo_rte_solver_kernels.F90 $R/rte/kernels/mo_fluxes_broadband_kernels.F90 $R/rte/frontend/mo_fluxes.F90
$R/rte/frontend/mo_rte_lw.F90 $R/rte/frontend/mo_rte_sw.F90
$R/rrtmgp/kernels/mo_gas_optics_rrtmgp_kernels.F90 $R/rrtmgp/kernels/mo_cloud_optics_rrtmgp_kernels.F90
$R/rte/frontend/gas-optics-template/mo_gas_optics_constants.F90 $R/rte/frontend/gas-optics-template/mo_gas_optics_util_string.F90 $R/rte/frontend/gas-optics-template/mo_gas_concentrations.F90 $R/rte/frontend/gas-optics-template/mo_gas_optics.F90
$R/rte/extensions/mo_fluxes_byband.F90 $R/rte/extensions/mo_heating_rates.F90
$R/rrtmgp/frontend/mo_gas_optics_rrtmgp.F90 $R/rrtmgp/frontend/mo_cloud_optics_rrtmgp.F90
$S/hooks/physcons.F90 $S/tools/funcphys.f90 $S/tools/mpiutil.F90
$S/Radiation/RRTMG/iounitdef.F90 $S/Radiation/RRTMG/radcons.f90 $S/Radiation/RRTMG/radsw_param.F90 $S/Radiation/RRTMG/radlw_param.F90
$S/Radiation/radiation_tools.F90 $S/Radiation/mersenne_twister.F90 $S/Radiation/radiation_astronomy.F90
$S/Radiation/radiation_gases.F90 $S/MP/Morrison_Gettelman/aerclm_def.F $S/Radiation/radiation_aerosols.F90
$S/Radiation/radiation_cloud_overlap.F90
$S/MP/module_mp_radar.F90 $S/MP/Thompson/module_mp_thompson.F90 $S/MP/Thompson/module_mp_thompson_make_number_concentrations.F90
$S/Radiation/radiation_clouds.F90
$S/photochem/module_ozphys.F90
$S/Radiation/RRTMGP/rrtmgp_lw_gas_optics.F90 $S/Radiation/RRTMGP/rrtmgp_sw_gas_optics.F90
$S/Radiation/RRTMGP/rrtmgp_lw_cloud_optics.F90 $S/Radiation/RRTMGP/rrtmgp_sw_cloud_optics.F90
$S/Radiation/RRTMGP/rrtmgp_sampling.F90
$S/Interstitials/UFS_SCM_NEPTUNE/GFS_rrtmgp_pre.F90
$S/Radiation/RRTMGP/rrtmgp_lw_main.F90 $S/Radiation/RRTMGP/rrtmgp_sw_main.F90 $S/Radiation/RRTMGP/rrtmgp_aerosol_optics.F90
$S/Interstitials/UFS_SCM_NEPTUNE/GFS_rrtmgp_setup.F90
../patched/GFS_rrtmgp_cloud_mp.F90 $S/Interstitials/UFS_SCM_NEPTUNE/GFS_rrtmgp_cloud_overlap.F90
$S/Interstitials/UFS_SCM_NEPTUNE/GFS_radiation_post.F90 $S/Interstitials/UFS_SCM_NEPTUNE/dcyc2t3.f $S/Interstitials/UFS_SCM_NEPTUNE/GFS_rad_time_vary.mpas.F90
"
for f in $FILES; do
  if [ ! -f "$f" ]; then echo "MISSING $f"; exit 2; fi
  o=$(basename ${f%.*}).o
  if [ "$f" -nt "$o" ] || [ ! -f "$o" ]; then
    $FC -c $f -o $o 2>&1 | grep -E "Error|error" -A3 | head -20
    [ -f "$o" ] || { echo "FAILED $f"; exit 1; }
  fi
done
echo BUILD-OK
