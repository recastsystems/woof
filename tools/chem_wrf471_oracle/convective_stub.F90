! Compile-only declarations for the convective transport oracle: the
! Registry-generated and mechanism modules that cup_up_tracer USEs inside its
! own text. The aqueous mechanisms they name are never selected (chem_opt is
! GOCART_SIMPLE), so aqchem is never called and stops if it is.
module module_state_description
  implicit none
  integer, parameter :: RADM2SORG=901, RADM2SORG_AQ=902, RACMSORG_AQ=903, RACMSORG_KPP=904
  integer, parameter :: RADM2SORG_KPP=905, RACM_ESRLSORG_KPP=906, RACM_SOA_VBS_KPP=907
  integer, parameter :: RADM2SORG_AQCHEM=908, RACMSORG_AQCHEM_KPP=909
  integer, parameter :: RACM_ESRLSORG_AQCHEM_KPP=910, RACM_SOA_VBS_AQCHEM_KPP=911
  integer, parameter :: RACM_SOA_VBS_HET_KPP=912, CB05_SORG_VBS_AQ_KPP=913
  integer, parameter :: MOZART_MOSAIC_4BIN_KPP=914, MOZART_MOSAIC_4BIN_AQ_KPP=915
  integer, parameter :: MOZCART_KPP=916, T1_MOZCART_KPP=917
end module
module module_ctrans_aqchem
contains
  subroutine aqchem(temp, pres_pa, taucld, prcrate, wcavg, wtavg, airm, alfa0, alfa2, alfa3, &
                    gas, aerosol, liquid, gaswdep, aerwdep, hpwdep)
    real :: temp, pres_pa, taucld, prcrate, wcavg, wtavg, airm, alfa0, alfa2, alfa3, hpwdep
    real :: gas(:), aerosol(:), liquid(:), gaswdep(:), aerwdep(:)
    error stop 'aqchem: no aqueous mechanism is selected'
  end subroutine
end module
module module_chem_share
contains
  integer function get_last_gas(chem_opt)
    integer :: chem_opt
    get_last_gas = 5
  end function
end module
module module_HLawConst
  type hlc_type
    real :: hcnst(6)
  end type
  type(hlc_type) :: HLC(1)
end module
