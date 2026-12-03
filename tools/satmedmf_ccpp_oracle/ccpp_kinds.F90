! Apache-2.0. Stand-in for the ccpp_kinds module the CCPP framework generates
! (ccpp-framework scripts/ccpp_prebuild.py writes kind_phys from the host's
! kind table).  kind_phys follows machine.F: 8, or 4 under -DSINGLE_PREC.
module ccpp_kinds
  implicit none
  integer, parameter :: kind_sngl_prec = 4
  integer, parameter :: kind_dbl_prec = 8
#ifdef SINGLE_PREC
  integer, parameter :: kind_phys = kind_sngl_prec
#else
  integer, parameter :: kind_phys = kind_dbl_prec
#endif
  integer, parameter :: kind_dyn = kind_dbl_prec
  integer, parameter :: kind_grid = kind_dbl_prec
end module ccpp_kinds
