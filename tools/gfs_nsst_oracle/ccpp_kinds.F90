! Stand-in for the module the CCPP framework generates: kind_phys is binary64,
! as the UFS GNU build sets it (-fdefault-real-8 -fdefault-double-8).
module ccpp_kinds
  use iso_fortran_env, only: real32, real64
  implicit none
  integer, parameter :: kind_sngl_prec = real32
  integer, parameter :: kind_dbl_prec = real64
  integer, parameter :: kind_phys = real64
  integer, parameter :: kind_dyn = real64
  integer, parameter :: kind_grid = real64
end module ccpp_kinds
