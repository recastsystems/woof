! ccpp_kinds as the CCPP framework generates it for a 64-bit physics build.
module ccpp_kinds
  use iso_fortran_env, only: real32, real64
  implicit none
  integer, parameter :: kind_phys = real64, kind_dbl_prec = real64, kind_sngl_prec = real32
  integer, parameter :: kind_dyn = real64, kind_grid = real64, kind_io4 = real32, kind_io8 = real64
  integer, parameter :: kind_evod = real64, kind_LOGICAL = kind(.true.), kind_INTEGER = kind(1)
end module ccpp_kinds
