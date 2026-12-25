! The parts of WRF that rcon_init calls, for one share of a table build.
!
! WRF splits the collection and freezing loops over its MPI ranks: under
! DM_PARALLEL, wrf_dm_decomp1d hands each rank its [km_s, km_e] of the loop and
! wrf_dm_gatherv brings the shares together.  Here each process takes the share
! RCON_TABLE_SLICE of RCON_TABLE_SLICES, the gather does nothing, and
! gpuwm/rcon_tables.py joins the processes' files.  An element belongs to one
! share, is computed from its own indices alone, and is zero in the others.
!
! nl_get_write_thompson_tables is .false.: WRF would otherwise leave three
! intermediate tables beside the one this build writes.
module module_wrf_error
  implicit none
  integer, parameter :: IWORDSIZE = 4
  character(len=512) :: wrf_err_message
contains
  subroutine wrf_debug(level, message)
    integer, intent(in) :: level
    character(len=*), intent(in) :: message
  end subroutine wrf_debug
  subroutine wrf_message(message)
    character(len=*), intent(in) :: message
    print '(A)', trim(message)
  end subroutine wrf_message
  subroutine wrf_error_fatal(message)
    character(len=*), intent(in) :: message
    print '(A)', trim(message)
    error stop 1
  end subroutine wrf_error_fatal
end module module_wrf_error

module module_model_constants
  implicit none
  real, parameter :: RE_QC_BG = 2.49e-6
  real, parameter :: RE_QI_BG = 4.99e-6
  real, parameter :: RE_QS_BG = 9.99e-6
end module module_model_constants

module module_timing
contains
  subroutine start_timing()
  end subroutine start_timing
  subroutine end_timing(label)
    character(len=*), intent(in) :: label
  end subroutine end_timing
end module module_timing

module module_domain
end module module_domain

module module_dm
  implicit none
contains
  real function wrf_dm_max_real(value)
    real, intent(in) :: value
    wrf_dm_max_real = value
  end function wrf_dm_max_real
end module module_dm

subroutine nl_get_force_read_thompson(domain, value)
  integer, intent(in) :: domain
  logical, intent(out) :: value
  value = .false.
end subroutine nl_get_force_read_thompson

subroutine nl_get_write_thompson_tables(domain, value)
  integer, intent(in) :: domain
  logical, intent(out) :: value
  value = .false.
end subroutine nl_get_write_thompson_tables

subroutine nl_get_write_thompson_mp38table(domain, value)
  integer, intent(in) :: domain
  logical, intent(out) :: value
  value = .false.
end subroutine nl_get_write_thompson_mp38table

logical function wrf_dm_on_monitor()
  wrf_dm_on_monitor = .true.
end function wrf_dm_on_monitor

subroutine wrf_dm_decomp1d(nt, km_s, km_e)
  implicit none
  integer, intent(in) :: nt
  integer, intent(out) :: km_s, km_e
  integer :: slice, slices, chunk
  slice = from_environment('RCON_TABLE_SLICE')
  slices = from_environment('RCON_TABLE_SLICES')
  if (slices < 1 .or. slice < 0 .or. slice >= slices) error stop 'RCON_TABLE_SLICE out of range'
  chunk = (nt + slices - 1) / slices
  km_s = slice * chunk
  km_e = min(nt, (slice + 1) * chunk) - 1
contains
  integer function from_environment(name)
    character(len=*), intent(in) :: name
    character(len=32) :: text
    integer :: status
    call get_environment_variable(name, text, status=status)
    if (status /= 0) error stop 'RCON_TABLE_SLICE and RCON_TABLE_SLICES must be set'
    read(text, *) from_environment
  end function from_environment
end subroutine wrf_dm_decomp1d

subroutine wrf_dm_gatherv(values, elements, km_s, km_e, typesize)
  implicit none
  double precision :: values(*)
  integer, intent(in) :: elements, km_s, km_e, typesize
end subroutine wrf_dm_gatherv

subroutine wrf_dm_bcast_integer(values, n)
  implicit none
  integer :: values(*)
  integer, intent(in) :: n
end subroutine wrf_dm_bcast_integer

subroutine wrf_dm_bcast_double(values, n)
  implicit none
  double precision :: values(*)
  integer, intent(in) :: n
end subroutine wrf_dm_bcast_double

subroutine wrf_dm_bcast_bytes(values, n)
  implicit none
  integer :: values(*)
  integer, intent(in) :: n
end subroutine wrf_dm_bcast_bytes
