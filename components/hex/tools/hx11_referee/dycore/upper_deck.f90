! HX11 upper-damping deck: drives the unchanged pinned native upper blocks (extract_upper.py -> upper_blocks.f90)
! on one deterministic 59-level case with the arguments tests/test_upper_damping_v841.py replays:
! CAM floor length 12000 m, coefficient 2, 8 levels, over 3 cells; Rayleigh u over 6 levels, 5 days, 2 solved edges.
! Writes upper-input.bin (viscosity, tendency, rho_edge, u; each 59 x 3) and upper-output.bin (viscosity, tendency),
! binary32 little-endian, level fastest. The inputs straddle the CAM floor so both branches of max() are taken.
program upper_deck
 use mpas_kind_types, only: RKIND
 implicit none
 integer, parameter :: nl = 59, nc = 3, ne = 2
 real(kind=RKIND) :: visc(nl, nc+1), tend(nl, ne+1), rho(nl, ne+1), u(nl, ne+1), visc0(nl, nc), tend0(nl, ne+1)
 integer :: k, j
 do j = 1, nc+1
  do k = 1, nl
   visc(k, j) = 1.0e3_RKIND * real(j, RKIND) + 1.5e3_RKIND * real(k, RKIND)
  end do
 end do
 do j = 1, ne+1
  do k = 1, nl
   tend(k, j) = 1.0e-4_RKIND * sin(0.37_RKIND * real(k*j, RKIND))
   rho(k, j) = 1.225_RKIND * exp(-0.06_RKIND * real(k, RKIND)) + 0.01_RKIND * real(j, RKIND)
   u(k, j) = 5.0_RKIND + 0.45_RKIND * real(k, RKIND) - 2.0_RKIND * real(j, RKIND)
  end do
 end do
 visc0 = visc(:, 1:nc); tend0 = tend
 call native_upper(nl, nc, ne, visc, tend, rho, u, 12000.0_RKIND, 2.0_RKIND, 8, 6, 5.0_RKIND, ne)
 open(20, file='upper-input.bin', access='stream', form='unformatted', convert='little_endian')
 write(20) visc0, tend0, rho, u
 close(20)
 open(20, file='upper-output.bin', access='stream', form='unformatted', convert='little_endian')
 write(20) visc(:, 1:nc), tend
 close(20)
end program
