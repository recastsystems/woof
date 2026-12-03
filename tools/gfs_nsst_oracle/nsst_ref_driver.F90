! Reference driver for the GFS NSST scheme (ccpp-physics sfc_nst_pre, sfc_nst,
! sfc_nst_post) inside the GFS v17 two-pass surface loop, on real columns.
!
! Each model step: tsfc_wat = tsurf_wat = tsfco (GFS_surface_composites_pre),
! flag_iter = .true., flag_guess = .false.; then twice: sfc_diff (water only),
! GFS_surface_loop_control_part1, sfc_nst_pre, sfc_nst, sfc_nst_post,
! GFS_surface_loop_control_part2; then tsfco = tsfc_wat
! (GFS_surface_composites_post).  Settings are GFS v17's: nstf_name = 2,1,0,0,0
! (coupled to the atmosphere, cold start, zsea1 = zsea2 = 0), cplflx false,
! lseaspray true, redrag true, sfc_z0_type 0, thsfc_loc true, no ocean current.
!
! Input (stream, little endian): int32 ncol, nframe, nsteps, dt_seconds,
!   hour0; real64 static(ncol,7) = lat, lon (rad), wet, oceanfrac, garea,
!   tref0, zorl0 (cm); real64 frames(ncol,10,nframe) = ps, t1, q1, u1, v1,
!   prsl1, z1, sfcnsw, dlwflx, precip_rate (kg m-2 s-1), hourly.
! Output: one record per sfc_nst call: int32 kdt, iter; real64 solhr; then
!   real64 (ncol, NIN) inputs, (ncol, NST) state before, (ncol, NST) state
!   after, (ncol) dtzm.
program nsst_ref_driver
  use ccpp_kinds, only: kind_phys
  use physcons, only: con_rd, con_cp, con_hvap, con_hfus, con_jcal, con_eps, &
       con_epsm1, con_fvirt, con_rhw0, con_pi, con_tice, con_sbc, con_g, con_rocp
  use funcphys, only: gpvs
  use sfc_diff, only: sfc_diff_run
  use sfc_nst_pre, only: sfc_nst_pre_run
  use sfc_nst, only: sfc_nst_run
  use sfc_nst_post, only: sfc_nst_post_run
  implicit none
  integer, parameter :: kp = kind_phys
  integer, parameter :: NIN = 26, NST = 28
  integer :: ncol, nframe, nsteps, idt, hour0, kdt, iter, i, f0, f1, errflg, ios
  character(len=512) :: inpath, outpath, errmsg
  real(kp), allocatable :: static(:,:), frames(:,:,:), fr(:,:)
  real(kp), allocatable :: ps(:), t1(:), q1(:), u1(:), v1(:), prsl1(:), z1(:), sfcnsw(:), dlwflx(:), rain(:)
  real(kp), allocatable :: prsik1(:), prslk1(:), prslki(:), wind(:), garea(:), xlon(:), sinlat(:), oceanfrac(:)
  real(kp), allocatable :: zero_a(:), one_a(:), sfcemis(:), xcosz(:), tsfco(:), tsfc_wat(:), tsurf_wat(:), tseal(:)
  real(kp), allocatable :: tref(:), xt(:), xs(:), xu(:), xv(:), xz(:), zm(:), xtts(:), xzts(:), dt_cool(:), z_c(:)
  real(kp), allocatable :: c_0(:), c_d(:), w_0(:), w_d(:), d_conv(:), ifd(:), qrain(:)
  real(kp), allocatable :: qsurf(:), gflux(:), cmm(:), chh(:), evap(:), hflx(:), ep(:), dtzm(:)
  real(kp), allocatable :: z0rl_wat(:), z0rl_lnd(:), z0rl_ice(:), z0rl_wav(:)
  real(kp), allocatable :: ustar_wat(:), ustar_lnd(:), ustar_ice(:), cm_wat(:), cm_lnd(:), cm_ice(:)
  real(kp), allocatable :: ch_wat(:), ch_lnd(:), ch_ice(:), rb_wat(:), rb_lnd(:), rb_ice(:)
  real(kp), allocatable :: stress_wat(:), stress_lnd(:), stress_ice(:), fm_wat(:), fm_lnd(:), fm_ice(:)
  real(kp), allocatable :: fh_wat(:), fh_lnd(:), fh_ice(:), fm10_wat(:), fm10_lnd(:), fm10_ice(:)
  real(kp), allocatable :: fh2_wat(:), fh2_lnd(:), fh2_ice(:), ztmax_wat(:), ztmax_lnd(:), ztmax_ice(:), zvfun(:)
  logical, allocatable :: wet(:), dry(:), icy(:), flag_iter(:), flag_guess(:), lakefreeze(:)
  integer, allocatable :: vegtype(:), use_lake(:)
  real(kp) :: t, w, solhr, dt
  real(kp), parameter :: emis_wat = 0.97_kp

  call get_command_argument(1, inpath)
  call get_command_argument(2, outpath)
  open(10, file=trim(inpath), access='stream', form='unformatted', status='old', iostat=ios)
  if (ios /= 0) stop 'cannot open input'
  read(10) ncol, nframe, nsteps, idt, hour0
  dt = real(idt, kp)
  allocate(static(ncol,7), frames(ncol,10,nframe), fr(ncol,10))
  read(10) static
  read(10) frames
  close(10)

  allocate(ps(ncol), t1(ncol), q1(ncol), u1(ncol), v1(ncol), prsl1(ncol), z1(ncol), sfcnsw(ncol), dlwflx(ncol), rain(ncol))
  allocate(prsik1(ncol), prslk1(ncol), prslki(ncol), wind(ncol), garea(ncol), xlon(ncol), sinlat(ncol), oceanfrac(ncol))
  allocate(zero_a(ncol), one_a(ncol), sfcemis(ncol), xcosz(ncol), tsfco(ncol), tsfc_wat(ncol), tsurf_wat(ncol), tseal(ncol))
  allocate(tref(ncol), xt(ncol), xs(ncol), xu(ncol), xv(ncol), xz(ncol), zm(ncol), xtts(ncol), xzts(ncol), dt_cool(ncol), z_c(ncol))
  allocate(c_0(ncol), c_d(ncol), w_0(ncol), w_d(ncol), d_conv(ncol), ifd(ncol), qrain(ncol))
  allocate(qsurf(ncol), gflux(ncol), cmm(ncol), chh(ncol), evap(ncol), hflx(ncol), ep(ncol), dtzm(ncol))
  allocate(z0rl_wat(ncol), z0rl_lnd(ncol), z0rl_ice(ncol), z0rl_wav(ncol))
  allocate(ustar_wat(ncol), ustar_lnd(ncol), ustar_ice(ncol), cm_wat(ncol), cm_lnd(ncol), cm_ice(ncol))
  allocate(ch_wat(ncol), ch_lnd(ncol), ch_ice(ncol), rb_wat(ncol), rb_lnd(ncol), rb_ice(ncol))
  allocate(stress_wat(ncol), stress_lnd(ncol), stress_ice(ncol), fm_wat(ncol), fm_lnd(ncol), fm_ice(ncol))
  allocate(fh_wat(ncol), fh_lnd(ncol), fh_ice(ncol), fm10_wat(ncol), fm10_lnd(ncol), fm10_ice(ncol))
  allocate(fh2_wat(ncol), fh2_lnd(ncol), fh2_ice(ncol), ztmax_wat(ncol), ztmax_lnd(ncol), ztmax_ice(ncol), zvfun(ncol))
  allocate(wet(ncol), dry(ncol), icy(ncol), flag_iter(ncol), flag_guess(ncol), lakefreeze(ncol), vegtype(ncol), use_lake(ncol))

  call gpvs()

  zero_a = 0.0_kp; one_a = 1.0_kp
  sinlat = sin(static(:,1)); xlon = static(:,2)
  wet = static(:,3) > 0.5_kp; dry = .not. wet; icy = .false.; lakefreeze = .false.
  oceanfrac = static(:,4); garea = static(:,5)
  vegtype = 0; use_lake = 0
  sfcemis = emis_wat; xcosz = 0.0_kp
  ! Cold start (nstf_name(2) = 1): the scheme's own reset state, tref = tsfco.
  tref = static(:,6); tsfco = static(:,6)
  xt = 0; xs = 0; xu = 0; xv = 0; xz = 20.0_kp; zm = 0; xtts = 0; xzts = 0
  dt_cool = 0; z_c = 0; c_0 = 0; c_d = 0; w_0 = 0; w_d = 0; d_conv = 0; ifd = 0; qrain = 0
  z0rl_wat = static(:,7); z0rl_lnd = 10.0_kp; z0rl_ice = 1.0_kp; z0rl_wav = static(:,7)
  ustar_wat = 0.2_kp; ustar_lnd = 0.2_kp; ustar_ice = 0.2_kp
  cm_wat = 0; cm_lnd = 0; cm_ice = 0; ch_wat = 0; ch_lnd = 0; ch_ice = 0; rb_wat = 0; rb_lnd = 0; rb_ice = 0
  stress_wat = 0; stress_lnd = 0; stress_ice = 0; fm_wat = 0; fm_lnd = 0; fm_ice = 0
  fh_wat = 0; fh_lnd = 0; fh_ice = 0; fm10_wat = 0; fm10_lnd = 0; fm10_ice = 0
  fh2_wat = 0; fh2_lnd = 0; fh2_ice = 0; ztmax_wat = 0; ztmax_lnd = 0; ztmax_ice = 0

  open(20, file=trim(outpath), access='stream', form='unformatted', status='replace')
  write(20) ncol, NIN, NST, nsteps, idt

  do kdt = 1, nsteps
     t = real(kdt-1, kp) * dt / 3600.0_kp
     f0 = min(int(t), nframe-2); f1 = f0 + 1; w = t - real(f0, kp)
     fr = (1.0_kp - w) * frames(:,:,f0+1) + w * frames(:,:,f1+1)
     ps = fr(:,1); t1 = fr(:,2); q1 = fr(:,3); u1 = fr(:,4); v1 = fr(:,5)
     prsl1 = fr(:,6); z1 = fr(:,7); sfcnsw = fr(:,8); dlwflx = fr(:,9) * emis_wat
     rain = max(fr(:,10), 0.0_kp) * dt * 1.0e-3_kp     ! lwe thickness on the step (m)
     prsik1 = (ps * 1.0e-5_kp) ** con_rocp
     prslk1 = (prsl1 * 1.0e-5_kp) ** con_rocp
     prslki = prsik1 / prslk1
     wind = max(sqrt(u1*u1 + v1*v1), 1.0_kp)
     solhr = mod(real(hour0, kp) + t, 24.0_kp)
     do i = 1, ncol
        if (wet(i)) then
           tsfc_wat(i) = tsfco(i); tsurf_wat(i) = tsfco(i)
        else
           tsfc_wat(i) = tsfco(i); tsurf_wat(i) = tsfco(i)
        endif
     enddo
     flag_iter = .true.; flag_guess = .false.
     qsurf = 0; gflux = 0; cmm = 0; chh = 0; evap = 0; hflx = 0; ep = 0; tseal = tsfco
     do iter = 1, 2
        call sfc_diff_run(ncol, con_fvirt, con_eps, con_epsm1, con_g, ps, t1, q1, z1, garea, wind, &
             prsl1, prslki, prsik1, prslk1, zero_a, vegtype, zero_a, 1, zero_a, zero_a, &
             flag_iter, .true., lakefreeze, zero_a, zero_a, u1, v1, 0, u1, v1, zero_a, zero_a, .false., &
             wet, dry, icy, .true., tsfc_wat, tsfc_wat, tsfc_wat, tsurf_wat, tsurf_wat, tsurf_wat, &
             z0rl_wat, z0rl_lnd, z0rl_ice, z0rl_wav, ustar_wat, ustar_lnd, ustar_ice, &
             cm_wat, cm_lnd, cm_ice, ch_wat, ch_lnd, ch_ice, rb_wat, rb_lnd, rb_ice, &
             stress_wat, stress_lnd, stress_ice, fm_wat, fm_lnd, fm_ice, fh_wat, fh_lnd, fh_ice, &
             fm10_wat, fm10_lnd, fm10_ice, fh2_wat, fh2_lnd, fh2_ice, ztmax_wat, ztmax_lnd, ztmax_ice, &
             zvfun, errmsg, errflg)
        if (errflg /= 0) then
           print *, 'sfc_diff: ', trim(errmsg); stop 2
        endif
        do i = 1, ncol                                   ! GFS_surface_loop_control_part1
           if (iter == 1 .and. wind(i) < 2.0d0) flag_guess(i) = .true.
        enddo
        write(20) kdt, iter, solhr
        call put_inputs()
        call put_state()
        call sfc_nst_pre_run(ncol, wet, con_tice, tsfco, tsurf_wat, tseal, xt, xz, dt_cool, z_c, tref, &
             .false., oceanfrac, 1, errmsg, errflg)
        call sfc_nst_run(ncol, con_hvap, con_cp, con_hfus, con_jcal, con_eps, con_epsm1, con_fvirt, con_rd, &
             con_rhw0, con_pi, con_tice, con_sbc, ps, u1, v1, zero_a, zero_a, .false., t1, q1, tref, &
             cm_wat, ch_wat, .true., fm_wat, fm10_wat, prsl1, prslki, prsik1, prslk1, wet, use_lake, xlon, &
             sinlat, stress_wat, sfcemis, dlwflx, sfcnsw, rain, dt, kdt, solhr, xcosz, wind, flag_iter, &
             flag_guess, 2, 0, 0, .false., 1, .true., tseal, tsurf_wat, xt, xs, xu, xv, xz, zm, xtts, xzts, &
             dt_cool, z_c, c_0, c_d, w_0, w_d, d_conv, ifd, qrain, qsurf, gflux, cmm, chh, evap, hflx, ep, &
             errmsg, errflg)
        if (errflg /= 0) then
           print *, 'sfc_nst: ', trim(errmsg); stop 3
        endif
        call sfc_nst_post_run(ncol, kdt, 0.0_kp, con_tice, wet, use_lake, icy, zero_a, zero_a, 2, 0, 0, &
             xt, xz, dt_cool, z_c, tref, xlon, tsurf_wat, tsfc_wat, 1, dtzm, errmsg, errflg)
        call put_state()
        write(20) dtzm
        do i = 1, ncol                                   ! GFS_surface_loop_control_part2
           flag_iter(i) = .false.; flag_guess(i) = .false.
           if (iter == 1 .and. wind(i) < 2.0d0) then
              if (wet(i)) flag_iter(i) = .true.
           endif
        enddo
     enddo
     do i = 1, ncol                                      ! GFS_surface_composites_post
        if (wet(i)) tsfco(i) = tsfc_wat(i)
     enddo
  enddo
  close(20)
  print '(a,i0,a,i0,a)', 'nsst_ref_driver: ', ncol, ' columns, ', nsteps, ' steps'

contains

  subroutine put_inputs()
    real(kp) :: lg(ncol, 4)
    lg(:,1) = merge(1.0_kp, 0.0_kp, flag_iter)
    lg(:,2) = merge(1.0_kp, 0.0_kp, flag_guess)
    lg(:,3) = merge(1.0_kp, 0.0_kp, wet)
    lg(:,4) = oceanfrac
    write(20) ps, u1, v1, t1, q1, cm_wat, ch_wat, fm_wat, fm10_wat, prsl1, prslki, prsik1, prslk1, &
         stress_wat, sfcemis, dlwflx, sfcnsw, rain, wind, tsfco, lg(:,1), lg(:,2), lg(:,3), lg(:,4), xlon, sinlat
  end subroutine put_inputs

  subroutine put_state()
    write(20) tsurf_wat, tseal, tsfc_wat, tref, xt, xs, xu, xv, xz, zm, xtts, xzts, dt_cool, z_c, &
         c_0, c_d, w_0, w_d, d_conv, ifd, qrain, qsurf, gflux, cmm, chh, evap, hflx, ep
  end subroutine put_state

end program nsst_ref_driver
