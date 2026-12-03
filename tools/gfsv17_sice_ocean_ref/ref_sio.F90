! Reference driver for GFS v17 sea ice (sfc_sice) and the GFS open-water flux route (sfc_ocean):
! calls the pinned ccpp-physics 8b1a00854f routines, built with the UFS 64-bit flags.
! Columns are X(n, NF) binary64 (stream: int64 n, int64 NF, then X), field order in FIELDS below
! (the same list as gpuwm/core/gfs_sice_ocean.py COLUMN_FIELDS).
! Usage: ref_sio in.bin out_prefix delt thsfc_loc lseaspray nsteps
!   nsteps == 1: writes <out>.1.bin (after sfc_ocean) and <out>.2.bin (after sfc_sice)
!   nsteps  > 1: runs nsteps x (sfc_ocean, sfc_sice) with the per-step inputs reset each step and
!                the ice state (hice fice tice weasd tiice) carried; writes <out>.9.bin
! Usage: ref_sio --fpvs out.bin   writes fpvs(t) on t = 170 K + j*0.0007 K, j = 0..242856
program ref_sio
  use ccpp_kinds, only: kind_phys
  use funcphys, only: gpvs, fpvs
  use physcons, only: con_g, con_rd, con_cp, con_hvap, con_eps, con_epsm1, con_fvirt, &
                      con_t0c, con_tice, con_sbc
  use sfc_ocean, only: sfc_ocean_run
  use sfc_sice, only: sfc_sice_run
  implicit none
  integer, parameter :: NF = 55
  integer, parameter :: F_ps=1, F_u1=2, F_v1=3, F_t1=4, F_q1=5, F_prsl1=6, F_prslki=7, F_prsik1=8, &
       F_prslk1=9, F_wind=10, F_tsfc_wat=11, F_cm_wat=12, F_ch_wat=13, F_fm_wat=14, F_fm10_wat=15, &
       F_cm_ice=16, F_ch_ice=17, F_semis_ice=18, F_dlwflx_ice=19, F_sfcnsw=20, F_sfcdsw=21,         &
       F_srflag=22, F_hice=23, F_fice=24, F_tice=25, F_weasd_ice=26, F_tprcp_ice=27, F_tiice1=28,  &
       F_tiice2=29, F_ep1d_ice=30, F_snowd_ice=31, F_qss_ice=32, F_qss_wat=33, F_snowmt=34,         &
       F_gflx_ice=35, F_cmm_ice=36, F_chh_ice=37, F_evap_ice=38, F_evap_wat=39, F_hflx_ice=40,      &
       F_hflx_wat=41, F_wet=42, F_islmsk_cice=43, F_flag_iter=44, F_use_lake_model=45,             &
       F_qsurf_wat=46, F_cmm_wat=47, F_chh_wat=48, F_gflx_wat=49, F_ep1d_wat=50, F_usfco=51,       &
       F_vsfco=52, F_column_class=53, F_lat=54, F_lon=55
  integer(8) :: hdr(2)
  integer :: n, s, nsteps, errflg, j
  real(kind_phys), allocatable :: X(:,:), X0(:,:), tt(:), pv(:)
  logical, allocatable :: wet(:), flag_iter(:)
  integer, allocatable :: islmsk(:), lakem(:)
  real(kind_phys) :: delt
  integer :: thsfc_loc, lseaspray
  character(len=512) :: fin, fout, a
  character(len=512) :: errmsg

  call gpvs()
  call get_command_argument(1, fin)
  if (trim(fin) == '--fpvs') then
    call get_command_argument(2, fout)
    allocate(tt(0:242856), pv(0:242856))
    do j = 0, 242856
      tt(j) = 170.0_kind_phys + real(j, kind_phys)*0.0007_kind_phys
    end do
    pv = fpvs(tt)
    open(11, file=trim(fout), access='stream', form='unformatted', status='replace')
    write(11) tt, pv
    close(11)
    stop
  end if
  call get_command_argument(2, fout)
  call get_command_argument(3, a); read(a, *) delt
  call get_command_argument(4, a); read(a, *) thsfc_loc
  call get_command_argument(5, a); read(a, *) lseaspray
  call get_command_argument(6, a); read(a, *) nsteps

  open(10, file=trim(fin), access='stream', form='unformatted', status='old')
  read(10) hdr
  n = int(hdr(1))
  if (int(hdr(2)) /= NF) stop 'field count differs'
  allocate(X(n, NF), X0(n, NF))
  read(10) X
  close(10)
  X0 = X
  allocate(wet(n), flag_iter(n), islmsk(n), lakem(n))
  wet = X(:,F_wet) /= 0
  flag_iter = X(:,F_flag_iter) /= 0
  islmsk = nint(X(:,F_islmsk_cice))
  lakem = nint(X(:,F_use_lake_model))

  do s = 1, nsteps
    if (s > 1) then   ! per-step inputs come back; the ice state is carried
      X(:, 1:22) = X0(:, 1:22)
      X(:, F_tprcp_ice) = X0(:, F_tprcp_ice)
      X(:, F_ep1d_ice) = X0(:, F_ep1d_ice)
      X(:, F_tsfc_wat) = X0(:, F_tsfc_wat)
    end if
    call sfc_ocean_run(im=n, hvap=con_hvap, cp=con_cp, rd=con_rd, eps=con_eps, epsm1=con_epsm1,    &
         rvrdm1=con_fvirt, ps=X(:,F_ps), u1=X(:,F_u1), v1=X(:,F_v1), t1=X(:,F_t1), q1=X(:,F_q1),     &
         tskin=X(:,F_tsfc_wat), cm=X(:,F_cm_wat), ch=X(:,F_ch_wat), lseaspray=(lseaspray/=0),        &
         fm=X(:,F_fm_wat), fm10=X(:,F_fm10_wat), usfco=X(:,F_usfco), vsfco=X(:,F_vsfco),             &
         use_oceanuv=.false., prsl1=X(:,F_prsl1), prslki=X(:,F_prslki), wet=wet,                      &
         use_lake_model=lakem, wind=X(:,F_wind), flag_iter=flag_iter, use_med_flux=.false.,          &
         qsurf=X(:,F_qsurf_wat), cmm=X(:,F_cmm_wat), chh=X(:,F_chh_wat), gflux=X(:,F_gflx_wat),       &
         evap=X(:,F_evap_wat), hflx=X(:,F_hflx_wat), ep=X(:,F_ep1d_wat), errmsg=errmsg, errflg=errflg)
    if (errflg /= 0) stop 'sfc_ocean error'
    if (nsteps == 1) call dump(1)
    call sfc_sice_run(im=n, kice=2, sbc=con_sbc, hvap=con_hvap, tgice=con_tice, cp=con_cp,          &
         eps=con_eps, epsm1=con_epsm1, rvrdm1=con_fvirt, grav=con_g, t0c=con_t0c, rd=con_rd,         &
         ps=X(:,F_ps), t1=X(:,F_t1), q1=X(:,F_q1), delt=delt, sfcemis=X(:,F_semis_ice),              &
         dlwflx=X(:,F_dlwflx_ice), sfcnsw=X(:,F_sfcnsw), sfcdsw=X(:,F_sfcdsw), srflag=X(:,F_srflag), &
         cm=X(:,F_cm_ice), ch=X(:,F_ch_ice), prsl1=X(:,F_prsl1), prslki=X(:,F_prslki),               &
         prsik1=X(:,F_prsik1), prslk1=X(:,F_prslk1), wind=X(:,F_wind), flag_iter=flag_iter,          &
         use_lake_model=lakem, lprnt=.false., ipr=1, thsfc_loc=(thsfc_loc/=0),                        &
         hice=X(:,F_hice), fice=X(:,F_fice), tice=X(:,F_tice), weasd=X(:,F_weasd_ice),               &
         tsfc_wat=X(:,F_tsfc_wat), tprcp=X(:,F_tprcp_ice), tiice=X(:,F_tiice1:F_tiice2),             &
         ep=X(:,F_ep1d_ice), snwdph=X(:,F_snowd_ice), qss_i=X(:,F_qss_ice), qss_w=X(:,F_qss_wat),    &
         snowmt=X(:,F_snowmt), gflux=X(:,F_gflx_ice), cmm=X(:,F_cmm_ice), chh=X(:,F_chh_ice),        &
         evapi=X(:,F_evap_ice), evapw=X(:,F_evap_wat), hflxi=X(:,F_hflx_ice), hflxw=X(:,F_hflx_wat), &
         islmsk=islmsk, errmsg=errmsg, errflg=errflg)
    if (errflg /= 0) stop 'sfc_sice error'
    if (nsteps == 1) call dump(2)
  end do
  if (nsteps > 1) call dump(9)

contains
  subroutine dump(k)
    integer, intent(in) :: k
    character(len=600) :: name
    write(name, '(a,".",i1,".bin")') trim(fout), k
    open(11, file=trim(name), access='stream', form='unformatted', status='replace')
    write(11) hdr
    write(11) X
    close(11)
  end subroutine
end program ref_sio
