! Reference driver for the GFS v17 surface group: calls the pinned ccpp-physics routines
! (8b1a00854f) on columns stored as S(ncol, nfield) binary64, field order from fields.inc
! (generated from gpuwm/core/kernels/gfs_surface.cu's GFS_SFC_FIELDS).  Writes S after every
! stage to <out>.<stage>.bin.  Usage: gs_ref_driver in.bin out_prefix config.txt
program gs_ref_driver
  use ccpp_kinds, only: kind_phys
  use funcphys, only: gpvs
  use physcons, only: con_g, con_rd, con_cp, con_rv, con_hvap, con_eps, con_epsm1, con_fvirt, &
                      con_t0c, con_tice, con_sbc, con_rocp
  use GFS_surface_generic_pre, only: GFS_surface_generic_pre_run
  use GFS_surface_composites_pre, only: GFS_surface_composites_pre_run
  use GFS_surface_composites_inter, only: GFS_surface_composites_inter_run
  use sfc_diff, only: sfc_diff_run
  use GFS_surface_loop_control_part1, only: GFS_surface_loop_control_part1_run
  use GFS_surface_loop_control_part2, only: GFS_surface_loop_control_part2_run
  use sfc_ocean, only: sfc_ocean_run
  use sfc_sice, only: sfc_sice_run
  use GFS_surface_composites_post, only: GFS_surface_composites_post_run
  use sfc_diag, only: sfc_diag_run
  use sfc_diag_post, only: sfc_diag_post_run
  use GFS_surface_generic_post, only: GFS_surface_generic_post_run
  implicit none
  include 'fields.inc'
  integer(8) :: hdr(2)
  integer :: n, nf, iter, stage, errflg, i
  real(kind_phys), allocatable :: S(:,:), S0(:,:)
  integer, parameter :: reset_huge(53) = [ &
    F_cm_wat, F_ch_wat, F_chh_wat, F_cmm_wat, F_ep1d_wat, F_evap_wat, F_fh_wat, F_fh2_wat, F_fm_wat, &
    F_fm10_wat, F_hflx_wat, F_qss_wat, F_rb_wat, F_stress_wat, F_tprcp_wat, F_tsurf_wat, F_uustar_wat, &
    F_cm_lnd, F_ch_lnd, F_chh_lnd, F_cmm_lnd, F_ep1d_lnd, F_evap_lnd, F_fh_lnd, F_fh2_lnd, F_fm_lnd, &
    F_fm10_lnd, F_hflx_lnd, F_qss_lnd, F_rb_lnd, F_stress_lnd, F_tprcp_lnd, F_tsurf_lnd, F_uustar_lnd, &
    F_cm_ice, F_ch_ice, F_chh_ice, F_cmm_ice, F_ep1d_ice, F_evap_ice, F_fh_ice, F_fh2_ice, F_fm_ice, &
    F_fm10_ice, F_hflx_ice, F_qss_ice, F_rb_ice, F_stress_ice, F_tprcp_ice, F_tsurf_ice, F_uustar_ice, &
    F_tsfc_wat, F_wind]
  integer, parameter :: reset_zero(23) = [ &
    F_ztmax_wat, F_ztmax_lnd, F_ztmax_ice, F_gflx_wat, F_gflx_lnd, F_gflx_ice, F_gflx, F_ep1d, F_cd, &
    F_cdq, F_rb, F_stress, F_zvfun, F_frland, F_flag_guess, F_flag_cice, F_flag_lakefreeze, F_dry, &
    F_icy, F_wet, F_islmsk, F_islmsk_cice, F_gabsbdlw_ice]
  character(len=512) :: fin, fout, fcfg, errmsg
  ! configuration (config.txt: one "name value" a line)
  integer :: frac_grid, ivegsrc, isot, sfc_z0_type, redrag, thsfc_loc, lseaspray, nstf_name1, kdt
  integer :: lheatstrg, lssav, opt_diag, lsm_is_noahmp, nloop
  real(kind_phys) :: delt, min_seaice, min_lakeice, h0facu, h0facs
  logical, allocatable :: lake(:), dry(:), wet(:), icy(:), flag_iter(:), flag_guess(:), flag_lakefreeze(:), flag_cice(:)
  integer, allocatable :: islmsk(:), islmsk_cice(:), vtype(:), stype(:), scolor(:), slope(:)
  integer, allocatable :: vtype_save(:), stype_save(:), scolor_save(:), slope_save(:), use_lake_model(:)
  real(kind_phys), allocatable :: tiice(:,:), stc(:,:), phil(:,:), d1(:), d2(:), d3(:), d4(:), d5(:), d6(:)
  real(kind_phys), allocatable :: z01d(:), zt1d(:), bexp1d(:), xlai1d(:), vegf1d(:), smcwlt2(:), smcref2(:)
  real(kind_phys), allocatable :: zero1(:), acc(:,:)
  real(kind_phys) :: lndp_vgf
  integer, parameter :: lsm_noahmp = 2, lsm_ruc = 3, iopt_lake_clm = 2

  call get_command_argument(1, fin)
  call get_command_argument(2, fout)
  call get_command_argument(3, fcfg)
  call read_config()
  open(10, file=trim(fin), access='stream', form='unformatted', status='old')
  read(10) hdr
  n = int(hdr(1)); nf = int(hdr(2))
  if (nf /= GFS_SFC_NFIELDS) stop 'field count differs from fields.inc'
  allocate(S(n, nf), S0(n, nf))
  read(10) S
  close(10)
  call gpvs()
  allocate(lake(n), dry(n), wet(n), icy(n), flag_iter(n), flag_guess(n), flag_lakefreeze(n), flag_cice(n))
  allocate(islmsk(n), islmsk_cice(n), vtype(n), stype(n), scolor(n), slope(n), use_lake_model(n))
  allocate(vtype_save(n), stype_save(n), scolor_save(n), slope_save(n))
  allocate(tiice(n,2), stc(n,4), phil(n,1), d1(n), d2(n), d3(n), d4(n), d5(n), d6(n))
  allocate(z01d(n), zt1d(n), bexp1d(n), xlai1d(n), vegf1d(n), smcwlt2(n), smcref2(n), zero1(n), acc(n,40))
  zero1 = 0; acc = 0; stc = 0; use_lake_model = 0; stype = 1; scolor = 1; slope = 1
  flag_lakefreeze = .false.; lake = .false.

  ! stage 0: GFS_interstitial_reset (CCPP_typedefs.F90:1407-1783) for the fields the group reads.
  ! islmsk = nint(slmsk) (GFS_suite_interstitial_1) is made inside generic_pre's stage below.
  S0 = S
  do i = 1, size(reset_huge)
    S(:, reset_huge(i)) = 9.9692099683868690E36_kind_phys
  end do
  do i = 1, size(reset_zero)
    S(:, reset_zero(i)) = 0
  end do
  S(:, F_flag_iter) = 1
  call dump(0)

  ! stage 1: GFS_suite_interstitial_1's islmsk, then GFS_surface_generic_pre
  call pull()
  islmsk = nint(S(:,F_slmsk))
  phil(:,1) = S(:,F_phil1)
  call GFS_surface_generic_pre_run(nthreads=1, im=n, levs=1, vfrac=S(:,F_vfrac), islmsk=islmsk, isot=isot, &
       ivegsrc=ivegsrc, stype=stype, scolor=scolor, vtype=vtype, slope=slope, prsik_1=S(:,F_prsik1),    &
       prslk_1=S(:,F_prslk1), tsfc=S(:,F_tsfc), phil=phil, con_g=con_g, sigmaf=S(:,F_sigmaf),            &
       work3=S(:,F_work3), zlvl=S(:,F_zlvl), lndp_type=0, n_var_lndp=0, z01d=z01d, zt1d=zt1d,             &
       bexp1d=bexp1d, xlai1d=xlai1d, vegf1d=vegf1d, lndp_vgf=lndp_vgf, cplflx=.false.,                   &
       flag_cice=flag_cice, islmsk_cice=islmsk_cice, wind=S(:,F_wind), u1=S(:,F_u1), v1=S(:,F_v1),       &
       cnvwind=S(:,F_cnvwind), smcwlt2=smcwlt2, smcref2=smcref2, vtype_save=vtype_save,                  &
       stype_save=stype_save, scolor_save=scolor_save, slope_save=slope_save, errmsg=errmsg, errflg=errflg)
  call check('generic_pre')
  S(:,F_vegtype_save) = real(vtype_save, kind_phys)
  S(:,F_prslki) = S(:,F_work3)   ! sfc_diff's prslki is generic_pre's work3 (same standard name)
  call push(); call dump(1)

  ! stage 2: GFS_surface_composites_pre
  call pull()
  call GFS_surface_composites_pre_run(im=n, lkm=0, frac_grid=(frac_grid/=0), iopt_lake=1,               &
       iopt_lake_clm=iopt_lake_clm, flag_cice=flag_cice, cplflx=.false., cplice=.false., cplwav2atm=.false., &
       lsm=2, lsm_ruc=lsm_ruc, use_cdeps_data=.false., landfrac=S(:,F_landfrac), lakefrac=S(:,F_lakefrac), &
       lakedepth=zero1, oceanfrac=S(:,F_oceanfrac), frland=S(:,F_frland), dry=dry, icy=icy, lake=lake,     &
       use_lake_model=use_lake_model, wet=wet, hice=S(:,F_hice), cice=S(:,F_cice), zorlo=S(:,F_zorlo),   &
       zorll=S(:,F_zorll), zorli=S(:,F_zorli), snowd=S(:,F_snowd), snowd_lnd=S(:,F_snowd_lnd),            &
       snowd_ice=S(:,F_snowd_ice), tprcp=S(:,F_tprcp), tprcp_wat=S(:,F_tprcp_wat), tgrs1=S(:,F_tgrs1),    &
       tprcp_lnd=S(:,F_tprcp_lnd), tprcp_ice=S(:,F_tprcp_ice), uustar=S(:,F_uustar),                      &
       uustar_wat=S(:,F_uustar_wat), uustar_lnd=S(:,F_uustar_lnd), uustar_ice=S(:,F_uustar_ice),         &
       weasd=S(:,F_weasd), weasd_lnd=S(:,F_weasd_lnd), weasd_ice=S(:,F_weasd_ice), ep1d_ice=S(:,F_ep1d_ice), &
       tsfc=S(:,F_tsfc), tsfco=S(:,F_tsfco), tsfcl=S(:,F_tsfcl), tsfc_wat=S(:,F_tsfc_wat), tisfc=S(:,F_tisfc), &
       tsurf_wat=S(:,F_tsurf_wat), tsurf_lnd=S(:,F_tsurf_lnd), tsurf_ice=S(:,F_tsurf_ice),                &
       gflx_ice=S(:,F_gflx_ice), tgice=con_tice, islmsk=islmsk, islmsk_cice=islmsk_cice, slmsk=S(:,F_slmsk), &
       qss=S(:,F_qss), qss_wat=S(:,F_qss_wat), qss_lnd=S(:,F_qss_lnd), qss_ice=S(:,F_qss_ice),            &
       min_lakeice=min_lakeice, min_seaice=min_seaice, kdt=kdt, huge=9.9692099683868690E36_kind_phys,     &
       errmsg=errmsg, errflg=errflg)
  call check('composites_pre')
  call push(); call dump(2)

  ! stage 3: GFS_surface_composites_inter
  call pull()
  call GFS_surface_composites_inter_run(im=n, dry=dry, icy=icy, wet=wet, semis_wat=S(:,F_semis_wat),   &
       semis_lnd=S(:,F_semis_lnd), semis_ice=S(:,F_semis_ice), adjsfcdlw=S(:,F_adjsfcdlw),               &
       gabsbdlw_lnd=S(:,F_gabsbdlw_lnd), gabsbdlw_ice=S(:,F_gabsbdlw_ice), gabsbdlw_wat=S(:,F_gabsbdlw_wat), &
       adjsfcusw=S(:,F_adjsfcusw), adjsfcdsw=S(:,F_adjsfcdsw), adjsfcnsw=S(:,F_adjsfcnsw),                &
       errmsg=errmsg, errflg=errflg)
  call check('composites_inter')
  call push(); call dump(3)

  stage = 3
  do iter = 1, nloop
    call pull()
    call sfc_diff_run(im=n, rvrdm1=con_fvirt, eps=con_eps, epsm1=con_epsm1, grav=con_g, ps=S(:,F_ps),   &
         t1=S(:,F_t1), q1=S(:,F_q1), z1=S(:,F_z1), garea=S(:,F_garea), wind=S(:,F_wind),                 &
         prsl1=S(:,F_prsl1), prslki=S(:,F_prslki), prsik1=S(:,F_prsik1), prslk1=S(:,F_prslk1),           &
         sigmaf=S(:,F_sigmaf), vegtype=nint(S(:,F_vegtype)), shdmax=S(:,F_shdmax), ivegsrc=ivegsrc,       &
         z0pert=S(:,F_z0pert), ztpert=S(:,F_ztpert), flag_iter=flag_iter, redrag=(redrag/=0),            &
         flag_lakefreeze=flag_lakefreeze, lakefrac=S(:,F_lakefrac), fice=S(:,F_cice),                     &
         u10m=S(:,F_u10m), v10m=S(:,F_v10m), sfc_z0_type=sfc_z0_type, u1=S(:,F_u1), v1=S(:,F_v1),        &
         usfco=S(:,F_usfco), vsfco=S(:,F_vsfco), use_oceanuv=.false., wet=wet, dry=dry, icy=icy,         &
         thsfc_loc=(thsfc_loc/=0), tskin_wat=S(:,F_tsfc_wat), tskin_lnd=S(:,F_tsfcl),                     &
         tskin_ice=S(:,F_tisfc), tsurf_wat=S(:,F_tsurf_wat), tsurf_lnd=S(:,F_tsurf_lnd),                 &
         tsurf_ice=S(:,F_tsurf_ice), z0rl_wat=S(:,F_zorlo), z0rl_lnd=S(:,F_zorll), z0rl_ice=S(:,F_zorli), &
         z0rl_wav=S(:,F_z0rl_wav), ustar_wat=S(:,F_uustar_wat), ustar_lnd=S(:,F_uustar_lnd),             &
         ustar_ice=S(:,F_uustar_ice), cm_wat=S(:,F_cm_wat), cm_lnd=S(:,F_cm_lnd), cm_ice=S(:,F_cm_ice),   &
         ch_wat=S(:,F_ch_wat), ch_lnd=S(:,F_ch_lnd), ch_ice=S(:,F_ch_ice), rb_wat=S(:,F_rb_wat),          &
         rb_lnd=S(:,F_rb_lnd), rb_ice=S(:,F_rb_ice), stress_wat=S(:,F_stress_wat),                       &
         stress_lnd=S(:,F_stress_lnd), stress_ice=S(:,F_stress_ice), fm_wat=S(:,F_fm_wat),               &
         fm_lnd=S(:,F_fm_lnd), fm_ice=S(:,F_fm_ice), fh_wat=S(:,F_fh_wat), fh_lnd=S(:,F_fh_lnd),          &
         fh_ice=S(:,F_fh_ice), fm10_wat=S(:,F_fm10_wat), fm10_lnd=S(:,F_fm10_lnd), fm10_ice=S(:,F_fm10_ice), &
         fh2_wat=S(:,F_fh2_wat), fh2_lnd=S(:,F_fh2_lnd), fh2_ice=S(:,F_fh2_ice),                          &
         ztmax_wat=S(:,F_ztmax_wat), ztmax_lnd=S(:,F_ztmax_lnd), ztmax_ice=S(:,F_ztmax_ice),             &
         zvfun=S(:,F_zvfun), errmsg=errmsg, errflg=errflg)
    call check('sfc_diff')
    call GFS_surface_loop_control_part1_run(im=n, iter=iter, wind=S(:,F_wind), flag_guess=flag_guess,  &
         errmsg=errmsg, errflg=errflg)
    call push(); stage = stage + 1; call dump(stage)
    call pull()
    call sfc_ocean_run(im=n, hvap=con_hvap, cp=con_cp, rd=con_rd, eps=con_eps, epsm1=con_epsm1,         &
         rvrdm1=con_fvirt, ps=S(:,F_ps), u1=S(:,F_u1), v1=S(:,F_v1), t1=S(:,F_t1), q1=S(:,F_q1),         &
         tskin=S(:,F_tsfc_wat), cm=S(:,F_cm_wat), ch=S(:,F_ch_wat), lseaspray=(lseaspray/=0),            &
         fm=S(:,F_fm_wat), fm10=S(:,F_fm10_wat), usfco=S(:,F_usfco), vsfco=S(:,F_vsfco),                 &
         use_oceanuv=.false., prsl1=S(:,F_prsl1), prslki=S(:,F_prslki), wet=wet,                          &
         use_lake_model=use_lake_model, wind=S(:,F_wind), flag_iter=flag_iter, use_med_flux=.false.,    &
         qsurf=S(:,F_qss_wat), cmm=S(:,F_cmm_wat), chh=S(:,F_chh_wat), gflux=S(:,F_gflx_wat),             &
         evap=S(:,F_evap_wat), hflx=S(:,F_hflx_wat), ep=S(:,F_ep1d_wat), errmsg=errmsg, errflg=errflg)
    call check('sfc_ocean')
    call push(); stage = stage + 1; call dump(stage)
    call pull()
    ! land model stand-in: Noah-MP's own answers from the run, written where Noah-MP writes them
    do i = 1, n
      if (dry(i) .and. flag_iter(i)) then
        S(i,F_tsurf_lnd) = S0(i,F_tsurf_lnd); S(i,F_tsfcl) = S0(i,F_tsurf_lnd)
        S(i,F_hflx_lnd) = S0(i,F_hflx_lnd); S(i,F_evap_lnd) = S0(i,F_evap_lnd)
        S(i,F_ep1d_lnd) = S0(i,F_ep1d_lnd); S(i,F_qss_lnd) = S0(i,F_qss_lnd)
        S(i,F_gflx_lnd) = S0(i,F_gflx_lnd); S(i,F_cmm_lnd) = S0(i,F_cmm_lnd)
        S(i,F_chh_lnd) = S0(i,F_chh_lnd)
      end if
    end do
    tiice(:,1) = S(:,F_tiice1); tiice(:,2) = S(:,F_tiice2)
    call sfc_sice_run(im=n, kice=2, sbc=con_sbc, hvap=con_hvap, tgice=con_tice, cp=con_cp, eps=con_eps, &
         epsm1=con_epsm1, rvrdm1=con_fvirt, grav=con_g, t0c=con_t0c, rd=con_rd, ps=S(:,F_ps),            &
         t1=S(:,F_t1), q1=S(:,F_q1), delt=delt, sfcemis=S(:,F_semis_ice), dlwflx=S(:,F_gabsbdlw_ice),    &
         sfcnsw=S(:,F_adjsfcnsw), sfcdsw=S(:,F_adjsfcdsw), srflag=S(:,F_srflag), cm=S(:,F_cm_ice),        &
         ch=S(:,F_ch_ice), prsl1=S(:,F_prsl1), prslki=S(:,F_prslki), prsik1=S(:,F_prsik1),               &
         prslk1=S(:,F_prslk1), wind=S(:,F_wind), flag_iter=flag_iter, use_lake_model=use_lake_model,      &
         lprnt=.false., ipr=1, thsfc_loc=(thsfc_loc/=0), hice=S(:,F_hice), fice=S(:,F_cice),             &
         tice=S(:,F_tisfc), weasd=S(:,F_weasd_ice), tsfc_wat=S(:,F_tsfc_wat), tprcp=S(:,F_tprcp_ice),    &
         tiice=tiice, ep=S(:,F_ep1d_ice), snwdph=S(:,F_snowd_ice), qss_i=S(:,F_qss_ice),                 &
         qss_w=S(:,F_qss_wat), snowmt=S(:,F_snowmt), gflux=S(:,F_gflx_ice), cmm=S(:,F_cmm_ice),           &
         chh=S(:,F_chh_ice), evapi=S(:,F_evap_ice), evapw=S(:,F_evap_wat), hflxi=S(:,F_hflx_ice),         &
         hflxw=S(:,F_hflx_wat), islmsk=islmsk_cice, errmsg=errmsg, errflg=errflg)
    call check('sfc_sice')
    S(:,F_tiice1) = tiice(:,1); S(:,F_tiice2) = tiice(:,2)
    call GFS_surface_loop_control_part2_run(im=n, lsm=2, lsm_noahmp=lsm_noahmp*lsm_is_noahmp + 99*(1-lsm_is_noahmp), &
         iter=iter, wind=S(:,F_wind), flag_guess=flag_guess, flag_iter=flag_iter, dry=dry, wet=wet,       &
         icy=icy, nstf_name1=nstf_name1, errmsg=errmsg, errflg=errflg)
    call push(); stage = stage + 1; call dump(stage)
  end do

  call pull()
  tiice(:,1) = S(:,F_tiice1); tiice(:,2) = S(:,F_tiice2)
  call GFS_surface_composites_post_run(im=n, kice=2, km=4, rd=con_rd, rvrdm1=con_fvirt, cplflx=.false., &
       cplwav2atm=.false., cpl_fire=.false., frac_grid=(frac_grid/=0), flag_cice=flag_cice,              &
       thsfc_loc=(thsfc_loc/=0), islmsk=islmsk, dry=dry, wet=wet, icy=icy, use_cdeps_data=.false.,        &
       wind=S(:,F_wind), t1=S(:,F_t1), q1=S(:,F_q1), prsl1=S(:,F_prsl1), landfrac=S(:,F_landfrac),       &
       lakefrac=S(:,F_lakefrac), oceanfrac=S(:,F_oceanfrac), zorl=S(:,F_zorl), zorlo=S(:,F_zorlo),       &
       zorll=S(:,F_zorll), zorli=S(:,F_zorli), garea=S(:,F_garea), frac_ice=.true., cd=S(:,F_cd),        &
       cd_wat=S(:,F_cm_wat), cd_lnd=S(:,F_cm_lnd), cd_ice=S(:,F_cm_ice), cdq=S(:,F_cdq),                 &
       cdq_wat=S(:,F_ch_wat), cdq_lnd=S(:,F_ch_lnd), cdq_ice=S(:,F_ch_ice), rb=S(:,F_rb),                &
       rb_wat=S(:,F_rb_wat), rb_lnd=S(:,F_rb_lnd), rb_ice=S(:,F_rb_ice), stress=S(:,F_stress),           &
       stress_wat=S(:,F_stress_wat), stress_lnd=S(:,F_stress_lnd), stress_ice=S(:,F_stress_ice),         &
       ffmm=S(:,F_ffmm), ffmm_wat=S(:,F_fm_wat), ffmm_lnd=S(:,F_fm_lnd), ffmm_ice=S(:,F_fm_ice),         &
       ffhh=S(:,F_ffhh), ffhh_wat=S(:,F_fh_wat), ffhh_lnd=S(:,F_fh_lnd), ffhh_ice=S(:,F_fh_ice),         &
       uustar=S(:,F_uustar), uustar_wat=S(:,F_uustar_wat), uustar_lnd=S(:,F_uustar_lnd),                 &
       uustar_ice=S(:,F_uustar_ice), fm10=S(:,F_fm10), fm10_wat=S(:,F_fm10_wat), fm10_lnd=S(:,F_fm10_lnd), &
       fm10_ice=S(:,F_fm10_ice), fh2=S(:,F_fh2), fh2_wat=S(:,F_fh2_wat), fh2_lnd=S(:,F_fh2_lnd),         &
       fh2_ice=S(:,F_fh2_ice), tsurf_wat=S(:,F_tsurf_wat), tsurf_lnd=S(:,F_tsurf_lnd),                   &
       tsurf_ice=S(:,F_tsurf_ice), cmm=S(:,F_cmm), cmm_wat=S(:,F_cmm_wat), cmm_lnd=S(:,F_cmm_lnd),       &
       cmm_ice=S(:,F_cmm_ice), chh=S(:,F_chh), chh_wat=S(:,F_chh_wat), chh_lnd=S(:,F_chh_lnd),           &
       chh_ice=S(:,F_chh_ice), gflx=S(:,F_gflx), gflx_wat=S(:,F_gflx_wat), gflx_lnd=S(:,F_gflx_lnd),     &
       gflx_ice=S(:,F_gflx_ice), ep1d=S(:,F_ep1d), ep1d_wat=S(:,F_ep1d_wat), ep1d_lnd=S(:,F_ep1d_lnd),   &
       ep1d_ice=S(:,F_ep1d_ice), weasd=S(:,F_weasd), weasd_lnd=S(:,F_weasd_lnd), weasd_ice=S(:,F_weasd_ice), &
       snowd=S(:,F_snowd), snowd_lnd=S(:,F_snowd_lnd), snowd_ice=S(:,F_snowd_ice), tprcp=S(:,F_tprcp),   &
       tprcp_wat=S(:,F_tprcp_wat), tprcp_lnd=S(:,F_tprcp_lnd), tprcp_ice=S(:,F_tprcp_ice),               &
       evap=S(:,F_evap), evap_wat=S(:,F_evap_wat), evap_lnd=S(:,F_evap_lnd), evap_ice=S(:,F_evap_ice),   &
       hflx=S(:,F_hflx), hflx_wat=S(:,F_hflx_wat), hflx_lnd=S(:,F_hflx_lnd), hflx_ice=S(:,F_hflx_ice),   &
       qss=S(:,F_qss), qss_wat=S(:,F_qss_wat), qss_lnd=S(:,F_qss_lnd), qss_ice=S(:,F_qss_ice),           &
       tsfc=S(:,F_tsfc), tsfco=S(:,F_tsfco), tsfcl=S(:,F_tsfcl), tsfc_wat=S(:,F_tsfc_wat),               &
       tisfc=S(:,F_tisfc), hice=S(:,F_hice), cice=S(:,F_cice), tiice=tiice, sigmaf=S(:,F_sigmaf),         &
       zvfun=S(:,F_zvfun), lheatstrg=(lheatstrg/=0), h0facu=h0facu, h0facs=h0facs, hflxq=S(:,F_hflxq),  &
       hffac=S(:,F_hffac), stc=stc, lkm=0, iopt_lake=1, iopt_lake_clm=iopt_lake_clm,                     &
       use_lake_model=use_lake_model, grav=con_g, prsik1=S(:,F_prsik1), prslk1=S(:,F_prslk1),             &
       prslki=S(:,F_prslki), z1=S(:,F_z1), ztmax_wat=S(:,F_ztmax_wat), ztmax_lnd=S(:,F_ztmax_lnd),       &
       ztmax_ice=S(:,F_ztmax_ice), huge=9.9692099683868690E36_kind_phys, errmsg=errmsg, errflg=errflg)
  call check('composites_post')
  call push(); stage = stage + 1; call dump(stage)

  call pull()
  call sfc_diag_run(im=n, xlat_d=zero1, xlon_d=zero1, lsm=2, lsm_ruc=lsm_ruc, grav=con_g, cp=con_cp,    &
       eps=con_eps, epsm1=con_epsm1, con_rocp=con_rocp, con_karman=0.4_kind_phys, shflx=S(:,F_hflx),        &
       cdq=S(:,F_cdq), wind=S(:,F_wind), usfco=S(:,F_usfco), vsfco=S(:,F_vsfco), use_oceanuv=.false.,    &
       zf=S(:,F_z1), ps=S(:,F_ps), u1=S(:,F_u1), v1=S(:,F_v1), t1=S(:,F_t1), q1=S(:,F_q1),               &
       prslki=S(:,F_prslki), evap=S(:,F_evap), fm=S(:,F_ffmm), fh=S(:,F_ffhh), fm10=S(:,F_fm10),         &
       fh2=S(:,F_fh2), ust=S(:,F_uustar), tskin=S(:,F_tsfc), qsurf=S(:,F_qss), thsfc_loc=(thsfc_loc/=0), &
       diag_flux=.false., diag_log=.false., use_lake_model=use_lake_model, iopt_lake=1,                  &
       iopt_lake_clm=iopt_lake_clm, use_lake2m=.false., f10m=S(:,F_f10m), u10m=S(:,F_u10m),              &
       v10m=S(:,F_v10m), t2m=S(:,F_t2m), q2m=S(:,F_q2m), dpt2m=S(:,F_dpt2m), errmsg=errmsg, errflg=errflg)
  call check('sfc_diag')
  call push(); stage = stage + 1; call dump(stage)

  call pull()
  call sfc_diag_post_run(im=n, lsm=2, lsm_noahmp=lsm_noahmp*lsm_is_noahmp + 99*(1-lsm_is_noahmp),        &
       opt_diag=opt_diag, dry=dry, lssav=(lssav/=0), dtf=delt, con_eps=con_eps, con_epsm1=con_epsm1,     &
       pgr=S(:,F_ps), t2mmp=S(:,F_t2mmp), q2mp=S(:,F_q2mp), t2m=S(:,F_t2m), q2m=S(:,F_q2m),              &
       u10m=S(:,F_u10m), v10m=S(:,F_v10m), tmpmin=S(:,F_tmpmin), tmpmax=S(:,F_tmpmax),                   &
       spfhmin=S(:,F_spfhmin), spfhmax=S(:,F_spfhmax), wind10mmax=S(:,F_wind10mmax),                     &
       u10mmax=S(:,F_u10mmax), v10mmax=S(:,F_v10mmax), dpt2m=S(:,F_dpt2m), errmsg=errmsg, errflg=errflg)
  call check('sfc_diag_post')
  call push(); stage = stage + 1; call dump(stage)

  call pull()
  vtype_save = nint(S(:,F_vegtype_save))
  call GFS_surface_generic_post_run(im=n, cplflx=.false., cplaqm=.false., cplchm=.false., cplcat=.false., &
       cplwav=.false., cpllnd=.false., cpllm4=.false., cpl_fire=.false., lssav=(lssav/=0), dry=dry,      &
       icy=icy, wet=wet, lsm=2, lsm_noahmp=lsm_noahmp, dtf=delt, ep1d=S(:,F_ep1d), gflx=S(:,F_gflx),     &
       tgrs_1=S(:,F_t1), qgrs_1=S(:,F_q1), ugrs_1=S(:,F_u1), vgrs_1=S(:,F_v1), adjsfcdlw=S(:,F_adjsfcdlw), &
       adjsfcdsw=S(:,F_adjsfcdsw), adjnirbmd=zero1, adjnirdfd=zero1, adjvisbmd=zero1, adjvisdfd=zero1,   &
       adjsfculw=zero1, adjsfculw_wat=zero1, adjnirbmu=zero1, adjnirdfu=zero1, adjvisbmu=zero1,          &
       adjvisdfu=zero1, t2m=S(:,F_t2m), q2m=S(:,F_q2m), u10m=S(:,F_u10m), v10m=S(:,F_v10m),              &
       tsfc=S(:,F_tsfc), tsfc_wat=S(:,F_tsfc_wat), pgr=S(:,F_ps), xcosz=zero1, evbs=zero1, evcw=zero1,   &
       trans=zero1, sbsno=zero1, snowc=zero1, snohf=zero1, pah=zero1, pahi=acc(:,1), epi=S(:,F_epi),     &
       gfluxi=S(:,F_gfluxi), t1=acc(:,2), q1=acc(:,3), u1=acc(:,4), v1=acc(:,5), gflux=S(:,F_gflux),     &
       evbsa=acc(:,6), evcwa=acc(:,7), transa=acc(:,8), sbsnoa=acc(:,9), snowca=acc(:,10),               &
       snohfa=acc(:,11), paha=acc(:,12), ep=S(:,F_ep), ecan=zero1, etran=zero1, edir=zero1,              &
       waxy=zero1, runoff=acc(:,13), srunoff=acc(:,14), runof=zero1, drain=zero1, tecan=acc(:,15),       &
       tetran=acc(:,16), tedir=acc(:,17), twa=acc(:,18), lheatstrg=(lheatstrg/=0), h0facu=h0facu,        &
       h0facs=h0facs, zvfun=S(:,F_zvfun), hflx=S(:,F_hflx), evap=S(:,F_evap), hflxq=S(:,F_hflxq),        &
       hffac=S(:,F_hffac), isot=isot, ivegsrc=ivegsrc, islmsk=islmsk, vtype=vtype, stype=stype,          &
       scolor=scolor, slope=slope, vtype_save=vtype_save, stype_save=stype_save, scolor_save=scolor_save, &
       slope_save=slope_save, errmsg=errmsg, errflg=errflg)
  call check('generic_post')
  S(:,F_vegtype) = real(vtype, kind_phys)
  call push(); stage = stage + 1; call dump(stage)

contains

  subroutine pull()   ! S -> logical and integer work arrays
    dry = S(:,F_dry) /= 0; wet = S(:,F_wet) /= 0; icy = S(:,F_icy) /= 0
    flag_iter = S(:,F_flag_iter) /= 0; flag_guess = S(:,F_flag_guess) /= 0
    flag_cice = S(:,F_flag_cice) /= 0; flag_lakefreeze = S(:,F_flag_lakefreeze) /= 0
    islmsk = nint(S(:,F_islmsk)); islmsk_cice = nint(S(:,F_islmsk_cice)); vtype = nint(S(:,F_vegtype))
  end subroutine
  subroutine push()
    S(:,F_dry) = merge(1d0, 0d0, dry); S(:,F_wet) = merge(1d0, 0d0, wet); S(:,F_icy) = merge(1d0, 0d0, icy)
    S(:,F_flag_iter) = merge(1d0, 0d0, flag_iter); S(:,F_flag_guess) = merge(1d0, 0d0, flag_guess)
    S(:,F_flag_cice) = merge(1d0, 0d0, flag_cice); S(:,F_flag_lakefreeze) = merge(1d0, 0d0, flag_lakefreeze)
    S(:,F_islmsk) = real(islmsk, kind_phys); S(:,F_islmsk_cice) = real(islmsk_cice, kind_phys)
    S(:,F_vegtype) = real(vtype, kind_phys)
  end subroutine
  subroutine dump(k)
    integer, intent(in) :: k
    character(len=600) :: name
    write(name, '(a,".",i2.2,".bin")') trim(fout), k
    open(11, file=trim(name), access='stream', form='unformatted', status='replace')
    write(11) hdr
    write(11) S
    close(11)
  end subroutine
  subroutine check(what)
    character(len=*), intent(in) :: what
    if (errflg /= 0) then
      write(0,*) 'ERROR in ', what, ': ', trim(errmsg)
      stop 2
    end if
  end subroutine
  subroutine read_config()
    character(len=64) :: key
    real(kind_phys) :: val
    integer :: ios
    frac_grid = 1; ivegsrc = 1; isot = 1; sfc_z0_type = 0; redrag = 1; thsfc_loc = 1; lseaspray = 1
    nstf_name1 = 2; kdt = 2; lheatstrg = 0; lssav = 1; opt_diag = 2; lsm_is_noahmp = 1; nloop = 2
    delt = 360; min_seaice = 0.15_kind_phys; min_lakeice = 0.15_kind_phys; h0facu = 0.25; h0facs = 0.25
    open(12, file=trim(fcfg), status='old')
    do
      read(12, *, iostat=ios) key, val
      if (ios /= 0) exit
      select case (trim(key))
      case ('frac_grid'); frac_grid = nint(val)
      case ('ivegsrc'); ivegsrc = nint(val)
      case ('isot'); isot = nint(val)
      case ('sfc_z0_type'); sfc_z0_type = nint(val)
      case ('redrag'); redrag = nint(val)
      case ('thsfc_loc'); thsfc_loc = nint(val)
      case ('lseaspray'); lseaspray = nint(val)
      case ('nstf_name1'); nstf_name1 = nint(val)
      case ('kdt'); kdt = nint(val)
      case ('lheatstrg'); lheatstrg = nint(val)
      case ('lssav'); lssav = nint(val)
      case ('opt_diag'); opt_diag = nint(val)
      case ('lsm_is_noahmp'); lsm_is_noahmp = nint(val)
      case ('nloop'); nloop = nint(val)
      case ('delt'); delt = val
      case ('min_seaice'); min_seaice = val
      case ('min_lakeice'); min_lakeice = val
      case ('h0facu'); h0facu = val
      case ('h0facs'); h0facs = val
      case default; write(0,*) 'unknown config key ', trim(key); stop 3
      end select
    end do
    close(12)
  end subroutine
end program gs_ref_driver
