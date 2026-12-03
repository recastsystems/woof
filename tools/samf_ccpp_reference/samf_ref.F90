! Reference driver: calls ccpp-physics 8b1a00854f samfdeepcnv_run / samfshalcnv_run exactly as the
! GFS v17 TEMPO suite's physics group does (arguments as GFS_typedefs defaults and the v17 namelist set them),
! on columns read from raw little-endian files: <dir>/<name>.bin, Fortran order (col fastest).
! ArWen contribution, Apache-2.0.
program samf_ref
  use ccpp_kinds, only: kind_phys
  use funcphys, only: gpvs, fpvs
  use samfdeepcnv, only: samfdeepcnv_run
  use samfshalcnv, only: samfshalcnv_run
  use GFS_DCNV_generic_post, only: GFS_DCNV_generic_post_run
  use GFS_SCNV_generic_post, only: GFS_SCNV_generic_post_run
  implicit none
  character(len=1024) :: mode, din, dout
  integer :: im, km, nn, ntr, ntk, ntrac, iprogsig, ifirst, irestart, ido_ca, i
  real(kind_phys) :: delt
  real(kind_phys), allocatable :: t1(:,:), q1(:,:), u1(:,:), v1(:,:), prslp(:,:), delp(:,:), phil(:,:), dot(:,:)
  real(kind_phys), allocatable :: psp(:), garea(:), hpbl(:), tkeh(:,:), qtr(:,:,:), q(:,:), prevsq(:,:)
  real(kind_phys), allocatable :: tmf(:,:,:), qmicro(:,:), sigmain(:,:), sigmaout(:,:), omegain(:,:), omegaout(:,:)
  real(kind_phys), allocatable :: ten_t(:,:), ten_u(:,:), ten_v(:,:), ten_q(:,:,:), dqtr(:,:,:)
  real(kind_phys), allocatable :: cldwrk(:), rn(:), ud_mf(:,:), dd_mf(:,:), dt_mf(:,:), cnvw(:,:), cnvc(:,:)
  real(kind_phys), allocatable :: qlcn(:,:), qicn(:,:), w_upi(:,:), cf_upi(:,:), cnv_mfd(:,:), cnv_dqldt(:,:)
  real(kind_phys), allocatable :: clcn(:,:), cnv_fice(:,:), cnv_ndrop(:,:), cnv_nice(:,:), ca_deep(:), rainevap(:), maxmf(:)
  real(kind_phys) :: fscav(1)
  integer, allocatable :: kbot(:), ktop(:), kcnv(:), islimsk(:)
  real(kind_phys), allocatable :: gq0(:,:,:), gt0(:,:), gu0(:,:), gv0(:,:), clw(:,:,:), rainc(:), cldwrk_acc(:), cnvprcp(:)
  real(kind_phys), allocatable :: cnvw_f3d(:,:), cnvc_f3d(:,:), dudt(:,:), dvdt(:,:), dtdt(:,:), dqdt(:,:,:), dtend(:,:,:)
  real(kind_phys), allocatable :: rn_s(:), cldwrk_d(:)
  logical, allocatable :: otsptflag(:)
  integer :: dtidx(1,1), n
  character(len=512) :: errmsg
  integer :: errflg
  ! physcons (ccpp-physics hooks/physcons.F90)
  real(kind_phys), parameter :: con_g=9.80665e+0_kind_phys, con_rd=2.8705e+2_kind_phys, con_rv=4.6150e+2_kind_phys, &
       con_cp=1.0046e+3_kind_phys, con_cvap=1.8460e+3_kind_phys, con_cliq=4.1855e+3_kind_phys, &
       con_hvap=2.5000e+6_kind_phys, con_t0c=2.7315e+2_kind_phys
  real(kind_phys), parameter :: con_fvirt=con_rv/con_rd-1., con_eps=con_rd/con_rv, con_epsm1=con_rd/con_rv-1.
  ! GFS_typedefs defaults at ufsatm 88bf5f91 (no v17 namelist overrides them)
  real(kind_phys) :: clam_deep=0.1, c0s_deep=0.002, c1_deep=0.002, betal_deep=0.05, betas_deep=0.05, evef=0.09, &
       pgcon_deep=0.55, asolfac_deep=0.958, cat_adj_deep=1.0, clam_shal=0.3, c0s_shal=0.002, c1_shal=5.e-4, &
       pgcon_shal=0.55, asolfac_shal=0.958, cat_adj_shal=1.0, betascu=8.0, betamcu=1.0, betadcu=2.0, lbb1=4.0, &
       lbb2=0.8, lbb3=1.0, dt_decay=3600., nthresh=18
  real :: cscale = 1

  call get_command_argument(1, mode)
  call get_command_argument(2, din)
  call get_command_argument(3, dout)
  open(10, file=trim(din)//'/scalars.txt', status='old')
  read(10,*) im, km, nn, ntr, ntk, ntrac, iprogsig, ifirst, irestart, delt, ido_ca
  close(10)
  allocate(t1(im,km), q1(im,km), u1(im,km), v1(im,km), prslp(im,km), delp(im,km), phil(im,km), dot(im,km))
  allocate(psp(im), garea(im), hpbl(im), tkeh(im,km+1), qtr(im,km,nn), q(im,km), prevsq(im,km))
  allocate(tmf(im,km,ntrac), qmicro(im,km), sigmain(im,km), sigmaout(im,km), omegain(im,km), omegaout(im,km))
  allocate(ten_t(im,km), ten_u(im,km), ten_v(im,km), ten_q(im,km,ntrac), dqtr(im,km,nn))
  allocate(cldwrk(im), rn(im), ud_mf(im,km), dd_mf(im,km), dt_mf(im,km), cnvw(im,km), cnvc(im,km))
  allocate(qlcn(im,km), qicn(im,km), w_upi(im,km), cf_upi(im,km), cnv_mfd(im,km), cnv_dqldt(im,km))
  allocate(clcn(im,km), cnv_fice(im,km), cnv_ndrop(im,km), cnv_nice(im,km), ca_deep(im), rainevap(im), maxmf(im))
  allocate(kbot(im), ktop(im), kcnv(im), islimsk(im))
  call rd(t1, 't1'); call rd(q1, 'q1'); call rd(u1, 'u1'); call rd(v1, 'v1'); call rd(prslp, 'prslp')
  call rd(delp, 'delp'); call rd(phil, 'phil'); call rd(dot, 'dot'); call rd(psp, 'psp'); call rd(garea, 'garea')
  call rd(hpbl, 'hpbl'); call rd(tkeh, 'tkeh'); call rd(qtr, 'qtr'); call rd(q, 'q'); call rd(prevsq, 'prevsq')
  call rd(tmf, 'tmf'); call rd(qmicro, 'qmicro'); call rd(sigmain, 'sigmain'); call rd(sigmaout, 'sigmaout')
  call rd(cnvw, 'cnvw'); call rd(cnvc, 'cnvc'); call rd(ca_deep, 'ca_deep')
  call rdi(islimsk, 'islimsk'); call rdi(kcnv, 'kcnv')
  omegain = 0; omegaout = 0; maxmf = 0; fscav = 0
  qlcn = 0; qicn = 0; w_upi = 0; cf_upi = 0; cnv_mfd = 0; cnv_dqldt = 0; clcn = 0; cnv_fice = 0; cnv_ndrop = 0; cnv_nice = 0
  call gpvs()
  ! fpvs on a dense temperature sweep (170 K to 340 K) so the device table is checked word for word
  open(11, file=trim(dout)//'/fpvs_sweep.bin', access='stream', form='unformatted', status='replace')
  do i = 0, 100000
    write(11) fpvs(170.0_kind_phys + 0.0017_kind_phys*real(i, kind_phys))
  enddo
  close(11)
  errflg = 0
  if (trim(mode) == 'chain') then
    call run_chain()
    stop
  endif
  if (trim(mode) == 'deep') then
    call samfdeepcnv_run(im, km, nn, ifirst == 1, irestart == 1, &
         tmf, qmicro, 0, 0, con_cliq, con_cp, con_cvap, &
         con_eps, con_epsm1, con_fvirt, con_g, con_hvap, con_rd, con_rv, &
         con_t0c, delt, ntk, ntr, delp, ten_t, ten_u, ten_v, ten_q, &
         prslp, psp, phil, tkeh, qtr, dqtr, prevsq, q, q1, t1, u1, v1, fscav, &
         .false., iprogsig == 1, .false., cldwrk, rn, kbot, ktop, kcnv, &
         islimsk, garea, dot, 2, hpbl, ud_mf, dd_mf, dt_mf, cnvw, cnvc, &
         qlcn, qicn, w_upi, cf_upi, cnv_mfd, cnv_dqldt, clcn, cnv_fice, cnv_ndrop, cnv_nice, 88, 10, &
         clam_deep, c0s_deep, c1_deep, betal_deep, betas_deep, evef, pgcon_deep, asolfac_deep, real(cscale, kind_phys), &
         ido_ca == 1, .false., .false., ido_ca == 1, nthresh, ca_deep, &
         rainevap, sigmain, sigmaout, omegain, omegaout, betadcu, betamcu, &
         betascu, lbb1, lbb2, lbb3, maxmf, .false., &
         .false., cat_adj_deep, errmsg, errflg)
    call wr(cldwrk, 'cldwrk'); call wr(rainevap, 'rainevap')
    call wr(dd_mf, 'dd_mf')
  else
    call samfshalcnv_run(im, km, nn, 0, 0, con_cliq, con_cp, con_cvap, &
         con_eps, con_epsm1, con_fvirt, con_g, con_hvap, con_rd, con_rv, &
         con_t0c, delt, ntk, ntr, delp, ifirst == 1, irestart == 1, &
         tmf, qmicro, iprogsig == 1, .false., &
         prslp, psp, phil, tkeh, qtr, dqtr, prevsq, q, q1, t1, u1, v1, fscav, &
         rn, kbot, ktop, kcnv, islimsk, garea, real(cscale, kind_phys), ten_t, ten_u, ten_v, &
         ten_q, dot, 2, hpbl, ud_mf, dt_mf, cnvw, cnvc, &
         clam_shal, c0s_shal, c1_shal, evef, pgcon_shal, asolfac_shal, .false., &
         sigmain, sigmaout, omegain, omegaout, betadcu, betamcu, betascu, &
         lbb1, lbb2, lbb3, dt_decay, cat_adj_shal, errmsg, errflg)
  endif
  if (errflg /= 0) then
    print *, 'errflg', errflg, trim(errmsg)
    stop 2
  endif
  call wr(ten_t, 'ten_t'); call wr(ten_u, 'ten_u'); call wr(ten_v, 'ten_v'); call wr(ten_q, 'ten_q')
  call wr(dqtr, 'dqtr'); call wr(rn, 'rn'); call wr(ud_mf, 'ud_mf'); call wr(dt_mf, 'dt_mf')
  call wr(cnvw, 'cnvw'); call wr(cnvc, 'cnvc'); call wr(sigmaout, 'sigmaout'); call wr(tkeh, 'tkeh')
  call wri(kbot, 'kbot'); call wri(ktop, 'ktop'); call wri(kcnv, 'kcnv')
  print '(a,a,a,i0,a,i0)', 'ok ', trim(mode), ' columns ', im, ' convecting ', count(kcnv /= 0)
contains

  subroutine run_chain()
    ! GFS v17 TEMPO physics group, convection part: samfdeepcnv -> GFS_DCNV_generic_post -> samfshalcnv ->
    ! GFS_SCNV_generic_post, tracer table qv qc qr qi qs qg ni nr sgs_tke o3mr (ntcw 2, ntrw 3, ntiw 4, ntsw 5,
    ! ntgl 6, ntinc 7, ntrnc 8, ntke 9, ntoz 10); tend_opt_dcnv = tend_opt_scnv = 1 (GFS_typedefs defaults).
    allocate(gq0(im,km,ntrac), gt0(im,km), gu0(im,km), gv0(im,km), clw(im,km,nn), rainc(im), cldwrk_acc(im), cnvprcp(im))
    allocate(cnvw_f3d(im,km), cnvc_f3d(im,km), dudt(im,km), dvdt(im,km), dtdt(im,km), dqdt(im,km,ntrac), dtend(1,1,1))
    allocate(rn_s(im), cldwrk_d(im), otsptflag(ntrac))
    call rd(gq0, 'gq0')
    gt0 = t1; gu0 = u1; gv0 = v1; clw = qtr
    rainc = 0; cldwrk_acc = 0; cnvprcp = 0; cnvw_f3d = 0; cnvc_f3d = 0; dudt = 0; dvdt = 0; dtdt = 0; dqdt = 0; dtidx = 0
    otsptflag = .true.
    do n = 2, ntrac
      otsptflag(n) = .not. any(n == (/2, 4, 3, 5, 8, 6, 7/))
    enddo
    call samfdeepcnv_run(im, km, nn, ifirst == 1, irestart == 1, &
         tmf, qmicro, 0, 0, con_cliq, con_cp, con_cvap, &
         con_eps, con_epsm1, con_fvirt, con_g, con_hvap, con_rd, con_rv, &
         con_t0c, delt, ntk, ntr, delp, ten_t, ten_u, ten_v, ten_q, &
         prslp, psp, phil, tkeh, clw, dqtr, prevsq, q, gq0(:,:,1), gt0, gu0, gv0, fscav, &
         .false., iprogsig == 1, .false., cldwrk_d, rn, kbot, ktop, kcnv, &
         islimsk, garea, dot, 2, hpbl, ud_mf, dd_mf, dt_mf, cnvw, cnvc, &
         qlcn, qicn, w_upi, cf_upi, cnv_mfd, cnv_dqldt, clcn, cnv_fice, cnv_ndrop, cnv_nice, 88, 10, &
         clam_deep, c0s_deep, c1_deep, betal_deep, betas_deep, evef, pgcon_deep, asolfac_deep, real(cscale, kind_phys), &
         ido_ca == 1, .false., .false., ido_ca == 1, nthresh, ca_deep, &
         rainevap, sigmain, sigmaout, omegain, omegaout, betadcu, betamcu, &
         betascu, lbb1, lbb2, lbb3, maxmf, .false., &
         .false., cat_adj_deep, errmsg, errflg)
    if (errflg /= 0) stop 3
    call GFS_DCNV_generic_post_run(im, km, 2, otsptflag, &
         88, 11, 8, 17, 6, 10, 15, 1, &
         .true., .false., .false., .false., 1.0_kind_phys, rn, delt, cldwrk_d, gu0, gv0, &
         gt0, ten_t, ten_u, ten_v, ten_q, dudt, dvdt, dtdt, dqdt, &
         delt, ud_mf, dd_mf, dt_mf, con_g, 0, 3, 1, 2, &
         rainc, cldwrk_acc, dtend=dtend, dtidx=dtidx, index_of_process_dcnv=1, &
         index_of_temperature=1, index_of_x_wind=1, index_of_y_wind=1, ntqv=1, gq0=gq0, &
         cnvw=cnvw, cnvc=cnvc, cnvw_phy_f3d=cnvw_f3d, cnvc_phy_f3d=cnvc_f3d, flag_for_dcnv_generic_tend=.true., &
         ntcw=2, ntiw=4, ntclamt=-99, ntrw=3, ntsw=5, ntrnc=8, ntsnc=-99, ntgl=6, &
         ntgnc=-99, nthl=-99, nthnc=-99, nthv=-99, ntgv=-99, ntrz=-99, ntgz=-99, nthz=-99, ntsigma=-99, ntomega=-99, &
         ntrac=ntrac, clw=clw, dclw=dqtr, satmedmf=.true., trans_trac=.true., errmsg=errmsg, errflg=errflg)
    if (errflg /= 0) stop 4
    call wr(gt0, 'deep_gt0'); call wr(gq0, 'deep_gq0'); call wr(clw, 'deep_clw'); call wri(kcnv, 'deep_kcnv')
    call samfshalcnv_run(im, km, nn, 0, 0, con_cliq, con_cp, con_cvap, &
         con_eps, con_epsm1, con_fvirt, con_g, con_hvap, con_rd, con_rv, &
         con_t0c, delt, ntk, ntr, delp, ifirst == 1, irestart == 1, &
         tmf, qmicro, iprogsig == 1, .false., &
         prslp, psp, phil, tkeh, clw, dqtr, prevsq, q, gq0(:,:,1), gt0, gu0, gv0, fscav, &
         rn_s, kbot, ktop, kcnv, islimsk, garea, real(cscale, kind_phys), ten_t, ten_u, ten_v, &
         ten_q, dot, 2, hpbl, ud_mf, dt_mf, cnvw, cnvc, &
         clam_shal, c0s_shal, c1_shal, evef, pgcon_shal, asolfac_shal, .false., &
         sigmain, sigmaout, omegain, omegaout, betadcu, betamcu, betascu, &
         lbb1, lbb2, lbb3, dt_decay, cat_adj_shal, errmsg, errflg)
    if (errflg /= 0) stop 5
    call GFS_SCNV_generic_post_run(im, km, 2, otsptflag, 88, &
         11, 1, .true., .false., .false., &
         1.0_kind_phys, gu0, gv0, gt0, gq0, dudt, dvdt, dtdt, dqdt, ten_t, ten_u, ten_v, ten_q, delt, &
         clw, dqtr, .false., rn_s, 0, 3, 1, cnvc, cnvw, 2, &
         rainc, cnvprcp, cnvw_f3d, cnvc_f3d, &
         dtend, dtidx, 1, 1, 1, &
         1, 1, .true., &
         2, 4, -99, 3, 5, 8, -99, 6, -99, -99, &
         2, 1, 2, ntrac, &
         .false., .true., .true., errmsg, errflg)
    if (errflg /= 0) stop 6
    call wr(gt0, 'gt0'); call wr(gu0, 'gu0'); call wr(gv0, 'gv0'); call wr(gq0, 'gq0')
    call wr(rainc, 'rainc'); call wr(cldwrk_acc, 'cldwrk_acc'); call wr(cnvw_f3d, 'cnvw_phy_f3d'); call wr(cnvprcp, 'cnvprcp')
    call wri(kcnv, 'kcnv'); call wr(rn, 'rn_deep'); call wr(rn_s, 'rn_shal'); call wr(sigmaout, 'sigmaout')
    print '(a,i0,a,i0,a,i0)', 'ok chain columns ', im, ' deep ', count(kcnv == 1), ' shallow ', count(kcnv == 2)
  end subroutine run_chain
  subroutine rd(a, name)
    real(kind_phys), intent(out) :: a(..)
    character(*), intent(in) :: name
    integer :: u
    open(newunit=u, file=trim(din)//'/'//name//'.bin', access='stream', form='unformatted', status='old')
    select rank(a)
    rank(1); read(u) a
    rank(2); read(u) a
    rank(3); read(u) a
    end select
    close(u)
  end subroutine
  subroutine rdi(a, name)
    integer, intent(out) :: a(:)
    character(*), intent(in) :: name
    integer :: u
    open(newunit=u, file=trim(din)//'/'//name//'.bin', access='stream', form='unformatted', status='old')
    read(u) a
    close(u)
  end subroutine
  subroutine wr(a, name)
    real(kind_phys), intent(in) :: a(..)
    character(*), intent(in) :: name
    integer :: u
    open(newunit=u, file=trim(dout)//'/'//name//'.bin', access='stream', form='unformatted', status='replace')
    select rank(a)
    rank(1); write(u) a
    rank(2); write(u) a
    rank(3); write(u) a
    end select
    close(u)
  end subroutine
  subroutine wri(a, name)
    integer, intent(in) :: a(:)
    character(*), intent(in) :: name
    integer :: u
    open(newunit=u, file=trim(dout)//'/'//name//'.bin', access='stream', form='unformatted', status='replace')
    write(u) a
    close(u)
  end subroutine
end program samf_ref
