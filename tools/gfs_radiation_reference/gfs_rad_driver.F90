! Column driver for the GFS v17 radiation group as UFS's control_p8_rrtmgp test configures it
! (do_RRTMGP, LW g128 / SW g112, isubc 2, iovr 3 with idcor 1, doGP_lwscat, ico2 2, isol 2,
! doGP_smearclds, TEMPO routed through the Thompson branch of GFS_rrtmgp_cloud_mp).
! Calls the ccpp-physics 8b1a008 schemes themselves, in the suite's order:
!   GFS_rrtmgp_setup (init, timestep_init) -> GFS_rad_time_vary (MPAS) -> GFS_rrtmgp_pre
!   -> GFS_rrtmgp_cloud_mp -> GFS_rrtmgp_cloud_overlap -> rrtmgp_sw_main -> rrtmgp_lw_main
!   -> the RRTMGP branch of GFS_radiation_post (heating rates, flux copies) -> dcyc2t3.
! Aerosol optics are an input array here (zero in this pass); the MERRA-2 path is a later pass.
program gfs_rad_driver
  use mpi_f08
  use ccpp_kinds, only: kind_phys
  use physcons, only: con_g, con_rd, con_eps, con_epsm1, con_fvirt, con_epsqs, con_epsq, con_pi, &
       con_ttp, con_cp, con_sbc, con_t0c, con_c, con_boltz, con_plnk, con_solr_2008, con_solr_2002
  use module_ozphys, only: ty_ozphys
  use module_radsw_parameters, only: cmpfsw_type
  use GFS_rrtmgp_pre, only: GFS_rrtmgp_pre_init, GFS_rrtmgp_pre_run
  use GFS_rrtmgp_setup, only: GFS_rrtmgp_setup_init, GFS_rrtmgp_setup_timestep_init
  use GFS_rad_time_vary, only: GFS_rad_time_vary_timestep_init
  use GFS_rrtmgp_cloud_mp, only: GFS_rrtmgp_cloud_mp_run
  use GFS_rrtmgp_cloud_overlap, only: GFS_rrtmgp_cloud_overlap_run
  use rrtmgp_lw_main, only: rrtmgp_lw_main_init, rrtmgp_lw_main_run
  use rrtmgp_sw_main, only: rrtmgp_sw_main_init, rrtmgp_sw_main_run
  use rrtmgp_lw_gas_optics, only: lw_gas_props
  use rrtmgp_sw_gas_optics, only: sw_gas_props
  use mo_heating_rates, only: compute_heating_rate
  use dcyc2t3, only: dcyc2t3_run
  use funcphys, only: gfuncphys
  implicit none

  integer, parameter :: ngas = 6, ntr = 9
  integer, parameter :: iq = 1, io3 = 2, iqc = 3, iqi = 4, iqr = 5, iqs = 6, iqg = 7, ini = 8, inc = 9
  character(len=128) :: active_gases_array(ngas)
  character(len=128) :: root, f_lw_gas, f_lw_cld, f_sw_gas, f_sw_cld
  character(len=512) :: infile, outfile
  character(len=256) :: errmsg
  integer :: errflg, hdr(13), ncol, nlev, nmesh, kdt, iCol, k, nDay, iSFC, iTOA, nbl, nbs, ngl, ngs
  integer :: idate(4), jdate(8), ipsd0, iaermdl, iaerflg, nrghice, u
  integer, allocatable :: cells(:), idxday(:), icsdsw_mesh(:), icsdlw_mesh(:), icsdsw(:), icsdlw(:)
  real(kind_phys) :: sc(3), dt, fhswr, sec, solhr, raddt, slag, sdec, cdec, solcon, julian
  real(kind_phys), allocatable, dimension(:) :: xlat, xlon, tsfc, semis, anir_dir, anir_dif, avis_dir, avis_dif, &
       lsmask, dx, coslat, sinlat, tsfg, tsfa, tsfc_radtime, coszen, coszdg, de_lgth, cldfra2d, &
       lwp_ex, iwp_ex, lwp_fc, iwp_fc, si
  real(kind_phys), allocatable, dimension(:,:) :: prsl, tgrs, prslk, prsi, p_lay, t_lay, p_lev, t_lev, &
       vmr_o2, vmr_h2o, vmr_o3, vmr_ch4, vmr_n2o, vmr_co2, q_lay, qs_lay, tv_lay, relhum, deltaZ, &
       deltaZc, deltaP, sfc_emiss_byband, effc, effi, effs, effr, cnvw, cld_frac, cld_lwp, cld_reliq, &
       cld_iwp, cld_reice, cld_swp, cld_resnow, cld_rwp, cld_rerain, precip_frac, cld_cnv_frac, &
       cld_cnv_lwp, cld_cnv_reliq, cld_cnv_iwp, cld_cnv_reice, cld_pbl_lwp, cld_pbl_reliq, &
       cld_pbl_iwp, cld_pbl_reice, qci_conv, qc_mynn, qi_mynn, cld_pbl_frac, overlap, cnv_overlap, &
       precip_overlap, flwu, flwd, flwuc, flwdc, fswu, fswd, fswuc, fswdc, flwu_rt, flwd_rt, cldtausw, &
       htrlw, htrsw, hr_day
  real(kind_phys), allocatable :: tracer(:,:,:), aerlw(:,:,:), aersw_tau(:,:,:), aersw_ssa(:,:,:), aersw_g(:,:,:), &
       aerlw_ssa(:,:,:), aerlw_g(:,:,:)
  type(cmpfsw_type), allocatable :: scmpsw(:)
  type(ty_ozphys) :: ozphys
  logical :: top_at_1, init_gl, init_cl, init_gs, init_cs
  ! dcyc2t3 at a later physics step
  integer :: kdt2, dtidx(1,1)
  real(kind_phys) :: solhr2
  logical, allocatable :: dry(:), icy(:), wet(:)
  real(kind_phys), allocatable, dimension(:) :: tf, sfcdsw, sfcdswc, sfcnsw, sfcdlw, sfculw, nirbmu, nirdfu, visbmu, &
       visdfu, nirbmd, nirdfd, visbmd, visdfd, adjsfcdsw, adjsfcdswc, adjsfcnsw, adjsfcdlw, adjulw_l, adjulw_i, &
       adjulw_w, xmu, xcosz, adjnirbmu, adjnirdfu, adjvisbmu, adjvisdfu, adjnirbmd, adjnirdfd, adjvisbmd, adjvisdfd
  real(kind_phys), allocatable, dimension(:,:) :: gu0, gv0, gt0, dudt, dvdt, dtdt, ten_t, ten_u, ten_v, hlwc, swhc
  real(kind_phys), allocatable :: gq0(:,:,:), dqdt(:,:,:), ten_q(:,:,:), dtend(:,:,:)
  real(kind_phys), allocatable :: dtdtnp(:,:), htrlw_j(:,:)

  call get_command_argument(1, infile)
  call get_command_argument(2, outfile)
  call get_command_argument(3, root)
  root = trim(root)//'/'
  f_lw_gas = 'rrtmgp-data-lw-g128-210809.nc'
  f_lw_cld = 'rrtmgp-cloud-optics-coeffs-lw.nc'
  f_sw_gas = 'rrtmgp-data-sw-g112-210809.nc'
  f_sw_cld = 'rrtmgp-cloud-optics-coeffs-sw.nc'

  open(newunit=u, file=trim(infile), access='stream', form='unformatted', status='old')
  read(u) hdr
  ncol = hdr(1); nlev = hdr(2); kdt = hdr(8); nmesh = hdr(13)
  allocate(cells(ncol)); read(u) cells
  read(u) sc
  dt = sc(1); fhswr = sc(2); sec = sc(3)
  allocate(xlat(ncol), xlon(ncol), tsfc(ncol), semis(ncol), anir_dir(ncol), anir_dif(ncol), avis_dir(ncol), &
       avis_dif(ncol), lsmask(ncol), dx(ncol))
  read(u) xlat, xlon, tsfc, semis, anir_dir, anir_dif, avis_dir, avis_dif, lsmask, dx
  allocate(prsl(ncol,nlev), tgrs(ncol,nlev), prsi(ncol,nlev+1), tracer(ncol,nlev,ntr), effc(ncol,nlev), &
       effi(ncol,nlev), effs(ncol,nlev), cnvw(ncol,nlev))
  read(u) prsl, tgrs
  do k = 1, 7
     select case (k)
     case (1); read(u) tracer(:,:,iq)
     case (2); read(u) tracer(:,:,iqc)
     case (3); read(u) tracer(:,:,iqi)
     case (4); read(u) tracer(:,:,iqr)
     case (5); read(u) tracer(:,:,iqs)
     case (6); read(u) tracer(:,:,iqg)
     case (7); read(u) tracer(:,:,ini)
     end select
  end do
  read(u) tracer(:,:,io3)
  read(u) effc, effi, effs, cnvw
  read(u) prsi
  close(u)
  tracer(:,:,inc) = 0.

  ! time: idate is GFS's (hour, month, day, year) of the start; jdate the current (y, m, d, tz, h, min, s, ms)
  idate = (/ hdr(12), hdr(10), hdr(11), hdr(9) /)
  jdate = (/ hdr(3), hdr(4), hdr(5), 0, hdr(6), hdr(7), 0, 0 /)
  solhr = mod(sec/3600._kind_phys + real(idate(1),kind_phys), 24._kind_phys)

  call gfuncphys()   ! GFS physics init builds the fpvs table GFS_rrtmgp_pre reads
  ! ---- init (GFS_rrtmgp_pre_init, rrtmgp_*_main_init, GFS_rrtmgp_setup_init)
  call GFS_rrtmgp_pre_init(ngas, 'h2o_co2_o3_n2o_ch4_o2', active_gases_array, errmsg, errflg); call chk('pre_init')
  nrghice = 3
  init_gl = .false.; init_cl = .false.; init_gs = .false.; init_cs = .false.
  call rrtmgp_lw_main_init(root, f_lw_gas, f_lw_cld, active_gases_array, nrghice, MPI_COMM_WORLD, 0, 0, nlev, 1, &
       init_gl, init_cl, errmsg, errflg); call chk('lw_init')
  call rrtmgp_sw_main_init(root, f_sw_gas, f_sw_cld, active_gases_array, nrghice, MPI_COMM_WORLD, 0, 0, nlev, 1, &
       init_gs, init_cs, errmsg, errflg); call chk('sw_init')
  nbl = lw_gas_props%get_nband(); ngl = lw_gas_props%get_ngpt()
  nbs = sw_gas_props%get_nband(); ngs = sw_gas_props%get_ngpt()
  allocate(si(nlev+1)); si = 0.
  ipsd0 = 0
  call GFS_rrtmgp_setup_init(.true., 88, 15, 11, 8, 6, 10, si, nlev, 1, 2, 2, 1011, iqc, io3, 3, 2, 2, .false., &
       idate, MPI_COMM_WORLD, 0, 0, 'aerosol.dat               ', iaermdl, iaerflg, con_pi, con_t0c, con_c, &
       con_boltz, con_plnk, 'solarconstant_noaa_an.txt ', con_solr_2008, con_solr_2002, &
       'co2userdata.txt           ', 'co2monthlycyc.txt         ', ipsd0, errmsg, errflg); call chk('setup_init')
  call GFS_rrtmgp_setup_timestep_init(idate, jdate, fhswr, dt, .true., MPI_COMM_WORLD, 0, 0, iaermdl, &
       'aerosol.dat               ', 2, slag, sdec, cdec, solcon, con_pi, 'co2historicaldata_2004.txt', &
       'co2historicaldata_glob.txt', 1, 2, io3, ozphys, errmsg, errflg); call chk('setup_timestep_init')

  ! ---- seeds for the whole mesh, in mesh order (blocksize = the mesh), then the chosen cells
  allocate(icsdsw_mesh(nmesh), icsdlw_mesh(nmesh), icsdsw(ncol), icsdlw(ncol))
  call GFS_rad_time_vary_timestep_init(.false., lslwr=.true., lsswr=.true., isubc_lw=2, isubc_sw=2, &
       icsdsw=icsdsw_mesh, icsdlw=icsdlw_mesh, sec=sec, kdt=kdt, ipsd0=ipsd0, ipsdlim=100000000, &
       errmsg=errmsg, errflg=errflg); call chk('rad_time_vary')
  do iCol = 1, ncol
     icsdsw(iCol) = icsdsw_mesh(cells(iCol)+1)
     icsdlw(iCol) = icsdlw_mesh(cells(iCol)+1)
  end do

  ! ---- GFS_rrtmgp_pre
  allocate(prslk(ncol,nlev), coslat(ncol), sinlat(ncol))
  prslk = (prsl/1.0e5_kind_phys)**(con_rd/con_cp)
  coslat = cos(xlat); sinlat = sin(xlat)
  allocate(p_lay(ncol,nlev), t_lay(ncol,nlev), p_lev(ncol,nlev+1), t_lev(ncol,nlev+1), vmr_o2(ncol,nlev), &
       vmr_h2o(ncol,nlev), vmr_o3(ncol,nlev), vmr_ch4(ncol,nlev), vmr_n2o(ncol,nlev), vmr_co2(ncol,nlev), &
       q_lay(ncol,nlev), qs_lay(ncol,nlev), tv_lay(ncol,nlev), relhum(ncol,nlev), deltaZ(ncol,nlev), &
       deltaZc(ncol,nlev), deltaP(ncol,nlev), sfc_emiss_byband(nbl,ncol))
  allocate(tsfg(ncol), tsfa(ncol), tsfc_radtime(ncol), coszen(ncol), coszdg(ncol), idxday(ncol))
  call GFS_rrtmgp_pre_run(0, ncol, nlev, io3, .true., .true., fhswr, fhswr, xlat, xlon, prsl, tgrs, prslk, prsi, &
       tracer, tsfc, coslat, sinlat, con_g, con_rd, con_eps, con_epsm1, con_fvirt, con_epsqs, solhr, raddt, &
       p_lay, t_lay, p_lev, t_lev, vmr_o2, vmr_h2o, vmr_o3, vmr_ch4, vmr_n2o, vmr_co2, tsfg, tsfa, qs_lay, &
       q_lay, tv_lay, relhum, deltaZ, deltaZc, deltaP, active_gases_array, tsfc_radtime, coszen, coszdg, &
       top_at_1, iSFC, iTOA, nDay, idxday, semis, sfc_emiss_byband, 2, ozphys, con_pi, errmsg, errflg)
  call chk('pre_run')

  ! ---- GFS_rrtmgp_cloud_mp (TEMPO through the Thompson branch, TEMPO radii in)
  allocate(cld_frac(ncol,nlev), cld_lwp(ncol,nlev), cld_reliq(ncol,nlev), cld_iwp(ncol,nlev), cld_reice(ncol,nlev), &
       cld_swp(ncol,nlev), cld_resnow(ncol,nlev), cld_rwp(ncol,nlev), cld_rerain(ncol,nlev), precip_frac(ncol,nlev), &
       cld_cnv_frac(ncol,nlev), cld_cnv_lwp(ncol,nlev), cld_cnv_reliq(ncol,nlev), cld_cnv_iwp(ncol,nlev), &
       cld_cnv_reice(ncol,nlev), cld_pbl_lwp(ncol,nlev), cld_pbl_reliq(ncol,nlev), cld_pbl_iwp(ncol,nlev), &
       cld_pbl_reice(ncol,nlev), qci_conv(ncol,nlev), qc_mynn(ncol,nlev), qi_mynn(ncol,nlev), cld_pbl_frac(ncol,nlev), &
       effr(ncol,nlev))
  allocate(cldfra2d(ncol), lwp_ex(ncol), iwp_ex(ncol), lwp_fc(ncol), iwp_fc(ncol))
  cld_frac = 0.; cld_lwp = 0.; cld_reliq = 0.; cld_iwp = 0.; cld_reice = 0.; cld_swp = 0.; cld_resnow = 0.
  cld_rwp = 0.; cld_rerain = 0.; precip_frac = 0.; cld_cnv_frac = 0.; cld_cnv_lwp = 0.; cld_cnv_reliq = 0.
  cld_cnv_iwp = 0.; cld_cnv_reice = 0.; cld_pbl_lwp = 0.; cld_pbl_reliq = 0.; cld_pbl_iwp = 0.; cld_pbl_reice = 0.
  qci_conv = 0.; qc_mynn = 0.; qi_mynn = 0.; cld_pbl_frac = 0.; effr = 1000.
  call GFS_rrtmgp_cloud_mp_run(ncol, nlev, ntr, 4, iqc, iqi, iqr, iqs, iqg, 0, inc, ini, 0, kdt, &
       2, 3, 2, .true., .true., .true., .true., .false., .false., 0, 88, 8, 11, &
       .false., .false., .false., .true., p_lev, p_lay, t_lay, qs_lay, q_lay, &
       relhum, lsmask, xlon, xlat, dx, tv_lay, effc, effi, effr, effs, tracer, cnvw, cld_cnv_frac, qci_conv, &
       deltaZ, deltaZc, deltaP, qc_mynn, qi_mynn, cld_pbl_frac, con_g, con_rd, con_eps, con_ttp, .true., &
       cld_frac, cld_lwp, cld_reliq, cld_iwp, cld_reice, cld_swp, cld_resnow, cld_rwp, cld_rerain, precip_frac, &
       cld_cnv_lwp, cld_cnv_reliq, cld_cnv_iwp, cld_cnv_reice, cld_pbl_lwp, cld_pbl_reliq, cld_pbl_iwp, &
       cld_pbl_reice, lwp_ex, iwp_ex, lwp_fc, iwp_fc, cldfra2d, errmsg, errflg)
  call chk('cloud_mp')

  ! ---- GFS_rrtmgp_cloud_overlap (iovr 3, idcor 1 Hogan)
  allocate(de_lgth(ncol), overlap(ncol,nlev), cnv_overlap(ncol,nlev), precip_overlap(ncol,nlev))
  julian = 0.
  call GFS_rrtmgp_cloud_overlap_run(ncol, nlev, 366, .true., .true., julian, xlat, deltaZc, con_pi, con_g, &
       con_rd, con_epsq, 2.5_kind_phys, 1, 3, 3, 4, 5, 0, 1, 2, cld_frac, cld_cnv_frac, 1, top_at_1, &
       2, 3, 2, de_lgth, overlap, cnv_overlap, precip_overlap, errmsg, errflg)
  call chk('overlap')

  ! ---- aerosol optics: zero in this pass
  allocate(aersw_tau(ncol,nlev,nbs), aersw_ssa(ncol,nlev,nbs), aersw_g(ncol,nlev,nbs), aerlw(ncol,nlev,nbl), &
       aerlw_ssa(ncol,nlev,nbl), aerlw_g(ncol,nlev,nbl))
  aersw_tau = 0.; aersw_ssa = 0.; aersw_g = 0.; aerlw = 0.; aerlw_ssa = 0.; aerlw_g = 0.

  ! ---- rrtmgp_sw_main, rrtmgp_lw_main (clear-sky fluxes on, as GFS's diagnostics ask)
  allocate(fswu(ncol,nlev+1), fswd(ncol,nlev+1), fswuc(ncol,nlev+1), fswdc(ncol,nlev+1), cldtausw(ncol,nlev), &
       scmpsw(ncol))
  fswu = 0.; fswd = 0.; fswuc = 0.; fswdc = 0.; cldtausw = 0.
  scmpsw = cmpfsw_type(0., 0., 0., 0., 0., 0.)
  call rrtmgp_sw_main_run(.true., .true., top_at_1, ncol, nDay, nlev, ngas, 1, idxday, icsdsw, 3, 1, 2, 1, 0, 3, &
       4, 5, 2, iSFC, anir_dir, anir_dif, avis_dir, avis_dif, coszen, p_lay, p_lev, t_lay, t_lev, vmr_o2, vmr_h2o, &
       vmr_o3, vmr_ch4, vmr_n2o, vmr_co2, cld_frac, cld_lwp, cld_reliq, cld_iwp, cld_reice, cld_swp, cld_resnow, &
       cld_rwp, cld_rerain, precip_frac, cloud_overlap_param=overlap, active_gases_array=active_gases_array, &
       aersw_tau=aersw_tau, aersw_ssa=aersw_ssa, aersw_g=aersw_g, solcon=solcon, scmpsw=scmpsw, &
       fluxswUP_allsky=fswu, fluxswDOWN_allsky=fswd, fluxswUP_clrsky=fswuc, fluxswDOWN_clrsky=fswdc, &
       cldtausw=cldtausw, errmsg=errmsg, errflg=errflg)
  call chk('sw')
  allocate(flwu(ncol,nlev+1), flwd(ncol,nlev+1), flwuc(ncol,nlev+1), flwdc(ncol,nlev+1), flwu_rt(ncol,nlev+1), &
       flwd_rt(ncol,nlev+1))
  flwu = 0.; flwd = 0.; flwuc = 0.; flwdc = 0.
  call rrtmgp_lw_main_run(.true., .true., top_at_1, .true., ncol, nlev, ngas, 1, 1, icsdlw, 3, 1, 2, 1, 0, 3, &
       4, 5, 2, semis, tsfg, p_lay, p_lev, t_lay, t_lev, vmr_o2, vmr_h2o, vmr_o3, vmr_ch4, vmr_n2o, vmr_co2, &
       cld_frac, cld_lwp, cld_reliq, cld_iwp, cld_reice, cld_swp, cld_resnow, cld_rwp, cld_rerain, precip_frac, &
       cloud_overlap_param=overlap, active_gases_array=active_gases_array, aerlw_tau=aerlw, aerlw_ssa=aerlw_ssa, &
       aerlw_g=aerlw_g, fluxlwUP_allsky=flwu, fluxlwDOWN_allsky=flwd, fluxlwUP_clrsky=flwuc, &
       fluxlwDOWN_clrsky=flwdc, fluxlwUP_radtime=flwu_rt, fluxlwDOWN_radtime=flwd_rt, errmsg=errmsg, errflg=errflg)
  call chk('lw')

  ! ---- GFS_radiation_post, RRTMGP branch: heating rates (all-sky), surface and TOA fluxes
  allocate(htrlw(ncol,nlev), htrsw(ncol,nlev))
  call chkm(compute_heating_rate(flwu, flwd, p_lev, htrlw))
  htrsw = 0.
  if (nDay > 0) then
     allocate(hr_day(nDay,nlev))
     call chkm(compute_heating_rate(fswu(idxday(1:nDay),:), fswd(idxday(1:nDay),:), p_lev(idxday(1:nDay),:), hr_day))
     htrsw(idxday(1:nDay),:) = hr_day
  end if

  ! ---- dcyc2t3 three physics steps later (kdt+3), as GFS adjusts between radiation calls
  kdt2 = kdt + 3
  solhr2 = mod((sec + 3._kind_phys*dt)/3600._kind_phys + real(idate(1),kind_phys), 24._kind_phys)
  allocate(dry(ncol), icy(ncol), wet(ncol), tf(ncol), sfcdsw(ncol), sfcdswc(ncol), sfcnsw(ncol), sfcdlw(ncol), &
       sfculw(ncol), nirbmu(ncol), nirdfu(ncol), visbmu(ncol), visdfu(ncol), nirbmd(ncol), nirdfd(ncol), visbmd(ncol), &
       visdfd(ncol), adjsfcdsw(ncol), adjsfcdswc(ncol), adjsfcnsw(ncol), adjsfcdlw(ncol), adjulw_l(ncol), &
       adjulw_i(ncol), adjulw_w(ncol), xmu(ncol), xcosz(ncol), adjnirbmu(ncol), adjnirdfu(ncol), adjvisbmu(ncol), &
       adjvisdfu(ncol), adjnirbmd(ncol), adjnirdfd(ncol), adjvisbmd(ncol), adjvisdfd(ncol))
  dry = (nint(lsmask) == 1); icy = (nint(lsmask) == 2); wet = (nint(lsmask) == 0)
  tf = t_lay(:,1) + 0.5_kind_phys            ! surface air 0.5 K warmer than at the radiation step
  sfcdsw = fswd(:,iSFC); sfcdswc = fswdc(:,iSFC); sfcnsw = fswd(:,iSFC) - fswu(:,iSFC)
  sfcdlw = flwd(:,iSFC); sfculw = flwu(:,iSFC)
  do iCol = 1, ncol
     nirbmd(iCol) = scmpsw(iCol)%nirbm; nirdfd(iCol) = scmpsw(iCol)%nirdf
     visbmd(iCol) = scmpsw(iCol)%visbm; visdfd(iCol) = scmpsw(iCol)%visdf
  end do
  nirbmu = nirbmd*anir_dir; nirdfu = nirdfd*anir_dif; visbmu = visbmd*avis_dir; visdfu = visdfd*avis_dif
  allocate(gu0(ncol,nlev), gv0(ncol,nlev), gt0(ncol,nlev), dudt(ncol,nlev), dvdt(ncol,nlev), dtdt(ncol,nlev), &
       ten_t(ncol,nlev), ten_u(ncol,nlev), ten_v(ncol,nlev), hlwc(ncol,nlev), swhc(ncol,nlev), gq0(ncol,nlev,1), &
       dqdt(ncol,nlev,1), ten_q(ncol,nlev,1), dtend(1,1,1), dtdtnp(ncol,nlev), htrlw_j(ncol,nlev))
  gu0 = 0.; gv0 = 0.; gt0 = tgrs; dudt = 0.; dvdt = 0.; dtdt = 0.; hlwc = 0.; swhc = 0.; gq0 = 0.; dqdt = 0.
  dtdtnp = 0.; htrlw_j = 0.; dtidx = 0
  call dcyc2t3_run(.false., .false., .false., solhr2, slag, sdec, cdec, sinlat, coslat, con_g, con_cp, con_pi, &
       con_sbc, xlon, coszen, tsfc, tsfc, tsfc, tf, tsfa, tsfc, semis, semis, semis, sfcdsw, sfcdswc, sfcnsw, &
       sfcdlw, htrsw, swhc, htrlw, hlwc, nirbmu, nirdfu, visbmu, visdfu, nirbmd, nirdfd, visbmd, visdfd, &
       ncol, nlev, 1, dt, dt, 4, fhswr, dry, icy, wet, .false., -999._kind_phys, -999._kind_phys, &
       .false., sfculw, .false., sfculw, flwu, p_lay, p_lev, flwu, flwd, .false., .false., .false., tsfc_radtime, &
       dtidx, 1, 1, 1, dtdtnp, htrlw_j, dtend, adjsfcdsw, adjsfcdswc, adjsfcnsw, adjsfcdlw, adjulw_l, adjulw_i, &
       adjulw_w, xmu, xcosz, adjnirbmu, adjnirdfu, adjvisbmu, adjvisdfu, adjnirbmd, adjnirdfd, adjvisbmd, &
       adjvisdfd, gu0, gv0, gt0, gq0, dudt, dvdt, dtdt, dqdt, ten_t, ten_u, ten_v, ten_q, errmsg, errflg)
  call chk('dcyc2t3')

  ! ---- write
  open(newunit=u, file=trim(outfile), access='stream', form='unformatted', status='replace')
  write(u) ncol, nlev, nDay, ngl, ngs, nbl, nbs, ipsd0
  write(u) solcon, slag, sdec, cdec, solhr, solhr2
  write(u) real(icsdsw,kind_phys), real(icsdlw,kind_phys), coszen, coszdg, de_lgth, tsfg, tsfa, cldfra2d
  write(u) real((/(scmpsw(iCol)%nirbm, iCol=1,ncol)/),kind_phys), real((/(scmpsw(iCol)%nirdf, iCol=1,ncol)/),kind_phys), &
       real((/(scmpsw(iCol)%visbm, iCol=1,ncol)/),kind_phys), real((/(scmpsw(iCol)%visdf, iCol=1,ncol)/),kind_phys), &
       real((/(scmpsw(iCol)%uvbfc, iCol=1,ncol)/),kind_phys), real((/(scmpsw(iCol)%uvbf0, iCol=1,ncol)/),kind_phys)
  write(u) xmu, xcosz, adjsfcdlw, adjsfcdsw, adjsfcnsw, adjulw_l, adjulw_i, adjulw_w, adjnirbmd, adjvisdfd
  write(u) p_lay, t_lay, vmr_h2o, vmr_o3, vmr_co2, vmr_ch4, vmr_n2o, vmr_o2, relhum, qs_lay, deltaZc
  write(u) cld_frac, cld_lwp, cld_iwp, cld_rwp, cld_swp, cld_reliq, cld_reice, cld_resnow, overlap
  write(u) htrlw, htrsw, ten_t, cldtausw
  write(u) t_lev, p_lev, flwu, flwd, flwuc, flwdc, fswu, fswd, fswuc, fswdc
  close(u)
  print '(a,i6,a,i3,a,i6,a,f10.4,a,i10)', 'ok ncol=', ncol, ' nlev=', nlev, ' nDay=', nDay, ' solcon=', solcon, &
       ' ipsd0=', ipsd0

contains
  subroutine chk(what)
    character(len=*), intent(in) :: what
    if (errflg /= 0) then
       print *, 'ERROR in ', what, ': ', trim(errmsg)
       stop 2
    end if
  end subroutine chk
  subroutine chkm(msg)
    character(len=*), intent(in) :: msg
    if (len_trim(msg) > 0) then
       print *, 'ERROR: ', trim(msg)
       stop 3
    end if
  end subroutine chkm
end program gfs_rad_driver
