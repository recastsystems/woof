! Column driver for everything GFS v17 radiation reads, as UFS's control_p8_rrtmgp test configures it
! (do_RRTMGP, iaer 1011 = MERRA-2 climatology with GOCART optics in SW+LW, no volcanic; ico2 2, ictm 1;
! isol 2; ialb 2, iems 2 with Noah-MP; frac_grid). Calls the ccpp-physics 8b1a0085 code itself:
!   GFS_rrtmgp_setup_init/timestep_init (aer_init+gocart_aerinit, sol_update, gas_update)
!   -> GFS_phys_time_vary's aerosol part (read_aerdata, read_aerdataf, setindxaer, aerinterpol)
!   -> GFS_rrtmgp_pre (getgases, coszmn, relhum, tv) -> GFS_radiation_surface (setemis, setalb)
!   -> rrtmgp_aerosol_optics (setaer -> aer_property_gocart, RRTMGP SW band order).
program radin_driver
  use mpi_f08
  use ccpp_kinds, only: kind_phys
  use physcons, only: con_g, con_rd, con_eps, con_epsm1, con_fvirt, con_epsqs, con_pi, &
       con_ttp, con_cp, con_t0c, con_c, con_boltz, con_plnk, con_solr_2008, con_solr_2002
  use module_ozphys, only: ty_ozphys
  use GFS_rrtmgp_pre, only: GFS_rrtmgp_pre_init, GFS_rrtmgp_pre_run
  use GFS_rrtmgp_setup, only: GFS_rrtmgp_setup_init, GFS_rrtmgp_setup_timestep_init
  use GFS_radiation_surface, only: GFS_radiation_surface_init, GFS_radiation_surface_run
  use rrtmgp_lw_main, only: rrtmgp_lw_main_init
  use rrtmgp_sw_main, only: rrtmgp_sw_main_init, rrtmgp_sw_main_run
  use module_radsw_parameters, only: cmpfsw_type
  use rrtmgp_lw_gas_optics, only: lw_gas_props
  use rrtmgp_sw_gas_optics, only: sw_gas_props
  use rrtmgp_aerosol_optics, only: rrtmgp_aerosol_optics_run
  use aerclm_def, only: ntrcaer, ntrcaerm, iamin, iamax, jamin, jamax, latsaer, lonsaer
  use aerinterp, only: read_aerdata, read_aerdataf, setindxaer, aerinterpol
  use funcphys, only: gfuncphys
  implicit none

  integer, parameter :: ngas = 6, ntr = 9
  integer, parameter :: iq = 1, io3 = 2, iqc = 3, iqi = 4, iqr = 5, iqs = 6, iqg = 7, ini = 8, inc = 9
  character(len=128) :: active_gases_array(ngas)
  character(len=128) :: root, f_lw_gas, f_lw_cld, f_sw_gas, f_sw_cld
  character(len=512) :: infile, outfile
  character(len=256) :: errmsg
  integer :: errflg, hdr(16), ncol, nlev, nmesh, kdt, iCol, k, nDay, iSFC, iTOA, nbl, nbs, u
  integer :: idate(4), jdate(8), ipsd0, iaermdl, iaerflg, nrghice
  integer, allocatable :: cells(:), idxday(:), jindx1(:), jindx2(:), iindx1(:), iindx2(:), use_lake_model(:)
  real(kind_phys) :: sc(3), dt, fhswr, sec, solhr, raddt, slag, sdec, cdec, solcon, fhour
  real(kind_phys), allocatable, dimension(:) :: xlat, xlon, tsfc, t2, lsmask, landfrac, lakefrac, fice, snodl, &
       snodi, sncovr, sncovr_ice, zorl, hprime, tisfc, albdvis, albdnir, albivis, albinir, semis_lnd, semis_ice, &
       semis_wat, dx, coslat, sinlat, tsfg, tsfa, tsfc_radtime, coszen, coszdg, semis, semisbase, sfc_alb_dif, &
       xlat_d, xlon_d, ddy, ddx, zero1, alvsf, snoalb
  real(kind_phys), allocatable, dimension(:,:) :: prsl, tgrs, prslk, prsi, p_lay, t_lay, p_lev, t_lev, &
       vmr_o2, vmr_h2o, vmr_o3, vmr_ch4, vmr_n2o, vmr_co2, q_lay, qs_lay, tv_lay, relhum, deltaZ, &
       deltaZc, deltaP, sfc_emiss_byband, sfcalb, aerodp, ext550, hprime2
  real(kind_phys), allocatable :: tracer(:,:,:), aer_nm(:,:,:), aersw_tau(:,:,:), aersw_ssa(:,:,:), &
       aersw_g(:,:,:), aerlw_tau(:,:,:), aerlw_ssa(:,:,:), aerlw_g(:,:,:)
  type(ty_ozphys) :: ozphys
  logical :: top_at_1, init_gl, init_cl, init_gs, init_cs
  real(kind_phys), allocatable :: si(:)
  character(len=16) :: swflag
  real(kind_phys), allocatable :: zl(:,:), zl1(:,:), fu(:,:), fd(:,:), fuc(:,:), fdc(:,:), ctau(:,:), &
       sw_clr_aer(:), sw_clr_noaer(:)
  integer, allocatable :: icsd(:)
  type(cmpfsw_type), allocatable :: scmpsw(:)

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
  allocate(xlat(ncol), xlon(ncol), tsfc(ncol), t2(ncol), lsmask(ncol), landfrac(ncol), lakefrac(ncol), fice(ncol), &
       snodl(ncol), snodi(ncol), sncovr(ncol), sncovr_ice(ncol), zorl(ncol), hprime(ncol), tisfc(ncol), &
       albdvis(ncol), albdnir(ncol), albivis(ncol), albinir(ncol), semis_lnd(ncol), semis_ice(ncol), dx(ncol))
  read(u) xlat, xlon, tsfc, t2, lsmask, landfrac, lakefrac, fice, snodl, snodi, sncovr, sncovr_ice, zorl, hprime, &
       tisfc, albdvis, albdnir, albivis, albinir, semis_lnd, semis_ice, dx
  allocate(prsl(ncol,nlev), tgrs(ncol,nlev), prsi(ncol,nlev+1), tracer(ncol,nlev,ntr))
  tracer = 0.
  read(u) prsl, tgrs
  read(u) tracer(:,:,iq); read(u) tracer(:,:,iqc); read(u) tracer(:,:,iqi); read(u) tracer(:,:,iqr)
  read(u) tracer(:,:,iqs); read(u) tracer(:,:,iqg); read(u) tracer(:,:,ini); read(u) tracer(:,:,io3)
  read(u) prsi
  close(u)

  idate = (/ hdr(12), hdr(10), hdr(11), hdr(9) /)
  jdate = (/ hdr(3), hdr(4), hdr(5), 0, hdr(6), hdr(7), 0, 0 /)
  fhour = sec / 3600._kind_phys
  solhr = mod(sec/3600._kind_phys + real(idate(1),kind_phys), 24._kind_phys)

  call gfuncphys()   ! GFS physics init builds the fpvs table GFS_rrtmgp_pre reads (relative humidity)

  ! ---- radiation set-up: gas optics (band structure), aerosol tables, solar constant, co2
  call GFS_rrtmgp_pre_init(ngas, 'h2o_co2_o3_n2o_ch4_o2', active_gases_array, errmsg, errflg); call chk('pre_init')
  nrghice = 3
  init_gl = .false.; init_cl = .false.; init_gs = .false.; init_cs = .false.
  call rrtmgp_lw_main_init(root, f_lw_gas, f_lw_cld, active_gases_array, nrghice, MPI_COMM_WORLD, 0, 0, nlev, 1, &
       init_gl, init_cl, errmsg, errflg); call chk('lw_init')
  call rrtmgp_sw_main_init(root, f_sw_gas, f_sw_cld, active_gases_array, nrghice, MPI_COMM_WORLD, 0, 0, nlev, 1, &
       init_gs, init_cs, errmsg, errflg); call chk('sw_init')
  nbl = lw_gas_props%get_nband(); nbs = sw_gas_props%get_nband()
  allocate(si(nlev+1)); si = 0.
  ipsd0 = 0
  call GFS_rrtmgp_setup_init(.true., 88, 15, 11, 8, 6, 10, si, nlev, 1, 2, 2, 1011, iqc, io3, 3, 2, 2, .false., &
       idate, MPI_COMM_WORLD, 0, 0, 'aerosol.dat               ', iaermdl, iaerflg, con_pi, con_t0c, con_c, &
       con_boltz, con_plnk, 'solarconstant_noaa_an.txt ', con_solr_2008, con_solr_2002, &
       'co2userdata.txt           ', 'co2monthlycyc.txt         ', ipsd0, errmsg, errflg); call chk('setup_init')
  call GFS_rrtmgp_setup_timestep_init(idate, jdate, fhswr, dt, .true., MPI_COMM_WORLD, 0, 0, iaermdl, &
       'aerosol.dat               ', 2, slag, sdec, cdec, solcon, con_pi, 'co2historicaldata_2004.txt', &
       'co2historicaldata_glob.txt', 1, 2, io3, ozphys, errmsg, errflg); call chk('setup_timestep_init')
  call GFS_radiation_surface_init(MPI_COMM_WORLD, 0, 0, 2, 2, 'sfc_emissivity_idx.txt    ', con_pi, &
       errmsg, errflg); call chk('surface_init')

  ! ---- GFS_phys_time_vary, aerosol part (iaerclm, iaermdl 1, iflip 1)
  ntrcaer = ntrcaerm
  call read_aerdata(MPI_COMM_WORLD, 0, 0, 1, idate, errmsg, errflg); call chk('read_aerdata')
  allocate(xlat_d(ncol), xlon_d(ncol), jindx1(ncol), jindx2(ncol), iindx1(ncol), iindx2(ncol), ddy(ncol), ddx(ncol))
  xlat_d = xlat * 180._kind_phys / con_pi
  xlon_d = xlon * 180._kind_phys / con_pi
  call setindxaer(ncol, xlat_d, jindx1, jindx2, ddy, xlon_d, iindx1, iindx2, ddx)
  iamin = 1; iamax = lonsaer; jamin = 1; jamax = latsaer
  call read_aerdataf(MPI_COMM_WORLD, 0, 0, 1, idate, fhour, errmsg, errflg); call chk('read_aerdataf')
  allocate(aer_nm(ncol,nlev,ntrcaer))
  call aerinterpol(MPI_COMM_WORLD, 0, 0, 1, ncol, idate, fhour, 1, jindx1, jindx2, ddy, iindx1, iindx2, ddx, &
       nlev, prsl, aer_nm, errmsg, errflg); call chk('aerinterpol')

  ! ---- GFS_rrtmgp_pre
  allocate(prslk(ncol,nlev), coslat(ncol), sinlat(ncol))
  prslk = (prsl/1.0e5_kind_phys)**(con_rd/con_cp)
  coslat = cos(xlat); sinlat = sin(xlat)
  allocate(p_lay(ncol,nlev), t_lay(ncol,nlev), p_lev(ncol,nlev+1), t_lev(ncol,nlev+1), vmr_o2(ncol,nlev), &
       vmr_h2o(ncol,nlev), vmr_o3(ncol,nlev), vmr_ch4(ncol,nlev), vmr_n2o(ncol,nlev), vmr_co2(ncol,nlev), &
       q_lay(ncol,nlev), qs_lay(ncol,nlev), tv_lay(ncol,nlev), relhum(ncol,nlev), deltaZ(ncol,nlev), &
       deltaZc(ncol,nlev), deltaP(ncol,nlev), sfc_emiss_byband(nbl,ncol))
  allocate(tsfg(ncol), tsfa(ncol), tsfc_radtime(ncol), coszen(ncol), coszdg(ncol), idxday(ncol), semis(ncol))
  semis = 0.95
  call GFS_rrtmgp_pre_run(0, ncol, nlev, io3, .true., .true., fhswr, fhswr, xlat, xlon, prsl, tgrs, prslk, prsi, &
       tracer, tsfc, coslat, sinlat, con_g, con_rd, con_eps, con_epsm1, con_fvirt, con_epsqs, solhr, raddt, &
       p_lay, t_lay, p_lev, t_lev, vmr_o2, vmr_h2o, vmr_o3, vmr_ch4, vmr_n2o, vmr_co2, tsfg, tsfa, qs_lay, &
       q_lay, tv_lay, relhum, deltaZ, deltaZc, deltaP, active_gases_array, tsfc_radtime, coszen, coszdg, &
       top_at_1, iSFC, iTOA, nDay, idxday, semis, sfc_emiss_byband, 2, ozphys, con_pi, errmsg, errflg)
  call chk('pre_run')

  ! ---- GFS_radiation_surface (ialb 2, iems 2, Noah-MP, frac_grid)
  allocate(semis_wat(ncol), semisbase(ncol), sfcalb(ncol,4), sfc_alb_dif(ncol), zero1(ncol), alvsf(ncol), &
       snoalb(ncol), use_lake_model(ncol), hprime2(ncol,1))
  zero1 = 0.; alvsf = 0.; snoalb = 0.; use_lake_model = 0; semis_wat = 0.; semisbase = 0.; sfcalb = 0.
  sfc_alb_dif = 0.
  call GFS_radiation_surface_run(2, ncol, .true., .true., .true., 2, 2, 3, xlat, xlon, lsmask, 0, 0, zero1, &
       landfrac=landfrac, snodl=snodl, snodi=snodi, sncovr=sncovr, sncovr_ice=sncovr_ice, fice=fice, zorl=zorl, &
       hprime=hprime, tsfg=tsfg, tsfa=tsfa, tisfc=tisfc, coszen=coszen, cplice=.false., min_seaice=0.15_kind_phys, &
       min_lakeice=0.15_kind_phys, lakefrac=lakefrac, use_lake_model=use_lake_model, alvsf=alvsf, alnsf=alvsf, &
       alvwf=alvsf, alnwf=alvsf, facsf=alvsf, facwf=alvsf, semis_lnd=semis_lnd, semis_ice=semis_ice, &
       semis_wat=semis_wat, snoalb=snoalb, use_cice_alb=.false., con_ttp=con_ttp, albdvis_lnd=albdvis, &
       albdnir_lnd=albdnir, albivis_lnd=albivis, albinir_lnd=albinir, semisbase=semisbase, semis=semis, &
       sfcalb=sfcalb, sfc_alb_dif=sfc_alb_dif, errmsg=errmsg, errflg=errflg)
  call chk('radiation_surface')

  ! ---- rrtmgp_aerosol_optics
  allocate(aersw_tau(ncol,nlev,nbs), aersw_ssa(ncol,nlev,nbs), aersw_g(ncol,nlev,nbs), aerlw_tau(ncol,nlev,nbl), &
       aerlw_ssa(ncol,nlev,nbl), aerlw_g(ncol,nlev,nbl), aerodp(ncol,6), ext550(ncol,nlev))
  aersw_tau = 0.; aersw_ssa = 0.; aersw_g = 0.
  call rrtmgp_aerosol_optics_run(.true., .true., ncol, nlev, nDay, idxday, p_lev, p_lay, prslk, tv_lay, relhum, &
       lsmask, tracer, aer_nm, xlon, xlat, iaermdl, iaerflg, top_at_1, con_pi, con_rd, con_g, aerodp, &
       aerlw_tau, aerlw_ssa, aerlw_g, aersw_tau, aersw_ssa, aersw_g, ext550, errmsg, errflg)
  call chk('aerosol_optics')

  ! ---- optional: clear-sky RRTMGP shortwave with and without these aerosols (the map of what the piece changes)
  call get_command_argument(4, swflag)
  if (trim(swflag) == 'sw') then
     allocate(zl(ncol,nlev), zl1(ncol,nlev+1), fu(ncol,nlev+1), fd(ncol,nlev+1), fuc(ncol,nlev+1), &
          fdc(ncol,nlev+1), ctau(ncol,nlev), icsd(ncol), scmpsw(ncol), sw_clr_aer(ncol), sw_clr_noaer(ncol))
     zl = 0.; icsd = 0
     do k = 1, 2
        fu = 0.; fd = 0.; fuc = 0.; fdc = 0.; ctau = 0.
        scmpsw = cmpfsw_type(0., 0., 0., 0., 0., 0.)
        if (k == 2) then
           aersw_tau = 0.; aersw_ssa = 0.; aersw_g = 0.
        end if
        call rrtmgp_sw_main_run(.true., .true., top_at_1, ncol, nDay, nlev, ngas, 1, idxday, icsd, 3, 1, 2, 1, 0, &
             3, 4, 5, 2, iSFC, sfcalb(:,1), sfcalb(:,2), sfcalb(:,3), sfcalb(:,4), coszen, p_lay, p_lev, t_lay, &
             t_lev, vmr_o2, vmr_h2o, vmr_o3, vmr_ch4, vmr_n2o, vmr_co2, zl, zl, zl, zl, zl, zl, zl, zl, zl, zl, &
             cloud_overlap_param=zl, active_gases_array=active_gases_array, aersw_tau=aersw_tau, &
             aersw_ssa=aersw_ssa, aersw_g=aersw_g, solcon=solcon, scmpsw=scmpsw, fluxswUP_allsky=fu, &
             fluxswDOWN_allsky=fd, fluxswUP_clrsky=fuc, fluxswDOWN_clrsky=fdc, cldtausw=ctau, &
             errmsg=errmsg, errflg=errflg)
        call chk('sw')
        if (k == 1) sw_clr_aer = fdc(:,iSFC)
        if (k == 2) sw_clr_noaer = fdc(:,iSFC)
     end do
     open(newunit=u, file=trim(outfile)//'.sw', access='stream', form='unformatted', status='replace')
     write(u) ncol, nlev
     write(u) aerodp(:,1), sw_clr_aer, sw_clr_noaer, coszen, coszdg
     close(u)
     print *, 'sw done'
     stop
  end if

  ! ---- write
  open(newunit=u, file=trim(outfile), access='stream', form='unformatted', status='replace')
  write(u) ncol, nlev, nDay, nbl, nbs, iaermdl, iaerflg, merge(1, 0, top_at_1)
  write(u) solcon, slag, sdec, cdec, solhr
  write(u) real(jindx1,kind_phys), real(jindx2,kind_phys), ddy, real(iindx1,kind_phys), real(iindx2,kind_phys), ddx
  write(u) coszen, coszdg, tsfg, tsfa, semis, semisbase, semis_lnd, semis_ice, semis_wat, sfcalb, sfc_alb_dif
  write(u) p_lay, p_lev, tv_lay, relhum, vmr_co2, vmr_ch4, vmr_n2o, vmr_o2
  write(u) aer_nm
  write(u) aerodp, ext550
  write(u) aersw_tau, aersw_ssa, aersw_g, aerlw_tau, aerlw_ssa, aerlw_g
  close(u)
  print '(a,i6,a,i3,a,i6,a,f12.6,a,2i6)', 'ok ncol=', ncol, ' nlev=', nlev, ' nDay=', nDay, ' solcon=', solcon, &
       ' iaermdl,iaerflg=', iaermdl, iaerflg

contains
  subroutine chk(what)
    character(len=*), intent(in) :: what
    if (errflg /= 0) then
       print *, 'ERROR in ', what, ': ', trim(errmsg)
       stop 2
    end if
  end subroutine chk
end program radin_driver

! Calendar helpers aerinterp.F90 calls (w3emc names and argument order). Written fresh from
! Fliegel and Van Flandern (1968), Comm. ACM 11(10), 657, through iw3jdn/w3fs26 of the harness.
subroutine w3movdat(rinc, idat, jdat)
  use ccpp_kinds, only: kind_dbl_prec
  implicit none
  real(kind_dbl_prec), intent(in) :: rinc(5)
  integer, intent(in) :: idat(8)
  integer, intent(out) :: jdat(8)
  integer :: jd, iw3jdn, dow, doy, mins
  integer(8) :: tot
  ! minutes since the Julian-day origin, then whole days and the minute of day
  tot = int(iw3jdn(idat(1), idat(2), idat(3)), 8)*1440_8 + int(idat(5),8)*60_8 + int(idat(6),8) &
       + nint(rinc(1)*1440._kind_dbl_prec + rinc(2)*60._kind_dbl_prec + rinc(3), 8)
  jd = int(tot/1440_8)
  mins = int(tot - int(jd,8)*1440_8)
  jdat = 0
  call w3fs26(jd, jdat(1), jdat(2), jdat(3), dow, doy)
  jdat(4) = idat(4)
  jdat(5) = mins/60
  jdat(6) = mod(mins, 60)
  jdat(7) = idat(7)
end subroutine w3movdat

subroutine w3doxdat(jdat, jdow, jdoy, jday)
  implicit none
  integer, intent(in) :: jdat(8)
  integer, intent(out) :: jdow, jdoy, jday
  integer :: iw3jdn
  jday = iw3jdn(jdat(1), jdat(2), jdat(3))
  jdoy = jday - iw3jdn(jdat(1), 1, 1) + 1
  jdow = mod(jday + 1, 7) + 1
end subroutine w3doxdat
