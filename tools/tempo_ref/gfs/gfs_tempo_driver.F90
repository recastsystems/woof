! GFS v17 TEMPO referee driver (1 Dec 2026).
! Calls ccpp-physics mp_tempo_init / mp_tempo_run (ufs-community/ccpp-physics
! 8b1a00854f, TEMPO submodule NCAR/TEMPO a62e2d66 = v3.2.5 + kinds) UNCHANGED,
! with the GFS v17 TEMPO settings of FV3_GFS_v17_p8_ugwpv1_tempo:
! imp_physics 88, is_aerosol_aware F, merra2_aerosol_aware F, is_hail_aware F,
! do_sat_adj F, sedi_semi T, the GFS physcons constants handed to TEMPO.
! convert_dry_rho = F: the host (MPAS / hex) carries dry mixing ratios.
!
!   gfs_tempo_driver blob OUT.bin          tempo state after mp_tempo_init (named records)
!   gfs_tempo_driver run  IN.bin OUT.bin   column sets through mp_tempo_run
!
! IN.bin (little endian stream): int64 nsets; per set: int64 ncol, nz, ncalls,
! warm; float64 dtp, dt_inner, do_radar; then float64 [ncol][nz] fields
! tgrs prsl omega spechum qc qr qi qs qg ni nr and [ncol][nz+1] phii.
! OUT.bin per set and call: [ncol][nz] dspechum dqc dqr dqi dqs dqg dni dnr ten_t
! refl_10cm, then [ncol] prcp rain graupel ice snow sr.
program gfs_tempo_driver
  use ccpp_kinds, only : kind_phys
  use mp_tempo, only : mp_tempo_init, mp_tempo_run
  use module_mp_tempo_cfgs, only : ty_tempo_cfgs
  use module_mp_tempo_params
  implicit none
  real(kind_phys), parameter :: con_pi = 4.0d0*atan(1.0d0), con_g = 9.80665e+0_kind_phys, &
    con_rgas = 8.314472_kind_phys, con_rd = 2.8705e+2_kind_phys, con_rv = 4.6150e+2_kind_phys, &
    con_cp = 1.0046e+3_kind_phys, con_hvap = 2.5000e+6_kind_phys, con_hfus = 3.3358e+5_kind_phys, &
    con_t0c = 2.7315e+2_kind_phys, rhowater = 1000._kind_phys
  type(ty_tempo_cfgs) :: cfgs
  logical :: inited = .false.
  character(len=16) :: mode
  character(len=1024) :: a1, a2, a3
  logical :: semi
  integer :: ui, uo, s
  integer(8) :: nsets, hdr(4)
  real(8) :: dhdr(3)

  call get_command_argument(1, mode)
  call get_command_argument(2, a1)
  call get_command_argument(3, a2)
  call get_command_argument(4, a3)
  semi = trim(a3) /= 'explicit'   ! a 4th argument 'explicit' turns sedi_semi off (a control, not GFS v17)
  call do_init()
  if (trim(mode) == 'blob') then
    call dump_blob(trim(a1))
  elseif (trim(mode) == 'radii') then
    ! a2 = output; a3 = land mask file (float64 per column, 1 = land); the first set of IN.bin is read
    call radii_set(trim(a1), trim(a2), trim(a3))
  else
    open(newunit=ui, file=trim(a1), form='unformatted', access='stream', status='old')
    open(newunit=uo, file=trim(a2), form='unformatted', access='stream', status='replace')
    read(ui) nsets
    do s = 1, int(nsets)
      read(ui) hdr
      read(ui) dhdr
      call run_set(ui, uo, int(hdr(1)), int(hdr(2)), int(hdr(3)), hdr(4) /= 0, dhdr(1), dhdr(2), dhdr(3) /= 0)
    enddo
    close(ui); close(uo)
    write(*,'(A,I0,A)') 'gfs_tempo_driver: ', nsets, ' sets written'
  endif

contains

  subroutine do_init()
    integer, parameter :: n1 = 1, nz1 = 2
    real(kind_phys) :: tg(n1,nz1), pr(n1,nz1), ph(n1,nz1), sh(n1,nz1), q(n1,nz1,7), aer(n1,nz1,1)
    character(len=512) :: errmsg
    integer :: errflg
    tg = 280.; pr = 9.e4; ph = 100.; sh = 1.e-3; q = 0.; aer = 0.
    call mp_tempo_init(n1, nz1, 88, 88, 0, 0, tg, pr, ph, con_pi, con_hvap, con_hfus, &
      con_rv, con_g, con_rd, con_cp, con_t0c, con_rgas, rhowater, &
      .true., .false., .false., .false., .false., .false., semi, &
      sh, q(:,:,1), q(:,:,2), q(:,:,3), q(:,:,4), q(:,:,5), q(:,:,6), q(:,:,7), &
      aerfld=aer, tempo_cfgs=cfgs, is_initialized=inited, errmsg=errmsg, errflg=errflg)
    if (errflg /= 0) then
      write(*,*) 'mp_tempo_init: ', trim(errmsg); error stop 1
    endif
  end subroutine do_init

  subroutine rd2(u, a, ncol, nz)
    integer, intent(in) :: u, ncol, nz
    real(8), intent(out) :: a(ncol, nz)
    real(8) :: buf(nz, ncol)
    read(u) buf
    a = transpose(buf)
  end subroutine rd2

  subroutine wr2(u, a, ncol, nz)
    integer, intent(in) :: u, ncol, nz
    real(8), intent(in) :: a(ncol, nz)
    write(u) transpose(a)
  end subroutine wr2

  subroutine run_set(ui, uo, ncol, nz, ncalls, warm, dtp, dt_inner, do_radar)
    integer, intent(in) :: ui, uo, ncol, nz, ncalls
    logical, intent(in) :: warm, do_radar
    real(8), intent(in) :: dtp, dt_inner
    real(8), dimension(ncol, nz) :: tgrs, prsl, omega, spechum, qc, qr, qi, qs, qg, ni, nr, &
      dspechum, dqc, dqr, dqi, dqs, dqg, dni, dnr, ten_t, ten_u, ten_v, refl
    real(8) :: phii(ncol, nz+1), ten_q(ncol, nz, 10), aer(ncol, nz, 1)
    real(8), dimension(ncol) :: prcp, rain, graupel, ice, snow, sr
    character(len=512) :: errmsg
    integer :: errflg, it
    call rd2(ui, tgrs, ncol, nz); call rd2(ui, prsl, ncol, nz); call rd2(ui, omega, ncol, nz)
    call rd2(ui, spechum, ncol, nz); call rd2(ui, qc, ncol, nz); call rd2(ui, qr, ncol, nz)
    call rd2(ui, qi, ncol, nz); call rd2(ui, qs, ncol, nz); call rd2(ui, qg, ncol, nz)
    call rd2(ui, ni, ncol, nz); call rd2(ui, nr, ncol, nz); call rd2(ui, phii, ncol, nz+1)
    aer = 0.
    do it = merge(0, 1, warm), ncalls   ! call 0 advances the wrapper's SAVEd itimestep past 1
      prcp = 0.; rain = 0.; graupel = 0.; ice = 0.; snow = 0.; refl = -35.
      call mp_tempo_run(ncol, nz, .false., dtp, dt_inner, &
        spechum, qc, qr, qi, qs, qg, ni, nr, &
        aerfld=aer, con_g=con_g, first_time_step=.false., &
        tgrs=tgrs, prsl=prsl, phii=phii, omega=omega, &
        is_aerosol_aware=.false., is_hail_aware=.false., merra2_aerosol_aware=.false., &
        prcp=prcp, rain=rain, graupel=graupel, ice=ice, snow=snow, sr=sr, refl_10cm=refl, &
        do_radar_ref=do_radar, is_initialized=inited, tempo_cfgs=cfgs, &
        ten_q=ten_q, ten_t=ten_t, ten_u=ten_u, ten_v=ten_v, &
        dspechum=dspechum, dqc=dqc, dqr=dqr, dqi=dqi, dqs=dqs, dqg=dqg, dni=dni, dnr=dnr, &
        errmsg=errmsg, errflg=errflg)
      if (errflg /= 0) then
        write(*,*) 'mp_tempo_run: ', trim(errmsg); error stop 2
      endif
      if (it == 0) cycle
      call wr2(uo, dspechum, ncol, nz); call wr2(uo, dqc, ncol, nz); call wr2(uo, dqr, ncol, nz)
      call wr2(uo, dqi, ncol, nz); call wr2(uo, dqs, ncol, nz); call wr2(uo, dqg, ncol, nz)
      call wr2(uo, dni, ncol, nz); call wr2(uo, dnr, ncol, nz); call wr2(uo, ten_t, ncol, nz)
      call wr2(uo, refl, ncol, nz)
      write(uo) prcp, rain, graupel, ice, snow, sr
    enddo
  end subroutine run_set

  ! GFS v17's TEMPO radii for radiation: the call sequence of ccpp-physics GFS_rrtmg_pre.F90
  ! (8b1a00854f) for imp_physics_tempo, :793-819 and :984-1003, on dry mixing ratios (the host's),
  ! rho as GFS_rrtmg_pre forms it (con_eps = TEMPO's roverrv and con_rd = rdry after the GFS
  ! constants), Thompson's radius bounds (module_mp_thompson.F90:230-235), top layer at the minimum.
  subroutine radii_set(inpath, outpath, landpath)
    use module_mp_tempo_main, only : cloud_check_and_update, ice_check_and_update, snow_check_and_update
    use module_mp_tempo_utils, only : get_constant_cloud_number
    use module_mp_tempo_diags, only : effective_radius
    character(len=*), intent(in) :: inpath, outpath, landpath
    integer :: ui, uo, ul, i, k, ncol, nz
    integer(8) :: nsets, hdr(4)
    real(8) :: dh(3)
    real(8), allocatable :: tgrs(:,:), prsl(:,:), omega(:,:), sh(:,:), qc(:,:), qr(:,:), qi(:,:), qs(:,:), &
      qg(:,:), ni(:,:), nr(:,:), phii(:,:), land(:), effl(:,:), effi(:,:), effs(:,:)
    real(8), allocatable, dimension(:) :: rho, qv, nc_mp, rc, nc, qcten, ncten, mvd_c, ri, nin, qiten, niten, &
      rs, qsten, qc1, qi1, qs1, ni1, rel, rei, res
    real(8), allocatable :: ilamc(:), ilami(:)
    logical, allocatable :: l_qc(:), l_qi(:), l_qs(:)
    open(newunit=ui, file=inpath, form='unformatted', access='stream', status='old')
    read(ui) nsets; read(ui) hdr; read(ui) dh
    ncol = int(hdr(1)); nz = int(hdr(2))
    allocate(tgrs(ncol,nz), prsl(ncol,nz), omega(ncol,nz), sh(ncol,nz), qc(ncol,nz), qr(ncol,nz), &
      qi(ncol,nz), qs(ncol,nz), qg(ncol,nz), ni(ncol,nz), nr(ncol,nz), phii(ncol,nz+1), land(ncol), &
      effl(ncol,nz), effi(ncol,nz), effs(ncol,nz))
    call rd2(ui, tgrs, ncol, nz); call rd2(ui, prsl, ncol, nz); call rd2(ui, omega, ncol, nz)
    call rd2(ui, sh, ncol, nz); call rd2(ui, qc, ncol, nz); call rd2(ui, qr, ncol, nz)
    call rd2(ui, qi, ncol, nz); call rd2(ui, qs, ncol, nz); call rd2(ui, qg, ncol, nz)
    call rd2(ui, ni, ncol, nz); call rd2(ui, nr, ncol, nz)
    close(ui)
    open(newunit=ul, file=landpath, form='unformatted', access='stream', status='old')
    read(ul) land
    close(ul)
    allocate(rho(nz), qv(nz), nc_mp(nz), rc(nz), nc(nz), qcten(nz), ncten(nz), mvd_c(nz), ri(nz), nin(nz), &
      qiten(nz), niten(nz), rs(nz), qsten(nz), qc1(nz), qi1(nz), qs1(nz), ni1(nz), rel(nz), rei(nz), res(nz), &
      ilamc(nz), ilami(nz), l_qc(nz), l_qi(nz), l_qs(nz))
    do i = 1, ncol
      qv = sh(i,:)/(1.0_8 - sh(i,:))
      rho = roverrv*prsl(i,:)/(rdry*tgrs(i,:)*(qv + roverrv))
      qc1 = qc(i,:); qi1 = qi(i,:); qs1 = qs(i,:); ni1 = ni(i,:)
      qcten = 0.; ncten = 0.; qiten = 0.; niten = 0.; qsten = 0.
      call get_constant_cloud_number(land=nint(land(i)), nc=nc_mp)
      call cloud_check_and_update(rho=rho, l_qc=l_qc, qc1d=qc1, nc1d=nc_mp, rc=rc, nc=nc, qcten=qcten, &
        ncten=ncten, ilamc=ilamc, mvd_c=mvd_c, dt=1._8, odt=1._8)
      call ice_check_and_update(rho=rho, l_qi=l_qi, qi1d=qi1, ni1d=ni1, ri=ri, ni=nin, qiten=qiten, &
        niten=niten, ilami=ilami, dt=1._8, odt=1._8)
      call snow_check_and_update(rho=rho, l_qs=l_qs, qs1d=qs1, rs=rs, qsten=qsten, dt=1._8, odt=1._8)
      call effective_radius(temp=tgrs(i,:), l_qc=l_qc, nc=nc, ilamc=ilamc, l_qi=l_qi, ilami=ilami, &
        l_qs=l_qs, rs=rs, re_qc=rel, re_qi=rei, re_qs=res)
      do k = 1, nz
        effl(i,k) = max(2.50e-6_8, min(rel(k), 50.0e-6_8))*1.e6_8
        effi(i,k) = max(2.50e-6_8, min(rei(k), 125.0e-6_8))*1.e6_8
        effs(i,k) = max(5.00e-6_8, min(res(k), 999.0e-6_8))*1.e6_8
      enddo
      effl(i,nz) = 2.50e-6_8*1.e6_8; effi(i,nz) = 2.50e-6_8*1.e6_8; effs(i,nz) = 5.00e-6_8*1.e6_8
    enddo
    open(newunit=uo, file=outpath, form='unformatted', access='stream', status='replace')
    call wr2(uo, effl, ncol, nz); call wr2(uo, effi, ncol, nz); call wr2(uo, effs, ncol, nz)
    close(uo)
    write(*,'(A,I0,A)') 'gfs_tempo_driver: radii for ', ncol, ' columns written'
  end subroutine radii_set

  subroutine dump_blob(path)
    character(len=*), intent(in) :: path
    integer :: u
    open(newunit=u, file=path, form='unformatted', access='stream', status='replace')
#include "blob_records.inc"
    close(u)
    write(*,'(A)') 'gfs_tempo_driver: wrote '//path
  end subroutine dump_blob

  subroutine wr(u, name, a)
    integer, intent(in) :: u
    character(len=*), intent(in) :: name
    real(8), intent(in) :: a(:)
    character(len=48) :: nm
    nm = name
    write(u) nm, int(size(a), 8), a
  end subroutine wr

  subroutine wra(u, name, a, n)
    integer, intent(in) :: u, n
    character(len=*), intent(in) :: name
    real(8), allocatable, intent(in) :: a(:)
    real(8) :: z(n)
    if (allocated(a)) then
      call wr(u, name, a)
    else
      z = 0._8
      call wr(u, name, z)
    endif
  end subroutine wra
end program gfs_tempo_driver
