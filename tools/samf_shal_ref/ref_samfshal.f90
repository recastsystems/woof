! ref_samfshal.f90 -- CPU reference driver for ccpp-physics 8b1a00854f
! samfshalcnv_run with the GFS v17 settings (imfshalcnv 2, progsigma and
! progomega false, hwrf_samfshal false, clam 0.3, c0s 0.002, c1 5e-4,
! pgcon 0.55, asolfac 0.958, evef 0.09, cscale 1, cat_adj_shal 1).
! Written for gpuwm's shallow-convection port, Apache-2.0.
!
! Usage: ref_samfshal IN.bin OUT.bin [TABLE.bin]
! IN (stream, little endian): int32 ncol, km, nn, ntr, ntk, ntrac; real64 delt;
!   psp garea hpbl (ncol); int32 islimsk kcnv (ncol);
!   delp prslp phil dot q1 t1 u1 v1 (ncol,km); tkeh (ncol,km+1);
!   qtr (ncol,km,nn); cnvw cnvc ud_mf dt_mf (ncol,km)
! OUT: int32 kcnv kbot ktop (ncol); real64 rn (ncol);
!   ten_t ten_u ten_v (ncol,km); ten_q (ncol,km,ntrac); dqtr (ncol,km,nn);
!   cnvw cnvc ud_mf dt_mf (ncol,km); int32 errflg; int32 bits of conv_wp
!   (64: the default GFS build; 32: the single-precision SAMF build)
program ref_samfshal
  use ccpp_kinds, only: kind_phys
  use physcons
  use funcphys, only: gpvs, fpvsx
  use samfshalcnv, only: samfshalcnv_run
  use mo_conv_kind, only: conv_wp
  implicit none
  integer :: ncol, km, nn, ntr, ntk, ntrac, j, errflg
  real(kind_phys) :: delt
  character(len=512) :: fin, fout, ftab
  character(len=512) :: errmsg
  real(kind_phys), allocatable :: psp(:), garea(:), hpbl(:), rn(:)
  integer, allocatable :: islimsk(:), kcnv(:), kbot(:), ktop(:)
  real(kind_phys), allocatable :: delp(:,:), prslp(:,:), phil(:,:), dot(:,:), &
       q1(:,:), t1(:,:), u1(:,:), v1(:,:), tkeh(:,:), cnvw(:,:), cnvc(:,:), &
       ud_mf(:,:), dt_mf(:,:), ten_t(:,:), ten_u(:,:), ten_v(:,:)
  real(kind_phys), allocatable :: qtr(:,:,:), dqtr(:,:,:), ten_q(:,:,:), tmf(:,:,:)
  real(kind_phys), allocatable :: qdummy(:,:), sig(:,:), om(:,:), sig2(:,:), om2(:,:)
  real(kind_phys) :: fscav(1), tab(7501), x, xinc

  call get_command_argument(1, fin)
  call get_command_argument(2, fout)
  open(10, file=trim(fin), access='stream', form='unformatted', status='old')
  read(10) ncol, km, nn, ntr, ntk, ntrac
  read(10) delt
  allocate(psp(ncol), garea(ncol), hpbl(ncol), rn(ncol), islimsk(ncol), kcnv(ncol), &
           kbot(ncol), ktop(ncol))
  allocate(delp(ncol,km), prslp(ncol,km), phil(ncol,km), dot(ncol,km), q1(ncol,km), &
           t1(ncol,km), u1(ncol,km), v1(ncol,km), tkeh(ncol,km+1), cnvw(ncol,km), &
           cnvc(ncol,km), ud_mf(ncol,km), dt_mf(ncol,km), ten_t(ncol,km), &
           ten_u(ncol,km), ten_v(ncol,km))
  allocate(qtr(ncol,km,nn), dqtr(ncol,km,nn), ten_q(ncol,km,ntrac), tmf(ncol,km,ntrac))
  allocate(qdummy(ncol,km), sig(ncol,km), om(ncol,km), sig2(ncol,km), om2(ncol,km))
  read(10) psp, garea, hpbl
  read(10) islimsk, kcnv
  read(10) delp, prslp, phil, dot, q1, t1, u1, v1
  read(10) tkeh
  read(10) qtr
  read(10) cnvw, cnvc, ud_mf, dt_mf
  close(10)

  call gpvs()
  if (command_argument_count() >= 3) then
    call get_command_argument(3, ftab)
    xinc = (330.0_kind_phys - 180.0_kind_phys) / (7501 - 1)
    do j = 1, 7501
      x = 180.0_kind_phys + (j - 1) * xinc
      tab(j) = fpvsx(x)
    end do
    open(12, file=trim(ftab), access='stream', form='unformatted', status='replace')
    write(12) tab
    close(12)
  end if

  tmf = 0; qdummy = 0; sig = 0; om = 0; sig2 = 0; om2 = 0; fscav = 0; kbot = 0; ktop = 0; rn = 0
  call samfshalcnv_run(ncol, km, nn, 0, 0, con_cliq, con_cp, con_cvap, &
       con_eps, con_epsm1, con_fvirt, con_g, con_hvap, con_rd, con_rv, &
       con_t0c, delt, ntk, ntr, delp, .false., .false., &
       tmf, qdummy, .false., .false., &
       prslp, psp, phil, tkeh, qtr, dqtr, qdummy, q1, q1, t1, u1, v1, fscav, &
       rn, kbot, ktop, kcnv, islimsk, garea, 1.0_kind_phys, ten_t, ten_u, ten_v, &
       ten_q, dot, 2, hpbl, ud_mf, dt_mf, cnvw, cnvc, &
       0.3_kind_phys, 0.002_kind_phys, 5.e-4_kind_phys, 0.09_kind_phys, &
       0.55_kind_phys, 0.958_kind_phys, .false., &
       sig, sig2, om, om2, 2.0_kind_phys, 1.0_kind_phys, 8.0_kind_phys, &
       1.0_kind_phys, 1.0_kind_phys, 1.0_kind_phys, 3600.0_kind_phys, &
       1.0_kind_phys, errmsg, errflg)

  open(11, file=trim(fout), access='stream', form='unformatted', status='replace')
  write(11) kcnv, kbot, ktop
  write(11) rn
  write(11) ten_t, ten_u, ten_v
  write(11) ten_q
  write(11) dqtr
  write(11) cnvw, cnvc, ud_mf, dt_mf
  write(11) errflg
  write(11) int(storage_size(1.0_conv_wp))
  close(11)
  if (errflg /= 0) print *, 'errflg', errflg, trim(errmsg)
end program ref_samfshal
