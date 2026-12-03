! Reference driver for the Noah-MP cold start of ccpp-physics GFS_phys_time_vary.fv3.F90 (8b1a00854f).
! The block itself (noahmp_init, lines 383-643) and find_eq_smc (674-693) are included verbatim from the pinned
! source by build.sh; this file only supplies the scope they run in and the column I/O (stream binary, little-endian).
module coldstart_m
  use ccpp_kinds, only: kind_phys
  use noahmp_tables, only: read_mp_table_parameters,             &
                           laim_table,saim_table,sla_table,      &
                           bexp_table,smcmax_table,smcwlt_table, &
                           dwsat_table,dksat_table,psisat_table, &
                           isurban_table,isbarren_table,         &
                           isice_table,iswater_table
  implicit none
  real(kind=kind_phys), parameter :: missing_value = 9.99e20_kind_phys
  real(kind=kind_phys), parameter :: drythresh     =   1.e-4_kind_phys
  real(kind=kind_phys), parameter :: zero          =     0.0_kind_phys
  real(kind=kind_phys), parameter :: one           =     1.0_kind_phys
contains
  subroutine copy_error(myerrmsg, myerrflg, errmsg, errflg)
    character(len=*), intent(in)    :: myerrmsg
    integer,          intent(in)    :: myerrflg
    character(len=*), intent(inout) :: errmsg
    integer,          intent(inout) :: errflg
    errmsg = myerrmsg
    errflg = myerrflg
  end subroutine copy_error

  subroutine coldstart(im, idate, landfrac, tsfcl, snowd, canopy, weasd, vtype, stype, tg3, stc, smc, slc, &
       tvxy,tgxy,tahxy,canicexy,canliqxy,eahxy,cmxy,chxy,fwetxy,sneqvoxy,alboldxy,qsnowxy,wslakexy,taussxy, &
       waxy,wtxy,zwtxy,xlaixy,xsaixy,lfmassxy,stmassxy,rtmassxy,woodxy,stblcpxy,fastcpxy,smcwtdxy,deeprechxy, &
       rechxy,snowxy,snicexy,snliqxy,tsnoxy,smoiseq,zsnsoxy,errmsg,errflg)
    integer, intent(in) :: im, idate(4)
    integer, parameter :: lsoil = 4, lsnow_lsm_lbound = -2, lsnow_lsm_ubound = 0
    integer, parameter :: lsm = 2, lsm_noahmp = 2, nthrds = 1
    real(kind_phys), parameter :: con_t0c = 2.7315e+2_kind_phys
    real(kind_phys) :: zs(4) = (/ -0.1_kind_phys, -0.4_kind_phys, -1.0_kind_phys, -2.0_kind_phys /)
    real(kind_phys) :: dzs(4) = (/ 0.1_kind_phys, 0.3_kind_phys, 0.6_kind_phys, 1.0_kind_phys /)
    real(kind_phys), intent(in) :: landfrac(im), tsfcl(im), snowd(im), canopy(im), tg3(im)
    real(kind_phys), intent(inout) :: weasd(im), stc(im,lsoil), smc(im,lsoil), slc(im,lsoil)
    integer, intent(in) :: vtype(im), stype(im)
    real(kind_phys), intent(inout), dimension(im) :: tvxy,tgxy,tahxy,canicexy,canliqxy,eahxy,cmxy,chxy,fwetxy, &
         sneqvoxy,alboldxy,qsnowxy,wslakexy,taussxy,waxy,wtxy,zwtxy,xlaixy,xsaixy,lfmassxy,stmassxy,rtmassxy, &
         woodxy,stblcpxy,fastcpxy,smcwtdxy,deeprechxy,rechxy,snowxy
    real(kind_phys), intent(inout) :: snicexy(im,lsnow_lsm_lbound:lsnow_lsm_ubound)
    real(kind_phys), intent(inout) :: snliqxy(im,lsnow_lsm_lbound:lsnow_lsm_ubound)
    real(kind_phys), intent(inout) :: tsnoxy (im,lsnow_lsm_lbound:lsnow_lsm_ubound)
    real(kind_phys), intent(inout) :: smoiseq(im,lsoil)
    real(kind_phys), intent(inout) :: zsnsoxy(im,lsnow_lsm_lbound:lsoil)
    character(len=*), intent(inout) :: errmsg
    integer, intent(inout) :: errflg
    integer :: ix, is, imn, vegtyp, soiltyp, isnow, myerrflg
    real(kind_phys) :: masslai, masssai, snd, bexp, smcmax, smcwlt, dwsat, dksat, psisat, ddz
    real(kind_phys), allocatable :: dzsno(:), dzsnso(:)
    character(len=512) :: myerrmsg
    bexp = zero; smcmax = zero; smcwlt = zero; dwsat = zero; dksat = zero; psisat = zero
#include "noahmp_init_block.inc"
  end subroutine coldstart

#include "find_eq_smc.inc"
end module coldstart_m

program coldstart_ref
  use ccpp_kinds, only: kind_phys
  use noahmp_tables, only: read_mp_table_parameters
  use coldstart_m
  implicit none
  integer :: im, month, idate(4), errflg, u
  character(len=512) :: errmsg, fin, fout
  real(kind_phys), allocatable :: landfrac(:), tsfcl(:), snowd(:), canopy(:), weasd(:), tg3(:), stc(:,:), smc(:,:), slc(:,:)
  real(kind_phys), allocatable :: s(:,:), snicexy(:,:), snliqxy(:,:), tsnoxy(:,:), smoiseq(:,:), zsnsoxy(:,:)
  integer, allocatable :: vtype(:), stype(:)
  call get_command_argument(1, fin)
  call get_command_argument(2, fout)
  errmsg = ''; errflg = 0
  call read_mp_table_parameters(errmsg, errflg)
  if (errflg /= 0) then
    print *, trim(errmsg); stop 1
  end if
  open(newunit=u, file=trim(fin), access='stream', form='unformatted', status='old')
  read(u) im, month
  allocate(landfrac(im), tsfcl(im), snowd(im), canopy(im), weasd(im), tg3(im), stc(im,4), smc(im,4), slc(im,4))
  allocate(vtype(im), stype(im))
  read(u) landfrac, tsfcl, snowd, canopy, weasd, tg3, stc, smc, slc, vtype, stype
  close(u)
  idate = (/ 0, month, 1, 2024 /)
  allocate(s(im,29), snicexy(im,-2:0), snliqxy(im,-2:0), tsnoxy(im,-2:0), smoiseq(im,4), zsnsoxy(im,-2:4))
  call coldstart(im, idate, landfrac, tsfcl, snowd, canopy, weasd, vtype, stype, tg3, stc, smc, slc, &
       s(:,1),s(:,2),s(:,3),s(:,4),s(:,5),s(:,6),s(:,7),s(:,8),s(:,9),s(:,10),s(:,11),s(:,12),s(:,13),s(:,14), &
       s(:,15),s(:,16),s(:,17),s(:,18),s(:,19),s(:,20),s(:,21),s(:,22),s(:,23),s(:,24),s(:,25),s(:,26),s(:,27), &
       s(:,28),s(:,29),snicexy,snliqxy,tsnoxy,smoiseq,zsnsoxy,errmsg,errflg)
  open(newunit=u, file=trim(fout), access='stream', form='unformatted', status='replace')
  write(u) errflg, s, snicexy, snliqxy, tsnoxy, smoiseq, zsnsoxy, stc, smc, slc, weasd
  close(u)
end program coldstart_ref
