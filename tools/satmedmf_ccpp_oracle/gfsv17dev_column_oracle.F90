! Apache-2.0. Wrapper for the unmodified GFS v17 SA-TKE-EDMF reference, develop pin:
! ccpp-physics develop 8b1a0085 (the TEMPO suite FV3_GFS_v17_p8_ugwpv1_tempo) satmedmfvdifq_run, called as
! GFS v17 calls it (GFS_typedefs defaults the GFS v17 namelist leaves in force,
! dspheat = .true.; tte_edmf, sa3dtke, use_oceanuv, do_canopy off; use_lpt 0;
! kinver = levs, as GFS_suite_interstitial_2 leaves it with SAMF shallow).
! Built as ufsatm builds CCPP physics: -fdefault-real-8 -fdefault-double-8
! (kind_phys = 8), or with -DSINGLE_PREC -fno-default-real-8 (kind_phys = 4,
! ufsatm's CCPP_32BIT build), so the scheme's own single-precision build can
! be measured against its double build.  The C interface (binary64 arrays)
! is satmedmf_column_oracle's, so check.Oracle drives any of these builds.
module satmedmf_gfsv17dev_oracle_api
use iso_c_binding
use ccpp_kinds, only: kind_phys
use physcons
use funcphys, only: gpvs,fpvsx,fpvs
use satmedmfvdifq, only: satmedmfvdifq_run
use tridi_mod
implicit none
! The interface TKE the scheme hands the SAMF convection (tkeh), kept from the last call.
real(c_double), allocatable, save :: last_tkeh(:,:)
contains
subroutine satmedmf_table_oracle(table) bind(C)
real(c_double),intent(out) :: table(7501)
real(kind_phys) :: xmin,xmax,xinc,x
integer :: j
xmin=180.0_kind_phys; xmax=330.0_kind_phys
xinc=(xmax-xmin)/(7501-1)
do j=1,7501
 x=xmin+(j-1)*xinc
 table(j)=fpvsx(x)
enddo
end subroutine
subroutine satmedmf_column_oracle(im,km,nt,dt,u,v,t,q,swh,hlw,prsi,prsl,prslk, &
  phii,phil,sfc,du,dv,tdt,rtg,kpbl,hpbl,dkt,dku,sflux) bind(C)
integer(c_int), value :: im,km,nt
real(c_double), value :: dt
real(c_double), intent(in) :: u(im,km),v(im,km),t(im,km),q(im,km,nt)
real(c_double), intent(in) :: swh(im,km),hlw(im,km)
real(c_double), intent(in) :: prsi(im,km+1),prsl(im,km),prslk(im,km)
real(c_double), intent(in) :: phii(im,km+1),phil(im,km),sfc(im,16)
real(c_double), intent(out) :: du(im,km),dv(im,km),tdt(im,km),rtg(im,km,nt)
integer(c_int), intent(out) :: kpbl(im)
real(c_double), intent(out) :: hpbl(im),dkt(im,km),dku(im,km),sflux(im,4)
real(kind_phys) :: ku(im,km),kv(im,km),kt(im,km),kq(im,km,nt),kswh(im,km),khlw(im,km)
real(kind_phys) :: kprsi(im,km+1),kprsl(im,km),kprslk(im,km),kphii(im,km+1),kphil(im,km),ksfc(im,16)
real(kind_phys) :: kdu(im,km),kdv(im,km),ktdt(im,km),krtg(im,km,nt),khpbl(im),kdkt(im,km),kdku(im,km),ksflux(im,4)
real(kind_phys) :: del(im,km),usfco(im),vsfco(im),dtend(im,km,nt),kdt
real(kind_phys) :: def_1(im,km),def_2(im,km),def_3(im,km),dku3d_h(im,km),dku3d_e(im,km),tkeh(im,km)
integer :: kinver(im),dtidx(100+nt,1),errflg,ikpbl(im)
character(512) :: errmsg
call gpvs()
ku=u; kv=v; kt=t; kq=q; kswh=swh; khlw=hlw; kprsi=prsi; kprsl=prsl; kprslk=prslk
kphii=phii; kphil=phil; ksfc=sfc; kdt=dt
kdu=0; kdv=0; ktdt=0; krtg=0; ikpbl=0; khpbl=0; kdkt=0; kdku=0; ksflux=0
dtend=0; dtidx=0; usfco=0; vsfco=0; kinver=km
def_1=0; def_2=0; def_3=0; dku3d_h=0; dku3d_e=0; tkeh=0
del=kprsi(:,1:km)-kprsi(:,2:km+1)
call satmedmfvdifq_run(im=im,km=km,ntrac=nt,ntcw=2,ntrw=3,ntiw=4,ntke=nt, &
 grav=con_g,pi=con_pi,rd=con_rd,cp=con_cp,rv=con_rv,hvap=con_hvap,hfus=con_hfus, &
 fv=con_fvirt,eps=con_eps,epsm1=con_epsm1, &
 mlm=.false.,ntsw=5,ntinc=7, &
 def_1=def_1,def_2=def_2,def_3=def_3,sa3dtke=.false.,dku3d_h=dku3d_h,dku3d_e=dku3d_e, &
 rtg=krtg,u1=ku,v1=kv,t1=kt,q1=kq,usfco=usfco,vsfco=vsfco, &
 use_oceanuv=.false.,swh=kswh,hlw=khlw,xmu=ksfc(:,13),garea=ksfc(:,14), &
 zvfun=ksfc(:,15),sigmaf=ksfc(:,16),psk=ksfc(:,1),rbsoil=ksfc(:,2), &
 zorl=ksfc(:,3),u10m=ksfc(:,9),v10m=ksfc(:,10),fm=ksfc(:,11),fh=ksfc(:,12), &
 tsea=ksfc(:,4),heat=ksfc(:,5),evap=ksfc(:,6),stress=ksfc(:,7),spd1=ksfc(:,8), &
 kpbl=ikpbl,prsi=kprsi,del=del,prsl=kprsl,prslk=kprslk,phii=kphii,phil=kphil, &
 delt=kdt,tte_edmf=.false.,dspheat=.true.,dusfc=ksflux(:,1),dvsfc=ksflux(:,2), &
 dtsfc=ksflux(:,3),dqsfc=ksflux(:,4),hpbl=khpbl,dkt=kdkt,dku=kdku,tkeh=tkeh,kinver=kinver, &
 xkzm_m=1.0_kind_phys,xkzm_h=1.0_kind_phys,xkzm_s=1.0_kind_phys, &
 dspfac=real(1.0,kind_phys),bl_upfr=real(0.13,kind_phys),bl_dnfr=real(0.1,kind_phys), &
 rlmx=real(300.,kind_phys),elmx=real(300.,kind_phys),sfc_rlm=0,tc_pbl=0,use_lpt=0, &
 do_canopy=.false.,cplaqm=.false., &
 ntqv=1,dtend=dtend,dtidx=dtidx,index_of_temperature=1,index_of_x_wind=2, &
 index_of_y_wind=3,index_of_process_pbl=1,gen_tend=.false.,ldiag3d=.false., &
 ten_t=ktdt,ten_u=kdu,ten_v=kdv, &
 errmsg=errmsg,errflg=errflg)
if(errflg /= 0) then
 print *,trim(errmsg)
 error stop 'CCPP column call failed'
endif
du=kdu; dv=kdv; tdt=ktdt; rtg=krtg; kpbl=ikpbl; hpbl=khpbl; dkt=kdkt; dku=kdku; sflux=ksflux
if(allocated(last_tkeh)) deallocate(last_tkeh)
allocate(last_tkeh(im,km)); last_tkeh=tkeh
end subroutine
subroutine satmedmf_solver_oracle(im,km,nt,which,cl,cm,cu,r1,r2,au,a1,a2) bind(C)
integer(c_int),value :: im,km,nt,which
real(c_double),intent(in) :: cl(im,km-1),cm(im,km),cu(im,km-1)
real(c_double),intent(in) :: r1(im,km),r2(im,km*nt)
real(c_double),intent(out) :: au(im,km-1),a1(im,km),a2(im,km*nt)
real(kind_phys) :: kcl(im,km-1),kcm(im,km),kcu(im,km-1),kr1(im,km),kr2(im,km*nt)
real(kind_phys) :: kau(im,km-1),ka1(im,km),ka2(im,km*nt)
kcl=cl; kcm=cm; kcu=cu; kr1=r1; kr2=r2; kau=0; ka1=0; ka2=0
select case(which)
case(1)
 call tridi1(im,km,kcl,kcm,kcu,kr1,kau,ka1)
case(2)
 call tridi2(im,km,kcl,kcm,kcu,kr1,kr2,kau,ka1,ka2)
case(3)
 call tridin(im,km,nt,kcl,kcm,kcu,kr1,kr2,kau,ka1,ka2)
case(4)
 call tridit(im,km,nt,kcl,kcm,kcu,kr2,kau,ka2)
case default
 error stop 'unknown solver'
end select
au=kau; a1=ka1; a2=ka2
end subroutine
subroutine satmedmf_last_tkeh(im,km,out) bind(C)
integer(c_int), value :: im,km
real(c_double), intent(out) :: out(im,km)
out=last_tkeh
end subroutine
end module
