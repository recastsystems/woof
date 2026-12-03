! Apache-2.0.  Drives the unmodified ccpp-physics 8b1a0085 GFS_MP_generic_post_run and
! maximum_hourly_diagnostics_run the way the GFS v17 TEMPO suite calls them
! (imp_physics 88, lsm 2 Noah-MP, cal_pre false, exticeden false, lssav true,
! tend_opt_mp 4 here because the state update is TEMPO's own and is graded there,
! samfdeepcnv on so the reflectivity merge runs, no coupling, no DFI radar).
! Built with -fdefault-real-8 -fdefault-double-8 as ufsatm builds CCPP physics.
module mp_post_oracle_api
use iso_c_binding
use ccpp_kinds, only: kind_phys
use GFS_MP_generic_post, only: GFS_MP_generic_post_run
use maximum_hourly_diagnostics, only: maximum_hourly_diagnostics_run
implicit none
contains
subroutine mp_post_oracle(im,levs,nncl,nb,dtp,con_g,con_t0c,rainmin, &
   rainc,rain1,rain0,snow0,ice0,graupel0,tsfc,t2m,dpt2m,u10m,v10m,lsmask, &
   prsl,prsi,del,phil,phii,gt0,gq0,htop,refl, &
   rain,tprcp,ice,snow,graupel,srflag,prv,acc,buckets,pwat) bind(C)
integer(c_int), value :: im,levs,nncl,nb
real(c_double), value :: dtp,con_g,con_t0c,rainmin
real(c_double), intent(in) :: rainc(im),rain1(im),rain0(im),snow0(im),ice0(im),graupel0(im)
real(c_double), intent(in) :: tsfc(im),t2m(im),dpt2m(im),u10m(im),v10m(im),lsmask(im)
real(c_double), intent(in) :: prsl(im,levs),prsi(im,levs+1),del(im,levs),phil(im,levs),phii(im,levs+1)
real(c_double), intent(in) :: gt0(im,levs),gq0(im,levs,1+nncl)
integer(c_int), intent(in) :: htop(im)
real(c_double), intent(inout) :: refl(im,levs)
real(c_double), intent(out) :: rain(im),tprcp(im),ice(im),snow(im),graupel(im),srflag(im),pwat(im)
real(c_double), intent(inout) :: prv(im,10),acc(im,14),buckets(im,nb,2)
real(kind_phys) :: ten(im,levs),tenq(im,levs,1+nncl),dqdt(im,levs,1+nncl),dtdt(im,levs),dudt(im,levs),dvdt(im,levs)
real(kind_phys) :: kgt0(im,levs),gu0(im,levs),gv0(im,levs),kgq0(im,levs,1+nncl),krain_c(im),rann(im,1)
real(kind_phys) :: domr(im),domzr(im),domip(im),doms(im),rhonewsn1(im),dtend(im,levs,1),dqm(im,levs),prevsq(im,levs)
real(kind_phys) :: cnvprcpb(im,nb),totprcpb(im,nb),fh(2),lim(2),xlat(im),xlon(im),sr(im)
integer :: dtidx(200,10),ix(1),lake(im),errflg
character(512) :: errmsg
ten=0; tenq=0; dqdt=0; dtdt=0; dudt=0; dvdt=0; kgt0=gt0; gu0=0; gv0=0; kgq0=gq0; krain_c=rainc; rann=0
domr=0; domzr=0; domip=0; doms=0; rhonewsn1=0; dtend=0; dqm=0; prevsq=0; fh=0; lim=0; xlat=0; xlon=0; sr=0
dtidx=0; ix=0; lake=0
cnvprcpb=buckets(:,:,1); totprcpb=buckets(:,:,2)
call GFS_MP_generic_post_run(im=im,levs=levs,kdt=2,tend_opt_mp=4,nrcm=1,nncl=nncl,ntcw=2,ntrac=1+nncl, &
  imp_physics=88,imp_physics_gfdl=11,imp_physics_thompson=8,imp_physics_tempo=88,imp_physics_nssl=17, &
  imp_physics_mg=10,imp_physics_fer_hires=15,cal_pre=.false.,cplflx=.false.,cplchm=.false.,cpllnd=.false., &
  progsigma=.false.,con_g=con_g,rhowater=1000.0_kind_phys,rainmin=rainmin,dtf=dtp,frain=1.0_kind_phys, &
  rainc=krain_c,rain1=rain1,rann=rann,xlat=xlat,xlon=xlon,ten_t=ten,ten_u=ten,ten_v=ten,ten_q=tenq, &
  dudt=dudt,dvdt=dvdt,dtdt=dtdt,dqdt=dqdt,gt0=kgt0,gu0=gu0,gv0=gv0,gq0=kgq0,prsl=prsl,prsi=prsi,phii=phii, &
  tsfc=tsfc,ice=ice,phil=phil,htop=htop,refl_10cm=refl,imfshalcnv=2,imfshalcnv_gf=3,imfdeepcnv=2, &
  imfdeepcnv_gf=3,imfdeepcnv_samf=2,con_t0c=con_t0c,snow=snow,graupel=graupel, &
  rain0=rain0,ice0=ice0,snow0=snow0,graupel0=graupel0,del=del,rain=rain,domr_diag=domr,domzr_diag=domzr, &
  domip_diag=domip,doms_diag=doms,tprcp=tprcp,srflag=srflag,sr=sr, &
  cnvprcp=acc(:,7),totprcp=acc(:,8),totice=acc(:,9),totsnw=acc(:,10),totgrp=acc(:,11), &
  cnvprcpb=cnvprcpb,totprcpb=totprcpb,toticeb=acc(:,12),totsnwb=acc(:,13),totgrpb=acc(:,14), &
  pwat=pwat,frzr=acc(:,1),frzrb=acc(:,2),frozr=acc(:,3),frozrb=acc(:,4),tsnowp=acc(:,5),tsnowpb=acc(:,6), &
  rhonewsn1=rhonewsn1,exticeden=.false.,lsm=2,lsm_ruc=3,lsm_noahmp=2, &
  raincprv=prv(:,1),rainncprv=prv(:,2),iceprv=prv(:,3),snowprv=prv(:,4),graupelprv=prv(:,5), &
  draincprv=prv(:,6),drainncprv=prv(:,7),diceprv=prv(:,8),dsnowprv=prv(:,9),dgraupelprv=prv(:,10), &
  dtp=dtp,num_diag_buckets=nb,dtend=dtend,dtidx=dtidx,index_of_temperature=1,index_of_process_mp=1, &
  ldiag3d=.false.,qdiag3d=.false.,dqdt_qmicro=dqm,lssav=.true.,num_dfi_radar=0,fh_dfi_radar=fh, &
  index_of_process_dfi_radar=1,ix_dfi_radar=ix,radar_tten_limits=lim,fhour=0.0_kind_phys,prevsq=prevsq, &
  iopt_lake=1,iopt_lake_clm=2,lkm=0,use_lake_model=lake,t2m=t2m,dpt2m=dpt2m,u10m=u10m,v10m=v10m,lsmask=lsmask, &
  errmsg=errmsg,errflg=errflg)
if(errflg /= 0) then
 print *,trim(errmsg)
 error stop 'GFS_MP_generic_post_run failed'
endif
buckets(:,:,1)=cnvprcpb; buckets(:,:,2)=totprcpb
end subroutine

subroutine max_hourly_oracle(im,levs,reset,dtp,u10m,v10m,pgr,gt0,t2m,q2m,rain,mx) bind(C)
integer(c_int), value :: im,levs,reset
real(c_double), value :: dtp
real(c_double), intent(in) :: u10m(im),v10m(im),pgr(im),gt0(im,levs),t2m(im),q2m(im),rain(im)
real(c_double), intent(inout) :: mx(im,8)
real(kind_phys) :: phil(im,levs),refl(im,levs),refdmax(im),refd263(im),prsi(im,levs+1),q3(im,levs)
integer :: errflg
character(512) :: errmsg
phil=0; refl=0; refdmax=0; refd263=0; prsi=0; q3=0
call maximum_hourly_diagnostics_run(im=im,levs=levs,reset=(reset/=0),lradar=.false.,imp_physics=88, &
  imp_physics_gfdl=11,imp_physics_thompson=8,imp_physics_fer_hires=15,imp_physics_nssl=17, &
  con_g=9.80665_kind_phys,phil=phil,gt0=gt0,refl_10cm=refl,refdmax=refdmax,refdmax263k=refd263, &
  u10m=u10m,v10m=v10m,u10max=mx(:,2),v10max=mx(:,3),spd10max=mx(:,1),pgr=pgr,t2m=t2m,q2m=q2m, &
  t02max=mx(:,4),t02min=mx(:,5),rh02max=mx(:,6),rh02min=mx(:,7),dtp=dtp,rain=rain,pratemax=mx(:,8), &
  lightning_threat=.false.,wgrs=q3,prsi=prsi,qgraupel=q3,qsnowwat=q3,qicewat=q3,tgrs=gt0, &
  con_rd=287.05_kind_phys,prsl=q3,kdt=2,errmsg=errmsg,errflg=errflg)
if(errflg /= 0) error stop 'maximum_hourly_diagnostics_run failed'
end subroutine
end module
