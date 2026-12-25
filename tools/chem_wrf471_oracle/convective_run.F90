! WRF v4.7.1 grelldrvct on 24 soundings: weak to violent instability, wind
! shear, elevated terrain, no rain, and columns whose cloud is too shallow.
program convective_run
 use oracle_io
 use convective_wrf
 implicit none
 integer, parameter :: nc=24, nspec=20
 integer, parameter :: none(nc)=0
 real, parameter :: xlv=2.5e6, r_v=461.6, cp=7.*287./2., g=9.81
 integer :: nz,nn,i,k,n,scav
 real :: dt,dx,zz,theta,rh,es,qs,pk,tk,frac
 real, allocatable :: chem(:,:,:,:),start(:,:,:,:),moist(:,:,:,:),u(:,:,:),v(:,:,:),t(:,:,:)
 real, allocatable :: z(:,:,:),p(:,:,:),dz(:,:,:),rho(:,:,:),ten(:,:,:)
 real :: rain(nc+1,1),wd(nc+1,1,12),xmb(nc+1,1)
 integer :: ks(nc+1,1)
 character(1024) :: root
 character(32) :: name
 call oracle_root(root)
 dt=60.; dx=12000.
 xmb=0.; ks=0
 do nn=1,2
  nz=39+20*(nn-1)
  allocate(chem(nc+1,nz+1,1,nspec),start(nc+1,nz+1,1,nspec),moist(nc+1,nz+1,1,1))
  allocate(u(nc+1,nz+1,1),v(nc+1,nz+1,1),t(nc+1,nz+1,1),z(nc+1,nz+1,1),p(nc+1,nz+1,1))
  allocate(dz(nc+1,nz+1,1),rho(nc+1,nz+1,1),ten(nc+1,nz+1,1))
  moist=0.; u=0.; v=0.; t=250.; p=100.; chem=0.; dz=1.; rho=1.; z=0.
  do i=1,nc
   ! w levels stretch from about 50 m to 600 m; the top is near 18 km
   z(i,1,1)=real(mod(i,5))*350.
   pk=100000.*exp(-z(i,1,1)/8000.)
   do k=1,nz
    frac=real(k-1)/real(nz-1)
    dz(i,k,1)=(50.+real(min(k-1,14))*45.)*39./real(nz)
    z(i,k+1,1)=z(i,k,1)+dz(i,k,1)
    zz=.5*(z(i,k,1)+z(i,k+1,1))-z(i,1,1)
    ! mixed layer, conditionally unstable troposphere, stable stratosphere
    if(zz.lt.1000.) then
      tk=304.-.0095*zz-real(mod(i,3))
    else if(zz.lt.12000.) then
      tk=294.5-real(mod(i,3))-(.0062+.0001*real(mod(i,8)))*(zz-1000.)
    else
      tk=294.5-real(mod(i,3))-(.0062+.0001*real(mod(i,8)))*11000.
    endif
    pk=pk*exp(-9.81*dz(i,k,1)/(287.*tk))
    p(i,k,1)=pk*exp(.5*9.81*dz(i,k,1)/(287.*tk))
    t(i,k,1)=tk
    es=611.2*exp(17.67*(tk-273.15)/(tk-29.65))
    qs=.622*es/(p(i,k,1)-es)
    rh=.82-.05*real(mod(i,4))
    if(zz.gt.1500.) rh=.65-.4*min(1.,(zz-1500.)/9000.)-.03*real(mod(i,6))
    moist(i,k,1,1)=max(1.e-7,rh*qs)
    u(i,k,1)=2.+real(mod(i,7))*zz/2000.
    v(i,k,1)=5.-real(mod(i,3))*zz/4000.
    rho(i,k,1)=p(i,k,1)/(287.*tk)
    do n=2,nspec
      ! a layer near the ground, one aloft, and a uniform one
      chem(i,k,1,n)=1.e-3*real(n)
      if(mod(n,3).eq.0) chem(i,k,1,n)=40.*exp(-zz/1200.)*(1.+.02*real(n))
      if(mod(n,3).eq.1) chem(i,k,1,n)=15.*exp(-((zz-5000.)/1500.)**2)+.1
    enddo
   enddo
  enddo
  rain=0.
  do i=1,nc
   rain(i,1)=.002*real(1+mod(i*5,17))*dt/60.
  enddo
  rain(7,1)=0.; rain(12,1)=.6; rain(18,1)=1.e-6
  ! a cap no parcel passes
  t(20,1:nz,1)=t(20,1:nz,1)+6.*(/(min(1.,real(k)/12.),k=1,nz)/)
  start=chem
  write(name,'(A,I0)') 'nz',nz
  call oracle_open(trim(name))
  call oracle_put('chem',start(1:nc,1:nz,1:1,2:nspec))
  call oracle_put('t',t(1:nc,1:nz,1:1)); call oracle_put('qv',moist(1:nc,1:nz,1:1,1))
  call oracle_put('p',p(1:nc,1:nz,1:1)); call oracle_put('u',u(1:nc,1:nz,1:1))
  call oracle_put('v',v(1:nc,1:nz,1:1)); call oracle_put('surface_z',z(1:nc,1,1:1))
  call oracle_put('rain',rain(1:nc,1:1)); call oracle_put('dt',dt)
  do scav=0,1
   chem=start; wd=0.
   call grelldrvct(dt,5,dx,rho,rain,chem,u,v,t,moist,dz,p,xlv,cp,g,r_v,z,ten, &
     wd(:,:,1),wd(:,:,2),wd(:,:,3),wd(:,:,4),wd(:,:,5),wd(:,:,6),wd(:,:,7),wd(:,:,8), &
     wd(:,:,9),wd(:,:,10),wd(:,:,11),wd(:,:,12),ks,ks,ks,xmb,0,1,5,nspec,300,0,scav,0, &
     1,nc+1,1,2,1,nz+1,1,nc+1,1,1,1,nz+1,1,nc,1,1,1,nz)
   write(name,'(A,I0)') 'after_scav',scav
   call oracle_put(trim(name),chem(1:nc,1:nz,1:1,2:nspec))
  enddo
  call oracle_close()
  deallocate(chem,start,moist,u,v,t,z,p,dz,rho,ten)
 enddo
end program
