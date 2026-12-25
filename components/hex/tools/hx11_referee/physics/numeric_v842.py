"""Standalone MPAS-A v8.4.2 slices, taken unchanged from the pinned tree, for tests/test_mpasphys_numeric_v842.py.

usage: MPAS_REF=TREE python numeric_v842.py FOLDER     (tools/hx11_referee/build_physics.sh runs it)

Framework stubs do no physics.  Edge projection is worked out by the caller; its stub keeps that input, so the
coupling witness covers the coupling and not the projection, which has a library of its own.
Writes libauthority.so, control, libclock.so, libradiation.so, libtransport.so, libsource_baseline.so,
libprojection.so, libnumbers.so and libinitial_carriers.so, with reference.json naming the source lines and sums.

THE BREAKAGE THIS PREVENTS (21 Dec 2026): the kit named a folder for these programs and never built them, so 294
comparisons of the card list stopped at the missing file wherever the kit was used, and were left out elsewhere.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess

MAKE = ('make', '-j' + os.environ.get('JOBS', '2'))
STRICT = '-O3 -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations'


def routine(text, name, category='subroutine'):
    name = name.lower()
    lines = text.splitlines(keepends=True)
    start = next(i for i, s in enumerate(lines)
                 if s.strip().lower().startswith(f'{category} {name}('))
    stop = next(i for i in range(start + 1, len(lines))
                if lines[i].strip().lower() == f'end {category} {name}')
    return ''.join(lines[start:stop + 1]), (start + 1, stop + 1)


def build_reference(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ['MPAS_REF'])
    phys = root / 'src/core_atmosphere/physics'
    slices = {}
    for file, name in [('mpas_atmphys_todynamics.F', 'physics_get_tend_work'),
                       ('mpas_atmphys_control.F', 'physics_namelist_check')]:
        text = (phys / file).read_text()
        body, span = routine(text, name)
        slices[name] = body
        (folder / (name + '.inc')).write_text(body)
    shared = '''module mpas_derived_types
 type domain_type
 integer :: dummy=0
 end type
 type block_type
 type(domain_type),pointer :: domain
 end type
 type mpas_pool_type
 integer :: dummy=0
 end type
end module
module mpas_atm_dimensions
 integer :: nVertLevels, num_scalars
end module
module authority
 use iso_c_binding
 use mpas_derived_types
 use mpas_atm_dimensions
 implicit none
 integer, parameter :: RKIND=c_float, StrKIND=512
 real(RKIND),parameter :: R_d=287.0_RKIND,R_v=461.6_RKIND
 logical :: moist_physics
 character(StrKIND) :: mpas_err_message
 character(StrKIND),target :: values(10)
 character(32),parameter :: keys(10)=[character(32) :: &
 'config_physics_suite','config_microp_scheme','config_convection_scheme', &
 'config_pbl_scheme','config_gwdo_scheme','config_radt_lw_scheme', &
 'config_radt_sw_scheme','config_radt_cld_scheme','config_sfclayer_scheme','config_lsm_scheme']
 abstract interface
 subroutine halo_exchange_routine(domain,halo_group,withGPUAwareMPI,ierr)
 import domain_type
 type(domain_type),intent(inout) :: domain
 character(*),intent(in) :: halo_group
 logical,intent(in),optional :: withGPUAwareMPI
 integer,intent(out),optional :: ierr
 end subroutine
 end interface
 contains
 subroutine mpas_pool_get_config(pool,name,val)
 type(mpas_pool_type),intent(in) :: pool
 character(*),intent(in) :: name
 character(StrKIND),pointer :: val
 integer :: i
 do i=1,10
 if(trim(name)==trim(keys(i))) then
 val=>values(i)
 return
 endif
 enddo
 error stop 'unknown pool selector'
 end subroutine
 subroutine mpas_log_write(text)
 character(*),intent(in) :: text
 end subroutine
 subroutine physics_message(text)
 character(*),intent(in) :: text
 end subroutine
 subroutine physics_error_fatal(text)
 character(*),intent(in) :: text
 write(*,'(a)') trim(text)
 stop 1
 end subroutine
 subroutine exchange(domain,halo_group,withGPUAwareMPI,ierr)
 type(domain_type),intent(inout) :: domain
 character(*),intent(in) :: halo_group
 logical,intent(in),optional :: withGPUAwareMPI
 integer,intent(out),optional :: ierr
 if(present(ierr)) ierr=0
 end subroutine
 subroutine tend_toEdges(block,mesh,ux,uy,out)
 type(block_type),intent(in) :: block
 type(mpas_pool_type),intent(in) :: mesh
 real(RKIND),intent(in) :: ux(:,:),uy(:,:)
 real(RKIND),intent(inout) :: out(:,:)
 ! Edge projection intentionally supplied independently by witness.
 end subroutine
'''
    wrapper = '''
 subroutine couple(nlev,ncells,nedges,nsolve,nesolve,nspecies,pbl,cu,micro,lw,sw,rk,split, &
                    m,me,tm,sc,r,be,ce,diag,ot,os,ou) bind(c)
 integer(c_int),value :: nlev,ncells,nedges,nsolve,nesolve,nspecies,pbl,cu,micro,lw,sw,rk,split
 real(c_float),intent(in) :: m(nlev,ncells),me(nlev,nedges),tm(nlev,ncells),sc(nspecies,nlev,ncells)
 real(c_float),intent(in) :: r(nlev,ncells,17),be(nlev,nedges),ce(nlev,nedges)
 real(c_float),intent(inout) :: diag(nlev,nedges)
 real(c_float),intent(out) :: ot(nlev,ncells),os(nspecies,nlev,ncells),ou(nlev,nedges)
 real(c_float) :: mass(nlev,ncells+1),edge(nlev,nedges+1),theta(nlev,ncells+1)
 real(c_float) :: scalars(nspecies,nlev,ncells+1),rates(nlev,ncells+1,17)
 real(c_float) :: pedge(nlev,nedges+1),cedge(nlev,nedges+1),ud(nlev,nedges+1)
 real(c_float) :: tendth(nlev,ncells+1),outth(nlev,ncells+1),outsc(nspecies,nlev,ncells+1),outu(nlev,nedges+1)
 type(block_type) :: block
 type(domain_type),target :: domain
 type(mpas_pool_type) :: mesh
 character(StrKIND) :: ps,cs,ms,ls,ss
 block%domain=>domain
 nVertLevels=nlev
 num_scalars=nspecies
 ps='off'; cs='off'; ms='mp_wsm6'; ls='off'; ss='off'
 if(pbl==1) ps='bl_ysu'
 if(pbl==2) ps='bl_mynn'
 if(cu==1) cs='cu_grell_freitas'
 if(cu==2) cs='cu_kain_fritsch'
 if(cu==3) cs='cu_tiedtke'
 if(cu==4) cs='cu_ntiedtke'
 if(micro==1) ms='mp_thompson_aerosols'
 if(lw==1) ls='rrtmg_lw'
 if(sw==1) ss='rrtmg_sw'
 mass=0.; edge=0.; theta=0.; scalars=0.; rates=0.; pedge=0.; cedge=0.; ud=0.
 mass(:,1:ncells)=m; edge(:,1:nedges)=me; theta(:,1:ncells)=tm
 scalars(:,:,1:ncells)=sc; rates(:,1:ncells,:)=r
 pedge(:,1:nedges)=be; cedge(:,1:nedges)=ce; ud(:,1:nedges)=diag
 tendth=0.; outth=0.; outsc=0.; outu=0.
 call physics_get_tend_work(block,mesh,ncells,nedges,nsolve,nesolve,rk,split, &
 ps,cs,ms,ls,ss,1,2,3,4,5,9,7,10,11, mass,edge,theta,scalars, &
 rates(:,:,1),rates(:,:,1),rates(:,:,1),rates(:,:,2),rates(:,:,3),rates(:,:,4),rates(:,:,5), &
 rates(:,:,7),rates(:,:,6),rates(:,:,8),rates(:,:,9), &
 rates(:,:,10),rates(:,:,10),rates(:,:,10),rates(:,:,11),rates(:,:,12),rates(:,:,14),rates(:,:,13),rates(:,:,15), &
 rates(:,:,16),rates(:,:,17),pedge,cedge,tendth,outth,outsc,outu,ud,exchange)
 ot=outth(:,1:ncells); os=outsc(:,:,1:ncells); ou=outu(:,1:nedges); diag=ud(:,1:nedges)
 end subroutine
end module
'''
    (folder / 'authority.f90').write_text(shared + slices['physics_namelist_check']
                                        + slices['physics_get_tend_work'] + wrapper)
    (folder / 'control.f90').write_text('''program control
 use authority
 type(mpas_pool_type) :: configs
 integer :: i
 do i=1,10
 read(*,'(a)') values(i)
 enddo
 call physics_namelist_check(configs)
 do i=2,10
 write(*,'(a)') trim(values(i))
 enddo
 write(*,'(l1)') moist_physics
end program
''')
    (folder / 'Makefile').write_text('''FC=gfortran
FFLAGS=''' + STRICT + ''' -ffree-line-length-none -fPIC
all: libauthority.so control
libauthority.so: authority.f90
\t$(FC) $(FFLAGS) -shared authority.f90 -o $@
control: libauthority.so control.f90
\t$(FC) $(FFLAGS) control.f90 -L. -lauthority -Wl,-rpath,'$$ORIGIN' -o $@
''')
    proc = subprocess.run([*MAKE],cwd=folder,text=True,capture_output=True)
    (folder / 'build.log').write_text(proc.stdout + proc.stderr)
    if proc.returncode:
        raise RuntimeError(proc.stdout + proc.stderr)
    return folder


def build_auxiliary(folder):
    """Pristine recurring-clock and radiation-update routines with pool stubs."""
    folder = Path(folder)
    root = Path(os.environ['MPAS_REF'])
    time = (root / 'src/framework/mpas_timekeeping.F').read_text()
    def grab(start, end):
        lines = time.splitlines(keepends=True)
        i = next(i for i,s in enumerate(lines) if s.strip().lower().startswith(start))
        j = next(j for j in range(i+1,len(lines)) if lines[j].strip().lower()==end)
        return ''.join(lines[i:j+1])
    clock = '''module clock_authority
 use iso_c_binding
 implicit none
 integer,parameter :: I8KIND=c_int64_t,MPAS_FORWARD=1,MPAS_NOW=1
 type MPAS_Time_type
 integer(c_int64_t) :: tick
 end type
 type MPAS_TimeInterval_type
 integer(c_int64_t) :: tick
 end type
 type MPAS_Alarm_type
 type(MPAS_Time_type) :: ringTime,prevRingTime
 type(MPAS_TimeInterval_type) :: ringTimeInterval
 logical :: isRecurring=.true.,isSet=.true.
 character(32) :: alarmID='witness'
 type(MPAS_Alarm_type),pointer :: next=>null()
 end type
 type MPAS_Clock_type
 integer :: direction=MPAS_FORWARD
 type(MPAS_Time_type) :: now
 type(MPAS_Alarm_type),pointer :: alarmListHead=>null()
 end type
 interface operator(+)
 module procedure add
 end interface
 interface operator(-)
 module procedure subt,subi
 end interface
 interface operator(<=)
 module procedure le
 end interface
 interface operator(>=)
 module procedure ge
 end interface
 contains
 function add(t,i) result(o)
 type(MPAS_Time_type),intent(in) :: t
 type(MPAS_TimeInterval_type),intent(in) :: i
 type(MPAS_Time_type) :: o
 o%tick=t%tick+i%tick
 end function
 function subt(t,u) result(o)
 type(MPAS_Time_type),intent(in) :: t,u
 type(MPAS_TimeInterval_type) :: o
 o%tick=t%tick-u%tick
 end function
 function subi(t,i) result(o)
 type(MPAS_Time_type),intent(in) :: t
 type(MPAS_TimeInterval_type),intent(in) :: i
 type(MPAS_Time_type) :: o
 o%tick=t%tick-i%tick
 end function
 logical function le(t,u)
 type(MPAS_Time_type),intent(in) :: t,u
 le=t%tick<=u%tick
 end function
 logical function ge(t,u)
 type(MPAS_Time_type),intent(in) :: t,u
 ge=t%tick>=u%tick
 end function
 function mpas_get_clock_time(clock,when,ierr) result(t)
 type(MPAS_Clock_type),intent(in) :: clock
 integer,intent(in) :: when
 integer,intent(out),optional :: ierr
 type(MPAS_Time_type) :: t
 t=clock%now
 if(present(ierr)) ierr=0
 end function
 integer function mpas_threading_get_thread_num()
 mpas_threading_get_thread_num=0
 end function
 subroutine mpas_interval_division(ref_time,num,den,n,rem)
 type(MPAS_Time_type),intent(in) :: ref_time
 type(MPAS_TimeInterval_type),intent(in) :: num,den
 integer(c_int64_t),intent(out) :: n
 type(MPAS_TimeInterval_type),intent(out) :: rem
 n=num%tick/den%tick
 rem%tick=mod(num%tick,den%tick)
 end subroutine
'''
    clock += grab('logical function mpas_in_ringing_envelope(', 'end function mpas_in_ringing_envelope')
    clock += grab('subroutine mpas_reset_clock_alarm(', 'end subroutine mpas_reset_clock_alarm')
    clock += '''
 subroutine schedule(period,start,n,times,ahead,reset,flags,nexts) bind(c)
 integer(c_int64_t),value :: period,start,ahead
 integer(c_int),value :: n,reset
 integer(c_int64_t),intent(in) :: times(n)
 integer(c_int),intent(out) :: flags(n)
 integer(c_int64_t),intent(out) :: nexts(n)
 type(MPAS_Clock_type) :: clock
 type(MPAS_Alarm_type),target :: alarm
 type(MPAS_TimeInterval_type) :: interval
 integer :: i
 alarm%ringTime%tick=start
 alarm%ringTimeInterval%tick=period
 alarm%prevRingTime%tick=start-period
 clock%alarmListHead=>alarm
 interval%tick=ahead
 do i=1,n
 clock%now%tick=times(i)
 flags(i)=0
 if(mpas_in_ringing_envelope(clock,clock%alarmListHead,interval)) flags(i)=1
 if(reset==1) call mpas_reset_clock_alarm(clock,'witness',interval)
 nexts(i)=alarm%prevRingTime%tick+period
 enddo
 end subroutine
end module
'''
    (folder / 'clock.f90').write_text(clock)
    update_path = root / 'src/core_atmosphere/physics/mpas_atmphys_update.F'
    update, _ = routine(update_path.read_text(), 'update_radiation_diagnostics')
    radiation = '''module radiation_authority
 use iso_c_binding
 use mpas_derived_types,only:mpas_pool_type
 implicit none
 integer,parameter :: RKIND=c_float
 real(c_float) :: dt_dyn
 logical :: l_acradt
 real(c_float),target :: bucket
 integer,target :: nCellsSolve
 real(c_float),pointer :: flux(:,:),acc(:,:)
 integer(c_int),pointer :: counters(:,:)
 character(8),parameter :: fields(16)=[character(8):: &
 'swdnb','swdnbc','swdnt','swdntc','swupb','swupbc','swupt','swuptc', &
 'lwdnb','lwdnbc','lwdnt','lwdntc','lwupb','lwupbc','lwupt','lwuptc']
 interface mpas_pool_get_array
 module procedure get_real,get_int
 end interface
 contains
 subroutine mpas_pool_get_config(pool,name,val)
 type(mpas_pool_type),intent(in) :: pool
 character(*),intent(in) :: name
 real(c_float),pointer :: val
 val=>bucket
 end subroutine
 subroutine mpas_pool_get_dimension(pool,name,val)
 type(mpas_pool_type),intent(in) :: pool
 character(*),intent(in) :: name
 integer,pointer :: val
 val=>nCellsSolve
 end subroutine
 subroutine get_real(pool,name,val)
 type(mpas_pool_type),intent(in) :: pool
 character(*),intent(in) :: name
 real(c_float),pointer :: val(:)
 integer :: j
 do j=1,16
 if(trim(name)==trim(fields(j))) then
 val=>flux(:,j)
 return
 else if(trim(name)=='ac'//trim(fields(j))) then
 val=>acc(:,j)
 return
 endif
 enddo
 error stop 'unknown radiation field'
 end subroutine
 subroutine get_int(pool,name,val)
 type(mpas_pool_type),intent(in) :: pool
 character(*),intent(in) :: name
 integer(c_int),pointer :: val(:)
 integer :: j
 do j=1,16
 if(trim(name)=='i_ac'//trim(fields(j))) then
 val=>counters(:,j)
 return
 endif
 enddo
 error stop 'unknown radiation counter'
 end subroutine
'''
    radiation += update + '''
 subroutine radiation(n,solve,dt,threshold,ring,f,a,c) bind(c)
 integer(c_int),value :: n,solve,ring
 real(c_float),value :: dt,threshold
 real(c_float),target :: f(n,16),a(n,16)
 integer(c_int),target :: c(n,16)
 type(mpas_pool_type) :: pool
 flux=>f; acc=>a; counters=>c
 nCellsSolve=solve; dt_dyn=dt; bucket=threshold; l_acradt=ring==1
 call update_radiation_diagnostics(pool,pool,pool,1,solve)
 nullify(flux,acc,counters)
 end subroutine
end module
'''
    (folder / 'radiation.f90').write_text(radiation)
    with (folder / 'Makefile').open('a') as out:
        out.write('''
aux: libclock.so libradiation.so
libclock.so: clock.f90
\t$(FC) $(FFLAGS) -shared clock.f90 -o $@
libradiation.so: libauthority.so radiation.f90
\t$(FC) $(FFLAGS) -shared radiation.f90 -o $@
''')
    proc = subprocess.run([*MAKE,'aux'],cwd=folder,text=True,capture_output=True)
    (folder / 'aux-build.log').write_text(proc.stdout + proc.stderr)
    if proc.returncode:
        raise RuntimeError(proc.stdout + proc.stderr)
    metadata = {'strict_flags':STRICT,'sources':{}}
    for f in [phys_path for phys_path in [root/'src/core_atmosphere/physics/mpas_atmphys_control.F',
                    root/'src/core_atmosphere/physics/mpas_atmphys_todynamics.F',update_path,
                    root/'src/framework/mpas_timekeeping.F']]:
        metadata['sources'][str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    for name in ['libauthority.so','libclock.so','libradiation.so','control']:
        metadata[name] = hashlib.sha256((folder/name).read_bytes()).hexdigest()
    (folder / 'reference.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return folder


def build_transport(folder):
    """Unchanged arithmetic statements; time_integration.F:2782-2800."""
    folder=Path(folder)
    root=Path(os.environ['MPAS_REF'])
    path=root/'src/core_atmosphere/dynamics/mpas_atm_time_integration.F'
    lines=path.read_text().splitlines(keepends=True)
    body=''.join(lines[2781:2800])
    assert 'if (config_monotonic) then' in body
    assert 'where ( scalars_2(:,:,:) < 0.0)' in body
    code='''subroutine transport(nVertLevels,nCells,nCellsSolve,num_scalars,index_qv,handoff,mono, &
 dt,scalars_1,scalars_2,theta_m,rqvdynten,rthdynten) bind(c)
 use iso_c_binding
 implicit none
 integer,parameter :: RKIND=c_float
 real(RKIND),parameter :: rv=461.6_RKIND,rgas=287.0_RKIND
 integer(c_int),value :: nVertLevels,nCells,nCellsSolve,num_scalars,index_qv,handoff,mono
 real(c_float),value :: dt
 real(RKIND) :: scalars_1(num_scalars,nVertLevels,nCells),scalars_2(num_scalars,nVertLevels,nCells)
 real(RKIND) :: theta_m(nVertLevels,nCells),rqvdynten(nVertLevels,nCells),rthdynten(nVertLevels,nCells)
 real(RKIND) :: fac_m,theta_local
 integer :: k,iCell
 logical :: config_monotonic
 config_monotonic=mono==1
 if(handoff==1) then
'''+body+'''\nend subroutine\n'''
    (folder/'transport.f90').write_text(code)
    with (folder/'Makefile').open('a') as out:
        out.write('''
transport: libtransport.so
libtransport.so: transport.f90
\t$(FC) $(FFLAGS) -shared transport.f90 -o $@
''')
    proc=subprocess.run([*MAKE,'transport'],cwd=folder,text=True,capture_output=True)
    (folder/'transport-build.log').write_text(proc.stdout+proc.stderr)
    if proc.returncode:
        raise RuntimeError(proc.stdout+proc.stderr)
    receipt=json.loads((folder/'reference.json').read_text())
    receipt['sources'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    receipt['transport_statements_sha256']=hashlib.sha256(body.encode()).hexdigest()
    receipt['libtransport.so']=hashlib.sha256((folder/'libtransport.so').read_bytes()).hexdigest()
    (folder/'reference.json').write_text(json.dumps(receipt,indent=2)+'\n')


def build_transport_baseline(folder):
    """Native source update statements; mpas_atm_time_integration.F:5199-5213."""
    folder = Path(folder)
    root = Path(os.environ['MPAS_REF'])
    path = root/'src/core_atmosphere/dynamics/mpas_atm_time_integration.F'
    lines = path.read_text().splitlines(keepends=True)
    body = ''.join(lines[5198:5213])
    # This reference is the DO_PHYSICS build. Exclude its dry-only branch.
    body = body[:body.index('#ifndef DO_PHYSICS')] + body[body.index('#endif')+len('#endif'):]
    assert 'scalars_old(iScalar,k,iCell)+dt*scalar_tend' in body
    code = '''subroutine source_baseline(nVertLevels,nCells,nCellsSolve,num_scalars,dt, &
 scalars_old,scalar_tend,rho_zz_old) bind(c)
 use iso_c_binding
 implicit none
 integer,parameter :: RKIND=c_float
 integer(c_int),value :: nVertLevels,nCells,nCellsSolve,num_scalars
 real(c_float),value :: dt
 real(RKIND) :: scalars_old(num_scalars,nVertLevels,nCells)
 real(RKIND) :: scalar_tend(num_scalars,nVertLevels,nCells),rho_zz_old(nVertLevels,nCells)
 integer :: iCell,k,iScalar,cellSolveStart,cellSolveEnd
 cellSolveStart=1
 cellSolveEnd=nCellsSolve
''' + body + '\nend subroutine\n'
    (folder/'source_baseline.f90').write_text(code)
    (folder/'source_baseline.mk').write_text('''FC=gfortran
FFLAGS=''' + STRICT + ''' -ffree-line-length-none -fPIC
all: libsource_baseline.so
libsource_baseline.so: source_baseline.f90
\t$(FC) $(FFLAGS) -shared $< -o $@
''')
    proc = subprocess.run([*MAKE, '-f', 'source_baseline.mk'],
                          cwd=folder, text=True, capture_output=True)
    (folder/'source_baseline-build.log').write_text(proc.stdout+proc.stderr)
    if proc.returncode:
        raise RuntimeError(proc.stdout+proc.stderr)
    metadata = {'strict_flags': STRICT, 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'statements_sha256': hashlib.sha256(body.encode()).hexdigest(),
                'library_sha256': hashlib.sha256((folder/'libsource_baseline.so').read_bytes()).hexdigest()}
    (folder/'source_baseline-reference.json').write_text(json.dumps(metadata, indent=2)+'\n')


def build_projection(folder):
    """Unchanged complete tend_toEdges; mpas_atmphys_todynamics.F:501-552."""
    folder=Path(folder)
    root=Path(os.environ['MPAS_REF'])
    path=root/'src/core_atmosphere/physics/mpas_atmphys_todynamics.F'
    body,span=routine(path.read_text(),'tend_toEdges')
    code='''module projection_authority
 use iso_c_binding
 use mpas_derived_types
 implicit none
 integer,parameter :: RKIND=c_float
 integer,target :: nCells,nCellsSolve,nEdges
 real(c_float),pointer :: east(:,:),north(:,:),edgeNormalVectors(:,:)
 integer(c_int),pointer :: cellsOnEdge(:,:)
 interface mpas_pool_get_array
 module procedure get_real,get_int
 end interface
 contains
 subroutine mpas_pool_get_dimension(pool,name,val)
 type(mpas_pool_type),intent(in) :: pool
 character(*),intent(in) :: name
 integer,pointer :: val
 select case(name)
 case('nCells');val=>nCells
 case('nCellsSolve');val=>nCellsSolve
 case('nEdges');val=>nEdges
 end select
 end subroutine
 subroutine get_real(pool,name,val)
 type(mpas_pool_type),intent(in) :: pool
 character(*),intent(in) :: name
 real(c_float),pointer :: val(:,:)
 select case(name)
 case('east');val=>east
 case('north');val=>north
 case('edgeNormalVectors');val=>edgeNormalVectors
 end select
 end subroutine
 subroutine get_int(pool,name,val)
 type(mpas_pool_type),intent(in) :: pool
 character(*),intent(in) :: name
 integer,pointer :: val(:,:)
 val=>cellsOnEdge
 end subroutine
'''+body+'''
 subroutine projection(nlev,nc,ne,solve,cells,e,n,normal,u,v,out) bind(C)
 integer(c_int),value :: nlev,nc,ne,solve
 integer(c_int),target :: cells(2,ne)
 real(c_float),target :: e(3,nc),n(3,nc),normal(3,ne),u(nlev,nc),v(nlev,nc)
 real(c_float),intent(out) :: out(nlev,ne)
 type(block_type) :: block
 type(mpas_pool_type) :: mesh
 nCells=nc;nEdges=ne;nCellsSolve=solve
 cellsOnEdge=>cells;east=>e;north=>n;edgeNormalVectors=>normal
 call tend_toEdges(block,mesh,u,v,out)
 nullify(cellsOnEdge,east,north,edgeNormalVectors)
 end subroutine
end module
'''
    (folder/'projection.f90').write_text(code)
    (folder/'projection.mk').write_text('FC=gfortran\nFFLAGS='+STRICT+
        ' -ffree-line-length-none -fPIC\nall: libprojection.so\nlibprojection.so: projection.f90\n'
        '\t$(FC) $(FFLAGS) -shared $< -o $@\n')
    proc=subprocess.run([*MAKE,'-f','projection.mk'],cwd=folder,text=True,capture_output=True)
    (folder/'projection-build.log').write_text(proc.stdout+proc.stderr)
    if proc.returncode: raise RuntimeError(proc.stdout+proc.stderr)
    receipt=json.loads((folder/'reference.json').read_text())
    receipt['projection_source_lines']=list(span)
    receipt['projection_routine_sha256']=hashlib.sha256(body.encode()).hexdigest()
    receipt['libprojection.so']=hashlib.sha256((folder/'libprojection.so').read_bytes()).hexdigest()
    (folder/'reference.json').write_text(json.dumps(receipt,indent=2)+'\n')


def build_number_carriers(folder):
    """Complete number selection slice; mpas_atmphys_interface.F:357-425."""
    folder=Path(folder)
    root=Path(os.environ['MPAS_REF'])
    path=root/'src/core_atmosphere/physics/mpas_atmphys_interface.F'
    body=''.join(path.read_text().splitlines(keepends=True)[356:425])
    code='''module number_authority
 use iso_c_binding
 implicit none
 integer,parameter :: RKIND=c_float
 integer,target :: indices(4)=[1,2,3,4]
 contains
 subroutine mpas_pool_get_dimension(state,name,index)
 integer,intent(in) :: state
 character(*),intent(in) :: name
 integer,pointer :: index
 select case(name)
 case('index_nc');index=>indices(1)
 case('index_ni');index=>indices(2)
 case('index_nifa');index=>indices(3)
 case('index_nwfa');index=>indices(4)
 end select
 end subroutine
 subroutine numbers(nlev,ncells,solve,aerosol,mynn,flags,input,output) bind(C)
 integer(c_int),value :: nlev,ncells,solve,aerosol,mynn
 integer(c_int),intent(in) :: flags(4)
 real(c_float),target :: input(4,nlev,ncells),output(ncells,nlev,4)
 real(c_float),pointer :: scalars(:,:,:),nc(:,:),ni(:,:),nifa(:,:),nwfa(:,:)
 real(c_float),pointer :: nc_p(:,:,:),ni_p(:,:,:),nifa_p(:,:,:),nwfa_p(:,:,:)
 integer,pointer :: index_nc,index_ni,index_nifa,index_nwfa
 integer :: its,ite,kts,kte,jts,jte,i,k,j,state
 character(64) :: microp_scheme,pbl_scheme
 logical :: f_nc,f_ni,f_nifa,f_nwfa
 its=1;ite=solve;kts=1;kte=nlev;jts=1;jte=1;state=0
 scalars=>input
 nc_p=>output(:,:,1:1);ni_p=>output(:,:,2:2)
 nifa_p=>output(:,:,3:3);nwfa_p=>output(:,:,4:4)
 microp_scheme='off';pbl_scheme='off'
 if(aerosol/=0) microp_scheme='mp_thompson_aerosols'
 if(mynn/=0) pbl_scheme='bl_mynn'
 f_nc=flags(1)/=0;f_ni=flags(2)/=0;f_nifa=flags(3)/=0;f_nwfa=flags(4)/=0
'''+body+'''
 end subroutine
end module
'''
    (folder/'numbers.f90').write_text(code)
    (folder/'numbers.mk').write_text('FC=gfortran\nFFLAGS='+STRICT+
        ' -ffree-line-length-none -fPIC\nall: libnumbers.so\nlibnumbers.so: numbers.f90\n'
        '\t$(FC) $(FFLAGS) -shared $< -o $@\n')
    proc=subprocess.run([*MAKE,'-f','numbers.mk'],cwd=folder,text=True,capture_output=True)
    (folder/'numbers-build.log').write_text(proc.stdout+proc.stderr)
    if proc.returncode: raise RuntimeError(proc.stdout+proc.stderr)
    receipt=json.loads((folder/'reference.json').read_text())
    receipt['number_carrier_source_lines']=[357,425]
    receipt['number_carrier_slice_sha256']=hashlib.sha256(body.encode()).hexdigest()
    receipt['libnumbers.so']=hashlib.sha256((folder/'libnumbers.so').read_bytes()).hexdigest()
    (folder/'reference.json').write_text(json.dumps(receipt,indent=2)+'\n')


def build_real_initial_fields(folder):
    """Reference-only carrier initialization; time_integration.F:7546-7547."""
    folder=Path(folder)
    root=Path(os.environ['MPAS_REF'])
    source=root/'src/core_atmosphere/dynamics/mpas_atm_time_integration.F'
    body=''.join(source.read_text().splitlines(keepends=True)[7545:7547])
    code='''! Reference fixture: mpas_atm_time_integration.F:7546-7547.
module initialized_carriers
 use iso_c_binding
 implicit none
 integer,parameter :: RKIND=c_float,index_qv=1
 real(RKIND),parameter :: rgas=287.0_RKIND,rv=461.6_RKIND,rvord=rv/rgas
 contains
 subroutine initialize_carriers(nVertLevels,nCells,rho,zz,theta,scalars,rho_zz,theta_m) bind(C)
 integer(c_int),value :: nVertLevels,nCells
 real(RKIND),intent(in) :: rho(nVertLevels,nCells),zz(nVertLevels,nCells),theta(nVertLevels,nCells)
 real(RKIND),intent(in) :: scalars(1,nVertLevels,nCells)
 real(RKIND),intent(out) :: rho_zz(nVertLevels,nCells),theta_m(nVertLevels,nCells)
 integer :: iCell,k
 do iCell=1,nCells
 do k=1,nVertLevels
'''+body+'''
 enddo
 enddo
 end subroutine
end module
'''
    (folder/'initial_carriers.f90').write_text(code)
    (folder/'initial_carriers.mk').write_text('FC=gfortran\nFFLAGS='+STRICT+
        ' -ffree-line-length-none -fPIC\nall: libinitial_carriers.so\nlibinitial_carriers.so: initial_carriers.f90\n'
        '\t$(FC) $(FFLAGS) -shared $< -o $@\n')
    proc=subprocess.run([*MAKE,'-f','initial_carriers.mk'],cwd=folder,text=True,capture_output=True)
    (folder/'initial_carriers-build.log').write_text(proc.stdout+proc.stderr)
    if proc.returncode: raise RuntimeError(proc.stdout+proc.stderr)
    receipt=json.loads((folder/'reference.json').read_text())
    receipt['initial_carrier_source_lines']=[7546,7547]
    receipt['initial_carrier_slice_sha256']=hashlib.sha256(body.encode()).hexdigest()
    receipt['libinitial_carriers.so']=hashlib.sha256((folder/'libinitial_carriers.so').read_bytes()).hexdigest()
    (folder/'reference.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__ == '__main__':
    import sys
    for build in (build_reference, build_auxiliary, build_transport, build_transport_baseline, build_projection,
                  build_number_carriers, build_real_initial_fields):
        build(sys.argv[1])
