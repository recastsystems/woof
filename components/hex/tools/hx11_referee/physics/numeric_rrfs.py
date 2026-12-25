"""Strict slices of the RRFS fork: the namelist control and driver trace, the coupling and the number carriers.

usage: RRFS_MPAS_REF=TREE python numeric_rrfs.py FOLDER     (tools/hx11_referee/build_rrfs.sh runs it)

The trace providers record scheme entry names and do no scheme arithmetic: control-flow evidence, never a native
physics or forecast witness.  librrfs.so and libnumbers.so hold the fork's own arithmetic, for
tests/test_mpasphys_numeric_rrfs.py; no part of the kit built them before 21 Dec 2026, so its 1,281 comparisons ran
nowhere.
"""
from pathlib import Path
import ast
import hashlib
import json
import os
import re
import subprocess

from numeric_v842 import routine, MAKE, STRICT
import numeric_v842 as base

ROOT = Path(os.environ['RRFS_MPAS_REF'])
PIN = '1d6e370e7b43a332074809f170532a216c2212fb'
KEYS = ['config_physics_suite', 'config_microp_scheme', 'config_convection_scheme',
        'config_pbl_scheme', 'config_gwdo_scheme', 'config_radt_lw_scheme',
        'config_radt_sw_scheme', 'config_radt_cld_scheme', 'config_sfclayer_scheme',
        'config_lsm_scheme', 'config_bucket_update']


def build_reference(folder, *, build=True):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    bodies, sources = {}, {}
    for file, name in [('mpas_atmphys_control.F', 'physics_namelist_check'),
                       ('mpas_atmphys_driver.F', 'physics_driver')]:
        path = ROOT / 'src/core_atmosphere/physics' / file
        body, span = routine(path.read_text(), name)
        bodies[name] = body
        (folder / (name + '.inc')).write_text(body)
        sources[name] = {'file': str(path.relative_to(ROOT)), 'lines': span,
                         'sha256': hashlib.sha256(body.encode()).hexdigest()}
    # No explicit interfaces: scientific external entries ignore arguments
    # and emit their own name. All actual routine branches remain unchanged.
    names = sorted(set(re.findall(r'(?i)\bcall\s+(\w+)\s*\(', bodies['physics_driver'])))
    skip = {'mpas_pool_get_config', 'mpas_pool_get_dimension', 'mpas_pool_get_subpool',
            'mpas_timer_start', 'mpas_timer_stop', 'mpas_log_write'}
    operations = [n for n in names if n.lower() not in skip]
    code = '''module authority
 implicit none
 integer,parameter :: RKIND=kind(1.0),StrKIND=512
 type mpas_pool_type
 integer :: dummy=0
 end type
 type block_type
 type(mpas_pool_type),pointer :: configs,structs,dimensions
 type(block_type),pointer :: next=>null()
 end type
 type domain_type
 type(mpas_pool_type),pointer :: configs,dminfo
 type(block_type),pointer :: blocklist
 end type
 abstract interface
 subroutine halo_exchange_routine(domain,halo_group,withGPUAwareMPI,ierr)
 import domain_type
 type(domain_type),intent(inout) :: domain
 character(*),intent(in) :: halo_group
 logical,intent(in),optional :: withGPUAwareMPI
 integer,intent(out),optional :: ierr
 end subroutine
 end interface
 character(StrKIND),target :: values(11)
 character(32),parameter :: keys(11)=[character(32):: ''' + ', &\n'.join("'"+k+"'" for k in KEYS) + ''']
 character(StrKIND) :: mpas_err_message
 logical :: moist_physics,l_radtlw,l_radtsw,l_conv,do_chemistry
 logical,target :: tempo=.false.,frac=.true.,oml=.false.
 integer,target :: cloudpdf=2,threads=1,extents(1)=[1]
 real(RKIND),target :: bucket=1.e9
 type(mpas_pool_type),target :: pool
 interface mpas_pool_get_config
 module procedure get_char,get_int,get_logical,get_real
 end interface
 interface mpas_pool_get_dimension
 module procedure get_dim,get_extent
 end interface
 contains
 subroutine get_char(p,name,v)
 type(mpas_pool_type),intent(in) :: p
 character(*),intent(in) :: name
 character(StrKIND),pointer :: v
 integer :: i
 do i=1,size(keys)
 if(name==keys(i)) then
 v=>values(i)
 return
 endif
 enddo
 error stop 'unknown character config'
 end subroutine
 subroutine get_int(p,name,v)
 type(mpas_pool_type),intent(in) :: p
 character(*),intent(in) :: name
 integer,pointer :: v
 if(name/='config_mynn_cloudpdf') error stop 'unknown integer config'
 v=>cloudpdf
 end subroutine
 subroutine get_logical(p,name,v)
 type(mpas_pool_type),intent(in) :: p
 character(*),intent(in) :: name
 logical,pointer :: v
 select case(name)
 case('config_tempo_cldfra');v=>tempo
 case('config_frac_seaice');v=>frac
 case('config_oml1d');v=>oml
 case default;error stop 'unknown logical config'
 end select
 end subroutine
 subroutine get_real(p,name,v)
 type(mpas_pool_type),intent(in) :: p
 character(*),intent(in) :: name
 real(RKIND),pointer :: v
 if(name/='config_bucket_radt') error stop 'unknown real config'
 v=>bucket
 end subroutine
 subroutine get_dim(p,name,v)
 type(mpas_pool_type),intent(in) :: p
 character(*),intent(in) :: name
 integer,pointer :: v
 v=>threads
 end subroutine
 subroutine get_extent(p,name,v)
 type(mpas_pool_type),intent(in) :: p
 character(*),intent(in) :: name
 integer,pointer :: v(:)
 v=>extents
 end subroutine
 subroutine mpas_pool_get_subpool(p,name,v)
 type(mpas_pool_type),intent(in) :: p
 character(*),intent(in) :: name
 type(mpas_pool_type),pointer :: v
 v=>pool
 end subroutine
 subroutine mpas_log_write(text)
 character(*),intent(in) :: text
 end subroutine
 subroutine mpas_timer_start(text)
 character(*),intent(in) :: text
 end subroutine
 subroutine mpas_timer_stop(text)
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
''' + bodies['physics_namelist_check'] + bodies['physics_driver'] + '\nend module\n'
    stubs = ''.join(f"subroutine {name}()\nwrite(*,'(a)') '{name.lower()}'\nend subroutine\n"
                    for name in operations)
    (folder / 'trace-stubs.f90').write_text(stubs)
    code += '''program witness
 use authority
 implicit none
 type(domain_type) :: domain
 type(block_type),target :: block
 integer :: i
 character(16) :: mode
 call get_command_argument(1,mode)
 do i=1,10
 read(*,'(a)') values(i)
 enddo
 read(*,*) tempo,cloudpdf
 call physics_namelist_check(pool)
 if(mode=='control') then
 do i=2,10
 write(*,'(a)') trim(values(i))
 enddo
 write(*,'(l1)') moist_physics
 write(*,'(i0)') cloudpdf
 else
 read(*,'(a)') values(11)
 read(*,*) l_radtlw,l_radtsw,l_conv,oml,do_chemistry,bucket
 block%configs=>pool;block%structs=>pool;block%dimensions=>pool
 domain%configs=>pool;domain%dminfo=>pool;domain%blocklist=>block
 call physics_driver(domain,1,0._RKIND,exchange)
 endif
end program
'''
    (folder / 'authority.f90').write_text(code)
    numeric = numeric_sources(folder)
    sources.update(numeric)
    (folder / 'Makefile').write_text('FC=gfortran\nFFLAGS=' + STRICT +
        " -ffree-line-length-none -ffree-form -fconvert=big-endian\nall: witness\n"
        'witness: authority.f90 trace-stubs.f90\n\t$(FC) $(FFLAGS) $^ -o $@\n'
        'all: librrfs.so libnumbers.so\n'
        'librrfs.so: numeric.f90\n\t$(FC) $(FFLAGS) -fPIC -shared $< -o $@\n'
        'libnumbers.so: numbers.f90\n\t$(FC) $(FFLAGS) -fPIC -shared $< -o $@\n')
    receipt = {'source_pin': PIN, 'sources': sources, 'strict_flags': STRICT,
               'scope': 'native control and driver branches; scheme stubs record names only'}
    (folder / 'reference.json').write_text(json.dumps(receipt, indent=2) + '\n')
    if not build:
        return folder
    result = subprocess.run([*MAKE], cwd=folder,
                            text=True, capture_output=True)
    (folder / 'build.log').write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    receipt['binary_sha256'] = hashlib.sha256((folder / 'witness').read_bytes()).hexdigest()
    (folder / 'reference.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return folder


def numeric_sources(folder):
    """Reuse framework/wrapper scaffolds, never the v8.4.2 scientific slices."""
    tree = ast.parse(Path(base.__file__).read_text())
    def literal(function, variable):
        node = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==function)
        assignment = next(n for n in node.body if isinstance(n,ast.Assign)
                          and any(isinstance(t,ast.Name) and t.id==variable for t in n.targets))
        # numbers code is concatenated with its body; the first string is the scaffold.
        value = assignment.value
        while isinstance(value,ast.BinOp):
            value = value.left
        return ast.literal_eval(value)
    shared, wrapper = literal('build_reference','shared'),literal('build_reference','wrapper')
    wrapper = wrapper.replace("if(pbl==2) ps='bl_mynn'", "if(pbl==2) ps='bl_mynn'\n if(pbl==3) ps='bl_mynnedmf'\n if(pbl==4) ps='bl_myj'")
    wrapper = wrapper.replace("if(cu==4) cs='cu_ntiedtke'", "if(cu==4) cs='cu_ntiedtke'\n if(cu==5) cs='cu_grell_freitas_li'")
    wrapper = wrapper.replace("if(micro==1) ms='mp_thompson_aerosols'", "if(micro==1) ms='mp_thompson_aerosols'\n if(micro>=2) ms='mp_tempo'")
    wrapper = wrapper.replace('ps,cs,ms,ls,ss,1,2,3,4,5,9,7,10,11',
                              'ps,cs,ms,ls,ss,micro==2,1,2,3,4,5,9,7,10,11')
    path=ROOT/'src/core_atmosphere/physics/mpas_atmphys_todynamics.F'
    body,span=routine(path.read_text(),'physics_get_tend_work')
    (folder/'numeric.f90').write_text(shared.replace('module authority\n','module authority_rrfs_math\n')+body+wrapper)
    numbers=literal('build_number_carriers','code')
    numbers=numbers.replace('logical :: f_nc,f_ni,f_nifa,f_nwfa',
                            'logical :: f_nc,f_ni,f_nifa,f_nwfa,config_tempo_aerosolaware')
    numbers=numbers.replace("if(aerosol/=0) microp_scheme='mp_thompson_aerosols'",
        "if(aerosol==1) microp_scheme='mp_thompson_aerosols'\n if(aerosol>=2) microp_scheme='mp_tempo'\n config_tempo_aerosolaware=aerosol==2")
    numbers=numbers.replace("if(mynn/=0) pbl_scheme='bl_mynn'",
        "if(mynn==1) pbl_scheme='bl_ysu'\n if(mynn==2) pbl_scheme='bl_mynn'\n if(mynn==3) pbl_scheme='bl_mynnedmf'\n if(mynn==4) pbl_scheme='bl_myj'")
    numpath=ROOT/'src/core_atmosphere/physics/mpas_atmphys_interface.F'
    prep,prep_span=routine(numpath.read_text(),'MPAS_to_physics')
    lines=prep.splitlines(keepends=True)
    start=next(i for i,s in enumerate(lines) if 'microp_select: select case(trim(microp_scheme))' in s)
    end=next(i for i in range(start,len(lines)) if 'end select pbl_select' in lines[i])+1
    numbody=''.join(lines[start:end])
    (folder/'numbers.f90').write_text(numbers+numbody+'\nend subroutine\nend module\n')
    return {'physics_get_tend_work':dict(file=str(path.relative_to(ROOT)),lines=span,
                sha256=hashlib.sha256(body.encode()).hexdigest()),
            'number_carriers':dict(file=str(numpath.relative_to(ROOT)),lines=[start+prep_span[0],end+prep_span[0]-1],
                sha256=hashlib.sha256(numbody.encode()).hexdigest())}


if __name__ == '__main__':
    import sys
    build_reference(sys.argv[1])
