"""The RRFS fork's own alarm clock and core diagnostics reset, as libraries, for tests/test_mpasphys_alarm_rrfs.py.

usage: RRFS_MPAS_REF=TREE python alarm_rrfs.py FOLDER     (tools/hx11_referee/build_rrfs.sh runs it)
"""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
from numeric_v842 import MAKE,routine
from numeric_rrfs import ROOT,PIN,STRICT


def build_reference(folder, *, build=True):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    source=ast.parse(Path(__file__).with_name('numeric_v842.py').read_text())
    fun=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='build_auxiliary')
    constants=[ast.literal_eval(n.value) for n in fun.body if isinstance(n,(ast.Assign,ast.AugAssign)) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str)]
    clock=next(x for x in constants if x.startswith('module clock_authority'))
    clock_wrapper=next(x for x in constants if 'subroutine schedule(' in x)
    path=ROOT/'src/framework/mpas_timekeeping.F';full=path.read_text();slices={}
    for name,start,end in [('ringing','logical function mpas_in_ringing_envelope(','end function mpas_in_ringing_envelope'),('reset','subroutine mpas_reset_clock_alarm(','end subroutine mpas_reset_clock_alarm')]:
     lines=full.splitlines(keepends=True);i=next(i for i,x in enumerate(lines) if x.strip().lower().startswith(start));j=next(j for j in range(i+1,len(lines)) if lines[j].strip().lower()==end)
     body=''.join(lines[i:j+1]);clock+=body
     slices[name]=dict(file=str(path.relative_to(ROOT)),lines=[i+1,j+1],sha256=hashlib.sha256(body.encode()).hexdigest())
    clock+=clock_wrapper;(folder/'clock.f90').write_text(clock)
    path=ROOT/'src/core_atmosphere/mpas_atm_core.F';body,span=routine(path.read_text(),'atm_reset_diagnostics')
    slices['atm_reset_diagnostics']=dict(file=str(path.relative_to(ROOT)),lines=span,sha256=hashlib.sha256(body.encode()).hexdigest())
    scaffold='''module reset_authority
     use iso_c_binding
     implicit none
     integer,parameter:: RKIND=c_float
     type mpas_pool_type
     integer :: flags
     real(c_float),pointer :: fields(:,:)
     end type
     contains
     subroutine mpas_pool_get_array(pool,name,array)
     type(mpas_pool_type),intent(in):: pool
     character(*),intent(in):: name
     real(c_float),pointer:: array(:)
     integer:: k
     select case(name)
     case('refl10cm_1km_max');k=1
     case('max_hail_diameter_sfc_acc');k=2
     case('max_hail_diameter_column_acc');k=3
     case default;error stop 'unknown reset field'
     end select
     nullify(array)
     if(btest(pool%flags,k-1)) array=>pool%fields(:,k)
     end subroutine
    '''+body+'''
     subroutine reset_fields(n,flags,fields) bind(c)
     integer(c_int),value:: n,flags
     real(c_float),target,intent(inout):: fields(n,3)
     type(mpas_pool_type),target:: pool
     type(mpas_pool_type),pointer:: handle
     pool%flags=flags
     pool%fields=>fields
     handle=>pool
     call atm_reset_diagnostics(handle)
     end subroutine
    end module
    '''
    (folder/'reset.F90').write_text(scaffold)
    (folder/'Makefile').write_text('FC=gfortran\nFFLAGS='+STRICT+' -ffree-line-length-none -ffree-form -fconvert=big-endian -fPIC\nall: libclock.so libreset.so\nlibclock.so: clock.f90\n\t$(FC) $(FFLAGS) -shared $< -o $@\nlibreset.so: reset.F90\n\t$(FC) $(FFLAGS) -DDO_PHYSICS -shared $< -o $@\n')
    (folder/'reference.json').write_text(json.dumps(dict(source_pin=PIN,slices=slices,flags=STRICT,scope='native clock and complete core diagnostics reset; framework stubs, no forecast'),indent=2)+'\n')
    if build:
        result=subprocess.run([*MAKE],cwd=folder,text=True,capture_output=True)
        (folder/'build.log').write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    return folder


if __name__ == '__main__':
    import sys
    build_reference(sys.argv[1])
