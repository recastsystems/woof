from pathlib import Path
from native_source import read_pinned_source
import os
ROOT=Path(os.environ["RRFS_NATIVE_WORK"]).resolve()
REF=Path(os.environ["RRFS_MPAS_SOURCE"]).resolve()
(ROOT/"scratch").mkdir(parents=True,exist_ok=True)
(ROOT/"receipts").mkdir(parents=True,exist_ok=True)
import re,hashlib,json
src=Path(REF/'src/core_atmosphere/dynamics/mpas_atm_time_integration.F')
s=read_pinned_source(REF,src)
def extract(name):
    start=re.search(r'^\s*subroutine '+name+r'\(',s,re.M).start()
    end=re.search(r'^\s*end subroutine '+name+r'\b[^\n]*',s[start:],re.M).end()+start
    routine=s[start:end]
    # Timing macros and OpenACC do not affect the CPU source. Commented directives retained.
    routine='\n'.join(x for x in routine.splitlines() if 'MPAS_ACC_TIMER_' not in x)
    # Global qtot is carried explicitly across the standalone interface.
    if name=='atm_compute_vert_imp_coefs_work':
        routine=routine.replace('cellSolveStart, cellSolveEnd, edgeSolveStart, edgeSolveEnd)', 'cellSolveStart, cellSolveEnd, edgeSolveStart, edgeSolveEnd, qtot)')
        routine=routine.replace('      integer :: iCell, k, iq', '      real(kind=RKIND) :: qtot(nVertLevels,nCells+1)\n      integer :: iCell, k, iq')
    # C ABI changes interface only; all loop bodies remain native.
    idx=routine.index(')\n\n')+1
    routine=routine[:idx]+f' bind(C, name="{name}")'+routine[idx:]
    return routine
prefix='''module mpas_atm_dimensions
  integer :: nVertLevels, num_scalars, maxEdges
end module
module rrfs_acoustic_oracle
  use iso_c_binding
  implicit none
  integer, parameter :: RKIND=c_float
  real(kind=RKIND), parameter :: rgas=287.0, cp=1004.5, gravity=9.80616
contains
  subroutine set_dimensions(nl,ns,me) bind(C,name="set_dimensions")
    use mpas_atm_dimensions
    integer(c_int),value :: nl,ns,me
    nVertLevels=nl; num_scalars=ns; maxEdges=me
  end subroutine
'''
body=prefix+'\n'.join(extract(n) for n in ['atm_compute_vert_imp_coefs_work','atm_advance_acoustic_step_work'])+'\nend module\n'
p=Path(ROOT/'scratch/acoustic-oracle');p.mkdir(exist_ok=True)
(p/'oracle.f90').write_text(body)
(p/'Makefile').write_text('FC = gfortran\nFFLAGS = -O3 -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations -ffree-line-length-none -fconvert=big-endian -ffree-form -fPIC\nall: oracle.so\noracle.so: oracle.f90\n\t$(FC) $(FFLAGS) -shared $< -o $@\n')
Path(ROOT/'receipts/acoustic-oracle-source.json').write_text(json.dumps({'source':str(src),'source_sha256':hashlib.sha256(s.encode()).hexdigest(),'extracted_sha256':hashlib.sha256(body.encode()).hexdigest(),'interface_changes':['C binding on both native work routines','qtot module global carried as dummy argument','module dimension setter'],'arithmetic_changes':[]},indent=2)+'\n')
