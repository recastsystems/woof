from pathlib import Path
from native_source import read_pinned_source
import os
ROOT=Path(os.environ["RRFS_NATIVE_WORK"]).resolve()
REF=Path(os.environ["RRFS_MPAS_SOURCE"]).resolve()
(ROOT/"scratch").mkdir(parents=True,exist_ok=True)
(ROOT/"receipts").mkdir(parents=True,exist_ok=True)
import re,json,hashlib
src=Path(REF/'src/core_atmosphere/dynamics/mpas_atm_time_integration.F')
s=read_pinned_source(REF,src)
def extract(name):
 a=re.search(r'^\s*subroutine '+name+r'\(',s,re.M).start();b=re.search(r'^\s*end subroutine '+name+r'\b[^\n]*',s[a:],re.M).end()+a
 return '\n'.join(x for x in s[a:b].splitlines() if 'MPAS_ACC_TIMER_' not in x)
r=extract('atm_advance_scalars_work')
shapes=dict(scalar_old='num_scalars,nVertLevels,nCells+1',scalar_new='num_scalars,nVertLevels,nCells+1',rho_zz_old='nVertLevels,nCells+1',rho_zz_new='nVertLevels,nCells+1',uhAvg='nVertLevels,nEdges+1',wwAvg='nVertLevels+1,nCells+1',dvEdge='nEdges+1',cellsOnEdge='2,nEdges+1',advCellsForEdge='15,nEdges+1',edgesOnCell='maxEdges,nCells+1',nAdvCellsForEdge='nEdges+1',nEdgesOnCell='nCells+1',adv_coefs='15,nEdges+1',adv_coefs_3rd='15,nEdges+1',edgesOnCell_sign='maxEdges,nCells+1',fnm='nVertLevels',fnp='nVertLevels',rdnw='nVertLevels',invAreaCell='nCells+1',bdyMaskCell='nCells+1',bdyMaskEdge='nEdges+1',invDcEdge='nEdges+1',meshScalingDel4='nEdges+1',meshScalingDel2='nEdges+1',kdiff='nVertLevels,nCells+1',rho_edge='nVertLevels,nEdges+1')
lines=[]
for line in r.splitlines():
 if 'dimension(:' in line.lower():
  left,right=line.split('::'); names=[v.strip() for v in right.split('!')[0].split(',')]
  for n in names: lines.append(re.sub(r'dimension\([^)]*\)',f'dimension({shapes[n]})',left,flags=re.I)+':: '+n)
 else: lines.append(line)
r='\n'.join(lines).replace('use mpas_atm_dimensions, only : nVertLevels','use mpas_atm_dimensions, only : nVertLevels, maxEdges')
pos=r.index(')\n\n')+1;r=r[:pos]+' bind(C,name="atm_advance_scalars_work")'+r[pos:]
prefix='''module mpas_atm_dimensions
 integer :: nVertLevels,maxEdges
end module
module rrfs_transport_oracle
 use iso_c_binding
 implicit none
 integer,parameter :: RKIND=c_float,StrKIND=64,nRelaxZone=5,MPAS_LOG_CRIT=1
 real(kind=RKIND),parameter :: prandtl=1.0
 logical :: config_apply_lbcs=.false.
contains
 subroutine set_dimensions(nl,ns,me) bind(C,name="set_dimensions")
 use mpas_atm_dimensions
 integer(c_int),value::nl,ns,me
 nVertLevels=nl;maxEdges=me
 end subroutine
 subroutine set_regional(option) bind(C,name="set_regional")
 integer(c_int),value::option
 config_apply_lbcs=option/=0
 end subroutine
'''
bound=extract('atm_zero_gradient_w_bdy_work')
bound=bound.replace('config_lbc_w )','option )').replace('character (len=StrKIND) :: config_lbc_w','integer(c_int) :: option\n      character (len=StrKIND) :: config_lbc_w')
pos=bound.index(')\n\n')+1;bound=bound[:pos]+' bind(C,name="atm_zero_gradient_w_bdy_work")'+bound[pos:]
bound=bound.replace('      do iCell=cellSolveStart,cellSolveEnd',"      if(option==0)then\n         config_lbc_w='zero'\n      else\n         config_lbc_w='nearest'\n      endif\n      do iCell=cellSolveStart,cellSolveEnd")
body=prefix+r+'\n'+bound+'''\n subroutine mpas_log_write(message,messageType)
 character(len=*)::message
 integer::messageType
 stop 99
 end subroutine
end module
'''
p=Path(ROOT/'scratch/transport-oracle');p.mkdir(exist_ok=True);(p/'oracle.f90').write_text(body)
(p/'Makefile').write_text('FC = gfortran\nFFLAGS = -O3 -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations -ffree-line-length-none -fconvert=big-endian -ffree-form -fPIC -cpp -DDO_PHYSICS\nall: oracle.so\noracle.so: oracle.f90\n\t$(FC) $(FFLAGS) -shared $< -o $@\n')
Path(ROOT/'receipts/transport-oracle-source.json').write_text(json.dumps(dict(source=str(src),source_sha256=hashlib.sha256(s.encode()).hexdigest(),extracted_sha256=hashlib.sha256(body.encode()).hexdigest(),interface_changes=['explicit dimensions for standalone C ABI','C binding','timing macros removed','integer w boundary selector mapped to native strings'],arithmetic_changes=[],defines=['DO_PHYSICS']),indent=2)+'\n')
