from pathlib import Path
from native_source import read_pinned_source
import os
ROOT=Path(os.environ["RRFS_NATIVE_WORK"]).resolve()
REF=Path(os.environ["RRFS_MPAS_SOURCE"]).resolve()
(ROOT/"scratch").mkdir(parents=True,exist_ok=True)
(ROOT/"receipts").mkdir(parents=True,exist_ok=True)
import re,json,hashlib
ref=Path(REF/'src/core_atmosphere/dynamics/mpas_atm_time_integration.F');s=read_pinned_source(REF,ref)
r=re.search(r'   subroutine atm_compute_dyn_tend_work\(.*?end subroutine atm_compute_dyn_tend_work',s,re.S|re.I)[0]
a=r.index(')');r=r[:a+1]+' bind(C)'+r[a+1:]
r=r.replace('config_mix_full, config_horiz_mixing, config_del4u_div_factor','config_mix_full, mixing_option, config_del4u_div_factor',1)
r=r.replace('character (len=StrKIND) :: config_horiz_mixing','character(len=StrKIND)::config_horiz_mixing\n      integer::mixing_option')
pos=r.index('      local',r.index('      flux3')) if '      local' in r[r.index('      flux3'):] else r.index("      MPAS_ACC_TIMER_START",r.index('      flux3'))
r=r[:pos]+'''      select case(mixing_option)
      case(0);config_horiz_mixing='off'
      case(1);config_horiz_mixing='2d_fixed'
      case(2);config_horiz_mixing='2d_smagorinsky'
      end select
'''+r[pos:]
r='\n'.join(line for line in r.splitlines() if not re.match(r'\s*MPAS_ACC_TIMER_',line))
constsrc=Path(REF/'src/framework/mpas_constants.F').read_text()
consts=[]
for name in ('gravity','rgas','cp','cv','rv','rvord','seconds_per_day','r_earth'):
 m=re.search(r'^[^!\n]*parameter\s*::\s*'+name+r'\s*=.*$',constsrc,re.M|re.I)
 if m and name!='r_earth':consts.append(m[0])
header='''module mpas_atm_dimensions
integer::nVertLevels,maxEdges,maxEdges2,num_scalars
end module
module dynamics_oracle
use iso_c_binding
implicit none
integer,parameter::RKIND=c_float,StrKIND=64
real(kind=RKIND),parameter :: prandtl=1.0,seconds_per_day=86400.0
real(kind=RKIND),allocatable :: qtot(:,:),delsq_theta(:,:),delsq_w(:,:),delsq_divergence(:,:),delsq_u(:,:),delsq_vorticity(:,:),dpdz(:,:)
real(kind=RKIND),allocatable :: tend_ru_physics(:,:),tend_rtheta_physics(:,:),tend_rho_physics(:,:)
'''+ '\n'.join(consts)+'''
contains
subroutine set_dimensions(nl,ns,me,nc,ne,nv) bind(C)
use mpas_atm_dimensions
integer(c_int),value::nl,ns,me,nc,ne,nv
nVertLevels=nl;num_scalars=ns;maxEdges=me;maxEdges2=2*me
allocate(qtot(nl,nc+1),delsq_theta(nl,nc+1),delsq_w(nl+1,nc+1),delsq_divergence(nl,nc+1),delsq_u(nl,ne+1),delsq_vorticity(nl,nv+1),dpdz(nl,nc+1))
allocate(tend_ru_physics(nl,ne+1),tend_rtheta_physics(nl,nc+1),tend_rho_physics(nl,nc+1))
qtot=0;delsq_theta=0;delsq_w=0;delsq_divergence=0;delsq_u=0;delsq_vorticity=0;dpdz=0
tend_ru_physics=0;tend_rtheta_physics=0;tend_rho_physics=0
end subroutine
'''
out=Path(ROOT/'scratch/dynamics-oracle');out.mkdir(exist_ok=True)
(out/'oracle.f90').write_text(header+r+'\nend module\n')
(out/'Makefile').write_text('all:\n\tgfortran -O3 -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations -ffree-line-length-none -fconvert=big-endian -ffree-form -fPIC -cpp -DDO_PHYSICS -shared oracle.f90 -o oracle.so\n')
Path(ROOT/'receipts/dynamics-oracle-source.json').write_text(json.dumps(dict(native_source_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),arithmetic_changes=[],interface_changes=['module work arrays allocated by explicit C ABI dimension setter','character selector replaced with integer mapping before arithmetic','timing macros removed','C ABI binding added']),indent=2)+'\n')
