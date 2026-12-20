from pathlib import Path
from native_source import read_pinned_source
import os
ROOT=Path(os.environ["RRFS_NATIVE_WORK"]).resolve()
REF=Path(os.environ["RRFS_MPAS_SOURCE"]).resolve()
(ROOT/"scratch").mkdir(parents=True,exist_ok=True)
(ROOT/"receipts").mkdir(parents=True,exist_ok=True)
import re,json,hashlib
ref=Path(REF/'src/core_atmosphere/mpas_atm_core.F')
s=read_pinned_source(REF,ref);r=re.search(r'   subroutine atm_compute_damping_coefs\(.*?end subroutine atm_compute_damping_coefs',s,re.S)[0]
r=r.replace('subroutine atm_compute_damping_coefs(mesh, configs)','subroutine atm_compute_damping_coefs(nCells,nVertLevels,zgrid,meshDensity,config_zd,config_xnutr,dss) bind(C)')
r=re.sub(r'      type \(mpas_pool_type\).*\n','',r)
r=r.replace('integer, pointer :: nCells, nVertLevels','integer, intent(in) :: nCells,nVertLevels').replace('real (kind=RKIND), pointer :: config_xnutr, config_zd','real (kind=RKIND),intent(in) :: config_xnutr,config_zd').replace('real (kind=RKIND), dimension(:,:), pointer :: dss, zgrid','real(kind=RKIND),intent(in) :: zgrid(nVertLevels+1,nCells)\n      real(kind=RKIND),intent(out) :: dss(nVertLevels,nCells)').replace('real (kind=RKIND), dimension(:), pointer :: meshDensity','real(kind=RKIND),intent(in) :: meshDensity(nCells)')
r=re.sub(r'      call mpas_pool_get_.*\n','',r)
out=Path(ROOT/'scratch/damping-oracle');out.mkdir(exist_ok=True)
(out/'oracle.f90').write_text('module damping_oracle\nuse iso_c_binding\nimplicit none\ninteger,parameter :: RKIND=c_float\ncontains\n'+r+'\nend module\n')
(out/'Makefile').write_text('all:\n\tgfortran -O3 -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations -ffree-line-length-none -fconvert=big-endian -ffree-form -fPIC -shared oracle.f90 -o oracle.so\n')
Path(ROOT/'receipts/damping-oracle-source.json').write_text(json.dumps(dict(native_source_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),arithmetic_changes=[],interface_changes=['pool lookup replaced with explicit native arrays and dimensions','C ABI binding added']),indent=2)+'\n')
