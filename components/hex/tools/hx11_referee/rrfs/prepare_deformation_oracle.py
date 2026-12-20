from pathlib import Path
from native_source import read_pinned_source
import os
ROOT=Path(os.environ["RRFS_NATIVE_WORK"]).resolve()
REF=Path(os.environ["RRFS_MPAS_SOURCE"]).resolve()
(ROOT/"scratch").mkdir(parents=True,exist_ok=True)
(ROOT/"receipts").mkdir(parents=True,exist_ok=True)
import re,json,hashlib
ref=Path(REF/'src/core_init_atmosphere/mpas_atm_advection.F');s=read_pinned_source(REF,ref)
r=re.search(r'   subroutine atm_initialize_deformation_weights\(.*?end subroutine atm_initialize_deformation_weights',s,re.S|re.I)[0]
r=r.replace('subroutine atm_initialize_deformation_weights( mesh, nCells, on_a_sphere, sphere_radius )','subroutine atm_initialize_deformation_weights(nCells,nEdges,nVertices,maxEdges,on_a_sphere,sphere_radius,defc_a,defc_b,cell_gradient_coef_x,cell_gradient_coef_y,cellsOnEdge,edgesOnCell,cellsOnCell,verticesOnCell,nEdgesOnCell,xCell,yCell,zCell,xVertex,yVertex,zVertex) bind(C)')
r=re.sub(r'      type \(mpas_pool_type\).*\n','',r)
r=r.replace('integer, intent(in) :: nCells','integer,intent(in) :: nCells,nEdges,nVertices,maxEdges')
r=r.replace('real (kind=RKIND), dimension(:,:), pointer :: defc_a, defc_b','real(kind=RKIND) :: defc_a(maxEdges,nCells),defc_b(maxEdges,nCells)')
r=r.replace('real (kind=RKIND), dimension(:,:), pointer :: cell_gradient_coef_x, cell_gradient_coef_y','real(kind=RKIND) :: cell_gradient_coef_x(maxEdges,nCells),cell_gradient_coef_y(maxEdges,nCells)')
r=r.replace('integer, dimension(:,:), pointer :: cellsOnEdge, edgesOnCell, cellsOnCell, verticesOnCell','integer :: cellsOnEdge(2,nEdges),edgesOnCell(maxEdges,nCells),cellsOnCell(maxEdges,nCells),verticesOnCell(maxEdges,nCells)')
r=r.replace('integer, dimension(:), pointer :: nEdgesOnCell','integer :: nEdgesOnCell(nCells)')
r=r.replace('real (kind=RKIND), dimension(:), pointer :: xCell, yCell, zCell','real(kind=RKIND) :: xCell(nCells),yCell(nCells),zCell(nCells)')
r=r.replace('real (kind=RKIND), dimension(:), pointer :: xVertex, yVertex, zVertex','real(kind=RKIND) :: xVertex(nVertices),yVertex(nVertices),zVertex(nVertices)')
r=re.sub(r'      call mpas_pool_get_.*\n','',r)
extras=[]
for name in ('sphere_angle','arc_length'):
 extras.append(re.search(r'   real \(kind=RKIND\) function '+name+r'\(.*?end function '+name,s,re.S|re.I)[0])
out=Path(ROOT/'scratch/deformation-oracle');out.mkdir(exist_ok=True)
(out/'oracle.f90').write_text('module deformation_oracle\nuse iso_c_binding\nimplicit none\ninteger,parameter::RKIND=c_float\ncontains\n'+'\n'.join(extras)+'\n'+r+'\nend module\n')
(out/'Makefile').write_text('all:\n\tgfortran -O3 -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations -ffree-line-length-none -fconvert=big-endian -ffree-form -fPIC -shared oracle.f90 -o oracle.so\n')
Path(ROOT/'receipts/deformation-oracle-source.json').write_text(json.dumps(dict(native_source_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),arithmetic_changes=[],interface_changes=['pool lookups replaced with explicit native arrays and dimensions','C ABI binding added']),indent=2)+'\n')
