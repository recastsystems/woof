"""Whole pinned fork second-ring routine; C interface and pool stubs only."""
import hashlib
import json
import os
from pathlib import Path
import re
from native_source import read_pinned_source

root = Path(os.environ['RRFS_NATIVE_WORK']).resolve()
ref = Path(os.environ["RRFS_MPAS_SOURCE"]).resolve()
path = ref/'src/core_atmosphere/mpas_atm_core.F'
source = read_pinned_source(ref, path)
routine = re.search(r'   subroutine atm_compute_cellsOnCellsOnCell\(.*?end subroutine atm_compute_cellsOnCellsOnCell', source, re.S|re.I)[0]
routine = routine.replace('subroutine atm_compute_cellsOnCellsOnCell(mesh, configs)',
    'subroutine atm_compute_cellsOnCellsOnCell(nCells,nCellsSolve,maxEdges,maxEdges2,nEdgesOnCell,nCellsOnCellsOnCell,cellsOnCell,cellsOnCellsOnCell,xCell,yCell,zCell) bind(C,name="atm_compute_cellsOnCellsOnCell")')
routine = re.sub(r'      type \(mpas_pool_type\).*\n', '', routine)
routine = routine.replace('integer, pointer :: nCells, nCellsSolve, maxEdges, maxEdges2', 'integer :: nCells, nCellsSolve, maxEdges, maxEdges2')
routine = routine.replace('integer, dimension(:), pointer :: nEdgesOnCell, nCellsOnCellsOnCell', 'integer :: nEdgesOnCell(nCells),nCellsOnCellsOnCell(nCells)')
routine = routine.replace('integer, dimension(:,:), pointer :: cellsOnCell, cellsOnCellsOnCell', 'integer :: cellsOnCell(maxEdges,nCells),cellsOnCellsOnCell(maxEdges2,nCells)')
routine = routine.replace('real (kind=RKIND), dimension(:), pointer :: xCell, yCell, zCell', 'real(kind=RKIND) :: xCell(nCells),yCell(nCells),zCell(nCells)')
routine = re.sub(r'      call mpas_pool_get_.*\n', '', routine)
out = root/'scratch/connectivity-oracle'; out.mkdir(parents=True, exist_ok=True)
stub = '''
subroutine mpas_log_write(message,messageType,intArgs,realArgs)
character(*)::message
integer,optional::messageType,intArgs(:)
real(kind=RKIND),optional::realArgs(:)
if(present(messageType))then
 if(messageType==MPAS_LOG_CRIT)error stop 'native connectivity critical error'
endif
end subroutine
'''
(out/'oracle.f90').write_text('module connectivity_oracle\nuse iso_c_binding\nimplicit none\ninteger,parameter::RKIND=c_float,MPAS_LOG_ERR=1,MPAS_LOG_CRIT=2\ncontains\n'+stub+routine+'\nend module\n')
(out/'Makefile').write_text('all:\n\tgfortran -cpp -O3 -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations -ffree-line-length-none -fconvert=big-endian -ffree-form -fPIC -shared oracle.f90 -o oracle.so\n')
(root/'receipts').mkdir(exist_ok=True)
(root/'receipts/connectivity-oracle-source.json').write_text(json.dumps(dict(native_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),arithmetic_changes=[],interface_changes=['pool lookups replaced by explicit native arrays/dimensions','C ABI added','logging stub retains critical termination']),indent=2)+'\n')
