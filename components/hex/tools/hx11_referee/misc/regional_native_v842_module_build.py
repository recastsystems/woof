"""Copy the entire pinned boundary module unchanged into a strict oracle.

Compile with make on any host with gfortran; the strict flags are written into the Makefile.
Framework stubs supply pool associations, prescribed clock ticks and stream
admission copies. MPAS performs all boundary numerical operations itself.
"""
from pathlib import Path
import hashlib
import os
import json
import shutil
import sys


def prepare(source_root, out):
    out.mkdir(parents=True, exist_ok=True)
    source=source_root/'src/core_atmosphere/dynamics/mpas_atm_boundaries.F'
    target=out/source.name
    if target.exists():
        assert target.read_bytes()==source.read_bytes(), 'pinned module changed'
    else:
        shutil.copy2(source,target)
    here=Path(os.environ["HEX_TREE_TESTS"])  # the harness of the tree under test
    for name in ('regional_native_v842_framework.f90','regional_native_v842_module.f90'):
        shutil.copy2(here/name,out/name)
    flags='-O3 -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations -ffree-line-length-none -fcheck=bounds -cpp -ffree-form'
    (out/'Makefile').write_text('FC = gfortran\nFFLAGS = '+flags+'\nall: oracle\noracle: regional_native_v842_framework.f90 mpas_atm_boundaries.F regional_native_v842_module.f90\n\t$(FC) $(FFLAGS) $^ -o $@\n')
    (out/'source-pins.json').write_text(json.dumps({'file':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'whole_module':True},indent=2)+'\n')


if __name__=='__main__':
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))
