"""Build a direct-source regional oracle (HX11 kit copy of the developers' builder; strict GNU flags).

The seven routines are copied unchanged from pinned MPAS-A v8.4.2. Pool
stubs only associate arrays; they contain no numerical implementations.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import sys

ROUTINES = {
    'mpas_atm_boundaries.F': ['mpas_atm_setup_bdy_masks'],
    'mpas_atm_time_integration.F': [
        'atm_zero_gradient_w_bdy_work',
        'atm_bdy_adjust_dynamics_speczone_tend',
        'atm_bdy_adjust_dynamics_relaxzone_tend',
        'atm_bdy_reset_speczone_values',
        'atm_bdy_adjust_scalars_work', 'atm_bdy_set_scalars_work'],
}


def prepare(source_root: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    slices = []
    pins = []
    for file, names in ROUTINES.items():
        path = source_root / 'src/core_atmosphere/dynamics' / file
        source = path.read_text()
        for name in names:
            match = re.search(rf'^\s*subroutine {name}\(.*?^\s*end subroutine {name}\b[^\n]*', source, re.M | re.S | re.I)
            assert match, name
            routine = match.group()
            slices.append(routine)
            pins.append({'file': file, 'routine': name,
                         'first_line': source[:match.start()].count('\n') + 1,
                         'last_line': source[:match.end()].count('\n') + 1,
                         'sha256': hashlib.sha256(routine.encode()).hexdigest()})
    fields = {}
    for routine in slices:
        types = {}
        for line in routine.splitlines():
            match = re.search(r'^\s*(integer|real\s*\(kind=RKIND\))\s*,\s*dimension\(([^)]*)\).*?pointer\s*::\s*(.*)', line, re.I)
            if match:
                kind = 'integer' if match[1].lower() == 'integer' else 'real(RKIND)'
                rank = len(match[2].split(','))
                for var in match[3].split(','):
                    types[var.strip().lower()] = (kind, rank)
        for name, var in re.findall(r"call mpas_pool_get_array\([^,]+,\s*'([^']+)',\s*(\w+)", routine, re.I):
            value = types[var.lower()]
            assert name not in fields or fields[name] == value
            fields[name] = value
    dimensions = ['nCells', 'vertexDegree']
    code = ['module mpas_kind_types', 'integer, parameter :: RKIND=kind(1.0)', 'end module',
            'module mpas_atm_dimensions', 'integer :: nVertLevels', 'end module',
            'module mpas_derived_types', 'use mpas_kind_types', 'type mpas_pool_type']
    for name, (kind, rank) in fields.items():
        code.append(f'{kind}, pointer :: {name}({",".join([":"]*rank)}) => null()')
    for name in dimensions:
        code.append(f'integer, pointer :: {name} => null()')
    code += ['real(RKIND), pointer :: config_relax_zone_divdamp_coef => null()', 'end type', 'end module',
             'module mpas_pool_routines', 'use mpas_derived_types', 'interface mpas_pool_get_array']
    groups = sorted(set(fields.values()))
    for index, _ in enumerate(groups):
        code.append(f'module procedure get_array_{index}')
    code += ['end interface', 'contains']
    for index, (kind, rank) in enumerate(groups):
        code += [f'subroutine get_array_{index}(pool,name,array,timelevel)',
                 'type(mpas_pool_type), intent(in) :: pool', 'character(*) :: name',
                 f'{kind}, pointer :: array({",".join([":"]*rank)})', 'integer, optional :: timelevel', 'select case(name)']
        for name, value in fields.items():
            if value == (kind, rank):
                code += [f"case('{name}')", f'array => pool%{name}']
        code += ["case default", "error stop 'unknown array'", 'end select', 'end subroutine']
    code += ['subroutine mpas_pool_get_dimension(pool,name,value)',
             'type(mpas_pool_type), intent(in) :: pool', 'character(*) :: name', 'integer, pointer :: value', 'select case(name)']
    for name in dimensions:
        code += [f"case('{name}')", f'value => pool%{name}']
    code += ["case default", "error stop 'unknown dimension'", 'end select', 'end subroutine',
             'subroutine mpas_pool_get_config(pool,name,value)', 'type(mpas_pool_type), intent(in) :: pool',
             'character(*) :: name', 'real(RKIND), pointer :: value',
             "if(name /= 'config_relax_zone_divdamp_coef') error stop 'unknown config'",
             'value => pool%config_relax_zone_divdamp_coef', 'end subroutine', 'end module',
             'module direct_regional', 'use mpas_kind_types', 'use mpas_derived_types', 'use mpas_pool_routines',
             'integer, parameter :: nRelaxZone=5', 'contains'] + slices + ['end module']
    (out/'oracle.f90').write_text('\n'.join(code)+'\n')
    from regional_native_v842_lbc import append_slices
    append_slices(source_root, out, pins)
    fixture = Path(os.environ["HEX_TREE_TESTS"]) / 'regional_native_v842_fixture.f90'  # harness of the tree under test
    (out/'fixture.f90').write_text(fixture.read_text())
    (out/'Makefile').write_text('FC = gfortran\nFFLAGS = -O3 -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations -ffree-line-length-none -fcheck=bounds\nall: oracle\noracle: oracle.f90 fixture.f90\n\t$(FC) $(FFLAGS) oracle.f90 fixture.f90 -o oracle\n')
    (out/'source-pins.json').write_text(json.dumps(pins, indent=2)+'\n')


if __name__ == '__main__':
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
