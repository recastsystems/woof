from math import prod

import numpy as np

from woof.hex.cuda_les_v842 import ResidentLesV842, _allocate_frame_arrays
from woof.hex.mixing_v842_les import ROUTINES, _extent, les_boundary_arguments


def frame_dimensions():
    return dict(ncells=13, nedges=44, nvertices=31, nvertlevels=8, maxedges=10,
                vertexdegree=3, num_scalars=9, num_scalars_dummy=9, cellend=13)


def test_resident_les_frame_shares_disjoint_storage():
    frame = frame_dimensions()
    schema = les_boundary_arguments()
    _allocate_frame_arrays(np, frame, schema)

    old_words = 0
    old_aliases = {'bv_freq2', 'ureconstructzonal', 'ureconstructmeridional'}
    for name, field in schema.items():
        if field['dims']:
            dimensions = [str(frame['ncells'] + 1) if d == ':' else d for d in field['dims']]
            shape = tuple(_extent(d, frame) for d in dimensions)
            assert frame[name].shape == shape
            assert frame[name].flags.f_contiguous
            if name not in old_aliases:
                old_words += prod(shape)
        elif field['type'] == 'float' and field['intent'] != 'in':
            old_words += 1

    owned = {id(array): array for array in frame.values() if isinstance(array, np.ndarray)}
    removed = frame['nvertlevels'] * 3 * (frame['ncells'] + 1)
    assert sum(array.size for array in owned.values()) == old_words - removed
    assert frame['delsq_u'] is not frame['v']
    assert frame['delsq_divergence'] is frame['qtot']
    assert frame['delsq_w'] is frame['delsq_theta'] is frame['exner']


def test_momentum_dissipation_restores_laplacian_padding():
    les = ResidentLesV842.__new__(ResidentLesV842)
    les.frame = frame_dimensions()
    _allocate_frame_arrays(np, les.frame, les_boundary_arguments())
    routines = ('calculate_n2', 'les_models', 'u_dissipation_3d')
    for routine in routines:
        for argument in ROUTINES[routine]['args']:
            les.frame.setdefault(argument, 0)
    les.initialized = set(les.frame)
    les.counts = dict.fromkeys(routines, 0)

    inputs = ('v', 'qtot', 'exner')
    for name in inputs:
        les.frame[name].fill(-7)

    def observe(routine, **arguments):
        if routine in ('calculate_n2', 'les_models'):
            for name in set(inputs) & arguments.keys():
                assert np.all(arguments[name] == -7)
        else:
            # Surface drag still reads the original tangential wind.
            assert np.all(arguments['v'] == -7)
            for name in ('delsq_u', 'delsq_divergence'):
                assert np.all(arguments[name][..., -1].view(np.uint32) == 0)
            assert np.all(les.frame['delsq_w'][..., -1].view(np.uint32) == 0)

    les.call = observe
    for routine in routines:
        les.dispatch(routine)
    assert les.counts == dict.fromkeys(routines, 1)
