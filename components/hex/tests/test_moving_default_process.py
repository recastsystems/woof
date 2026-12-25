"""A move made on the card, in the process of a default forecast, has the processor's words.

THE BREAKAGE THIS PREVENTS (0.7.15's candidate): a plain moving run stopped at its first move ("positive cumulative
reversal exceeds FP64 arithmetic allowance").  A default forecast turns the engine's binary32 pass on for its whole
process, a move is made in that process, and the pass rewrote the move's binary64 kernels without a word.  The move's own
card tests name strict numerics, where the pass is off, so they never saw it."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import woof.hex
from woof.hex.moving_remap import ConservativeMap
from woof.hex.moving_vertical import HeightConservativeMap


def columns(rng, cells, levels, donors, *, aligned, deepest=400.):
    """A map of ``cells`` columns with ``donors`` overlaps each over rough ground, thin layers under thick ones.

    The ground's share of an interface falls off with height, as a model's levels flatten, and high up a target interface
    lies a hair (1e-17 to 1e-7 of its height) under a source interface.  Where that is a cloud's top the profile's
    density has gone to zero, the cumulative mass is flat, and rounding decides which of the two heights holds more.
    """
    area = np.zeros((cells, cells))
    for shift in range(donors):
        area += np.diag(np.full(cells, 1.+shift))[np.roll(np.arange(cells), shift)]
    area /= area.sum(axis=0)                                   # each source cell gives all of its unit area
    layers = np.sort(rng.uniform(8., deepest, levels))
    height = np.r_[0., np.cumsum(layers)]
    relief = min(900., .08*height[-1])

    def ground():
        zeta = (height/height[-1])[:, None]
        return height[:, None] + (1.-zeta)*np.exp(-(zeta/.12)**2)*rng.uniform(0., relief, cells)

    target = ground()
    target[1:-1] -= height[1:-1, None]*10.**rng.uniform(-17., -7., (levels-1, cells))
    horizontal = ConservativeMap(csr_matrix(area), np.ones(cells), np.asarray(area.sum(axis=1)).reshape(-1), {})
    return HeightConservativeMap(horizontal, ground(), target, layers, layers,
                                 endpoint_alignment=aligned, backend='cpu')


def products(rng, levels, cells):
    """Air, and three clouds in clear air: a deck whose top layer is thin, one full layer anywhere, and layers at random
    over 200 orders of magnitude."""
    air = np.exp(-np.arange(levels)/12.)[:, None]*rng.uniform(.9, 1.1, (levels, cells))
    deck, base = np.zeros((levels, cells)), rng.integers(levels//2, levels-2)
    deck[base] = rng.uniform(1e-5, 1e-3, cells)
    deck[base+1] = deck[base]*rng.uniform(.02, .25, cells)     # the limited profile is empty at this layer's top
    single = np.zeros((levels, cells))
    single[rng.integers(0, levels, cells), np.arange(cells)] = 1e-3
    wide = np.where(rng.random((levels, cells)) < .5, 10.**rng.uniform(-200., 0., (levels, cells)), 0.)
    return dict(air=air, deck=deck, single=single, wide=wide)


#: A default forecast's process: its door's switches, its numerics, then a move's remap on the card and on the processor.
DEFAULT_PROCESS = r'''
import sys
import numpy as np
from woof.hex import numerics, turbo_controls
assert turbo_controls.apply_fast_default(None) and not numerics.is_strict()
turbo_controls.apply_fwd_speed_engine_words()
import woof, cupy
from woof import fp32
assert fp32.active()
sys.path.insert(0, sys.argv[1])
from test_moving_default_process import columns, products
rng = np.random.default_rng(2026)
for aligned in (False, True):
    remap = columns(rng, 900, 55, 5, aligned=aligned)
    fields = products(rng, 55, 900)
    def both(call):
        out = []
        for backend in ('cpu', 'cuda'):
            remap.backend = backend
            if not aligned:
                remap.extend_below_ground(np.full((55, 900), 300.), np.ones((55, 900)))
            out.append(call())
        return out
    for name, value in fields.items():
        host, card = both(lambda: remap.mass_intensive_receipted(value, density=fields['air']))
        assert host[0].tobytes() == card[0].tobytes() and host[1:] == card[1:], name
    wind = rng.normal(size=(55, 2, 900))
    host, card = both(lambda: remap.layer_intensive(wind))
    assert host.tobytes() == card.tobytes()
    heave = rng.normal(size=(56, 900))
    host, card = both(lambda: remap.interface_intensive(heave))
    assert host.tobytes() == card.tobytes()
# The switches are the forecast's own: a kernel the engine names as measured in both widths takes its binary32 form here.
from woof.fp32_named import MEASURED
text = 'extern "C" __global__ void %s(double *x) { x[0] = x[0]*3.; }' % min(MEASURED)
assert fp32.source_for(text) != text
print('the card has the processor\'s words')
'''


@pytest.mark.skipif(os.environ.get('HEX_TEST_CUDA') != '1', reason='requires an owned CUDA card')
def test_a_move_on_the_card_has_the_processors_words_in_a_default_forecasts_process():
    """On the old code this stops with the message a plain moving run stopped with."""
    pytest.importorskip('woof.fp32')
    environment = {name: value for name, value in os.environ.items()
                   if not name.startswith(('GPUWM_', 'PYTEST_')) or name == 'GPUWM_HEX_KERNEL_CACHE'}
    environment['PYTHONPATH'] = str(Path(woof.hex.__file__).parent.parent.parent)
    done = subprocess.run([sys.executable, '-c', DEFAULT_PROCESS, str(Path(__file__).parent)], env=environment,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    assert "the card has the processor's words" in done.stdout
