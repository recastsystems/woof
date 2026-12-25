"""Precipitation-rate and reflectivity maxima of the output window, formed after every microphysics scheme.

THE BREAKAGE THIS FIXES: NOAA's fork lists ``prate_max`` in its default diagnostics stream and forms it only under
``calc_prate_max``, whose default is false, so every RRFS diagnostics file held a precipitation-rate maximum of zero.
The same zeros came from the scheme: WSM6 never formed ``refl10cm_1km_max`` and NSSL never formed
``refl10cm_compref_max``.  A field a stream writes must hold values, so outside exact mode the streams are the switch:
this forms each maximum an output stream writes, for whichever scheme runs, and nothing when none does.  Exact mode
keeps the fork's own switch and its statements (tempo_v303.tempo_prate, nssl_rrfs.nssl_prate).

``ave_prate_1min``, ``_5min`` and ``_10min`` are maxima of the running mean rate over that many minutes.  They hold one
row of accumulated precipitation per step of the longest window (ten minutes: 31 rows at a 20 s step), so they are
formed only when a stream writes one.  The rows start empty at the run's start and at a continuation.
"""
from types import MappingProxyType

import numpy as np

RATES = {'ave_prate_1min': 60, 'ave_prate_5min': 300, 'ave_prate_10min': 600}
#: Each maximum and the word of this step it is the maximum of.
SOURCES = {'prate_max': 'rainncv', 'refl10cm_compref_max': 'refl10cm_max', 'refl10cm_1km_max': 'refl10cm_1km',
           **dict.fromkeys(RATES, 'rainncv')}

SOURCE = r'''
extern "C" __global__ void interval_maxima(int nc, float dt, const float* step, const float* composite,
    const float* low, float* rate, float* composite_max, float* low_max) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;
    if (rate) { const float v = __fdiv_rn(step[c], dt); if (v > rate[c]) rate[c] = v; }
    if (composite_max && composite[c] > composite_max[c]) composite_max[c] = composite[c];
    if (low_max && low[c] > low_max[c]) low_max[c] = low[c];
}
// rows holds the precipitation accumulated up to each of the last steps; row now is this step's.
extern "C" __global__ void rolling_rate(int nc, const float* step, float* rows, int before, int now, int back,
    float seconds, float* peak) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;
    const float total = __fadd_rn(rows[(long long)before * nc + c], step[c]);
    if (peak) {
        const float v = __fdiv_rn(__fsub_rn(total, rows[(long long)back * nc + c]), seconds);
        if (v > peak[c]) peak[c] = v;
    } else rows[(long long)now * nc + c] = total;
}
'''


def window_steps(dt):
    """{field: (steps, seconds)} of each running mean: the whole steps nearest its minutes, at least one."""
    return {name: (steps, steps * dt) for name, seconds in RATES.items()
            for steps in (max(1, int(seconds / dt + 0.5)),)}


class IntervalMaxima:
    """The microphysics slot's last statement on a run outside exact mode."""

    def __init__(self, config, provider):
        self.provider = provider
        self.always = frozenset(('prate_max', *RATES)) if config.options.get('calc_prate_max') else frozenset()
        held = {name for row in provider.session.layout.fields if row['pool'] == 'diag_physics'
                for name in (row['name'], row['pool_name'])}
        self.formed = tuple(name for name, source in SOURCES.items() if name in held and source in held)
        self.rows, self.step = None, 0
        self._kernels = None

    def options(self, options):
        """The slot's options with the fork's own switch off: its statements would form the same maxima again."""
        return MappingProxyType({**options, 'calc_prate_max': False}) if options.get('calc_prate_max') else options

    def fields(self):
        """The maxima this run forms: those a stream writes, and the rates calc_prate_max asks for."""
        asked = getattr(self.provider.session, 'output_field_names', frozenset()) | self.always
        return tuple(name for name in self.formed if name in asked)

    def _kernel(self, name):
        if self._kernels is None:
            from .rrfs.driver_rrfs import StrictPhysicsKernelCache
            self._kernels = StrictPhysicsKernelCache()
        return self._kernels.raw_kernel(name, SOURCE, module_key=__name__)

    def update(self, dt):
        fields = self.fields()
        if not fields:
            return
        pool = lambda name: self.provider.field('diag_physics', name)
        absent = np.uint64(0)
        target = {name: pool(name) for name in fields}
        some = next(iter(target.values()))
        nc = int(some.shape[-1])
        grid = (((nc + 127) // 128,), (128,))
        rates = [name for name in RATES if name in target]
        step = pool('rainncv') if rates or 'prate_max' in target else absent
        if len(rates) < len(target):
            self._kernel('interval_maxima')(*grid, (
                np.int32(nc), np.float32(dt), step,
                pool('refl10cm_max') if 'refl10cm_compref_max' in target else absent,
                pool('refl10cm_1km') if 'refl10cm_1km_max' in target else absent,
                *(target.get(name, absent) for name in ('prate_max', 'refl10cm_compref_max', 'refl10cm_1km_max'))))
        if rates:
            windows = window_steps(float(dt))
            count = max(steps for steps, _ in windows.values()) + 1
            if self.rows is None or self.rows.shape != (count, nc):
                self.rows, self.step = self.provider.cp.zeros((count, nc), dtype=np.float32), 0
            self.step += 1
            before, now = (self.step - 1) % count, self.step % count
            kernel = self._kernel('rolling_rate')
            for name in rates:
                steps, seconds = windows[name]
                kernel(*grid, (np.int32(nc), step, self.rows, np.int32(before), np.int32(now),
                               np.int32((self.step - steps) % count), np.float32(seconds), target[name]))
            kernel(*grid, (np.int32(nc), step, self.rows, np.int32(before), np.int32(now), np.int32(0),
                           np.float32(1), absent))
