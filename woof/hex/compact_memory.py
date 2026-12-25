"""Whole-run memory rows for the bounded, single-card allocation policy.

Rows are specific to the route, suite, vertical extent and card measured.
The intercept of a whole-run fit is not a measurement of idle CUDA memory.
Other configurations retain the conservative legacy admission model.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
from .device_admission import MIB, ROUTE_RUN_MARGIN, ShapedFootprintModel, max_fitting_cells


@dataclass(frozen=True)
class CompactFootprintModel(ShapedFootprintModel):
    route: str = 'mpas'
    suite: str = 'mesoscale_reference'
    peak_knots: tuple[tuple[int, int], ...] = ()
    run_margin_fraction: float | None = None
    failed_at_upper_knot: bool = False

    def predict_bytes(self, cells: int) -> float:
        if cells <= 0:
            raise ValueError('cells must be positive')
        points = self.peak_knots
        if len(points) == 1:
            peak = points[0][1] * cells / points[0][0]
        else:
            index = next((i for i in range(1, len(points)) if cells <= points[i][0]), len(points)-1)
            (x0, y0), (x1, y1) = points[index-1:index+1]
            peak = y0 + (y1-y0)*(cells-x0)/(x1-x0)
        return max(self.core_bytes, peak) + self.rollback_bytes_per_cell*cells

    def max_cells(self, free_bytes: int, margin_bytes: int | None = None) -> int:
        # A nearly flat last segment is not evidence for larger meshes.
        if self.run_margin_fraction is not None:
            return max_fitting_cells(lambda cells: self.required_bytes(cells, margin_bytes), free_bytes,
                                     self.peak_knots[-1][0], lower=self.peak_knots[0][0])
        return min(self.peak_knots[-1][0], super().max_cells(free_bytes, margin_bytes))

    def tiled_bytes(self, cells: int) -> int:
        return 0  # The measured whole-run peaks already include every tile.

    def tiled_breakdown(self, cells: int) -> dict[str, int]:
        return {'included_in_whole_run_peak': 0}

    def margin_terms(self):
        sampling_ms = 100 if self.run_margin_fraction is None else 500
        return {'sampling_and_placement': {
            'bytes': 256*MIB,
            'absorbs': f'{sampling_ms} ms sampling, allocator placement and whole-device versus process convention',
            'scales_with': 'nothing',
            'measured': 'reserve in addition to the sampled whole-device peak; not another peak measurement'}}

    def required_with_run_margin(self, cells, headroom_bytes=None, run_margin=None):
        if self.run_margin_fraction is None:
            return super().required_bytes(cells, headroom_bytes)
        fraction = self.run_margin_fraction if run_margin is None else float(run_margin)
        if not 0 <= fraction < 1:
            raise ValueError(f'a memory margin must be a fraction from 0 to under 1, got {fraction!r}')
        peak = self.predict_bytes(cells)
        margin = max(self.margin_bytes(), math.ceil(peak * fraction))
        return math.ceil(peak) + margin + (0 if headroom_bytes is None else int(headroom_bytes))

    def required_bytes(self, cells, margin_bytes=None):
        return self.required_with_run_margin(cells, margin_bytes)

    def as_dict(self):
        row = super().as_dict()
        scope = ('interpolation between observations with an upper out-of-memory floor'
                 if self.failed_at_upper_knot else 'interpolation within measured column range only')
        row.update(shape='piecewise upper envelope of whole-run peaks by route and suite', route=self.route,
            suite=self.suite, peak_knots=[list(p) for p in self.peak_knots],
            tiled_workspace_knee_cells={},
            intercept_note='fit intercept, not measured fixed overhead',
            scope=f'one card, {self.levels} levels, compact defaults; {scope}')
        if self.run_margin_fraction is not None:
            row['run_margin_fraction'] = self.run_margin_fraction
        return row


@dataclass(frozen=True)
class SuppliedRunFootprintModel(CompactFootprintModel):
    """User's affine whole-run peak for the native MPAS single-card route."""

    run_margin_fraction: float = ROUTE_RUN_MARGIN

    def predict_bytes(self, cells):
        if cells <= 0:
            raise ValueError('cells must be positive')
        return self.core_bytes + self.effective_bytes_per_cell * cells

    def margin_terms(self):
        return {}

    def max_cells(self, free_bytes, margin_bytes=None):
        return max_fitting_cells(lambda cells: self.required_bytes(cells, margin_bytes), free_bytes,
                                 max(0, math.ceil(free_bytes / self.effective_bytes_per_cell)))

    def as_dict(self):
        row = super().as_dict()
        row.update(shape='supplied fixed peak + bytes per cell', scope='one card, explicit command-line row')
        return row


@lru_cache(maxsize=1)
def measured_rows():
    return json.loads((Path(__file__).parent/'data'/'compact-memory.v1.json').read_text())['profiles']


def default_workspace_policy():
    """Whether measured default workspace sizes apply to this process."""
    from .device_memory_release import shared_card_memory
    if not shared_card_memory() or os.environ.get('WOOF_HEX_MEMBER_MEMORY', 'compact').strip().lower() != 'compact':
        return False
    # Explicit workspace or allocator experiments have a different footprint.
    overrides = ('WOOF_HEX_THOMPSON_WORKSPACE', 'WOOF_HEX_THOMPSON_TILE_COLUMNS',
        'WOOF_HEX_THOMPSON_WORKSPACE_MIB', 'WOOF_HEX_TRANSPORT_WORKSPACE_BYTES',
        'WOOF_HEX_LIMITER_SPECIES_PER_PASS', 'GPUWM_HEX_POOL_RELEASE_MIN_BYTES',
        'GPUWM_HEX_RELEASE_HEADROOM', 'WOOF_HEX_POOL_RELEASE', 'GPUWM_HEX_LMEM_RELEASE',
        'GPUWM_HEX_LMEM_RELEASE_MIN_FRAME')
    return not any(os.environ.get(key) for key in overrides)


def _peak_at(row, cells):
    """A row's measured peak at ``cells``, straight between its samples."""
    points = [(point['cells'], point['peak_bytes']) for point in row['samples']]
    if len(points) == 1:
        return float(points[0][1])
    index = next((i for i in range(1, len(points)) if cells <= points[i][0]), len(points) - 1)
    (x0, y0), (x1, y1) = points[index-1:index+1]
    return y0 + (y1 - y0) * (cells - x0) / (x1 - x0)


#: The measured rows are runs whose radiation took at most 1,024 columns at a time (November 2026). Since 0.7.10 it takes
#: up to 4,096 where memory is free, which holds more: 120 km, 55 levels, convection_permitting, one hour on a 24 GB card
#: of 128 multiprocessors held 7,422 to 8,950 MiB with wide batches and 6,586 with narrow ones, every history value the
#: same (211,034,304 of them). A card with less than this over the price takes narrow batches (:func:`settle_radiation`).
#: THE BREAKAGE IT PREVENTS (0.7.13): a card with just the memory asked for was asked the narrow run's price and began a
#: wide one, which had to find its room in what the rest of the run left.
WIDE_RADIATION_MIB = 2_364
RADIATION_WIDE = 'WOOF_HEX_RADIATION_WIDE'


def settle_radiation(*, required_bytes, free_bytes, environ=None):
    """Narrow radiation batches for an MPAS-suite run, globe or region, whose card has the price free and no room for
    wide ones: the words, or None where nothing changes. A width the user named stays."""
    env = os.environ if environ is None else environ
    if (str(env.get(RADIATION_WIDE, '')).strip()
            or free_bytes >= required_bytes + WIDE_RADIATION_MIB * MIB):
        return None
    env[RADIATION_WIDE] = '0'
    return (f'woof hex: {free_bytes / MIB:,.0f} MiB is free on the card, so the radiation takes 1,024 columns at a time '
            'instead of 4,096: the same forecast, value for value')


def _carried_row(rows, multiprocessors):
    """The row of a card nobody measured, from the measured cards of its kind (same suite, shape, numerics and threads a
    multiprocessor), or None.

    THE BREAKAGE IT PREVENTS (0.7.13): 120 km with convection_permitting was asked 5,876 MiB on the one 16 GB card that
    was measured and 10,078 MiB on every other small card, so a 10 GB card (9,097 MiB free) was refused a run the manual
    shows it doing. What differs between two cards at one shape is what their threads hold (kernel stacks and per-thread
    scratch), which grows with the multiprocessors: a card with no more of them than a measured one holds no more than
    it did, and one between two measured cards lies between them. A card larger than all of them keeps the older price.
    The margin is the route's 10 per cent, not a measured card's 256 MiB: a 24 GB card was asked 8,085 MiB for the
    120 km run that held 6,586 there (:data:`WIDE_RADIATION_MIB`)."""
    rows = [row for row in rows if row['samples'][-1].get('status') != 'out_of_memory']
    above = min((row for row in rows if row['card_sm'] >= multiprocessors), key=lambda row: row['card_sm'], default=None)
    if above is None:
        return None
    below = max((row for row in rows if row['card_sm'] < multiprocessors), key=lambda row: row['card_sm'], default=None)
    cells = [point['cells'] for point in above['samples']]
    if below is None:
        samples = [{'cells': size, 'peak_bytes': _peak_at(above, size)} for size in cells]
        basis = f"the measured {above['card_sm']}-SM card, which holds no less"
    else:
        low = max(above['samples'][0]['cells'], below['samples'][0]['cells'])
        high = min(above['samples'][-1]['cells'], below['samples'][-1]['cells'])
        cells = sorted({size for size in cells + [point['cells'] for point in below['samples']] if low <= size <= high})
        share = (multiprocessors - below['card_sm']) / (above['card_sm'] - below['card_sm'])
        samples = [{'cells': size, 'peak_bytes': _peak_at(below, size)
                    + max(0.0, _peak_at(above, size) - _peak_at(below, size)) * share} for size in cells]
        basis = f"between the measured {below['card_sm']}-SM and {above['card_sm']}-SM cards"
    return {**above, 'samples': samples, 'run_margin_fraction': ROUTE_RUN_MARGIN, 'card_sm': multiprocessors,
            'provenance': f"{multiprocessors} SM, not measured: {basis}; {above['provenance']}"}


def compact_model(card, configuration, levels, *, route, suite=None, rollback_armed=False,
                  cells=None, physics=(), whole_run=None):
    """The measured row of this card, else the rows of other cards carried to its size (:func:`_carried_samples`);
    never another suite's, shape's or numerics' row. None where neither prices the run."""
    from . import numerics
    from .device_admission import ROLLBACK_ARMED_BYTES_PER_CELL
    if not default_workspace_policy():
        return None
    arithmetic = numerics.mode()
    if suite is None:
        from .physics_default import default_suite
        suite = 'arwen_mpas_column' if route == 'arwen' else default_suite()
    alike = [row for row in measured_rows()
        if row['route'] == route and row['suite'] == suite
        and (whole_run is None or (row.get('run_margin_fraction') is not None) == whole_run)
        and any(tuple(sorted(options)) == physics
                for options in (row.get('physics', ()), *row.get('physics_variants', ())))
        and row.get('numerics', 'fast') == arithmetic
        and row['configuration'] == configuration and row['levels'] == int(levels)
        and row['card_threads_per_sm'] == card.max_threads_per_sm
        and (row.get('only_cells') is None or cells == row['only_cells'])
        and cells is not None
        and row['samples'][0]['cells'] <= cells
        and (cells <= row['samples'][-1]['cells'] or row['samples'][-1].get('status') == 'out_of_memory')]
    matches = [row for row in alike if row['card_sm'] == card.multiprocessors and row['card_name_contains'] in card.name]
    if not matches and whole_run is not True:
        carried = _carried_row(alike, card.multiprocessors)
        matches = [] if carried is None else [carried]
    if not matches:
        return None
    row, = matches
    peaks = tuple((point['cells'], point['peak_bytes']) for point in row['samples'])
    slope = ((peaks[-1][1]-peaks[0][1])/(peaks[-1][0]-peaks[0][0])
             if len(peaks) > 1 else peaks[0][1]/peaks[0][0])
    intercept = peaks[0][1]-slope*peaks[0][0]
    failed = row['samples'][-1].get('status') == 'out_of_memory'
    scope = ('interpolation between observations; upper out-of-memory floor retained at larger sizes' if failed
             else 'interpolation within measured shapes; conservative fallback outside')
    return CompactFootprintModel(core_bytes=intercept, bytes_per_cell=slope,
        card=card, configuration=configuration, levels=int(levels), measured=False,
        rollback_bytes_per_cell=ROLLBACK_ARMED_BYTES_PER_CELL if rollback_armed else 0,
        route=route, suite=suite, peak_knots=peaks,
        run_margin_fraction=row.get('run_margin_fraction'),
        failed_at_upper_knot=failed, provenance=row['provenance'] + '; data/compact-memory.v1.json; ' + scope)
