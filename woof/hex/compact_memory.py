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


def compact_model(card, configuration, levels, *, route, suite=None, rollback_armed=False,
                  cells=None, physics=(), whole_run=None):
    """Return a qualified row, never borrow it for another card or suite."""
    from . import numerics
    from .device_admission import ROLLBACK_ARMED_BYTES_PER_CELL
    if not default_workspace_policy():
        return None
    arithmetic = numerics.mode()
    if suite is None:
        from .physics_default import default_suite
        suite = 'arwen_mpas_column' if route == 'arwen' else default_suite()
    matches = [row for row in measured_rows()
        if row['route'] == route and row['suite'] == suite
        and (whole_run is None or (row.get('run_margin_fraction') is not None) == whole_run)
        and any(tuple(sorted(options)) == physics
                for options in (row.get('physics', ()), *row.get('physics_variants', ())))
        and row.get('numerics', 'fast') == arithmetic
        and row['configuration'] == configuration and row['levels'] == int(levels)
        and row['card_sm'] == card.multiprocessors
        and row['card_threads_per_sm'] == card.max_threads_per_sm
        and row['card_name_contains'] in card.name
        and (row.get('only_cells') is None or cells == row['only_cells'])
        and cells is not None
        and row['samples'][0]['cells'] <= cells
        and (cells <= row['samples'][-1]['cells'] or row['samples'][-1].get('status') == 'out_of_memory')]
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
