"""Conservative terrain-aligned physical-height integration for moving meshes.

Each horizontal overlap aligns the source column's ground and top with the
target endpoints. Interior target interfaces are then evaluated in the
source's physical height coordinate. Integrated, limited linear profiles
preserve each source column total, including when vertical surfaces differ.
"""
from __future__ import annotations
import os
import threading
import numpy as np

#: The deepest source column a map takes.  ``sample_layer`` stores a source LAYER INDEX (0..ns-1) in one byte, and
#: the CUDA kernels read it as ``const unsigned char *layer``, so the bound is the number of byte values, 256, not
#: the largest byte, 255.  The guard refused ``ns > 255``, so a 256-level column could not be remapped (fork
#: jacobbieker/woof PR 137).
MAX_SOURCE_LAYERS = int(np.iinfo(np.uint8).max) + 1

#: The named vertical settings of a height map, as ``HeightConservativeMap`` keywords.
#:
#: ``absolute`` (the default of every state transfer onto a new mesh, ``woof.hex.analysis_remap``): target
#: interfaces are sampled at their own physical heights, a donor lends the air below its ground as its
#: hydrostatic constant-theta extension (:meth:`HeightConservativeMap.extend_below_ground`, which the caller must
#: give), and the global totals are reconciled.  ``terrain`` (the previous default, kept by name): each donor
#: column's ground and top are stretched onto the target's, so a column moved under higher or lower terrain keeps
#: its old column mass.  ``absolute-local``: absolute heights, each target column keeping its own overlap
#: integral by changing only its lowest ``domain_support_depth_m``.
#:
#: THE BREAKAGE THE DEFAULT PREVENTS (live global storm-following cycle of 22 Nov 2026 on three box sizes, 100-109 hPa
#: at its worst cell in the Valais Alps; reproduced on a 118,594-cell globe with two 3 km regions over the Alps and
#: the Himalaya moved 100 km east, GFS 2026-11-22 06Z run 3 h): ``terrain`` left the moved state's surface pressure
#: 108.6 hPa from its donors' moved hydrostatically to the new ground at the worst cell (Bhutan, ground +805 m),
#: 7.7 hPa RMS; ``absolute`` leaves 1.9 hPa at the worst cell and 0.07 hPa RMS, dry mass held to 2.4e-11.
#: ``absolute-local`` pushes a mountain column's displaced mass into its lowest kilometre: 923 hPa at the same
#: cell.  It is kept for column budgets of tracers, never for mass and pressure.
HEIGHT_REMAPS = {
    'absolute': dict(endpoint_alignment=False, domain_reconciliation='global'),
    'terrain': dict(endpoint_alignment=True, domain_reconciliation='global'),
    'absolute-local': dict(endpoint_alignment=False, domain_reconciliation='local'),
}
DEFAULT_HEIGHT_REMAP = 'absolute'

#: How far over the new ground (m) an absolute-height map takes the air along the layers: wholly at the ground, not at all
#: from this height up, a smooth step between. Temperature, vapour, wind and the rates of the lowest air belong to the
#: ground under them, not to a height above the sea. Pressure (the heat product) stays at its own height all the way down,
#: and the density follows from the two (``HeightConservativeMap._carrier_layers``).
#:
#: THE BREAKAGE THIS PREVENTS (storm-following 3 km run of 22 Dec 2026, its first move): old cells with lower ground gave
#: a new cell the air from above their cold surface layer, and old cells with higher ground gave no colder air for it, so
#: every move warmed the air over uneven ground at night. Snow-covered land was 0.5 K too warm at 2 m half an hour after
#: the move and 0.4 K two hours after. At one instant (GFS of 15 Jan 2026 00Z, a 3 km region in a 48 km globe moved
#: 140 km), the lowest layer's potential temperature against the new mesh's own start, mean and mean distance: over snow
#: +0.22 and 0.32 K before, +0.01 and 0.28 K with this; over bare land +0.16 and 0.28 K before, 0.00 and 0.24 K with it.
#: A deeper step gave up accuracy between 70 and 150 m, a shallower one left more of the warming there.
NEAR_GROUND_M = 250.


def height_remap_options(name=None):
    """The ``HeightConservativeMap`` keywords of one named setting (None: the default, ``absolute``)."""
    name = DEFAULT_HEIGHT_REMAP if name is None else name
    if name not in HEIGHT_REMAPS:
        raise ValueError(f'height remap {name!r} is not one of {", ".join(HEIGHT_REMAPS)}')
    return dict(HEIGHT_REMAPS[name])


def _select_backend(backend):
    """Use CUDA by default when visible; CPU is an explicit reference backend.

    CPU-only preparation still works without importing CuPy when devices are
    hidden. CUDA execution failures propagate instead of retrying on the CPU.
    The retired moving GPU environment switches have no effect.
    """
    if backend not in ("auto", "cpu", "cuda"):
        raise ValueError("height map backend must be auto, cpu or cuda")
    if backend != "auto":
        return backend
    import os
    if (os.environ.get("CUDA_VISIBLE_DEVICES") == "" or
            any(os.environ.get(key) == "1" for key in
                ("WOOF_HEX_NO_LOCAL_GPU", "GPUWM_NO_LOCAL_GPU"))):
        return "cpu"
    try:
        import cupy as cp
    except ImportError:
        return "cpu"
    return "cuda" if cp.cuda.runtime.getDeviceCount() else "cpu"


#: 0.7.4: the 128 eps bounds of a map's TOTALS are roundoff proofs of a sum over the whole mesh; an excess up to this
#: factor over them is a line, and beyond it (a corrupted map, not rounding) the remap still refuses.  2**15 x 128 eps
#: is about 9e-10 of the size, near the worst case of a plain sum over ten million layer masses (N x 2**-53, 1.1e-9).
#: A column's reversal has its own derived bound (:func:`reversal_allowance`) and no such factor.
_GROSS_OVER_ROUNDOFF = 2.0**15

#: The largest relative error of one binary64 operation, rounded to nearest.
UNIT_ROUNDOFF = float(np.finfo(np.float64).eps)/2


def reversal_allowance(donors=1, reach=0., *, absolute_height=False):
    """How far binary64 rounding can turn a positive column's cumulative mass back between two heights, as a share of
    the larger of the column's two endpoints.  ``donors`` n and ``reach`` g are numbers or one word per target column.

    A target column's cumulative mass at a height is the sum, over its n donors in their stored order, of overlap area
    times the donor's cumulative mass at that height, ``(C + m (z - z_k)) + (s/2) ((z - c)^2 - (z_k - c)^2)`` with the
    layer's stored running sum C, mean m, limited slope s, lower interface z_k and centre c.  Without rounding it never
    falls with height.  With u = 2^-53 the error of one operation, two heights can come out in the wrong order by at
    most the sum of these, each a share of S, the larger endpoint:

    * the ordered sum: each term passes n roundings at each of the two heights.  The terms' sizes add to at most S on
      a terrain-aligned map, and to 3 S at absolute heights, where a donor with higher ground lends negative mass
      below it: 2 n u, or 6 n u.
    * one donor's expression above errs by at most 6 u of that donor's column at each height: 12 u.
    * one source interface between the two heights.  The layer below it ends above the running sum stored for the layer
      above it by the rounding of that sum, of the mean and of the stored centre: (3 + 2 g) u, with g the donor's
      largest centre height over layer depth.  Only one interface counts, because the stored sums themselves never
      fall: rounding keeps the order of a sum of positive numbers, however deep the column is.
    * absolute heights only: below its ground a donor without the hydrostatic extension carries its lowest layer's line
      on, and that expression errs by at most 10 u of the mass it lends at each height; the donors lend at most 2 S: 40 u.

    Multiply-adds joined by the compiler round less often and stay inside it.  At a move of a 12 km region in a 60 km
    globe (177,474 cells, at most 9 donors) it is 1.4e-14 to 3.6e-14 of the column, and the largest reversal binary64
    made there was 4e-16.  A larger reversal than the bound is not rounding: the products were not computed in binary64,
    or the column or the map is corrupt.  THE BREAKAGE IT NAMES is in ``moving_cuda_work.BINARY64_OPTIONS``: binary32
    products turned cloud ice columns of that move back by up to 4e-7 of their mass.
    """
    count = 2.*(3. if absolute_height else 1.)*np.asarray(donors, dtype=np.float64)
    share = (count + (55. if absolute_height else 15.) + 2.*np.asarray(reach, dtype=np.float64))*UNIT_ROUNDOFF
    return share/(1.-share)


def refuse_reversal(relative, allowance, first=0):
    """Stop on the column whose reversal is furthest over its allowance, and say what the size means.

    ``first`` is the map's column that ``relative`` starts at.
    """
    allowance = np.broadcast_to(np.asarray(allowance, dtype=np.float64), np.shape(relative))
    column = int(np.argmax(np.asarray(relative)/allowance))
    raise ValueError(
        'positive cumulative reversal exceeds FP64 arithmetic allowance: target column '
        f'{first + column} turns back by {float(relative[column]):.3g} of its mass, and binary64 rounding of its donors can turn '
        f'it back by {float(allowance[column]):.3g} at most, so its products were not computed in binary64, or the '
        'column or the overlap map is corrupt')


def _positive_cumulative_roundoff(cumulative, *, absolute_height=False, allowance=None, first=0):
    """Close a positive column's cumulative integrals within FP64 roundoff.

    Positive limited profiles have monotone cumulative mass. Independent
    evaluations near an empty layer can reverse that ordering by a few ulps.
    Reconcile only those bounded arithmetic discrepancies, keeping both
    endpoints unchanged, before differencing into layer masses.
    ``allowance`` is :func:`reversal_allowance` of the columns (None: one donor's);
    ``first`` is the map's column a block starts at.
    """
    bottom, top = cumulative[0], cumulative[-1]
    if np.any(top < bottom) or (not absolute_height and (np.any(top < 0) or np.any(bottom != 0))):
        raise ValueError('positive cumulative endpoints are invalid')
    # Absolute-height columns can start below the donor ground (negative
    # cumulative mass), or above it (positive). Preserve both endpoints and
    # allow only the same bounded cancellation as an aligned column.
    corrected = np.maximum.accumulate(np.clip(cumulative, bottom[None, :], top[None, :]), axis=0)
    change = abs(corrected-cumulative)
    scale = np.maximum(abs(bottom), abs(top))
    if allowance is None:
        allowance = reversal_allowance(absolute_height=absolute_height)
    if np.any(change > (allowance*scale)[None, :]):
        largest = change.max(axis=0)
        refuse_reversal(np.divide(largest, scale, out=np.where(largest > 0, np.inf, 0.), where=scale != 0),
                        allowance, first)
    return corrected, dict(changed_interfaces=int(np.count_nonzero(change)),
        maximum_integrated_adjustment=float(change.max()),
        maximum_column_relative_adjustment=float(np.max(np.divide(change,scale[None,:],
            out=np.zeros_like(change),where=scale[None,:]!=0))),
        column_endpoints_preserved=True)


def positive_cumulative_roundoff(cumulative, *, absolute_height=False, allowance=None):
    """Reconcile independent columns in bounded parallel blocks, preserving bytes."""
    from .host_parallel import run_blocks, MIN_PARALLEL_ELEMENTS, threads
    if cumulative.size < MIN_PARALLEL_ELEMENTS or threads() == 1:
        return _positive_cumulative_roundoff(cumulative, absolute_height=absolute_height, allowance=allowance)
    if allowance is None:
        allowance = reversal_allowance(absolute_height=absolute_height)
    allowance = np.broadcast_to(np.asarray(allowance, dtype=np.float64), cumulative.shape[1:])
    corrected = np.empty_like(cumulative)
    receipts = []
    def reconcile(block):
        values, receipt = _positive_cumulative_roundoff(
            cumulative[:, block], absolute_height=absolute_height, allowance=allowance[block],
            first=block.start or 0)
        corrected[:, block] = values
        receipts.append(receipt)
    run_blocks(reconcile, cumulative.shape[1], elements=cumulative.size)
    return corrected, dict(
        changed_interfaces=sum(row['changed_interfaces'] for row in receipts),
        maximum_integrated_adjustment=max(row['maximum_integrated_adjustment'] for row in receipts),
        maximum_column_relative_adjustment=max(row['maximum_column_relative_adjustment'] for row in receipts),
        column_endpoints_preserved=True)


def _source_profiles(weights, values, density, positive):
    """Keep each column's reconstruction and cumulative addition order intact.

    Whole-field NumPy reconstruction formerly allocated several full-size
    temporaries and ran on one CPU. Bounded independent column blocks use
    the existing host worker budget, including on the default CUDA route.
    """
    from .host_parallel import run_blocks
    means = np.empty_like(values)
    slopes = np.empty_like(values)
    cumulative = np.empty((len(values)+1, values.shape[1]), dtype=np.float64)
    cumulative[0] = 0.
    def reconstruct(block):
        value = values[:, block]
        dz = weights.source_dz[:, block]
        centres = weights.source_centres[:, block]
        mean = value*weights.source_dzw[:, None]/dz
        slope = np.zeros_like(mean)
        if len(mean)>1:
            left = np.diff(mean, axis=0)/np.diff(centres, axis=0)
            if not weights.endpoint_alignment:
                slope[0] = left[0]; slope[-1] = left[-1]
        if len(mean)>2:
            central = (mean[2:]-mean[:-2])/(centres[2:]-centres[:-2])
            a, b, c = 2*left[:-1], central, 2*left[1:]
            same = (np.signbit(a)==np.signbit(b)) & (np.signbit(b)==np.signbit(c))
            slope[1:-1] = np.where(same, np.copysign(
                np.minimum(np.minimum(abs(a), abs(b)), abs(c)), b), 0.)
        if positive:
            bound = 2*mean/dz
            slope = np.clip(slope, -bound, bound)
            if not weights.endpoint_alignment:
                slope[0] = np.minimum(slope[0], mean[0]/weights.source_bottom_reach[block])
        means[:, block] = mean
        slopes[:, block] = slope
        cumulative[1:, block] = np.cumsum(value*weights.source_dzw[:, None], axis=0)
    run_blocks(reconstruct, values.shape[1], elements=values.size)
    if density is not None:
        slopes[0] = values[0]/density[0]*weights._lowest_density_slope(density)
    return means, slopes, cumulative


class HeightConservativeMap:
    redistributes_vertical = True

    def __init__(self, horizontal, source_zgrid, target_zgrid, source_dzw, target_dzw, *,
                 endpoint_alignment=True, domain_reconciliation='global', domain_support_depth_m=1000.,
                 backend='auto'):
        if domain_reconciliation not in ('global','local'):
            raise ValueError('height map domain reconciliation must be global or local')
        if domain_reconciliation=='local' and endpoint_alignment:
            raise ValueError('local domain reconciliation requires absolute-height transfer')
        if not np.isfinite(domain_support_depth_m) or domain_support_depth_m<=0:
            raise ValueError('local domain support depth must be finite and positive')
        self.backend=_select_backend(backend)
        self.horizontal=horizontal
        self.source_area=horizontal.source_area
        self.target_area=horizontal.target_area
        self.overlap=horizontal.overlap
        self.endpoint_alignment=endpoint_alignment
        self.domain_reconciliation=domain_reconciliation
        self.domain_support_depth_m=float(domain_support_depth_m)
        self.last_domain_reconciliation=None
        self.execution_timings=[]
        self.below_ground=None
        self._heat=self._heat_layers=self._carrier=None
        self._carrier_lock=threading.Lock()
        self.source_zgrid=np.asarray(source_zgrid,dtype=np.float64)
        self.target_zgrid=np.asarray(target_zgrid,dtype=np.float64)
        self.source_dzw=np.asarray(source_dzw,dtype=np.float64)
        self.target_dzw=np.asarray(target_dzw,dtype=np.float64)
        sz,tz=self.source_zgrid,self.target_zgrid
        if sz.shape!=(len(self.source_dzw)+1,len(self.source_area)) or tz.shape!=(len(self.target_dzw)+1,len(self.target_area)):
            raise ValueError('height map coordinate dimensions differ from the source/target mass grid')
        if not np.isfinite(sz).all() or not np.isfinite(tz).all() or np.any(np.diff(sz,axis=0)<=0) or np.any(np.diff(tz,axis=0)<=0):
            raise ValueError('height map requires finite increasing physical interfaces')
        if np.any(self.source_dzw<=0) or np.any(self.target_dzw<=0):
            raise ValueError('height map nominal layer thickness must be positive')
        coo=self.overlap.tocoo();self.rows=coo.row;self.cols=coo.col;self.areas=coo.data
        ns=len(self.source_dzw)
        if ns>MAX_SOURCE_LAYERS:
            raise ValueError(f'height map has more than {MAX_SOURCE_LAYERS} source layers')
        ground_s,top_s=sz[0,self.cols],sz[-1,self.cols]
        ground_t,top_t=tz[0,self.rows],tz[-1,self.rows]
        self.sample_height=np.empty((len(self.target_dzw)+1,len(self.areas)),dtype=np.float64)
        self.sample_layer=np.empty(self.sample_height.shape,dtype=np.uint8)
        def stencil(level):
            # Levels are independent. Bound each worker's donor gathers so
            # a 55-level million-overlap move does not allocate whole-mesh
            # binary-search buffers on every worker at once.
            for start in range(0,len(self.areas),32768):
                stop=min(start+32768,len(self.areas))
                c=self.cols[start:stop]; r=self.rows[start:stop]
                gs=ground_s[start:stop]; gt=ground_t[start:stop]
                ts=top_s[start:stop]; tt=top_t[start:stop]
                height=gs+(tz[level,r]-gt)*(ts-gs)/(tt-gt)
                if not endpoint_alignment:height=tz[level,r].copy()
                elif level==0:height=gs.copy()
                elif level==len(self.target_dzw):height=ts.copy()
                self.sample_height[level,start:stop]=height
                lo=np.zeros(len(height),dtype=np.int32);hi=np.full(len(height),ns,dtype=np.int32)
                for _ in range(int(np.ceil(np.log2(ns+1)))):
                    mid=(lo+hi+1)//2
                    below=sz[mid,c]<=height
                    lo=np.where(below,mid,lo);hi=np.where(below,hi,mid-1)
                self.sample_layer[level,start:stop]=np.minimum(lo,ns-1)
        from concurrent.futures import ThreadPoolExecutor
        from .host_parallel import threads, MIN_PARALLEL_ELEMENTS
        workers=min(threads(),len(self.target_dzw)+1)
        if self.sample_height.size<MIN_PARALLEL_ELEMENTS or workers==1:
            for level in range(len(self.target_dzw)+1):stencil(level)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(stencil,range(len(self.target_dzw)+1)))
        self.source_dz=np.diff(sz,axis=0)
        if not endpoint_alignment and not np.allclose(self.sample_height[-1],top_s,rtol=0,atol=1e-6):
            raise ValueError('absolute-height prototype requires an identical physical model top')
        self.source_centres=.5*(sz[:-1]+sz[1:])
        lowest_height=sz[0].copy()
        np.minimum.at(lowest_height,self.cols,self.sample_height[0])
        self.source_bottom_reach=self.source_centres[0]-lowest_height
        shift=tz[0]-horizontal.intensive(sz[0])
        self.receipt=dict(horizontal.receipt,vertical_remap=dict(
            method='terrain-endpoint-aligned physical-height cumulative integration, MC limited linear source profiles',
            source_layers=ns,target_layers=len(self.target_dzw),
            terrain_alignment_area_rms_m=float(np.sqrt(np.dot(shift*shift,self.target_area)/self.target_area.sum())),
            terrain_alignment_abs_max_m=float(abs(shift).max()),
            total_column_conservation=True,per_computational_level_conservation=False))
        if not endpoint_alignment:
            self.receipt['vertical_remap'].update(method='absolute physical-height limited layer integration with explicit global terrain-domain reconciliation',
                total_column_conservation=False,global_conservation=True,
                near_ground_depth_m=NEAR_GROUND_M if len(self.near_ground()) else 0.,
                terrain_domain_reconciliation='positive products scaled uniformly; signed products receive a uniform computational-density correction; field-specific amounts retained')
            if domain_reconciliation=='local':
                self.receipt['vertical_remap'].update(
                    method='absolute physical-height limited integration with local lower-column domain reconciliation',
                    total_column_conservation=True,
                    terrain_domain_reconciliation='each target column retains its horizontal-overlap source integral; only lower support layers reconciled',
                    domain_support_depth_m=self.domain_support_depth_m)

    def near_ground(self):
        """The share of each of the lowest layers taken along the layers (layer, target cell): :data:`NEAR_GROUND_M`.

        No layer on a terrain-aligned map, which follows the ground all the way up, nor between two different sets of
        nominal levels, where one layer number is not one height above the ground.
        """
        held=getattr(self,'_near_ground',None)
        if held is None:
            held=np.zeros((0,len(self.target_area)))
            if not self.endpoint_alignment and np.array_equal(self.source_dzw,self.target_dzw):
                centres=.5*(self.target_zgrid[:-1]+self.target_zgrid[1:])-self.target_zgrid[0]
                x=np.clip(centres/NEAR_GROUND_M,0.,1.)
                share=1.-x*x*(3.-2.*x)
                held=share[:int(np.count_nonzero(share.any(axis=1)))]
            self._near_ground=held
        return held

    def follow_temperature(self,heat):
        """Name the heat product (density times theta) of the coming move: :meth:`_carrier_layers` reads it."""
        self._carrier=self._heat_layers=None
        self._heat=None if self.endpoint_alignment else heat

    def _near_ground_ratio(self,result,values,density,own):
        """What a product is per unit of mass in the lowest layers: the donors' mean along the layer at the ground, the
        height map's own at :data:`NEAR_GROUND_M` and above, and a smooth step between.  ``own`` is the height map's mass."""
        share=self.near_ground();n=len(share)
        return (1.-share)*(result[:n]/own)+share*self.intensive(np.asarray(values[:n],dtype=np.float64)/density[:n])

    def intensive(self,values):
        """Surface/land fields have no atmospheric vertical coordinate."""
        import os
        if self.backend == 'cuda' and os.environ.get('WOOF_HEX_MOVING_HORIZONTAL_GPU','1') != '0':
            from .moving_horizontal_cuda import intensive
            return intensive(self.horizontal, values)
        return self.horizontal.intensive(values)

    def layer_intensive(self, values):
        """Map atmospheric rates in physical height and record host wall time."""
        from .stage_timing import stage
        gpu = self.backend == 'cuda'
        with stage(self.execution_timings, 'physical-height-rate-interpolation',
                   parallelism={'device': 'GPU plus CPU' if gpu else 'CPU', 'host_threads': 1}):
            return self._layer_intensive(values)

    def _layer_intensive(self, values):
        """Sample atmospheric rates at target physical layer centres.

        Rates are intensive, not computational densities. Applying the mass
        remap (including terrain-domain reconciliation) to a rate is wrong.
        Interpolate each donor in height, then take its area-weighted mean.
        Outside the donor's centre range retain its nearest endpoint value.
        The lowest layers follow the ground (:data:`NEAR_GROUND_M`).
        Extra axes between level and cell are carried independently.
        """
        values = np.asarray(values, dtype=np.float64)
        ns = len(self.source_dzw)
        if values.ndim < 2 or values.shape[0] != ns or values.shape[-1] != len(self.source_area):
            raise ValueError('height map layer field has invalid source dimensions')
        if not np.isfinite(values).all():
            raise ValueError('height map layer field is not finite')
        if self.backend == 'cuda':
            from .moving_vertical_cuda import layer_integral
            return layer_integral(self, values)
        middle = values.shape[1:-1]
        source = values.reshape(ns, -1, len(self.source_area))
        result = np.empty((len(self.target_dzw), source.shape[1], len(self.target_area)))
        for level in range(len(result)):
            height = .5 * (self.sample_height[level] + self.sample_height[level + 1])
            lo = np.zeros(len(height), dtype=np.int32)
            hi = np.full(len(height), ns - 1, dtype=np.int32)
            for _ in range(int(np.ceil(np.log2(ns + 1)))):
                mid = (lo + hi + 1) // 2
                below = self.source_centres[mid, self.cols] <= height
                lo = np.where(below, mid, lo)
                hi = np.where(below, hi, mid - 1)
            k = np.minimum(lo, max(ns - 2, 0))
            upper = np.minimum(k + 1, ns - 1)
            span = self.source_centres[upper, self.cols] - self.source_centres[k, self.cols]
            fraction = np.clip((height - self.source_centres[k, self.cols]) /
                               np.where(span > 0, span, 1.), 0., 1.)
            for j in range(source.shape[1]):
                carried = source[k, j, self.cols] + fraction * (
                    source[upper, j, self.cols] - source[k, j, self.cols])
                result[level, j] = np.bincount(self.rows, weights=self.areas * carried,
                    minlength=len(self.target_area)) / self.target_area
        share = self.near_ground(); near = len(share)
        if near:
            result[:near] = (1. - share)[:, None] * result[:near] + share[:, None] * self.horizontal.intensive(source[:near])
        return result.reshape((len(self.target_dzw), *middle, len(self.target_area)))

    def interface_intensive(self, values):
        """Interpolate interface diagnostics in the same terrain-aligned height.

        Outside a donor's interface range (absolute heights below its ground,
        where the target ground is lower) retain its nearest endpoint value,
        as :meth:`layer_intensive` does. Never extrapolate: the lowest source
        interfaces carry near-ground values (the native vertical pressure
        residual, terrain-following w), and a linear extension 1-2 km under a
        plateau donor multiplies them by that depth over the first layer.
        THE BREAKAGE: on steep terrain (2025-11-08 12Z smoke case, 240/60 km,
        move at 1 h) a basin target column at 983 m with an 11 % donor on a
        2,741 m plateau carried -4 m/s2 through its lowest kilometre (its
        donors carry 3e-4 there), the balance imposed it, and its surface
        pressure fell 3.2 kPa in the first 15 min (jolt ratio 6.06).
        """
        values = np.asarray(values, dtype=np.float64)
        if values.shape != self.source_zgrid.shape or not np.isfinite(values).all():
            raise ValueError('height map interface field has invalid source dimensions or values')
        if self.backend == 'cuda':
            from .moving_vertical_cuda import interface_integral
            return interface_integral(self, values)
        result = np.empty(self.target_zgrid.shape, dtype=np.float64)
        for level in range(len(result)):
            # Promote uint8 sample_layer to intp before adding 1 so a 256-layer
            # column (k == 255) never wraps k + 1 -> 0.
            k = self.sample_layer[level].astype(np.intp, copy=False)
            c = self.cols
            fraction = np.clip((self.sample_height[level] - self.source_zgrid[k, c])
                               / self.source_dz[k, c], 0., 1.)
            carried = values[k, c] + fraction * (values[k + 1, c] - values[k, c])
            result[level] = np.bincount(self.rows, weights=self.areas * carried,
                                       minlength=len(self.target_area)) / self.target_area
        return result

    def mass_intensive(self,values,density=None):
        """Conservatively integrate mass products and record host wall time."""
        result, domain, positivity = self.mass_intensive_receipted(values, density=density)
        self.last_domain_reconciliation = domain
        self.last_positivity_roundoff = positivity
        return result

    def mass_intensive_receipted(self, values, density=None):
        """:meth:`mass_intensive` returning ``(result, domain reconciliation, positivity roundoff)``.

        It leaves ``last_domain_reconciliation`` / ``last_positivity_roundoff`` untouched, so several
        products can be integrated on concurrent threads (moving_balance, moving_state) and each keeps
        its own receipt.  The arithmetic is the same call; only where the two receipts go differs.
        """
        from .stage_timing import stage
        gpu = (self.backend == 'cuda' and len(self.source_dzw) == len(self.target_dzw))
        from .host_parallel import threads
        receipt = {}
        with stage(self.execution_timings, 'physical-height-mass-integration',
                   parallelism={'device': 'GPU plus CPU' if gpu else 'CPU',
                                'host_threads': threads(), 'host_schedule': 'bounded columns'}):
            result = self._mass_intensive(values, density=density, receipt=receipt)
        return result, receipt.get('domain'), receipt.get('positivity')

    def _mass_intensive(self,values,density=None,receipt=None):
        """Map computational mass density, integrating physical layer profiles.

        ``density`` (absolute-height transfer only): the source computational
        dry density of which ``values`` is a product (pass the density itself
        for the dry mass). Its lowest layer is then reconstructed with the
        product's intensive part held at that layer's mean ratio, and, once
        :meth:`extend_below_ground` has been given the donors' lowest
        thermodynamics, the air a donor lends below its own ground is its
        hydrostatic constant-theta extension, carrying its lowest theta, q
        and wind. THE BREAKAGE: every product, the density included, was
        extrapolated with its own lowest-layer gradient. Under a donor 650 m
        above the target ground (2025-11-08 12Z smoke case, 95.8E 26.8N,
        night-time surface inversion) that made the basin column's lowest
        layers 16 K colder than every donor and its wind 8 m/s against
        1-5 m/s; with theta held but the density still extrapolated, the
        column was out of hydrostatic balance and the balanced
        initialization cooled it by the same 15 K. Its surface pressure ran
        at 1.0 Pa/s for 30 min after the move against 0.46-0.59 in the
        fixed run.

        A product given with its density follows the ground in its lowest
        layers (:data:`NEAR_GROUND_M`).
        """
        if receipt is None:
            receipt={}
        values=np.asarray(values)
        n=len(self.near_ground()) if density is not None else 0
        if not n:
            result,column=self._layer_products(values,density,receipt)
        else:
            density=np.asarray(density)
            if values is density:
                result,column=self._carrier_layers(density,receipt)
            else:
                own,lowest=self._carrier_layers(density)
                held=self._heat_layers if values is self._heat else None
                if held is None:
                    result,column=self._layer_products(values,density,receipt)
                else:
                    self._heat_layers=None
                    result,column=held[:2];receipt.update(held[2])
                result[:n]=self._near_ground_ratio(result,values,density,own)*lowest
        return self._reconciled(values,result,column,receipt)

    def _carrier_layers(self,density,receipt=None):
        """The carrier's mass on the target, before its total is reconciled.

        In the lowest layers it is the heat product at its own height, which is the pressure there, over the temperature
        of the new ground (:meth:`follow_temperature`).  THE BREAKAGE THIS PREVENTS (the same move, 22 Dec 2026): with the
        height map's own mass the colder air had too low a pressure for the column above it, and the column balance after
        the map (moving_balance.project_columns) put the pressure right by warming that air again: the lowest layer over
        land came out 0.35 K too warm with the temperature of the new ground as without it.

        The lowest layers are kept for the products of the same move: the height map's own mass and the carried one, which
        is what a call without a ``receipt`` gives, integrated here if they are not held.
        """
        with self._carrier_lock:
            if receipt is None and self._carrier is not None and self._carrier[0] is density:
                return self._carrier[1:]
            result,column=self._layer_products(density,density,{} if receipt is None else receipt)
            n=len(self.near_ground());own=result[:n].copy()
            if self._heat is not None:
                receipts={}
                heat,integral=self._layer_products(self._heat,density,receipts)
                self._heat_layers=(heat,integral,receipts)
                result[:n]=heat[:n]/self._near_ground_ratio(heat,self._heat,density,own)
            self._carrier=(density,own,result[:n].copy())
            return self._carrier[1:] if receipt is None else (result,column)

    def _layer_products(self,values,density,receipt):
        """``(layer means, column integrals)`` of one product at its own heights, before its total is reconciled.

        The column integrals are None where the card kept them; only the local reconciliation reads them.
        """
        values=np.asarray(values,dtype=np.float64)
        if values.shape!=(len(self.source_dzw),len(self.source_area)):
            raise ValueError('height map mass field has the wrong source dimensions')
        if not np.isfinite(values).all():raise ValueError('height map mass field is not finite')
        if density is not None and self.endpoint_alignment:
            density=None
        if density is not None:
            density=np.asarray(density,dtype=np.float64)
            if density.shape!=values.shape or not np.isfinite(density).all() or np.any(density<=0):
                raise ValueError('height map carrier density must be positive, finite and match the product')
        positive = bool(np.all(values>=0))
        device = (self.backend == 'cuda' and len(self.source_dzw) == len(self.target_dzw)
                  and self.domain_reconciliation != 'local')
        if device:
            from .moving_vertical_cuda import device_profiles_enabled
            device = device_profiles_enabled()
        if device:
            # Profiles, integral, positive roundoff and layer difference on the card, word for word the host
            # path below (moving_vertical_cuda.device_layer_result); the totals and the rescale stay here.
            from .moving_vertical_cuda import device_layer_result
            receipt['domain']=None
            target_cumulative=None
            result, receipt['positivity'] = device_layer_result(self, values, density, positive)
        else:
            means, slopes, cumulative = _source_profiles(self, values, density, positive)
            import os
            if self.backend == 'cuda' and len(self.source_dzw) == len(self.target_dzw):
                from .moving_vertical_cuda import cumulative_integral
                target_cumulative = cumulative_integral(self, means, slopes, cumulative, values, density)
            else:
                target_cumulative=np.zeros((len(self.target_dzw)+1,len(self.target_area)),dtype=np.float64)
                def interface(level):
                    k=self.sample_layer[level];c=self.cols;z=self.sample_height[level]
                    lower=self.source_zgrid[k,c];centre=self.source_centres[k,c]
                    carried=(cumulative[k,c]+means[k,c]*(z-lower)+
                             .5*slopes[k,c]*((z-centre)**2-(lower-centre)**2))
                    if density is not None and self.below_ground is not None:
                        under=z<self.source_zgrid[0,c]
                        if np.any(under):
                            ratio=values[0,c]/density[0,c]
                            carried=np.where(under,-ratio*self.below_ground[level],carried)
                    target_cumulative[level]=np.bincount(self.rows,weights=self.areas*carried,minlength=len(self.target_area))
                # Each target interface is independent and keeps its own arithmetic and bincount order, so the result is
                # byte-identical to one thread. Breakage it prevents: this loop ran on one core (31 s of an 83 s analysis
                # remap onto the derecho 1 km member, box 2026-10-17 01:34Z) while the moving forecast waited; it also
                # runs at every moving-region move. WOOF_HEX_MOVING_HEIGHT_THREADS caps the threads (default: affinity).
                from concurrent.futures import ThreadPoolExecutor
                levels=range(1 if self.endpoint_alignment else 0,len(self.target_dzw))
                threads=int(os.environ.get('WOOF_HEX_MOVING_HEIGHT_THREADS','0')) or len(os.sched_getaffinity(0))
                with ThreadPoolExecutor(max_workers=max(1,min(threads,len(levels)))) as pool:
                    list(pool.map(interface,levels))
                # Exact source endpoint totals own the top. No below-ground loss or
                # above-top extrapolation can change a column's carried mass.
                target_cumulative[-1]=np.bincount(self.rows,weights=self.areas*cumulative[-1,self.cols],
                                                 minlength=len(self.target_area))
            receipt['positivity']=None
            receipt['domain']=None
            if positive:
                target_cumulative,receipt['positivity']=positive_cumulative_roundoff(
                    target_cumulative, absolute_height=not self.endpoint_alignment,
                    allowance=self.column_reversal_allowance())
            result=np.diff(target_cumulative,axis=0)/(self.target_dzw[:,None]*self.target_area)
        return result,None if target_cumulative is None else target_cumulative[-1]

    def _reconciled(self,values,result,column,receipt):
        """``result`` with the source's total: an absolute-height map loses and gains air at the ground."""
        values=np.asarray(values,dtype=np.float64)
        positive=bool(np.all(values>=0))
        if not self.endpoint_alignment:
            before=self.totals(values,source=True)[0]
            raw=self.totals(result,source=False)[0]
            if self.domain_reconciliation=='local':
                return self._reconcile_local_columns(values,result,column,before,raw,receipt)
            if positive:
                if raw<=0 and before!=0:raise ValueError('positive absolute-height integral is not positive')
                factor=1. if before==raw==0 else before/raw
                result*=factor
                correction=dict(policy='uniform positive-product rescaling',factor=float(factor))
            else:
                offset=(before-raw)/(self.target_area.sum()*self.target_dzw.sum())
                result+=offset
                correction=dict(policy='uniform signed computational-density correction',offset=float(offset))
            receipt['domain']=dict(correction,source_total=float(before),
                absolute_height_total_before_reconciliation=float(raw),redistributed_total=float(before-raw),
                relative_to_source_abs_integral=float((before-raw)/self.totals(abs(values),source=True)[0])
                    if np.any(values) else 0.)
        return result

    def extend_below_ground(self, theta, exner, loading=None):
        """Give the donors' lowest-layer thermodynamics for the sub-ground extension.

        ``theta`` (the modified potential temperature rho_theta/rho),
        ``exner`` and ``loading`` (1 + total water mixing ratio) are the
        source mass-level fields. Below its ground a donor is extended with
        its lowest theta held: exner rises along g*loading/(cp*theta) down
        from the lowest layer centre, and the dry mass between a height and
        the donor's ground is the hydrostatic pressure difference over
        g*loading. Only an absolute-height transfer has sub-ground heights.
        """
        if self.endpoint_alignment:
            return
        self._carrier=self._heat_layers=None   # the air lent below a donor's ground changes with it
        theta=np.asarray(theta,dtype=np.float64)[0]
        exner=np.asarray(exner,dtype=np.float64)[0]
        loading=np.ones_like(theta) if loading is None else np.asarray(loading,dtype=np.float64)[0]
        finite=np.isfinite(theta).all() and np.isfinite(exner).all() and np.isfinite(loading).all()
        if not finite or np.any(theta<=0) or np.any(exner<=0) or np.any(loading<1):
            raise ValueError('sub-ground extension needs positive finite theta, exner and loading')
        if (self.backend=='cuda' and os.environ.get('WOOF_HEX_MOVING_EXTENSION_GPU','1')!='0'
                and os.environ.get('WOOF_HEX_MOVING_POW_GPU','1')!='0'):
            from .moving_math_cuda import ground_extension
            self.below_ground,self._cuda_below_ground=ground_extension(self,theta,exner,loading)
            if np.any(self.below_ground<0):
                raise ValueError('sub-ground extension produced negative mass')
            return
        cp,rgas,gravity=1004.5,287.0,9.80616
        c=self.cols
        rate=gravity*loading[c]/(cp*theta[c])
        centre=self.source_centres[0,c]
        ground=self.source_zgrid[0,c]

        def pressure(z):
            # np.float_power is the platform libm pow on every CPU, as the device glibc port; `**` takes
            # numpy's AVX-512 SIMD pow where present and differs in the last place (woof.hex.libm_identity).
            return 1e5*np.float_power(exner[c]+rate*(centre-z),cp/rgas)

        self.below_ground=np.zeros(self.sample_height.shape)
        ground_pressure=pressure(ground)
        def layer(level):
            # Only heights under the donor's ground are extended; heights above it are held at the ground
            # (zero mass), so the power law is never evaluated far above the donor where its base is negative.
            z=np.minimum(self.sample_height[level],ground)
            self.below_ground[level]=(pressure(z)-ground_pressure)/(gravity*loading[c])
        from .host_parallel import run_tasks
        run_tasks([lambda level=level: layer(level) for level in range(len(self.sample_height))], workers=4)
        if np.any(self.below_ground<0):
            raise ValueError('sub-ground extension produced negative mass')

    def column_reversal_allowance(self):
        """:func:`reversal_allowance` of every target column of this map: the processor's and the card's one bound."""
        held = getattr(self, '_column_reversal_allowance', None)
        if held is None:
            reach = np.zeros(len(self.target_area))
            np.maximum.at(reach, self.rows, (abs(self.source_centres)/self.source_dz).max(axis=0)[self.cols])
            held = self._column_reversal_allowance = reversal_allowance(
                np.bincount(self.rows, minlength=len(reach)), reach, absolute_height=not self.endpoint_alignment)
        return held

    def _lowest_density_slope(self, density):
        """The lowest-layer physical density slope :meth:`mass_intensive` uses for ``density``."""
        means=density[:2]*self.source_dzw[:2,None]/self.source_dz[:2]
        if len(density)<2:
            return np.zeros(density.shape[1])
        slope=(means[1]-means[0])/(self.source_centres[1]-self.source_centres[0])
        slope=np.clip(slope,-2*means[0]/self.source_dz[0],2*means[0]/self.source_dz[0])
        return np.minimum(slope,means[0]/self.source_bottom_reach)

    def _reconcile_local_columns(self, values, result, target_integrated, before, raw, receipt=None):
        """Return displaced material in the lower part of its own target column.

        This is an opt-in domain correction, not a balance fix. The target
        column integral is the horizontal overlap of complete source columns.
        Unchanged one-donor columns are copied exactly. Positive products use
        a local scale (or deposit into empty support); signed products use a
        local additive correction. Support expands only when required to
        avoid withdrawing more material than the positive support contains.
        """
        nc=len(self.target_area)
        nl=len(self.target_dzw)
        expected=target_integrated/self.target_area
        counts=np.bincount(self.rows,minlength=nc)
        donors=np.full(nc,-1,dtype=np.int64)
        donors[self.rows]=self.cols
        overlap_area=np.zeros(nc)
        overlap_area[self.rows]=self.areas
        unchanged=(counts==1)&(donors>=0)
        safe=np.flatnonzero(unchanged)
        unchanged[safe]&=(overlap_area[safe]==self.target_area[safe])&(
            overlap_area[safe]==self.source_area[donors[safe]])
        safe=np.flatnonzero(unchanged)
        unchanged[safe]&=np.all(self.target_zgrid[:,safe]==self.source_zgrid[:,donors[safe]],axis=0)
        if not np.array_equal(self.source_dzw,self.target_dzw):
            unchanged[:]=False
        result[:,unchanged]=values[:,donors[unchanged]]
        column_raw=np.einsum('lc,l->c',result,self.target_dzw)
        delta=expected-column_raw
        delta[unchanged]=0.
        # Include one full source bottom layer and at least the declared
        # physical depth above either ground. No other horizontal column
        # supplies or receives the reconciled material.
        highest_source_bottom=np.full(nc,-np.inf)
        np.maximum.at(highest_source_bottom,self.rows,self.source_zgrid[1,self.cols])
        support_top=np.maximum(highest_source_bottom,
            self.target_zgrid[0]+self.domain_support_depth_m)
        support_counts=np.maximum(1,np.sum(self.target_zgrid[:-1]<support_top[None,:],axis=0))
        cumulative=np.cumsum(result*self.target_dzw[:,None],axis=0)
        columns=np.arange(nc)
        positive=np.all(values>=0)
        support_mass=cumulative[support_counts-1,columns]
        if positive:
            needs=support_mass+delta<0
            while np.any(needs):
                support_counts[needs]+=1
                if np.any(support_counts>nl):
                    raise ValueError('local positive-product domain reconciliation has insufficient column material')
                support_mass=cumulative[support_counts-1,columns]
                needs=support_mass+delta<0
        support=np.arange(nl)[:,None]<support_counts[None,:]
        thickness=np.sum(support*self.target_dzw[:,None],axis=0)
        if positive:
            nonzero=support_mass>0
            factor=np.ones(nc)
            factor[nonzero]=(support_mass[nonzero]+delta[nonzero])/support_mass[nonzero]
            result*=np.where(support,factor[None,:],1.)
            empty=~nonzero
            if np.any(delta[empty]<0):
                raise ValueError('local positive-product reconciliation cannot withdraw from empty support')
            result+=np.where(support&empty[None,:],(delta/thickness)[None,:],0.)
        else:
            result+=np.where(support,(delta/thickness)[None,:],0.)
        # Copy again so harmless arithmetic cannot alter the exact carry.
        result[:,unchanged]=values[:,donors[unchanged]]
        local_error=np.einsum('lc,l->c',result,self.target_dzw)-expected
        expected_abs=(self.overlap@np.sum(abs(values)*self.source_dzw[:,None],axis=0))/self.target_area
        arithmetic=128*np.finfo(float).eps*expected_abs
        if np.any(abs(local_error)>arithmetic*_GROSS_OVER_ROUNDOFF):   # a broken map, far beyond rounding
            raise ValueError('local target-column integral exceeds its bounded arithmetic allowance')
        if np.any(abs(local_error)>arithmetic):   # 0.7.4: above the 128 eps bound but within rounding scale: one line
            print('woof hex: moving region: a column integral of the height remap is above 128 eps of its size '
                  f'(largest {float(abs(local_error).max()):.3g}); recorded', flush=True)
        if positive and np.any(result<0):
            raise ValueError('local positive-product reconciliation produced negative material')
        if receipt is None:
            receipt={}
        receipt['domain']=dict(
            policy='local lower-column domain reconciliation',positive_product=bool(positive),
            source_total=float(before),absolute_height_total_before_reconciliation=float(raw),
            redistributed_total=float(before-raw),
            redistributed_abs_column_total=float(np.dot(abs(delta),self.target_area)),
            relative_to_source_abs_integral=float((before-raw)/self.totals(abs(values),source=True)[0])
                if np.any(values) else 0.,
            correction_columns=int(np.count_nonzero(delta)),
            unchanged_columns_carried_exactly=int(unchanged.sum()),
            support_depth_m=self.domain_support_depth_m,
            support_layers_max=int(support_counts[delta!=0].max()) if np.any(delta) else 0,
            target_column_integral_error_abs_max=float(abs(local_error).max()))
        return result

    def totals(self,values,*,source):
        areas=self.source_area if source else self.target_area
        dz=self.source_dzw if source else self.target_dzw
        return np.atleast_1d(np.einsum('lc,c,l->',np.asarray(values,dtype=np.float64),areas,dz))

    def conserved(self,values,density=None):
        exact=self.mass_intensive(values,density=density);actual=exact.astype(np.float32)
        before=self.totals(values,source=True);after=self.totals(actual,source=False)
        envelope=self.totals(abs(actual.astype(float)-exact),source=False)
        fp64=self.totals(exact,source=False)-before
        arithmetic=128*np.finfo(float).eps*self.totals(abs(exact),source=False)
        # A corrupted donor closure (areas off by a quarter, 2025 tests) is far beyond rounding and still refuses.
        if np.any(abs(fp64)>arithmetic*_GROSS_OVER_ROUNDOFF):
            raise ValueError('height remap FP64 integral exceeds its bounded arithmetic allowance')
        if np.any(abs(after-before)>(envelope+arithmetic)*_GROSS_OVER_ROUNDOFF):
            raise ValueError('height remap exceeds global measured cast accounting')
        if np.any(abs(fp64)>arithmetic) or np.any(abs(after-before)>envelope+arithmetic):   # 0.7.4: one line
            print('woof hex: moving region: the global integral of the height remap moved by '
                  f'{float(np.max(abs(after-before))):.3g} (fp64 {float(np.max(abs(fp64))):.3g}), above 128 eps; '
                  'recorded', flush=True)
        return actual,dict(before=before.tolist(),after=after.tolist(),absolute_error=(after-before).tolist(),
            rounding_envelope=envelope.tolist(),fp64_error=fp64.tolist(),
            terrain_domain_reconciliation=self.last_domain_reconciliation,
            positivity_roundoff=self.last_positivity_roundoff,
            accounting='whole-column global totals after vertical redistribution; includes nominal thickness')
