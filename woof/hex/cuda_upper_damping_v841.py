"""Device upper damping at the native tendency and viscosity sites."""
import numpy as np
from .cuda_fp32 import CUDA_FTZ_HELPERS
_CUDA_SOURCE=CUDA_FTZ_HELPERS+r'''
extern "C" __global__ void upper_cam_f32(const int nl,const int nc,const int solved,const int levels,const float length,const float coefficient,float *values) {
 int index=blockDim.x*blockIdx.x+threadIdx.x;if(index>=nl*nc)return;
 int k=index/nc;if(index%nc>=solved || k<nl-levels)return;
 float base=mpas_mul(mpas_mul(mpas_mul(4.0f,2.0833f),length),coefficient);
 float floor=mpas_mul(base,mpas_sub(1.0f,mpas_div(float(nl-1-k),float(levels))));
 values[index]=mpas_max(values[index],floor);
}
extern "C" __global__ void upper_rayleigh_f32(const int nl,const int ne,const int solved,const int levels,const float days,float *tendency,const float *rho,const float *velocity) {
 int index=blockDim.x*blockIdx.x+threadIdx.x;if(index>=nl*ne)return;
 int k=index/ne;if(index%ne>=solved || k<nl-levels)return;
 float inverse=mpas_div(1.0f,mpas_mul(float(levels),mpas_mul(days,86400.0f)));
 float coefficient=mpas_mul(float(k-(nl-levels)+1),inverse);
 tendency[index]=mpas_sub(tendency[index],mpas_mul(mpas_mul(rho[index],velocity[index]),coefficient));
}
'''


def _launch(name,values,cache,levels,scalar,solved,extra=()):
    from .cuda_backend import require_resident_array
    values=require_resident_array("upper damping field",values,dtype=np.float32)
    if values.ndim!=2:raise ValueError("upper damping requires a level-major matrix")
    nl,nc=values.shape
    if type(levels) is not int or not 1<=levels<=nl:raise ValueError("damping level count must lie in 1..nVertLevels")
    count=nc if solved is None else solved
    if type(count) is not int or not 0<=count<=nc:raise ValueError("upper damping solve count must lie inside the field")
    for value in extra:
        field=require_resident_array("upper damping input",value,dtype=np.float32)
        if field.shape!=values.shape:raise ValueError("upper damping input shape differs from tendency")
    if any(not np.isfinite(value) for value in scalar):raise ValueError("upper damping parameters must be finite")
    kernel=cache.raw_kernel(name,_CUDA_SOURCE,module_key="hexcore.cuda_upper_damping_v841")
    kernel(((values.size+127)//128,),(128,),
        (np.int32(nl),np.int32(nc),np.int32(count),np.int32(levels),*scalar,values,*extra))


def apply_cam_floor_cuda(values,*,length,coefficient,levels=4,solved=None,cache):
    if not np.isfinite(length) or length<=0 or not np.isfinite(coefficient) or coefficient<0:
        raise ValueError("CAM damping requires positive length and nonnegative coefficient")
    _launch("upper_cam_f32",values,cache,levels,(np.float32(length),np.float32(coefficient)),solved)
    return values


def apply_rayleigh_u_cuda(tendency,rho,velocity,*,levels=6,days=5.0,solved=None,cache):
    if not np.isfinite(days) or days<=0:raise ValueError("Rayleigh damping requires a finite positive timescale")
    _launch("upper_rayleigh_f32",tendency,cache,levels,(np.float32(days),),solved,(rho,velocity))
    return tendency


#: Width of the latitude bands the eddy sponge takes its zonal means over (degrees).
EDDY_BAND_DEGREES = 2.0
#: The band sums' integer units: weights in hectares, winds in 1/4096 m/s, winds clipped to +-2,000 m/s.  A band of a
#: 240 km mesh (dcEdge*dvEdge about 3.4e6 ha) and a 3 km mesh (500 ha, 3e5 edges a band) both stay below 1e16,
#: three orders under the int64 limit.
EDDY_WEIGHT_UNIT_M2 = 1.0e4
EDDY_WIND_SCALE = 4096.0
EDDY_WIND_LIMIT = 2000.0
#: Latitudes in the band sums, radians in units of 2**-22 (1.5 m on the sphere): under the wind's own integer range.
EDDY_LATITUDE_SCALE = 4194304.0
#: Interpolation shares in the band sums, units of 2**-20.
EDDY_SHARE_SCALE = 1048576.0


class EddyZonalBands:
    """Latitude bands of a global mesh's owned edges, fixed for the run, and deterministic band means.

    The eddy sponge relaxes the wind of the top levels toward its own zonal mean, so it removes the waves near the
    lid (tides, planetary and gravity waves that a rigid lid reflects) and leaves the zonal-mean flow alone: a
    Rayleigh layer toward zero also brakes the mean jet, which is a spurious angular-momentum sink (Shepherd,
    Semeniuk and Koshyk 1996, JGR 101; Shepherd and Shaw 2004, JAS 61).  The band of an edge is its latitude in
    ``EDDY_BAND_DEGREES`` rows; a band mean is the dcEdge*dvEdge-weighted mean of the edges' eastward and northward
    wind (normal and tangential velocity rotated by angleEdge).

    THE BREAKAGE THIS PREVENTS (21 Dec 2026): the mean was held constant across each band, so the jet's own change
    with latitude inside a band was damped as if it were an eddy, and the top wind was pulled toward a staircase with
    a riser every 222 km.  On the 120 km globe with the zonal-mean wind of a real start (18 Dec 2026, 29 km, -25 to
    +53 m/s), a flow with no eddy in it at all, up to 3.2 m/s was called an eddy.  :meth:`at_edges` therefore reads
    the mean at each edge's own latitude: linear between the bands' mean latitudes, and to zero at the poles, where a
    zonal flow is zero.  The node values are solved (``node_values``) so that this line has each band's own mean: with
    the band means themselves as node values it lies below every peak, and the sponge wore the same jet down by up to
    0.21 m/s a day (2 m/s in 10 days).  The same flow now leaves 0.14 m/s at most, and no band mean moves.

    The sums are exact: each edge's weight is
    dcEdge*dvEdge in whole hectares and its wind is held in 1/4096 m/s, both as 64-bit integers, so a band sum does
    not depend on the order its edges are added in, and a split mesh's ranks get the one-card means word for word.
    ``reducer`` (one host call per stage: a rank's per-band integer sums in, the sums over every rank out) is
    required on a split mesh.
    """

    def __init__(self, mesh, *, cp, owned_edges=None, reducer=None, band_degrees=EDDY_BAND_DEGREES):
        lat = cp.asarray(mesh.lat_edge, dtype=cp.float64)
        n_edges = int(lat.size)
        owned = n_edges if owned_edges is None else int(owned_edges)
        if not 0 < owned <= n_edges:
            raise ValueError("eddy sponge owned-edge count must lie in 1..nEdges")
        bands = int(round(180.0 / float(band_degrees)))
        band = cp.clip(cp.floor((cp.degrees(lat) + 90.0) / float(band_degrees)).astype(cp.int64), 0, bands - 1)
        owned_band = band[:owned]
        self.cp, self.bands, self.owned, self.reducer = cp, bands, owned, reducer
        self.band = band
        self.order = cp.argsort(owned_band)
        counts = cp.bincount(owned_band, minlength=bands)
        self.ends = cp.cumsum(counts)
        self.starts = self.ends - counts
        weight = cp.asarray(mesh.dc_edge, dtype=cp.float64) * cp.asarray(mesh.dv_edge, dtype=cp.float64)
        self.weight = cp.maximum(cp.rint(weight / EDDY_WEIGHT_UNIT_M2), 1).astype(cp.int64)[:owned][self.order]
        angle = cp.asarray(mesh.angle_edge, dtype=cp.float64)
        self.cos = cp.cos(angle).astype(cp.float32)
        self.sin = cp.sin(angle).astype(cp.float32)
        self.weight_sum = self._reduce(self._band_sums(self.weight[None, :])).astype(cp.float64) * EDDY_WIND_SCALE
        if not bool(cp.all(self.weight_sum > 0)):
            raise ValueError("the eddy sponge needs every latitude band to hold edges: a global mesh")
        # Each band's mean latitude, by the same exact sums, so a split mesh's ranks hold the one-card words.
        rows = cp.rint(lat[:owned] * EDDY_LATITUDE_SCALE).astype(cp.int64)[self.order]
        centre = (self._reduce(self._band_sums((rows * self.weight)[None, :])).astype(cp.float64)
                  / (self.weight_sum / EDDY_WIND_SCALE) / EDDY_LATITUDE_SCALE).reshape(-1)
        pole = cp.asarray([0.5 * np.pi], dtype=cp.float64)
        nodes = cp.concatenate((-pole, centre, pole))
        self.below = cp.clip(cp.searchsorted(nodes, lat, side="right") - 1, 0, bands)
        self.above_share = cp.clip((lat - nodes[self.below]) / (nodes[self.below + 1] - nodes[self.below]), 0.0, 1.0)
        # band means -> node values: the inverse of (node value -> mean of the line over the band), three diagonals
        below, share = self.below[:owned][self.order], self.above_share[:owned][self.order]
        first = below == owned_band[self.order]
        high = cp.rint(share * EDDY_SHARE_SCALE).astype(cp.int64) * self.weight
        low = self.weight * int(EDDY_SHARE_SCALE) - high
        rows = cp.stack((cp.where(first, low, 0), cp.where(first, high, low), cp.where(first, 0, high)))
        rows = cp.asnumpy(self._reduce(self._band_sums(rows))).astype(np.float64)
        rows /= rows.sum(axis=0)
        matrix = np.diag(rows[1]) + np.diag(rows[0, 1:], -1) + np.diag(rows[2, :-1], 1)
        self.node_values = cp.asarray(np.linalg.inv(matrix).T)

    def _band_sums(self, values):
        cp = self.cp
        prefix = cp.concatenate((cp.zeros((values.shape[0], 1), dtype=cp.int64), cp.cumsum(values, axis=1)), axis=1)
        return prefix[:, self.ends] - prefix[:, self.starts]

    def _reduce(self, sums):
        if self.reducer is None:
            return sums
        return self.cp.asarray(self.reducer(self.cp.asnumpy(sums)), dtype=self.cp.int64)

    def zonal_means(self, east, north):
        """(levels, nEdges) eastward and northward wind -> two (levels, bands) float64 band means."""
        cp = self.cp
        levels = east.shape[0]
        stacked = cp.concatenate((east[:, :self.owned], north[:, :self.owned]), axis=0).astype(cp.float64)
        wind = cp.rint(cp.clip(stacked, -EDDY_WIND_LIMIT, EDDY_WIND_LIMIT) * EDDY_WIND_SCALE).astype(cp.int64)
        sums = self._reduce(self._band_sums(wind[:, self.order] * self.weight[None, :]))
        means = sums.astype(cp.float64) / self.weight_sum
        return means[:levels], means[levels:]

    def at_edges(self, means):
        """(levels, bands) band means -> (levels, nEdges): the zonal mean at every edge's own latitude."""
        cp = self.cp
        zero = cp.zeros((means.shape[0], 1), dtype=cp.float64)
        nodes = cp.concatenate((zero, means @ self.node_values, zero), axis=1)
        return nodes[:, self.below] * (1.0 - self.above_share) + nodes[:, self.below + 1] * self.above_share


def apply_rayleigh_eddy_cuda(tendency, rho, normal, tangential, *, bands, levels, days, solved=None):
    """tend_ru -= rho_edge * (u - u_zonal_mean) * c(k) on the top ``levels`` levels, c rising linearly to 1/days.

    ``u_zonal_mean`` is the edge-normal component of the zonal-mean wind vector at the edge's latitude.  The ramp is MPAS-A v8.4's own
    Rayleigh ramp (config_number_rayleigh_damp_u_levels), applied to the departure from the zonal mean instead of
    to the whole wind.
    """
    cp = bands.cp
    if not np.isfinite(days) or days <= 0:
        raise ValueError("the eddy sponge requires a finite positive timescale")
    nl, ne = tendency.shape
    if type(levels) is not int or not 1 <= levels <= nl:
        raise ValueError("eddy sponge level count must lie in 1..nVertLevels")
    count = ne if solved is None else int(solved)
    k0 = nl - levels
    un = normal[k0:]
    vt = tangential[k0:]
    east = un * bands.cos - vt * bands.sin
    north = un * bands.sin + vt * bands.cos
    mean_east, mean_north = bands.zonal_means(east, north)
    reference = (bands.at_edges(mean_east) * bands.cos + bands.at_edges(mean_north) * bands.sin).astype(cp.float32)
    coefficient = ((cp.arange(levels, dtype=cp.float64) + 1.0) / (levels * float(days) * 86400.0)).astype(cp.float32)
    tendency[k0:, :count] -= rho[k0:, :count] * (un[:, :count] - reference[:, :count]) * coefficient[:, None]
    return tendency
