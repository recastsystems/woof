"""Correct mode, finding WB1: book the cloud water Thompson settles out.

THE DEFECT.  Thompson's cloud-water sedimentation (``mp_thompson`` in WRF
v4.6.1, the same routine MPAS-A v8.4.2 runs; ``kernels/thompson.cu``
``thompson_cloud_sediment*``) moves droplets down and out of the lowest
level, and the water that leaves the column is booked nowhere: not in
RAINNC, not in the land surface, not in the atmosphere.  The routine
computes the flux and then drops it, while every other flux through the
surface is booked, so the water vanishes from the model's budget.

THE CORRECTION (``physics.mode = "correct"``, the 2.9.0 default;
``RunConfig.thompson_cloud_surface_booking``).  The settled water is booked
in its own accumulated total, ``CLOUDNC`` (mm), with the per-call amount in
``CLOUDNCV``.  Rain is NOT changed: WRF, UFS and MPAS all keep settled cloud
out of their precipitation totals, and adding it to rain was refuted when
the MPAS port of this fix was reviewed (the finding is class B for "add it
to rain" and class A for "recorded nowhere").  The land surface is not
wetted either (fog drip needs its own observation A/B).  So the atmosphere,
the rain and every prognostic word are bit-identical between the two modes;
only the booked total exists in one of them.

HOW.  The frozen kernels are not touched.  The cloud fallout kernel changes
nothing but ``qc``, and converts its flux divergence back to a mixing-ratio
tendency with its own density, ``0.622 p / (287.04 T (max(qv, 1e-10) +
0.622))``, formed from the temperature, pressure and vapour it is handed and
does not change.  The column water on that density, summed over the column
before and after the launch, therefore differs by exactly the flux out of
the lowest level times the step, which is the amount WB1 books.  Columns in
the specified-zone ring, which WRF's clipped microphysics tiles never touch
(the ring guard restores them after the call), book nothing.

AEROSOL-AWARE THOMPSON (``mp_physics = 28``, the HRRR suite's scheme).  Its
cloud fallout (``kernels/thompson_aerosol_sed.cu``,
``launch_aa_cloud_sedimentation``) drops the same flux: "cloud mass and number
leaving level kts are simply DISCARDED".  There the fallout does not move
``qc``; it adds its flux divergence to WRF's running accumulator ``qcten``
(per second), converted with the same refreshed density formed from the same
temperature, pressure and vapour, and the terminal apply adds ``qcten*DT``
once.  So the column sum of ``qcten`` on that density, before minus after
the launch, times the step, is again exactly the flux out of the lowest level
times the step (:func:`book_settled_cloud_tendency`).  Measured on 64 fog
columns before this existed: 0.018 kg m-2 per hour left through the ground,
booked nowhere.
"""

from __future__ import annotations

try:  # pragma: no cover - import guard mirrors the other core modules
    import cupy as cp
except ImportError:  # pragma: no cover
    cp = None

#: The scratch slots the correction keeps: the accumulated total and the
#: per-call amount (mm = kg m-2), surface-shaped.
CLOUDNC_SLOT = "mp_cloudnc"
CLOUDNCV_SLOT = "mp_cloudncv"



_FAST_CLOUD_BOOKING_SRC = r"""
extern "C" __global__ void thompson_cloud_column_water_fast(
    const float* __restrict__ qc,
    const float* __restrict__ temperature,
    const float* __restrict__ pressure,
    const float* __restrict__ qv,
    const float* __restrict__ dz,
    float* __restrict__ out,
    int nz, int ny, int nx)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = ny * nx;
    if (col >= stride) return;
    float acc = 0.0f;
    for (int k = 0; k < nz; ++k) {
        const size_t idx = (size_t)k * stride + col;
        const float q = qc[idx];
        if (q != 0.0f) {
            const float qvk = fmaxf(1.0e-10f, qv[idx]);
            const float rho = (0.622f * pressure[idx])
                / (287.04f * temperature[idx] * (qvk + 0.622f));
            acc = fmaf(q * rho, dz[idx], acc);
        }
    }
    out[col] = acc;
}

extern "C" __global__ void thompson_book_settled_cloud_fast(
    const float* __restrict__ before,
    const float* __restrict__ qc,
    const float* __restrict__ temperature,
    const float* __restrict__ pressure,
    const float* __restrict__ qv,
    const float* __restrict__ dz,
    const float* __restrict__ dt_ptr,
    float* __restrict__ cloudnc,
    float* __restrict__ cloudncv,
    int nz, int ny, int nx,
    int j0, int j1, int i0, int i1)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = ny * nx;
    if (col >= stride) return;
    const int j = col / nx;
    const int i = col - j * nx;
    if (j < j0 || j >= j1 || i < i0 || i >= i1) {
        cloudncv[col] = 0.0f;
        return;
    }
    float acc = 0.0f;
    for (int k = 0; k < nz; ++k) {
        const size_t idx = (size_t)k * stride + col;
        const float q = qc[idx];
        if (q != 0.0f) {
            const float qvk = fmaxf(1.0e-10f, qv[idx]);
            const float rho = (0.622f * pressure[idx])
                / (287.04f * temperature[idx] * (qvk + 0.622f));
            acc = fmaf(q * rho, dz[idx], acc);
        }
    }
    float settled = before[col] - acc;
    if (dt_ptr != nullptr) settled *= dt_ptr[0];
    cloudncv[col] = settled;
    cloudnc[col] += settled;
}
"""

_FAST_CB_MOD: dict = {}


def _fast_cb_kernels():
    dev = int(cp.cuda.Device().id)
    mod = _FAST_CB_MOD.get(dev)
    if mod is None:
        mod = cp.RawModule(code=_FAST_CLOUD_BOOKING_SRC, options=("-std=c++14",))
        from woof.certify.kernel_manifest import record_module
        record_module("woof.core.thompson_cloud_booking:fast", source=_FAST_CLOUD_BOOKING_SRC,
                      options=("-std=c++14",), module=mod)
        _FAST_CB_MOD[dev] = mod
    return mod.get_function("thompson_cloud_column_water_fast"), mod.get_function("thompson_book_settled_cloud_fast")


def _interior_box(state, cfg, ny: int, nx: int):
    """The ``[j0, j1) x [i0, i1)`` box :func:`_book` books in: everything but the
    specified-zone ring of width ``spec_zone`` (woof.core.microphysics._ring_guard_slices),
    or the whole domain when that guard does not apply."""
    from woof.core.microphysics import _ring_guard_slices
    if not _ring_guard_slices(state, cfg):
        return 0, ny, 0, nx
    sz = int(cfg.spec_zone)
    return sz, ny - sz, sz, nx - sz


def _fast_booking() -> bool:
    """WOOF_THOMPSON_F32 (3.0.12): the booking's column sums in binary32, one kernel each.

    Routed lazily through :func:`woof.core.thompson_f32.enabled` so strict numerics,
    WRF-exact, and the adjoint tape refuse it cleanly even when called directly.
    """
    from woof.core import thompson_f32
    return thompson_f32.enabled()


def cloud_column_water(qc, temperature, pressure, qv, dz, *, xp=None, out=None):
    """Column cloud water (kg m-2, float64) on the fallout kernel's density.

    ``qc``, ``temperature``, ``pressure``, ``qv`` and ``dz`` are the
    ``(nz, ny, nx)`` arrays the fallout launch reads.
    """
    xp = cp if xp is None else xp
    if xp is cp and cp is not None and _fast_booking():
        nz, ny, nx = qc.shape
        res = cp.empty((ny, nx), dtype=cp.float32) if out is None else out
        k_ccw, _ = _fast_cb_kernels()
        ncol = ny * nx
        k_ccw(((ncol + 255) // 256,), (256,),
              (qc, temperature, pressure, qv, dz, res,
               cp.int32(nz), cp.int32(ny), cp.int32(nx)))
        return res
    f32 = xp.float32
    qvk = xp.maximum(f32(1.0e-10), qv)
    density = (f32(0.622) * pressure
               / (f32(287.04) * temperature * (qvk + f32(0.622))))
    return (qc.astype(xp.float64) * density.astype(xp.float64)
            * dz.astype(xp.float64)).sum(axis=0)


def book_settled_cloud(state, cfg, before, qc, temperature, pressure, qv,
                       dz, *, xp=None):
    """Accumulate the water the fallout launch took out of each column.

    ``before`` is :func:`cloud_column_water` taken immediately before the
    launch on the same arrays.  Returns ``(cloudnc, cloudncv)``.
    """
    xp = cp if xp is None else xp
    if xp is cp and cp is not None and _fast_booking():
        nz, ny, nx = qc.shape
        j0, j1, i0, i1 = _interior_box(state, cfg, ny, nx)
        cloudncv = state.scratch((ny, nx), "mp_cloudncv")
        cloudnc = state.scratch((ny, nx), "mp_cloudnc")
        _, k_book = _fast_cb_kernels()
        ncol = ny * nx
        k_book(((ncol + 255) // 256,), (256,),
               (before, qc, temperature, pressure, qv, dz,
                cp.uint64(0), cloudnc, cloudncv,
                cp.int32(nz), cp.int32(ny), cp.int32(nx),
                cp.int32(j0), cp.int32(j1), cp.int32(i0), cp.int32(i1)))
        return cloudnc, cloudncv
    after = cloud_column_water(qc, temperature, pressure, qv, dz, xp=xp)
    return _book(state, cfg, (before - after).astype(xp.float32))


def book_settled_cloud_tendency(state, cfg, before, qcten, dt, temperature,
                                pressure, qv, dz, *, xp=None, dt_dev=None):
    """Accumulate the water the ``mp_physics = 28`` fallout took out.

    ``before`` is :func:`cloud_column_water` of the running cloud tendency
    ``qcten`` (kg kg-1 s-1) taken immediately before
    ``launch_aa_cloud_sedimentation`` on the same arrays; the launch adds its
    flux divergence to ``qcten`` and the terminal apply adds ``qcten*dt`` to
    the cloud once, so ``(before - after) * dt`` is the column water the
    fallout removed (kg m-2).  Returns ``(cloudnc, cloudncv)``.
    """
    xp = cp if xp is None else xp
    if xp is cp and cp is not None and _fast_booking():
        nz, ny, nx = qcten.shape
        j0, j1, i0, i1 = _interior_box(state, cfg, ny, nx)
        cloudncv = state.scratch((ny, nx), "mp_cloudncv")
        cloudnc = state.scratch((ny, nx), "mp_cloudnc")
        if dt_dev is None:
            dt_dev = cp.asarray([dt], dtype=cp.float32)
        _, k_book = _fast_cb_kernels()
        ncol = ny * nx
        k_book(((ncol + 255) // 256,), (256,),
               (before, qcten, temperature, pressure, qv, dz,
                dt_dev, cloudnc, cloudncv,
                cp.int32(nz), cp.int32(ny), cp.int32(nx),
                cp.int32(j0), cp.int32(j1), cp.int32(i0), cp.int32(i1)))
        return cloudnc, cloudncv
    after = cloud_column_water(qcten, temperature, pressure, qv, dz, xp=xp)
    return _book(state, cfg, ((before - after) * float(dt)).astype(xp.float32))


def _book(state, cfg, settled):
    """Zero the specified-zone ring and add ``settled`` to the pair."""
    from woof.core.microphysics import _ring_guard_slices
    slices = _ring_guard_slices(state, cfg)
    if slices:
        for slc in slices:
            settled[slc] = 0
    shape = settled.shape
    cloudncv = state.scratch(shape, CLOUDNCV_SLOT)
    cloudnc = state.scratch(shape, CLOUDNC_SLOT)
    cloudncv[...] = settled
    cloudnc += settled
    return cloudnc, cloudncv


__all__ = ["CLOUDNCV_SLOT", "CLOUDNC_SLOT", "book_settled_cloud",
           "book_settled_cloud_tendency", "cloud_column_water"]
