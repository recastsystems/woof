"""Incremental ocean ABI driver. Field arithmetic runs in the kernels of kernels/device.cu."""
from __future__ import annotations

import math

import numpy as np

from . import _gpu

_ZERO, _ONE = np.int32(0), np.int32(1)


class DeviceSurgeSolver:
    """Persistent finite-volume state on the caller's current device/stream.

    Initialization may synchronize to bound bathymetric wave speeds. Setters
    and step neither transfer fields nor synchronize. A configured velocity/
    surface-rise envelope chooses conservative fixed substeps; device counters
    report violations of CFL/positivity/finiteness at output cadence.
    """

    def __init__(self, grid, bathymetry, config):
        import cupy as cp
        from woof.ocean.interface import SurgeOutputs, validate_fields
        self.cp = cp
        grid.validate()
        validate_fields(bathymetry, grid)
        self.grid, self.bathymetry = grid, bathymetry
        self.device = cp.cuda.runtime.getDevice()
        self._inputs = {}
        for key, array in (("bed", bathymetry.elevation), ("wet", bathymetry.wet),
                           ("lat", grid.latitude), ("ca", grid.cosalpha), ("sa", grid.sinalpha)):
            self._inputs[key] = self._plane(array, key)
        allowed = {"dry", "manning", "initial_level", "boundary_level", "boundary_mask",
                   "reference_pressure", "cfl", "max_velocity", "max_surface_rise", "max_dt"}
        if set(config) - allowed:
            raise ValueError(f"unknown surge options: {sorted(set(config) - allowed)}")
        values = dict(dry=.001, manning=.025, initial_level=0., boundary_level=0.,
                      boundary_mask=15, reference_pressure=101325., cfl=.4,
                      max_velocity=100., max_surface_rise=100., max_dt=30.)
        values.update(config)
        if 'boundary_level' not in config:
            values['boundary_level'] = values['initial_level']
        if not all(math.isfinite(float(v)) for v in values.values()):
            raise ValueError("surge options must be finite scalars")
        if (values['dry'] <= 0 or values['manning'] < 0 or not 0 < values['cfl'] <= .45
                or values['max_velocity'] <= 0 or values['max_surface_rise'] < 0
                or values['max_dt'] <= 0 or int(values['boundary_mask']) != values['boundary_mask']
                or not 0 <= values['boundary_mask'] <= 15):
            raise ValueError("invalid surge wet/dry, friction, CFL, boundary or substep bounds")
        self.parameters = _gpu.record(
            _gpu.DEVICE_PARAMETERS, nx=grid.nx, ny=grid.ny, boundary_mask=int(values['boundary_mask']),
            dx=grid.dx, dy=grid.dy, **{n: values[n] for n in (
                'dry', 'manning', 'initial_level', 'boundary_level', 'reference_pressure', 'cfl')})
        # the face kernels are the standalone solver's; they read only the shape and the dry depth here
        self._base = _gpu.record(_gpu.PARAMETERS, nx=grid.nx, ny=grid.ny, dry=values['dry'])
        # Only the constructor reads this reduction. No bathymetric/forcing
        # inspection or reduction to the host occurs in set_* or step.
        if not bool(cp.isfinite(self._inputs['bed']).all().get()):
            raise ValueError("bathymetry contains nonfinite elevations")
        depth = float(cp.maximum(-self._inputs['bed'], 0).max().get())
        speed = values['max_velocity'] + math.sqrt(9.80665 * (
            depth + abs(values['initial_level']) + values['max_surface_rise']))
        n = grid.nx*grid.ny
        self._state = [cp.empty(n*16, cp.uint8) for _ in range(3)]
        self._flux = [cp.empty((grid.nx+1)*grid.ny*40, cp.uint8),
                      cp.empty(grid.nx*(grid.ny+1)*40, cp.uint8)]
        self._clock = cp.empty(80, cp.uint8)
        self._theta = cp.empty(grid.shape, cp.float32)
        self._stress = cp.empty((3, *grid.shape), cp.float32)
        self._spacing = [cp.empty(grid.shape, cp.float32) for _ in range(2)]
        self._zero = cp.zeros(grid.shape, cp.float32)
        self.diagnostics = cp.zeros(4, cp.int32)  # nonfinite, negative depth, CFL, invalid forcing
        self._outputs = SurgeOutputs(cp.empty(grid.shape, cp.float32), cp.empty(grid.shape, cp.float32))
        self.forcing = self.waves = None
        self._launch = _gpu.kernels("device.cu")
        self._launch("device_metric", n, (self.parameters, self._planes(), self._plane(grid.longitude, "lon")))
        narrow = [float(a.min().get()) for a in self._spacing]
        self.internal_dt = min(values['max_dt'], values['cfl'] / (speed*sum(1/width for width in narrow)))
        self._launch("device_init", n, (self.parameters, self._planes()))

    def _plane(self, array, name):
        from woof.ocean.interface import validate_plane
        validate_plane(array, self.grid.shape, name)
        pointer = array.__cuda_array_interface__['data'][0]
        attributes = self.cp.cuda.runtime.pointerGetAttributes(pointer)
        device = attributes.device if hasattr(attributes, 'device') else attributes['device']
        if device != self.device:
            raise ValueError(f"{name} belongs to another CUDA device")
        # Binding by pointer avoids CUDA-array-interface stream synchronization
        # performed by generic array conversion. Caller owns stream ordering.
        memory = self.cp.cuda.UnownedMemory(pointer, self.grid.nx*self.grid.ny*4, array)
        return self.cp.ndarray(self.grid.shape, self.cp.float32,
                               memptr=self.cp.cuda.MemoryPointer(memory, 0))

    @property
    def outputs(self):
        return self._outputs

    def set_forcing(self, forcing):
        from woof.ocean.interface import validate_fields
        validate_fields(forcing, self.grid)
        bound = {k: self._plane(getattr(forcing, k), k) for k in ('psfc', 'tau_x', 'tau_y')}
        self._inputs.update(bound)
        self.forcing = forcing

    def set_waves(self, waves):
        from woof.ocean.interface import validate_fields
        validate_fields(waves, self.grid)
        bound = {k: self._plane(getattr(waves, k), k) for k in ('hs', 'tp', 'direction')}
        self._inputs.update(bound)
        self.waves = waves

    def _planes(self):
        """Device addresses of every bound plane; the structure is copied at each launch."""
        names = ('bed', 'wet', 'lat', 'ca', 'sa', 'psfc', 'tau_x', 'tau_y', 'hs', 'tp', 'direction')
        arrays = [self._inputs.get(k, self._zero) for k in names] + self._state + self._flux + [
            self._clock, self._theta, self._stress, self.outputs.eta, self.outputs.inundation,
            self.diagnostics] + self._spacing
        return _gpu.record(_gpu.DEVICE_PLANES, **{n: a.data.ptr for n, a in zip(_gpu.PLANES, arrays)})

    def step(self, dt):
        if self.forcing is None:
            raise RuntimeError("set_forcing must precede surge stepping")
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("surge dt must be finite and positive")
        pieces = math.ceil(dt/self.internal_dt)
        if pieces > 2147483647:
            raise ValueError("surge interval exceeds native substep counter capacity")
        if self.cp.cuda.runtime.getDevice() != self.device:
            raise ValueError("surge solver must be used on its creation device")
        self._launch("device_clock", 1, (self._clock, np.float32(dt/pieces)), 1)
        # A step writes its result into the third state; exchanging the two buffers replaces a copy.
        here = self._planes()
        self._state[0], self._state[2] = self._state[2], self._state[0]
        there = self._planes()
        self._state[0], self._state[2] = self._state[2], self._state[0]
        for _ in range(pieces):
            self._substep(here)
            here, there = there, here
            self._state[0], self._state[2] = self._state[2], self._state[0]

    def _substep(self, planes):
        launch, p, base, bed = self._launch, self.parameters, self._base, self._inputs['bed']
        nx, ny = self.grid.nx, self.grid.ny
        cells, faces_x, faces_y = nx*ny, (nx+1)*ny, nx*(ny+1)
        state, first, second = self._state
        xf, yf = self._flux
        clock, theta = self._clock, self._theta
        for stage, u, out in ((_ZERO, state, first), (_ONE, first, second)):
            launch("device_stress", cells, (p, planes, u))
            launch("faces", faces_x, (base, u, bed, None, None, None, clock, xf, _ZERO, stage, None))
            launch("faces", faces_y, (base, u, bed, None, None, None, clock, yf, _ONE, stage, None))
            launch("device_boundary", 2*(nx+ny), (p, planes, u))
            launch("device_draining", cells, (p, planes, u))
            launch("limit_faces", faces_x, (base, xf, theta, clock, _ZERO))
            launch("limit_faces", faces_y, (base, yf, theta, clock, _ONE))
            launch("device_advance", cells, (p, planes, u, out, stage))


def create_solver(grid, bathymetry, *, config=None):
    """Construct gpuwm.ocean.device/v1 surge state on the current CUDA device."""
    return DeviceSurgeSolver(grid, bathymetry, config or {})
