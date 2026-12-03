"""assemble_prognostic_state is vectorised and gives hex 0.6.2's words.

Up to 0.6.2 the hydrostatic iteration and the initial vertical momentum
ran pure-Python loops over every cell, level and edge slot (31 s at
40,962 cells and 127 s at 163,842 cells with 55 levels on one host;
linear in cells).  The vectorised code must give every output word the
loops gave, raise the same first failure, and do so whichever float64
``power`` NumPy dispatches to.  The 0.6.2 functions are kept below,
verbatim, as the reference.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import woof.hex.initialization as init
from woof.hex.errors import ConfigurationRefusal

# Names the verbatim 0.6.2 reference reads from the module it lived in.
_mesh_array = init._mesh_array
_refuse = init._refuse
VerticalGrid = init.VerticalGrid
ModelLevelFields = init.ModelLevelFields
FloatArray = init.FloatArray
Literal = init.Literal
Sequence = init.Sequence
PrognosticState = init.PrognosticState
StateAssembly = init.StateAssembly
StateAssemblyDiagnostics = init.StateAssemblyDiagnostics
GRAVITY = init.GRAVITY
DRY_AIR_GAS_CONSTANT = init.DRY_AIR_GAS_CONSTANT
WATER_VAPOR_GAS_CONSTANT = init.WATER_VAPOR_GAS_CONSTANT
DRY_AIR_CP = init.DRY_AIR_CP
DRY_AIR_CV = init.DRY_AIR_CV
REFERENCE_PRESSURE = init.REFERENCE_PRESSURE
MOIST_THETA_FACTOR = init.MOIST_THETA_FACTOR
REFERENCE_TEMPERATURE = init.REFERENCE_TEMPERATURE


# ---- hex 0.6.2 src/hexcore/initialization.py, verbatim but for the names ----
def _reference_vertical_momentum(
    mesh: object,
    vertical: VerticalGrid,
    rho_u: FloatArray,
) -> FloatArray:
    """Transcribe the order-two ``zb``/``rw`` branch at lines 3337-3387/4955-4993."""

    zgrid = np.asarray(vertical.zgrid)
    zz = np.asarray(vertical.zz)
    n_levels, n_cells = zz.shape
    n_edges = rho_u.shape[1]
    cells_on_edge = _mesh_array(mesh, "cellsOnEdge").astype(np.int64, copy=False)
    edges_on_cell = _mesh_array(mesh, "edgesOnCell").astype(np.int64, copy=False)
    n_edges_on_cell = _mesh_array(mesh, "nEdgesOnCell").astype(np.int64, copy=False)
    dv_edge = _mesh_array(mesh, "dvEdge").astype(np.float64, copy=False)
    area_cell = _mesh_array(mesh, "areaCell").astype(np.float64, copy=False)
    if cells_on_edge.shape != (n_edges, 2) or np.any(cells_on_edge < 0):
        _refuse(
            "regional_boundary_metrics",
            "boundary edge",
            "initial vertical momentum needs two valid cells per edge",
            "a closed global mesh",
        )

    zb = np.empty((n_levels + 1, 2, n_edges), dtype=np.result_type(zgrid, rho_u))
    for edge, (cell0, cell1) in enumerate(cells_on_edge):
        z_edge = 0.5 * (zgrid[:, cell0] + zgrid[:, cell1])
        zb[:, 0, edge] = (z_edge - zgrid[:, cell0]) * dv_edge[edge] / area_cell[cell0]
        zb[:, 1, edge] = (z_edge - zgrid[:, cell1]) * dv_edge[edge] / area_cell[cell1]

    rho_w = np.zeros((n_levels + 1, n_cells), dtype=np.result_type(zgrid, rho_u))
    for cell in range(n_cells):
        for slot in range(int(n_edges_on_cell[cell])):
            edge = int(edges_on_cell[cell, slot])
            if edge < 0 or edge >= n_edges:
                raise ValueError(f"edgesOnCell has invalid used edge {edge}")
            side = 0 if cell == cells_on_edge[edge, 0] else 1
            if cell != cells_on_edge[edge, side]:
                raise ValueError("edgesOnCell and cellsOnEdge are not reciprocal")
            for level in range(1, n_levels):
                flux = (
                    vertical.fzm[level] * rho_u[level, edge]
                    + vertical.fzp[level] * rho_u[level - 1, edge]
                )
                metric = (
                    vertical.fzm[level] * zz[level, cell]
                    + vertical.fzp[level] * zz[level - 1, cell]
                )
                contribution = metric * zb[level, side, edge] * flux
                rho_w[level, cell] += -contribution if side == 0 else contribution
    return rho_w


def _reference_assemble(
    mesh: object,
    vertical: VerticalGrid,
    fields: ModelLevelFields,
    *,
    scalar_names: Sequence[str] = ("qv",),
    hydrostatic_mode: Literal["mpas_v8.2.3"] = "mpas_v8.2.3",
    config_theta_adv_order: int = 2,
    hydrostatic_tolerance: float = 1.0e-4,
    hydrostatic_max_iterations: int = 30,
) -> StateAssembly:
    """Build coupled MPAS prognostics through the frozen moist hydrostatic path."""

    if hydrostatic_mode != "mpas_v8.2.3":
        _refuse(
            "hydrostatic_mode",
            hydrostatic_mode,
            "only the frozen MPAS v8.2.3 moist hydrostatic relation is authoritative",
            "hydrostatic_mode='mpas_v8.2.3'",
        )
    if config_theta_adv_order != 2:
        _refuse(
            "config_theta_adv_order",
            config_theta_adv_order,
            "order-three/four initial omega requires deriv_two metrics not yet in this port contract",
            "config_theta_adv_order=2",
        )
    if hydrostatic_tolerance <= 0.0:
        _refuse(
            "hydrostatic_tolerance",
            hydrostatic_tolerance,
            "the convergence tolerance must be positive",
            "hydrostatic_tolerance=1.0e-4",
        )
    if hydrostatic_max_iterations < 1:
        _refuse(
            "hydrostatic_max_iterations",
            hydrostatic_max_iterations,
            "at least one pressure-density iteration is required",
            "hydrostatic_max_iterations=30",
        )

    pressure_input = np.asarray(fields.pressure, dtype=np.float64)
    temperature_input = np.asarray(fields.temperature, dtype=np.float64)
    qv = np.asarray(fields.water_vapor_mixing_ratio, dtype=np.float64)
    if pressure_input.shape != temperature_input.shape or qv.shape != pressure_input.shape:
        raise ValueError("model pressure, temperature, and qv shapes must match")
    n_levels, n_cells = pressure_input.shape
    n_edges = int(_mesh_array(mesh, "cellsOnEdge").shape[0])
    if n_levels != vertical.n_vert_levels or vertical.zz.shape != pressure_input.shape:
        raise ValueError("model fields and VerticalGrid dimensions disagree")
    if fields.edge_normal_wind.shape != (n_levels, n_edges):
        raise ValueError(
            f"edge_normal_wind shape {fields.edge_normal_wind.shape} != {(n_levels, n_edges)}"
        )
    if np.any(pressure_input <= 0.0) or np.any(temperature_input <= 0.0):
        raise ValueError("pressure and absolute temperature must be positive")
    if np.any(qv < 0.0) or not np.all(np.isfinite(qv)):
        raise ValueError("water-vapor mixing ratio must be finite and non-negative")

    scalar_names_tuple = tuple(str(name) for name in scalar_names)
    if len(set(scalar_names_tuple)) != len(scalar_names_tuple):
        raise ValueError("scalar_names must be unique")
    if "qv" not in scalar_names_tuple:
        _refuse(
            "scalar_names",
            scalar_names_tuple,
            "the moist initialization requires an exact 'qv' scalar slot",
            "scalar_names=('qv', ...)",
        )

    zz = np.asarray(vertical.zz, dtype=np.float64)
    zmid = 0.5 * (np.asarray(vertical.zgrid[:-1]) + np.asarray(vertical.zgrid[1:]))
    theta = temperature_input * (REFERENCE_PRESSURE / pressure_input) ** (
        DRY_AIR_GAS_CONSTANT / DRY_AIR_CP
    )
    exner = (pressure_input / REFERENCE_PRESSURE) ** (
        DRY_AIR_GAS_CONSTANT / DRY_AIR_CP
    )
    rho_tilde = pressure_input / (
        DRY_AIR_GAS_CONSTANT
        * exner
        * theta
        * (1.0 + (WATER_VAPOR_GAS_CONSTANT / DRY_AIR_GAS_CONSTANT - 1.0) * qv)
    )
    rho_tilde = rho_tilde / (1.0 + qv) / zz

    pressure_base = REFERENCE_PRESSURE * np.exp(
        -GRAVITY * zmid / (DRY_AIR_GAS_CONSTANT * REFERENCE_TEMPERATURE)
    )
    rho_base = pressure_base / (
        DRY_AIR_GAS_CONSTANT * REFERENCE_TEMPERATURE * zz
    )
    pressure = pressure_input.copy()
    pressure_perturbation = pressure - pressure_base
    density_perturbation = rho_tilde - rho_base
    iterations = np.zeros((n_levels, n_cells), dtype=np.int64)

    # Bottom anchoring and the level-by-level fixed-point iteration are direct
    # translations of frozen lines 4895-4943.
    rho_tilde[0] = (
        (pressure[0] / REFERENCE_PRESSURE) ** (DRY_AIR_CV / DRY_AIR_CP)
        * (REFERENCE_PRESSURE / DRY_AIR_GAS_CONSTANT)
        / (theta[0] * (1.0 + MOIST_THETA_FACTOR * qv[0]))
        / zz[0]
    )
    density_perturbation[0] = rho_tilde[0] - rho_base[0]
    for cell in range(n_cells):
        for level in range(1, n_levels):
            residual = np.inf
            for iteration in range(1, hydrostatic_max_iterations + 1):
                previous = pressure_perturbation[level, cell]
                pressure_perturbation[level, cell] = pressure_perturbation[
                    level - 1, cell
                ] - (
                    vertical.fzm[level] * density_perturbation[level, cell]
                    + vertical.fzp[level]
                    * density_perturbation[level - 1, cell]
                ) * GRAVITY * vertical.dzu[level] - (
                    vertical.fzm[level] * rho_tilde[level, cell] * qv[level, cell]
                    + vertical.fzp[level]
                    * rho_tilde[level - 1, cell]
                    * qv[level - 1, cell]
                ) * GRAVITY * vertical.dzu[level]
                pressure[level, cell] = (
                    pressure_base[level, cell]
                    + pressure_perturbation[level, cell]
                )
                if not np.isfinite(pressure[level, cell]) or pressure[level, cell] <= 0.0:
                    raise FloatingPointError(
                        f"hydrostatic pressure became invalid at cell={cell}, level={level}"
                    )
                exner_level = (
                    pressure[level, cell] / REFERENCE_PRESSURE
                ) ** (DRY_AIR_GAS_CONSTANT / DRY_AIR_CP)
                rho_tilde[level, cell] = pressure[level, cell] / (
                    DRY_AIR_GAS_CONSTANT
                    * exner_level
                    * theta[level, cell]
                    * (1.0 + MOIST_THETA_FACTOR * qv[level, cell])
                    * zz[level, cell]
                )
                density_perturbation[level, cell] = (
                    rho_tilde[level, cell] - rho_base[level, cell]
                )
                residual = abs(previous - pressure_perturbation[level, cell])
                iterations[level, cell] = iteration
                if residual <= hydrostatic_tolerance:
                    break
            if residual > hydrostatic_tolerance:
                _refuse(
                    "hydrostatic_iteration",
                    f"cell={cell},level={level},residual={residual:.6g}",
                    "the frozen fixed-point iteration did not converge",
                    "a physically consistent first guess or a larger declared iteration bound",
                )

    modified_theta = theta * (1.0 + MOIST_THETA_FACTOR * qv)
    rho_theta = rho_tilde * modified_theta
    cells = _mesh_array(mesh, "cellsOnEdge").astype(np.int64, copy=False)
    edge_mass = 0.5 * (rho_tilde[:, cells[:, 0]] + rho_tilde[:, cells[:, 1]])
    rho_u = np.asarray(fields.edge_normal_wind, dtype=np.float64) * edge_mass
    rho_w = _reference_vertical_momentum(mesh, vertical, rho_u)

    scalars = np.zeros(
        (len(scalar_names_tuple), n_levels, n_cells), dtype=np.float64
    )
    scalars[scalar_names_tuple.index("qv")] = qv
    state = PrognosticState(
        rho=np.ascontiguousarray(rho_tilde),
        rho_theta=np.ascontiguousarray(rho_theta),
        rho_u=np.ascontiguousarray(rho_u),
        rho_w=np.ascontiguousarray(rho_w),
        scalars=np.ascontiguousarray(scalars),
    )
    state.validate(n_cells=n_cells, n_edges=n_edges, n_vert_levels=n_levels)

    adjusted_exner = (pressure / REFERENCE_PRESSURE) ** (
        DRY_AIR_GAS_CONSTANT / DRY_AIR_CP
    )
    adjusted_temperature = theta * adjusted_exner
    dry_density = rho_tilde * zz
    surface_pressure = (
        0.5
        * GRAVITY
        / vertical.rdzw[0]
        * (
            1.25 * rho_tilde[0] * (1.0 + qv[0])
            - 0.25 * rho_tilde[1] * (1.0 + qv[1])
        )
        + pressure[0]
    )
    return StateAssembly(
        state=state,
        diagnostics=StateAssemblyDiagnostics(
            pressure=pressure,
            temperature=adjusted_temperature,
            potential_temperature=theta,
            modified_potential_temperature=modified_theta,
            dry_density=dry_density,
            water_vapor_mixing_ratio=qv,
            surface_pressure=surface_pressure,
            hydrostatic_iterations=iterations,
        ),
    )

# ---- end of the 0.6.2 reference ----


def _torus_mesh(nx: int = 12, ny: int = 10, seed: int = 1):
    """A closed hexagonal lattice on a torus: every cell has six edges.

    A seventh, unused edge slot exercises nEdgesOnCell < maxEdges.  The
    edge order inside each cell is shuffled so slot order matters.
    """
    rng = np.random.default_rng(seed)
    n_cells = nx * ny
    index = lambda i, j: (j % ny) * nx + (i % nx)
    pairs = []
    for j in range(ny):
        for i in range(nx):
            c = index(i, j)
            shift = j % 2
            for di, dj in ((1, 0), (shift, 1), (shift - 1, 1)):
                pairs.append((c, index(i + di, j + dj)))
    cells_on_edge = np.asarray(pairs, dtype=np.int64)
    n_edges = cells_on_edge.shape[0]
    edges_on_cell = np.full((n_cells, 7), -1, dtype=np.int64)
    fill = np.zeros(n_cells, dtype=np.int64)
    for edge, (a, b) in enumerate(cells_on_edge):
        for cell in (a, b):
            edges_on_cell[cell, fill[cell]] = edge
            fill[cell] += 1
    assert (fill == 6).all()
    for cell in range(n_cells):
        edges_on_cell[cell, :6] = rng.permutation(edges_on_cell[cell, :6])
    return SimpleNamespace(
        cellsOnEdge=cells_on_edge,
        edgesOnCell=edges_on_cell,
        nEdgesOnCell=np.full(n_cells, 6, dtype=np.int64),
        dvEdge=rng.uniform(2.0e4, 3.0e4, n_edges),
        areaCell=rng.uniform(5.0e8, 7.0e8, n_cells),
    ), n_cells, n_edges


def _case(n_levels: int = 30, seed: int = 2):
    mesh, n_cells, n_edges = _torus_mesh(seed=seed)
    rng = np.random.default_rng(seed)
    dz = rng.uniform(250.0, 450.0, n_levels)
    terrain = rng.uniform(0.0, 1500.0, n_cells)
    zgrid = terrain[None, :] + np.concatenate(([0.0], np.cumsum(dz)))[:, None] * (
        1.0 + 0.01 * rng.normal(size=(1, n_cells)))
    zz = 1.0 + 0.05 * rng.random((n_levels, n_cells))
    fzm = np.concatenate(([0.0], rng.uniform(0.45, 0.55, n_levels - 1)))
    vertical = SimpleNamespace(
        zgrid=zgrid, zz=zz, fzm=fzm, fzp=1.0 - fzm,
        dzu=np.concatenate(([0.0], 0.5 * (dz[1:] + dz[:-1]))),
        rdzw=1.0 / dz, n_vert_levels=n_levels)
    zmid = 0.5 * (zgrid[:-1] + zgrid[1:])
    temperature = 295.0 - 6.0e-3 * zmid + rng.normal(0.0, 0.5, zmid.shape)
    pressure = 101_325.0 * np.exp(-zmid / 8_000.0) * (1.0 + 1.0e-3 * rng.normal(size=zmid.shape))
    qv = 0.015 * np.exp(-zmid / 2_500.0) * rng.uniform(0.5, 1.0, zmid.shape)
    fields = init.ModelLevelFields(
        pressure=pressure, temperature=temperature, water_vapor_mixing_ratio=qv,
        zonal_wind=np.zeros_like(pressure), meridional_wind=np.zeros_like(pressure),
        edge_normal_wind=rng.normal(0.0, 10.0, (n_levels, n_edges)))
    return mesh, vertical, fields


def _words(result):
    out = {}
    for group in (result.state, result.diagnostics):
        for name in type(group).__dataclass_fields__:
            value = getattr(group, name)
            if isinstance(value, np.ndarray):
                out[name] = (value.dtype.str, value.shape, value.tobytes())
    return out


@pytest.mark.parametrize("power", ("numpy", "scalar"))
@pytest.mark.parametrize("seed", (2, 3))
def test_vectorised_assembly_gives_the_062_words(monkeypatch, power, seed):
    if power == "scalar":
        monkeypatch.setattr(init, "_vector_power_is_libm", lambda: False)
    elif not init._vector_power_is_libm():
        pytest.skip("this CPU's NumPy power is not the C library's; the scalar arm covers it")
    mesh, vertical, fields = _case(seed=seed)
    expected = _words(_reference_assemble(mesh, vertical, fields))
    actual = _words(init.assemble_prognostic_state(mesh, vertical, fields))
    assert actual.keys() == expected.keys()
    for name in expected:
        assert actual[name] == expected[name], name


def test_the_first_failure_is_the_062_failure():
    mesh, vertical, fields = _case()
    for cell in (5, 40):
        fields.pressure[7, cell] = 1.0e-3   # ruins the first guess in two cells
    with pytest.raises(ConfigurationRefusal) as expected:
        _reference_assemble(mesh, vertical, fields, hydrostatic_max_iterations=1)
    with pytest.raises(ConfigurationRefusal) as actual:
        init.assemble_prognostic_state(mesh, vertical, fields, hydrostatic_max_iterations=1)
    assert str(actual.value) == str(expected.value)


def test_bad_connectivity_is_refused_as_in_062():
    mesh, vertical, fields = _case()
    rho_u = np.ones((vertical.n_vert_levels, mesh.cellsOnEdge.shape[0]))
    broken = SimpleNamespace(**vars(mesh))
    broken.edgesOnCell = mesh.edgesOnCell.copy()
    broken.edgesOnCell[17, 2] = 10_000
    for function in (_reference_vertical_momentum, init._initial_vertical_momentum_order2):
        with pytest.raises(ValueError, match="invalid used edge 10000"):
            function(broken, vertical, rho_u)
    broken.edgesOnCell = mesh.edgesOnCell.copy()
    broken.edgesOnCell[17, 2] = broken.edgesOnCell[30, 0]
    for function in (_reference_vertical_momentum, init._initial_vertical_momentum_order2):
        with pytest.raises(ValueError, match="not reciprocal"):
            function(broken, vertical, rho_u)
