"""Storm selection from the native C-grid state for nested forecast placement."""
from __future__ import annotations

import numpy as np


def balance_regional_mass_flux(rho_u, rho_w, expected_total_divergence, vertical, arrays):
    """Match mapped parent continuity in the free interior with the rim flux held.

    Every edge incident on a prescribed or relaxed cell retains the directly
    mapped parent momentum, including one-sided edges at the cut. The native
    surface-coupled vertical mass flux is also held. The interior correction
    therefore has zero normal flux at its boundary. On each connected interior
    component, remove the area-weighted mean divergence mismatch so the
    requested change is compatible with the fixed lateral flux.
    """
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu
    from .moving_state import mass_flux_divergence

    cells = np.asarray(arrays['cellsOnEdge'])
    area = np.asarray(arrays['areaCell'], dtype=np.float64)
    dc = np.asarray(arrays['dcEdge'], dtype=np.float64)
    dv = np.asarray(arrays['dvEdge'], dtype=np.float64)
    if not np.any(cells < 0):
        raise ValueError('nested mass-flux balance requires an open regional boundary')
    if np.any(np.all(cells < 0, axis=1)):
        raise ValueError('regional edge has no adjacent cell')
    if np.any(dc <= 0) or np.any(dv <= 0) or np.any(area <= 0):
        raise ValueError('mass-flux projection requires positive native geometry')

    interior = np.asarray(arrays['bdyMaskCell']) == 0
    interior_cells = np.flatnonzero(interior)
    method = 'interior graph projection with fixed parent rim flux'
    if not interior_cells.size:
        return rho_u, dict(method=method, projected_cells=0, corrected_edges=0,
                           vertical_mass_flux_changed=False)

    # The native edge mask uses the lower ring of its adjacent cells. An
    # interface edge can therefore have mask zero and still contribute to a
    # forced cell's reconstructed wind. Require two interior neighbors.
    free_edges = np.flatnonzero(np.all((cells >= 0) & interior[np.maximum(cells, 0)], axis=1))
    cell_index = np.full(len(area), -1, dtype=np.int64)
    cell_index[interior_cells] = np.arange(interior_cells.size)
    adjacent = cell_index[cells[free_edges]]
    n_cells, n_edges = interior_cells.size, free_edges.size
    incidence = coo_matrix((np.tile([1., -1.], n_edges),
                            (adjacent.ravel(), np.repeat(np.arange(n_edges), 2))),
                           shape=(n_cells, n_edges)).tocsr()
    lengths = dc[free_edges]
    laplacian = incidence @ diags(dv[free_edges] / lengths) @ incidence.T
    n_components, labels = connected_components(laplacian, directed=False)

    vertical_divergence = np.diff(rho_w.astype(np.float64), axis=0) / np.asarray(vertical.dzw)[:, None]
    current = mass_flux_divergence(rho_u, arrays)
    current += vertical_divergence
    expected = np.asarray(expected_total_divergence, dtype=np.float64)
    if expected.shape != current.shape or not np.isfinite(expected).all():
        raise ValueError('mapped parent continuity field is invalid')
    interior_area = area[interior_cells]
    rhs = expected[:, interior_cells] - current[:, interior_cells]
    rhs *= interior_area
    total_area = np.bincount(labels, weights=interior_area, minlength=n_components)
    offsets = np.stack([np.bincount(labels, weights=row, minlength=n_components) for row in rhs]) / total_area
    rhs -= offsets[:, labels] * interior_area

    # Fix one gauge per connected component. This leaves every edge gradient unchanged.
    _, anchors = np.unique(labels, return_index=True)
    unknown = np.ones(n_cells, dtype=bool)
    unknown[anchors] = False
    potential = np.zeros((n_cells, rho_u.shape[0]), dtype=np.float64)
    if unknown.any():
        factor = splu(laplacian[unknown][:, unknown].tocsc())
        potential[unknown] = factor.solve(np.ascontiguousarray(rhs[:, unknown].T))
    residual = ((laplacian @ potential).T - rhs) / interior_area
    if np.max(np.abs(residual)) > 1e-9 * max(1., float(np.max(np.abs(expected[:, interior_cells])))):
        raise ValueError('regional interior continuity projection did not converge')

    correction = (incidence.T @ potential).T / lengths
    rounded = rho_u.copy()
    rounded[:, free_edges] = rho_u[:, free_edges].astype(np.float64) + correction
    after = mass_flux_divergence(rounded, arrays)[:, interior_cells] + vertical_divergence[:, interior_cells]
    compatible = expected[:, interior_cells] - offsets[:, labels]
    error = after - compatible
    return rounded, dict(method=method, projected_cells=int(n_cells), corrected_edges=int(n_edges),
        interior_components=int(n_components), interior_tendency_offset_abs_max=float(np.max(np.abs(offsets))),
        horizontal_flux_correction_rms=float(np.sqrt(np.sum(correction**2) / max(1, rho_u.size))),
        horizontal_flux_correction_abs_max=float(np.max(np.abs(correction), initial=0.)),
        total_divergence_error_before_rms=float(np.sqrt(np.mean((current[:, interior_cells]-compatible)**2))),
        total_divergence_error_after_rms=float(np.sqrt(np.mean(error**2))),
        total_divergence_error_after_abs_max=float(np.max(np.abs(error))),
        fp64_solve_residual_abs_max=float(np.max(np.abs(residual))),
        vertical_mass_flux_changed=False)


def cell_vertical_vorticity(mesh, normal_velocity):
    """MPAS dual-cell circulation, kite-area averaged onto primal cells."""
    a = mesh.arrays
    u = np.asarray(normal_velocity)
    edges = np.asarray(a['edgesOnVertex'])
    vertices = np.asarray(a['verticesOnEdge'])
    valid = edges >= 0
    safe = np.maximum(edges, 0)
    signs = np.where(vertices[safe, 1] == np.arange(len(edges))[:, None], 1, -1)
    curl = np.zeros((len(u), len(edges)), dtype=u.dtype)
    for slot in range(edges.shape[1]):
        e = safe[:, slot]
        curl += u[:, e] * (signs[:, slot] * valid[:, slot] * a['dcEdge'][e]).astype(u.dtype)
    curl /= a['areaTriangle'][None, :]
    vc = a['verticesOnCell']; cv = a['cellsOnVertex']
    result = np.zeros((len(u), len(vc)), dtype=u.dtype)
    cells = np.arange(len(vc))
    for slot in range(vc.shape[1]):
        active = slot < a['nEdgesOnCell']
        vertex = np.maximum(vc[:, slot], 0)
        matches = cv[vertex] == cells[:, None]
        if np.any(active & (matches.sum(axis=1) != 1)):
            raise ValueError('native kite connectivity is inconsistent')
        kite = a['kiteAreasOnVertex'][vertex, matches.argmax(axis=1)]
        result += curl[:, vertex] * np.where(active, kite, 0).astype(u.dtype)
    result /= a['areaCell'][None, :]
    return result


def updraft_helicity(vorticity, w, zgrid, *, bottom_m=2000., top_m=5000.):
    """Layer-integrated signed w*zeta over the requested AGL slab."""
    z = np.asarray(zgrid, dtype=np.float64)
    z = z - z[0]
    width = np.maximum(0., np.minimum(z[1:], top_m) - np.maximum(z[:-1], bottom_m))
    if not 0 <= bottom_m < top_m:
        raise ValueError('helicity layer bounds must increase above ground')
    if np.any(z[-1] < top_m):
        raise ValueError('helicity layer exceeds the model top')
    mid_w = .5 * (np.asarray(w)[1:] + np.asarray(w)[:-1])
    if mid_w.shape != np.asarray(vorticity).shape or mid_w.shape != width.shape:
        raise ValueError('helicity state staggering differs from the vertical grid')
    return np.sum(np.maximum(mid_w, 0.) * vorticity * width, axis=0)


def strongest_storm(mesh, normal_velocity, w, zgrid, *, reflectivity=None, eligible=None):
    """Use a diagnosed reflectivity maximum, falling back to native 2-5 km UH."""
    eligible = np.ones(len(mesh.arrays['areaCell']), dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    if eligible.shape != (len(mesh.arrays['areaCell']),) or not eligible.any():
        raise ValueError('storm search footprint is empty or differs from native cells')
    if reflectivity is not None:
        values = np.asarray(reflectivity)
        if values.ndim == 2:
            values = values.max(axis=0)
        if values.shape != (len(mesh.arrays['areaCell']),):
            raise ValueError('reflectivity must have one column per native cell')
        if not np.isfinite(values).all():
            raise ValueError('reflectivity contains nonfinite values')
        usable = float(values[eligible].max()) >= 35.
    else:
        usable = False
    if usable:
        metric, units = 'composite_reflectivity', 'dBZ'
    else:
        values = updraft_helicity(cell_vertical_vorticity(mesh, normal_velocity), w, zgrid)
        metric, units = 'updraft_helicity_2_5km', 'm2 s-2'
    if not np.isfinite(values).all() or values[eligible].max() <= 0:
        raise ValueError('no positive resolved storm metric is present in the parent state')
    cell = int(np.argmax(np.where(eligible, values, -np.inf)))
    return dict(metric=metric, units=units, value=float(values[cell]), cell=cell,
                latitude=float(np.rad2deg(mesh.arrays['latCell'][cell])),
                longitude=float((np.rad2deg(mesh.arrays['lonCell'][cell]) + 180) % 360 - 180))
