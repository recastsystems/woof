"""Explicit optional sea-ice carrier coverage for global moving partitions.

The column engine allocates these stores only when a class contains ocean ice.
An ice-free class therefore has no ice volume or accumulated ice budgets to
carry. Its inactive skin is the native initialization value, min(tsk, 273.15).
Unknown partial sets and missing stores over ice are refused, never cold seeded.
"""
import numpy as np

from woof.ocean.seaice import COLD_SEEDED

# The engine's own list of the carriers it creates together, read rather than copied. THE BREAKAGE THIS FIXES: a copy here
# went stale when woof's sea ice gained ice_ocean_owed and ice_ocean_coupled, so a member holding polar ice stopped at its
# first move, "unknown lazy physics carrier: fields/ice_ocean_coupled" (the recorded run), and with the flag dropped at
# the move its next segment stopped with KeyError 'ice_ocean_coupled' (the recorded run).
SEAICE_FIELDS = frozenset('fields/' + name for name in COLD_SEEDED)


def complete_source_ice(payload):
    """Return a shallow carrier view with explicit inactive class stores."""
    sources = payload['backends']
    if not any(SEAICE_FIELDS & s['seam']['arrays'].keys() for s in sources):
        return payload
    result = []
    for source in sources:
        arrays = source['seam']['arrays']
        present = SEAICE_FIELDS & arrays.keys()
        if present and present != SEAICE_FIELDS:
            raise ValueError('incomplete prognostic sea-ice carrier fields')
        if not present:
            ice, lake, skin = (np.asarray(arrays['fields/' + k])
                               for k in ('xice', 'lakemask', 'tsk'))
            if any(a.shape != skin.shape or a.dtype != np.float32 or
                   not np.isfinite(a).all() for a in (ice, lake, skin)):
                raise ValueError('invalid inactive sea-ice column layout')
            if np.any((ice > 0) & (lake < .5)):
                raise ValueError('ocean ice has no carried prognostic stores')
            arrays = dict(arrays)
            for key in SEAICE_FIELDS:
                arrays[key] = np.zeros_like(skin)
            arrays['fields/ice_skin'] = np.minimum(skin, np.float32(273.15))
        result.append(dict(source, seam=dict(source['seam'], arrays=arrays)))
    return dict(payload, backends=result)


def prepare_restart_ice(seam, arrays):
    """Allocate authorized destinations before the engine's strict restoration.

    No cold initializer is called and no state is omitted. The engine still
    checks every manifest key, shape, identity and clock in restore_state.
    """
    present = SEAICE_FIELDS & arrays.keys()
    if not present:
        return
    if present != SEAICE_FIELDS:
        raise ValueError('incomplete prognostic sea-ice restart fields')
    fields = seam._driver.fields
    cp = seam._cp
    shape = fields['tsk'].shape
    for key in SEAICE_FIELDS:
        value = np.asarray(arrays[key])
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f'invalid prognostic sea-ice restart field: {key}')
    for key in SEAICE_FIELDS:
        name = key.split('/', 1)[1]
        if name not in fields:
            fields[name] = cp.zeros_like(fields['tsk'])


def runs_gfs_v17(payload):
    """True when the old member ran gfs_v17: its classes carry the GFS host's own state."""
    return any(((b.get('seam') or {}).get('scalars') or {}).get('gfs_v17_host') is not None
               for b in payload['backends'])


def drop_seed_without_ice_area(old, source_area):
    """gfs_v17: this model's volume and snow in a column the run holds no ice in are not carried.

    Under gfs_v17 no scheme reads this model's stores: the GFS host steps its own sea ice, and ``xice`` is that
    host's concentration (woof's ``_GFS_SURFACE_PUBLISH``, the k-icec fix of hex 0.7.5). The stores keep the cold
    seed :func:`woof.ocean.seaice.initialize` made from the init's xice before that publish (volume = init xice x
    the seed thickness). Where the init called a column ice and the GFS start calls it open water, the column holds
    seed volume and no ice area; it is no ice of the run, so it is dropped here, before the area and the volume are
    carried together. Columns with ice area are untouched. Returns the dropped columns and inventories.

    THE BREAKAGE THIS PREVENTS (18 Dec 2026: gfs_v17, 15 km region in a 60 km globe, GFS 3 Dec 2026 00Z, path 37N
    102W to 40N 88W, then an opt-in): the first move (1800 s) stopped with "carried ice
    volume has no carried ice area". The old member held 0.03-0.32 m of seed volume, xice 0, in 426 class columns
    (259 cells), where the init's xice was 0.03-0.32 and the GFS start's fice and slmsk were 0 (open water)."""
    none = old['fields/xice'] <= 0
    stale = none & ((old['fields/ice_volume'] > 0) | (old['fields/ice_snow_mass'] > 0))
    dropped = {}
    for key in ('fields/ice_volume', 'fields/ice_snow_mass'):
        value = old[key]
        dropped[key] = float(np.sum(np.where(none, value, 0).astype(float) * source_area))
        old[key] = np.where(none, value.dtype.type(0), value)
    return dict(columns=int(np.count_nonzero(stale)), inventories=dropped)


#: What RUC keeps of a part-ice cell as the mean of its ice and its open water, with the water's value (its own un-mixing,
#: woof ruc_runtime.py ``_ruc_fractional_deblend``), and the words that are the ice's alone.
ICE_MEANS = {'fields/albedo': .08, 'fields/emiss': .98}
ICE_OWN = ('fields/tsk_save', 'fields/tslb', 'fields/soilt1', 'fields/tsnav')
#: The ice where no old ice reaches a cell: the values of settle_ocean_roles.
ICE_DEFAULTS = {'fields/albedo': .80, 'fields/emiss': .98}


def settle_ice_surface(result, own, xice, wet, had_ice, sst, threshold):
    """Give the part-ice cells of a new region the surface of the ice that was carried to them. Returns their number.

    THE BREAKAGE THIS PREVENTS (rrfs_v2_dev and rrfs_v2_tempo_candidate, 60 km region in a 240 km globe, 21 May 2024
    12Z): the cell took the ice share of the carried ice and the mean albedo of the new member's own start, which was
    mixed with the start's share. RUC took it apart with the carried one and stopped in the first step after the first
    move: "RUC CUDA snow preparation alb must be below 1".
    """
    ice, thawed = wet & (xice >= threshold), wet & (xice < threshold) & had_ice
    known, x = ice & own['known'], xice.astype(np.float64)
    def put(key, where, value):
        result[key] = np.where(where, value, result[key]).astype(result[key].dtype)
    for key in ICE_OWN:
        if key in result and key in own:
            put(key, known, own[key])
    for key, water in ICE_MEANS.items():
        if key in result and key in own:
            put(key, ice, x * np.where(known, own[key], ICE_DEFAULTS[key]) + (1 - x) * water)
            put(key, thawed, water)
    if sst is not None and 'fields/tsk_save' in result:
        # The engine takes the skin apart with max(tsk_sea, 271.4) (woof physics.py); GFS's SST under ice is the ice's skin.
        sea, water = ice & (sst > 100), np.maximum(sst, np.float32(271.4))
        if 'fields/tsk_sea' in result:
            put('fields/tsk_sea', sea, water)
        put('fields/tsk', sea, x * result['fields/tsk_save'] + (1 - x) * water)
    return int(np.count_nonzero(ice))


def remap_ocean_ice(payload, weights, target_mesh, target_landmask, *, surface=None, threshold=None, lone=None):
    """Carry native ice inventories only to wet cells of the new geography.

    Renormalize each donor's wet overlaps, preserving its extensive inventory.
    A coastal donor with no wet overlap goes to its nearest wet cell, recorded
    explicitly. This is a local coastline representation change, not ice drift.
    A cell that so receives the ice of more water than it has takes the mean of its donors, so its ice, its snow and
    its ice share are never more than the most of them; what has no place on the new coast is left out and named in the
    receipt. THE BREAKAGE THIS PREVENTS (rrfs_v2_dev over Hudson Bay and Labrador, GFS 15 Jan 2026, one move of 140 km):
    all of it was piled on the wet cell beside the new land: 374.7 mm of snow water at 54.7 N 66.4 W from cells of 174 to
    191, and 1.55 mm more of 34.7 over the 12,877 part-ice cells.
    A dict passed as ``surface`` receives the ice's own albedo, emissivity and temperatures, averaged over the ice area
    that reaches each new cell (settle_ice_surface). A list passed as ``lone`` receives the mask of the wet new cells
    with no old water under them (a lake the old mesh did not hold): nothing is carried there, and the caller keeps the
    ice of the member's own start.
    """
    from scipy.sparse import coo_matrix
    from scipy.spatial import cKDTree
    from .moving_physics import gather_owner_columns
    def gather(key):
        return gather_owner_columns([b['seam']['arrays'][key] for b in payload['backends']],
                                    payload['layouts'], len(weights.source_area))[0]
    old = {key: gather(key) for key in SEAICE_FIELDS | {'fields/xice'}}
    gfs_v17_dropped = (drop_seed_without_ice_area(old, weights.source_area)
                       if runs_gfs_v17(payload) else None)
    source_wet = (gather('fields/landmask').reshape(-1) < .5) & (
        gather('fields/lakemask').reshape(-1) < .5)
    target_wet = np.asarray(target_landmask).reshape(-1) < .5
    if len(target_wet) != len(weights.target_area) or not target_wet.any():
        raise ValueError('sea-ice remap requires complete target ocean geography')
    for key in ('fields/ice_volume', 'fields/ice_snow_mass'):
        if np.any(old[key] < 0) or np.any(old[key][..., ~source_wet] != 0):
            raise ValueError('sea-ice inventory is negative or lies outside source ocean')
    matrix = weights.overlap.copy()
    rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    matrix.data *= target_wet[rows] & source_wet[matrix.indices]
    matrix.eliminate_zeros()
    totals = np.asarray(matrix.sum(axis=0)).ravel()
    apart = target_wet & (np.diff(matrix.indptr) == 0)
    if lone is not None:
        lone.append(apart)
    missing = np.flatnonzero(source_wet & (totals == 0))
    distance_max = 0.
    distance = np.empty(0)
    if len(missing):
        def xyz(mesh, ids):
            p = np.stack([mesh.arrays[k][ids] for k in ('xCell','yCell','zCell')], axis=-1)
            return p / np.linalg.norm(p, axis=-1, keepdims=True)
        wet_ids = np.flatnonzero(target_wet & ~apart if (target_wet & ~apart).any() else target_wet)
        distance, near = cKDTree(xyz(target_mesh, wet_ids)).query(
            xyz(payload['mesh'], missing), workers=-1)
        distance_max = float(2 * np.arcsin(np.minimum(distance / 2, 1)).max() *
                             payload['mesh'].attrs['sphere_radius'] / 1000)
        matrix += coo_matrix((weights.source_area[missing], (wet_ids[near], missing)),
                             shape=matrix.shape).tocsr()
        totals = np.asarray(matrix.sum(axis=0)).ravel()
    scale = np.divide(weights.source_area, totals, out=np.zeros_like(totals), where=totals > 0)
    matrix.data *= scale[matrix.indices]
    received = np.asarray(matrix.sum(axis=1)).ravel()
    crowded = received > weights.target_area * (1 + 1e-9)
    share_of = np.where(crowded, received, weights.target_area)
    def carry(value):
        flat = np.asarray(value, dtype=np.float64).reshape(-1, len(weights.source_area))
        return ((matrix @ flat.T).T / share_of).reshape(
            *value.shape[:-1], len(weights.target_area))
    mapped = {key: carry(value).astype(value.dtype) for key, value in old.items()
              if key not in ('fields/ice_skin', 'fields/ice_ocean_mask')}
    volume = mapped['fields/ice_volume']
    concentration_raw = mapped['fields/xice'].copy()
    mapped['fields/xice'] = a = np.where(volume > 0, np.minimum(concentration_raw, 1), 0).astype(np.float32)
    if np.any((volume > 0) & (a <= 0)):
        raise ValueError('carried ice volume has no carried ice area')
    skin_weight = carry(old['fields/ice_volume'])
    mapped['fields/ice_skin'] = np.divide(carry(old['fields/ice_skin'] * old['fields/ice_volume']),
        skin_weight, out=np.full_like(skin_weight, 273.15), where=skin_weight > 0).astype(np.float32)
    mapped['fields/ice_ocean_mask'] = np.broadcast_to(target_wet, a.shape).astype(np.float32).copy()
    # The ice step's 0/1 flag for the columns whose surface fluxes it set, not an inventory: an overlap average would leave
    # fractions, and it stays 0 or 1. The next ice step rewrites it before the ocean reads it.
    mapped['fields/ice_ocean_coupled'] = (mapped['fields/ice_ocean_coupled'] > 0).astype(np.float32)
    mapped['fields/ice_thickness'] = np.divide(volume, a, out=np.zeros_like(a), where=a > 0)
    if surface is not None:
        share = np.where(old['fields/xice'] >= threshold, old['fields/xice'], 0).astype(np.float64)
        area = carry(share)
        surface['known'] = area > 0
        for key in (*ICE_MEANS, *ICE_OWN):
            if not all(key in b['seam']['arrays'] for b in payload['backends']):
                continue
            value = gather(key).astype(np.float64)
            if key in ICE_MEANS:                                    # mean - water's part = share x the ice's own
                part = np.where(share > 0, value - (1 - share) * ICE_MEANS[key], 0)
            else:
                part = value * share
            surface[key] = np.divide(carry(part), area, out=np.zeros(part.shape[:-1] + area.shape[-1:]),
                                     where=np.broadcast_to(area > 0, part.shape[:-1] + area.shape[-1:]))
    mapped['fields/ice_snow_depth'] = np.divide(mapped['fields/ice_snow_mass'], 330 * a,
                                              out=np.zeros_like(a), where=a > 0)
    inventory = {}
    for key in ('fields/ice_volume', 'fields/ice_snow_mass'):
        before = float(np.sum(old[key].astype(float) * weights.source_area))
        after = float(np.sum(mapped[key].astype(float) * weights.target_area))
        left = float(np.sum((mapped[key].astype(float) * (share_of - weights.target_area)).reshape(-1)[crowded]))
        inventory[key] = dict(before=before, after=after, without_a_place=left, residual=after+left-before,
                              relative_residual=(after+left-before)/before if before else 0.)
    fallback_ice = old['fields/ice_volume'].reshape(-1)[missing] > 0
    fallback_inventory = {}
    for key in ('fields/ice_volume', 'fields/ice_snow_mass'):
        total = float(np.sum(old[key].astype(float) * weights.source_area))
        amount = float(np.sum(old[key].reshape(-1)[missing].astype(float) * weights.source_area[missing]))
        fallback_inventory[key] = amount / total if total else 0.
    receipt = dict(method='donor-conservative overlap restricted to target ocean; nearest wet fallback',
        nearest_wet_donors=len(missing), nearest_wet_distance_max_km=distance_max,
        nearest_wet_donors_with_ice=int(fallback_ice.sum()),
        nearest_wet_ice_distance_max_km=(float(2*np.arcsin(np.minimum(distance[fallback_ice]/2,1)).max()*
            payload['mesh'].attrs['sphere_radius']/1000) if fallback_ice.any() else 0.),
        nearest_wet_inventory_fractions=fallback_inventory,
        crowded_cells=int(np.count_nonzero(crowded)), cells_without_old_water=int(apart.sum()),
        concentration_capped_cells=int(np.count_nonzero(concentration_raw > 1)),
        concentration_raw_max=float(concentration_raw.max()), inventories=inventory,
        target_land_ice_cells=int(np.count_nonzero(volume[..., ~target_wet])),
        area_units='same as atmospheric physical overlap', snow_density_kg_m3=330.,
        gfs_v17_seed_without_ice_area=gfs_v17_dropped)
    return mapped, receipt
