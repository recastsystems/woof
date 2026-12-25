"""Strict conversion of known soil hydraulics, independent of data source.

The middle branch preserves availability relative to wilting point and field
capacity, as in HRRR soil ingestion. Dry and wet branches preserve position
between zero/wilt and field capacity/saturation, so a valid source state maps
inside target capacity without clipping. This function needs actual physical
anchors. Interpolated categorical class numbers cannot establish those anchors.
"""
import numpy as np
from ..netcdf_lock import NETCDF


def remap_relative_wetness(values, source_knots, target_knots):
    """Map (cells,layers) using per-cell [zero,wilt,reference,saturation].

    Refuse invalid input or anchors before returning any output. Callers must
    supply soil columns only; water/ice reservoirs have a separate contract.
    Liquid water is handled by retaining the source liquid/total water fraction
    after converting the total water, not by independently moving wilt points.
    """
    original = np.asarray(values)
    a = np.asarray(values, dtype=np.float64)
    src = np.asarray(source_knots, dtype=np.float64)
    dst = np.asarray(target_knots, dtype=np.float64)
    if a.ndim != 2 or src.shape != (a.shape[0], 4) or dst.shape != src.shape:
        raise ValueError('soil values/anchors shape must be (cells,layers)/(cells,4)')
    for label, knots in [('source', src), ('target', dst)]:
        if (not np.isfinite(knots).all() or np.any(knots[:, 0] != 0)
                or np.any(np.diff(knots, axis=1) <= 0) or np.any(knots[:, -1] > 1)):
            raise ValueError(f'{label} anchors must satisfy 0 < wilt < reference < saturation <= 1')
    if not np.isfinite(a).all() or np.any(a < 0) or np.any(a > src[:, -1, None]):
        raise ValueError('soil moisture outside finite source bounds; refusing remap')
    segment = (a >= src[:, 1, None]).astype(int) + (a >= src[:, 2, None])
    row = np.arange(len(a))[:, None]
    lo, hi = src[row, segment], src[row, segment + 1]
    fraction = (a - lo) / (hi - lo)
    dlo, dhi = dst[row, segment], dst[row, segment + 1]
    mapped = dlo * (1 - fraction) + dhi * fraction
    same = np.all(src == dst, axis=1)
    mapped[same] = a[same]
    dtype = original.dtype if np.issubdtype(original.dtype, np.floating) else np.dtype('float64')
    mapped = mapped.astype(dtype)
    # Target storage arithmetic is part of the contract, as in land_state.
    if not np.isfinite(mapped).all() or np.any(mapped < 0) or np.any(mapped > dst[:, -1, None].astype(dtype)):
        raise ValueError('mapped soil moisture outside target storage bounds')
    return mapped, dict(schema='hex.soil-relative-wetness/v1',
                        method='piecewise-zero-wilt-reference-saturation',
                        cells=len(a), values=a.size,
                        changed_values=int(np.count_nonzero(mapped != original)),
                        clipped_values=0,
                        max_abs_change=float(np.max(np.abs(mapped.astype(float) - a), initial=0)))


def knots_from_classes(classes, table):
    """Select physical anchors from integral categorical labels, without repair."""
    classes = np.asarray(classes)
    table = np.asarray(table)
    if classes.ndim != 1 or table.ndim != 2 or table.shape[1] != 4:
        raise ValueError('class/table shape must be (cells,)/(classes,4)')
    if (not np.isfinite(classes).all() or np.any(classes != np.floor(classes))
            or np.any(classes < 0) or np.any(classes >= len(table))):
        raise ValueError('source soil classes must be integral, in-range categorical labels; refusing rounding')
    return table[classes.astype(int)]


def donor_quality(moisture, liquid, capacity):
    """Reject invalid donor columns, never change their values or the DA gate."""
    sm, sw, cap = map(np.asarray, (moisture, liquid, capacity))
    if sm.ndim != 2 or sw.shape != sm.shape or cap.shape != sm.shape[:1]:
        raise ValueError('donor shape mismatch')
    bad = (~np.isfinite(sm) | ~np.isfinite(sw) | (sw < 0) | (sw > sm)
           | (sm > cap[:, None]) | ~np.isfinite(cap[:, None]) | (cap[:, None] <= 0))
    good = ~np.any(bad, axis=1)
    if not good.any():
        raise ValueError('no physical soil donor columns remain')
    return good, dict(source_rejected_columns=int((~good).sum()),
                      source_rejected_values=int(bad.sum()),
                      source_accepted_columns=int(good.sum()))


class SoilRemapNotApplied(ValueError):
    """The contract does not hold for this init or its donor, or cannot be completed for it.

    Raised only before the init file is opened for writing, so nothing was written: the init keeps its cold-start
    soil, as native MPAS-A's init_atmosphere starts it. Under ``--soil-remap auto`` the init door logs the reason and
    goes on; ``--soil-remap on`` refuses with it. A failure while writing is any other exception, and the door
    removes that half-written init.
    """


def donor_setup_mismatch(ds, contract):
    """Why the open donor DS is not the analysis CONTRACT describes, read off the file; None when it is.

    The contract's ``source_model`` names what defines it (the producing model and grid, its soil layering and the
    land model whose state it carries), so a source upgrade that changes any of them is seen in the file itself.
    """
    import re
    model, spec = contract['source_model'], contract['source']
    names = set(ds.variables)
    attributes = set(ds.ncattrs())
    for key, want in model['global_attributes'].items():
        if key not in attributes:
            return f"the donor has no global attribute {key} (the contract's analysis writes {key} = {want!r})"
        have = np.asarray(ds.getncattr(key)).tolist()
        have = have[0] if isinstance(have, list) and len(have) == 1 else have
        if have != want:
            return f"the donor's global attribute {key} is {have!r}, not {want!r}"
    fields = spec['fields']
    needed = [fields[k] for k in ('land', 'vegetation_class', 'soil_class', 'vegetation_fraction',
                                  'latitude', 'longitude')] + list(fields['moisture']) + list(fields['liquid'])
    missing = [n for n in needed if n not in names]
    if missing:
        return f"the donor lacks {', '.join(missing)}"
    depths = np.cumsum([0.0] + list(spec['soil_layer_depths_m']))
    for family in model['layer_families']:
        found = sorted(int(m.group(1)) for n in names if (m := re.fullmatch(re.escape(family) + r'(\d+)', n)))
        if found != list(range(1, len(depths))):
            return f"the donor's {family} layers are {found}, not the contract's 1..{len(depths) - 1}"
    for family in model['layer_depth_long_names']:
        for layer in range(1, len(depths)):
            text = str(getattr(ds[f'{family}{layer}'], 'long_name', ''))
            found = re.search(r'(\d+)\s*-\s*(\d+)\s*cm', text)
            want = [int(round(depths[layer - 1] * 100)), int(round(depths[layer] * 100))]
            if not found or [int(found.group(1)), int(found.group(2))] != want:
                return f"the donor's {family}{layer} is {text!r}, not the contract's {want[0]}-{want[1]} cm layer"
    for land_model, pattern in model['other_land_model_variables'].items():
        other = sorted(n for n in names if re.search(pattern, n))
        if other:
            return f"the donor carries {land_model} land-model state ({', '.join(other[:6])})"
    return None


def first_cycle_mismatch(contract, when):
    """Why a source cycle at WHEN (datetime) predates the contract's donor; None when it does not."""
    from datetime import datetime
    model = contract.get('source_model') or {}
    first = model.get('first_cycle')
    if first and when.replace(tzinfo=None) < datetime.strptime(first, '%Y-%m-%dT%H'):
        return f"the cycle predates the contract's first {first}Z: {model.get('first_cycle_reason', '')}".rstrip(': ')
    return None


def source_contract(map_sources, name=None):
    """Select policy by table metadata, with no source-specific execution path."""
    import json
    from pathlib import Path
    rows = json.loads((Path(__file__).resolve().parents[1] / 'data/soil-hydraulics.v1.json').read_text())['contracts']
    matches = [r for r in rows if (r['id'] == name if name else
               r.get('default_enabled', False) and set(map_sources) & set(r['map_sources']))]
    if len(matches) > 1 or (name and not matches):
        raise ValueError('soil hydraulics contract is missing or ambiguous')
    return matches[0] if matches else None


def validate_target_hydraulics(contract, land_surface):
    """Accept a land model only when this recipe carries its target anchors.

    The WOOF-ArWen Noah-MP route uses STAS and the same urban hydraulic override
    as Noah. Verify every anchor against the pinned engine tables rather
    than inferring compatibility from the four-layer geometry alone.
    """
    target = contract['target']
    if land_surface not in target.get('land_surface_schemes', ['noah']):
        raise ValueError(f'cold soil hydraulic contract does not support {land_surface}')
    if land_surface == 'noahmp':
        from woof.core.noahmp import load_noahmp_parameters, SOILPARM_SECTION, URBAN_SOIL_OVERRIDE
        table = load_noahmp_parameters().soil[SOILPARM_SECTION]
        expected = np.column_stack((np.zeros(len(table.column('MAXSMC'))),
            table.column('WLTSMC'), table.column('REFSMC'), table.column('MAXSMC'))).astype('f4')
        supplied = np.asarray(target['soil_knots'], dtype='f4')[1:]
        urban = np.asarray([0., *(URBAN_SOIL_OVERRIDE[k] for k in ('SMCWLT','SMCREF','SMCMAX'))], dtype='f4')
        if not np.array_equal(supplied, expected) or not np.array_equal(np.asarray(target['urban_knots'], dtype='f4'), urban):
            raise ValueError('cold soil hydraulic anchors differ from the pinned Noah-MP tables')


def remap_cold_init(path, donor, contract, start_time):
    """Admit a co-located native donor, then remap valid soil onto cold init.

    The source pgrb2 categorical field can be spatially interpolated. Use the
    native surface NetCDF with categorical classes, co-located total/liquid
    moisture and a declared hydraulic table. A rejected donor is excluded from
    the spatial query and counted. Each target soil cell takes a valid donor
    within the table's distance bound; a cell beyond it keeps its cold soil. No
    state is clipped.

    Returns the receipt. ``applied`` is False, with a ``reason`` and nothing
    written, when there is nothing to remap (no land soil cell, no admitted
    donor in reach, a carried warm land state). Raises SoilRemapNotApplied,
    with nothing written, when the contract does not hold for this init or
    donor or the remap cannot be completed; any other exception comes from the
    write itself.
    """
    try:
        plan = _cold_remap_plan(path, donor, contract, start_time)
    except SoilRemapNotApplied:
        raise
    except Exception as error:  # noqa: BLE001 - before any write: the cold init is untouched
        # THE BREAKAGE THIS PREVENTS (WOOF woof hex 0.4.10 switch candidate, 2026-10-31): every check below raised
        # into the init door, which removed the init and refused the run, so one stale table date stopped every GFS
        # hex init on Noah. A check that fails here means the remap does not apply; the init keeps the cold-start
        # soil every init carried before the remap (native MPAS-A), and the door names why.
        raise SoilRemapNotApplied(str(error) if isinstance(error, ValueError)
                                  else f"{type(error).__name__}: {error}") from error
    if not plan['receipt']['applied']:
        return plan['receipt']
    new_sm, new_sw, receipt = plan['smois'], plan['sh2o'], plan['receipt']
    import json
    from pathlib import Path
    from netCDF4 import Dataset
    with NETCDF, Dataset(path, 'r+') as target:
        for name, values in [('smois', new_sm), ('sh2o', new_sw)]:
            var = target[name]
            if var.dimensions[:1] == ('Time',): var[0] = values
            else: var[:] = values
    # A sidecar avoids rewriting a multi-GB classic NetCDF just to extend its
    # header. The init provenance also embeds this receipt before hashing output.
    receipt_path = Path(str(path) + '.soil-remap.json')
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    return receipt


def _cold_remap_plan(path, donor, contract, start_time):
    """Everything remap_cold_init decides, reading only: the new soil and its receipt, or a clean pass."""
    import hashlib
    from pathlib import Path
    from netCDF4 import Dataset, num2date
    from scipy.spatial import cKDTree
    from .land_state import context, read, porosity, validate_land, LAND_ATTRIBUTE
    from woof.hex.mpasphys.noah_v842 import LANDUSE_URBAN_INDEX
    spec = contract['source']; names = spec['fields']

    def clean_pass(reason, **counts):
        return {'receipt': {'applied': False, 'reason': reason, 'contract': contract['id'], **counts}}
    # No calendar window: what defines the contract is read off the donor below (donor_setup_mismatch), so an
    # unchanged GFS keeps it. THE BREAKAGE THIS PREVENTS: 437ae5ec's valid_through 2026-10-28 (the day it was
    # written) refused every GFS init after that date (WOOF woof hex 0.4.10 switch candidate, 2026-10-31).
    with NETCDF, Dataset(path) as target:
        if LAND_ATTRIBUTE in target.ncattrs():
            # A carried warm land state is already the target model's soil; converting it again would double it.
            return clean_pass("the init carries a warm land state; its soil is already the target land model's")
        ctx = context(target)
        sm = read(target['smois']); sw = read(target['sh2o']); st = read(target['tslb'])
        if sm.shape[1] != len(contract['target']['soil_layer_depths_m']):
            raise SoilRemapNotApplied(f"the init has {sm.shape[1]} soil layers, the contract's target has "
                                      f"{len(contract['target']['soil_layer_depths_m'])}")
        if not np.allclose(read(target['dzs']), contract['target']['soil_layer_depths_m'], rtol=0, atol=1e-7):
            raise SoilRemapNotApplied("the init's soil layer depths are not the contract's target layers")
        cap = porosity(ctx, len(sm)); target_ids = np.flatnonzero(cap < 1)
        lat = read(target['latCell']); lon = read(target['lonCell'])
        before_violations = int(np.count_nonzero((sm > cap[:, None]) | (sw > sm) | (sw < 0)))
    if target_ids.size == 0:
        # An all-water mesh (an open-ocean region or storm-following box) has no soil to remap. Before, the empty
        # donor query reached km.max() of nothing and the init was refused.
        return clean_pass('no land soil cell on this mesh: nothing to remap',
                          cold_before_bound_violations=before_violations)
    soil = np.asarray(ctx['isltyp'], dtype=int).copy()
    soil[(soil == 14) & (np.asarray(ctx['xice']) == 0)] = 7
    target_knots = knots_from_classes(soil[target_ids], np.array(contract['target']['soil_knots'], dtype='f4'))
    lu = np.asarray(ctx['mminlu']).tobytes().decode().strip(' \x00')
    if lu not in LANDUSE_URBAN_INDEX:
        raise SoilRemapNotApplied(f"the static's land-use table {lu!r} has no urban class in the contract's target")
    urban = np.asarray(ctx['ivgtyp'])[target_ids] == LANDUSE_URBAN_INDEX[lu]
    target_knots[urban] = np.asarray(contract['target']['urban_knots'], dtype='f4')
    if not np.array_equal(target_knots[:, -1], cap[target_ids]):
        raise SoilRemapNotApplied('target hydraulic table disagrees with live Noah porosity')
    with NETCDF, Dataset(donor) as ds:
        ds.set_auto_mask(False)
        mismatch = donor_setup_mismatch(ds, contract)
        if mismatch:
            raise SoilRemapNotApplied(f"the soil donor is not the analysis this contract describes: {mismatch}")
        t = ds['time']; dt = num2date(t[0], t.units, only_use_cftime_datetimes=False)
        if dt.strftime('%Y-%m-%d_%H:%M:%S') != start_time:
            raise SoilRemapNotApplied('soil donor time differs from initialization')
        land = np.asarray(ds[names['land']][0])
        veg = np.asarray(ds[names['vegetation_class']][0])
        eligible = (land == spec['land_value']) & (veg != spec['ice_vegetation_class'])
        ij = np.argwhere(eligible)
        classes = np.asarray(ds[names['soil_class']][0])[eligible]
        limits = contract['source_model'].get('class_limits', {})
        for field, values in ((names['soil_class'], classes), (names['vegetation_class'], veg[eligible])):
            if field in limits and values.size and np.nanmax(values) > limits[field]:
                raise SoilRemapNotApplied(f"the soil donor's {field} reaches class {np.nanmax(values):g}, beyond the "
                                          f"contract's {limits[field]} (another class set)")
        knots = knots_from_classes(classes, np.array(spec['soil_knots'], dtype='f4'))
        gv = np.asarray(ds[names['vegetation_fraction']][0])[eligible] * spec['vegetation_fraction_scale']
        if not np.isfinite(gv).all() or np.any((gv < 0) | (gv > 1)):
            raise ValueError('source vegetation fraction is outside declared units')
        urban = veg[eligible] == spec['urban_class']
        if spec['urban_vegetation_blend']:
            knots[urban] = (np.array(spec['urban_knots'], dtype='f4')[None, :] * (1-gv[urban,None])
                            + knots[urban] * gv[urban,None])
        else:
            knots[urban] = spec['urban_knots']
        source_sm = np.stack([np.asarray(ds[n][0])[eligible] for n in names['moisture']], axis=1)
        source_sw = np.stack([np.asarray(ds[n][0])[eligible] for n in names['liquid']], axis=1)
        if source_sm.shape[1] != sm.shape[1] or spec['soil_layer_depths_m'] != contract['target']['soil_layer_depths_m']:
            raise ValueError('source and target soil layer geometry differ')
        good, qc = donor_quality(source_sm, source_sw, knots[:, -1])
        slat = np.deg2rad(np.asarray(ds[names['latitude']][:])[ij[:,0]])
        slon = np.deg2rad(np.asarray(ds[names['longitude']][:])[ij[:,1]])
    def xyz(la, lo):
        return np.column_stack((np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)))
    ids = np.flatnonzero(good)
    distances, nearest = cKDTree(xyz(slat[good], slon[good])).query(xyz(lat[target_ids], lon[target_ids]), workers=-1)
    nearest = ids[nearest]
    km = 2*6371.229*np.arcsin(distances/2)
    # THE BREAKAGE THIS PREVENTS (shape1-mesh, an RTX 4090 host, 2026-10-29): a land cell the static resolves but the donor's
    # land mask does not (Kerguelen, Tahiti: 3,362 and 3,403 km from the nearest admitted GFS soil column) refused the
    # WHOLE init, so a 20 km uniform globe and a 2 km zoom globe over Tahiti could not start from GFS at all. Soil
    # from 3,000 km away is still never used: such a cell keeps the cold init's own soil (what every init carried
    # before this remap), the receipt counts and places it, and the land gate below still checks it.
    reached = np.isfinite(km) & (km <= contract['max_donor_distance_km'])
    if not reached.any():
        # Every land cell is beyond the bound (a small island region GFS's land mask does not resolve): each keeps its
        # cold-start soil, as the cells beyond the bound do below. Before, this refused the whole init.
        return clean_pass(f"no land cell has an admitted soil donor within {contract['max_donor_distance_km']:g} km; "
                          'every land cell keeps its cold-start soil',
                          cells_beyond_donor_bound={'cells': int(target_ids.size),
                                                    'max_donor_distance_km': float(km.max(initial=0))})
    converted, result = remap_relative_wetness(source_sm[nearest[reached]], knots[nearest[reached]],
                                               target_knots[reached])
    fraction = np.divide(source_sw[nearest[reached]], source_sm[nearest[reached]], out=np.zeros_like(converted),
                         where=source_sm[nearest[reached]] != 0)
    new_sm, new_sw = sm.copy(), sw.copy()
    new_sm[target_ids[reached]] = converted
    new_sw[target_ids[reached]] = converted * fraction
    kept = target_ids[~reached]
    # A kept cell holds the native cold-start soil, which can exceed its own class's porosity: the cold init carries
    # the source model's moisture in the SOURCE's soil classes (3,520 such cells in a 20 km GFS cold init, 2026-10-28
    # 12Z). The remap converts every reached cell into the target classes; a kept cell stays exactly as native MPAS-A
    # starts it, and Noah's SSTEP caps SMC at SMCMAX on the first step, draining the excess as runoff
    # (module_sf_noahlsm.F:4018-4030, woof/hex/mpasphys/noah_v842.py). So the gate below checks every cell this remap
    # writes or vouches for, and counts, rather than refuses, the untouched kept cells.
    # THE BREAKAGE THIS PREVENTS (shape1-mesh, two-card system, 2026-10-29): the 20 km GFS globe still refused after abf837a3,
    # "soil bounds cell=522193 layer=0: sh2o=0.0 smois=0.468 porosity=0.434" -- a Kerguelen cell (-49.1, 70.4) whose
    # cold soil is GFS's saturated 0.468 on a sandy-loam target class, a cell this remap never touched.
    kept_violations = int(np.count_nonzero((sm[kept] > cap[kept, None]) | (sw[kept] > sm[kept]) | (sw[kept] < 0)))
    unreached = {'cells': int(kept.size),
                 'max_donor_distance_km': float(km[~reached].max(initial=0)) if kept.size else 0.0,
                 'kept': 'cold init soil (native MPAS-A cold start)',
                 'bound_violations': kept_violations,
                 'cells_latlon_deg': [[round(float(np.degrees(lat[i])), 3), round(float(np.degrees(lon[i])), 3)]
                                      for i in kept[:50]]}
    # The same gate as every DA boundary, before modifying the cold file, on every cell but the untouched kept ones.
    checked = np.ones(len(sm), dtype=bool); checked[kept] = False
    per_cell = {k: (np.asarray(v)[checked] if np.ndim(v) == 1 and np.shape(v)[0] == len(sm) else v)
                for k, v in ctx.items()}
    validate_land(dict(smois=new_sm[checked], sh2o=new_sw[checked], tslb=st[checked]), per_cell)
    with open(donor, 'rb') as stream:
        donor_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    import json
    contract_digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    receipt = {**result, **qc, 'contract': contract['id'], 'contract_sha256': contract_digest,
               'donor': str(Path(donor).resolve()), 'donor_sha256': donor_digest,
               'source_valid_time': start_time, 'spatial_method': 'nearest-valid-soil-on-sphere',
               'maximum_donor_distance_km': float(km[reached].max(initial=0)),
               'cells_beyond_donor_bound': unreached,
               'cold_before_bound_violations': before_violations,
               'cold_after_bound_violations': kept_violations,
               'target_changed_moisture_values': int(np.count_nonzero(new_sm != sm)),
               'target_changed_liquid_values': int(np.count_nonzero(new_sw != sw)),
               'water_ice_columns_unchanged': int(len(sm)-len(target_ids))}
    return {'smois': new_sm, 'sh2o': new_sw, 'receipt': {'applied': True, **receipt}}


#: The init's land surface -> the soil model row of woof's land-state table
#: whose hydraulics it runs (woof/data/soil/land-state.v1.json).
LAND_SURFACE_SOIL_MODEL = {"noah": "noah", "noahmp": "noah", "ruc": "ruc"}

#: (source, target) soil models whose water a start copies as published although the soils differ, as real.exe and
#: native MPAS-A copy it. woof's table (``copy_pairs`` in land-state.v1.json) names its own; ECMWF's water on Noah's
#: soils is here for a woof whose table lacks that row. Moved by the index remap, IFS starts on Noah were worse against
#: stations: 2 m temperature 2.52 -> 3.32 C over Iowa (28 Jul 2026 12Z), 1.21 -> 1.67 C over Spain (24 Jun 2026 06Z),
#: 1.43 -> 1.43 C over Arkansas (12 Aug 2026 12Z). docs/init-sources.md.
COPY_PAIRS = (("htessel", "noah"),)


def copied_pair(source_model, target_model):
    """True where the start keeps the source's water as published: this module's pairs and woof's table's."""
    from woof.ingest.land_state import load_rules
    rows = {(row["source"], row["target"]) for row in load_rules().get("copy_pairs", ())}
    return (source_model, target_model) in {*COPY_PAIRS, *rows}


def _read_soil(path):
    """(smois, sh2o or None, level depths, soil class, land, latitude, longitude) of an init; angles in degrees."""
    from netCDF4 import Dataset
    from .land_state import read

    with NETCDF, Dataset(path) as init:
        sm = read(init['smois']).astype(np.float64)
        sw = read(init['sh2o']).astype(np.float64) if 'sh2o' in init.variables else None
        depths = read(init['zs']).astype(np.float64)
        if depths.ndim == 2:
            depths = depths[0]
        soil = np.asarray(read(init['isltyp']), dtype=np.int64)
        if 'landmask' in init.variables:
            land = np.asarray(read(init['landmask'])) == 1
        else:
            land = np.asarray(read(init['xland'])) == 1
        place = [np.degrees(np.asarray(read(init[name]), dtype=np.float64)) if name in init.variables else None
                 for name in ('latCell', 'lonCell')]
    if sm.ndim != 2 or depths.shape != (sm.shape[1],):
        raise ValueError(f'soil conversion: smois {sm.shape} and zs {depths.shape} disagree')
    return sm, sw, depths, soil, land, *place


def _shares_of(path):
    from netCDF4 import Dataset
    with NETCDF, Dataset(path) as init:
        init.set_auto_mask(False)
        return soil_shares(init.variables)


def _write_soil(path, sm, sw, levels, converted):
    """Put ``converted`` (cells, levels) on the chosen levels; liquid water keeps its fraction of the total."""
    from netCDF4 import Dataset

    new_sm = sm.copy()
    new_sm[:, levels] = converted
    names = [('smois', new_sm)]
    if sw is not None:
        fraction = np.divide(sw, sm, out=np.zeros_like(sw), where=sm > 0)
        names.append(('sh2o', np.where(np.isfinite(sw), np.where(levels[None, :], new_sm * fraction, sw), sw)))
    with NETCDF, Dataset(path, 'r+') as init:
        for name, values in names:
            var = init[name]
            values = values.astype(var.dtype)
            if var.dimensions[:1] == ('Time',):
                var[0] = values
            else:
                var[:] = values


def remap_deep_soil_levels(path, *, keep_above_m, source_model, source_id, land_surface):
    """Move a deep-soil donor's moisture onto the init's own land-model hydraulics.

    A packaged source that publishes one soil layer (ECCC's HRDPS and RDPS)
    carries the layers below it from a declared donor (woof's
    ``soil_layers.deep_donor``: GFS's Noah layers at the same valid time,
    written into the WPS box).  After the init, the levels deeper than
    ``keep_above_m`` hold that donor's moisture on Noah's hydraulics.  For a
    RUC init they are moved onto RUC's by relative wetness, cell by cell on
    the init's own soil class -- the one formula and table WOOF-ArWen's land-state
    remap uses (``woof.ingest.land_state.soil_moisture_index_remap``); the
    source's own levels above are kept as published.  Noah to Noah is the
    identity and writes nothing.  Liquid water keeps its fraction of the
    total.  Returns the receipt, also written beside the init.
    """
    import json
    from pathlib import Path
    from woof.ingest.land_state import soil_moisture_index_remap

    target = LAND_SURFACE_SOIL_MODEL.get(str(land_surface))
    if target is None:
        raise ValueError(f'deep soil remap: no soil model row for land surface {land_surface!r}')
    sm, sw, depths, soil, land, _, _ = _read_soil(path)
    deep = depths > float(keep_above_m) + 1e-6
    receipt = {'schema': 'hex.deep-soil-remap/v1', 'donor': source_id, 'donor_soil_model': source_model,
               'target_soil_model': target, 'land_surface': land_surface,
               'levels_m': depths.round(4).tolist(), 'kept_levels_m': depths[~deep].round(4).tolist(),
               'remapped_levels_m': depths[deep].round(4).tolist()}
    if source_model == target or not deep.any():
        receipt['moisture'] = 'copied: the donor and the init share a soil model'
    else:
        cells = land & (soil != 14)
        converted, result = soil_moisture_index_remap(sm[:, deep].T, soil, source_model=source_model,
                                                      target_model=target, land=cells)
        shares = _shares_of(path) if target == 'ruc' else None
        if shares is not None:
            converted[:, cells], mixed = on_the_soils_of_the_cell(converted[:, cells], soil[cells], shares[cells])
            result = {**result, 'cells_on_the_mean_of_their_soils': mixed}
        receipt.update(result)
        _write_soil(path, sm, sw, deep, converted.T)
    Path(str(path) + '.deep-soil.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    return receipt


def source_soil_model(fields):
    """(soil model row or None, its layers in cm) of a first guess, from the soil layers the decoded file carries.

    The rows are those of woof's land-state table, each with the layers its land model has. A source may publish only
    the top of its column (AIFS: 0-7 and 7-28 cm), so the file's layers are matched from the surface down. A file on
    soil nodes (SOILM..., RUC's and ICON's) is known by all of its nodes, each given as a layer of no thickness.
    """
    import re
    from woof.ingest.land_state import load_rules

    layers = sorted((int(m.group(1)), int(m.group(2))) for name in fields
                    if (m := re.fullmatch(r'SM(\d{3})(\d{3})', str(name))))
    # An HRRR file for a four-layer land model also keeps RUC's nine nodes (SM004004): the start reads the layers.
    layers = [pair for pair in layers if pair[0] < pair[1]] or layers
    nodes = sorted(int(m.group(1)) for name in fields if (m := re.fullmatch(r'SOILM(\d{3})', str(name))))
    for name, row in load_rules()['soil_models'].items():
        for ladder in row.get('layer_ladders_cm', ()):
            if layers and [tuple(pair) for pair in ladder][:len(layers)] == layers:
                return name, layers
        if nodes and nodes in row.get('node_ladders_cm', ()):
            return name, [(depth, depth) for depth in nodes]
    return None, layers or [(depth, depth) for depth in nodes]


def warn_of_unknown_soil(model, layers):
    """Print that soil water is copied from soils woof's table does not name; ICON's was, until 0.7.15, in silence."""
    import sys
    if model is None and layers:
        print(f"warning: soil water copied without conversion: the source's layers {[list(pair) for pair in layers]} cm "
              "match no soil model in woof's land-state table, so it may sit wrongly between this land model's wilting "
              "point and field capacity", file=sys.stderr, flush=True)


def reads_as_published(source_model, target_model='noah'):
    """Noah and the WOOF-ArWen route's Noah-MP hold Noah's layers on Noah's soils; a column with no soil model row stays as it is."""
    return source_model in (None, target_model)


def _remap_by_texture(theta, soil, *, source_model, target_model, land):
    """The index remap with the source's class taken from the target's texture, for woof before 3.0.19.

    Those releases' function takes no position and has no porosity for the source, so water above field capacity ran
    past the target's saturation, and a class could be read that cannot hold the water found. Here such a class gives
    way to the one of least porosity that holds it, and water above field capacity keeps its place between field
    capacity and saturation, as gpuwm 3.0.19 does with its own map of ECMWF's classes.
    """
    from woof.ingest.land_state import _hydraulics, load_rules
    from ..gfs_v17_rows.ecmwf import HTESSEL_KNOTS

    rules = load_rules()
    if rules['soil_models'][source_model]['hydraulics'] != 'htessel':
        raise ValueError(f'no porosity is known for the soils of {source_model!r}')
    of_texture = rules['hydraulics']['htessel']['class_from_stas']
    classes = np.zeros(soil.shape, dtype=np.int64)
    for texture, number in of_texture.items():
        if texture != 'comment':
            classes[soil == int(texture)] = int(number)
    wilt_t, field_t, dry_t, full_t = _hydraulics(rules, target_model, soil)
    cells = land & (classes > 0) & np.isfinite(wilt_t) & np.isfinite(field_t) & np.isfinite(theta).all(axis=0)
    peak = np.where(cells, np.where(np.isfinite(theta), theta, 0.0).max(axis=0), 0.0)
    too_wet = cells & (peak > HTESSEL_KNOTS[classes, 3] + 0.005)
    replaced = np.zeros_like(cells)
    order = 1 + np.argsort(HTESSEL_KNOTS[1:7, 3], kind='stable')     # the six soils ECMWF's water is found on
    for number in order:
        take = too_wet & ~replaced & ((peak <= HTESSEL_KNOTS[number, 3] + 0.005) | (number == order[-1]))
        classes[take] = number
        replaced |= take
    _, wilt_s, field_s, full_s = np.where(cells, HTESSEL_KNOTS[np.where(cells, classes, 1)].T, np.nan)
    with np.errstate(invalid='ignore'):
        below = wilt_t + (theta - wilt_s) / (field_s - wilt_s) * (field_t - wilt_t)
        above = field_t + np.minimum((theta - field_s) / (full_s - field_s), 1.0) * (full_t - field_t)
        moved = np.clip(np.where(theta > field_s, above, below), dry_t, full_t)
    return np.where(cells, moved, theta), {
        'moisture': 'soil-moisture index remap', 'source_soil_model': source_model, 'target_soil_model': target_model,
        'source_soil_class': "the target's texture (this woof has no map of the source's classes)",
        'cells_converted': int(cells.sum()), 'cells_class_could_not_hold_the_water': int(replaced.sum()),
        **({'level_mean_before': [round(float(v), 4) for v in theta[:, cells].mean(axis=1)],
            'level_mean_after': [round(float(v), 4) for v in moved[:, cells].mean(axis=1)]} if cells.any() else {})}


def soils_of_the_cell(soil, shares, *, model='ruc'):
    """``(most common, mean, several)``: wilting point, field capacity, dry and full water of each cell's most common soil
    and of the mean of all its soils by area (open water left out), and the cells that hold more than one."""
    from woof.ingest.land_state import _hydraulics, load_rules
    soil, rules = np.asarray(soil, dtype=np.int64), load_rules()
    shares = np.where(np.isfinite(shares), np.asarray(shares, dtype=np.float64), 0.0)
    one = np.stack(_hydraulics(rules, model, soil))
    each = np.stack(_hydraulics(rules, model, np.arange(1, shares.shape[1] + 1)))
    known = np.isfinite(each).all(axis=0)
    area = shares[:, known].sum(axis=1)
    single = shares[np.arange(soil.size), np.clip(soil, 1, shares.shape[1]) - 1]
    return (one, (each[:, known] @ shares[:, known].T) / np.where(area > 0, area, 1.0),
            np.isfinite(one).all(axis=0) & (area > 0) & (single < area))


def on_the_soils_of_the_cell(theta, soil, shares, *, model='ruc'):
    """``theta`` (levels, cells) on the cell's most common soil, moved onto the mean of all its soils.

    ``shares``: (cells, classes), the fraction of each soil class (the start file's ``soilf``).  RUC as the RRFS suites run
    it (``mosaic_soil = 1``, land_soilvegin) weighs its wilting point, field capacity, dry and full water by those
    fractions, open water left out.  THE BREAKAGE THIS FIXES (science check, 23 Dec 2026): the start took the most common
    soil alone, so in every cell of more than one soil RUC saw another wetness than the source's: 0.04 to 0.05 rms of the
    range between wilting point and field capacity in Iowa, 0.11 to 0.14 in Florida.  A cell of one soil keeps its words.
    """
    theta = np.asarray(theta, dtype=np.float64)
    one, mean, several = soils_of_the_cell(soil, shares, model=model)
    cells = several & np.isfinite(theta).all(axis=0)
    (wilt, field, _, full), (wilt_m, field_m, dry_m, full_m) = one, mean
    with np.errstate(invalid='ignore', divide='ignore'):
        below = wilt_m + (theta - wilt) / (field - wilt) * (field_m - wilt_m)
        above = field_m + (theta - field) / (full - field) * (full_m - field_m)
        moved = np.clip(np.where(theta > field, above, below), dry_m, full_m)
    return np.where(cells, moved, theta), int(cells.sum())


def soil_shares(variables):
    """The fraction of each soil class (cells, classes) an init file carries, or None."""
    if 'soilf' not in variables:
        return None
    shares = np.asarray(variables['soilf'][...])
    return shares[0] if shares.ndim == 3 else shares


def source_water_on(target_model, theta, soil, *, shares=None, **given):
    """``theta`` (levels, cells) moved from the source's soils to ``target_model``'s, in RUC onto all soils of the cell
    where ``shares`` (``soil_shares``) names them."""
    moved, record = _on_the_most_common_soil(target_model, theta, soil, **given)
    if target_model == 'ruc' and shares is not None:
        moved, land = np.array(moved), np.asarray(given['land'], dtype=bool)
        moved[:, land], mixed = on_the_soils_of_the_cell(moved[:, land], np.asarray(soil)[land], np.asarray(shares)[land])
        record = {**record, 'cells_on_the_mean_of_their_soils': mixed}
    return moved, record


def _on_the_most_common_soil(target_model, theta, soil, *, source_model, land, latitude=None, longitude=None,
                             spacing_deg=None, soil_source=None):
    """woof's one function.

    ``soil_source`` is the source's name in the decoded file: woof's table gives ERA5 its own map of soils, not the
    9 km IFS's (a woof before 3.1 has no such word and reads both against the IFS's)."""
    import inspect
    from woof.ingest.land_state import soil_moisture_index_remap

    if source_model == 'noah':                        # the texture is the source's own class: no map, no position
        return soil_moisture_index_remap(theta, soil, source_model=source_model, target_model=target_model, land=land)
    takes = inspect.signature(soil_moisture_index_remap).parameters
    if 'latitude' not in takes:
        return _remap_by_texture(theta, soil, source_model=source_model, target_model=target_model, land=land)
    return soil_moisture_index_remap(theta, soil, source_model=source_model, target_model=target_model, land=land,
                                     latitude=latitude, longitude=longitude, source_spacing_deg=spacing_deg,
                                     **({'soil_source': soil_source} if 'soil_source' in takes else {}))


def _within_pores(path, target):
    """No level of an init's soil starts with more water than the target's soil has room for.

    THE BREAKAGE THIS PREVENTS (Tyrol, IFS 20 Dec 2026 12Z, 3 km): ECMWF's soils have larger pores than Noah's, so its
    water copied as published stood over saturation in the top layer of 1,946 of 13,318 snow-free land cells, and the
    first hour shed it. Strict numerics keeps the copy, as native MPAS-A does."""
    from woof.ingest.land_state import _hydraulics, load_rules
    from .. import numerics

    if numerics.is_strict():
        return {}
    sm, sw, _, soil, land, _, _ = _read_soil(path)
    full = _hydraulics(load_rules(), target, soil)[3]
    over = (land & (soil != 14) & np.isfinite(full))[:, None] & (sm > full[:, None] + 1e-6)
    if over.any():
        _write_soil(path, sm, sw, np.ones(sm.shape[1], dtype=bool), np.where(over, full[:, None], sm))
    return {'held_at_saturation': {'cells_per_level': [int(v) for v in over.sum(axis=0)]}}


def convert_source_soil(path, *, fields, land_surface, spacing_deg=None, enabled=True, soil_source=None):
    """Move an init's soil water from the soils of the source's land model to those of the model it starts.

    The water keeps its place between wilting point and field capacity. A pair of ``copied_pair`` keeps the volume:
    ECMWF's water on Noah's soils (Noah, the WOOF-ArWen route's Noah-MP), as real.exe and native MPAS-A keep it.
    ``fields`` are the first guess's field names, ``soil_source`` the source its soil records name. Returns the receipt; the file changes only when the source's soil
    model is known and is not one the start reads as published.
    """
    model, layers = source_soil_model(fields)
    warn_of_unknown_soil(model, layers)
    target = LAND_SURFACE_SOIL_MODEL.get(str(land_surface))
    receipt = {'schema': 'hex.source-soil/v1', 'source_soil_model': model, 'source_layers_cm': [list(p) for p in layers],
               'target_soil_model': target, 'land_surface': land_surface}
    if reads_as_published(model) or model == target:
        return {**receipt, 'moisture': 'as published'}
    if copied_pair(model, target):
        return {**receipt, 'moisture': f'as published: {model} water on {target} soils is copied, as real.exe does',
                **(_within_pores(path, target) if enabled else {})}
    if not enabled:
        return {**receipt, 'moisture': 'as published: --soil-remap off'}
    if target is None:
        raise ValueError(f'no soil model row for land surface {land_surface!r}')
    sm, sw, _, soil, land, latitude, longitude = _read_soil(path)
    converted, result = source_water_on(target, sm.T, soil, source_model=model, land=land & (soil != 14),
                                        latitude=latitude, longitude=longitude, spacing_deg=spacing_deg,
                                        soil_source=soil_source, shares=_shares_of(path) if target == 'ruc' else None)
    _write_soil(path, sm, sw, np.ones(sm.shape[1], dtype=bool), converted.T)
    return {**receipt, **result}
