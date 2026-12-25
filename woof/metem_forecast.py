"""Prepare WPS met_em through native initialization and the shared forecast runtime."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import timedelta
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np

from woof.forecast_initialization import DomainInitialization
from woof.ingest.metem import read_met_em_terrain
from woof.vertical_adaptation import (
    TerrainField, adapt_experiment_vertical,
    vertical_coordinate_receipt as _vertical_coordinate_receipt)
from woof.progress_log import ProgressOptions, add_progress_arguments
from woof.wrfinput_forecast import (RENDER_ROOT_NAME, WrfTreeInputs, WrfLanduseIdentity,
    _sha, announce_render_readiness, arm_door_first_products, door_render_plan,
    draw_door_products, stop_door_renders)



def _announce_adaptation(sentence: str) -> None:
    """Say, once, that the run is not on the configured vertical coordinate."""

    from woof.explain import warn

    warn(sentence,
         "WRF v4.6.1 dyn_em/nest_init_utils.F:1158-1182 calls a column "
         "the coordinate cannot order fatal and names reducing etac as "
         "the remedy, and a column it only just orders keeps one layer "
         "too thin to integrate, which a lower etac thickens; the etac is "
         "derived here from the terrain the met_em files carry and "
         "applied, so the prepared inputs, their receipt and the forecast "
         "all carry the same coordinate.  p_top is untouched.")


def _json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n', encoding='utf-8')


@dataclass(frozen=True)
class MetemDomainBundle:
    grid_id: int
    cache: Path
    cache_identity: dict
    cache_reader: object
    static_fields: dict
    authority_sha256: dict
    geog_selection: WrfLanduseIdentity
    fractional_seaice: bool
    isoilwater: int


def born_from_parent_state(domain, parent_node, *, coord, base, static, window=None,
                           scratch_arena=None, dycore_state_workspace=None, array_module=None):
    """WRF's ``fine_input_stream = 2`` atmosphere for a nest, on its own ground.

    med_nest_initial (share/mediation_integrate.F) interpolates the whole nest
    from its LIVE parent (woof.ingest.nest_init.parent_only_init, the
    full-parent SINT) and then adopts the nest's own terrain: adjust_tempqv
    corrects theta and qv for the change of base column mass, and start_domain
    re-derives the base state and the diagnostics.  The ground here is the one
    the nest's preparation built from its met_em, ``coord``, ``base`` and the
    map factors in ``static``, loaded as a cache restore loads them, because a
    resumed run rebuilds the nest from that preparation before it reads the
    checkpoint, and the setup fingerprint must then match.  Unlike wrf.exe the
    rim terrain is not blended toward the parent: every nest of this door
    stands on its unblended met_em HGT_M, at the run start too, so press_adj,
    which corrects for blended minus own terrain, is zero.

    ``window`` is a rectangle of the nest's mass cells (a row slab of a nest
    that streams); ``base`` and ``static`` are then those rows.  Every step is
    column-local and the rounding clamp of the number moments is sized by the
    parent's own peak, which no slab changes, so a nest born in slabs is the
    nest born whole, bit for bit.  ``array_module`` is
    :class:`woof.core.state.DomainState`'s setup seam (NumPy for a test).
    Returns ``(state, receipt)``.
    """
    from woof.core.diagnostics import update_diagnostics
    from woof.core.nest_interp import adjust_tempqv
    from woof.core.state import adopt_wrf_theta_carrier
    from woof.ingest.nest_init import (POSITIVE_DEFINITE_MOMENTS, _clamp_one_moment,
                                        parent_only_init, seed_rk_time_t_copies)
    cfg = domain.run
    if window is not None:
        rows, columns = window
        cfg = replace(cfg, ny=rows.stop - rows.start, nx=columns.stop - columns.start)
    state = parent_only_init(
        domain, parent_node, window=window, clamp_undershoot=False,
        **({} if scratch_arena is None else {'scratch_arena': scratch_arena}),
        **({} if dycore_state_workspace is None else
           {'dycore_state_workspace': dycore_state_workspace}),
        **({} if array_module is None else {'array_module': array_module})).state
    clamped = {}
    for name in POSITIVE_DEFINITE_MOMENTS:
        donor = getattr(parent_node.state, name, None)
        if donor is None:
            # A moment the parent's scheme does not carry was diagnosed on the
            # nest, not interpolated: its own field is the only scale there is.
            donor = getattr(state, name, None)
        entry = _clamp_one_moment(getattr(state, name, None), reference=donor)
        if entry is not None:
            clamped[name] = entry
    def host64(value):
        return np.asarray(value.get() if hasattr(value, 'get') else value, dtype=np.float64)
    parent_ht, parent_mub = host64(state.ht), host64(state.mub2d)
    use_theta_m = int(getattr(cfg, 'use_theta_m', 0))
    theta_300 = (state.prognostic_theta() if use_theta_m else
                 state.total_theta()) - np.float32(300.0)
    save_mub = state.mub2d.copy()
    pressure_perturbation = state.p - (state.pb if state.pb.ndim == 3 else state.pb[:, None, None])
    state.load_base(coord, base)
    state.set_map_coriolis(static['MAPFAC_M'], static['MAPFAC_U'], static['MAPFAC_V'],
                           static['F'], static['E'], sina=static['SINALPHA'],
                           cosa=static['COSALPHA'], msfv_inv=static.get('MF_VX_INV'))
    adjust_tempqv(state.mub2d, save_mub, state.c3h, state.c4h, float(state.p_top),
                  theta_300, pressure_perturbation, state.qv, use_theta_m=use_theta_m)
    state.thp[...] = (theta_300 + np.float32(300.0)
                      - (state.thb if state.thb.ndim == 3 else state.thb[:, None, None]))
    update_diagnostics(state, cfg.hypsometric_opt)
    # The cache door's own order: strict mode holds theta as WRF's t.
    adopt_wrf_theta_carrier(state)
    seeded = seed_rk_time_t_copies(state)
    return state, {
        'ground': "the nest's prepared own-grid terrain (met_em HGT_M)",
        'adjustment': 'adjust_tempqv + start_domain base/EOS re-derivation; no rim blend',
        'terrain_max_abs_shift_m': float(np.max(np.abs(host64(state.ht) - parent_ht))),
        'mub_max_abs_shift_pa': float(np.max(np.abs(host64(state.mub2d) - parent_mub))),
        'positive_definite_clamp': clamped, 'rk_seeds_refreshed': list(seeded)}


def _merge_birth_slabs(rows):
    """One nest's birth account from its slabs' (a resident birth has one)."""
    merged = dict(rows[0], positive_definite_clamp={})
    for key in ('terrain_max_abs_shift_m', 'mub_max_abs_shift_pa'):
        merged[key] = max(row[key] for row in rows)
    for row in rows:
        for name, entry in row['positive_definite_clamp'].items():
            held = merged['positive_definite_clamp'].get(name)
            merged['positive_definite_clamp'][name] = entry if held is None else {
                'cells': held['cells'] + entry['cells'], 'tolerance': entry['tolerance'],
                'reference_peak': entry['reference_peak'],
                'peak': max(held['peak'], entry['peak']),
                'most_negative': min(held['most_negative'], entry['most_negative'])}
    return merged


class MetemInitialization:
    """Only the restoration/physics seam varies; all stepping stays shared.

    ``delayed_nests`` are the nests that start later than d01
    (:class:`woof.metem_door.DelayedNest`).
    """

    def __init__(self, inputs, *, delayed_nests=()):
        self.inputs = inputs
        self.lateral_boundaries = inputs.boundaries
        from woof.case_data import trace_gas_overrides_from_config
        self.trace_gas_overrides = trace_gas_overrides_from_config(
            inputs.experiment_config,
            expected_sha256=inputs.authority_sha256["experiment_config"])
        from woof.metem_door import NEST_BIRTH_PARENT
        #: The nests that start later than d01, by grid id.  Empty for a
        #: tree whose domains start together.
        self.delayed_nests = {int(nest.grid_id): nest for nest in delayed_nests}
        #: The nests born from their live parent: they read no forcing
        #: snapshot at their start, so the tree's clock does not hold them
        #: to the forcing-seam rule (woof.experiment.validate_boundary_timing).
        self.live_born_children = tuple(
            gid for gid, nest in sorted(self.delayed_nests.items())
            if nest.birth == NEST_BIRTH_PARENT)
        #: One receipt per delayed birth, in birth order (nest-births.json).
        self.birth_receipts = []

    def _delayed_nest(self, node, bundle, start_time):
        """The nest this door resolved for ``node``, checked at its birth."""
        gid = int(node.cfg.grid_id)
        nest = self.delayed_nests.get(gid)
        if nest is None:
            raise RuntimeError(f'd{gid:02d} activates after d01, but the met_em door resolved '
                               'no delayed start for it')
        if nest.start_time != start_time:
            raise RuntimeError(f'd{gid:02d} activates at {start_time.isoformat()}, but its met_em '
                               f'start is {nest.start_time.isoformat()}')
        stamped = dict(bundle.cache_reader.metadata.get('user', {})).get('delayed_start')
        if stamped != nest.receipt():
            raise ValueError(f'd{gid:02d} prepared cache records delayed start {stamped!r}, not '
                             f'{nest.receipt()!r}; prepare this nest from its met_em at its start')
        return nest

    def _record_birth(self, node, nest, slabs=None):
        """Keep one birth's receipt and say at the terminal what it was."""
        domain = node.cfg
        gid, parent = int(domain.grid_id), int(domain.parent_id)
        receipt = {'grid_id': gid, 'parent_grid_id': parent, **nest.receipt()}
        when = f'{nest.start_time:%Y-%m-%d_%H:%M:%S}'
        if slabs is None:
            receipt['atmosphere_source'] = 'own met_em analysis at the nest start'
            said = f'started at {when} from its own {nest.met_em.name} (fine_input_stream = 0)'
        else:
            from woof.core.streamed_relocation import StreamedChildReconstruction
            row = _merge_birth_slabs(slabs)
            receipt.update(row, static_and_land_source=nest.met_em.name,
                atmosphere_source=(f'd{parent:02d} live state at the nest start, full-parent SINT '
                                   '(parent_only_init)'),
                parent_state_sha256=StreamedChildReconstruction.state_digest(node.parent.state))
            cells = sum(int(entry['cells']) for entry in row['positive_definite_clamp'].values())
            said = (f'born at {when} from d{parent:02d} (fine_input_stream = 2): atmosphere from '
                    f'the live parent, terrain, land use and land-surface state from '
                    f'{nest.met_em.name}; rounding fix-ups in number fields: {cells} cells')
        self.birth_receipts.append(receipt)
        print(f'met_em: d{gid:02d} {said}.', flush=True)

    def restore_delayed_domain(self, node, bundle, *, start_time, experiment,
                               scratch_arena=None, dycore_state_workspace=None):
        """Bring a resident nest that starts later than d01 to life at its start.

        Called by the tree's activation once the parent has stepped to
        ``start_time``.  ``fine_input_stream = 2`` takes the atmosphere from
        the live parent (:func:`born_from_parent_state`) and everything else,
        land use, soil, snow, skin and sea ice, from the nest's own met_em at
        that time; ``fine_input_stream = 0`` takes every field from that met_em,
        the cache as prepared.
        """
        from woof.ingest.prepared_cache import restore_prepared_cache
        from woof.metem_door import NEST_BIRTH_PARENT
        domain = node.cfg
        nest = self._delayed_nest(node, bundle, start_time)
        born = nest.birth == NEST_BIRTH_PARENT
        # For a parent-born nest the cache is restored on the HOST: of it the
        # birth needs the ground and the land-surface inventory, and the
        # atmosphere it holds is exactly what stream 2 does not take.
        restored = restore_prepared_cache(
            bundle.cache, expected_identity=bundle.cache_identity, cfg=domain.run,
            static=bundle.static_fields, allow_nested_without_lbc=True,
            **({'array_module': np} if born else {}))
        result, slabs = restored.initial_result, None
        if born:
            from woof.core.streamed_relocation import canonical_parent_node
            from woof.state_serialization_contract import setup_core_fingerprint
            state, row = born_from_parent_state(
                domain, canonical_parent_node(node.parent), coord=result.coord,
                base=result.base, static=bundle.static_fields, scratch_arena=scratch_arena,
                dycore_state_workspace=dycore_state_workspace)
            here, prepared = setup_core_fingerprint(state), setup_core_fingerprint(result.state)
            if here != prepared:
                raise RuntimeError(
                    f'd{int(domain.grid_id):02d} born on a setup that differs from its preparation '
                    f'({here} != {prepared}); a checkpoint of it could not be resumed')
            result, slabs = replace(result, state=state), [row]
        self._record_birth(node, nest, slabs)
        return DomainInitialization(result, self._physics(
            domain, node.grid, bundle, result, restored.met, restored.surface, start_time,
            simulation_start_time=experiment.start_time))

    def restore_delayed_store(self, node, bundle, restore, *, start_time):
        """:meth:`restore_delayed_domain` for a nest that streams.

        ``restore(state_initializer)`` is the tree's slab-by-slab restore into
        the nest's host store.  A parent-born nest builds each slab's
        atmosphere from the live parent in place of the cache's own rows, so
        no whole nest is held on the card.
        """
        from woof.metem_door import NEST_BIRTH_PARENT
        domain = node.cfg
        nest = self._delayed_nest(node, bundle, start_time)
        if nest.birth != NEST_BIRTH_PARENT:
            restored = restore(None)
            self._record_birth(node, nest)
            return restored
        from woof.core.streamed_relocation import canonical_parent_node
        parent, slabs = canonical_parent_node(node.parent), []
        def slab_state(cfg_slab, coord, base, static, *, row_start):
            state, row = born_from_parent_state(
                domain, parent, coord=coord, base=base, static=static,
                window=(slice(row_start, row_start + int(cfg_slab.ny)), slice(0, int(cfg_slab.nx))))
            slabs.append(row)
            return state
        restored = restore(slab_state)
        self._record_birth(node, nest, slabs)
        return restored

    def store_landuse_attrs(self, bundle):
        """The land-use identity a store-direct restore builds physics on."""
        return bundle.geog_selection.landuse_global_attrs()

    def store_physics(self, cfg, domain, bundle):
        """The physics arguments a store-direct restore adds for this door.

        The ones :meth:`restore_domain`'s resident physics passes that the
        native store route does not: the sea-ice and soil-water identity of
        the met_em files.  Offering this is what lets the prepared tree
        restore a streamed met_em domain straight into the host store
        (``woof run --met-em DIR --tiles``), as it restores a native one.
        """
        from woof.metem_door import STREAMED_SST_UPDATE
        if cfg.sst_update:
            raise ValueError(f'd{int(domain.grid_id):02d} would stream: {STREAMED_SST_UPDATE}')
        return {"fractional_seaice": bundle.fractional_seaice,
                     "isoilwater": bundle.isoilwater}

    def _physics(self, domain, grid, bundle, result, met, surface, valid_time, **extra):
        from woof.ingest.hrrr_physics import initialize_prepared_physics
        from woof.runtime import declared_constant_glw
        def physics():
            from woof.core.cam_ozone import cam_ozone_setup, ozone_parent_for
            cam = cam_ozone_setup(exp=self.inputs.experiment, dc=domain, grid=grid)
            cfg = domain.run
            if cfg.sst_update:
                cfg = replace(cfg, surface_analysis=str(self.inputs.surface_analyses[domain.grid_id]))
            return initialize_prepared_physics(result, cfg,
                met, surface, bundle.static_fields,
                bundle.geog_selection.landuse_global_attrs(), grid, valid_time,
                constant_glw_wm2=declared_constant_glw(self.inputs.experiment),
                fractional_seaice=bundle.fractional_seaice, isoilwater=bundle.isoilwater,
                p_top=self.inputs.experiment.vertical.p_top,
                column_chunk=self.inputs.experiment.column_chunk,
                trace_gas_overrides=self.trace_gas_overrides,
                **({"cam_ozone": cam, "ozone_parent": ozone_parent_for(cam)}
                   if cam is not None else {}), **extra)
        return physics

    def restore_domain(self, domain, grid, bundle, *, start_time,
                       scratch_arena, dycore_state_workspace):
        from woof.ingest.prepared_cache import restore_prepared_cache
        restored = restore_prepared_cache(bundle.cache, expected_identity=bundle.cache_identity,
            cfg=domain.run, static=bundle.static_fields, allow_nested_without_lbc=domain.parent_id != 0)
        # The startup build of a nest that starts later is dated at ITS start,
        # with the radiation calendar on the run's, as its birth is, so a
        # resume after the birth rebuilds the land climatology the birth did.
        nest = self.delayed_nests.get(int(domain.grid_id))
        return DomainInitialization(restored.initial_result, self._physics(
            domain, grid, bundle, restored.initial_result, restored.met, restored.surface,
            start_time if nest is None else nest.start_time,
            **({} if nest is None else {"simulation_start_time": start_time})))

    def verify_inputs(self, inputs):
        for name, path in inputs.artifact_paths.items():
            if _sha(path) != inputs.authority_sha256[name]:
                raise RuntimeError(f'met_em input authority changed during execution: {path}')
        for bundle in inputs.domains:
            if bundle.cache_reader.verify_all()['content_sha256'] != bundle.authority_sha256['cache_content']:
                raise RuntimeError(f'met_em prepared cache changed: d{bundle.grid_id:02d}')

    def domain_content_sha256(self, bundle):
        return bundle.cache_reader.content_sha256

    def preparation_receipt_sha256(self):
        """Bind the verified preparation science, excluding resource observations.

        The observations are the memory admission, the backend selection's
        measured members and what else the preparation measured (A138:
        the CPU count and worker counts), so two preparations of the same
        met_em files bind one checkpoint identity whatever the machine read.
        """
        import hashlib
        from woof.ingest.preprocess_backend import preprocess_selection_identity

        content = self.inputs.artifact_paths['preparation_receipt'].read_bytes()
        if hashlib.sha256(content).hexdigest() != self.inputs.authority_sha256['preparation_receipt']:
            raise RuntimeError('Metgrid preparation receipt changed before checkpoint identity was bound')
        payload = json.loads(content)
        if not isinstance(payload, dict) or payload.get('schema') != 'gpuwm-metgrid-import-v1':
            raise ValueError('Metgrid checkpoint identity requires the verified metgrid import schema')
        payload.pop('memory_admission', None)
        payload.pop('preprocess_backend_measurements', None)
        if 'preprocess_backend_selection' in payload:
            payload['preprocess_backend_selection'] = preprocess_selection_identity(
                payload['preprocess_backend_selection'])
        authority = {'schema': 'gpuwm-metgrid-scientific-authority-v1',
                     'preparation': payload}
        return hashlib.sha256(json.dumps(authority, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()

    def domain_metadata(self, bundle):
        return bundle.cache_reader.metadata


from woof.metem_door import metgrid_run_reads_lai12m  # noqa: E402  (the door owns it; see there)


def metgrid_soil(case, cfg, *, fractional_seaice):
    """Bind the actual WPS soil coordinates to the existing soil remapper."""
    from woof.config import soil_layer_count
    from woof.ingest.land_state import SoilClassPosition
    from woof.ingest.ruc_soil import preprocess_land_surface_soil
    from woof.ingest.soil_contract import MAPPED_SOIL_TEMPERATURE, MAPPED_SOIL_MOISTURE
    from woof.native_wrf_contract import canonical_noah_surface
    from woof.static.build import deep_soil_temperature_at_terrain

    static = dict(case.statics)
    reads_lai12m = metgrid_run_reads_lai12m(cfg)
    required = ('LANDSEA', 'SKINTEMP', 'LANDMASK', 'LU_INDEX', 'SCT_DOM',
                'SOILTEMP', 'GREENFRAC', 'SNOALB') + (('LAI12M',) if reads_lai12m else ())
    missing = sorted(set(required)-set(static))
    if missing:
        why = (' (rdlai2d = .true. makes the land model read the monthly LAI12M field; '
               'with rdlai2d = .false. it takes leaf area from VEGPARM.TBL)'
               if missing == ['LAI12M'] else '')
        raise ValueError(f'{case.path.name}: land-surface initialization needs {missing}{why}; retain these metgrid/geogrid fields')
    if 'LAI12M' not in static:
        # WPS output without LAI12M (metgrid before V3.6, or a GEOGRID.TBL
        # that does not interpolate it), on a run that does not read it.
        # real.exe leaves grid%lai12m zero-initialised and its
        # monthly_interp_to_date (module_initialize_real.F, the LAI12M call
        # beside GREENFRAC and ALBEDO12M) writes LAI = 0 to wrfinput; Noah
        # and RUC with rdlai2d = .false. then take leaf area from VEGPARM.TBL
        # (LAIMIN/LAIMAX) at every call.  Native WRF 4.7.1 on the WRF
        # tutorial's January 2000 met_em (metgrid V3.5.1): wrfinput_d01 LAI
        # is 0.0 at every cell.  The same zero field here keeps the start
        # identical to it.
        static['LAI12M'] = np.zeros_like(np.asarray(static['GREENFRAC']))
        print(f'met_em: {case.path.name} carries no LAI12M; rdlai2d is off, so leaf area comes from '
              'VEGPARM.TBL as in WRF (the start writes LAI = 0, as real.exe does).', flush=True)
    for name in ('LU_INDEX', 'SCT_DOM'):
        if not np.equal(static[name], np.rint(static[name])).all():
            raise ValueError(f'{name} must contain integer land/soil category identities')
        static[name] = static[name].astype(np.int32)
    for name in ('GREENFRAC', 'LAI12M'):
        if static[name].shape != (12, *case.shape):
            raise ValueError(f'{name} must contain twelve monthly fields on the domain')
    static['TMN'] = deep_soil_temperature_at_terrain(static['SOILTEMP'], static['HGT_M'], static['LANDMASK'])
    # WRF's adjust_soil_temp_new lapses TSK and the soil temperatures by
    # the terrain difference only when flag_soilhgt is 1
    # (share/module_soil_pre.F, "IF ( flag_toposoil .EQ. 1 )"); a met_em
    # without SOILHGT keeps them as analysed, so neither terrain is passed.
    adjust = case.attributes.get('FLAG_SOILHGT') == 1 and case.source_orography is not None
    contract, temperature, moisture = metgrid_soil_columns(case)
    fields = dict(case.snapshot.fields)
    fields.update({name:static[name] for name in ('LANDSEA','SKINTEMP','SST','SEAICE','XICE','SNOW','SNOWH','CANWAT') if name in static})
    fields[MAPPED_SOIL_TEMPERATURE] = temperature
    fields[MAPPED_SOIL_MOISTURE] = moisture
    # ECMWF's water is read against ECMWF's own soil class where the cells are.
    # met_em files do not say which ECMWF product it came from: ERA5's map.
    position = None
    if 'XLAT_M' in static and 'XLONG_M' in static:
        position = SoilClassPosition(np.asarray(static['XLAT_M'], dtype=np.float64),
                                     np.asarray(static['XLONG_M'], dtype=np.float64), 'native')
    prepared = preprocess_land_surface_soil(fields, sf_surface_physics=cfg.sf_surface_physics,
        num_soil_layers=soil_layer_count(cfg), soil_type=static['SCT_DOM'],
        flag_sm_adj=int(getattr(cfg, 'flag_sm_adj', 0)),
        deep_soil_temperature=static['TMN'], soil_layer_contract=contract,
        landmask=static['LANDMASK'], terrain=static['HGT_M'] if adjust else None,
        source_orography=case.source_orography if adjust else None,
        water_temperature_policy='wrf_compat', fractional_seaice=fractional_seaice,
        seaice_threshold=float(getattr(cfg, 'seaice_threshold', 100.0)),
        soil_class_position=position)
    return static, replace(case.snapshot, fields=fields), canonical_noah_surface(prepared), contract


def metgrid_soil_columns(case):
    """WPS node depths or encoded layer bounds, without a model-name table."""
    import re
    from woof.ingest.soil_contract import NOAH_LAYER_BOUNDS_M, validate_soil_layer_contract
    soil = case.soil
    nodes = all(name in soil for name in ('SOILT','SOILM','SOIL_LEVELS'))
    layers = all(name in soil for name in ('ST','SM','SOIL_LAYERS'))
    if nodes == layers:
        raise ValueError(f'{case.path.name}: provide exactly one declared WPS soil geometry: SOILT/SOILM/SOIL_LEVELS nodes or ST/SM/SOIL_LAYERS layers')
    coordinate = 'SOIL_LEVELS' if nodes else 'SOIL_LAYERS'
    tname, mname = ('SOILT','SOILM') if nodes else ('ST','SM')
    depths = np.asarray(soil[coordinate])
    if depths.ndim == 3:
        if not np.equal(depths, depths[:, :1, :1]).all():
            raise ValueError(f'{coordinate} must identify the same depths throughout the domain')
        depths = depths[:, 0, 0]
    if depths.ndim != 1 or depths.size < 2 or not np.isfinite(depths).all():
        raise ValueError(f'{coordinate} must be a finite depth vector or depth/y/x coordinate')
    units = case.variable_units[coordinate].strip().lower()
    # WPS module_optional_input writes centimetre coordinates even when
    # the generated variable's units attribute is empty.
    if units not in ('', 'cm', 'centimeters', 'centimetres'):
        raise ValueError(f'{coordinate} units {units!r} do not establish WPS centimetre depths')
    if np.any(depths < 0) or np.unique(depths).size != depths.size:
        raise ValueError(f'{coordinate} depths must be distinct and nonnegative')
    for name, allowed in ((tname, ('','k','kelvin')), (mname, ('','fraction','1','m3 m-3','m^3/m^3'))):
        if case.variable_units[name].strip().lower() not in allowed:
            raise ValueError(f'{name} units do not establish the WPS soil quantity')
    if any(np.shape(soil[name]) != (depths.size,*case.shape) for name in (tname,mname)):
        raise ValueError('WPS soil temperature, moisture and coordinate counts disagree')
    order = np.argsort(depths)
    depths = depths[order]
    temperature, moisture = (np.ascontiguousarray(soil[name][order]) for name in (tname,mname))
    contract = {'temperature_field':'soil_temperature','moisture_field':'volumetric_soil_moisture',
        'depth_units':'m','target_layers':[{'top':a,'bottom':b} for a,b in NOAH_LAYER_BOUNDS_M],
        'missing':{'land':'reject','ocean':{'stage':'after_horizontal_interpolation','temperature':'skin_temperature','moisture':1.0}}}
    if nodes:
        contract['source_nodes'] = [{'depth':float(depth)/100,
            'selectors':{key:{'format':'netcdf','name':name,'layer_dimension':dim,
                             'layer_value':float(depth),'layer_units':'cm'}
                for key,name,dim in (('soil_temperature','SOILT','num_soilt_levels'),
                    ('volumetric_soil_moisture','SOILM','num_soilm_levels'))}}
            for depth in depths]
        contract['remap'] = {'kind':'linear_node_samples','source_value_location':'level_node','target_value_location':'layer_midpoint'}
    else:
        # SOIL_LAYERS stores BOTTOM depths. Only the actual WPS STtttbbb /
        # SMtttbbb names establish both bounds; never infer missing tops.
        bounds = {}
        for name in soil:
            match = re.fullmatch(r'ST(\d{3})(\d{3})',name)
            if match and 'SM'+name[2:] in soil:
                top,bottom=map(int,match.groups())
                if bottom in bounds:
                    raise ValueError('WPS soil layers repeat a bottom depth with different top bounds')
                bounds[bottom]=(top,name,'SM'+name[2:])
        if set(depths) != set(bounds):
            raise ValueError('SOIL_LAYERS needs matching STtttbbb/SMtttbbb fields to establish every layer top and bottom')
        contract['source_layers'] = []
        for index,depth in enumerate(depths):
            top,tn,mn = bounds[depth]
            for name,stack in ((tn,temperature),(mn,moisture)):
                if case.attributes.get('FLAG_'+name) != 1:
                    raise ValueError(f'{name}: WPS soil input requires its analyzed-field flag')
                if not np.array_equal(soil[name], stack[index]):
                    raise ValueError(f'{name} differs from the soil stack at its declared depth')
            contract['source_layers'].append({'top':top/100,'bottom':float(depth)/100,
                'selectors':{'soil_temperature':{'format':'netcdf','name':tn},
                             'volumetric_soil_moisture':{'format':'netcdf','name':mn}}})
        contract['remap'] = {'kind':'linear_point_samples','source_value_location':'wrf_integer_cm_layer_midpoint',
            'target_value_location':'layer_midpoint',
            'top_anchor':{'depth':0.0,'temperature':'skin_temperature','moisture':'repeat_shallowest'},
            'bottom_anchor':{'depth':3.0,'temperature':'deep_soil_temperature','moisture':'repeat_deepest'}}
    return validate_soil_layer_contract(contract), temperature, moisture


def _ladder_wrf_auto(run, argument, *, requested_e_vert=None, cpu_bridge=None):
    """WRF's own automatic generator; what a namelist without eta gets."""
    if argument:
        raise ValueError("vertical grid selector 'wrf-auto' takes no argument")
    from woof.ingest.eta import generate_wrf_eta
    e_vert = requested_e_vert or run.experiment.root.run.nz + 1
    eta, receipt = generate_wrf_eta(e_vert,
        domains=run.controls.get('domains', {}),
        p_top=run.experiment.vertical.p_top,
        base_temp=run.experiment.root.run.base_temp, cpu_bridge=cpu_bridge)
    return eta, 'WRF automatic eta levels generated by shared Rust compute_eta', receipt


def _ladder_native(run, argument, *, requested_e_vert=None, cpu_bridge=None):
    """The certified WOOF-ArWen profile, resampled to the requested e_vert."""
    if argument:
        raise ValueError("vertical grid selector 'native' takes no argument")
    from woof.core.grid import resample_eta_levels
    from woof.native_wrf_contract import CERTIFIED_ETA_LEVELS
    e_vert = requested_e_vert or run.experiment.root.run.nz + 1
    eta = resample_eta_levels(CERTIFIED_ETA_LEVELS, e_vert - 1)
    return (eta, 'explicitly selected WOOF-ArWen native eta profile resampled to e_vert',
            {'algorithm': 'ArWen-native-profile', 'e_vert': e_vert})


def _ladder_explicit(run, argument, *, requested_e_vert=None, cpu_bridge=None):
    """One ladder read from a TOML file carrying an ``eta_levels`` array.

    That spelling is exactly what ``tools/build_stretched_eta_ladder.py
    --emit-toml`` prints and exactly what the config route already
    accepts, so a ladder is authored once and reaches both routes.  The
    tool's ``--json`` output is a SCORE and carries no eta array, so it is
    not accepted here.
    """
    import tomllib
    if not argument:
        raise ValueError("vertical grid selector 'explicit' needs a file: spell it explicit:PATH, a TOML file carrying an eta_levels array")
    path = Path(argument)
    if not path.is_file():
        raise ValueError(f'{path}: no such vertical ladder file; --vertical-grid explicit:PATH wants a TOML file carrying an eta_levels array')
    document = tomllib.loads(path.read_text(encoding='utf-8'))
    levels = document.get('eta_levels')
    if levels is None:
        levels = (document.get('shared') or {}).get('eta_levels')
    if levels is None:
        raise ValueError(f'{path}: carries no eta_levels array; tools/build_stretched_eta_ladder.py --emit-toml prints one in exactly the spelling this reads')
    eta = np.asarray(levels, dtype=np.float64)
    # THE FILE'S OWN LENGTH IS THE LEVEL COUNT.  An authored ladder that
    # had to carry exactly the producing namelist's e_vert could only ever
    # restretch a fixed number of levels, which is the pin --vertical-levels
    # exists to lift; a ladder file and an explicit count that disagree is
    # two answers to one question, so it is refused by name rather than
    # one of them silently winning.
    if requested_e_vert is not None and requested_e_vert != int(eta.size):
        raise ValueError(f'{path}: carries {eta.size} eta levels but '
                         f'--vertical-levels {requested_e_vert} was requested; '
                         'drop --vertical-levels and the file sets the count, '
                         'or author the ladder at the requested count')
    return (eta, f'explicit eta ladder read from {path}',
            {'algorithm': 'explicit-toml-ladder', 'path': str(path), 'e_vert': int(eta.size)})


#: The vertical ladders ``--vertical-grid`` can select, keyed by selector
#: name.  Adding a ladder is a ROW, not a branch and not an adapter file:
#: the refusal below names these keys and the module parser prints them,
#: so argparse and the table cannot disagree about what is selectable.
#: ``explicit`` is spelled ``explicit:PATH`` and takes the rest of the
#: selector as its argument.
METEM_VERTICAL_LADDERS = {
    'wrf-auto': _ladder_wrf_auto,
    'native': _ladder_native,
    'explicit': _ladder_explicit,
}


#: The smallest full-level count ``--vertical-levels`` can ask for.
#: ``woof/experiment.py`` requires ``[shared] nz >= 4`` when it loads the
#: resolved TOML, so a ladder shorter than five full levels cannot be
#: built into an experiment at all.  Stated here rather than imported
#: because that floor is a literal argument there and not an exported
#: name; the refusal below names both numbers, so an operator who meets it
#: is told the bound rather than left to find it.
METEM_MINIMUM_E_VERT = 5


def resolve_metem_vertical(run, text, *, vertical_grid=None,
                           vertical_levels=None, cpu_bridge=None):
    """Materialize eta once, through the selector table, and validate it.

    An explicitly passed selector WINS over the namelist's own
    ``eta_levels``.  It used to refuse instead, which made a namelist that
    happened to carry a ladder unrunnable on any other ladder even though
    met_em carries source-level data that ``initialize_real`` interpolates
    onto whatever eta the resolved config declares.  A substitution is not
    a breakage: it is announced on its own plan-review line and recorded
    in the receipt's existing ``vertical_coordinate`` and
    ``vertical_generation`` fields.  It is deliberately NOT pushed through
    ``announce_wrf_substitutions``: that record is the namelist
    TRANSLATION, policed by ``require_preserved_wrf_selectors``, and an
    operator-requested ladder is not a translator decision.

    The one refusal left is the real one, and it fires here, at plan
    review: a ladder whose model top reaches above the source atmosphere
    is refused by name through the shared
    :func:`woof.vertical_contract.validate_explicit_eta_grid`, the same
    contract the mapped-direct adapter already uses.
    """
    import re
    from woof.vertical_contract import validate_explicit_eta_grid
    namelist_nz = run.experiment.root.run.nz
    p_top = run.experiment.vertical.p_top
    source_top = getattr(run, 'source_top_pressure_pa', None)
    namelist_ladder = run.experiment.vertical.eta_levels
    requested_e_vert = None
    if vertical_levels is not None:
        try:
            whole = not isinstance(vertical_levels, bool) and int(vertical_levels) == vertical_levels
        except (TypeError, ValueError):
            whole = False
        if not whole:
            raise ValueError(f'--vertical-levels {vertical_levels!r} is not a whole '
                'number of full eta levels (WRF e_vert); pass an integer count')
        requested_e_vert = int(vertical_levels)
        if requested_e_vert < METEM_MINIMUM_E_VERT:
            raise ValueError(f'--vertical-levels {requested_e_vert} is below the '
                f'{METEM_MINIMUM_E_VERT} full eta levels a resolved experiment '
                f'accepts (nz >= {METEM_MINIMUM_E_VERT - 1}); ask for at least '
                f'{METEM_MINIMUM_E_VERT}')
    if vertical_grid is None and vertical_levels is None and namelist_ladder:
        if source_top is not None:
            validate_explicit_eta_grid(namelist_ladder, nz=namelist_nz, p_top=p_top,
                source_top_pressure_pa=source_top,
                context='met_em namelist eta_levels')
        return text, 'explicit namelist eta_levels', None
    name, _, argument = str(vertical_grid or 'wrf-auto').partition(':')
    provider = METEM_VERTICAL_LADDERS.get(name)
    if provider is None:
        raise ValueError('--vertical-grid must name one of ' +
            ', '.join(METEM_VERTICAL_LADDERS) +
            f"; {name!r} names no ladder this build can build (the explicit "
            'ladder is spelled explicit:PATH)')
    selector = ' '.join(part for part in (
        '' if vertical_grid is None else f'--vertical-grid {vertical_grid}',
        '' if vertical_levels is None else f'--vertical-levels {requested_e_vert}') if part)
    selector = selector or '--vertical-grid wrf-auto (the default)'
    eta, policy, receipt = provider(run, argument,
        requested_e_vert=requested_e_vert, cpu_bridge=cpu_bridge)
    # THE RESOLVED LADDER OWNS THE LEVEL COUNT, not the producing
    # namelist.  e_vert used to be pinned to the namelist's nz, so an
    # authored ladder had to carry exactly that many levels and
    # --vertical-levels could not exist; the count now comes from the eta
    # the provider actually built, and the resolved [shared] nz is
    # rewritten to match so every consumer of the emitted TOML -- the
    # memory admission, the vertical coordinate, the prepared cache --
    # reads one number.
    nz = int(np.asarray(eta).size) - 1
    validate_explicit_eta_grid(eta, nz=nz, p_top=p_top,
        source_top_pressure_pa=source_top,
        context=f'met_em {selector}')
    if text.count('[shared]\n') != 1:
        raise ValueError('resolved experiment must carry one shared vertical coordinate')
    if namelist_ladder:
        policy += '; explicitly selected in place of the namelist eta_levels'
        print(f'met_em: {selector} replaces the '
              f"namelist's own {len(namelist_ladder)}-level eta ladder; the "
              'receipt records both the policy and the generator.', flush=True)
        text, removed = re.subn(r'(?ms)^eta_levels = \[.*?^\]\n', '', text)
        if not removed:
            text, removed = re.subn(r'(?m)^eta_levels = .*$\n', '', text)
        if removed != 1:
            raise ValueError('resolved experiment must carry one replaceable eta_levels ladder')
    if nz != namelist_nz:
        policy += f'; {nz + 1} full levels in place of the namelist e_vert {namelist_nz + 1}'
        print(f'met_em: {selector} resolves {nz + 1} full eta levels '
              f'(nz = {nz}) in place of the namelist e_vert '
              f'{namelist_nz + 1}.', flush=True)
        text, replaced = re.subn(r'(?m)^nz = \d+$', f'nz = {nz}', text)
        if replaced != 1:
            raise ValueError('resolved experiment must carry one [shared] nz to replace')
    text = text.replace('[shared]\n', '[shared]\neta_levels = '+repr(eta.tolist())+'\n', 1)
    return text, policy, receipt


def metem_window_seconds(run, run_seconds):
    """Bind a requested met_em run window to the shared forcing check."""
    from woof.ingest.preflight import check_forcing_window
    coverage = float(run.coverage_seconds)
    return check_forcing_window(run_seconds, coverage_seconds=coverage,
        source='woof run --met-em',
        last_valid_time=run.experiment.start_time + timedelta(seconds=coverage))


def metem_urban_columns(run) -> dict[int, int] | None:
    """Each BEP+BEM domain's urban columns, off its first met_em file.

    The forecast stage counts them on the prepared LU_INDEX, which is this
    plane (:func:`woof.prepared_domain_tree_forecast.tree_urban_columns`).
    """
    import numpy as np
    from woof import netcdf_bridge
    from woof.core.urban_state import (bem_workspace_counted,
                                        prepared_urban_columns)
    counts = {}
    for domain in run.experiment.domains:
        files = run.paths.get(domain.grid_id)
        if not files or not bem_workspace_counted(domain.run):
            continue
        dataset_name = run.metadata[domain.grid_id].global_attributes.get('MMINLU')
        if dataset_name is None:
            continue
        with netcdf_bridge.open_dataset(files[0]) as dataset:
            if 'LU_INDEX' not in dataset.variables:
                continue
            plane = np.asarray(dataset.variables['LU_INDEX'][0])
        count = prepared_urban_columns(domain.run, plane, landuse_dataset=str(dataset_name))
        if count is not None:
            counts[int(domain.grid_id)] = count
    return counts or None


def admit_metem_forecast(run, exp):
    """The forecast stage's tile admission, asked before this door prepares."""
    from woof.boundary_fields import BOUNDARY_HYDROMETEOR_MASSES
    from woof.prepared_domain_tree_forecast import admit_tiles_before_preparing
    root = run.metadata[exp.domains[0].grid_id]
    admit_tiles_before_preparing(
        exp, door='met_em', initialization_type=MetemInitialization,
        boundary_interval_seconds=run.interval_seconds,
        forcing_intervals=len(run.paths[exp.domains[0].grid_id]) - 1,
        # The masses metgrid published are the ones the root's tables carry.
        boundary_species=tuple(
            name for name in BOUNDARY_HYDROMETEOR_MASSES
            if root.global_attributes.get('FLAG_' + name.upper()) == 1),
        urban_columns=metem_urban_columns(run))


def prepare_metem_run(run, directory, *, run_seconds=None, preprocess_backend=None,
                      cpu_bridge=None, vertical_grid=None, vertical_levels=None,
                      admit_forecast=None):
    """One forcing state at a time, then immutable native prepared caches.

    ``admit_forecast(run, exp)`` is the forecast door's own question about
    memory, asked of the resolved experiment before anything is interpolated.
    """
    import gc
    import re
    import tomllib
    from woof.experiment import build_experiment
    from woof.runtime import vertical_coord_for
    from woof.static.corridor import config_declares_follow_source
    from woof.static.projection import grids_from_projection_config
    from woof.ingest.metem import read_met_em, check_met_em_series, parse_met_em_name, met_em_series_identity
    from woof.metem_door import metgrid_initialization_controls, metgrid_memory_admission
    from woof.ingest.real import initialize_real
    from woof.ingest.preprocess_backend import resolve_preprocess_backend
    from woof.preprocess_policy import preprocess_backend_choice
    from woof.ingest.lateral_bc import StateBoundaryFrames, start_last_forcing_order, attach_lateral_boundaries
    from woof.ingest.prepared_cache import prepared_cache_identity, write_prepared_cache, PreparedCacheReader
    from woof.ingest.boundary_stream import say_prepared_sealed
    from woof.prepared_domain_tree_forecast import resolve_execution_plan

    text = run.toml_text
    if run_seconds is not None:
        # The window is bounded by the FORCING, not by the duration the
        # producing namelist happened to carry.  One function says so, and
        # woof/wrfinput_forecast.py calls the same one, so the two doors
        # cannot drift apart about one configuration.
        run_seconds = metem_window_seconds(run, run_seconds)
        text, count = re.subn(r'(?m)^run_seconds\s*=.*$', f'run_seconds = {float(run_seconds)}', text)
        if count != 1:
            raise ValueError('resolved experiment must carry one duration')
    text, vertical_policy, vertical_generation = resolve_metem_vertical(
        run, text, vertical_grid=vertical_grid, vertical_levels=vertical_levels,
        cpu_bridge=cpu_bridge)
    if vertical_generation is not None:
        # The label comes from the RECEIPT the ladder provider returned,
        # so a new row in METEM_VERTICAL_LADDERS prints itself.  The level
        # count comes from the receipt too: the resolved ladder owns it
        # now, so the namelist's nz is no longer what gets announced.
        controls = vertical_generation.get('controls')
        label = ('WRF automatic eta option ' + str(controls['auto_levels_opt'])
                 if controls else str(vertical_generation.get('algorithm', 'eta ladder')))
        mass_levels = int(vertical_generation.get(
            'e_vert', run.experiment.root.run.nz + 1)) - 1
        print(f'met_em: using {label} with {mass_levels} mass levels.', flush=True)
    exp = build_experiment(tomllib.loads(text), source=str(run.namelist_input))
    if config_declares_follow_source(exp):
        raise ValueError('moving nests need terrain and land-surface coverage at future positions; these met_em files contain only the initial footprints. Supply a native prepared statics corridor')
    # The shared policy governs both the estimate and the executing backend.
    # Explicit selectors and already-resolved backend objects are retained.
    road = preprocess_backend
    road_reason = None
    if road is None or isinstance(road, str):
        road, road_reason = preprocess_backend_choice(
            source='met_em', experiment=exp, requested=road)
        if road_reason is not None:
            print(f'met_em: preparation runs on the CPU backend: {road_reason}.', flush=True)
    memory_receipt = metgrid_memory_admission(run, exp, **(
        {} if preprocess_backend is None else {
            'preprocess_backend': road if isinstance(road, str) else road.name}))
    for warning in memory_receipt.get('warnings', ()):
        print(f'met_em: {warning}', flush=True)
    if admit_forecast is not None:
        admit_forecast(run, exp)
    directory = Path(directory)
    from woof.prepared_documents import preparation_directory, json_bytes, write_document

    sources = {'namelist_input':run.namelist_input, 'adapter_code':Path(__file__).resolve(),
               'field_adapter_code':Path(__file__).with_name('ingest')/'metem.py',
               **{f'met_em_d{gid:02d}_{index}':path for gid,files in run.paths.items() for index,path in enumerate(files)}}
    if any(domain.run.sst_update for domain in exp.domains):
        from woof.surface_analysis import SOURCE_TABLE
        sources['surface_source_table'] = SOURCE_TABLE
        sources['surface_adapter'] = Path(__file__).with_name('surface_analysis.py')
        from woof.netcdf_bridge import resolve_netcdf_bin
        sources['surface_producer'] = resolve_netcdf_bin()
    source_digests = {name:_sha(path) for name,path in sources.items()}
    # THE FIT, BEFORE ANYTHING IS INTERPOLATED.  The price is built from
    # the met_em files' own inventory: auto prepares on the CPU when the
    # card cannot hold one domain's build, an explicit cuda that cannot is
    # refused by name.  It replaces the advisory that computed an
    # over-budget preparation, warned, and allocated anyway (A65).
    from woof.ingest.preparation_price import SourceInventory, price_preparation
    # metgrid_memory_admission always carries the inventory it validated.
    root_inventory = (memory_receipt.get('analysis_shapes_by_domain') or {}).get(
        exp.domains[0].grid_id)
    preparation_price = None if root_inventory is None else price_preparation(
        'met_em', [domain.run for domain in exp.domains],
        SourceInventory.from_shapes(root_inventory),
        boundary_intervals=len(run.paths[exp.domains[0].grid_id]) - 1)
    backend = resolve_preprocess_backend(road, cpu_bridge=cpu_bridge, reason=road_reason,
                                         price=preparation_price)
    # preprocess.json is the implementation identity a reuse is decided on,
    # written before anything is interpolated; what the vertical
    # interpolation actually ran on, and why this backend was selected,
    # are facts of this preparation and are recorded in
    # metgrid-import.json below instead.  Nor does it carry the machine's
    # CPU count or the worker counts (A138): its digest is a member of
    # every domain's cache identity, and a CPU preparation of the same
    # met_em files differed by them alone.  Both are taken from the
    # measured receipt, before it is bound, so metgrid-import.json keeps
    # the whole selection (reason, device fit, device load) and what else
    # the preparation measured.
    from woof.ingest.preprocess_backend import preprocess_identity, preprocess_measurements

    measured_receipt = dict(backend.receipt())
    backend_selection = measured_receipt.get('selection')
    backend_measurements = preprocess_measurements(measured_receipt)
    backend_measurements.pop('selection', None)
    implementation_receipt = dict(preprocess_identity(measured_receipt))
    implementation_receipt.pop('vertical_interpolation', None)
    implementation_receipt.pop('selection', None)
    documents = {'experiment.toml': text.encode('utf-8'),
                 'preprocess.json': json_bytes(implementation_receipt)}
    import hashlib

    source_hashes = dict(source_digests,
        experiment_config=hashlib.sha256(documents['experiment.toml']).hexdigest(),
        preprocess_implementation=hashlib.sha256(documents['preprocess.json']).hexdigest())
    documents['source.json'] = json_bytes(source_hashes)
    required = ['metgrid-import.json']
    for domain in exp.domains:
        required.extend((f'static-d{domain.grid_id:02d}.npz',
                         f'd{domain.grid_id:02d}/header.json'))
    directory, reused = preparation_directory(
        directory, receipt='source.json', source_files=source_digests,
        documents=documents, required_files=required)
    directory.mkdir(parents=True, exist_ok=reused)
    config_path = directory/'experiment.toml'
    implementation = directory/'preprocess.json'
    artifacts = {'experiment_config':config_path,
                 'preprocess_implementation':implementation, **sources}
    source_manifest = directory/'source.json'
    for name, content in documents.items():
        write_document(directory/name, content, reused=reused)
    artifacts['source_manifest'] = source_manifest
    grids = tuple(grids_from_projection_config(exp))
    # THE COORDINATE, BEFORE ANYTHING IS BUILT ON IT.  Every domain's
    # model terrain is already written into its own met_em files, so this
    # route's whole survey is one two-dimensional read per domain -- and
    # it has to happen before the loop below, because a child needing a
    # smaller etac than its parent would otherwise be discovered after
    # the parent had been built on the larger one.
    exp, vertical_adaptation = adapt_experiment_vertical(
        exp,
        [TerrainField(f"d{int(domain.grid_id):02d} met_em terrain",
                      read_met_em_terrain(run.paths[domain.grid_id][0]),
                      float(domain.run.base_temp))
         for domain in exp.domains],
        announce=_announce_adaptation)
    bundles, domain_receipts = [], {}
    delayed_by_id = {nest.grid_id: nest for nest in getattr(run, 'delayed_nests', ())}
    surface_analyses = {}
    root_boundaries = None
    fractional = run.controls.get('physics', {}).get('fractional_seaice', [0])[0] == 1
    # Every forcing time is built before the forecast starts; say so, the
    # way a chained route says why it declined.
    say_prepared_sealed("met_em")
    root_blend: dict = {}
    for domain, grid in zip(exp.domains, grids):
        cfg = domain.run
        frames = StateBoundaryFrames(spec_bdy_width=cfg.spec_bdy_width, spec_zone=cfg.spec_zone, relax_zone=cfg.relax_zone)
        files = run.paths[domain.grid_id]
        if cfg.sst_update:
            from woof.surface_analysis import prepare_analysis, produce_wrflowinp
            stream = directory/f'wrflowinp_d{domain.grid_id:02d}'
            manifest = directory/f'surface-d{domain.grid_id:02d}'/'manifest.json'
            producer_receipt = directory/f'wrflowinp-d{domain.grid_id:02d}.json'
            if not reused:
                produced = produce_wrflowinp(files, stream, surface_physics=cfg.sf_surface_physics)
                _json(producer_receipt, produced)
                manifest = prepare_analysis(stream, [('wrf-lower-boundary',stream)],
                    manifest.parent, interval_seconds=run.interval_seconds)
            if not manifest.is_file() or not producer_receipt.is_file():
                raise ValueError(f'incomplete stream-4 preparation: {stream}')
            surface_analyses[domain.grid_id] = manifest
            artifacts[f'surface_manifest_d{domain.grid_id:02d}'] = manifest
            artifacts[f'surface_stream_d{domain.grid_id:02d}'] = stream
            artifacts[f'surface_producer_d{domain.grid_id:02d}'] = producer_receipt
        series = {}
        coord = vertical_coord_for(exp.vertical, cfg.nz)
        # Children use parent runtime forcing; only their own initial state
        # is needed. Root boundary frames retain only each time's perimeter.
        order = start_last_forcing_order(len(files)) if domain.parent_id == 0 else (0,)
        for index in order:
            case = read_met_em(files[index])
            if domain.parent_id == 0:
                # WRF's smooth_cg_topo (woof.ingest.cg_topo): real.exe
                # blends d01's HT toward SOILHGT at its first time and
                # every later time reuses that terrain (ht_smooth).
                case = _smooth_cg_case(exp, case, root_blend)
            controls = metgrid_initialization_controls(case, run, cfg=cfg)
            if controls.get('flag_soilhgt', True) is False and index == 0:
                from woof.ingest.metem import SOILHGT_ABSENT_NOTE
                print(SOILHGT_ABSENT_NOTE.replace('met_em:', f'met_em d{domain.grid_id:02d}:', 1), flush=True)
            lat, lon = grid.latlon_mass()
            if max(np.max(np.abs(lat-case.statics['XLAT_M'])), np.max(np.abs((lon-case.statics['XLONG_M']+180)%360-180))) > .005:
                raise ValueError(f'{case.path.name}: met_em coordinates disagree with the resolved domain-tree layout')
            series[index] = met_em_series_identity(case)
            # grid=: the mass-point lat/lon just checked against the
            # met_em file.  An mp=28 run on the WIF climatology builds
            # nwfa/nifa from it; without it a met_em lacking QNWFA/QNIFA
            # refused "could not derive the model mass-point
            # latitudes/longitudes" while holding them.
            result = initialize_real(case.snapshot, cfg, coord, case.terrain,
                grid={'XLAT_M': lat, 'XLONG_M': lon},
                source_orography=(None if controls.get('flag_soilhgt', True) is False
                                  else case.source_orography), p_top=exp.vertical.p_top,
                preprocess_backend=backend, state_backend='preprocess',
                boundary_only=index != 0,
                landmask=case.statics.get('LANDMASK'), **controls)
            result.state.set_map_coriolis(case.statics['MAPFAC_M'], case.statics['MAPFAC_U'], case.statics['MAPFAC_V'],
                case.statics['F'], case.statics['E'], sina=case.statics['SINALPHA'], cosa=case.statics['COSALPHA'])
            if domain.parent_id == 0:
                frames.add_state(result.state, index=index)
            if index != 0:
                del result, case
                gc.collect()
                continue
            static, met, surface, soil_contract = metgrid_soil(case, cfg, fractional_seaice=fractional)
            declared_count = run.controls.get('domains', {}).get('num_metgrid_soil_levels')
            if declared_count is not None and declared_count != [len(soil_contract.get('source_nodes', soil_contract.get('source_layers')))]:
                raise ValueError('num_metgrid_soil_levels differs from the actual soil coordinate count')
        times = tuple(parse_met_em_name(path)[1] for path in files)
        if domain.parent_id == 0:
            check_met_em_series([series[i] for i in range(len(files))], interval_seconds=run.interval_seconds,
                start_time=exp.start_time, end_time=exp.start_time+timedelta(seconds=exp.run_seconds))
        boundaries = frames.build(times) if domain.parent_id == 0 else None
        if domain.parent_id == 0:
            root_boundaries = boundaries
            attach_lateral_boundaries(result.state, boundaries)
        static_path = directory/f'static-d{domain.grid_id:02d}.npz'
        # Kept byte for byte on a reuse: its digest is a member of the
        # prepared cache's identity, and a rewritten archive carries a
        # new zip timestamp, which would make the cache beside it
        # unreadable for the run that wrote it.
        if not (reused and static_path.exists()):
            np.savez(static_path, **static)
        artifacts[f'static_d{domain.grid_id:02d}'] = static_path
        identity = prepared_cache_identity(bridge_manifest_sha256=_sha(implementation),
            source_manifest_sha256=_sha(source_manifest), static_cache_sha256=_sha(static_path),
            namelist_sha256=_sha(config_path), domain_config=domain,
            forcing_offsets_seconds=[(time-exp.start_time).total_seconds() for time in times],
            source_identity={'handoff':'WPS metgrid','domain':domain.grid_id})
        cache = directory/f'd{domain.grid_id:02d}'
        receipt = {'soil_contract':soil_contract,'initialization_controls':controls,
            'field_map':dict(case.field_map),'field_units':dict(case.variable_units),
            'notes':list(case.notes),'landuse':dict(case.landuse),'fractional_seaice':fractional}
        if domain.grid_id in delayed_by_id:
            # Only a nest that starts later than d01 carries this, so every
            # tree whose domains start together keeps its cache and receipt
            # bytes.  It binds the birth into the cache identity and the
            # checkpoint identity (preparation_receipt_sha256 reads it).
            receipt['delayed_start'] = delayed_by_id[domain.grid_id].receipt()
        if not (reused and cache.exists()):
            write_prepared_cache(cache, identity=identity, initial_result=result, met=met,
                boundaries=boundaries, surface=surface, metadata=receipt)
        # The reader is what proves a kept cache still belongs to this
        # run: it refuses, by name, a bundle whose identity differs.
        reader = PreparedCacheReader(cache, expected_identity=identity)
        artifacts[f'cache_header_d{domain.grid_id:02d}'] = cache/'header.json'
        bundles.append(MetemDomainBundle(domain.grid_id,cache,identity,reader,static,
            {'cache_content':reader.verify_all()['content_sha256'],'static':_sha(static_path)},
            WrfLanduseIdentity({key:case.landuse[key] for key in ('MMINLU','ISWATER','ISLAKE','ISICE')}),
            fractional, int(case.landuse['ISOILWATER'])))
        domain_receipts[f'd{domain.grid_id:02d}'] = receipt
        del result, case, met, surface, series, frames
        gc.collect()
    receipt_path = directory/'metgrid-import.json'
    if reused:
        # This is the original preparation's observation, not today's
        # free-memory reading or backend probe. Reusing its science does
        # not rewrite it.
        original_receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        memory_receipt = original_receipt['memory_admission']
        backend_selection = original_receipt.get(
            'preprocess_backend_selection', backend_selection)
        # Absent from a receipt that did not record them, never today's.
        backend_measurements = original_receipt.get('preprocess_backend_measurements')
    write_document(receipt_path, json_bytes({'schema':'gpuwm-metgrid-import-v1','source_files':source_hashes,
        # What preprocess.json no longer carries (A138): the machine's
        # CPU count and the worker counts this preparation ran with.
        **({} if backend_measurements is None
           else {'preprocess_backend_measurements':backend_measurements}),
        'vertical_coordinate':vertical_policy,'vertical_generation':vertical_generation,
        # The EFFECTIVE hybrid coordinate and the derivation behind it.
        # 'vertical_coordinate' above is the eta LADDER's provenance and
        # keeps that meaning; this is the hybrid pair the run integrates.
        'hybrid_coordinate':_vertical_coordinate_receipt(exp, vertical_adaptation),
        'domains':domain_receipts,'memory_admission':memory_receipt,
        'vertical_interpolation':list(backend.receipt().get('vertical_interpolation', ())),
        'preprocess_backend_selection':backend_selection,
        'namelist_translation':asdict(run.substitution_report),
        'namelist_translation_text':run.substitution_report.format()}), reused=reused)
    artifacts['preparation_receipt'] = receipt_path
    for name,path in artifacts.items():
        if name in source_hashes and _sha(path) != source_hashes[name]:
            raise ValueError(f'{path}: changed while met_em preparation was reading it')
    hashes = {name:_sha(path) for name,path in artifacts.items()}
    return WrfTreeInputs(directory,config_path,exp,grids,tuple(bundles),
        tuple((parse_met_em_name(path)[1]-exp.start_time).total_seconds()/3600 for path in run.paths[1]),
        run.interval_seconds,MappingProxyType({'handoff':'WPS metgrid','forcing_origin':'not declared by input files'}),
        resolve_execution_plan(exp),MappingProxyType(hashes),MappingProxyType(artifacts),root_boundaries,source='met_em',surface_analyses=MappingProxyType(surface_analyses))


DOOR = 'woof run --met-em'


def refuse_nest_after_window(run, run_seconds):
    """A shortened run must still reach every nest's start (plan review)."""
    end = run.experiment.start_time + timedelta(seconds=float(run_seconds))
    for nest in getattr(run, 'delayed_nests', ()):
        if nest.start_time >= end:
            raise ValueError(
                f'--run-seconds {float(run_seconds):g} ends the run at {end:%Y-%m-%d %H:%M:%S}, '
                f'at or before d{nest.grid_id:02d} starts ({nest.start_time:%Y-%m-%d %H:%M:%S}, '
                'its namelist start_*); a nest must start inside the run. Run longer, or start '
                'the nest earlier')


def write_nest_birth_receipts(outdir, initialization):
    """``nest-births.json``: what each late nest was born from, when it was.

    Written only by a run in which a nest that starts later than d01 was
    born, so every other run's output folder is unchanged.  A resumed run
    rewrites it with the births that happened in that process.
    """
    receipts = list(getattr(initialization, 'birth_receipts', ()) or ())
    if not receipts:
        return
    path = Path(outdir)/'nest-births.json'
    path.write_text(json.dumps({'schema': 'gpuwm-metem-nest-births-v1', 'births': receipts},
                               sort_keys=True, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def announce_ocean(run, run_seconds=None):
    """The plan states the ocean (door item 6): a WRF namelist with no
    sf_ocean_physics runs none, as WRF does, and a long run hears the offer."""
    from woof.surface_ocean import domains_ocean_lines
    for line in domains_ocean_lines((dc.run for dc in run.experiment.domains),
                                    prefix=f'{DOOR}: ocean: ', run_seconds=run_seconds):
        print(line, flush=True)


def lake_plan_lines(run, *, restart=None):
    """What each domain's lakes will start from, for this door's plan review.

    Each domain's first met_em file holds its lake mask (``LU_INDEX ==
    ISLAKE``, what ``initialize_landuse`` makes the run's ``lakemask``), so
    with ``lake_state_source = "auto"`` each line is the run's own decision
    on that domain's lake cells
    (:func:`woof.ingest.lake_state.input_plan_sentences`).  The resolved
    run is read as ``woof.wrfinput_forecast.lake_plan_lines`` reads its
    own: a stand-in with no domains or no files has nothing to plan.
    """
    from woof.ingest.lake_state import input_plan_sentences
    experiment = getattr(run, 'experiment', None)
    if not getattr(experiment, 'domains', None):
        return []
    paths = getattr(run, 'paths', None)
    if restart is None and not paths:
        return []
    return input_plan_sentences(experiment, {gid: files[0] for gid, files in (paths or {}).items()},
                                latitude='XLAT_M', longitude='XLONG_M', restart=restart)


def run_metem_forecast(directory, outdir, *, run_seconds=None, restart=None,
                       io_mode='history', health_debug=False, gpu_uuid=None,
                       exclusive_gpu=True, rrtmg_variant=None, vertical_grid=None,
                       render_products=None, render_dir=None, progress_options=None,
                       relaunched=False, vertical_levels=None, allow_shared_gpu=False,
                       output_owner=None, ensemble_request=None,
                       lake_state=None, lake_state_path=None, tiles=None, tiles_vram_gib=None):
    import os
    import subprocess
    import sys
    import time
    from woof.metem_door import resolve_metem_run, check_analyzed_scalar_capabilities
    from woof.stage_reuse import claim_run_output
    from woof.wrfinput_forecast import announce_wrf_substitutions, worker_exit_status
    started = time.perf_counter()
    from woof.ensemble.door import request_for_inputs, production_run_scope
    request = request_for_inputs(override=ensemble_request)
    from woof.ensemble.calibration_admission import refuse_native_random
    refuse_native_random(directory)
    run = resolve_metem_run(directory, rrtmg_variant=rrtmg_variant,
                            lake_state=lake_state, lake_state_path=lake_state_path,
                            **({} if tiles is None else {'tiles': tiles}),
                            **({} if tiles_vram_gib is None else {'tiles_vram_gib': tiles_vram_gib}))
    lake_state_note = getattr(run, 'lake_state_note', None)
    if lake_state_note is not None and not relaunched:
        print(f'{DOOR}: {lake_state_note}.', flush=True)
    if not relaunched:
        from woof.namelist_import import announce_import_warnings
        announce_import_warnings(getattr(run, 'substitution_report', None), DOOR)
        for nest in getattr(run, 'delayed_nests', ()):
            print(f'{DOOR}: {nest.sentence(run.experiment.start_time)}.', flush=True)
        if tiles is not None:
            print(f'{DOOR}: --tiles {tiles}: [tiles] mode = "{tiles}" '
                  + ('' if tiles_vram_gib is None else
                     f'within {float(tiles_vram_gib):g} GiB of card memory (--tiles-vram-gib) ')
                  + ('(every domain streams through host memory a tile at a time).' if tiles == 'on'
                     else '(a domain the card cannot hold streams through host memory; one that fits runs resident).'),
                  flush=True)
    # PLAN REVIEW, and it happens HERE.  Both of these used to fire inside
    # the spawned worker, after select_gpu, after the GPU file lock and
    # after outdir.mkdir: a refusal raised once the run had started.  The
    # resolved ``run`` is already in hand, so both are answerable before
    # line one of the launch, and the worker resolves the same selector
    # from the same bytes and gets the same answer.
    if run_seconds is not None:
        metem_window_seconds(run, run_seconds)
        refuse_nest_after_window(run, run_seconds)
    resolve_metem_vertical(run, run.toml_text, vertical_grid=vertical_grid,
                           vertical_levels=vertical_levels)
    # And the analyzed-field capability question, for the same reason and
    # through the same function the preparation's memory admission asks.
    # It used to be reachable only from inside prepare_metem_run, which
    # the supervised parent reaches after select_gpu, the GPU file lock
    # and outdir.mkdir, so a met_em carrying a field this build cannot
    # transport was refused once the run had started.
    check_analyzed_scalar_capabilities(run)
    if not relaunched:
        if restart is not None:
            from woof.parent_strip import review_strip_restart
            review_strip_restart(run.experiment, outdir, restart, run_seconds)
        announce_ocean(run, run_seconds)
        # What the lakes will start from, at plan review (defect 5 of the
        # 2026-11-12 runner list); the forecast prints what it got.  A
        # --lake-state forcing or ROW choice already printed its own line
        # above and gets no second one.  An explicit auto gets this one
        # too: the flag's line names no source, and this one says which
        # source this domain's lakes are asked of, or that none is.  The
        # met_em files hold the lake mask, so the line is the run's own
        # decision on each domain's lake cells, not a condition.
        if lake_state_note is None or lake_state == 'auto':
            for line in lake_plan_lines(run, restart=restart):
                print(f'{DOOR}: {line}', flush=True)
    from woof.tables import _ensure_for_load as ensure
    ensure(run.experiment)
    # Plan review, and before the card: a refused --outdir used to be
    # an errno raised inside the worker child, minutes after this
    # process had reserved a GPU for it.
    try:
        output_claim = claim_run_output(outdir, flag='--outdir',
                                  protected_roots=(Path(directory),), resume=restart,
                                  owner_token=output_owner)
    except (ValueError, FileExistsError) as error:
        print(f'{DOOR}: --outdir refused: {error}', file=sys.stderr)
        return 2
    outdir = output_claim.path
    try:
        # The supervised child re-enters this door after the parent below
        # has already printed the pair at plan review.
        missing = announce_render_readiness(DOOR, announce=not relaunched)
        if exclusive_gpu:
            from woof.supervisor import priced_reservation_bytes
            from woof.ensemble.supervised_devices import input_device_lease
            command = [sys.executable,'-m','woof.metem_forecast','--met-em',str(Path(directory).resolve()),
                       '--outdir',str(outdir),'--io-mode',io_mode,'--_worker',
                       '--_output-owner',output_claim.token]
            if rrtmg_variant is not None: command += ['--rrtmg-variant',rrtmg_variant]
            if tiles is not None: command += ['--tiles',tiles]
            if tiles_vram_gib is not None: command += ['--tiles-vram-gib',repr(float(tiles_vram_gib))]
            if lake_state is not None: command += ['--lake-state',lake_state]
            if lake_state_path is not None: command += ['--lake-state-path',str(Path(lake_state_path).resolve())]
            if vertical_grid is not None: command += ['--vertical-grid',vertical_grid]
            if vertical_levels is not None: command += ['--vertical-levels',str(int(vertical_levels))]
            if run_seconds is not None: command += ['--run-seconds',str(run_seconds)]
            if restart is not None: command += ['--restart',str(Path(restart).resolve())]
            if health_debug: command += ['--health-debug']
            if request is not None:
                import json
                command += ['--ensemble-request', json.dumps(request.receipt())]
            # Carried to the child, which is where the run actually happens:
            # a product or progress flag dropped here is a flag that did
            # nothing on the supervised path people use by default.
            if render_products is not None: command += ['--products',str(render_products)]
            if render_dir is not None: command += ['--render-dir',str(Path(render_dir).resolve())]
            command += ProgressOptions.worker_flags(progress_options)
            with input_device_lease(request, gpu_uuid=gpu_uuid,
                    run_id=f'metgrid-{os.getpid()}', allow_shared_gpu=allow_shared_gpu,
                    reservation_bytes=priced_reservation_bytes(run.experiment)) as cuda_mask:
                # The card is priced against THIS run's reservation, from the
                # experiment the door has already resolved and through the
                # same function `woof run` prices from, so a co-tenant that
                # fits beside this run is admitted at both doors and one that
                # does not is refused at both.
                return worker_exit_status(subprocess.run(command,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=cuda_mask),check=False).returncode)
        if gpu_uuid is not None:
            raise ValueError('--gpu-uuid requires the default fresh worker; remove --no-supervise')
        from woof.go_cli import GoStageFailed
        from woof.prepared_domain_tree_forecast import run_prepared_tree
        from woof.filesystem_paths import io_path
        worker_output = io_path(outdir)
        print('met_em: preparing native initial states and lateral boundaries.', flush=True)
        inputs = prepare_metem_run(run,worker_output/'input',run_seconds=run_seconds,
                                   vertical_grid=vertical_grid,vertical_levels=vertical_levels,
                                   admit_forecast=admit_metem_forecast)
        announce_wrf_substitutions(run, inputs.prepared_root/'metgrid-import.json')
        plan = door_render_plan(worker_output, render_products=render_products,
                                render_dir=None if render_dir is None else io_path(render_dir),
                                init=inputs.experiment.start_time, can_draw=missing is None,
                                restart=None if restart is None else io_path(restart))
        initialization = MetemInitialization(inputs, delayed_nests=getattr(run, 'delayed_nests', ()))
        with production_run_scope(request, output_directory=worker_output, render_products=render_products):
            first_products = arm_door_first_products(plan, outdir=worker_output, started=started)
            try:
                run_prepared_tree(inputs,output_directory=worker_output,io_mode=io_mode,
                    restart=None if restart is None else io_path(restart),
                    health_debug=health_debug,progress_options=progress_options,
                    initialization=initialization,
                    **({} if first_products is None else {'first_products': first_products}))
            except BaseException as error:
                stop_door_renders(first_products, error)
                raise
            finally:
                write_nest_birth_receipts(worker_output, initialization)
            try:
                drawn = draw_door_products(plan, first_products=first_products, door=DOOR)
            except GoStageFailed as failure:
                print(f'{DOOR}: the forecast finished and its output is in {outdir}; '
                      f'the render stage exited {failure.code}.', file=sys.stderr)
                return failure.code
            from woof.wrfinput_forecast import door_products_exit
            return door_products_exit(plan, drawn=drawn, door=DOOR)
        return 0
    finally:
        output_claim.close()


def build_parser():
    """This worker's own command line.

    A function rather than a block inside :func:`main` so the flags it
    registers can be read without running the door, which is how the
    two WRF-input doors are held to the same set.
    """
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--met-em',type=Path,required=True)
    parser.add_argument('--rrtmg-variant',choices=('rrtmg_legacy','rte-rrtmgp'),default=None)
    from woof.ingest.lake_state import add_lake_state_arguments
    add_lake_state_arguments(parser)
    parser.add_argument('--vertical-grid',metavar='SELECTOR',
        help='vertical ladder selector: '+', '.join(METEM_VERTICAL_LADDERS)+
             '. The explicit ladder is spelled explicit:PATH, a TOML file carrying an '
             'eta_levels array. An explicit selector replaces the namelist eta_levels; '
             'omitting it keeps them, or generates WRF automatic levels when there are none')
    parser.add_argument('--vertical-levels',metavar='N',type=int,default=None,
        help='number of full eta levels (WRF e_vert) the resolved ladder carries, '
             'in place of the producing namelist e_vert. wrf-auto and native '
             'generate N levels; explicit:PATH takes its count from the file and '
             'refuses a different N')
    from woof.metem_door import METEM_TILES_MODES
    parser.add_argument('--tiles',choices=METEM_TILES_MODES,default=None,
        help="write [tiles] mode into the run's configuration: 'on' always streams each "
             "domain through host memory a tile at a time, 'auto' streams a domain only "
             'when tilestream.autoplan says the card cannot hold it. Absent: no [tiles] table')
    parser.add_argument('--tiles-vram-gib',type=float,default=None,metavar='GIB',
        help="with --tiles: the card memory the tile planner may use (the table's "
             'vram_budget_bytes), for a card shared with other work; absent, all of its free memory')
    parser.add_argument('--outdir',type=Path,required=True)
    parser.add_argument('--run-seconds',type=float)
    parser.add_argument('--restart',type=Path)
    parser.add_argument('--io-mode',choices=('history','none'),default='history')
    parser.add_argument('--health-debug',action='store_true')
    from woof.ensemble.door import add_arguments
    add_arguments(parser)
    parser.add_argument('--ensemble-request',default=None,help=argparse.SUPPRESS)
    parser.add_argument('--products',dest='render_products',default=None,metavar='LIST',
        help="which product plots this run draws, in woof render's own spelling: a "
             'comma-separated list, `all`, or `none` for no pictures.  Absent draws the '
             'default catalog at the end of the run')
    parser.add_argument('--render-dir',type=Path,default=None,metavar='DIR',
        help="where this run's pictures go; defaults to OUTDIR/" + RENDER_ROOT_NAME)
    add_progress_arguments(parser)
    parser.add_argument('--allow-shared-gpu',action='store_true',
        help='proceed when another CUDA compute process holds the selected GPU. The requested configuration is retained')
    # As on `woof run --met-em`: without it this door could not skip the priced envelope.
    parser.add_argument('--no-memory-gate',action='store_true',dest='no_memory_gate',
        help="run a case whose priced peak envelope exceeds this card's free memory anyway, as "
             '`woof run --no-memory-gate` does: the envelope is an upper bound and the card\'s own '
             'allocation then decides')
    parser.add_argument('--_worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--_output-owner',help=argparse.SUPPRESS)
    return parser


def main(argv=None):
    import sys
    args = build_parser().parse_args(argv)
    try:
        from woof.ensemble.calibration_admission import refuse_public_arguments
        refuse_public_arguments(args)
        from woof.provenance_gate import announce
        announce(DOOR)
        import json
        from woof.ensemble.door import request_for_inputs
        request = request_for_inputs(
            override=None if args.ensemble_request is None else json.loads(args.ensemble_request),
            members=args.members, keep_member_files=args.keep_member_files)
        from woof.core.resident_admission import memory_gate_override, shared_gpu_scope
        with memory_gate_override(args.no_memory_gate), shared_gpu_scope(args.allow_shared_gpu):
          return run_metem_forecast(args.met_em,args.outdir,run_seconds=args.run_seconds,
            restart=args.restart,io_mode=args.io_mode,health_debug=args.health_debug,
            exclusive_gpu=not args._worker,rrtmg_variant=args.rrtmg_variant,vertical_grid=args.vertical_grid,
            render_products=args.render_products,render_dir=args.render_dir,
            progress_options=ProgressOptions.from_args(args),relaunched=args._worker,
            vertical_levels=args.vertical_levels,allow_shared_gpu=args.allow_shared_gpu,
            output_owner=args._output_owner,
            lake_state=args.lake_state,lake_state_path=args.lake_state_path,
            **({} if args.tiles is None else {"tiles": args.tiles}),
            **({} if args.tiles_vram_gib is None else {"tiles_vram_gib": args.tiles_vram_gib}),
            **({} if request is None else {"ensemble_request": request.receipt()}))
    except (ValueError,OSError) as error:
        print(f'{DOOR}: {error}',file=sys.stderr)
        return 2






def _smooth_cg_case(exp, case, held: dict):
    """The root's met_em case with WRF's smooth_cg_topo terrain, when set.

    The first time read blends HGT_M toward that file's SOILHGT
    (dyn_em/module_initialize_real.F:739-752); every later time takes the
    same blended terrain, as real.exe's ``ht_smooth`` does (:754-761).
    """
    if not getattr(exp, "smooth_cg_topo", False):
        return case
    from dataclasses import replace
    from types import MappingProxyType

    from woof.ingest.cg_topo import apply_smooth_cg_topo

    if "HGT_M" not in held:
        source = case.source_orography
        held["HGT_M"] = apply_smooth_cg_topo(
            exp, {"HGT_M": case.terrain},
            source_orography=(source if source is not None
                              and np.size(source) else None),
            route="met_em")["HGT_M"]
    terrain = np.ascontiguousarray(held["HGT_M"], dtype=np.float64)
    statics = dict(case.statics)
    statics["HGT_M"] = terrain
    return replace(case, terrain=terrain, statics=MappingProxyType(statics))


if __name__ == '__main__':
    raise SystemExit(main())
