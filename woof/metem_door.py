"""Resolve a WPS metgrid directory through the existing namelist translator."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from woof.ingest.metem import (met_em_series, met_em_source_top_pressure_pa,
                                parse_met_em_name)
from woof.netcdf_bridge import open_dataset


@dataclass(frozen=True)
class MetemRun:
    directory: Path
    namelist_input: Path
    paths: dict[int, tuple[Path, ...]]
    metadata: dict[int, object]
    experiment: object
    toml_text: str
    substitution_report: object
    interval_seconds: int
    controls: dict
    #: How far the root domain's met_em series forces the run, in seconds
    #: from ``experiment.start_time``.  This, and NOT the producing
    #: namelist's ``run_seconds``, is what limits the window a caller may
    #: ask for: a directory holding 48 h of forcing is a 48 h directory
    #: whatever number the namelist that made it happened to carry.
    #: Derived from file NAMES only (``parse_met_em_name``), so it is
    #: available at plan review with no file read.
    coverage_seconds: float = 0.0
    #: The smallest analyzed pressure in the root series, in pascals.  A
    #: requested model top above it is a ladder this source cannot
    #: support, and carrying the number here is what lets that be refused
    #: at plan review instead of inside the worker.
    source_top_pressure_pa: float | None = None
    #: What ``--lake-state`` chose, as one sentence for plan review; None
    #: when the flag was not given (the run keeps lake_state_source=auto).
    lake_state_note: str | None = None
    #: One :class:`DelayedNest` per nest that starts later than d01, in
    #: grid order; empty for a tree whose domains all start together.
    delayed_nests: tuple = ()
    #: The ``--tiles`` mode written into the run's ``[tiles]`` table, or
    #: None (no table: the run is unchanged).
    tiles: str | None = None


#: How a nest that starts later than d01 is born on this door, from the
#: producing namelist's ``fine_input_stream`` for that domain.  WRF's
#: med_nest_initial (share/mediation_integrate.F) first interpolates the
#: whole nest from its parent, then reads the nest's input stream:
#: stream 0 overwrites every field with the nest's own input, stream 2
#: only its static and masked land-surface fields.
NEST_BIRTH_PARENT = 'parent'
NEST_BIRTH_OWN_INPUT = 'own-input'


@dataclass(frozen=True)
class DelayedNest:
    """A nest that starts later than d01, and what it is born from."""
    grid_id: int
    parent_id: int
    start_time: object
    fine_input_stream: int
    birth: str
    met_em: Path

    def receipt(self):
        return {'valid_time': self.start_time.isoformat(),
                'fine_input_stream': int(self.fine_input_stream),
                'birth': self.birth, 'met_em': self.met_em.name}

    def sentence(self, root_start):
        offset = (self.start_time - root_start).total_seconds()
        when = (f'd{self.grid_id:02d} starts at {self.start_time:%Y-%m-%d %H:%M} UTC, '
                f'{offset/3600:g} h after d01')
        if self.birth == NEST_BIRTH_PARENT:
            return (f'{when}; fine_input_stream = 2: it is born from d{self.parent_id:02d}\'s '
                    'state at that time (3-D atmosphere interpolated from the parent, with '
                    'WRF\'s column-mass adjustment onto its own terrain), and its terrain, land '
                    f'use and land-surface state come from {self.met_em.name}')
        return (f'{when}; fine_input_stream = 0: it is initialized from its own analysis, '
                f'{self.met_em.name}, at that time')


def _metadata(path):
    """Read layout authority without decoding atmospheric payloads."""
    with open_dataset(path) as ds:
        attrs = dict(ds.global_attributes)
        for name in ('GRID_ID', 'PARENT_ID', 'I_PARENT_START', 'J_PARENT_START',
                     'PARENT_GRID_RATIO'):
            if name not in attrs and name.lower() in attrs:
                attrs[name] = attrs[name.lower()]
        for name in ('GRID_ID', 'PARENT_ID', 'I_PARENT_START', 'J_PARENT_START',
                     'PARENT_GRID_RATIO', 'MAP_PROJ'):
            value = attrs.get(name)
            if value is None or not np.isfinite(value) or float(value) != int(value):
                raise ValueError(f'{path.name}: missing or noninteger layout attribute {name}')
        _, time = parse_met_em_name(path)
        return SimpleNamespace(path=path, global_attributes=attrs,
            nx=len(ds.dimensions['west_east']), ny=len(ds.dimensions['south_north']),
            start_date=time.strftime('%Y-%m-%d_%H:%M:%S'),
            variables={name:tuple(var.shape) for name,var in ds.variables.items()})


#: Why a domain with ``sst_update`` is not streamed: the prepared SST planes
#: cover the whole domain, and a tile binds them at its own shape ("surface
#: analysis grid shape differs from the model", after the preparation).
STREAMED_SST_UPDATE = (
    'sst_update = 1 reads its sea-surface temperature fields for the whole domain at once, which a '
    'domain streamed tile by tile does not hold. Run it on a card that holds the domain, without '
    '--tiles on, or set sst_update = 0')


def refuse_unstreamable(exp) -> None:
    """``--tiles on`` for a namelist no tile can run, at plan review."""
    for domain in exp.domains:
        if domain.run.dfi_opt:
            raise ValueError(
                f'--tiles on: dfi_opt = {int(domain.run.dfi_opt)} runs the digital filter with every '
                'domain held whole on the card, so nothing would stream; drop --tiles on, or set '
                'dfi_opt = 0')
        if domain.run.sst_update:
            raise ValueError(f'--tiles on: d{domain.grid_id:02d} has {STREAMED_SST_UPDATE}')


#: ``--tiles`` on the met_em door: the modes ``woof downscale --tiles``
#: takes.  Absent means no ``[tiles]`` table, which is the run as before.
METEM_TILES_MODES = ("on", "auto")


def with_tiles_table(text: str, mode: str | None, *, vram_gib: float | None = None) -> str:
    """Append a ``[tiles]`` table carrying ``mode`` to a translated TOML.

    The one writer of the table for the WRF doors (``woof run --met-em
    --tiles``, ``woof check --met-em --tiles``, ``woof import-namelist
    --tiles``), spelled as ``woof downscale --tiles`` writes it: the mode;
    the tiling itself is :mod:`tilestream.autoplan`'s.  ``vram_gib``
    (``--tiles-vram-gib``) adds the table's ``vram_budget_bytes``: the card
    memory the planner may use in place of all the card's free memory, for a
    card shared with other work.  ``None`` mode returns the text unchanged.
    A text that already carries a ``[tiles]`` table is refused rather than
    given a second one.
    """
    if mode is None:
        if vram_gib is not None:
            raise ValueError('--tiles-vram-gib sizes the [tiles] table --tiles writes; give --tiles too')
        return text
    if mode not in METEM_TILES_MODES:
        raise ValueError(f"--tiles must be one of {list(METEM_TILES_MODES)}, got {mode!r}")
    import math
    import re
    if vram_gib is not None and (not math.isfinite(float(vram_gib)) or float(vram_gib) <= 0):
        raise ValueError(f'--tiles-vram-gib must be a positive number of GiB, got {vram_gib!r}')
    if re.search(r'(?m)^\s*\[tiles\]\s*$', text):
        raise ValueError('the translated configuration already carries a [tiles] table; '
                         '--tiles would be a second statement of it')
    lines = ['', '[tiles]', f'mode = "{mode}"']
    if vram_gib is not None:
        lines.append(f'vram_budget_bytes = {int(float(vram_gib) * 2**30)}')
    return text.rstrip('\n') + '\n' + '\n'.join(lines) + '\n'


def resolve_metem_run(directory, *, rrtmg_variant=None, lake_state=None, lake_state_path=None,
                      tiles=None, tiles_vram_gib=None):
    from woof.experiment import build_experiment
    from woof.namelist_import import import_namelists, parse_namelist
    from woof.wrfinput_door import (refuse_latlon_files, synthesize_wps_namelist,
                                     require_preserved_wrf_selectors)
    import tomllib

    directory = Path(directory).resolve()
    namelist = directory/'namelist.input'
    if not directory.is_dir() or not namelist.is_file():
        raise ValueError('--met-em DIR requires met_em.d0*.nc and the producing namelist.input in DIR')
    ids = set()
    for path in directory.glob('met_em.d*'):
        domain, _ = parse_met_em_name(path)
        ids.add(int(domain[1:]))
    if not ids or ids != set(range(1, max(ids)+1)):
        raise ValueError('met_em domain files must include d01 and every consecutive child domain')
    paths = {gid:met_em_series(directory, f'd{gid:02d}') for gid in sorted(ids)}
    metadata = {gid:_metadata(files[0]) for gid,files in paths.items()}
    refuse_latlon_files(metadata)
    root_attrs = metadata[1].global_attributes
    for gid, item in metadata.items():
        for key in ('MMINLU', 'NUM_LAND_CAT'):
            if key not in item.global_attributes:
                raise ValueError(f'{item.path.name}: missing land-use identity {key}')
        if item.global_attributes['GRID_ID'] != gid:
            raise ValueError(f'{item.path.name}: grid_id disagrees with filename')
    with TemporaryDirectory(prefix='gpuwm-metgrid-') as temporary:
        wps_path = Path(temporary)/'namelist.wps'
        # No &share start_date: every domain's start is namelist.input's
        # start_* (a WRF delayed nest starts later than d01), and each
        # domain's met_em series is held to its own start below, by file.
        wps_path.write_text(synthesize_wps_namelist(metadata, start_dates=False), encoding='utf-8')
        text, report = import_namelists(wps_path, namelist, rrtmg_variant=rrtmg_variant,
            landuse_identity={key:root_attrs[key] for key in ('MMINLU', 'NUM_LAND_CAT')},
            metgrid_initialization=True, delayed_nest_parent_birth=True)
    require_preserved_wrf_selectors(report)
    # --lake-state, through the one function the wrfinput door calls too.
    from woof.ingest.lake_state import select_lake_state
    text, lake_state_note = select_lake_state(text, lake_state, lake_state_path)
    # --tiles: the [tiles] table the TOML door reads, written by the one
    # function import-namelist --tiles writes it with.  Absent: no table.
    text = with_tiles_table(text, tiles, vram_gib=tiles_vram_gib)
    exp = build_experiment(tomllib.loads(text), source=str(namelist))
    if tiles == 'on':
        refuse_unstreamable(exp)
    if tuple(domain.grid_id for domain in exp.domains) != tuple(paths):
        raise ValueError('namelist max_dom differs from the met_em domain inventory')
    parsed = parse_namelist(namelist)
    interval = parsed['time_control'].get('interval_seconds', [10800])[0]
    if isinstance(interval, bool) or not np.isfinite(interval) or interval <= 0 or int(interval) != interval:
        raise ValueError('interval_seconds must be a positive integer')
    # WRF's delayed nest: a child whose start_* is later than its parent's
    # starts then, from the met_em file valid at ITS start (real.exe makes
    # that child's wrfinput from exactly that file).  The series is cut to
    # begin there; a child only ever reads its first file.
    for domain in exp.domains:
        if domain.parent_id == 0:
            continue
        files = paths[domain.grid_id]
        times = [parse_met_em_name(path)[1] for path in files]
        start = exp.domain_start_time(domain.grid_id)
        if start not in times:
            wanted = f'met_em.d{domain.grid_id:02d}.{start:%Y-%m-%d_%H:%M:%S}.nc'
            raise ValueError(
                f'd{domain.grid_id:02d}: namelist.input starts this domain at '
                f'{start:%Y-%m-%d_%H:%M:%S}, so it needs {directory/wanted}, which is not there; '
                f'the d{domain.grid_id:02d} met_em files in {directory} are valid at '
                f'{[f"{time:%Y-%m-%d_%H:%M:%S}" for time in times]}. Run metgrid with this '
                f"domain's namelist.wps start_date = '{start:%Y-%m-%d_%H:%M:%S}', or set its "
                'start_* to a time one of these files is valid at')
        paths[domain.grid_id] = files[times.index(start):]
    for domain in exp.domains:
        files = paths[domain.grid_id]
        times = [parse_met_em_name(path)[1] for path in files]
        if not times or times[0] != exp.domain_start_time(domain.grid_id) or (domain.parent_id == 0 and len(times) < 2):
            raise ValueError(f'd{domain.grid_id:02d}: met_em must start at the namelist start and include a later boundary time')
        if any((b-a).total_seconds() != interval for a,b in zip(times,times[1:])):
            raise ValueError(f'd{domain.grid_id:02d}: met_em times must follow interval_seconds={interval}')
        if domain.parent_id == 0 and times[-1] < exp.start_time + timedelta(seconds=exp.run_seconds):
            raise ValueError(f'd{domain.grid_id:02d}: met_em stops at {times[-1]:%Y-%m-%d_%H:%M:%S}, the last valid time in the series, but the namelist asks for {exp.run_seconds:.0f} s ending {exp.start_time+timedelta(seconds=exp.run_seconds):%Y-%m-%d_%H:%M:%S}; supply forcing through the requested end, or shorten the namelist duration')
        item = metadata[domain.grid_id]
        if (domain.run.nx, domain.run.ny) != (item.nx, item.ny):
            raise ValueError(f'd{domain.grid_id:02d}: namelist dimensions differ from met_em')
        if domain.run.sf_surface_physics == 7:
            # Pleim-Xiu weights its tables by these fractions: without them the
            # run would stop at its physics start, after the preparation.
            missing = [name for name in ('LANDUSEF', 'SOILCBOT') if name not in item.variables]
            if missing:
                raise ValueError(f'{item.path.name}: sf_surface_physics = 7 (Pleim-Xiu) needs {missing}, the '
                                 'land-use and soil category fractions geogrid writes; retain them through '
                                 'metgrid, or select another land surface')
        # At plan review, so `woof check --met-em` and `woof run --met-em`
        # give one answer: the run's land model reads LAI12M only with
        # rdlai2d (woof.metem_forecast.metgrid_soil takes VEGPARM.TBL leaf
        # area otherwise, as WRF does).
        if metgrid_run_reads_lai12m(domain.run) and 'LAI12M' not in item.variables:
            raise ValueError(f'{item.path.name}: land-surface initialization needs [\'LAI12M\'] '
                             '(rdlai2d = .true. makes the land model read the monthly LAI12M field; '
                             'with rdlai2d = .false. it takes leaf area from VEGPARM.TBL); '
                             'retain these metgrid/geogrid fields')
    delayed = metem_delayed_nests(exp, parsed, paths, int(interval))
    return MetemRun(directory, namelist, paths, metadata, exp, text, report, int(interval), parsed,
                    metem_coverage_seconds(paths, exp.start_time),
                    met_em_source_top_pressure_pa(paths[1][0]), lake_state_note,
                    delayed, tiles)


def metem_delayed_nests(exp, parsed, paths, interval):
    """Every nest that starts later than d01, with what it is born from.

    The structural rules (a nest starts inside the run, not before its
    parent, on a parent step) are build_experiment's and have already
    run.  This adds the met_em door's own: the timing contract every
    route's clock is held to (a nest born from its OWN analysis at a time
    that is not a forcing seam is refused there, by name; a nest born
    from its live parent reads no forcing snapshot and is exempt from
    that one rule only), asked here so plan review refuses what the
    worker would.
    """
    from woof.experiment import delayed_domain_ids, validate_boundary_timing
    from woof.namelist_import import FINE_INPUT_STREAM_DELAYED_NEST
    gids = delayed_domain_ids(exp)
    if not gids:
        return ()
    column = list(parsed.get('time_control', {}).get('fine_input_stream') or [0])
    column = column + [column[-1]] * (len(exp.domains) - len(column))
    nests = []
    for gid in gids:
        domain = exp.domain(gid)
        stream = int(column[gid - 1])
        birth = (NEST_BIRTH_PARENT if stream == FINE_INPUT_STREAM_DELAYED_NEST
                 else NEST_BIRTH_OWN_INPUT)
        nests.append(DelayedNest(int(gid), int(domain.parent_id),
                                 exp.domain_start_time(gid), stream, birth,
                                 paths[gid][0]))
    try:
        validate_boundary_timing(
            exp, int(interval), source='woof run --met-em (met_em interval_seconds)',
            live_born_children=tuple(n.grid_id for n in nests if n.birth == NEST_BIRTH_PARENT))
    except ValueError as error:
        own = [n for n in nests if n.birth == NEST_BIRTH_OWN_INPUT]
        if not own:
            raise
        named = ', '.join(f'd{n.grid_id:02d}' for n in own)
        raise ValueError(
            f'{error} With fine_input_stream = 0, {named} is initialized from its own '
            'analysis at its start, and this engine starts such a nest only on a '
            'forcing time. Set fine_input_stream = 2 for it to be born from its '
            "parent's state at its start (WRF's delayed-nest pattern; its own met_em "
            'then supplies terrain, land use and the land-surface state), or start it '
            'on a forcing time.') from None
    return tuple(nests)


def metgrid_run_reads_lai12m(cfg):
    """Does this run's land model read the monthly LAI12M field?

    Only Noah (2) and RUC (3) with ``rdlai2d`` do (woof/config.py refuses
    the flag for any other land model); every other run takes leaf area from
    its tables, exactly as WRF does.  It lives here, in the door the
    preparation-only package carries, so plan review needs no forecast module
    (THE BREAKAGE: the RW-WPS wheel staging refused metem_door.py importing
    woof.metem_forecast, an excluded executor module).
    """
    return int(getattr(cfg, 'sf_surface_physics', 0)) in (2, 3) and bool(getattr(cfg, 'rdlai2d', False))


def metem_coverage_seconds(paths, start_time):
    """How far the root met_em series forces, from its file NAMES alone.

    ``parse_met_em_name`` reads the name and nothing else
    (woof/ingest/metem.py:130-145), so this is a plan-review quantity: no
    file is opened and no boundary array is decoded to learn it.
    """
    times = [parse_met_em_name(path)[1] for path in paths[1]]
    return (times[-1] - start_time).total_seconds()


def metgrid_surface_pressure_route(attributes, sfcp_to_sfcp, name):
    """Which of real.exe's three surface-pressure routes a met_em takes.

    module_initialize_real.F:1392-1428 (identical in WRF 4.6.1 and 4.8.0):
    sfcprs3 needs PSFC, SOILHGT and SLP; sfcprs2 (sfcp_to_sfcp) needs PSFC
    and SOILHGT; otherwise sfcprs needs SLP alone; with none of those
    real.exe stops ("not enough info for a p sfc computation").  SOILHGT
    is optional there: a met_em made without the driving model's terrain
    (ERA5 without its invariant geopotential) takes sfcprs.  PSFC stays
    required here because WOOF-ArWen anchors every column's surface
    pseudo-level on it (woof.ingest.metem proves PRES level 0 is PSFC).
    """
    operation = 'sfcprs2' if sfcp_to_sfcp else 'sfcprs3'
    if attributes.get('FLAG_PSFC') != 1:
        raise ValueError(
            f'{name}: {operation} requires FLAG_PSFC=1: the met_em has no PSFC (the driving '
            "model's surface pressure), which anchors the bottom of every column. Include "
            "it in the ungrib input (ERA5: single-level 'surface_pressure', param 134) and "
            'rerun metgrid')
    if attributes.get('FLAG_SOILHGT') == 1:
        if not sfcp_to_sfcp and attributes.get('FLAG_SLP') != 1:
            raise ValueError(
                f'{name}: sfcprs3 requires FLAG_SLP=1: the met_em has no PMSL (sea-level '
                'pressure); real.exe stops here too ("not enough info for a p sfc '
                "computation\"). Include it (ERA5: single-level 'mean_sea_level_pressure', "
                'param 151) or set sfcp_to_sfcp = .true. in namelist.input')
        return operation
    if attributes.get('FLAG_SLP') != 1:
        raise ValueError(
            f"{name}: the met_em carries neither SOILHGT (the driving model's terrain) nor "
            'PMSL (sea-level pressure), so there is no way to form the surface pressure on '
            'the WRF terrain; real.exe stops here too ("not enough info for a p sfc '
            "computation\"). Include PMSL (ERA5: 'mean_sea_level_pressure', param 151) "
            "or the driving model's terrain (ERA5: the invariant surface geopotential, "
            'param 129, which ungrib turns into SOILHGT), and rerun metgrid')
    return 'sfcprs'


def metgrid_initialization_controls(case, run, *, cfg=None):
    """Resolve WRF's actual preparation branches from controls and field flags."""
    from woof.ingest.real import DECLARED_ANALYZED_HYDROMETEORS
    from woof.ingest.analyzed_numbers import METGRID_NUMBER_FIELDS
    if cfg is not None:
        check_analyzed_scalar_capability(case.attributes, cfg)
    values = run.controls.get('domains', {})
    requested = values.get('sfcp_to_sfcp', [False])
    use_sh = values.get('use_sh_qv', [False])
    for name, value in (('sfcp_to_sfcp', requested), ('use_sh_qv', use_sh)):
        if len(value) != 1 or not isinstance(value[0], bool):
            raise ValueError(f'{name} requires one logical value')
    # WRF real.F:1213 forces sfcprs2 for an ascending (hybrid) input
    # pressure stack. Use the file's actual order, before native sorting.
    ascending = bool(np.all(np.diff(case.snapshot.levels_hpa) > 0))
    sfcp = requested[0] or ascending
    extra = {}
    route = metgrid_surface_pressure_route(case.attributes, sfcp, case.path.name)
    if route == 'sfcprs':
        # module_initialize_real.F:1392-1428: without SOILHGT neither
        # sfcprs3 nor sfcprs2 can run, whatever sfcp_to_sfcp says, and
        # real.exe takes surface pressure from sea-level pressure.
        sfcp = False
        extra['flag_soilhgt'] = False
    if not sfcp and 'PMSL' not in case.snapshot.fields:
        raise ValueError(f'{case.path.name}: {route} requires the declared PMSL field')
    if 'num_metgrid_levels' in values and values['num_metgrid_levels'] != [case.geometry['num_metgrid_levels']]:
        raise ValueError('num_metgrid_levels differs from the file vertical dimension')
    from woof.ingest.metem import RH_DERIVED_LANE
    lane = getattr(case, 'lane', None)
    if lane in ('rh', RH_DERIVED_LANE):
        # A file with RH and neither FLAG_QV nor FLAG_SH: real.exe sets
        # use_sh_qv = .FALSE. itself (module_initialize_real.F:1119), so
        # the namelist's value cannot select the direct-qv lane here.
        use_sh = [False]
    if lane == RH_DERIVED_LANE:
        # Nor does real.exe make its FLAG_SH surface test (:1150, SH at the
        # first point below 1e-6 replaces the surface level) on an RH file.
        extra['flag_sh_surface_fallback'] = False
    return {'sfcp_to_sfcp':sfcp, 'use_sh_qv':use_sh[0],
            'analyzed_species':tuple(name for name in DECLARED_ANALYZED_HYDROMETEORS if name in case.snapshot.fields),
            'analyzed_surface_fields':tuple(name for name in DECLARED_ANALYZED_HYDROMETEORS if name in case.snapshot.fields),
            'analyzed_number_fields':tuple(name for name in METGRID_NUMBER_FIELDS if name in case.snapshot.fields),
            **extra}


def check_analyzed_scalar_capability(attributes, cfg):
    """Refuse only flagged state that the selected active package would lose.

    QNWFA and QNIFA are rows of ``analyzed_numbers.METGRID_NUMBER_FIELDS``
    now, so they need no arm here: a package that transports nwfa/nifa
    keeps them through the same generic route as QNI/QNC/QNR, and a
    package that does not discards them exactly like an inactive P_QN*.
    QNBCA is the one gap that is real, and it was the one this function
    could never reach: no package in this build declares an ``nbca``
    species, so intersecting the alias with ``nest_field_kinds`` was
    always empty.  It is tested directly instead.
    """
    from woof.ingest.analyzed_numbers import METGRID_NUMBER_FIELDS
    for name in (*METGRID_NUMBER_FIELDS, 'QNBCA'):
        if attributes.get('FLAG_'+name, 0) not in (0, 1):
            raise ValueError(f'FLAG_{name} must be 0 or 1')
    if attributes.get('FLAG_QNBCA', 0) == 1 and int(cfg.mp_physics) == 28:
        raise ValueError('FLAG_QNBCA=1 supplies an analyzed black-carbon number, and this build\'s mp=28 package carries no qnbca species (Registry/registry.new3d_wif:82; absent from core/moist.py:119 and core/state.py), so the field would be silently dropped. Regenerate met_em without QNBCA, or run mp=28 with the water/ice-friendly pair alone')


def check_analyzed_scalar_capabilities(run, exp=None):
    """Ask the capability question of every domain of a resolved run.

    THE ONE FUNCTION BOTH DOORS CALL, and the reason it exists: the
    per-domain check below was reachable only from
    :func:`metgrid_initialization_controls` and
    :func:`metgrid_memory_admission`, both of which run inside
    ``prepare_metem_run`` -- after ``select_gpu``, after the GPU file lock
    and after the output directory was created.  A refusal that fires
    there fires after the run has started.  Everything it needs is in the
    resolved ``MetemRun``, so ``run_metem_forecast`` asks it at plan
    review and the worker asks the same function of the same bytes.

    ``exp`` defaults to the run's own resolved experiment; the preparation
    passes the experiment it rebuilt from the substituted TOML, so the
    domains checked are the domains that will be built.
    """

    experiment = run.experiment if exp is None else exp
    for domain in experiment.domains:
        check_analyzed_scalar_capability(
            run.metadata[domain.grid_id].global_attributes, domain.run)


def metgrid_analysis_shapes(metadata):
    """The actual fields shared initialize_real uploads, from Rust inventory."""
    attrs, variables = metadata.global_attributes, metadata.variables
    specific = attrs.get('FLAG_SH') == 1
    shapes = {}
    pairs = [('TT','T2'),('GHT',None),('UU','U10'),('VV','V10')]
    pairs += [('SPECHUMD','Q2'),('PRES',None)] if specific else [('RH','RH2')]
    if not specific and 'PRES' in variables:
        # An RH file on levels that are not isobaric uploads the derived
        # specific humidity in RH's place AND its 3-D PRES
        # (woof.ingest.metem.RH_DERIVED_LANE).  The inventory cannot tell
        # isobaric PRES from model-level PRES without decoding it, so PRES
        # is priced for every RH file: one level stack over on a
        # pressure-level file, never under on a model-level one.
        pairs.append(('PRES', None))
    from woof.ingest.analyzed_numbers import METGRID_NUMBER_FIELDS
    pairs += [(name,name+'_SFC') for name in ('QC','QR','QI','QS','QG','QH') if attrs.get('FLAG_'+name) == 1]
    pairs += [(name,name+'_SFC') for name in METGRID_NUMBER_FIELDS if attrs.get('FLAG_'+name) == 1]
    for name, surface in pairs:
        shape = variables.get(name)
        if shape is None or len(shape) != 4 or shape[0] != 1 or shape[1] < 3:
            raise ValueError(f'{metadata.path.name}: {name} needs Time/level/y/x inventory for native initialization')
        shapes[name] = (shape[1]-1,*shape[2:])
        if surface is not None: shapes[surface] = tuple(shape[2:])
    # SOILHGT is optional, as it is to real.exe (flag_soilhgt): a met_em
    # made without the driving model's terrain initializes through sfcprs
    # (metgrid_surface_pressure_route).  Priced only when the file has it.
    wanted = {'PSFC': "the driving model's surface pressure, which anchors every column",
              'PMSL': 'sea-level pressure, declared by FLAG_SLP=1',
              'SOILHGT': "the driving model's terrain"}
    for name in ('PSFC', *(('SOILHGT',) if 'SOILHGT' in variables else ()),
                 *(('PMSL',) if attrs.get('FLAG_SLP') == 1 else ())):
        shape=variables.get(name)
        if shape != (1,metadata.ny,metadata.nx):
            held = 'is absent' if shape is None else f'has shape {shape}'
            raise ValueError(f'{metadata.path.name}: {name} ({wanted[name]}) {held}; it must be one '
                             f'Time record on the {metadata.ny} x {metadata.nx} mass grid. Rerun '
                             'metgrid with it in the ungrib input')
        shapes[name] = shape[1:]
    return shapes


def metgrid_memory_admission(run, exp, *, preprocess_backend=None):
    """Validate analyzed fields and report the advisory forecast memory estimate.

    The preparation's own fit is decided, not advised, by the price
    :func:`woof.metem_forecast.prepare_metem_run` weighs before it
    allocates; this receipt still records its phase estimate.
    """
    from woof.core.preflight import (device_memory_probe_subprocess, device_memory_probe_reason,
        profile_from_device_probe, estimate_phases)
    inventory = {gid:metgrid_analysis_shapes(item) for gid,item in run.metadata.items()}
    check_analyzed_scalar_capabilities(run, exp)
    probe = device_memory_probe_subprocess()
    free = None if probe is None else int(probe['free_bytes'])
    profile = profile_from_device_probe(probe)
    from woof.core.streaming import planner_machine
    from woof.preprocess_policy import resolve_preprocess_backend
    road = resolve_preprocess_backend(source='met_em', experiment=exp,
                                     requested=preprocess_backend)
    machine = planner_machine(vram_bytes=free, name='met_em estimate probe',
                              device_profile=profile)
    phases = estimate_phases(exp,source='met_em',forcing_interval_seconds=run.interval_seconds,
        ingest_forcing_interval_seconds=run.interval_seconds,forcing_intervals=len(run.paths[1])-1,
        analysis_shapes_by_domain=inventory,sequential_domains=True,
        profile=profile, machine=machine, preprocess_backend=road)
    # The FORECAST's advisory only.  The preparation is no longer advised
    # about: prepare_metem_run prices it and decides before it allocates
    # (auto to the CPU, explicit cuda refused), so an over-budget
    # preparation stopped being something this could only warn about.
    device_over = free is not None and phases.forecast_envelope_bytes > free
    host = phases.streamed
    # The one streamed host admission `woof go`, `woof check` and `woof
    # domain` read, so this advisory cannot pass a store they refuse.
    host_over = host is not None and phases.streamed_host_refusal() is not None
    warnings = []
    if device_over:
        warnings.append('The estimated forecast peak exceeds currently free VRAM. The requested settings are retained; allocation will report any actual memory failure. Free other memory or choose different settings if needed.')
    if host_over:
        warnings.append('The estimated streamed forecast store exceeds available host RAM. The requested settings are retained; allocation will report any actual memory failure. Free other memory or choose different settings if needed.')
    return {'policy':'advisory', 'warnings':warnings, 'preprocess_backend':road,
        'device_estimate_exceeds_available':device_over, 'host_estimate_exceeds_available':host_over,
        'host_store_bytes':None if host is None else host.host_bytes,
        'host_budget_bytes':None if host is None else host.host_budget_bytes,
        'analysis_shapes_by_domain':inventory, 'forecast_peak_bytes':phases.forecast_envelope_bytes,
        'preparation_peak_bytes':phases.ingest_envelope_bytes,'available_device_bytes':free,
        'device_probe_note':None if probe is not None else device_memory_probe_reason(),
        'retained_boundary_intervals':len(run.paths[1])-1,'sequential_domain_preparation':True}
