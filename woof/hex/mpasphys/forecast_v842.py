# Modified 2026-10-28: experimental HRRR-like profile and aerosol route support.
"""MPAS suite entry at the real forecast door; mpas_atm_core.F:589-596,1036-1040."""
from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from functools import lru_cache, partial
from datetime import datetime, timedelta
from fractions import Fraction
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping
import xml.etree.ElementTree as ET

from ..config import parse_fortran_namelist
from ..physics_suites import load_table, route_default_for
from importlib import import_module
from .driver_v842 import interval_seconds
from .pool_v842 import decode_registry_pools, pool_transport_threads


def run_step(arguments, config_dt) -> Fraction:
    """The run's step: ``--dt`` SECONDS when it names one, else the namelist's, which the door bound.

    THE BREAKAGE THIS PREVENTS: a run on an explicit ``--dt`` that lost stability went back three times and failed at
    the same step each time.  The door had bound the shorter step, and the whole ``--dt`` was read again here."""
    from ..forecast_resume import divisor
    selected = getattr(arguments, 'dt', None)
    return (Fraction(str(config_dt)) if selected in (None, 'auto', 'row')
            else Fraction(str(selected)) / divisor())


def integral_duration(duration, dt):
    """Resolve CLI float hours to whole steps with the forecast door's tolerance.

    Five minutes arrives through argparse as 0.08333333333333333 hours.
    Its decimal Fraction is just below 300 seconds. Snap only within 1e-9
    of a step, as the regular forecast door does; reject real partial steps.
    """
    if duration is None or dt <= 0 or duration <= 0:
        raise ValueError('native run duration must be a positive integral number of config_dt steps')
    steps = duration / dt
    nearest = round(steps)
    if nearest <= 0 or abs(steps - nearest) > Fraction(1, 10**9):
        raise ValueError('native run duration must be an integral number of config_dt steps')
    return nearest * dt


@dataclass(frozen=True)
class Stream:
    name: str
    directions: tuple[str, ...]
    filename: str
    input_interval: str
    output_interval: str
    fields: tuple[str, ...]
    filename_interval: str = "none"
    input_file: str | None = None
    # Retain precision, clobber and file-format controls for the Rust writer.
    options: dict | None = None


def stream_input_bindings(values):
    """Bind native input files explicitly; mpas_atmphys_init.F:451-475."""
    result = {}
    for value in values or ():
        name, separator, filename = value.partition('=')
        if not separator or not name or not filename:
            raise ValueError('stream input requires NAME=FILE')
        if name in result:
            raise ValueError(f'duplicate native stream input {name}')
        path = Path(filename).resolve()
        if not path.is_file():
            raise ValueError(f'native stream input {name} does not exist: {path}')
        result[name] = path
    return result


def deck_stream_inputs(streams_path, init, *, bound=(), explicit=(), fallback=(), missing=None):
    """Fixed-name start-time input files a deck's streams.atmosphere names, found where native would read them.

    Native runs in the deck's directory and reads every input stream with input_interval="initial_only" from its
    filename_template there at startup (the RRFS fork's ``invariant`` stream, ``ugwp_oro_data_in``), not only the
    ``input`` stream (MPAS-Model-rrfs/src/core_atmosphere/mpas_atm_core.F, the startup stream reads). The door
    binds ``input`` from --init and the orographic file from --orographic-statistics; every other such stream is
    bound here from the deck's directory, then the init's directory, when the file is there. A name bound
    explicitly (--stream-input, or one of the door's own options) is never replaced. Templates with time tokens
    (restart, IAU, boundaries) and streams in a package are left to their own machinery.
    THE BREAKAGE THIS PREVENTS: an RRFS deck's invariant file (land use, soil category and other static fields)
    was read only with --stream-input invariant=..., so a default run kept the init's land and soil category at
    129 sea-ice cells on x1.2562 and differed from native at f000.
    ``missing``, when a list, receives ``(name, template, searched directories)`` for each such file not found, and
    nothing is printed: the run refuses the ones its streams leave active (``unread_deck_inputs_refusal``).
    """
    import xml.etree.ElementTree as ET
    if streams_path is None:
        return {}
    # The directories as named, not their link targets: an init that is a link into a case store still sits in
    # the run's own directory, where native reads (resolving it searched the store and found nothing).
    roots = [Path(streams_path).absolute().parent]
    if init is not None:
        roots.append(Path(init).absolute().parent)
    found, absent = {}, []
    for element in ET.parse(streams_path).getroot():
        name = element.get('name')
        kind = (element.get('type') or '').split(';')
        template = element.get('filename_template') or ''
        if (name is None or name in ('input', 'restart') or name in bound or name in explicit
                or 'input' not in kind or element.get('input_interval') != 'initial_only'
                or element.get('packages') or not template or '$' in template):
            continue
        path = next((root / template for root in dict.fromkeys(roots) if (root / template).is_file()), None)
        if path is not None:
            found[name] = path.resolve()
        elif name not in fallback:
            absent.append((name, template, tuple(dict.fromkeys(roots))))
    if missing is not None:
        missing.extend(absent)
    elif absent:
        import sys
        print('woof hex: deck start-time input not found beside the deck or the init, its fields keep the '
              "init's values: " + ', '.join(f'{name} ({template})' for name, template, _ in absent)
              + '; bind one with --stream-input NAME=FILE', file=sys.stderr)
    return found


def unread_deck_inputs_refusal(streams_path, missing, active):
    """The refusal for deck start-time input files the run would read and cannot find, else ``None``.

    THE BREAKAGE THIS PREVENTS: a deck whose invariant stream (input_interval="initial_only") names a file that is
    not beside the deck or the init ran on with a stderr line, keeping the init's land use and soil category
    (x1.2562 hrrrv5 2023-03-31 12Z: 12,800,256 of 29,644,818 history and diagnostics words different by f006
    against the same run reading the file). Native MPAS ignores the read error; a run that cannot be told apart
    from a correct one at a glance is refused here instead, naming the file. Streams the Registry's packages leave
    inactive are never read, so they are not refused.
    """
    unread = [(name, template, roots) for name, template, roots in missing if name in active]
    if not unread:
        return None
    named = '; '.join(f"stream {name} reads {template}, not found in {', '.join(str(root) for root in roots)}"
                      for name, template, roots in unread)
    return (f'the streams deck {streams_path} reads start-time input files the run cannot find ({named}). '
            "Without them their fields keep the init's values (for the RRFS invariant stream that is land use and "
            'soil category: 12,800,256 of 29,644,818 words different by f006 on x1.2562 hrrrv5). Put each file '
            'beside the deck or beside --init as named (a link is fine), bind it with --stream-input NAME=FILE, or '
            "set that stream's input_interval to \"none\" in the deck to run on the init's values")


def require_table_stream_inputs(config, bindings):
    """An active table stream must have real bytes before native pool hydration.

    RRFS Registry.xml:1299-1310,4366-4392 defines NGW climatology independently
    of the initial weather state. Missing it must not retain init/default tau.
    """
    row = load_table()[getattr(config, 'table_key', 'mpasphys_v842')]
    for stream in row.get('native_table_streams', ()):
        if config.execution_options[stream['option']] != stream['value']:
            continue
        name = stream['stream']
        if name not in bindings or not Path(bindings[name]).is_file():
            raise FileNotFoundError(f"active climatology stream {name} requires {stream['filename']}; "
                                    f"install the fork tables or bind --stream-input {name}=FILE")


def _logical(value):
    if isinstance(value, str):
        return value.strip().casefold() in ('.true.', 'true', 't', '.t.')
    return bool(value)


def initial_state_control(config, text):
    """The row's restart control: which initial stream the core reads and whether it couples a cold start.

    One place for every suite row: the row's stream contract (``route_table.stream_contract``; MPAS-A v8.4.2's
    ``restart_v842`` for a row that names none, the fork's ``restart_rrfs`` for the RRFS rows) carries
    ``RestartControl``, the transcription of the core's own choice (MPAS-A mpas_atm_core.F:129-133,522-530;
    MPAS-Model-rrfs mpas_atm_core.F:134-150,542). THE BREAKAGE THIS PREVENTS: the choice was a per-row
    ``initial_state_selector`` key that b0b9a31 added to ``mpasphys_rrfs`` only; the 44c0849 re-pin row (hrrrv5)
    and the MPAS-A row lacked it, so ``config_do_restart = true`` read the restart into the physics pools while
    the dynamics cold-started from init.nc, a day-old state, and said nothing (hex-bitwise-long restart-check,
    x1.163842 hrrrv5, 2026-11-06: 25.3 M of 36.4 M diag words differed at +25 h).
    """
    from .route_table import stream_contract
    # A door with no namelist text (a deck-less run) has no group to parse; its controls are the defaults
    # and the execution options, as before this table-driven choice.
    groups = parse_fortran_namelist(text) if '&' in (text or '') else {}
    configs = {key: value for group in groups.values() for key, value in group.items()}
    configs.update(getattr(config, 'execution_options', None) or {})
    values = {key.casefold(): value for key, value in configs.items()}
    control = stream_contract(config).writer.RestartControl(_logical(values.get('config_do_restart', False)),
                                                           _logical(values.get('config_do_dacycling', False)))
    return control, configs


def initial_state_input(arguments, config, text, streams_path, bindings):
    """Resolve the row's initial stream once for pool hydration and dycore input.

    RRFS mpas_atm_core.F:120-166 reads invariant, then exactly one of input,
    da_state or restart; MPAS-A reads input or restart. Explicit stream bindings take
    precedence over a deck filename. Without a streams deck, --init names the selected state file.
    """
    row = load_table()[getattr(config, 'table_key', 'mpasphys_v842')]
    control, configs = initial_state_control(config, text)
    name = control.initial_stream
    if name in bindings:
        return name, bindings[name]
    if name != 'input' and streams_path is not None:
        from .runtime_v842 import expand_input_filename
        parser = row.get('streams_parser')
        if parser is None:
            tree = ET.parse(streams_path).getroot()
        else:
            parser_module, parser_call = parser.split(':', 1)
            tree = getattr(import_module(parser_module), parser_call)(streams_path)
        element = next((e for e in tree if e.get('name') == name), None)
        if element is None or 'input' not in element.get('type', '').split(';'):
            raise ValueError(f'initial state stream {name} is not an input stream in {streams_path}')
        start = getattr(arguments, 'start_time', None) or configs.get('config_start_time')
        template = element.get('filename_template', '')
        if start and template:
            filename = expand_input_filename(template, start)
            for directory in (Path(streams_path).absolute().parent, Path(arguments.init).absolute().parent):
                candidate = directory / filename
                if candidate.is_file():
                    return name, candidate.resolve()
        raise FileNotFoundError(f'initial state stream {name} has no readable file for {template!r}; '
                                f'bind it with --stream-input {name}=FILE')
    return name, Path(arguments.init).resolve()


def bind_stream_inputs(streams, bindings):
    """Keep native input and output paths distinct; mpas_atmphys_init.F:451-475."""
    known = {stream.name:stream for stream in streams}
    for name in bindings:
        if name not in known or 'input' not in known[name].directions:
            raise ValueError(f'native stream input {name} is not an active input stream')
    return tuple(replace(stream,input_file=str(bindings[stream.name]))
                 if stream.name in bindings else stream for stream in streams)


_MODE_KEYS = ('config_physics_mode', 'config_physics_correct_skip', 'config_numerics')


def split_physics_mode(text: str) -> tuple[str, str | None, tuple[str, ...]]:
    """Take the correct-mode keys out of &nhyd_model (MODE-KEY.md).

    The pristine MPAS v8.4.2 Registry has no such options, so the native pool decoder and the native
    library must never see them. A namelist without them is returned unchanged, character for character.
    """
    if not text.strip():
        return text, None, ()
    groups = {name: dict(values) for name, values in parse_fortran_namelist(text).items()}
    nhyd = {k.casefold(): k for k in groups.get('nhyd_model', {})}
    has_numerics = any(k.casefold() == 'config_numerics' for values in groups.values() for k in values)
    if not has_numerics and not any(key in nhyd for key in _MODE_KEYS):
        return text, None, ()
    mode = groups['nhyd_model'].pop(nhyd['config_physics_mode'], None) if 'config_physics_mode' in nhyd else None
    skip = groups['nhyd_model'].pop(nhyd['config_physics_correct_skip'], '') \
        if 'config_physics_correct_skip' in nhyd else ''
    for values in groups.values():
        for key in list(values):
            if key.casefold() == 'config_numerics':
                values.pop(key)
    if not isinstance(mode, (str, type(None))) or not isinstance(skip, str):
        raise ValueError('config_physics_mode and config_physics_correct_skip are character options')
    text = '\n'.join('&'+name+'\n'+'\n'.join(f'{k}={_literal(v)}' for k,v in values.items())+'\n/'
                     for name,values in groups.items())
    return text, None if mode is None else mode.strip(), tuple(s.strip() for s in skip.split(',') if s.strip())


def requested_physics_mode(arguments: Any, namelist_mode: str | None,
                           namelist_skip: tuple[str, ...]) -> tuple[str | None, tuple[str, ...]]:
    """The mode a run names (``--physics-mode`` or the namelist's config_physics_mode; None when neither
    does) and its skip list (``--physics-correct-skip``, repeatable or comma-separated, plus the namelist's)."""
    cli_mode = getattr(arguments, 'physics_mode', None)
    if cli_mode is not None and namelist_mode is not None and cli_mode != namelist_mode:
        raise ValueError(f'--physics-mode {cli_mode} and the namelist config_physics_mode={namelist_mode!r} '
                         'name two modes for one run')
    cli_skip = tuple(s.strip() for value in getattr(arguments, 'physics_correct_skip', None) or ()
                     for s in str(value).split(',') if s.strip())
    return (cli_mode if cli_mode is not None else namelist_mode,
            tuple(dict.fromkeys((*namelist_skip, *cli_skip))))


INIT_PROVENANCE_RRFS = 'gpuwm-hex.init-provenance/rrfs-v1'


def init_pin_refusal(init: Any, route_key: str, route: Mapping[str, Any], suite: str | None) -> None:
    """Refuse an init the RRFS producer made for another fork pin than the selected suite route's.

    THE BREAKAGE THIS PREVENTS (forecast initialization, eight-card system 2026-10-29): the HRRR start deck and 15 lagged-HRRR
    member inits were built by the rrfs-mpas-1d6e370e producer (an older venv), then queued under the
    44c0849 LAM-state analysis forecast, and nothing said so. Measured on that case (ne3km hrrrv5, 2023-07-10 09Z,
    same met and recipe, only the pin changed): the 44c0849 init writes tke and the 1d6e370e init does
    not, w differs in 93,554 of 9,763,380 words, and the start deck's q2/u10/v10 differ in every cell
    (zgrid, theta, qv and u are identical: the L60 hybrid transition sits above the model top). So the
    run starts from another pin's state and is not the RRFS v2 model it names. Only an init whose
    ``<init>.provenance.json`` (cold_start_rrfs, schema rrfs-v1) names a producer is checked; an
    analysis, a restart or a native init carries no such receipt and is not judged here. The LBC set is
    not judged: case 9 of the two pins wrote the same 230,673,900 words on that case.
    """

    if init is None:
        return
    real = Path(init).expanduser().resolve()
    receipt = real.with_name(real.name + '.provenance.json')
    if not receipt.is_file():
        return
    try:
        document = json.loads(receipt.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return
    if not isinstance(document, Mapping) or document.get('schema') != INIT_PROVENANCE_RRFS:
        return
    producer = document.get('producer')
    made_by = producer.get('key') if isinstance(producer, Mapping) else None
    if not made_by:
        return
    from .rrfs.cold_start_rrfs import load_producers
    producers = load_producers()['producers']
    wanted = {key for key, row in producers.items() if row.get('physics_table_key') == route_key}
    if route.get('init_producer'):
        wanted.add(route['init_producer'])
    if not wanted or made_by in wanted:
        return
    made_pin = str(producers.get(made_by, {}).get('source_pin') or producer.get('source_pin') or '?')[:8]
    run_pin = route.get('pin_set') or route_key
    from .. import numerics
    if not numerics.is_strict():
        # 0.7.3: one line, not a refusal, under the default numerics.  The state is a valid start (it differs from the
        # route's own producer in tke, w and the 2 m / 10 m diagnostics); the refusal stays under strict numerics, the
        # proof mode, where the run must be the pin it names.
        print(f'woof hex: {init} was made by the init producer {made_by} (fork {made_pin}); this forecast runs '
              f'{suite!r} on the {run_pin} route, whose producer is {" or ".join(sorted(wanted))}; running from it '
              '(strict numerics refuses this)', flush=True)
        return
    raise ValueError(
        f'{init} was made by the init producer {made_by} (fork {made_pin}, {receipt.name}), but this '
        f'forecast runs suite {suite!r} on the {run_pin} route, whose producer is {" or ".join(sorted(wanted))}. '
        'The two producers write different initial states (tke, w, the 2 m/10 m diagnostics), so the run '
        'would start from the other pin\'s state, neither pin. Rebuild the init with woof hex init '
        f'--physics-pin-set '
        f'{run_pin}, or run the forecast with the --physics-pin-set of the route that made the init')


def init_soil_refusal(init: Any, config: Any, suite: str | None) -> None:
    """Refuse an init whose soil column is not the one the selected land surface integrates.

    THE BREAKAGE THIS PREVENTS (published hex 0.5.0 and the 0.6.0 candidate, 2026-11-11, x1.40962, 2023-03-31 12Z):
    a plain ``woof hex forecast`` (the default suite convection_permitting, Noah, four soil layers) on an hrrrv5
    start file (RUC, nine soil levels) passed card admission and the asset fetch, then stopped in
    framework_init_v842.physics_registry_init, which writes Noah's four layer thicknesses into the init's
    nine-level ``dzs``: "could not broadcast input array from shape (4,1) into shape (9,40962)", rc 2, with no
    word about soil or the remedy.  The mirror case (a four-level init under RUC) meets the same write in
    framework_init_rrfs.physics_registry_init (read in the code, not run).

    The door does not map one column onto the other: RUC's nine are values at depths from 0 to 3 m, Noah's four
    are layers 0.1, 0.3, 0.6 and 1.0 m thick, and no route here carries a conversion between the two land
    models' soil states that has been judged.  So the run is refused by name before any card or asset is taken,
    with the two ways on.  The level counts are the suites table's (``options.config_lsm_scheme``).  An init
    that cannot be read, or carries no nSoilLevels, is not judged here.
    """

    if init is None or config is None:
        return
    scheme = str(getattr(config, 'selectors', {}).get('land_surface', '') or '').strip()
    table = load_table()
    rows = table.get('options', {}).get('config_lsm_scheme', {})

    def levels(name):
        row = rows.get(name) or {}
        return row.get('n_soil_levels', (row.get('carried') or {}).get('n_soil_levels'))

    wanted = levels(scheme)
    if wanted is None:
        return
    path = Path(init)
    try:
        from ..lbc import _open_lbc
        found = len(_open_lbc(path).dimensions['nSoilLevels'])
    except Exception:
        return
    if found == int(wanted):
        return
    suites = table.get('mpas_suites', {}).get('suites', {})
    fitting = sorted(name for name, row in suites.items() if levels(row.get('config_lsm_scheme')) == found)
    made_for = sorted(name for name in rows if levels(name) == found)
    land = scheme[3:] if scheme.startswith('sf_') else scheme
    ways = ([f'run it with --physics-suite {" or ".join(fitting)} (land surface '
             f'{" or ".join(made_for)}, {found} levels)'] if fitting else [])
    ways.append(_producer_init_remedy(suite) if _producer_start_suite(suite, scheme, suites) else
                f'rebuild the init for this suite with woof hex init --land-surface {land} ({wanted} levels)')
    raise ValueError(
        f'{path} carries {found} soil levels'
        + (f' (the soil column of {" or ".join(made_for)})' if made_for else '')
        + f', but this forecast runs suite {suite!r}, whose land surface {scheme} integrates {wanted}. '
        "The forecast door does not map one land model's soil column onto another's, so the run would stop "
        'at physics start or read soil at the wrong depths. ' + ways[0][:1].upper() + ', or '.join(ways)[1:])


def _producer_start_suite(suite: str | None, scheme: str, suites: Mapping[str, Any]) -> bool:
    """Whether ``suite`` starts from its own init producer's state on its own land surface ``scheme``."""
    if not suite or (suites.get(suite) or {}).get('config_lsm_scheme') != scheme:
        return False
    from ..physics_default import init_producer
    return init_producer(suite)


def _producer_init_remedy(suite: str) -> str:
    return (f'rebuild the init for this suite with woof hex init --physics-suite {suite} --geog <WPS geography '
            "directory> (the suite's own producer writes its start: soil column, land categories and vertical grid)")


def init_dimension_refusal(arguments: Any, config: Any, text: str | None, suite: str | None) -> None:
    """Refuse a start whose files lack a Registry dimension the suite's producer start carries, by name.

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.0 candidate, 2026-11-30, x1.40962 GFS 2026-11-25 12Z, a 2-rank
    hrrrv5 recording): init_soil_refusal told a four-level start under hrrrv5 to "rebuild the init for this suite
    with woof hex init --land-surface ruc"; that start (hex's own init, nine RUC levels) carries no nlcat or
    nscat, which the RRFS Registry's sfc_input.landusef and sfc_input.soilf (package lsm_ruc_in, invariant
    stream) read.  The forecast took card admission and the 999 MB RRFS table fetch, then stopped in
    pool_v842.RegistryLayout on a bare ``KeyError: 'nscat'``.  Now the route's own layout is built from the
    dimensions of the files the run names (grid, static, init, orographic statistics), before any card or asset,
    and a dimension that an input stream the start files supply (input, invariant) reads and none of them carries
    is refused with the producer's init as the way on.  Only suites whose start comes from their own init producer
    (init-producers.v1.json) on their own land surface are judged: their remedy is known.  Dimensions read only by a
    table stream (the NGW climatology's lat and days) and files that cannot be read are not judged here.
    """

    init = getattr(arguments, 'init', None)
    if init is None or config is None:
        return
    scheme = str(getattr(config, 'selectors', {}).get('land_surface', '') or '').strip()
    if not _producer_start_suite(suite, scheme, load_table().get('mpas_suites', {}).get('suites', {})):
        return
    from .route_table import framework_entry
    from .pool_v842 import MissingInputDimensions, RegistryLayout
    try:
        source = Path(framework_entry(config, 'registry_source')())
    except Exception:
        return
    named = [Path(value) for key in ('grid', 'static', 'init', 'orographic_statistics')
             if (value := getattr(arguments, key, None)) is not None]
    dimensions = {}
    try:
        from ..lbc import _open_lbc
        for path in named:
            dimensions.update({name: len(dim) for name, dim in _open_lbc(path).dimensions.items()})
    except Exception:
        return
    try:
        RegistryLayout(source, config, text or '', dimensions)
    except MissingInputDimensions as gap:
        start_streams = {'input', 'invariant'}
        judged = {d: fields for d, fields in gap.missing.items()
                  if any(start_streams & set(gap.read_by.get(field, ())) for field in fields)}
        if not judged:
            return
        lacking = '; '.join(f"{d} (read by {', '.join(f'{p}.{n}' for p, n in fields)})"
                            for d, fields in sorted(judged.items()))
        files = ', '.join(str(path) for path in named)
        raise ValueError(
            f'this forecast runs suite {suite!r}, whose start files must carry the Registry dimensions {lacking}; '
            f'none of {files} carries them, so the run would stop when its pools are laid out, after the card and '
            f'the physics tables were taken. The start was not made by the suite\'s producer: '
            + _producer_init_remedy(suite)) from None
    except Exception:
        return


def native_route(arguments: Any, *, default_mode: str = 'exact'):
    """Table-selected explicit suite (_native_route), plus --ocean-mode pwp in the OML slot and --smoke's options."""
    if getattr(arguments, 'smoke', None):
        from ..smoke_inputs import bind as bind_smoke
        bind_smoke(arguments)
    config, text = _native_route(arguments, default_mode=default_mode)
    _refuse_replaced_scheme(arguments, config)
    if config is not None and os.environ.get('WOOF_HEX_OCEAN_MODE') == 'coupled':
        named = [item.partition('=')[0].strip().casefold() for item in (getattr(arguments, 'physics', None) or ())]
        path = getattr(arguments, 'physics_namelist', None)
        supplied = parse_fortran_namelist(path.read_text()) if path else {}
        if 'config_oml1d' in named or any('config_oml1d' in {key.casefold() for key in group}
                                          for group in supplied.values()):
            raise ValueError('--ocean-mode coupled runs in the OML1D slot; drop config_oml1d')
        from copy import copy
        with_slot = copy(arguments)
        with_slot.physics = [*(getattr(arguments, 'physics', None) or ()), 'config_oml1d=true']
        config, text = _native_route(with_slot, default_mode=default_mode)
        from .ocean_coupled_v842 import configure as configure_coupled
        return configure_coupled(config), text
    if config is None or os.environ.get('WOOF_HEX_OCEAN_MODE') != 'pwp':
        return config, text
    named = [item.partition('=')[0].strip().casefold() for item in (getattr(arguments, 'physics', None) or ())]
    path = getattr(arguments, 'physics_namelist', None)
    supplied = parse_fortran_namelist(path.read_text()) if path else {}
    if 'config_oml1d' in named or any('config_oml1d' in {key.casefold() for key in group}
                                      for group in supplied.values()):
        # THE BREAKAGE THIS PREVENTS: OML1D and PWP are two mixed-layer oceans for one slot; the run
        # would silently get only one of them.
        raise ValueError('--ocean-mode pwp runs the PWP columns in the OML1D slot; drop config_oml1d '
                         '(the run names two ocean mixed layers)')
    from copy import copy
    with_slot = copy(arguments)
    with_slot.physics = [*(getattr(arguments, 'physics', None) or ()), 'config_oml1d=true']
    config, text = _native_route(with_slot, default_mode=default_mode)
    from .ocean_pwp_v842 import configure
    return configure(config), text


def _refuse_replaced_scheme(arguments: Any, config: Any) -> None:
    """Refuse a ``--physics`` scheme that MPAS replaces with another one.

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.15): MPAS gives the MYNN boundary layers their own surface layer whatever
    the namelist says, so ``--physics config_sfclayer_scheme=sf_monin_obukhov`` on the default suite was accepted and
    ran sf_mynn, and nothing said so.  A namelist that holds the word is still read as MPAS reads it."""
    if config is None:
        return
    slots = load_table().get(getattr(config, 'table_key', 'mpasphys_v842'), {}).get('slots', {})
    schemes = {row.get('selector'): slot for slot, row in slots.items() if row.get('selector')}
    for item in getattr(arguments, 'physics', None) or ():
        key, _, value = str(item).partition('=')
        key, value = key.strip().casefold(), value.strip().strip("\"'")
        runs = config.selectors.get(schemes.get(key))
        if not value or not isinstance(runs, str) or value == 'suite' or value not in slots[schemes[key]].get('schemes', ()):
            continue
        if runs != value:
            layer = schemes[key] == 'surface_layer'
            raise ValueError(f'--physics {key}={value} would not run: MPAS takes {runs} with '
                             + (f"the boundary layer {config.selectors.get('pbl')}" if layer else 'the other choices of this run')
                             + '. Leave it out, or name the ' + ('boundary layer' if layer else 'schemes') + ' it goes with as well')


def suite_route_providers():
    """The suites-table rows that carry MPAS suite routes, as (key, row)."""
    return [(key,row) for key,row in load_table().items()
            if isinstance(row,Mapping) and (row.get('backend')=='mpasphys' or row.get('backend_row')==key)
            and 'suite_routes' in row]


def suite_route_matches(selected, pin_set=None, providers=None):
    """The (key, row) pairs a suite name resolves to: the row of ``pin_set`` when one is named, else the
    suite's default row (``route_default_for``)."""
    providers = suite_route_providers() if providers is None else providers
    return [(key,row) for key,row in providers if selected in row['suite_routes']
            and (row.get('pin_set') == pin_set if pin_set else route_default_for(row, selected))]


def _native_radiation_interval(text: str, seconds: float) -> str:
    requested = Decimal(str(seconds))
    if not requested.is_finite() or requested <= 0:
        raise ValueError('--radiation-seconds must be finite and positive')
    whole, _, fraction = format(requested, 'f').partition('.')
    fraction = fraction.rstrip('0')
    days, rest = divmod(int(whole), 86400)
    prefix = f'{days}_' if days else ''
    suffix = f'.{fraction}' if fraction else ''
    interval = f'{prefix}{rest // 3600:02d}:{rest % 3600 // 60:02d}:{rest % 60:02d}{suffix}'
    missing = {}
    for key in ('config_radtlw_interval', 'config_radtsw_interval'):
        named = namelist_option(text, 'physics', key)
        if named is None:
            missing[key] = interval
        elif interval_seconds(named) != requested:
            raise ValueError(f'--radiation-seconds {seconds:g} and {key} {named!r} name two intervals for one run')
    return set_namelist_options(text, {'physics': missing}) if missing else text


def _radiation_by_spacing(config, text, route_namelist, mode, arguments):
    """The radiation interval of a run that names none, by its mesh's spacing (``mpas_defaults.radiation_seconds_for``).

    A deck row that sets it (``_workflow_meshdep``, NOAA's own meshes) keeps its value.  THE BREAKAGE THIS PREVENTS
    (0.7.14): hrrrv5 on a 1, 2 or 4 km mesh, none within a factor 1.2 of a deck row, refreshed its radiation every
    30 minutes, and so did every other suite."""
    if any(namelist_option(text, 'physics', key) is not None for key in ('config_radtlw_interval', 'config_radtsw_interval')):
        return config, text
    # A plan's check of the flags alone names no mesh (forecast_args_slot_refusal), and the door names a missing file
    # in its own check after this: until then there is no spacing to choose by.
    files = [Path(value) for value in (getattr(arguments, name, None) for name in ('grid', 'static', 'init')) if value]
    if (getattr(arguments, 'mesh', None) is None and not files) or not all(path.is_file() for path in files):
        return config, text
    from .. import mpas_defaults
    from ..forecast_door import mesh_nominal_dx_m
    try:
        spacing = mesh_nominal_dx_m(arguments)
    except (OSError, ValueError, RuntimeError):     # a file this cannot read is refused by the step that needs it
        return config, text
    seconds = mpas_defaults.radiation_seconds_for(spacing,
                                                  mpas_defaults.named_step_seconds(getattr(arguments, 'dt', None)))
    if seconds == mpas_defaults.DEFAULT_RADIATION_SECONDS:
        return config, text
    text = _native_radiation_interval(text, seconds)
    return route_namelist(text, **mode), text


#: --convection's words -> the MPAS spelling (woof.hex.forecast_door._CONVECTION_SPELLING).
_CONVECTION_WORDS = {'off': 'off', 'gf': 'cu_grell_freitas', 'ntiedtke': 'cu_ntiedtke'}


@lru_cache(maxsize=None)
def convection_scheme(word: str) -> str:
    """``--convection``'s word as the MPAS scheme it names: hex's three words, an MPAS name as it is, and the name,
    option id or number WOOF's physics registry gives a cumulus scheme (``kain-fritsch``, ``6``).

    THE BREAKAGE THIS PREVENTS (0.7.14): ``--convection kain-fritsch`` ran WOOF-ArWen's whole set although the MPAS suites
    have Kain-Fritsch, because only its MPAS name was known here."""
    text = str(word).strip().lower()
    if text in _CONVECTION_WORDS or text.startswith('cu_') or text in ('', 'auto', 'suite'):
        return _CONVECTION_WORDS.get(text, text)
    from ..physics_suites import resolve_physics
    try:
        return str(resolve_physics(None, {'config_convection_scheme': text}).selectors['config_convection_scheme'])
    except Exception:  # noqa: BLE001 - a word nothing knows: the route refuses it by the name the run gave
        return text


def _with_convection_request(arguments: Any, overrides: list) -> list:
    """``--physics`` overrides with an explicit ``--convection`` added as ``config_convection_scheme``.

    THE BREAKAGE THIS PREVENTS (deep-scheme cost, 2026-12-01, hex 0.7.0 candidate c5c793a21): on this route
    ``woof hex forecast --physics-suite hrrrv5 --convection ntiedtke`` was accepted and never read: the run's
    receipt said ``config_convection_scheme = 'off'``, no convection call ran in 600 steps, and the hour cost the
    same as plain hrrrv5, while ``--physics config_convection_scheme=cu_ntiedtke`` ran the scheme.  ``auto`` (the
    flag's default) leaves the suite's own choice; two different selections are refused, as the WOOF-ArWen route does.
    """
    explicit = getattr(arguments, 'convection', None)
    if explicit in (None, 'auto'):
        return overrides
    spelled = convection_scheme(explicit)
    given = [item.partition('=')[2].strip().strip("\"'") for item in overrides
             if item.partition('=')[0].strip().casefold() == 'config_convection_scheme']
    if given and given[-1] != spelled:
        raise ValueError(f'--convection {explicit} and --physics config_convection_scheme={given[-1]} name two '
                         'cumulus selections for one run; give one')
    return overrides if given else [*overrides, f'config_convection_scheme={spelled}']


def _native_route(arguments: Any, *, default_mode: str = 'exact'):
    """Table-selected explicit suite; mpas_atmphys_control.F:92-332.

    ``default_mode`` is the mode a resolved MPAS suite route takes when the run names none.  The library
    default is exact (replay and reproduction callers are unchanged); the forecast door passes correct
    (correct mode is the standard; the default is correct).
    """
    path = getattr(arguments, 'physics_namelist', None)
    text = path.read_text() if path else ''
    text, namelist_mode, namelist_skip = split_physics_mode(text)
    named_mode, correct_skip = requested_physics_mode(arguments, namelist_mode, namelist_skip)
    physics_mode = named_mode if named_mode is not None else default_mode
    groups = parse_fortran_namelist(text) if text.strip() else {}
    supplied = getattr(arguments, 'physics_suite', None)
    from .profiles_v842 import resolve_profile, finish_profile
    profile_name = getattr(arguments, 'physics_profile', None)
    profile = resolve_profile(profile_name, physics_mode)
    if profile:
        if supplied not in (None, profile['base_suite']):
            raise ValueError('physics profile and command-line suite differ')
        supplied = profile['base_suite']
    overrides = list(getattr(arguments, 'physics', None) or ())
    overrides = _with_convection_request(arguments, overrides)
    named = [item.partition('=')[0].strip() for item in overrides] + [k for options in groups.values() for k in options]
    if profile:
        explicit = {k for options in groups.values() for k in options}
        overrides = [f'{k}={_literal(v)}' for k,v in profile['options'].items()
                     if k not in explicit] + overrides
    if getattr(arguments, 'physics_backend', None) == 'mpasphys':
        # The public backend selector names the MPAS suite route, rather than a
        # column-provider row. Without a suite, use MPAS's Registry default
        # (bundled core_atmosphere/Registry.xml:2299). Keep an explicit suite.
        supplied = supplied or groups.get('physics', {}).get('config_physics_suite') or 'mesoscale_reference'
    providers = suite_route_providers()
    routes = {alias for _,row in providers for alias in row['suite_routes']}
    selected = supplied or groups.get('physics',{}).get('config_physics_suite')
    pin_set = getattr(arguments, 'physics_pin_set', None)
    matches = suite_route_matches(selected, pin_set, providers)
    if pin_set and not matches:
        raise ValueError(f'physics pin set {pin_set!r} has no route for {selected!r}')
    if len(matches)>1:
        raise ValueError('native physics route is ambiguous in the suites table')
    if matches:
        init_pin_refusal(getattr(arguments, 'init', None), *matches[0], selected)
    provider = import_module(matches[0][1].get('driver_module',
                'woof.hex.mpasphys.driver_v842')) if matches else None
    # --physics-default-backend replaces the route's table default (hex-cuda on the v8.4.2 suites) for every
    # slot that names no backend of its own; native-cpu there is the native referee.
    default_backend = getattr(arguments, 'physics_default_backend', None)
    resolver_arguments = matches[0][1].get('resolver_arguments', {}) if matches else {}
    route_namelist = (partial(provider.route_namelist, default_backend=default_backend, **resolver_arguments)
                      if provider is not None else lambda text, **_: None)
    if supplied in routes and provider is not None:
        # An explicit provider alias may select an unchanged native namelist.
        # Compare table-resolved suite identities before retaining its bytes.
        # It takes the route's table default like the namelist route (it took the library's native-cpu
        # default before, so --physics-suite NAME ran every slot on the CPU).
        route_namelist = partial(provider.resolve_namelist,
                                 default_backend=default_backend or matches[0][1]['default_backend'],
                                 **resolver_arguments)
        existing = groups.get('physics', {}).get('config_physics_suite')
        def native_suite(name):
            resolved=provider.resolve_namelist(f'&physics\nconfig_physics_suite={name!r}\n/\n', **resolver_arguments)
            return getattr(resolved,'native_suite',resolved.suite)
        if existing and native_suite(existing) != native_suite(supplied):
            raise ValueError('command-line and namelist physics suites differ')
        if existing is None:
            text += f'\n&physics\nconfig_physics_suite={supplied!r}\n/\n'
    mode = dict(physics_mode=physics_mode, correct_skip=correct_skip)
    config = route_namelist(text, **mode) if text.strip() else None
    # A run with no MPAS suite route goes to the ArWen door, which reads the same --physics-mode and
    # --physics-correct-skip (woof.hex.correct_mode): its corrections are the engine's (WB4, WB5),
    # and one the engine cannot apply is a named gap in that run's receipt, never a refusal.  Only a mode
    # written in the namelist's &nhyd_model is refused there, because the ArWen door never reads it.
    if config is None and namelist_mode not in (None, 'exact'):
        raise ValueError('config_physics_mode in the namelist applies to an explicit MPAS suite route '
                         '(--physics-suite or config_physics_suite); this run has none.  Name the mode with '
                         '--physics-mode, which the WOOF-ArWen route reads')
    if config is None and namelist_skip:
        raise ValueError('config_physics_correct_skip in the namelist applies to an explicit MPAS suite '
                         'route; this run has none.  Name the skips with --physics-correct-skip')
    if config is None and default_backend is not None:
        # THE BREAKAGE THIS PREVENTS: a run naming the MPAS slot backend (the native referee, say) with no
        # MPAS suite route would run ArWen's physics while its author believes it ran MPAS's.
        raise ValueError('--physics-default-backend applies to an explicit MPAS suite route (--physics-suite '
                         'or config_physics_suite); this run has none')
    from . import mmm_version as _mmm
    mmm_explicit = {}
    from . import gwdo_version as _gwdo
    gwdo_explicit = {}
    from .rrfs import closures as _closures
    closures_explicit = {}
    from .rrfs import mynn_math as _mynn_math
    mynn_math_explicit = {}
    from .rrfs import tempo_math as _tempo_math
    tempo_math_explicit = {}
    from .rrfs import trials as _trials
    trials_explicit = {}
    if config is not None and overrides:
        # Reconstruct one native physics group so parse_fortran_namelist never
        # discards a repeated group. WOOF-only selectors have no Registry row.
        groups = {name:dict(options) for name,options in parse_fortran_namelist(text).items()}
        tc_surface = {}
        for override in overrides:
            key, separator, value = override.partition('=')
            if not separator:
                raise ValueError(f'physics override requires KEY=VALUE: {override}')
            spec = matches[0][1]
            backend_options = {row['backend_selector'] for row in spec['slots'].values()}
            backend_options.update(row['backend_selector'] for row in spec.get('services', {}).values())
            if spec.get('mynn_versions'):
                backend_options.add(spec['mynn_versions']['selector'])
            option = key.strip().casefold()
            if option in ('tc_flux_curve', 'tc_spray'):
                tc_surface[option] = value.strip().strip("\"'")
                continue
            if option in _mmm.KEYS:
                # Engine extension (mmm_version.py): selects the MMM-physics generation, never a Registry key.
                mmm_explicit[option] = value.strip()
                continue
            if option in _mynn_math.KEYS:
                mynn_math_explicit[option] = value.strip()
                continue
            if option in _tempo_math.KEYS:
                tempo_math_explicit[option] = value.strip()
                continue
            if option in _trials.KEYS:
                trials_explicit[option] = value.strip()
                continue
            if option in _closures.KEYS:
                # Engine extension (rrfs/closures): the learned and symbolic surface and boundary-layer closures,
                # each its own key, never a Registry option.
                closures_explicit[option] = value.strip()
                continue
            if option in _gwdo.KEYS:
                # Engine extension (gwdo_version.py): the drag generation and the PR #1409 knobs, which enter the
                # Registry only when the run selects bl_kim_gwdo (kim_gwdo_2026.prepare_registry).
                gwdo_explicit[option] = value.strip()
                continue
            registry_groups = spec.get('registry_groups',{})
            owners = [name for name,keys in registry_groups.items() if option in keys]
            group = (spec['backend_namelist_group'] if option in backend_options
                     else owners[0] if owners else 'physics')
            value = override_literal(key.strip(), value.strip(), spec)
            parsed = parse_fortran_namelist(f'&{group}\n{key}={value}\n/')[group]
            groups.setdefault(group, {}).update(parsed)
        text = '\n'.join('&'+name+'\n'+'\n'.join(f'{k}={_literal(v)}' for k,v in values.items())+'\n/'
                         for name,values in groups.items())
        config = route_namelist(text, **mode)
    radiation_seconds = getattr(arguments, 'radiation_seconds', None)
    if config is not None and radiation_seconds is not None:
        text = _native_radiation_interval(text, radiation_seconds)
        config = route_namelist(text, **mode)
    if config is not None and matches and path is None:
        # Only a run that brings no namelist of its own: a native namelist keeps pristine Registry defaults.
        config, text = _workflow_namelist(config, text, matches[0][1], route_namelist, mode, arguments)
        if radiation_seconds is None and getattr(config, 'mode', None) == 'correct' and arguments is not None:
            config, text = _radiation_by_spacing(config, text, route_namelist, mode, arguments)
        overridden = {str(item).partition('=')[0].strip().casefold() for item in overrides}
        if physics_mode != 'exact' and 'config_convection_scheme' not in overridden:
            config, text = _coarse_cell_convection(config, text, matches[0][1], route_namelist, mode, arguments)
    if profile:
        config = finish_profile(profile_name, profile, config, getattr(arguments, 'init', None), named)
    if config is not None and overrides and tc_surface:
        from .tc_surface import configure
        config = configure(config, tc_surface)
    if config is not None:
        config = _mmm.configure(config, mmm_explicit)
        config = _gwdo.configure(config, gwdo_explicit, text)
        init_soil_refusal(getattr(arguments, 'init', None), config, selected or getattr(config, 'suite', None))
        init_dimension_refusal(arguments, config, text, selected or getattr(config, 'suite', None))
    # The closures (off unless a --physics key or a WOOF_HEX_* word names one; refused by name otherwise).
    config = _closures.configure(config, closures_explicit)
    config = _mynn_math.configure(config, mynn_math_explicit)
    config = _tempo_math.configure(config, tempo_math_explicit)
    config = _trials.configure(config, trials_explicit)
    if config is not None and path is not None:
        # The user's own namelist, before a mesh or a download; the pools check it again when they are laid out.
        from .option_words import check_namelist_names
        from .pool_v842 import suite_registry
        from .route_table import framework_entry
        check_namelist_names(suite_registry(Path(framework_entry(config, 'registry_source')()), config),
                             parse_fortran_namelist(text))
    return config, text


def _workflow_namelist(config, text, row, route_namelist, mode, arguments=None):
    """The operational workflow's namelist pairings a suite row declares (``workflow_namelist``).

    hrrrv5 (MODEL-AUDIT D13): a rule writes NOAA's deck (rrfs-workflow parm/hrrrv5/namelist.atmosphere: the CAM
    filter on 8 levels, Rayleigh u damping, w damping from 16 km, mynn_ess=0, mixnumcon=0, tempo_ml_for_bl_nc,
    gvf_update off), and ``workflow_meshdep`` the deck's per-mesh step, acoustic sub-steps and radiation interval
    (config.meshdep), so a plain ``--physics-suite hrrrv5`` run and every recorder run NOAA's configuration.

    A rule sets an option the run's own namelist leaves unset when the resolved selection matches, the way the
    operational workflow writes its namelist (RRFS: rrfs-workflow 08eee4ce parm/hrrrv5/namelist.atmosphere:58-59
    and scripts/exrrfs_fcst.sh:52-53 pair config_lsm_scheme='sf_ruc' with num_soil_layers=9).  THE BREAKAGE THIS
    PREVENTS: ``--physics-suite hrrrv5`` resolved the fork Registry's num_soil_layers=4 under RUC, whose nine
    soil nodes (and the nine-level RRFS init) then disagree with nSoilLevels at hydration.  An option the run
    names (``--physics KEY=VALUE``) is never changed, and a run that brings its own namelist is not touched.
    """
    rules = row.get('workflow_namelist') or ()
    meshdep = _workflow_meshdep(config, row, arguments)
    if not rules and not meshdep:
        return config, text
    groups = {name: dict(values) for name, values in parse_fortran_namelist(text).items()}
    changed = False
    #: What the deck wrote, as (group, option): a flag the user types decides over it (forecast_door._workflow_set).
    written: set[tuple[str, str]] = set()
    for group, values in meshdep.items():
        present = {k.casefold() for k in groups.get(group, {})}
        for key, value in values.items():
            if key.casefold() not in present:
                groups.setdefault(group, {})[key] = value
                written.add((group.casefold(), key.casefold()))
                changed = True
    for rule in rules:
        if not all(str(config.options.get(key, '')).strip() == str(value)
                   for key, value in rule['when'].items()):
            continue
        for group, values in rule['set'].items():
            present = {k.casefold() for k in groups.get(group, {})}
            for key, value in values.items():
                if key.casefold() not in present:
                    groups.setdefault(group, {})[key] = value
                    written.add((group.casefold(), key.casefold()))
                    changed = True
    if arguments is not None:
        arguments._workflow_options = frozenset(written)
    if not changed:
        return config, text
    text = '\n'.join('&'+name+'\n'+'\n'.join(f'{k}={_literal(v)}' for k,v in values.items())+'\n/'
                     for name,values in groups.items())
    return route_namelist(text, **mode), text


def globe_coarsest_dx_m(arguments) -> float | None:
    """The widest cell of a global mesh, in metres (the spacing of a hexagon of its area), from the first of the run's
    init, grid and static files that is here; None for a limited-area mesh or without a file."""
    import numpy as np
    from woof.netcdf_bridge import open_dataset

    for option in ('init', 'grid', 'static'):
        value = getattr(arguments, option, None)
        if value is None or not Path(value).is_file():
            continue
        dataset = open_dataset(Path(value))
        names = dataset.variables
        if 'bdyMaskCell' in names and int(np.max(np.asarray(names['bdyMaskCell'][:]))) > 0:
            return None
        if 'areaCell' not in names:
            continue
        area = np.asarray(names['areaCell'][:], dtype=np.float64)
        # A generated grid is on the unit sphere; a globe's cells always add up to the whole one.
        area *= 4.0 * np.pi * 6371229.0 ** 2 / float(area.sum())
        return float(np.sqrt(2.0 * float(area.max()) / np.sqrt(3.0)))
    return None


def _coarse_cell_convection(config, text, row, route_namelist, mode, arguments):
    """The convection scheme a suite without one takes in the coarse cells of a globe (the row's
    ``coarse_cell_convection``), and the spacing under which it stays out."""
    rule = row.get('coarse_cell_convection')
    if (not rule or arguments is None or config.selectors.get("convection", "off") != "off"
            or not all(str(config.options.get(key, '')).strip() == str(value) for key, value in rule['when'].items())):
        return config, text
    coarsest = globe_coarsest_dx_m(arguments)
    if coarsest is None or coarsest <= float(rule['coarsest_dx_over_m']):
        return config, text
    text = set_namelist_options(text, {'physics': dict(rule['physics'])})
    config = route_namelist(text, **mode)
    print(f"woof hex: {config.options.get('config_physics_suite')} has no convection scheme, and this globe's cells reach "
          f"{coarsest / 1000.0:.0f} km: scale-aware Grell-Freitas runs in the cells over "
          f"{float(rule['coarsest_dx_over_m']) / 1000.0:g} km (--physics config_convection_scheme=off leaves it out)",
          file=sys.stderr, flush=True)
    return replace(config, options=dict(config.options, **rule['extensions'])), text


def _workflow_meshdep(config, row, arguments) -> dict[str, dict[str, Any]]:
    """The deck's per-mesh options (``workflow_meshdep``) for the run's mesh: the row nearest its nominal spacing.

    Each option is left out when the run decides it itself: ``--dt`` (any value but auto) keeps config_dt,
    ``--acoustic-substeps`` keeps config_number_of_sub_steps.  The spacing is the registered --mesh row's, else the
    one the --init / --grid / --static file records; a run with neither takes nothing here, and neither does a mesh
    whose spacing is not within ``within_factor`` of a row's, but for the sound sub-steps of a mesh finer than
    ``substeps_between_rows`` says.
    A row's ``physics`` options (NOAA's 12 km cumulus) go into &physics the same way.

    THE BREAKAGE THIS PREVENTS (fwdmatch, 15 Nov 2026): a run with no --mesh took nothing even when its init file
    names the mesh, so ``forecast --init <12 km cut init> --physics-suite hrrrv5`` ran the door's own 72 s step, not
    NOAA's 60 s / 2 sub-steps, and differed from native 44c0849 on NOAA's deck in 37,592,358 words over the hour.
    """
    spec = row.get('workflow_meshdep') if isinstance(row, Mapping) else None
    if not spec or arguments is None:
        return {}
    if not all(str(config.options.get(key, '')).strip() == str(value) for key, value in spec['when'].items()):
        return {}
    import math
    from ..forecast_door import mesh_nominal_dx_m
    dx = mesh_nominal_dx_m(arguments)
    if dx is None or not dx > 0:
        return {}
    pick = min(spec['meshes'], key=lambda m: abs(math.log(float(dx) / float(m['nominal_dx_m']))))
    within = float(pick.get('within_factor', spec.get('within_factor', 1.2)))
    if abs(math.log(float(dx) / float(pick['nominal_dx_m']))) > math.log(within):
        # THE BREAKAGE THIS PREVENTS: NOAA's 1.25 km step (12 s) on an 800 m mesh is three times the door's stable step,
        # and its 12 km step (60 s) on a 120 km globe ten times too many steps. Only NOAA's own meshes take the row.
        between = spec.get('substeps_between_rows') or {}
        fine = (float(dx) < float(between.get('finer_than_m', 0.0))
                and getattr(arguments, 'acoustic_substeps', None) is None)
        print(f"woof hex: NOAA hrrrv5 deck: no config.meshdep row within a factor {within:g} of this mesh's "
              f"{dx:g} m nominal spacing (nearest {pick['mesh']}); the door's own step stays"
              + (f" with {int(between['substeps'])} sound sub-steps" if fine else "") + ", and "
              "the radiation interval is the one for this spacing", file=sys.stderr, flush=True)
        return {'nhyd_model': {'config_number_of_sub_steps': int(between['substeps'])}} if fine else {}
    out: dict[str, dict[str, Any]] = {'physics': {}}
    if getattr(arguments, 'radiation_seconds', None) is None:
        radt = f"00:{int(pick['radt_minutes']):02d}:00"
        out['physics'].update(config_radtlw_interval=radt, config_radtsw_interval=radt)
    # NOAA's per-mesh namelist additions (exrrfs_fcst.sh:62-67: cu_ntiedtke and config_gfl_sub3d=1 on its 12 km meshes).
    # An option the run names is kept: the caller only fills options its namelist leaves unset.
    out['physics'].update(dict(pick.get('physics') or {}))
    nhyd: dict[str, Any] = {}
    requested = getattr(arguments, 'dt', None)
    if requested is None or str(requested).strip().lower() in ('', 'auto'):
        nhyd['config_dt'] = float(pick['dt'])
    if getattr(arguments, 'acoustic_substeps', None) is None:
        nhyd['config_number_of_sub_steps'] = int(pick['substeps'])
    if nhyd:
        out['nhyd_model'] = nhyd
    print(f"woof hex: NOAA hrrrv5 deck for this mesh ({dx:g} m nominal): rrfs-workflow config.meshdep "
          f"{pick['mesh']} row " + ", ".join(f"{k}={v}" for g in out.values() for k, v in g.items()),
          file=sys.stderr, flush=True)
    return out


def _registry_option_kinds() -> dict[str, str]:
    """``config_* -> Registry type`` for every nml_option of the bundled MPAS-A Registry (casefolded keys)."""
    global _OPTION_KINDS
    if _OPTION_KINDS is None:
        from .pool_v842 import registry_text
        root = Path(__file__).resolve().parents[1] / 'data' / 'mpasphys-framework'
        kinds: dict[str, str] = {}
        try:
            tree = ET.fromstring(registry_text(root / 'src/core_atmosphere/Registry.xml'))
            for option in tree.findall('.//nml_option'):
                if option.get('name') and option.get('type'):
                    kinds[option.get('name').casefold()] = option.get('type')
        except (OSError, ET.ParseError):
            kinds = {}
        _OPTION_KINDS = kinds
    return _OPTION_KINDS


_OPTION_KINDS: dict[str, str] | None = None


def override_literal(key: str, value: str, spec: Mapping[str, Any] | None = None) -> str:
    """One ``--physics KEY=VALUE`` value as a namelist literal, the way the WOOF-ArWen route reads it.

    The WOOF-ArWen route's ``physics_suites.parse_override`` takes ``KEY=VALUE`` with the value quoted or bare
    (``config_microp_scheme=mp_thompson``); this route used to paste the bare text into a namelist record,
    where an unquoted character value is not a scalar, so every bare spelling was refused
    (HEX-PHYSICS-PARITY run group 2 #6: the packaged moving-ensemble roster, Thompson members included).
    A value already quoted, or one that reads as a logical, integer or real, is kept as given; a bare word
    is quoted when the option is a character option in the Registry, a backend selector, or not a Registry
    option at all (WOOF-only selectors).  A bare word for a logical/integer/real option stays bare, so the
    namelist parser still refuses it by name.
    """
    text = value.strip()
    if not text or text[0] in '\'"':
        return text
    try:
        parse_fortran_namelist(f'&probe\n{key}={text}\n/')
        return text
    except Exception:
        pass
    option = key.strip().casefold()
    kind = _registry_option_kinds().get(option)
    defaults = (spec or {}).get('registry_defaults', {}) if isinstance(spec, Mapping) else {}
    for name, row in defaults.items():
        if name.casefold() == option and isinstance(row, Mapping):
            kind = row.get('type', kind)
    backend = option.endswith('_backend')
    if kind in (None, 'character') or backend:
        return repr(text)
    return text


def bind_door_iau(arguments: Any, text: str) -> str:
    """The door's IAU flags on the explicit suite route, as MPAS's own inputs.

    ``--iau-increment FILE`` (or ``--iau-analysis`` with the run's --init as the background, or an analysis
    bundle with --iau on) and ``--iau-window-seconds`` become the namelist's &iau group
    (config_IAU_option='on', config_IAU_window_length_s) and the iau stream's input file, so the run reads
    and applies the increment exactly as an MPAS namelist that asks for IAU does (runtime_v842.SuiteIau).
    Returns the namelist text with that &iau group.
    """
    window = float(arguments.iau_window_seconds)
    if not window > 0:
        raise ValueError('--iau-window-seconds must be positive; a zero window is direct insertion')
    if getattr(arguments, 'iau_route', None) == 'hex':
        # Breakage: woof.hex.iau_forcing's coupled increment is an ArWen-route executor hook; on this route the
        # flag would be accepted and never used.
        raise ValueError("--iau-route hex adds a coupled increment on the WOOF-ArWen route's executors; the explicit "
                         "MPAS suite route applies MPAS's own IAU (atm_add_tend_anal_incr).  Drop --iau-route or "
                         "name native")
    groups = {name: dict(values) for name, values in parse_fortran_namelist(text).items()} if text.strip() else {}
    existing = {key.casefold(): value for key, value in groups.get('iau', {}).items()}
    if str(existing.get('config_iau_option', 'off')).strip().lower() != 'off':
        raise ValueError("the namelist's &iau and --iau-window-seconds both name an IAU window; give it once")
    increment = getattr(arguments, 'iau_increment', None)
    if increment is None:
        analysis = getattr(arguments, 'iau_analysis', None)
        if analysis is None:
            raise ValueError('--iau-window-seconds needs --iau-increment, or --iau-analysis to form one')
        if not Path(analysis).expanduser().is_file():
            raise ValueError(f'--iau-analysis {analysis} is not a file')
        from ..analysis_bundle import write_increment
        work = Path(str(Path(arguments.out).expanduser().resolve()) + '.iau-work')
        work.mkdir(parents=True, exist_ok=False)
        increment = work / 'iau-increment.nc'
        write_increment(Path(analysis).expanduser().resolve(), Path(arguments.init).expanduser().resolve(), increment)
    if not Path(increment).expanduser().is_file():
        raise ValueError(f'--iau-increment {increment} is not a file')
    bindings = list(getattr(arguments, 'stream_input', None) or ())
    if any(str(binding).partition('=')[0] == 'iau' for binding in bindings):
        raise ValueError('--stream-input iau= and the IAU flags both name the increment file; give it once')
    arguments.stream_input = [*bindings, f'iau={Path(increment).expanduser().resolve()}']
    groups['iau'] = {'config_IAU_option': 'on', 'config_IAU_window_length_s': window}
    return '\n'.join('&'+name+'\n'+'\n'.join(f'{k}={_literal(v)}' for k,v in values.items())+'\n/'
                     for name,values in groups.items())


def _literal(value: Any) -> str:
    """Namelist values preserve Registry kinds; mpas_atmphys_control.F:92-332."""
    if isinstance(value, bool):
        return '.true.' if value else '.false.'
    return repr(value)


def set_namelist_options(text: str, options: Mapping[str, Mapping[str, Any]]) -> str:
    """Set namelist options, keeping every other record (rebuilt as native_route rebuilds overrides)."""
    groups = {name: dict(values) for name, values in parse_fortran_namelist(text).items()} if text.strip() else {}
    for group, values in options.items():
        target = groups.setdefault(group, {})
        for key, value in values.items():
            for existing in [k for k in target if k.casefold() == key.casefold()]:
                del target[existing]
            target[key] = value
    return '\n'.join('&'+name+'\n'+'\n'.join(f'{k}={_literal(v)}' for k,v in values.items())+'\n/'
                     for name,values in groups.items())+'\n'


def namelist_option(text: str, group: str, key: str):
    """One namelist option (case-insensitive), or None."""
    if not text.strip():
        return None
    values = {k.casefold(): v for k, v in dict(parse_fortran_namelist(text).get(group, {})).items()}
    return values.get(key.casefold())


def apply_start_time(text: str, start_time: str | None) -> str:
    """``--start-time`` on the MPAS route names the run's config_start_time.

    THE BREAKAGE THIS PREVENTS: the MPAS route read its start only from the namelist, so a run (or a moving
    case's ``physics_args``) naming a suite without a namelist start ran silently from the Registry default,
    2014-09-10_00:00:00: wrong sun, wrong ozone month, wrong output times.  A namelist naming a different
    start than ``--start-time`` is refused.  A run without ``--start-time`` is unchanged.
    """
    if not start_time:
        return text
    named = namelist_option(text, 'nhyd_model', 'config_start_time')
    if named is not None:
        if str(named).strip() != start_time:
            raise ValueError(f'--start-time {start_time} and the namelist config_start_time {named} name two '
                             'starts for one run')
        return text
    return set_namelist_options(text, {'nhyd_model': {'config_start_time': start_time}})


def bind_init_start(text: str, init: Any) -> str:
    """The run's config_start_time from the init's own ``xtime`` when nothing else names one.

    THE BREAKAGE THIS PREVENTS: a suite run with no namelist start and no ``--start-time``
    (``woof hex forecast --physics-suite convection_permitting`` from an install) ran from MPAS's Registry
    default start, 2010-10-23_00:00:00: output named ``output.2010-10-23_00.00.00.nc``, the sun and the ozone
    and aerosol months of that date (seen 2026-10-16, hexmx proof, x1.2562 2023-03-31 12Z init).  The init is
    the authority for the run's start, as the door's help says; a namelist start or ``--start-time`` still
    decides, and a restart run (config_do_restart) keeps MPAS's own restart timestamp rule.
    """
    if namelist_option(text, 'nhyd_model', 'config_start_time') is not None:
        return text
    restart = namelist_option(text, 'restart', 'config_do_restart')
    if restart is True or str(restart).strip().lower() in ('.true.', 'true', 't'):
        return text
    if init is None:
        return text
    from ..lbc import _open_lbc, _read_xtime
    path = Path(init)
    try:
        valid = _read_xtime(_open_lbc(path), path)
    except Exception as error:
        raise ValueError(f'the init {path} carries no readable xtime, so the run has no start time; name '
                         f'--start-time or a namelist config_start_time ({error})') from error
    start = valid.strftime('%Y-%m-%d_%H:%M:%S')
    import sys
    print(f'woof hex: MPAS suite start {start} (the init\'s xtime)', file=sys.stderr, flush=True)
    return set_namelist_options(text, {'nhyd_model': {'config_start_time': start}})


def bind_limited_area(arguments: Any, text: str) -> str:
    """``--lbc-dir`` on the MPAS suite route is MPAS's own limited-area run: ``config_apply_lbcs = .true.``.

    THE BREAKAGE THIS FIXES: the suite route never read ``--lbc-dir``.  A region, point, country, swath or cycle fine
    forecast with ``--physics-suite convection_permitting`` reached the route's global dycore build with a culled mesh
    and stopped in its terrain coupling ("cells_on_edge contains a missing or out-of-range cell", 2026-10-24 run group
    1 #3, after 13 min of prep), so no limited-area run could take MPAS physics.  With the flag, the pools decode the
    limited_area package and runtime_v842 opens the regional dycore (the WOOF-ArWen route's boundary driver, which already
    carries the MPAS-A v8.4.1 specified and relaxation zones) under the same physics glue.

    Combinations whose state the regional dycore does not carry yet are refused by name below.  A namelist that says
    ``config_apply_lbcs = .false.`` beside ``--lbc-dir`` names two different runs and is refused.
    """
    lbc_dir = getattr(arguments, 'lbc_dir', None)
    if lbc_dir is None:
        named = namelist_option(text, 'limited_area', 'config_apply_lbcs')
        if named is True or str(named).strip().lower() in ('.true.', 'true', 't'):
            # THE BREAKAGE THIS PREVENTS: a namelist limited-area run with no boundary series would run its relaxation
            # zone against nothing.
            raise ValueError('the namelist sets config_apply_lbcs = .true. but the run names no --lbc-dir: a limited-'
                             'area MPAS suite run needs its lateral-boundary series')
        return text
    directory = Path(lbc_dir).expanduser()
    if not directory.is_dir():
        raise ValueError(f'--lbc-dir {directory} is not a directory')
    named = namelist_option(text, 'limited_area', 'config_apply_lbcs')
    if named is not None and not (named is True or str(named).strip().lower() in ('.true.', 'true', 't')):
        raise ValueError('--lbc-dir names a limited-area run and the namelist sets config_apply_lbcs = .false.; '
                         'give one')
    gaps = []
    # More than one card (--samehost-devices) is admitted: each rank builds its regional dycore on its own cut of the
    # region (the partition layout rides the local mesh; PartitionLbcPoolV841 slices the boundary series to it), and
    # the scalar halo round native issues before atm_bdy_adjust_scalars wraps the rank's boundary adjust
    # (samehost_v842.SameHostRankExecution.bind_dycore), as the ArWen route's regional ranks do.  IAU is admitted
    # on one card: its increment is held on the padded extent and the stage-density wrapper is carried onto the
    # regional dycore (the RRFS fork's regional constructor takes it too);
    # a same-host rank's regional dycore does not take that wrapper yet.
    # The JEDI hand-off is admitted: the background is the native pools on the solve cells
    # (cycling_v842.background_fields strips the garbage element), the analysis is recoupled on the culled mesh
    # (allow_regional_sentinels) and the regional dycore opens on it at the analysis time, so its boundary series,
    # relaxation zone and boundary tendencies are the straight run's (state_at is a function of the clock and the
    # two bracketing lbc files only).  THE BREAKAGE THE OLD REFUSAL NAMED ("carries the global extent only") was the
    # checkpoint carrier holding the padded regional state; the carrier now holds the solve extent.
    # IAU is the door's flags or the namelist's own &iau group (a flag run and a namelist run execute the same code,
    # forecast_door's bind_door_iau).  THE BREAKAGE THIS PREVENTS: reading only the flags admitted a namelist IAU run
    # on several cards here, and every rank then refused it in runtime_v842 after the whole multi-minute launch.
    named_iau = str(namelist_option(text, 'iau', 'config_IAU_option') or 'off').strip().strip('\'"').lower()
    iau = (getattr(arguments, 'iau_window_seconds', None) is not None or getattr(arguments, 'iau_increment', None)
           or named_iau != 'off')
    if iau and getattr(arguments, 'samehost_devices', None):
        gaps.append("IAU on more than one card (the regional IAU wrapper runs on one card; a same-host "
                    "rank's regional dycore does not carry it yet)")
    # Retired 2026-10-29 (feat/stochastic-physics): stochastic physics on a limited-area mesh.  The pattern is
    # synthesised on the fly at the region's own cells and vertices (no global basis), boundary edges carry no
    # SKEB curl, and the lateral-boundary zone (bdyMaskCell > 0) takes no forcing (woof.hex.stochastic).
    # 0.7.3: chemistry on a limited-area mesh runs; its tracer rows take zero (clean-air) inflow at the lateral
    # boundary (chem_transport.mark_zero_inflow).  It was refused.
    if gaps:
        raise ValueError('a limited-area MPAS suite run (--lbc-dir) cannot take ' + '; '.join(gaps) +
                         ' yet.  Drop that option, or run the region on the default ArWen physics')
    return set_namelist_options(text, {'limited_area': {'config_apply_lbcs': True}})


def _mpas_interval(seconds: float) -> str:
    """Seconds as an MPAS interval, D_HH:MM:SS."""
    whole = int(round(seconds))
    if whole <= 0 or abs(seconds - whole) > 1e-6:
        raise ValueError(f'an MPAS stream interval must be a whole positive number of seconds, not {seconds}')
    days, rest = divmod(whole, 86400)
    return f'{days}_{rest // 3600:02d}:{rest % 3600 // 60:02d}:{rest % 60:02d}'


_HEADER_KEYS = ('type', 'filename_template', 'filename_interval', 'reference_time', 'record_interval',
                'clobber_mode', 'precision', 'io_type', 'packages', 'input_interval', 'output_interval')


def _in_defaults(element: Any) -> int:
    """streams_gen's is_structure_writable for the build's one key, in_defaults=true: 1, 0, or -1 (absent)."""
    value = element.get('in_defaults')
    if value is None:
        return -1
    return 1 if 'true' in value.split(';') else 0


def write_default_streams(layout: Any, path: Path, *, history_minutes: float | None = None,
                          checkpoint_hours: Any = None, surface_interval: str | None = None,
                          omit: Mapping[str, Any] | None = None, bound_inputs=(), add_output=(),
                          native_state_publication: bool = False, unformed=()) -> Path:
    """MPAS's own default streams.atmosphere and stream_list.atmosphere.* files, from the Registry this run decoded.

    THE BREAKAGE THIS PREVENTS: the MPAS suite route refused every run that named no streams.atmosphere
    ("requires the actual streams.atmosphere (--streams)") and every run whose streams file named
    stream_list.atmosphere.{output,diagnostics,surface,diag_ugwp} files the install did not ship, so
    ``woof hex forecast --physics-suite convection_permitting`` and ``woof hex global`` with an MPAS suite
    could not run from an install at all: only hand-made decks carrying a native run directory's files could
    (seen 2026-10-16, image proofs).  MPAS's build writes both from the preprocessed Registry
    (src/core_atmosphere/Makefile:38, ``streams_gen Registry_processed.xml streams.atmosphere
    stream_list.atmosphere. listed in_defaults=true``; src/tools/input_gen/streams_gen.c); this does the same,
    in the same order: every stream ``in_defaults`` admits, a separate_file stream naming its
    ``stream_list.atmosphere.<name>`` (var_arrays then vars, one per line) written beside the streams file,
    a single_file stream carrying its members inline.  The run's own choices are then applied: output and
    diagnostics every ``history_minutes`` (default: the Registry's own intervals), each time to its own file;
    restart only at ``checkpoint_hours`` (a single interval), else never; the surface stream at
    ``surface_interval`` when the run updates SST from a bound series (:func:`surface_series_interval`).  A run
    that names its streams file is unchanged.

    ``omit`` is the route row's ``default_streams_omit`` (``{stream: {"fields": [...], "source": ...}}``): fields a
    fork Registry lists in a default stream that the route computes no word for and the operational deck does not
    write.  THE BREAKAGE IT PREVENTS (hrrrv5 hex region, 2026-10-29): the RRFS fork's Registry lists the PV
    diagnostics (ertel_pv ... iLev_DT) in its default output stream, the RRFS route ports no mpas_pv_diagnostics, so
    every suite-named hrrrv5 run with no deck refused at its first write ("MPAS output fields lack computed
    authority"), while RRFS's own deck writes none of them.  A run that names its streams file is still held to
    every field it lists.

    ``unformed`` names fields no part of this run computes (woof.hex.mpasphys.unformed_fields): left out of every default
    forecast stream, where they were written as zeros (lifted condensation level, ocean mixed layer, visibility).

    A member whose Registry dimensions include one of length zero in this run is left out of every default stream:
    no NetCDF file holds a zero-length dimension other than the unlimited one.  THE BREAKAGE IT PREVENTS (same run):
    the fork's chemistry Registry adds ddvel, drydep_flux and wetdep_resolved (nChem x nCells, no package) to the
    default output stream, nChem is num_chem = 0 without smoke, and the first write refused ("dimension 'nChem' has
    length 0").
    """
    root = ET.Element('streams')
    bound = set(bound_inputs)
    # ``add_output`` (--history-field): Registry fields a run asks to have in its default output stream as well.
    # THE BREAKAGE IT PREVENTS (hex 0.4.15 fit16-rows, verification host, 2026-11-07): MPAS-A's default output list carries
    # no downward surface shortwave (swdnb), so a 7-day 60 km S2S run on the MPAS-physics route finished its
    # forecast and its energy products stopped with 'missing field ["swdown", "swdnb", "SWDOWN"]'.
    known = {f['name'] for f in layout.fields}
    unknown = sorted(set(add_output) - known)
    if unknown:
        raise ValueError(f'--history-field {unknown}: not a field of the Registry this run decoded')
    dropped = {name: set((spec or {}).get('fields') or ()) for name, spec in (omit or {}).items()}
    sizes = getattr(layout, 'dimensions', None) or {}
    empty = {f['name'] for f in layout.fields if any(sizes.get(d) == 0 for d in f.get('dimensions') or ())}
    history = _mpas_interval(float(history_minutes) * 60.0) if history_minutes else None
    restart = 'none'
    if checkpoint_hours:
        values = [v for v in str(checkpoint_hours).split(',') if v.strip()]
        if len(values) == 1:
            restart = _mpas_interval(float(values[0]) * 3600.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    for declared in layout.root.findall('./streams/stream'):
        name = declared.get('name')
        immutable = declared.get('immutable') == 'true'
        bound_input = name in bound and 'input' in declared.get('type', '').split(';')
        writable = _in_defaults(declared) != 0 or bound_input
        if immutable:
            if not writable:
                continue
            members = []
        else:
            members = [m for tag in ('stream', 'var_struct', 'var_array', 'var') for m in declared.findall(tag)
                       if (_in_defaults(m) == 1 or (_in_defaults(m) == -1 and writable))
                       and m.get('name') not in dropped.get(name, ()) and m.get('name') not in empty
                       and not (m.get('name') in unformed and declared.get('type', '').strip() == 'output')]
            if not writable and not members:
                continue
        element = ET.SubElement(root, 'immutable_stream' if immutable else 'stream', {'name': name})
        for key in _HEADER_KEYS:
            if declared.get(key) is not None:
                element.set(key, declared.get(key))
        types = declared.get('type', '').split(';')
        if bound_input and element.get('input_interval', 'none') == 'none':
            element.set('input_interval', 'initial_only')
        if name in ('output', 'diagnostics') and history:
            element.set('output_interval', history)
        if name == 'restart':
            element.set('output_interval', restart)
        if name == 'surface' and surface_interval:
            element.set('input_interval', surface_interval)
        if 'output' in types and element.get('output_interval', 'none') != 'none' \
                and declared.get('filename_interval') is None:
            element.set('filename_interval', 'output_interval')
        if immutable:
            continue
        separate = declared.get('runtime_format') == 'separate_file'
        listed = []
        if separate:
            list_name = f'stream_list.atmosphere.{name}'
            ET.SubElement(element, 'file', {'name': list_name})
        for member in members:
            if separate and member.tag in ('var_array', 'var'):
                listed.append(member.get('name'))
                continue
            attributes = {'name': member.get('name')}
            if member.get('packages') is not None:
                attributes['packages'] = member.get('packages')
            ET.SubElement(element, member.tag, attributes)
        if name == 'output':
            from woof.hex.cycle.land_state import DEFAULT_HISTORY_FIELDS, LAND_FIELDS
            active = {f['name'] for f in layout.fields}
            land = tuple(f.name for f in LAND_FIELDS) if native_state_publication else DEFAULT_HISTORY_FIELDS
            # The fields the maps read that no MPAS-A default output lists (woof.hex.store_history rows): accumulated
            # snow and graupel on every run; for a run kept as a store, what its globe products read too (cldfrac,
            # cldfrac_bl). A row the Registry does not allocate here is left out.
            from woof.hex.store_history import mpas_fields
            for field in [*land, *add_output, *mpas_fields()]:
                if field not in active:
                    continue
                if separate:
                    if field not in listed:
                        listed.append(field)
                elif not any(e.get('name') == field for e in element):
                    ET.SubElement(element, 'var', {'name': field})
        if separate:
            (path.parent / list_name).write_text(''.join(f'{field}\n' for field in listed))
    ET.indent(root)
    path.write_text(ET.tostring(root, encoding='unicode') + '\n')
    return path


def surface_series_interval(path: Path, n_cells: int) -> str:
    """The record interval of a bound surface series, as the default surface stream's ``input_interval``.

    THE BREAKAGE THIS PREVENTS (U-H1, best-180 smoke j1, 2026-10-27): MPAS's Registry declares the surface stream
    with ``input_interval="none"``, so a run on the default streams that turned on ``config_sst_update`` and bound
    ``--stream-input surface=FILE`` either refused at the surface alarm or never read a record, and SST and sea
    ice stayed bit-identical from day 0 to day 7 (the s2s door's ``--surface-series``).  Native MPAS needs the
    interval written into streams.atmosphere by hand; this writes the series' own uniform record spacing.
    """
    from ..surface_series_reader import reader_library
    from .surface_update_v842 import RustSurfaceRecordReader
    times = RustSurfaceRecordReader(reader_library(), path, n_cells=n_cells).times
    if len(times) < 2:
        raise ValueError(f'surface series {path} needs at least two record times to update SST')
    spacing = {b - a for a, b in zip(times, times[1:])}
    if len(spacing) != 1:
        raise ValueError(f'surface series {path} record interval must be uniform for the surface stream alarm')
    return _mpas_interval(spacing.pop().total_seconds())


def read_streams(path: Path, layout: Any, list_directory: Path | None = None, *, tree=None) -> tuple[Stream, ...]:
    """Resolve Registry/file lists and packages; Registry.xml:498-1351."""
    elements = list(ET.parse(path).getroot() if tree is None else tree)
    # mpas_atm_core_interface.F:193-202: an initial-only invariant stream
    # disables its embedding in input/restart, independently of direction.
    # Allocation already includes those static fields; this selects I/O only.
    invariant = next((element for element in elements if element.get('name') == 'invariant'), None)
    layout.packages.discard('no_invariant_stream')
    if invariant is None or invariant.get('input_interval') != 'initial_only':
        layout.packages.add('no_invariant_stream')
    active = {r['name']:r for r in layout.fields}
    declared = {s.get('name'):s for s in layout.root.findall('./streams/stream')}
    # MPAS recursive stream expansion: Registry.xml:498-1351.
    def members(element, seen=(), order=None, copy_fields=False):
        result = []
        # Immutable Registry streams are compiled by member kind, rather than
        # XML declaration order: MPAS gen_inc.c:2095-2188.
        children = list(element) if order is None else [child for tag in order for child in element.findall(tag)]
        for child in children:
            if not copy_fields and not layout.enabled(child):
                continue
            name = child.get('name')
            if child.tag in ('var','var_array'):
                if name in active:
                    result.append(name)
            elif child.tag=='var_struct':
                # Native allocates variable arrays before ordinary fields, even
                # when their XML declarations are interleaved: gen_inc.c:1944-1952.
                rows = [r for r in layout.fields if r['pool'] == name]
                result.extend(r['name'] for arrays in (True, False) for r in rows
                              if bool(r['components']) == arrays)
            elif child.tag=='stream':
                if name in seen:
                    raise ValueError(f'cyclic native stream {name}')
                # add_stream_fields copies allocated members without their old package gates
                # (mpas_stream_manager.F:1004-1059). An XML include supplies its own gate.
                copied = copy_fields or order is None
                result.extend(members(declared[name], (*seen,name),
                    ('stream', 'var_struct', 'var_array', 'var'), copy_fields=copied))
            elif child.tag=='file':
                member_path=(list_directory or path.parent)/name
                for line in member_path.read_text().splitlines():
                    field = line.split('#',1)[0].strip()
                    if field:
                        result.append(field)
            else:
                raise ValueError(f'unknown MPAS stream member {child.tag}')
        return result
    streams=[]
    for element in elements:
        if not layout.enabled(element):
            continue
        name=element.get('name')
        fields=(members(declared[name], (name,), ('stream', 'var_struct', 'var_array', 'var'))
                if element.tag == 'immutable_stream' else members(element))
        streams.append(Stream(name,tuple(element.get('type').split(';')),
                              element.get('filename_template'),element.get('input_interval','none'),
                              element.get('output_interval','none'),tuple(dict.fromkeys(fields)),
                              native_filename_interval(element),
                              options=dict(element.attrib)))
    return tuple(streams)


def native_filename_interval(element: Any) -> str:
    """The file bucket native MPAS resolves for a deck stream: xml_stream_parser.c:1137-1194 (immutable) and
    1446-1503 (mutable).

    An unset ``filename_interval`` is the stream's own recurring interval (input first for an input;output
    stream), so native writes one file per output time; ``input_interval``/``output_interval`` name that
    interval, and either becomes none when it is initial_only, final_only or none. THE BREAKAGE THIS FIXES: hex
    read an unset filename_interval as none and wrote every output time into one file where native wrote one
    file per time (paper B-1 rerun on 0.4.11, a deck stream with no filename_interval).
    """
    def recurring(knob):
        value = element.get(knob)
        return value if value and not any(x in value for x in ('initial_only', 'final_only', 'none')) else None
    raw = element.get('filename_interval')
    if raw is None:
        direction = element.get('type', '')
        raw = recurring('input_interval') if 'input' in direction else None
        if raw is None and 'output' in direction:
            raw = recurring('output_interval')
    elif 'input_interval' in raw:
        raw = recurring('input_interval')
    elif 'output_interval' in raw:
        raw = recurring('output_interval')
    return raw or 'none'


def _marked_durable(frame: Path, marker: Path) -> bool:
    """Whether ``frame`` already carries a durable sidecar that names its current size and mtime."""
    try:
        receipt = json.loads(marker.read_text(encoding='utf-8'))
        stat = frame.stat()
    except (OSError, ValueError):
        return False
    return (isinstance(receipt, dict) and receipt.get('bytes') == stat.st_size
            and receipt.get('mtime_ns') == stat.st_mtime_ns)


def cpu_slot_refusal(arguments: Any, config: Any) -> str | None:
    """Refuse, before any download, a selection with a slot on the CPU and no native MPAS library to run it.

    THE BREAKAGE THIS PREVENTS: ``--physics-suite hrrrv5 --physics config_convection_scheme=cu_tiedtke`` (a scheme the
    RRFS 44c0849 row has no GPU slot for; cu_grell_freitas too, before this release) printed "PHYSICS ON CPU",
    fetched 1 GB of RRFS tables (115 s on an RTX 4090 host, 20 Nov 2026) and stopped on "the packaged physics
    manifest has no assets for these pin sets": no release ships a native MPAS library, and the sentence named
    neither the cause nor a choice that runs.  A run that names a library (--native-physics-library or
    MPAS_NATIVE_LIBRARY), or has one installed by ``woof hex physics-resources build``, goes on as before.
    """
    if config is None:
        return None
    cpu = [(slot, scheme) for slot, scheme in (getattr(config, 'selectors', None) or {}).items()
           if config.active(slot) and str(config.backends.get(slot)) == 'native-cpu']
    if not cpu:
        return None
    if getattr(arguments, 'native_physics_library', None) or os.environ.get('MPAS_NATIVE_LIBRARY'):
        return None
    from .resources_build import PhysicsResourceError, ROUTE_KEYS, resolve_resource
    pin_set = getattr(config, 'pin_set', None) or 'v8.4.2'
    try:
        resolve_resource(ROUTE_KEYS[pin_set]['native-library'])
        return None
    except (PhysicsResourceError, KeyError):
        pass
    from .resident_v842 import gpu_choices
    reasons = {item.slot: item.reason for item in getattr(config, 'cpu_slots', ()) or ()}
    choices = gpu_choices(config)
    options = getattr(config, 'options', None) or {}
    suite = str(options.get('config_physics_suite', '') or 'this selection')
    words = []
    for slot, scheme in cpu:
        line = f'{slot}={scheme} runs only on the CPU here ({reasons.get(slot, "no GPU slot")})'
        if slot in choices:
            selector, schemes = choices[slot]
            line += ('; with the other choices of this run, ' + slot + ' runs on the GPU as '
                     + ' or '.join(f'--physics {selector}={name}' for name in schemes))
        if scheme == 'sf_noahmp' and slot == 'land_surface':
            # MPAS-A's Noah-MP is UCAR's version 5 code and is not shipped; the engine's own Noah-MP runs elsewhere.
            line += ('; Noah-MP itself runs on the GPU in --physics-suite gfs_v17 and arwen_mpas_column '
                     '(docs/mpas-compatibility.md)')
        words.append(line)
    return (f'MPAS physics suite {suite}: ' + '. '.join(words) + '. A slot on the CPU needs a native MPAS '
            'library, which no woof hex release ships; name a site build with --native-physics-library.')


def forecast_args_slot_refusal(flags: Any, *, limited_area: bool = False, nominal_dx_m: float | None = None,
                               coarsest_dx_m: float | None = None, cards: int | None = None) -> str | None:
    """Why the forecast door would refuse these flags, read from the flags alone before a mesh or a start exists; None
    when it would not. Every physics refusal the door makes without its inputs is made here: a flag or value it does
    not take, an unknown suite or scheme, a combination the engine does not run (``resolve_door_physics``, on this
    run's spacing), a slot with no GPU route (:func:`resident_v842.ported_route_refusal`, :func:`cpu_slot_refusal`),
    chemistry on a suite that does not carry it, and turbines without MYNN (``woof.hex.wind_farm.plan_refusal``).

    For the doors that build a mesh and fetch a start before they reach the forecast door (``regional``, ``global``),
    which call it with their ``--forecast-arg`` flags once the hex default physics is filled in.  THE BREAKAGE THIS
    PREVENTS (0.6.2, 21 Nov 2026): ``woof hex regional ... --forecast-arg=--physics-suite=hrrrv5
    --forecast-arg=--physics=config_convection_scheme=cu_tiedtke`` built the 800 km region's mesh, fetched HRRR and
    built its start and boundaries (17 GB, 282 s on a fresh install) before the forecast door named the choice it
    cannot run.  Until 0.7.15 an error raised while the flags were read counted as "no refusal", so a misspelt suite
    or scheme, and every combination the WOOF-ArWen route refuses, still built the mesh and downloaded first.  A flag the
    forecast door does not have was dropped here until 0.7.15: ``--physics-suit=hrrrv5`` ran the default suite, and
    ``--convektion=off`` stopped the run after its downloads.
    """
    import argparse
    import contextlib
    import io
    from ..errors import ConfigurationRefusal
    from ..forecast_door import (PHYSICS_MODE_DEFAULT, ForecastDoorRefusal, add_forecast_arguments,
                                 check_dynamics_names, native_dynamics_overrides, resolve_door_physics)
    from .option_words import closest
    from ..wind_farm import plan_refusal as wind_farm_refusal
    parser = argparse.ArgumentParser(prog='--forecast-arg', usage=argparse.SUPPRESS, add_help=False,
                                     allow_abbrev=False)
    add_forecast_arguments(parser)
    for word in ('--numerics', '--backend'):        # every command takes these two (woof.hex.cli)
        if word not in parser._option_string_actions:
            parser.add_argument(word)
    said = io.StringIO()
    try:
        with contextlib.redirect_stderr(said):
            arguments, unknown = parser.parse_known_args([str(item) for item in flags or ()])
    except SystemExit:
        lines = [line for line in said.getvalue().splitlines() if line.strip()]
        return lines[-1].strip() if lines else 'the forecast door does not read these --forecast-arg flags'
    if unknown:
        return ' '.join(f'The forecast has no option {word.split("=", 1)[0]}.'
                        + closest(word.split('=', 1)[0], parser._option_string_actions) for word in unknown)
    # The cards the run takes: the door's own count, else the --samehost-devices its flags name.
    cards = cards or len([d for d in str(getattr(arguments, 'samehost_devices', None) or '').split(',') if d.strip()])
    try:
        from ..point_release import prepare_arguments, suite_refusal
        prepare_arguments(arguments)     # a --source-table that cannot be read stops here, before any download
        config, _text = native_route(arguments, default_mode=PHYSICS_MODE_DEFAULT)
        if said := suite_refusal(arguments, config):
            return said
        if config is not None:
            native_dynamics_overrides(arguments)
            from .resident_v842 import ported_route_refusal
            refusal = ported_route_refusal(config)
            if refusal is not None and not named_library_route(arguments, config):
                return refusal
            return (cpu_slot_refusal(arguments, config)
                    or wind_farm_refusal(arguments, config.selectors.get('pbl'),
                                         interval=config.options.get('config_pbl_interval'),
                                         limited_area=limited_area, cards=cards))
        if limited_area and getattr(arguments, 'lbc_dir', None) is None:
            # resolve_door_physics reads a limited-area run off its boundary folder, which the door names later.
            arguments.lbc_dir = Path('lbc')
        check_dynamics_names(arguments)
        physics, _imported, _overrides = resolve_door_physics(arguments, None, nominal_dx_m, coarsest_dx_m)
        from ..chem_transport import admit_arguments as admit_chemistry
        admit_chemistry(arguments)
    except (ConfigurationRefusal, ForecastDoorRefusal, ValueError, OSError) as error:
        return str(error)
    # A run that names no suite takes the ArWen default column, whose boundary layer is YSU.
    pbl = 'bl_ysu' if physics is None else physics.selectors.get('config_pbl_scheme')
    return wind_farm_refusal(arguments, {'bl_mynnedmf': 'bl_mynn'}.get(pbl, pbl), limited_area=limited_area,
                             cards=cards)


def named_library_route(arguments: Any, config: Any) -> bool:
    """Whether a run that names a native MPAS library takes it because the ported framework cannot run the selection.

    THE BREAKAGE THIS PREVENTS: with every active slot on hex-cuda, ``runtime_v842.framework_only`` picks the
    ported framework, which runs only what its resident interface glue admits.  The RRFS fork's hrrrv5 put every
    slot on the GPU once the UGWP ports shipped again (2026-10-14), so a run naming a site-built RRFS
    library (``--native-physics-library`` or MPAS_NATIVE_LIBRARY), the documented RRFS route, was refused by name
    ("its resident interface glue is not in this distribution") instead of running on that library with the GPU
    slots, as it did while gwdo was native-cpu.  When the ported framework can run the selection it is still taken.
    """
    if config is None:
        return False
    library = getattr(arguments, 'native_physics_library', None) or os.environ.get('MPAS_NATIVE_LIBRARY')
    if not library:
        return False
    if not any(config.active(slot) for slot in (getattr(config, 'selectors', None) or {})):
        # No active physics slot: the ported framework runs the selection itself, library named or not.
        return False
    from .resident_v842 import ported_route_refusal
    return ported_route_refusal(config) is not None


def native_table_source(config: Any, named_source: Any, source: Any, ported_framework: bool) -> Any:
    """The MPAS tree whose ``physics_wrf/files`` holds the tables a suite row's table streams read.

    A named ``--mpas-source`` (or MPAS_SOURCE) is that tree, and so is the library route's provider tree.  On the
    ported framework with none named, the Registry comes from the wheel (``registry_source``), which carries no
    tables; the row's ``framework.table_source`` names where its tables live.  THE BREAKAGE THIS PREVENTS: the
    ported route took the wheel's Registry-only tree as its table root, so hrrrv5 on a plain install with no
    --mpas-source refused at start ("No such file or directory: .../hexcore/data/mpasphys-framework-rrfs/src/
    core_atmosphere/physics/physics_wrf/files"; reference system RRFS env, woof hex c2efafcf, 2026-10-28).
    """
    if named_source or not ported_framework:
        return source
    from .route_table import framework_entry
    return framework_entry(config, 'table_source')()


def run_forecast(arguments: Any, config: Any, text: str) -> int:
    """Hydrate Registry pools for resident physics; core.F:589-596."""
    # The learned correction (woof.hex.ad.learned_correction) goes on the external-tendency slot only when
    # WOOF_HEX_LEARNED_CORRECTION names a checkpoint. Unset (the default): nothing is imported or installed.
    if os.environ.get('WOOF_HEX_LEARNED_CORRECTION'):
        from ..ad import learned_correction as _learned_correction
        _learned_correction.install_from_env(getattr(arguments, 'init'), getattr(arguments, 'dt', None))
    pin_set = getattr(config, 'pin_set', None) or 'v8.4.2'
    reader = getattr(arguments, 'native_pool_reader', None) or os.environ.get('MPAS_NATIVE_POOL_READER')
    source = getattr(arguments, 'mpas_source', None) or os.environ.get('MPAS_SOURCE')
    named_source = source
    from .runtime_v842 import framework_only
    ported_framework = config is None or (framework_only(config) and not named_library_route(arguments, config))
    if ported_framework:
        # Framework pools, clock and initialization are Python-owned. The
        # suite row's expanded pinned Registry (v8.4.2 or the RRFS fork)
        # ships with the wheel. No native library or MPAS source tree is
        # requested, including on a clean install; a row whose table streams
        # read physics tables takes them from its framework.table_source
        # (native_table_source).
        from .route_table import framework_entry
        library = None
        source = source or framework_entry(config, 'registry_source')()
        if not reader:
            from .resources_build import ensure_route_resources
            reader = ensure_route_resources(('pool-reader',), pin_set=pin_set)['pool-reader']
    else:
        # The separate RRFS fork retains its own provider and pin set.
        library = getattr(arguments, 'native_physics_library', None) or os.environ.get('MPAS_NATIVE_LIBRARY')
        from .resources_build import ROUTE_KEYS, ensure_route_resources
        keys = ROUTE_KEYS[pin_set]
        unnamed = tuple(key for key, value in ((keys['native-library'], library), ('pool-reader', reader),
                                               (keys['mpas-source'], source)) if not value)
        if unnamed:
            installed = ensure_route_resources(unnamed, pin_set=pin_set)
            library = library or installed.get(keys['native-library'])
            reader = reader or installed.get('pool-reader')
            source = source or installed.get(keys['mpas-source'])
    required = {'native-pool-reader': reader, 'mpas-source': source,
                'init': getattr(arguments, 'init', None)}
    if not ported_framework:
        required['native-physics-library'] = library
    for option, value in required.items():
        if not value:
            raise ValueError(f'MPAS physics route requires --{option}: its provider is not bound')
        if not Path(value).exists():
            raise ValueError(f'MPAS physics route --{option} does not exist: {value}')
    if config is not None and library is not None:
        from ..licence_gate import native_library_refusal
        refusal = native_library_refusal(config, Path(library))
        if refusal is not None:
            raise refusal
    namelist = getattr(arguments,'physics_namelist',None)
    # A run that names no streams file takes the namelist's sibling when there is one, else MPAS's own default
    # written from the Registry once the pools are decoded (write_default_streams).
    streams_path = getattr(arguments,'streams',None)
    if streams_path is None and namelist is not None and namelist.with_name('streams.atmosphere').is_file():
        streams_path = namelist.with_name('streams.atmosphere')
    if streams_path is not None and not Path(streams_path).is_file():
        raise ValueError(f'MPAS native route: the named streams.atmosphere does not exist: {streams_path}')
    if streams_path is not None and getattr(arguments, 'history_field', None):
        # A named streams file is held to exactly what it lists, so an added field would not be written.
        raise ValueError(f'--history-field {arguments.history_field} adds to the default output stream; this run '
                         f'names its streams file ({streams_path}), which is held as written: list the field there')
    out = getattr(arguments,'out',None)
    if out is None:
        raise ValueError('MPAS native route requires --out for stream products and the receipt')
    out = Path(out).resolve()
    scratch = getattr(arguments,'scratch',None) or out/'scratch'
    scratch = Path(scratch).resolve()
    sources = [Path(v).resolve() for k in ('grid','static','init','orographic_statistics')
               if (v:=getattr(arguments,k,None)) is not None]
    bindings = stream_input_bindings(getattr(arguments,'stream_input',None))
    row = load_table()[getattr(config,'table_key','mpasphys_v842')]
    table_bindings = {}
    selector = row.get('native_table_stream_selector')
    if selector is not None:
        module, operation = selector.split(':', 1)
        roots = [Path(native_table_source(config, named_source, source, ported_framework)).resolve()
                 / 'src/core_atmosphere/physics/physics_wrf/files']
        extra = getattr(arguments,'native_physics_tables',None) or []
        keyword = row.get('native_table_override_keyword')
        callback = getattr(import_module(module), operation)
        table_bindings = (callback(config, roots, **{keyword: extra}) if keyword
                          else callback(config, [*roots, *extra]))
    explicit = {'ugwp_oro_data_in'} if getattr(arguments,'orographic_statistics',None) else set()
    deck_missing = []
    deck_inputs = deck_stream_inputs(streams_path, getattr(arguments,'init',None), bound=bindings,
                                     explicit=explicit, fallback=table_bindings, missing=deck_missing)
    bindings = {**deck_inputs, **bindings}
    require_table_stream_inputs(config, {**table_bindings, **bindings})
    initial_stream, initial_file = initial_state_input(arguments, config, text, streams_path, bindings)
    from .checkpoint_v842 import native_restart_continuation
    continuation = native_restart_continuation(arguments, config, initial_stream, initial_file)
    if continuation is not None:
        # Correct mode: a native restart written by a correct-mode run continues that run exactly, through the
        # checkpoint route (checkpoint_v842.resolve_route); its static inputs come from the run's init.
        from copy import copy
        arguments = copy(arguments)
        arguments.restart_from = continuation
        arguments._native_restart_continuation = initial_file
        text = set_namelist_options(text, {'restart': {'config_do_restart': False}})
        bindings = {name: path for name, path in bindings.items() if name != 'restart'}
        initial_stream, initial_file = initial_state_input(arguments, config, text, streams_path, bindings)
    # Checkpoint preparation may later change config_do_restart. Preserve the kind of the file actually selected
    # for native hydration: a warm start (a restart, not a DA cycle) skips atm_init_coupled_diagnostics and keeps
    # the restart's coupled words (mpas_atm_core.F:542).
    arguments._initial_state_cold_start = (initial_stream == 'input'
                                           or initial_state_control(config, text)[0].initialize_coupled_diagnostics)
    if initial_stream != 'input':
        # Do not hydrate a warm start from the cold input or the unselected restart/DA file.
        from copy import copy
        arguments = copy(arguments)
        arguments.init = initial_file
        sources = [Path(v).resolve() for k in ('grid', 'static', 'orographic_statistics')
                   if (v := getattr(arguments, k, None)) is not None]
        bindings = {name: path for name, path in bindings.items()
                    if name not in ('input', 'restart', 'da_state') or name == initial_stream}
        bindings[initial_stream] = initial_file
        # The dycore loaders take the vertical grid and the initialized mesh from the invariant stream when the
        # selected state file does not carry them (an RRFS restart or mpasout holds no zgrid; MPAS-Model-rrfs
        # mpas_atm_core.F:120-133 reads invariant first). runtime_v842.native_state_sources.
        arguments._initial_state_invariant = bindings.get('invariant')
    # Timed surface input is first read in the forecast loop, after startup
    # output; mpas_atm_core.F:198-210,655-724,779-806. Preserve init SST/xice
    # during pool hydration and install timed records only on their alarms.
    startup_bindings = (path for name, path in bindings.items()
                        if name != 'surface' or not config.options['config_sst_update'])
    sources = list(dict.fromkeys((*sources,*table_bindings.values(),*startup_bindings)))
    if initial_stream != 'input':
        sources = [path for path in sources if path != initial_file] + [initial_file]
    ysu_statistics = None
    if (getattr(config, 'selectors', {}).get('gwdo') == 'bl_ysu_gwdo' and initial_stream == 'input'
            and (config.active('gwdo') if hasattr(config, 'active') else True)
            and getattr(arguments, 'init', None) is not None):
        # An RRFS-MPAS start holds no YSU drag statistics; the pools read it with the run's static's ten in place of
        # its zeros (made in the run's scratch once it is claimed, below), or the run stops where MPAS does, before
        # any card is used (woof.hex.ysu_gwd_start).
        from ..ysu_gwd_start import needs_statistics
        if needs_statistics(arguments.init, getattr(arguments, 'static', None)):
            ysu_statistics = Path(arguments.init).resolve()
    from . import gwdo_version as _gwdo
    if _gwdo.selected(config):
        # The KIM drag reads MPAS PR #1408's statistics (elvmax and the revised var2d/con/oa/ol), which no init
        # carries: built once per mesh (woof.hex.kim_gwd_static) and read LAST, over the init's own statistics.
        from ..kim_gwd_static import ensure as _kim_statistics, mesh_file_of
        mesh_file = mesh_file_of(arguments)
        if mesh_file is None:
            raise ValueError("config_gwdo_scheme='bl_kim_gwdo' reads elvmax (MPAS PR #1408), built from the run's "
                             "mesh; this run names no --grid, --static or --init file to build it from")
        statistics = _kim_statistics(mesh_file)
        arguments._kim_gwd_statistics = str(statistics)
        sources = [path for path in sources if path != statistics.resolve()] + [statistics.resolve()]
    text = apply_start_time(text, getattr(arguments, 'start_time', None))
    text = bind_limited_area(arguments, text)
    from .checkpoint_v842 import resolve_route
    moving, text = resolve_route(arguments, text, config=config)
    if (getattr(moving, 'cli_restart', False) and moving.carrier is not None
            and not getattr(arguments, 'preflight', False)):
        from .checkpoint_v842 import set_aside_frames_after
        set_aside_frames_after(out, moving.carrier['valid_time'])
    if (moving is not None and not getattr(moving, 'fixed_mesh', False)
            and getattr(arguments, 'lbc_dir', None) is not None):
        # THE BREAKAGE THIS PREVENTS: a moving region carries its own boundary (its parent's frames through the move
        # hooks); a second, fixed --lbc-dir series would drive a zone that no longer sits where the files were cut.
        # A checkpoint, restart or DA analysis on the run's own fixed mesh (--checkpoint-hours, --restart-from,
        # --da-analysis with no WOOF_HEX_MOVING_* switch) is not a move: its zone sits where the files were cut, and
        # the regional dycore re-reads the bracketing lbc files at the resume time.
        raise ValueError('a moving region on the MPAS suite route takes its boundary from the move hooks; drop --lbc-dir')
    text = bind_init_start(text, getattr(arguments, 'init', None))
    # The run's surface or boundary-layer closure (rrfs/closures) on the RUC land and MYNN-EDMF slots, its files'
    # sums checked here, before any step; none (the default) leaves the slots' ACTIVE at None.
    from .rrfs import closures as _closures
    _closures.install(config, out)
    from ..stage_timing import stage
    timings = []
    out.mkdir(parents=True, exist_ok=True)
    from ..forecast_resume import write_request
    write_request(out)
    from ..run_owner import claim_directory
    from .moving_resident_v842 import owns_prepared_scratch
    if not getattr(arguments, 'preflight', False):
        claim_directory(scratch, reuse_current=owns_prepared_scratch(scratch))
        if ysu_statistics is not None:
            from ..ysu_gwd_start import statistics_start
            start = statistics_start(ysu_statistics, getattr(arguments, 'static', None), scratch)
            sources = list(dict.fromkeys(start if Path(path).resolve() == ysu_statistics else path for path in sources))
        # The ground and snow albedo in the form this run's mode reads (woof.hex.albedo_place, finding AL1): a start made
        # in the other form is given it here, in a small file read right after it.
        from ..albedo_place import with_places as _with_albedo_places
        arguments._edges_own_outer_rows = getattr(config, 'mode', 'exact') != 'exact'      # runtime_v842.edge_rows_at_start
        sources, _ = _with_albedo_places(
            sources, getattr(config, 'mode', 'exact'), getattr(config, 'correct_skip', ()), scratch)
    def save_timings():
        (out/'stage-timings.json').write_text(json.dumps({'stages':timings},indent=2)+'\n')
    beside_transport = None
    if (library is None and getattr(arguments, 'samehost_devices', None)
            and (moving is None or getattr(moving, 'rolling_only', False))
            and not getattr(arguments, 'preflight', False)):
        from .lts_v842 import lts_requested
        if not lts_requested(arguments):
            # Same-host ranks on a limited area: the mesh, geometry, vertical grid and initial state read only the
            # grid and init files, so they are read while the pool transport runs (runtime_v842.start_regional_inputs).
            def beside_transport(layout):
                if not layout.configs.get('config_apply_lbcs', False):
                    return lambda: None
                from .runtime_v842 import start_regional_inputs
                return start_regional_inputs(arguments, layout)
    try:
        pool_threads = pool_transport_threads()  # what decode_registry_pools hands the reader (U-H3)
        decode_parallelism = {'device':'CPU','threads':pool_threads}
        if beside_transport is not None:
            decode_parallelism['beside'] = ('limited-area mesh, geometry, vertical grid and initial state on a side '
                                            'thread (waited for at the end of this stage)')
        with stage(timings, 'native-pool-decode', parallelism=decode_parallelism,
                   timeline='prep.native.pool_decode'):
            call = dict(reader=Path(reader).resolve(), source=Path(source).resolve(), config=config, text=text,
                        sources=sources, output=scratch/'native-pools',
                        initial_state=(initial_stream, streams_path,
                                       getattr(arguments, "stream_list_directory", None))
                        if initial_stream != 'input' else None)
            decode = lambda: decode_registry_pools(call['reader'], call['source'], config, text, sources,
                                                   call['output'], initial_state=call['initial_state'],
                                                   beside_transport=beside_transport)
            # A resident moving process (moving_resident_v842) decoded this member's pools beside the previous
            # segment; the prepared layout is taken only when its call is this one, word for word.
            from . import moving_resident_v842 as resident
            layout = resident.decode(call, arguments, decode) if beside_transport is None else decode()
    finally:
        save_timings()
    if moving is not None:
        moving.mark_restart(layout)
    dynamics = getattr(arguments, '_native_dynamics_overrides', None) or {}
    unheld = sorted(key for key, value in dynamics.items()
                    if key not in layout.configs or layout.configs[key] != value)
    if unheld:
        # THE BREAKAGE THIS PREVENTS (2026-11-04): a --dynamics option the door accepted and the run
        # then did not hold (dropped, or a Registry that carries no such option) ran the default silently.
        held = {key: layout.configs.get(key) for key in unheld}
        raise ValueError(f'--dynamics {unheld}: the decoded configuration holds {held}, not the value asked '
                         'for, so it would be recorded and not run')
    from .unformed_fields import notice, unformed
    named_streams = streams_path is not None
    if streams_path is None:
        timed = ({'surface_interval': surface_series_interval(bindings['surface'], layout.dimensions['nCells'])}
                 if config.options['config_sst_update'] and 'surface' in bindings else {})
        streams_path = write_default_streams(layout, scratch/'streams.atmosphere',
                                             history_minutes=getattr(arguments,'history_every_minutes',None),
                                             checkpoint_hours=None, omit=row.get('default_streams_omit'),
                                             native_state_publication=bool(getattr(arguments, 'jedi_background', False)),
                                             bound_inputs=bindings, unformed=unformed(config), **timed,
                                             **({'add_output': tuple(arguments.history_field)}
                                                if getattr(arguments, 'history_field', None) else {}))
    parser=load_table()[getattr(config,'table_key','mpasphys_v842')].get('streams_parser')
    tree=None
    if parser is not None:
        module,callable_name=parser.split(':')
        tree=getattr(import_module(module),callable_name)(streams_path,library)
    streams=read_streams(streams_path,layout,getattr(arguments,'stream_list_directory',None),tree=tree)
    uncomputed = notice(config, streams) if named_streams else None
    if uncomputed:
        print(uncomputed, file=sys.stderr, flush=True)
    if getattr(arguments, 'background_hours', None):
        # The MPAS suite route publishes its background from the history stream's own alarm, every frame; it has no
        # per-hour selection, so the flag would be accepted and every frame written anyway.
        raise ValueError('--background-hours is the ArWen physics route\'s (one card); on the MPAS suite route '
                         'give --jedi-background, which writes the background at every history frame')
    if getattr(arguments, 'jedi_background', False):
        from ..producer_cloud import publish_native_cloud
        from ..native_geometry import publish_native_identity
        streams = publish_native_identity(publish_native_cloud(streams, layout), layout)
    from ..forecast_start import radar_streams
    streams = radar_streams(streams, layout, out, Stream)
    defaults = {initial_stream: initial_file}
    if getattr(arguments,'orographic_statistics',None):
        defaults['ugwp_oro_data_in'] = Path(arguments.orographic_statistics).resolve()
    active = {s.name for s in streams if 'input' in s.directions}
    refusal = unread_deck_inputs_refusal(streams_path, deck_missing, active)
    if refusal is not None:
        raise ValueError(refusal)
    defaults = {name:path for name,path in defaults.items() if name in active}
    # A deck file found by default binds only a stream the Registry/packages left active (never a refusal).
    bindings = {name: path for name, path in bindings.items() if name not in deck_inputs or name in active}
    streams = bind_stream_inputs(streams,{**defaults,**table_bindings,**bindings})
    start=layout.configs['config_start_time']
    dt=run_step(arguments, layout.configs['config_dt'])
    if dt<=0:
        raise ValueError('native physics needs a positive config_dt')
    if os.environ.get('WOOF_HEX_LEARNED_CORRECTION'):
        # The correction's clock is this route's step (the slot's state carries none here).
        from ..ad import learned_correction as _learned_correction
        _learned_correction.bind_step(dt)
    hours=getattr(arguments,'hours',None)
    duration=Fraction(str(hours))*3600 if hours is not None else interval_seconds(layout.configs['config_run_duration'])
    duration = integral_duration(duration, dt)
    if callable(getattr(moving, 'resolve_schedule', None)):
        duration = moving.resolve_schedule(duration, dt, streams)
    stop=(datetime.strptime(start,'%Y-%m-%d_%H:%M:%S')+timedelta(seconds=float(duration))).strftime('%Y-%m-%d_%H:%M:%S')
    out.mkdir(parents=True,exist_ok=True)
    from .. import numerics as _numerics
    plan=dict(schema='mpas-native-door-v1',physics=config.receipt(),numerics=_numerics.receipt_block(),
              start=start,stop=stop,dt=str(dt),
              # The run's init, which a resumed segment's start is not (map titles and leads count from it).
              initial_time=(getattr(moving, 'origin_time', None) if getattr(moving, 'carrier', None) is not None
                            else None) or start,
              grid=None if getattr(arguments,'grid',None) is None else str(Path(arguments.grid).resolve()),
              init=str(Path(arguments.init).resolve()),
              steps=int(duration/dt),streams=[s.__dict__ for s in streams],
              native_library=None if library is None else str(Path(library).resolve()),
              framework='python' if library is None else 'native-referee',
              rust_pool_reader=str(Path(reader).resolve()),
              pool_manifest=str(scratch/'native-pools/manifest.json'),identity_checked=False)
    if dynamics:
        plan['dynamics_overrides'] = dict(dynamics)
    # The door's --init-source text, so the product stage's brand names the start's source (this route writes no
    # forecast-receipt.json).  THE BREAKAGE THIS PREVENTS (0.7.6 walk): every MPAS-suite region was branded
    # 'WOOF Hex · Region 3 km · Init 8 Dec 2026 17Z' with no HRRR, though --help says the brand names the source.
    if getattr(arguments, 'init_source', None):
        plan['init_source'] = str(arguments.init_source)
    if getattr(arguments, 'case_label', None):
        plan['case_label'] = str(arguments.case_label)
    if getattr(arguments, 'jedi_background', False):
        plan['native_state_publication'] = True
        from .rrfs.cold_start_rrfs import load_producers
        if (row.get('init_producer') or any(p['physics_table_key'] == getattr(config, 'table_key', '')
                for p in load_producers()['producers'].values())):
            from .state_roles import allocation_contract
            plan['native_state_roles'] = allocation_contract(config.receipt(),
                json.loads((scratch/'native-pools/manifest.json').read_text()),
                native_init=plan['init'], start=start)
    (out/'native-physics-request.json').write_text(json.dumps(plan,indent=2)+'\n')
    if getattr(arguments,'preflight',False):
        print(json.dumps(dict(status='native-pool-preflight',identity_checked=False,request=plan)))
        return 0
    # The start record (woof.hex.forecast_start), before the first step, as the ArWen route writes it: a door that
    # joins this live run (woof hex add-nest, a site drawing hours as they land) reads mesh, init, start, hours
    # and cadence here instead of a receipt complete only at the end.
    history = next((s for s in streams if s.name == 'output' and 'output' in s.directions), None)
    try:
        history_seconds = None if history is None else interval_seconds(history.output_interval)
    except ValueError:  # an interval with no fixed length (a calendar month, initial_only): no cadence to record
        history_seconds = None
    history_minutes = getattr(arguments, 'history_every_minutes', None)
    if history_minutes is None and history_seconds:
        history_minutes = float(history_seconds) / 60.0
    from ..forecast_start import write_start_record
    write_start_record(out, paths={'grid': getattr(arguments, 'grid', None) or arguments.init,
                                   'static': getattr(arguments, 'static', None), 'init': arguments.init},
                       schedule={'start_time': start, 'forecast_hours': float(duration) / 3600.0,
                                 'history_every_minutes': history_minutes,
                                 'history_from_minutes': getattr(arguments, 'history_from_minutes', None)})
    if getattr(arguments, 'physics_namelist', None) is None and row.get('native_initialization_namelist'):
        # A run that names its suite instead of a namelist file (`--physics-suite hrrrv5`, the regional door)
        # stages the namelist it resolved where the route reads one. THE BREAKAGE IT PREVENTS: the RRFS route
        # copies the run's namelist into the native working directory (driver_rrfs.stage_native_initialization_
        # namelist) and died on None (TypeError) for every hrrrv5 run with no --physics-namelist.
        resolved = scratch / 'namelist.atmosphere.resolved'
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(text)
        arguments.resolved_physics_namelist = resolved
    from .features_v842 import run_native_dynamics
    parallelism = {'device':'GPU plus Python framework' if library is None else 'GPU plus native CPU','cards':1,
                   'requested_omp_threads':int(os.environ.get('OMP_NUM_THREADS','1'))}
    if getattr(arguments, 'samehost_devices', None):
        from ..drivers.samehost_forecast_v841 import device_list
        parallelism.update(device=('same-host GPU rank threads plus Python framework' if library is None
                                   else 'MPI GPU ranks plus native CPU'),
                           cards=len(device_list(arguments.samehost_devices)))
    try:
        with stage(timings, 'native-forecast-runtime', parallelism=parallelism):
            try:
                rc = run_native_dynamics(arguments, config, layout, scratch/'native-pools', streams,
                                         None if library is None else Path(library).resolve(),
                                         start, stop, float(dt), int(duration/dt), out,
                                         moving=moving)
            finally:
                from .runtime_v842 import discard_regional_inputs
                discard_regional_inputs(layout)
        if rc == 0:
            from ..history_writer import durable_marker, mark_closed_frame_durable
            from ..products_door import native_output_frames
            # Frames in a file of their own were published by the writer as each closed
            # (streams_output_v842._publish_closed); only multi-record files are left here.
            with stage(timings, 'native-history-durability', parallelism={'device':'CPU','threads':1},
                       timeline='post.native.history_durability'):
                for frame in native_output_frames(out):
                    if not _marked_durable(frame, durable_marker(frame)):
                        mark_closed_frame_durable(frame)
        return rc
    finally:
        save_timings()
