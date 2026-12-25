"""Rust output for the MPAS physics route, without a Fortran stream manager.

MPAS v8.4.2 mpas_atm_core.F:663-705,877-902 owns alarm/reset order;
mpas_io_streams.F:1659-1857 owns constituent and owned-entity selection.
"""
import hashlib
import json
import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import numpy as np

from ..output import HistoryField
from ..device_memory_release import shared_card_memory
from ..restart_v842 import (NativePoolStreams, _date, initial_time_or_blank, inspect_stream, stage_sink,
                            time_units, usable_cores)
from ..streams_v842 import Stream, StreamFieldCache
from .stream_metadata_v842 import global_attributes, input_field_attributes, NativeFileIds


def output_inventory(streams, layout, *, produced=()):
    """Retain the route's computed field inventory, including scalar aliases.

    MPAS Registry.xml:650-925,1360-4020. Allocated diagnostics without a
    computed authority are not made valid by changing their writer.
    """
    active = {r['name']: r for r in layout.fields}
    active.update({c: r for r in layout.fields for c in r['components']})
    diagnostics = {'rho', 'theta', 'pressure', 'pressure_base', 'pressure_p',
                   'exner', 'exner_base', 'rho_base', 'rho_p', 'rtheta_base',
                   'rtheta_p', 'uReconstructZonal', 'uReconstructMeridional',
                   # The microphysics callbacks already own these words;
                   # thompson_v842.py:4778-4781,4835-4843 binds the native
                   # interface.F:948-962 and microphysics.F:798-850 writes.
                   'surface_pressure', 'relhum'}
    diagnostics.update(produced)
    result = {}
    for stream in streams:
        result[stream.name] = [name for name in stream.fields
            if name not in active or
            (active[name]['pool'] == 'diag' and name not in diagnostics) or
            (active[name]['pool'] == 'tend' and name not in
             ('rt_diabatic_tend', 'tend_sfc_pressure'))]
    return result


def output_definitions(streams, layout, unavailable, *, stream_type=Stream):
    """Expand the already parsed door lists without changing their order.

    ``stream_type`` is the route's contract ``Stream`` (route_table.StreamContract.registry).
    """
    arrays = {r['name']: tuple(r['components']) for r in layout.fields if r['components']}
    definitions = {}
    for stream in streams:
        options = dict(getattr(stream, 'options', None) or {})
        # MPAS mpas_io.F:419-422 omits fformat when creating SMIOL files;
        # smiolf.F90:429 consequently selects CDF5, including default streams.
        options.setdefault('io_type', 'pnetcdf,cdf5')
        options.update(type=';'.join(stream.directions),
                       filename_template=stream.filename,
                       input_interval=stream.input_interval,
                       output_interval=stream.output_interval,
                       filename_interval=stream.filename_interval)
        members = []
        for name in stream.fields:
            if name not in unavailable.get(stream.name, ()):
                members.extend(('var', n, '') for n in arrays.get(name, (name,)))
        definitions[stream.name] = stream_type(stream.name, options, tuple(members))
    return definitions


def _one_frame_per_file(stream):
    """Whether every output time of ``stream`` opens a file of its own (MPAS mpas_stream_manager.F:4136-4201)."""
    output = stream.options.get('output_interval', 'none')
    if output in ('none', 'initial_only', 'final_only'):
        return output == 'initial_only'
    bucket = stream.options.get('filename_interval')
    return bucket in (None, 'output_interval', output)


def _ready_now():
    return None


def _download_slabs(shape, itemsize, max_bytes):
    """Select contiguous host ranges in C order, each fitting the device scratch."""
    trailing_bytes = itemsize
    for axis in range(len(shape) - 1, -1, -1):
        if shape[axis] * trailing_bytes > max_bytes:
            width = max_bytes // trailing_bytes
            for prefix in np.ndindex(shape[:axis]):
                for first in range(0, shape[axis], width):
                    yield (*prefix, slice(first, min(shape[axis], first + width)))
            return
        trailing_bytes *= shape[axis]
    yield (...,)


#: Receipt bookkeeping shared by every writer of the process (tiny critical sections; no file byte depends on it).
_STAGE_LOCK = threading.Lock()
_ASSEMBLY_STAGE = threading.local()


def _host_memory_available():
    """Bytes of host memory a new allocation can take now (/proc/meminfo MemAvailable); None when unknown."""
    try:
        with open('/proc/meminfo', encoding='ascii') as handle:
            for line in handle:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _frame_words_bytes(snapshot):
    """Host bytes of a captured frame's field words."""
    return int(sum(np.asarray(item.values).nbytes for item in snapshot.values()
                   if isinstance(item, HistoryField)))


def _wire_dtype(dtype):
    """The integer view that moves a field's words untouched (None: move the dtype itself)."""
    dtype = np.dtype(dtype)
    return {4: np.uint32, 8: np.uint64}.get(dtype.itemsize) if dtype.kind == 'f' else None


class _FailedStartReflectivity:
    """The f000 reflectivity could not start: the frame keeps its placeholder and the receipt says why."""

    def __init__(self, error):
        self.error = error

    def apply(self, snapshot, field_type):
        return {'applied': False, 'reason': f'start reflectivity not formed: {self.error!r}'}


#: Fields every microphysics slot forms only on a step whose ``StepFlags.diagnostics`` is set (native's ``l_diags``);
#: between those steps the pools hold the last formed words.  The isobaric relative humidities (``relhum_*``) read
#: ``relhum``, so they count with it.
ALARM_FIELDS = frozenset(('refl10cm', 'refl10cm_max', 'refl10cm_1km', 'refl10cm_1km_max', 'relhum'))
#: Running maxima that sample a reflectivity once a step, and the field each one samples.
REFLECTIVITY_MAXIMA = {'refl10cm_1km_max': 'refl10cm_1km', 'refl10cm_compref_max': 'refl10cm_max',
                       'wind02_max': 'refl10cm', 'wind02_integral_max': 'refl10cm'}
#: The sampled fields a scheme forms on every step without the flag (TEMPO's 3-D reflectivity, NSSL's 1 km one).
FORMED_EVERY_STEP = {'mp_tempo': frozenset(('refl10cm',)), 'mp_nssl2m': frozenset(('refl10cm_1km',))}
#: The running maxima a scheme samples from the levels around 1 km alone (thompson_low_reflectivity,
#: wsm6_low_reflectivity), at a small part of the whole column's cost, on a step without the flag.  The fork's 0-2 km
#: winds read the reflectivity at 1 km only.
FORMED_AT_1KM = {scheme: frozenset(('refl10cm_1km_max', 'wind02_max', 'wind02_integral_max'))
                 for scheme in ('mp_thompson', 'mp_thompson_aerosols', 'mp_wsm6')}
#: Schemes with a simulated reflectivity at all.
REFLECTIVITY_SCHEMES = frozenset(('mp_thompson', 'mp_thompson_aerosols', 'mp_wsm6', 'mp_tempo', 'mp_nssl2m'))
#: Output streams that carry a run's state to its continuation or an analysis, never forecast output.
STATE_STREAMS = frozenset(('restart', 'da_state'))


def is_state_stream(name, stream):
    """A stream that carries state to a continuation or an analysis: its own schedule, never the history's."""
    return name in STATE_STREAMS or 'input' in stream.options.get('type', '').split(';')


class _HistoryClock:
    """``--history-from-minutes``: every forecast output stream starts at that lead, restart and analysis streams keep
    their own alarms.

    THE BREAKAGE THIS FIXES: only ``output`` and ``diagnostics`` were delayed, so a radar stream, the site's radar
    columns, the gravity-wave stream and any stream a user names were written from hour 0, through the spin-up hours
    the option exists to leave out.  Each stream's period counts from the first written lead, as history's always did.
    The radar columns keep their marks (whole multiples of their period from the start, forecast_start.radar_marks).
    """

    def __init__(self, base, streams, contract, start, initial, final, control,
                 packages, first_minutes):
        if not np.isfinite(first_minutes) or first_minutes < 0:
            raise ValueError('history start must be a finite nonnegative lead minute')
        self.base = base
        self.first = initial + timedelta(minutes=first_minutes)
        self.starts, selected = {}, {}
        for name, stream in streams.items():
            if 'output' not in stream.options.get('type', '').split(';') or is_state_stream(name, stream):
                continue
            first = self.first
            if name == 'radar':
                from ..forecast_start import first_radar_mark
                first = first_radar_mark(initial, first_minutes, stream.interval('output'))
            self.starts[name] = first
            selected[name] = replace(stream, options={**stream.options,
                                     'reference_time': first.strftime('%Y-%m-%d_%H:%M:%S.%f')})
        self.selected = selected
        self.history = contract.alarms(selected, start, initial, final, control, packages)

    def due(self, name, when, direction='output'):
        if name in self.selected and direction == 'output':
            return when >= self.starts[name] and self.history.due(name, when, direction)
        return self.base.due(name, when, direction)

    def reset(self, name, when, direction='output'):
        if name in self.selected and direction == 'output':
            if when >= self.starts[name]:
                self.history.reset(name, when, direction)
        else:
            self.base.reset(name, when, direction)


class PhysicsStreams(NativePoolStreams):
    """Snapshot selected pool words, then encode away from the forecast thread.

    One outstanding frame bounds memory. A single worker preserves append
    order and uses independent Rust processes for NetCDF, so no libnetcdf
    thread-safety assumption crosses into the CUDA driver. Errors propagate
    before the next capture and on close. Restart timestamps follow durable
    file publication. No live device/host pool view reaches the worker.
    """

    #: Names of the streams the last output event wrote (windows_closed).
    last_written = frozenset()

    def __init__(self, session, streams, output, *, final_time, alarms=None, diagnostics=None,
                 contract=None, history_from_minutes=0.0):
        """``contract``: the stream contract to write with; None takes the session's route row's
        (route_table.stream_contract of ``session.config``; MPAS-A v8.4.2's when it names none)."""
        from .route_table import stream_contract
        contract = contract if contract is not None else stream_contract(getattr(session, 'config', None))
        from . import history_static
        history_static.mode()  # a misspelt WOOF_HEX_HISTORY_STATIC_ONCE is refused before any file is written
        from .. import history_compression
        history_compression.note_physics_mode(getattr(getattr(session, 'config', None), 'mode', None))
        self.session = session
        # Correct mode sets this (runtime_v842): the initial frame's surface-layer
        # diagnostics come from the first physics call (woof.hex.f000_first_call);
        # exact mode writes native's.
        # The held f000 frame's reflectivity, formed from its start state beside step 1 (tempo_refl_v303), and
        # the side thread that compiles its module from the moment the frame will be held.
        # The run's applied fork corrections (runtime_v842 sets them before it holds the frame): the f000
        # reflectivity is formed with the snow moments the forecast hours use (tempo_refl_v303 REFL_CORRECTIONS).
        self.fork_corrections = ()
        self._f000_reflectivity = None
        self._f000_warm = None
        self.first_frame_from_first_call = False
        self._held_first = None
        self.first_frame_receipt = None
        self.diagnostics = diagnostics
        produced = () if diagnostics is None else diagnostics.produced
        self.missing = output_inventory(streams, session.layout, produced=produced)
        # Native only registers fields allocated by active Registry packages.
        # An allocated field requested by an enabled output stream must also
        # have an actual writer. Dropping it would silently change the deck.
        active = {r['name'] for r in session.layout.fields}
        active.update(c for r in session.layout.fields for c in r['components'])
        unsupported = {s.name: [name for name in self.missing[s.name] if name in active]
                       for s in streams if 'output' in s.directions and s.output_interval != 'none'}
        unsupported = {name: fields for name, fields in unsupported.items() if fields}
        if unsupported:
            fields = '; '.join(f'{name}: {", ".join(fields)}' for name, fields in unsupported.items())
            raise ValueError(f'MPAS output fields lack computed authority: {fields}; '
                             'cannot omit active fields from an enabled output stream')
        definitions = output_definitions(streams, session.layout, self.missing,
                                         stream_type=contract.registry.Stream)
        super().__init__(session.native, session.layout, None, output,
                         stream_definitions=definitions, final_time=final_time,
                         alarms=alarms, contract=contract)
        self._file_attributes = {}
        source = next((s.input_file for s in streams if s.name == 'input'), None)
        if source is not None:
            header = inspect_stream(source, scratch=self.output/'stream-scratch')
            pinned = {} if contract.git_version is None else {'git_version': contract.git_version}
            self.attrs = global_attributes(session.layout, header,
                configs=getattr(session, 'output_config_snapshot', None), **pinned)
            # The run's TEMPO when it is not the RRFS pin (tempo_v303.output_attributes); none on a pinned run.
            self.attrs.update(getattr(session, 'output_extra_attributes', None) or {})
            self.field_attrs = input_field_attributes(session.layout, header,
                field_definition=contract.registry.field_definition)
        # Keep the native ID sequence, seeded by the run instead of the host
        # clock. Use the input header's global grid sizes, not a rank's local
        # partition. No output directory, PID, or order of mapping insertion.
        dimensions = header['dimensions'] if source is not None else session.layout.dimensions
        identity = json.dumps([self.start.isoformat(), dimensions, self.attrs],
                              sort_keys=True, separators=(',', ':'), default=str).encode()
        seed = int.from_bytes(hashlib.sha256(identity).digest()[:4], 'big')
        self.file_ids = NativeFileIds(seed)
        # Outside exact mode the file names the program that wrote it, its command, length and physics mode in place of
        # the reference build's words. After the seed, so a file's id does not follow the command's spelling.
        from ..run_header import native_header
        if source is not None:
            self.attrs.update(native_header(getattr(session, 'config', None), start=self.start, final=self.final))
        self.metadata_receipt = dict(file_id_seed=seed,
                                     file_id_seed_source='SHA256/32 of start, dimensions and global attributes',
                                     file_id_algorithm='GNU/Linux rand, MPAS random_id.c')
        # mpas_atm_core.F:264-277: restarts retain the original CF epoch.
        # The written initial_time and the CF Time units; None when the init's initial_time is blank, which
        # native writes back blank (restart_v842.initial_time_or_blank). The stream alarms and filenames then
        # keep the clock start, native's own stream reference time (mpas_stream_manager.F:388-392).
        self.initial_time = self.initial
        if 'initial_time' in self.rows:
            row, _ = self.rows['initial_time']
            self.initial_time = initial_time_or_blank(
                self.native.get_text_field(row['pool'], row['pool_name'], level=1))
            if self.initial_time is not None:
                self.initial = self.initial_time
            if alarms is None:
                self.alarms = contract.alarms(self.streams, self.start, self.initial, self.final,
                                              self.control, self.layout.packages)
        if history_from_minutes:
            self.alarms = _HistoryClock(self.alarms, self.streams, contract, self.start,
                self.initial, self.final, self.control, self.layout.packages,
                history_from_minutes)
        # Frames encode side by side, each in its own rw_mpas_stream process (see ENCODE_WORKERS).
        # The pool is sized for the most frames a host may be given; ``frames_allowed`` bounds how many are in flight.
        self._executor = ThreadPoolExecutor(max_workers=max(self.ENCODE_WORKERS, self.FRAMES_IN_FLIGHT_MAX),
                                            thread_name_prefix='mpas-output')
        # Seconds by stage, summed over the run: 'forecast_thread' is what the step waited for, 'writer' is
        # background work.  Receipt only.
        self.stage_seconds = {'forecast_thread': {}, 'writer': {}}
        self._assembly_seconds = {}
        # The previous frame's completion (its files written and published); see _submit_encode.
        self._last_done = threading.Event()
        self._last_done.set()
        self._publish_after = {}
        # The forecast supplies a factory that snapshots this frame's deferred
        # device checks. Its returned validator runs before any file is encoded.
        self.output_validator = None
        # Download wait and owner assembly (several ranks) run on their own
        # worker, so frame N+1 is assembled while frame N encodes.
        self._assembler = ThreadPoolExecutor(max_workers=1, thread_name_prefix='mpas-output-assemble')
        # Frames in flight, oldest first: (encode future, receipt, host slot).
        self._inflight = deque()
        self._closed = False
        # Pinned writer-owned host storage, one set per frame in flight. A
        # second set is allocated only when a frame arrives while the previous
        # one is still being written (FRAMES_IN_FLIGHT bounds memory).
        self._host_sets = [{}]
        self._host_storage = self._host_sets[0]
        # Asynchronous frame capture (_capture): the writer thread waits for a
        # frame's download, never the forecast thread.
        self._copy_stream = None
        self.capture_receipt = dict(mode='asynchronous download, waited on by the writer thread',
                                    staged_frames=0, in_stream_frames=0, staging_bytes_max=0)
        # History streams write the fields that never change in their first file only (history_static): the first
        # target of each stream, and each later frame's omissions by (step, stream), decided on the forecast thread.
        self._static_first = {}
        self._static_omit = {}
        self._capture_skip = frozenset()
        if diagnostics is not None:
            diagnostics.bind(self)

    def current_time(self, *, step, dt):
        """Use the ported clock's committed time at the stream boundary."""
        clock = getattr(self.native, 'clock_state', None)
        if clock is not None:
            return _date(clock.current_time.stamp())
        return self.start + timedelta(seconds=step * dt)

    def required(self, when):
        """MPAS mpas_atm_core.F:675-701: poll without resetting an alarm.

        Running maxima no longer force a publication every step: on a step
        without a due stream the forecast defers the update to the next
        step's outer-physics synchronize of the same state (see
        ResidentOutputDiagnostics.defer), which costs no host round trip.
        """
        return any('output' in s.options['type'].split(';') and
                   self.stream_fields(s) and
                   self.alarms.due(name, when) for name, s in self.streams.items())

    def _alarm_field_plan(self):
        """(streams that write an alarm field, whether a maximum samples a whole column every step, or 1 km alone)."""
        plan = getattr(self, '_alarm_plan', None)
        if plan is None:
            scheme = str((getattr(getattr(self.session, 'config', None), 'selectors', None) or {})
                         .get('microphysics', 'off'))
            formed = FORMED_EVERY_STEP.get(scheme, frozenset())
            low, readers, sampled = FORMED_AT_1KM.get(scheme, frozenset()), [], set()
            for name, stream in self.streams.items():
                if ('output' not in stream.options['type'].split(';')
                        or (stream.interval('output') == 'none' and 'output_timelevels' not in stream.options)):
                    continue
                fields = self.stream_fields(stream)
                if any(field in ALARM_FIELDS or field.startswith('relhum_') for field in fields):
                    readers.append(name)
                if scheme in REFLECTIVITY_SCHEMES and not is_state_stream(name, stream):
                    sampled.update(field for field, source in REFLECTIVITY_MAXIMA.items()
                                   if field in fields and source not in formed)
            plan = self._alarm_plan = (tuple(readers), bool(sampled - low), bool(sampled & low))
        return plan

    def scheme_diagnostics_due(self, when):
        """Whether the step ending at ``when`` must form the microphysics' alarm fields (``ALARM_FIELDS``).

        True when any stream that writes one is due then, whatever its name, period or phase (``--history-from-minutes``
        moves the phase), and on every step while a stream writes a running maximum of a reflectivity the scheme forms
        only on the flag: a maximum sampled only at output times is the instantaneous value under another name.
        A maximum the scheme samples from the levels around 1 km (``FORMED_AT_1KM``) needs no flag.
        Alarm inspection only: nothing is reset.
        """
        readers, sampled, _ = self._alarm_field_plan()
        if sampled:
            return True
        # A millisecond of slack: the end of the step is predicted from a stamp rounded to a microsecond.
        when = max(when, min(when + timedelta(milliseconds=1), self.final))
        return any(self.alarms.due(name, when) for name in readers)

    def reflectivity_1km_sampled(self):
        """Whether the steps between files sample the 1 km reflectivity for a stream that writes its maximum."""
        return self._alarm_field_plan()[2]

    def window_owner(self, field):
        """The stream whose files close the window of a running maximum, mean or accumulation (None: no stream does).

        ``diagnostics`` when it writes the field, else the writing stream with the longest period.  THE BREAKAGE THIS
        FIXES: every stream that wrote such a field emptied it, so a 5-minute stream beside 15-minute diagnostics left
        each diagnostics file the last five minutes of its updraft helicity, winds and precipitation, and the two
        files of one time disagreed with a run that wrote the 15-minute files alone.  A stream that is not the owner
        writes the window so far.  Restart and analysis streams, and the radar columns, close nothing.
        """
        owners = self.__dict__.setdefault('_window_owners', {})
        if field not in owners:
            from ..streams_v842 import interval_seconds
            carriers = []
            for name, stream in self.streams.items():
                if ('output' not in stream.options.get('type', '').split(';') or name == 'radar'
                        or is_state_stream(name, stream) or field not in self.stream_fields(stream)):
                    continue
                every = stream.interval('output')
                period = float('inf') if every[:1].isdigit() and interval_seconds(every) is None else (
                    interval_seconds(every) or 0.0)   # a calendar interval is the longest, a single write the shortest
                carriers.append((name == 'diagnostics' and period > 0.0, period, name))
            owners[field] = max(carriers)[2] if carriers else None
        return owners[field]

    def windows_closed(self, fields):
        """The ``fields`` whose window the last ``write`` closed; one no stream writes follows ``diagnostics``."""
        return tuple(name for name in fields if (self.window_owner(name) or 'diagnostics') in self.last_written)

    def stream_fields(self, stream):
        """``stream.fields(self.layout.packages, streams=self.streams)``, expanded once (StreamFieldCache)."""
        cache = getattr(self, '_stream_field_cache', None)
        if cache is None:
            cache = self._stream_field_cache = StreamFieldCache()
        return cache.fields(self.streams, self.layout.packages, stream)

    def _snapshot(self, selected):
        """The frame's host words, complete on return (the synchronous contract).

        Subclasses that override this (the MPAS LTS class executor) keep the
        forecast-thread capture; ``write`` sends everyone else through
        ``_capture``, with the download wait and ``_assemble`` on the writer thread.
        """
        local, ready = self._capture(selected)
        ready()
        return self._assemble(local)

    def _assemble(self, local):
        """The written frame from this process's captured words (one card: unchanged)."""
        return local

    def _capture(self, selected):
        """Capture the frame's words without waiting for their download.

        Returns ``(snapshot, ready)``: ``ready()`` blocks until every host array
        in ``snapshot`` holds its words. Resident buffers move as integer words
        (every floating word kept, NaN payloads included) into pinned
        writer-owned host storage, queued on the device and waited on by
        ``ready``:

        * staged (the card has room): one device copy of the frame on the step
          stream into a staging block held only until the download lands, then
          the download on a separate copy stream ordered after it by an event,
          so the next steps' kernels overlap the download;
        * in stream (no room for the frame twice): the download queued on the
          step stream itself, so later kernels wait for it on the device, never
          on the host, and no frame-sized block is held.

        Either way the forecast may mutate its pools as soon as this returns.
        THE BREAKAGE THIS PREVENTS: the blocking pinned download of every frame
        (1.6 GB of history plus diag at 60 km) held the step thread 0.31 s per
        frame on one card and about 0.6 s on two (MPAS-ROUTE-SPEED-2026-10-24),
        where the WOOF-ArWen route captures in the background.
        Never publish resident values through native.put_field.
        """
        storage, result, queued, host_copies = {}, {}, [], []
        stage = self._capture_stage if self._capture_stage is not None else {}
        views = getattr(self.session, 'device_pools', None)
        resident = views is not None and getattr(views, 'resident', False)
        cp = getattr(views, 'cp', None) if views is not None else None
        # A queued download needs a real device array (a CPU stand-in has no streams).
        device_array = getattr(cp, 'ndarray', None)
        # Fields no stream of this frame writes (history_static: the stream's first file holds them).
        skip = getattr(self, '_capture_skip', frozenset())
        for name in dict.fromkeys(n for s in selected for n in self.stream_fields(s)):
            if name in ('xtime', 'initial_time') or name in skip:
                continue
            row, component = self.rows[name]
            pool, field = row['pool'], row['pool_name']
            if row['kind'] == 'character':
                result[name] = self.native.get_text_field(pool, field, level=1)
                continue
            key = pool, field
            dims = tuple(row['dimensions'])
            expected = tuple(self.layout.dimensions[d] for d in dims)
            if key not in storage:
                began = perf_counter()
                diagnostic = (None if self.diagnostics is None or name == 'Time' else
                              self.diagnostics.field(pool, field))
                device = diagnostic
                lazy = resident and shared_card_memory() and hasattr(views, 'resident_field')
                if device is None and lazy and name != 'Time':
                    device = views.resident_field(pool, field, level=1)
                if diagnostic is not None or device is not None or (resident and name != 'Time' and not lazy):
                    # The resident provider caches owned buffers. Request its
                    # normal view, not a conflicting full/dummy allocation.
                    previous = views.level
                    try:
                        views.level = 1
                        if device is None:
                            device = views.field(pool, field)
                        slices = tuple(slice(0, size) for size in expected)
                        device = device[slices]
                        if hasattr(cp, 'cuda'):
                            # Pinned writer-owned storage, reused; _drain
                            # completed the previous frame before any reuse.
                            host = self._host_storage.get(key)
                            if host is None:
                                from ..turbo_controls import fwd_speed_enabled as _fwd_pin
                                if _fwd_pin():
                                    # Sub-allocate from 64 MiB pinned slabs to avoid ~220 cudaHostAlloc syscalls (~750ms)!
                                    _nbytes = int(device.nbytes)
                                    _aligned = (_nbytes + 63) & ~63
                                    _slabs = getattr(self, '_pinned_slabs', None)
                                    if _slabs is None:
                                        _slabs = self._pinned_slabs = []
                                    if not _slabs or _slabs[-1][1] + _aligned > _slabs[-1][2]:
                                        _slab_sz = max(64 * 1024 * 1024, _aligned)
                                        _slabs.append([cp.cuda.alloc_pinned_memory(_slab_sz), 0, _slab_sz])
                                    _slab = _slabs[-1]
                                    _off = _slab[1]
                                    _slab[1] = _off + _aligned
                                    host = np.ndarray(device.shape, dtype=device.dtype,
                                                      buffer=_slab[0], offset=_off, order='C')
                                else:
                                    owner = cp.cuda.alloc_pinned_memory(device.nbytes)
                                    host = np.ndarray(device.shape, dtype=device.dtype,
                                                      buffer=owner, order='C')
                                self._host_storage[key] = host
                            if host.shape != device.shape or host.dtype != device.dtype:
                                raise ValueError(f'{pool}.{field}: resident output layout changed')
                            wire_dtype = _wire_dtype(device.dtype)
                            wire = device.view(wire_dtype) if wire_dtype is not None else device
                            target = host.view(wire_dtype) if wire_dtype is not None else host
                            if device_array is not None and isinstance(wire, device_array):
                                queued.append((wire, target))
                            else:
                                wire.get(out=target, blocking=True)
                        elif device.dtype.itemsize == 4:
                            host = device.view(cp.uint32).get(order='C').view(device.dtype)
                        else:
                            host = device.get(order='C')
                        views.transfers['publication_download_bytes'] += host.nbytes
                    finally:
                        views.level = previous
                    stage['device_fields'] = stage.get('device_fields', 0.0) + perf_counter() - began
                else:
                    host = self._host_field(pool, field, expected, host_copies)
                    stage['host_fields'] = stage.get('host_fields', 0.0) + perf_counter() - began
                    stage['host_field_bytes'] = stage.get('host_field_bytes', 0) + host.nbytes
                if host.shape != expected:
                    raise ValueError(f'{pool}.{field}: output shape {host.shape} != {expected}')
                storage[key] = host
            value = storage[key]
            if component is not None:
                value, dims = value[component], dims[1:]
                if not (value.flags.c_contiguous or value.flags.f_contiguous):
                    # One constituent of a field kept in the storage's order: its own contiguous words.
                    value = np.ascontiguousarray(value)
            attrs = dict(self.field_attrs.get(name, {}))
            if name == 'Time':
                attrs['units'] = time_units(getattr(self, 'initial_time', self.initial))
            result[name] = HistoryField(value, dims, attrs)
        if host_copies:
            # Complete before this returns: the forecast may change its pools as soon as it does.
            began = perf_counter()
            self._copy_host_fields(host_copies)
            stage['host_fields'] = stage.get('host_fields', 0.0) + perf_counter() - began
        if not queued:
            return result, _ready_now
        began = perf_counter()
        ready = self._queue_download(cp, queued)
        stage['queue_download'] = stage.get('queue_download', 0.0) + perf_counter() - began
        return result, ready

    #: Threads that copy a frame's host fields side by side on the forecast thread's time (``_copy_host_fields``).
    HOST_COPY_THREADS = 8

    def _host_field(self, pool, field, expected, copies):
        """The frame's words of a field the card does not hold: writer-owned storage, filled by ``_copy_host_fields``.

        THE COST THIS REMOVES (24 km globe, 2026-11-25): every frame, on the forecast thread, each such field
        (the mesh, and any field with no device binding yet) was copied whole by ``get_field`` and then its owned
        extent was copied again into fresh memory, one field after another: 0.7 s a frame per rank on 8 cards,
        2.7 s on 2.  The live storage is now read once (``field_storage``), straight into this slot's reused
        storage, several fields at a time, and in the storage's own memory order: the framework keeps its fields
        column-major, and copying one into row-major storage walks memory a word at a time (606 MB of such fields
        a frame at 60 km took 0.75 s on 8 threads), where the same order is whole runs of words.  The array has
        the shape and the words the two copies gave; only its memory order is the storage's, and the stream
        bridge, which permutes named axes anyway, reads it as it lies (``restart_v842.write_stream``).  A backend
        without ``field_storage`` keeps the two copies.
        """
        slices = tuple(slice(0, size) for size in expected)
        live = getattr(self.native, 'field_storage', None)
        if live is None:
            return self.native.get_field(pool, field, level=1)[slices].copy()
        whole = live(pool, field, level=1)
        source = whole[slices]
        order = 'F' if source.ndim > 1 and whole.flags.f_contiguous and not whole.flags.c_contiguous else 'C'
        key = ('host', pool, field)
        target = self._host_storage.get(key)
        if (target is None or target.shape != source.shape or target.dtype != source.dtype
                or target.flags.f_contiguous != (order == 'F' or source.ndim < 2)):
            target = self._host_storage[key] = np.empty(source.shape, dtype=source.dtype, order=order)
        copies.append((target, source))
        return target

    def _copy_host_fields(self, copies):
        """Fill every (target, source) pair; several at a time when there is enough to share out."""
        workers = min(self.HOST_COPY_THREADS, usable_cores(), len(copies))
        if workers < 2 or sum(target.nbytes for target, _ in copies) < (8 << 20):
            for target, source in copies:
                np.copyto(target, source)
            return
        pool = getattr(self, '_host_copy_pool', None)
        if pool is None:
            pool = self._host_copy_pool = ThreadPoolExecutor(max_workers=self.HOST_COPY_THREADS,
                                                             thread_name_prefix='mpas-output-host')
        # Largest first; numpy copies outside the GIL.  Every copy is waited for, and the first error is raised.
        ordered = sorted(copies, key=lambda pair: -pair[0].nbytes)
        for future in [pool.submit(np.copyto, target, source) for target, source in ordered]:
            future.result()

    #: A subclass that overrides ``_snapshot`` (its synchronous frames) but takes the writer-thread path for every
    #: other frame (the MPAS LTS class executor, ``lts_v842``) sets this and overrides ``_assemble_captured``.
    WRITER_THREAD_CAPTURE = False

    #: Frames written at once (each holds its own pinned host storage). THE BREAKAGE THIS PREVENTS: with one
    #: frame in flight, a 60 km frame on 2 cards (owner assembly ~0.7 s plus a 3.6-4.6 s encode) outlasted the
    #: 3.6 s between hourly frames, so the next frame's step waited 1.2 s for the writer
    #: (MPAS-ROUTE-SPEED-2026-10-24, frame-async 2-card arm).
    FRAMES_IN_FLIGHT = 2

    #: Frames encoded at once.  THE COST THIS REMOVES (30 km globe over 4 cards, reference system box, 2026-10-27): one
    #: rw_mpas_stream process encodes a frame on one core (netCDF-C), 24-36 s for a 30 km history frame against
    #: ~23 s of stepping per forecast hour, so frames queued behind one encoder and the run waited 40-63 s after
    #: its last step.  Each frame is its own process now, up to FRAMES_IN_FLIGHT at once; a frame that appends to
    #: a file (or writes a restart) waits for every earlier frame, each file's id is drawn in frame order on the
    #: forecast thread, and frames are published (durable marker, history-ready.jsonl) in frame order.
    ENCODE_WORKERS = FRAMES_IN_FLIGHT

    #: The most frames in flight a large host is given (``frames_allowed``).  THE COST THIS REMOVES (24 km globe
    #: over 8 cards, 192 cores, 2026-11-25): a history frame took 36-45 s to encode and one fell due every 13 s, so
    #: with two in flight the forecast waited on its writer 63.5 s of a 6 h run (wait_seconds 14.1, 5.7, 18.8, 3.8,
    #: 21.1), 81.6 s of history in a 115 s integration, on a host with 190 idle cores and 1.8 TB of free memory.
    #: The queue stays bounded and the forecast still waits when it is full; the bound now follows the host.
    FRAMES_IN_FLIGHT_MAX = 8
    #: Cores a frame in flight is counted as needing (its assembly, raw handoff and encode run on several).
    FRAMES_IN_FLIGHT_CORES = 8
    #: A further frame in flight needs this many times its words free in host memory (its pinned or assembled
    #: words, the raw handoff, the encoder's prepared batch), and may take no more than this share of what is free.
    FRAMES_IN_FLIGHT_COPIES = 3
    FRAMES_IN_FLIGHT_MEMORY_SHARE = 0.5

    #: Host bytes of one frame in flight on this process (the captured words, or the assembled global frame on
    #: the rank that writes), measured from the frames themselves; 0 until the first frame.
    _frame_bytes = 0
    frames_in_flight_max = 0
    #: The forecast-thread seconds of the capture in progress (``write`` sets a dict; receipt only).
    _capture_stage = None

    #: Device memory a staged frame leaves free (bytes, or a fraction of the card, whichever is larger):
    #: the staging block is transient, but it must not take the room a physics slot's peak needs.
    STAGING_RESERVE_BYTES = 2 << 30
    STAGING_RESERVE_FRACTION = 0.10
    # Slicing off the regional dummy cell leaves a gap between levels.
    # Pack these fields into one small slab on the step stream, so a
    # constituent group cannot allocate a second full field during capture.
    DOWNLOAD_SLAB_BYTES = 16 << 20

    def _queue_ordered_download(self, cp, queued, stream):
        max_bytes = min(self.DOWNLOAD_SLAB_BYTES, max(
            (wire.nbytes for wire, _ in queued if not wire.flags.c_contiguous), default=0))
        scratch = cp.empty(max_bytes, dtype=cp.uint8) if max_bytes else None
        for wire, target in queued:
            if not wire.nbytes:
                continue
            if wire.flags.c_contiguous:
                cp.cuda.runtime.memcpyAsync(target.ctypes.data, wire.data.ptr, wire.nbytes,
                                            cp.cuda.runtime.memcpyDeviceToHost, stream.ptr)
                continue
            for selection in _download_slabs(wire.shape, wire.dtype.itemsize, max_bytes):
                output = target[selection]
                source = scratch[:output.nbytes].view(wire.dtype).reshape(output.shape)
                source[...] = wire[selection]
                cp.cuda.runtime.memcpyAsync(output.ctypes.data, source.data.ptr, output.nbytes,
                                            cp.cuda.runtime.memcpyDeviceToHost, stream.ptr)
        done = cp.cuda.Event(disable_timing=True)
        done.record(stream)
        held = [scratch]

        def ready():
            done.synchronize()
            held.clear()

        return ready

    def _queue_download(self, cp, queued):
        """Queue the frame's downloads; return the writer's wait (see ``_capture``)."""
        step_stream = cp.cuda.get_current_stream()
        align = 512
        sizes = [-(-wire.nbytes // align) * align for wire, _ in queued]
        total = int(sum(sizes))
        block = None
        free, card = cp.cuda.runtime.memGetInfo()
        pool = cp.get_default_memory_pool()
        reserve = max(self.STAGING_RESERVE_BYTES, int(self.STAGING_RESERVE_FRACTION * card))
        # A staged frame duplicates every exported field on the card until
        # its transfer finishes. Compact runs use the existing ordered D2H
        # path into pinned host storage, with no extra device frame. The
        # stream event still fences publication before those words are read.
        if (os.environ.get('WOOF_HEX_HISTORY_DEVICE_STAGE', '1') != '0'
                and not shared_card_memory() and free + pool.free_bytes() - total >= reserve):
            try:
                block = cp.empty(total, dtype=cp.uint8)
            except cp.cuda.memory.OutOfMemoryError:
                block = None
        if block is None:
            self.capture_receipt['in_stream_frames'] += 1
            return self._queue_ordered_download(cp, queued, step_stream)
        offset, staged = 0, []
        for (wire, target), size in zip(queued, sizes):
            stage = block[offset:offset + wire.nbytes].view(wire.dtype).reshape(wire.shape)
            stage[...] = wire
            staged.append((stage, target))
            offset += size
        copied = cp.cuda.Event(disable_timing=True)
        copied.record(step_stream)
        if self._copy_stream is None:
            self._copy_stream = cp.cuda.Stream(non_blocking=True)
        stream = self._copy_stream
        stream.wait_event(copied)
        for stage, target in staged:
            cp.cuda.runtime.memcpyAsync(target.ctypes.data, stage.data.ptr, stage.nbytes,
                                        cp.cuda.runtime.memcpyDeviceToHost, stream.ptr)
        done = cp.cuda.Event(disable_timing=True)
        done.record(stream)
        self.capture_receipt['staged_frames'] += 1
        self.capture_receipt['staging_bytes_max'] = max(self.capture_receipt['staging_bytes_max'], total)
        held = [block, staged]

        def ready():
            done.synchronize()
            # The staging block goes back to the pool only once its download landed.
            held.clear()

        return ready

    def _read_first_call(self, names):
        """Fresh host copies of the first call's fields (never the writer's pinned storage)."""
        views = getattr(self.session, 'device_pools', None)
        resident = views is not None and getattr(views, 'resident', False)
        values = {}
        for name in names:
            if name not in self.rows:
                continue
            row, component = self.rows[name]
            if row['kind'] == 'character' or component is not None:
                continue
            pool, field = row['pool'], row['pool_name']
            expected = tuple(self.layout.dimensions[d] for d in row['dimensions'])
            slices = tuple(slice(0, size) for size in expected)
            diagnostic = None if self.diagnostics is None else self.diagnostics.field(pool, field)
            device = diagnostic
            lazy = resident and shared_card_memory() and hasattr(views, 'resident_field')
            if device is None and lazy:
                device = views.resident_field(pool, field, level=1)
            if device is not None or (resident and not lazy):
                previous = views.level
                try:
                    views.level = 1
                    device = device if device is not None else views.field(pool, field)
                    host = device[slices].get(order='C') if hasattr(device, 'get') else np.asarray(device[slices])
                finally:
                    views.level = previous
            else:
                host = np.array(self.native.get_field(pool, field, level=1)[slices], copy=True, order='C')
            values[name] = host
        return values

    def complete_first_frame(self):
        """After step 1: complete the held initial frame from the first call, then publish it."""
        held, self._held_first = self._held_first, None
        if held is None:
            return None
        jobs, snapshot, when, step, receipt, extras, slot = held
        from .. import f000_first_call as first
        fields = {name: snapshot[name] for name in first.MPAS_FIELDS if name in snapshot}
        arrays = {name: np.asarray(item.values) for name, item in fields.items()}
        call = self._read_first_call(tuple(arrays)) if self.first_frame_from_first_call else None
        record = first.complete_start_frame(arrays, call, analysis=first.MPAS_ANALYSIS,
                                            placeholders=first.MPAS_PLACEHOLDERS, humidity=first.MPAS_HUMIDITY)
        notes = {}
        if self.first_frame_from_first_call and all(name in snapshot for name in
                                                    ('t2m', 'theta', 'pressure', 'surface_pressure')):
            # The start's 2 m fields are the source's surface; f000 takes the model's own first diagnosis of the
            # start state (woof.hex.f000_first_call.two_metre_from_first_call, render-anywhere item 7), then the start's
            # own temperature at the model's ground where the start has one (two_metre_of_the_start). Correct mode
            # only. Every writer reaches this: one card, the LTS class split and same-host ranks (whose
            # _read_first_call gathers the global words on rank 0).
            for name in ('t2m', 'q2'):
                if name in snapshot and name not in arrays:
                    arrays[name] = np.asarray(snapshot[name].values)
                    fields[name] = snapshot[name]
            as_given = np.array(snapshot['t2m'].values, copy=True)
            record['two_metre_from_first_call'] = first.two_metre_from_first_call(
                arrays, call, temperature='t2m', humidity='q2' if 'q2' in arrays else None,
                theta=snapshot['theta'].values, pressure=snapshot['pressure'].values,
                surface_pressure=snapshot['surface_pressure'].values,
                skin=snapshot['skintemp'].values if 'skintemp' in snapshot else None,
                vapour=snapshot['qv'].values if 'qv' in snapshot else None)
            how = ("the first call's own diagnosis of the start state (two_metre_from_first_call)"
                   if record['two_metre_from_first_call']['applied'] else
                   'held to the model terrain (two_metre_at_model_terrain)')
            record.setdefault('fields', {})
            record['unchanged'] = [n for n in record.get('unchanged', []) if n not in ('t2m', 'q2')]
            for name in ('t2m', 'q2'):
                if name in arrays:
                    record['fields'][name] = {'how': how}
            own = first.two_metre_of_the_start(
                arrays, getattr(self, 'start_init', None), as_given, temperature='t2m',
                humidity='q2' if 'q2' in arrays else None, theta=snapshot['theta'].values,
                surface_pressure=snapshot['surface_pressure'].values, potential='th2m')
            record['two_metre_of_the_start'] = own
            notes = {'t2m': own['temperature'], 'th2m': own['temperature'], 'q2': own.get('humidity')}
            for name in ('t2m', 'th2m'):
                if own['applied'] and name in arrays:
                    record['fields'][name] = {'how': own['temperature']}
            print(first.hour_0_line(own, as_given.size), flush=True)
        for name in record.get('fields', {}):
            item = fields[name]
            attrs = {**item.attrs, 'hour_0': notes[name]} if notes.get(name) else item.attrs
            snapshot[name] = HistoryField(arrays[name], item.dimensions, attrs)
        self.first_frame_receipt = record
        receipt['f000_first_call_diagnostics'] = record
        pending, self._f000_reflectivity = self._f000_reflectivity, None
        if pending is not None:
            receipt['f000_reflectivity'] = pending.apply(snapshot, HistoryField)
        self._inflight.append((self._submit_encode(jobs, step, self._encode, jobs, snapshot, when, step, extras),
                               receipt, slot))
        return record

    @property
    def first_frame_from_first_call(self):
        return getattr(self, '_first_frame_from_first_call', False)

    @first_frame_from_first_call.setter
    def first_frame_from_first_call(self, value):
        self._first_frame_from_first_call = bool(value)
        if value and getattr(self, '_f000_warm', None) is None:
            # Correct mode will hold the f000 frame: compile its reflectivity module now, during setup.
            try:
                from .rrfs.tempo_refl_v303 import warm_start_reflectivity
                import cupy as cp
                self._f000_warm = warm_start_reflectivity(
                    self.layout.configs, int(self.layout.dimensions['nVertLevels']), device=cp.cuda.Device().id,
                    corrections=getattr(self, 'fork_corrections', ()))
                if self._f000_warm is None:
                    # WSM6's start-radar unit (wsm6_refl_start_v842) is its own compile: here, not at the f000 write.
                    from .wsm6_refl_start_v842 import warm_start_reflectivity as warm_wsm6
                    self._f000_warm = warm_wsm6(self.layout.configs, int(self.layout.dimensions['nVertLevels']),
                                                device=cp.cuda.Device().id)
            except Exception:
                self._f000_warm = None

    def _start_reflectivity(self, snapshot):
        """Start forming the held f000 frame's reflectivity from its own start state (None: nothing to form).

        THE BREAKAGE THIS ENDS: the start frame is written before any microphysics, so its refl10cm,
        refl10cm_max and refl10cm_1km were the zero placeholder on every start, an IAU analysis start full of
        rain included (hrrrv5 state analysis, Vermont 2023-07-10: the 10:15 analysis map was empty and unscorable).
        Correct mode only (the frame is held only there); a failure is named in the receipt, never the run's.
        """
        try:
            from .rrfs.tempo_refl_v303 import start_frame_reflectivity
            from .thompson_refl_start_v842 import start_frame_reflectivity as thompson_start
            from .wsm6_refl_start_v842 import start_frame_reflectivity as wsm6_start
            views = getattr(self.session, 'device_pools', None)
            cp = getattr(views, 'cp', None)
            if cp is None:
                import cupy as cp
            device = cp.cuda.Device().id
            # TEMPO (the RRFS suites), else Thompson (convection_permitting, hrrr-like-aerosol), else WSM6
            # (mesoscale_reference): the same breakage on the MPAS-A suites' routes, whose start frame showed
            # "No values to plot" over the first guess's own rain (hex-meshes-sources review, 2026-10-29).
            pending = start_frame_reflectivity(self.layout.configs, snapshot, device=device,
                                               corrections=getattr(self, 'fork_corrections', ()))
            if pending is None:
                pending = thompson_start(self.layout.configs, snapshot, device=device)
            if pending is None and str(self.layout.configs.get('config_microp_scheme', '')).strip() == 'mp_wsm6':
                pending = wsm6_start(self.layout.configs, snapshot, device=device,
                                     constants=None if views is None else views['constants'])
            return pending
        except Exception as error:
            return _FailedStartReflectivity(error)

    def _release_first_frame(self):
        """No first call will come (no step, or the run stopped): publish the frame as captured."""
        if self._held_first is not None:
            enabled, self.first_frame_from_first_call = self.first_frame_from_first_call, False
            try:
                self.complete_first_frame()
            finally:
                self.first_frame_from_first_call = enabled

    def _drain(self, keep=0):
        """Finish frames until at most ``keep`` are in flight (errors propagate here)."""
        if self._held_first is not None:
            self._release_first_frame()
        while self._inflight and (len(self._inflight) > keep or self._inflight[0][0].done()):
            future, receipt, _ = self._inflight.popleft()
            receipt.setdefault('streams', []).extend(future.result())
            receipt['output_stage_seconds'] = self.stage_receipt()

    def frames_allowed(self):
        """Frames that may be in flight now: FRAMES_IN_FLIGHT, and more where the host has the cores and memory.

        ``WOOF_HEX_HISTORY_FRAMES_IN_FLIGHT`` sets it outright (1 = each frame is finished before the next is
        captured).  Otherwise never fewer than FRAMES_IN_FLIGHT (the bound every host had), never more than
        FRAMES_IN_FLIGHT_MAX or one per FRAMES_IN_FLIGHT_CORES cores, and a frame beyond FRAMES_IN_FLIGHT only
        while free host memory holds it FRAMES_IN_FLIGHT_COPIES times within FRAMES_IN_FLIGHT_MEMORY_SHARE of
        what is free: a 64 GB workstation keeps two 60 km frames, a 192-core box takes eight 24 km ones.
        """
        explicit = os.environ.get('WOOF_HEX_HISTORY_FRAMES_IN_FLIGHT', '').strip()
        if explicit:
            return max(1, int(explicit))
        floor = self.FRAMES_IN_FLIGHT
        cap = min(self.FRAMES_IN_FLIGHT_MAX, usable_cores() // self.FRAMES_IN_FLIGHT_CORES)
        if cap <= floor or self._frame_bytes <= 0:
            return floor
        available = _host_memory_available()
        if available is None:
            return floor
        room = int(self.FRAMES_IN_FLIGHT_MEMORY_SHARE * available
                   // (self.FRAMES_IN_FLIGHT_COPIES * self._frame_bytes))
        return max(floor, min(cap, len(self._inflight) + room))

    def _free_slot(self):
        """A host storage set no frame in flight (or the held f000 frame) still reads."""
        self._drain(keep=self.frames_allowed() - 1)
        busy = {slot for _, _, slot in self._inflight}
        if self._held_first is not None:
            busy.add(self._held_first[-1])
        for slot in range(len(self._host_sets)):
            if slot not in busy:
                return slot
        self._host_sets.append({})
        return len(self._host_sets) - 1

    def write(self, *, step, dt, receipt):
        if self._closed:
            raise RuntimeError('MPAS output writer is closed')
        self.last_written = frozenset()
        when = self.current_time(step=step, dt=dt)
        phases = {}
        mark = perf_counter()
        if self.diagnostics is not None:
            self.diagnostics.before_write(step=step, when=when)
            receipt['output_diagnostics'] = self.diagnostics.receipt()
        phases['diagnostics'] = perf_counter() - mark
        selected = [s for name, s in self.streams.items()
                    if 'output' in s.options['type'].split(';') and
                    self.stream_fields(s) and
                    self.alarms.due(name, when)]
        from ..forecast_start import radar_selected
        selected = radar_selected(selected, self.alarms, when)
        if any(s.name == 'radar' for s in selected):
            from ..forecast_start import radar_slot
            if not radar_slot(self.output):
                selected = [s for s in selected if s.name != 'radar']
        if not selected:
            return False
        from ..forecast_start import radar_minutes, radar_clock
        minutes = radar_minutes(self.output)
        if minutes:
            radar_clock(self.output, step, dt,
                self.start.strftime('%Y-%m-%d_%H:%M:%S'), minutes,
                history=any(s.name == 'output' for s in selected))
        self._capture_skip = frozenset()
        omissions = self._static_omissions(selected, when)
        if omissions:
            listed = {}
            for s in selected:
                for n in self.stream_fields(s):
                    listed.setdefault(n, []).append(s.name)
            self._capture_skip = frozenset(n for n, owners in listed.items()
                                           if all(n in omissions.get(o, (frozenset(),))[0] for o in owners))
            for name, entry in omissions.items():
                self.__dict__.setdefault('_static_omit', {})[(step, name)] = entry
        self._last_capture_skip = self._capture_skip
        waiting = perf_counter()
        slot = self._free_slot()
        self._host_storage = self._host_sets[slot]
        started = perf_counter()
        held = (step == 0 and self.first_frame_from_first_call and not self.control.config_do_restart
                and all(s.name != 'restart' for s in selected))
        # A held f000 frame is completed on the forecast thread from the global
        # words (complete_first_frame), and a subclass that overrides _snapshot
        # keeps its own forecast-thread capture unless it sets
        # WRITER_THREAD_CAPTURE (its _assemble_captured then does that work).
        asynchronous = not held and (self.WRITER_THREAD_CAPTURE or
                                     type(self)._snapshot is PhysicsStreams._snapshot)
        self._capture_stage = {}
        try:
            if asynchronous:
                snapshot, ready = self._capture(selected)
            else:
                snapshot, ready = self._snapshot(selected), None
        except Exception as error:
            if all(s.name == 'radar' for s in selected):
                from ..forecast_start import radar_error
                radar_error(self.output, error)
                return False
            raise
        finally:
            self._capture_skip = frozenset()
        phases['slot_wait'] = started - waiting
        phases['capture'] = perf_counter() - started
        phases.update({'capture_' + name: value for name, value in self._capture_stage.items()})
        if not self._frame_bytes:
            self._frame_bytes = _frame_words_bytes(snapshot)
        mark = perf_counter()
        # Variables outside the Registry for the history stream (the suite route's chemistry), captured now.
        extras = (None if getattr(self, 'extra_history', None) is None
                  or not any(s.name in ('output', 'history') for s in selected) else self.extra_history())
        # Variables outside the Registry for the diagnostics stream (woof.hex.hailcast's hail fields), captured now,
        # before after_snapshot below restarts their window.  They ride the same extras to the encoder, which
        # hands each stream its own (extra_diagnostics_names).
        diag_extra = getattr(self, 'extra_diagnostics', None)
        if diag_extra is not None and any(s.name == 'diagnostics' for s in selected):
            words = diag_extra()
            if words:
                self.extra_diagnostics_names = frozenset(words) | getattr(self, 'extra_diagnostics_names', frozenset())
                extras = {**(extras or {}), **words}
        if self.diagnostics is not None:
            # Reset only after immutable capture, while this event's stream
            # alarms still ring (mpas_atm_core.F:877-910).
            if any(s.name != 'radar' for s in selected):
                self.diagnostics.after_snapshot()
            else:
                # Radar reads instantaneous columns. Resetting the history's
                # convective accumulators here would change its next frame.
                self.diagnostics._end_event()
        phases['extras_and_reset'] = perf_counter() - mark
        mark = perf_counter()
        jobs = []
        for stream in selected:
            target = (self.output / stream.filename(when, self.initial)).resolve()
            if not target.is_relative_to(self.output):
                raise ValueError(f'{stream.name}: filename escapes output directory')
            record = self.records.get(target, 0)
            # never_modify disallows preexisting files, but an open native
            # stream may append its own subsequent frames to the same file.
            publication = stream
            if record:
                publication = replace(stream, options={**stream.options, 'clobber_mode': 'append'})
            jobs.append((publication, target, record))
        if held:
            # Held until step 1's physics has run (complete_first_frame).
            self._held_first = (jobs, snapshot, when, step, receipt, extras, slot)
            self._f000_reflectivity = self._start_reflectivity(snapshot)
        else:
            if asynchronous:
                assembled = self._assembler.submit(self._timed_assembly, step, ready, snapshot)
                future = self._submit_encode(jobs, step, self._encode_assembled, assembled, jobs, when, step, extras)
            else:
                future = self._submit_encode(jobs, step, self._encode, jobs, snapshot, when, step, extras)
            self._inflight.append((future, receipt, slot))
        for stream, target, record in jobs:
            self.records[target] = record + 1
            self.alarms.reset(stream.name, when)
        phases['submit'] = perf_counter() - mark
        self.frames_in_flight_max = max(self.frames_in_flight_max, len(self._inflight))
        self._add_stage_seconds('forecast_thread', phases)
        # The writer's queue depth on the run's timeline (a progress line reads the last mark): frames in flight
        # against the bound, and how long this frame's step waited for a slot (the forecast waits only when full).
        try:
            from .. import time_ledger
            time_ledger.emit('forecast.output.history.queue', 'mark', attrs=dict(
                step=int(step), frames_in_flight=len(self._inflight), frames_allowed=int(self.frames_allowed()),
                slot_wait_seconds=round(float(started - waiting), 6),
                static_once_skipped=len(getattr(self, '_last_capture_skip', ()) or ())))
        except Exception:
            pass
        receipt['output_capture_mode'] = dict(self.capture_receipt)
        receipt.setdefault('output_capture', []).append(dict(step=step,
            seconds=perf_counter()-started, encoding='background Rust process',
            download='copy stream, waited on by the writer thread' if asynchronous else 'forecast thread',
            wait_seconds=started-waiting, frames_in_flight=len(self._inflight),
            host_storage_sets=len(self._host_sets),
            fields=len(snapshot), resident=bool(getattr(getattr(self.session, 'device_pools', None), 'resident', False)),
            frames_allowed=self.frames_allowed(), frame_host_bytes=int(self._frame_bytes),
            forecast_thread_seconds={name: round(float(value), 6) for name, value in phases.items()}))
        receipt['output_stage_seconds'] = self.stage_receipt()
        self.last_written = frozenset(s.name for s in selected)
        return any(s.name == 'diagnostics' for s in selected)

    def _static_omissions(self, selected, when):
        """{stream name: (fields this frame's file leaves out, the stream's first file)} (history_static).

        On the forecast thread, in frame order: the first file each history stream opens is whole, later files leave
        out the fields without a Time axis the table names. Exact mode writes native's list in every file.
        """
        from . import history_static
        if getattr(getattr(self.session, 'config', None), 'mode', None) == 'exact':
            return {}
        first_files = self.__dict__.setdefault('_static_first', {})
        result = {}
        for stream in selected:
            if stream.name not in history_static.HISTORY_STREAMS:
                continue
            target = (self.output / stream.filename(when, self.initial)).resolve()
            first = first_files.setdefault(stream.name, target)
            if first == target:
                continue
            omit = history_static.omitted(stream, self.stream_fields(stream), self.contract.registry.field_definition)
            if omit:
                result[stream.name] = (omit, first)
        return result

    def _hold_frame_store(self, store):
        """Remember an assembled frame's file maps until its files are written (``_drop_frame_store``) or the writer closes."""
        if store is not None:
            with _STAGE_LOCK:
                self.__dict__.setdefault('_frame_stores', set()).add(store)
        return store

    def _drop_frame_store(self, store):
        if store is not None:
            with _STAGE_LOCK:
                self.__dict__.setdefault('_frame_stores', set()).discard(store)
            store.release()

    def _add_stage_seconds(self, side, values):
        with _STAGE_LOCK:
            totals = self.__dict__.setdefault('stage_seconds', {'forecast_thread': {}, 'writer': {}})
            total = totals.setdefault(side, {})
            for name, value in values.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    total[name] = total.get(name, 0.0) + float(value)

    def stage_receipt(self):
        """The run's history seconds so far, by stage: what the forecast thread waited for, and the writer's work."""
        with _STAGE_LOCK:
            totals = self.__dict__.setdefault('stage_seconds', {'forecast_thread': {}, 'writer': {}})
            return {side: {name: round(value, 6) for name, value in sorted(values.items())}
                    for side, values in totals.items()} | {
                        'frames_in_flight_max': int(self.frames_in_flight_max)}

    def _assembly_note(self, name, seconds):
        """Assembly worker: add ``seconds`` to this frame's ``name`` stage (receipt only)."""
        sink = getattr(_ASSEMBLY_STAGE, 'sink', None)
        if sink is not None:
            sink[name] = sink.get(name, 0.0) + float(seconds)

    def _timed_assembly(self, step, ready, snapshot):
        """Assembly worker: ``_assemble_captured`` with its seconds kept for the frame's stream record."""
        sink = _ASSEMBLY_STAGE.sink = {}
        began = perf_counter()
        try:
            return self._assemble_captured(ready, snapshot)
        finally:
            sink['assembly_seconds'] = perf_counter() - began
            _ASSEMBLY_STAGE.sink = None
            self.__dict__.setdefault('_assembly_seconds', {})[step] = sink

    def _assemble_captured(self, ready, snapshot):
        """Assembly worker: wait for the frame's download, then assemble it."""
        began = perf_counter()
        ready()
        self._assembly_note('download_wait_seconds', perf_counter() - began)
        return self._assemble(snapshot)

    def _encode_assembled(self, assembled, jobs, when, step, extras=None):
        """Encode worker, in frame order: the assembled frame, encoded."""
        began = perf_counter()
        snapshot = assembled.result()
        waited = perf_counter() - began
        records = self._encode(jobs, snapshot, when, step, extras)
        stages = dict(self.__dict__.setdefault('_assembly_seconds', {}).pop(step, None) or {},
                      assembly_wait_seconds=waited)
        self._add_stage_seconds('writer', stages)
        if records:
            records[0].update({name: round(float(value), 6) for name, value in stages.items()})
        return records

    def _bind_file_attributes(self, jobs):
        """Each new file's global attributes, its id drawn from the native sequence in frame order."""
        for stream, target, record in jobs:
            if target not in self._file_attributes:
                ids = self.file_ids
                if stream.name == 'radar':
                    # Scratch must not advance the native history's file-id RNG.
                    if not hasattr(self, 'radar_file_ids'):
                        self.radar_file_ids = NativeFileIds(seed=self.file_ids.seed)
                    ids = self.radar_file_ids
                self._file_attributes[target] = dict(self.attrs, file_id=ids.next(),
                                                     **self.contract.stream_file_attributes(stream))
                if stream.name in ('output', 'history') and getattr(self, 'extra_history_attrs', None):
                    self._file_attributes[target].update(self.extra_history_attrs)

    def _submit_encode(self, jobs, step, function, *arguments):
        """Queue one frame's encode (see ENCODE_WORKERS); called on the forecast thread, in frame order."""
        validate = self.output_validator() if self.output_validator is not None else None
        self._bind_file_attributes(jobs)
        cuda = getattr(getattr(getattr(getattr(self, 'session', None), 'device_pools', None), 'cp', None), 'cuda', None)
        # A new thread starts on card 0: the encoder's own kernels (_parcel_fields) go to the forecast's card.
        self._forecast_card = None if cuda is None or not hasattr(cuda, 'Device') else cuda.Device().id
        previous, done = self._last_done, threading.Event()
        self._last_done = done
        self._publish_after[step] = previous
        ordered = any(record or stream.name == 'restart' for stream, _, record in jobs)

        def encode():
            try:
                if ordered:
                    previous.wait()
                if validate is not None:
                    # Capture can proceed while checks are in flight, but a
                    # rejected frame must never reach staging or the writer.
                    validate()
                return function(*arguments)
            except Exception as error:
                if all(stream.name == 'radar' for stream, _, _ in jobs):
                    from ..forecast_start import radar_error
                    radar_error(self.output, error)
                    return []
                raise
            finally:
                self._publish_after.pop(step, None)   # a rank that encodes nothing never publishes
                done.set()
        return self._executor.submit(encode)

    def _native_sentinels(self, snapshot):
        """A limited-area cut's "no neighbour" written as native writes it: 0, not the garbage element.

        runtime_v842.remap_limited_area_sentinels gives the pools native's in-memory garbage element (nCells+1,
        nEdges+1, nVertices+1, as mpas_block_creator does at read time); native's output maps that element back to
        0, the cull's stored value, because it has no global id.  THE BREAKAGE THIS FIXES: hex restart files of a
        limited-area run carried nCells+1 / nEdges+1 there (lam7k: cellsOnEdge 772, edgesOnEdge 63,442, cellsOnVertex
        1,161 words different from native), so a native restart from them would index past its arrays.
        """
        if not self.layout.configs.get('config_apply_lbcs', False):
            return snapshot
        from .runtime_v842 import LIMITED_AREA_CONNECTIVITY
        sizes = {}
        for item in snapshot.values():
            if isinstance(item, HistoryField) and item.dimensions:
                for dim, size in zip(item.dimensions, np.shape(item.values)):
                    sizes.setdefault(dim, int(size))
        out = None
        for name, kind in LIMITED_AREA_CONNECTIVITY.items():
            item = snapshot.get(name)
            if not isinstance(item, HistoryField) or kind not in sizes:
                continue
            values = np.asarray(item.values)
            garbage = values == sizes[kind] + 1
            if garbage.any():
                if out is None:
                    out = dict(snapshot)
                values = values.copy()
                values[garbage] = 0
                out[name] = replace(item, values=values)
        return snapshot if out is None else out

    def _identity_step(self, step):
        """Return the native request step for a captured history frame."""
        return int(step)

    def _encode(self, jobs, snapshot, when, step, extras=None):
        records = []
        snapshot = self._native_sentinels(snapshot)
        self._bind_file_attributes(jobs)
        if any(stream.name in ('output', 'history') for stream, _, _ in jobs):
            parcels = self._parcel_fields(snapshot)
            if parcels:
                extras = {**(extras or {}), **parcels}
        # MPAS's own CAPE and CIN say which parcel they are and that this cap is positive.
        from .. import parcel_fields
        notes = parcel_fields.MPAS_NOTES if parcel_fields.enabled() else {}
        field_attrs = {**self.field_attrs, **{name: {**self.field_attrs.get(name, {}), 'comment': note}
                                              for name, note in notes.items()}}
        for stream, target, record in jobs:
            started = perf_counter()
            stages = {}
            initial = getattr(self, 'initial_time', self.initial)
            options = dict(initial_time='' if initial is None else initial, active_packages=self.layout.packages,
                           streams=self.streams, global_attrs=self._file_attributes[target],
                           field_attrs=field_attrs, scratch=self.output/'stream-scratch',
                           record_index=record,
                           registry_attributes=True)
            writer = self.contract.writer
            static = self.__dict__.setdefault('_static_omit', {}).pop((step, stream.name), None)
            if static is not None:
                omit, first = static
                options['omit_fields'] = omit
                options['global_attrs'] = dict(options['global_attrs'], static_fields_file=first.name)
            if stream.name == 'restart':
                with stage_sink(stages):
                    writer.write_restart(target, self.mesh, snapshot, when, stream=stream,
                                         timestamp_path=self.output/'restart_timestamp', **options)
            else:
                diag_names = getattr(self, 'extra_diagnostics_names', frozenset())
                if extras and stream.name in ('output', 'history'):
                    history = {name: value for name, value in extras.items() if name not in diag_names}
                    if history:
                        options['extra_fields'] = history
                elif extras and stream.name == 'diagnostics':
                    diagnostics = {name: value for name, value in extras.items() if name in diag_names}
                    if diagnostics:
                        options['extra_fields'] = diagnostics
                with stage_sink(stages):
                    writer.write_stream(target, stream, self.mesh, snapshot, when, **options)
            sealing = perf_counter()
            request = self.output / 'native-physics-request.json'
            from ..native_geometry import FIELDS, seal, sidecar, publish
            # A rank writing only its owned slice (WOOF_HEX_PER_RANK_OUTPUT) seals no global-extent identity.
            if (not getattr(self, '_per_rank_output', False)
                    and stream.name in ('output', 'history') and request.is_file()
                    and (json.loads(request.read_text()).get('native_state_publication', False)
                         or set(FIELDS) <= set(self.stream_fields(stream)))):
                arrays = {name: np.asarray(snapshot[name].values) for name in FIELDS if name in snapshot}
                identity = seal(arrays, request, when.strftime('%Y-%m-%d_%H:%M:%S'), self._identity_step(step))
                target_sidecar = sidecar(target)
                frames = json.loads(target_sidecar.read_text()) if record else {}
                frames[str(record)] = identity
                publish(target_sidecar, frames)
            stages['seal_seconds'] = perf_counter() - sealing
            self._add_stage_seconds('writer', dict(stages, encode_seconds=perf_counter() - started))
            records.append(dict(name=stream.name, step=step, seconds=perf_counter()-started,
                writer='rw_mpas_stream', path=str(target), record_index=record,
                **{name: round(float(value), 6) for name, value in stages.items()}))
        self._publish_closed(jobs, step)
        return records

    def _parcel_fields(self, snapshot):
        """The maps' surface, mixed-layer and most-unstable CAPE and cap of this frame (woof.hex.parcel_fields).

        Formed on the writer thread from the frame's own words, so every writer gives them (one card, the class
        executor and same-host ranks hand their assembled frame here) and an f000 completed by the first physics call
        has the parcels of its completed 2 m fields.
        """
        from .. import parcel_fields
        if getattr(getattr(getattr(self, 'session', None), 'device_pools', None), 'cp', None) is None or not parcel_fields.enabled():
            return {}
        ground_up = {}
        for name in (*(names[0] for names in parcel_fields.INPUTS.values()), 'zgrid'):
            if name in snapshot:
                item = snapshot[name]
                value = np.asarray(item.values)
                ground_up[name] = value.T if value.ndim == 2 and tuple(item.dimensions or ())[:1] == ('nCells',) else value
        # The heights are in the first frame only where the run writes its static fields once.
        self._parcel_zgrid = ground_up.pop('zgrid', getattr(self, '_parcel_zgrid', None))
        found = parcel_fields.frame_fields(ground_up, self._parcel_zgrid, device=getattr(self, '_forecast_card', None))
        return {name: (value, ('nCells',), dict(zip(('units', 'long_name'), parcel_fields.FIELDS[name]),
                                                missing_value=parcel_fields.MISSING))
                for name, value in found.items()}

    def _publish_closed(self, jobs, step):
        """Publish each history frame the moment its file is closed for good.

        THE BREAKAGE THIS PREVENTS (parity run group 4, 2026-10-24): this route marked its frames durable in one
        batch after the forecast, so the live first look (which follows ``history-ready.jsonl`` and the durable
        sidecars) rendered nothing until the end: f001 came 55.6 s after its frame closed on the 120 km globe and 194 s
        on the 80 -> 10 km zoom globe, f000 84 s and 364 s. The WOOF-ArWen route lists each frame as it closes.
        Here, on the writer thread and after every stream of this alarm is on disk (a frame's diag companion
        included), an ``output`` stream file that holds one frame (its filename bucket is its output interval)
        gets its durable sidecar and its ``history-ready.jsonl`` row. A file that later records append to keeps
        the post-run marking. Nothing on the forecast thread waits for this.
        """
        from ..history_writer import mark_closed_frame_durable
        waiting = getattr(self, '_publish_after', None)
        previous = None if waiting is None else waiting.pop(step, None)
        if previous is not None:
            previous.wait()   # frames are published in frame order (ENCODE_WORKERS)
        for stream, target, record in jobs:
            if stream.name == 'radar' and record == 0:
                from ..forecast_start import radar_ready
                radar_ready(self.output, target, step)
                continue
            if stream.name != 'output' or record != 0 or not _one_frame_per_file(stream):
                continue
            mark_closed_frame_durable(target)
            with (self.output / 'history-ready.jsonl').open('a', encoding='utf-8') as ready:
                ready.write(json.dumps({'step': int(step), 'path': str(target)}) + '\n')

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._release_first_frame()
                self._drain()
            finally:
                self._executor.shutdown(wait=True)
                self._assembler.shutdown(wait=True)
                copier = getattr(self, '_host_copy_pool', None)
                if copier is not None:
                    copier.shutdown(wait=True)
                # A frame that never reached its encode (a refused run) leaves no file maps behind.
                for store in list(getattr(self, '_frame_stores', ())):
                    self._drop_frame_store(store)
                for storage in self._host_sets:
                    storage.clear()
                self._copy_stream = None
                close_diagnostics = getattr(self.diagnostics, 'close', None)
                if close_diagnostics is not None:
                    close_diagnostics()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
