"""Fields a history stream writes in its first file only ("static once").

THE COST THIS REMOVES (North America 3 km hrrrv5, 13.45 M cells, 30 Nov 2026): every hourly history frame carried
57.3 GB of fields that never change during a forecast (Registry fields without a Time axis): the monthly ozone
climatology ``ozmixm`` alone is 38.1 GB (12 months x 59 levels x 13.45 M cells), the mesh 19 GB, static land 0.2 GB,
of a 166.4 GB frame. Each hour they were copied from host storage on the forecast thread, gathered to rank 0,
assembled, handed to rw_mpas_stream and compressed again, for words the first file already holds.

Which fields (a table, one row a field, each with why no reader needs it in every file):

Experimental and opt-in. With ``WOOF_HEX_HISTORY_STATIC_ONCE`` unset every history file carries every field of its
stream, the layout 0.6.2 writes: a reader that opens one hourly file alone (an hour's ``ozmixm``/``pin`` included)
finds what it found before.

* unset, empty, ``0`` / ``off`` (the default): every field in every file.
* ``1`` / ``on`` / ``ozone``: ``OZONE``, the ozone climatology, in the first file only. No shipped reader takes it
  from a history file (rw_mpas_convert, rw_wrfbatch, rw_mpas_soundings, rw_mpas_store read the mesh from the grid or
  static file and the vertical grid from the init; hexcore names ``ozmixm`` only on its init and radiation paths).
* ``all``: every Registry field without a Time axis except ``READER_FLOOR`` (text and scalar words stay: they are
  bytes). For runs whose readers take the mesh from the grid file; several hexcore readers name mesh fields.
* any other value is refused by name (a misspelt value would otherwise choose a file layout silently).

Under ``1`` or ``all`` the first file a writer opens for a history stream is whole; later files of that stream carry
the global attribute ``static_fields_file`` (the first file's name) and leave the omitted fields out. Exact mode
(``config.mode == 'exact'``) writes native's list in every file. A field with a Time axis is never omitted
(``check``).
"""
from __future__ import annotations

import os

ENVIRONMENT = 'WOOF_HEX_HISTORY_STATIC_ONCE'

#: History streams this applies to (the RRFS deck's ``output``; v8.4.2 decks may name it ``history``).
HISTORY_STREAMS = ('output', 'history')

#: Rows under ``1`` / ``on`` / ``ozone``: field -> why no reader needs it in every hourly file.
OZONE = {
    'ozmixm': 'monthly ozone climatology from the init, read only by radiation at run time (38.1 GB a frame at NA 3 km)',
    'pin': "the ozone climatology's pressure levels (goes with ozmixm)",
}

#: Kept in every file under ``all``: rw_mpas_convert checks a frame's cell centres against its --mesh file
#: (rw_mpas::history::assert_mesh_agrees), so a frame without them is refused by the product door.
READER_FLOOR = ('latCell', 'lonCell')


#: Accepted values of ``ENVIRONMENT`` -> the mode they choose; unset is ``off``.
CHOICES = {'': 'off', '0': 'off', 'off': 'off', 'false': 'off', 'no': 'off', 'none': 'off',
           '1': 'ozone', 'on': 'ozone', 'true': 'ozone', 'yes': 'ozone', 'ozone': 'ozone',
           'all': 'all'}


def mode() -> str:
    """``off`` (every field in every file; the default), ``ozone`` or ``all``."""
    value = os.environ.get(ENVIRONMENT, '').strip().lower()
    if value not in CHOICES:
        raise ValueError(f'{ENVIRONMENT}={value!r}: expected unset or one of '
                         f'{", ".join(repr(k) for k in CHOICES if k)} (unset writes every field in every file)')
    return CHOICES[value]


def check(stream_name: str, name: str, definition: dict) -> None:
    """Refuse to omit a field that has a Time axis (its words change from frame to frame)."""
    if 'Time' in tuple(definition.get('dimensions', ())):
        raise ValueError(f'{stream_name}: {name} has a Time axis; only fields without one may be written once')


def omitted(stream, names, definition) -> frozenset:
    """The fields of ``stream`` (field list ``names``) a later file leaves out; ``definition(name)`` gives the
    Registry definition (dimensions, type)."""
    if stream.name not in HISTORY_STREAMS:
        return frozenset()
    chosen = mode()
    if chosen == 'off':
        return frozenset()
    result = set()
    for name in names:
        if name in ('Time', 'xtime', 'initial_time'):
            continue
        if chosen == 'ozone' and name not in OZONE:
            continue
        if chosen == 'all' and name in READER_FLOOR:
            continue
        info = definition(name)
        dims = tuple(info.get('dimensions', ()))
        if 'Time' in dims or info.get('type') == 'text' or not dims:
            continue
        result.add(name)
    return frozenset(result)
