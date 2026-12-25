"""Which MPAS-route output files are written lossless-compressed, and how.

Lossless compression is the default (2026-10-28); Regional and hex get features together (2026-10-27).
WOOF-ArWen's history frames are lossless NetCDF-4 since gpuwm 2.9.10, and the ArWen-physics route here already
writes deflated frames (woof.hex.history_deflate). The MPAS-physics route (the hex default) wrote its history
and diagnostics files uncompressed through rw_mpas_stream. They are now written lossless-compressed by
rw_mpas_stream itself: NETCDF4_CLASSIC, chunks byte-shuffled and deflated on every core by the engine's
netcdf_writer (the WOOF-ArWen history writer, below the forecast's priority), never by HDF5 on one thread. Every
dimension, attribute, variable and word is the one the uncompressed file holds.

Only the ``output`` (history) and ``diagnostics`` streams are compressed. Init, restart, LBC, IAU and
``da_state`` files keep their native container: native MPAS and MPAS-JEDI read those through PnetCDF,
which has no NetCDF-4 reader. A stream whose file holds several output times is not compressed either:
its later records append to the file, and a compressed file is written whole.

The knobs are WOOF-ArWen's: ``GPUWM_HISTORY_COMPRESSION`` ``deflate`` (default) or ``none`` (the stream's own
``io_type`` container, as before), ``GPUWM_HISTORY_COMPRESSION_LEVEL`` (zlib 1-9; naming a level asks for zlib)
and ``GPUWM_HISTORY_COMPRESSION_THREADS`` (0 = every core). A native-identity proof (woof.hex.verify_mpas)
writes ``none``: it compares each file's container with native MPAS's.

THE HISTORY CODEC (both hex routes, 26 Nov 2026): ``WOOF_HEX_HISTORY_CODEC`` (the door's
``--history-codec``) picks how history chunks are deflated.

- ``deflate-fast`` (the default): libdeflate (MIT) at level 1 with the zlib wrapper. The same shuffle, the same
  HDF5 filter (id 1, deflate), the same chunks, dimensions, attributes and NETCDF4_CLASSIC format, and the same
  values word for word; the compressed bytes differ, so the file's SHA-256 differs. Every netCDF-4 reader opens
  it unchanged (it is ordinary deflate). On the MPAS route it asks ``rw_mpas_stream`` for libdeflate at level 1.
- ``deflate`` (the default of strict numerics and of ``--physics-mode exact``): zlib, the stream HDF5's own filter
  writes, at level 4 on the MPAS route and level 1 on the engine-column route, whose files are then the
  single-thread file byte for byte.
- ``zstd`` is not built: asking for it is refused by name.

THE COST THE DEFAULT REMOVES (20 Dec 2026): the MPAS route wrote zlib level 4, about 2.6 times the processor work
of ``deflate-fast`` for a file 0.5 percent smaller, 23 to 42 s on every core for each 3 km US-size history file.

A default is never a refusal: where the writer at hand cannot write ``deflate-fast`` (an older ``rw_mpas_stream``,
or a computer where the encoder library does not load) a run that named no codec writes ``deflate``. A codec named
by the user is written or refused by name.
"""
from __future__ import annotations

import os
from typing import Any, Mapping

ENVIRONMENT = "GPUWM_HISTORY_COMPRESSION"
LEVEL_ENVIRONMENT = "GPUWM_HISTORY_COMPRESSION_LEVEL"
THREADS_ENVIRONMENT = "GPUWM_HISTORY_COMPRESSION_THREADS"
CODEC_ENVIRONMENT = "WOOF_HEX_HISTORY_CODEC"
#: The codecs this build writes; :func:`default_codec` says which one a run that names none takes.
CODECS = ("deflate", "deflate-fast")
#: The streams whose files nothing reads through PnetCDF.
COMPRESSED_STREAMS = frozenset({"output", "diagnostics"})


#: True while the run at hand is ``--physics-mode exact`` (:func:`note_physics_mode`).
_exact_run = False


def note_physics_mode(mode_name: str | None) -> None:
    """The stream writer says which physics mode its run is in: an exact run keeps zlib, whatever its numerics."""
    global _exact_run
    _exact_run = mode_name == "exact"


def default_codec() -> str:
    """The codec of a run that names none: ``deflate-fast``; ``deflate`` in strict numerics, in an exact run, and
    where a zlib level was asked for (GPUWM_HISTORY_COMPRESSION_LEVEL is zlib's)."""
    from . import numerics
    if _exact_run or numerics.is_strict() or (os.environ.get(LEVEL_ENVIRONMENT, "") or "").strip():
        return "deflate"
    return "deflate-fast"


def named_codec() -> str | None:
    """The codec the user named (``--history-codec``, WOOF_HEX_HISTORY_CODEC), or None; an unknown one is refused."""
    chosen = (os.environ.get(CODEC_ENVIRONMENT, "") or "").strip().lower()
    if not chosen:
        return None
    if chosen not in CODECS:
        built = ", ".join(repr(c) for c in CODECS)
        why = (" (zstd history is not built in this release: its readers would need the HDF5 zstd plugin)"
               if chosen == "zstd" else "")
        raise ValueError(f"unknown history codec {chosen!r} ({CODEC_ENVIRONMENT}): expected one of {built}{why}")
    return chosen


def history_codec() -> str:
    """The codec this run asks for: the one the user named, else :func:`default_codec`."""
    return named_codec() or default_codec()


def _stream_codec() -> str:
    """The codec to ask of ``rw_mpas_stream``: a named one as named (a bridge without it refuses by name), the
    default only where the bridge's own ``--abi`` line lists it."""
    named = named_codec()
    if named is not None:
        return named
    chosen = default_codec()
    if chosen == "deflate":
        return chosen
    from . import restart_v842
    return chosen if chosen in restart_v842.bridge_codecs() else "deflate"


def mode() -> str:
    """``deflate`` (default) or ``none``, from GPUWM_HISTORY_COMPRESSION (WOOF-ArWen's knob)."""
    chosen = (os.environ.get(ENVIRONMENT, "deflate") or "deflate").strip().lower() or "deflate"
    if chosen not in ("deflate", "none"):
        raise ValueError(f"unknown history compression {chosen!r} ({ENVIRONMENT}): expected 'deflate' "
                         "(default, lossless NetCDF-4) or 'none' (the stream's own container)")
    return chosen


#: The filename tokens that name an output time to the second (MPAS mpas_stream_manager.F:4136-4201).
TIME_TOKENS = ("$Y", "$M", "$D", "$h", "$m", "$s")


def single_frame(options: Mapping[str, Any]) -> bool:
    """Whether every output time of a stream opens a file of its own (MPAS mpas_stream_manager.F:4136-4201).

    Its file bucket is its output interval (an unset filename_interval is, as in MPAS) and its filename names the
    time to the second, so two output times never share a file; initial_only and final_only write one frame.
    A template without the full time (``history.nc``) gathers frames into one file by appending: not compressed.
    """
    output = options.get("output_interval", "none")
    template = str(options.get("filename_template") or "")
    if output in ("initial_only", "final_only"):
        return True
    if output == "none" or not all(token in template for token in TIME_TOKENS):
        return False
    return options.get("filename_interval") in (None, "output_interval", output)


def for_stream(name: str, options: Mapping[str, Any], *, append: bool, record_index: int | None) -> dict | None:
    """The ``compression`` member of an rw_mpas_stream write request, or None for the stream's own container."""
    if name not in COMPRESSED_STREAMS or append or (record_index or 0) != 0 or not single_frame(options):
        return None
    if mode() == "none":
        return None
    threads = int(os.environ.get(THREADS_ENVIRONMENT, "0") or 0)
    if _stream_codec() == "deflate-fast":
        # libdeflate level 1: the same filters and values, other compressed bytes (kind V).
        return {"level": 1, "threads": max(0, threads), "codec": "deflate-fast"}
    level = int(os.environ.get(LEVEL_ENVIRONMENT, "4") or 4)
    return {"level": max(1, min(level, 9)), "threads": max(0, threads)}
