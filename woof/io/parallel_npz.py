"""An ``np.savez`` archive written by many threads, byte for byte the archive ``np.savez`` writes.

Breakage it removes (sentinel, 3 km DA test on camp-us-20230710, 2026-10-27): the member restart
(``gpuwmrst_*.npz``) was written by ``np.savez`` on ONE core -- per 16 MiB chunk a ``tobytes`` copy,
a CRC-32 and a ``write`` into the page cache, one after another -- 16 to 68 s per member when six
legs ended together, while the card sat at 0-7 %.  The archive is uncompressed (restart.py: the
``.npy`` payload is the array's memory bytes), so its CRCs need no single thread: the CRC-32 of a
member is combined from the CRCs of its pieces, and ``zlib.crc32`` releases the GIL.

So every array is cut into pieces of at most ``PIECE_BYTES``; worker threads CRC the pieces while
the calling thread writes the same bytes, in file order, straight from the array's memory (no
``tobytes`` copy).  Writes into one file stay on one thread: Linux takes the inode lock for every
buffered write, so more writers would only queue (measured), and one in-order stream
keeps the disk pattern np.savez had.  The
local headers, central directory and end records are then written as ``zipfile`` writes them for
``np.savez``: STORED members, a ZIP64 extra on every local header (``force_zip64=True``), the
same versions, flags, permissions, timestamp and end records.  The file is byte-identical to
``np.savez``'s (tests/test_parallel_npz.py compares them), so every reader of a restart
(``np.load``, ``zipfile``, any zip tool) reads it unchanged.

:func:`write_compressed_npz` writes the same members deflated, as ``np.savez_compressed`` does, on
every core, and only where it pays: half of a checkpoint is fields that are zero nearly everywhere,
which pack in no time, and the winds and temperatures would take ten times as long to save a tenth.
A 518 x 380 x 49 checkpoint of 2.55 GB: every piece packed, 1.05 GB for 48 processor seconds; the
pieces that halve, 1.31 GB for 9, where the plain archive takes 4.
"""
from __future__ import annotations

import io
import os
import struct
import sys
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# One piece of work: big enough that the per-call overhead vanishes, small enough that one big
# array spreads over every worker.
PIECE_BYTES = 32 << 20
# The same for a compressed archive: about one level of a 500 x 500 field, which is packed or not.
DEFLATE_PIECE_BYTES = 1 << 20
#: zlib's fastest level: the zeros go, and a higher level gains a few percent for several times the time.
DEFLATE_LEVEL = 1
#: A piece whose sample would keep more than this share of its size goes in as it is.
_WORTH_DEFLATING = 0.5
_TRIAL_BYTES = 32 << 10

_ZIP64_LIMIT = (1 << 31) - 1
_ZIP_FILECOUNT_LIMIT = (1 << 16) - 1
_ZIP64_VERSION = 45
_STORED, _DEFLATED = 0, 8              # zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED
_DEFAULT_VERSION = 20
_CREATE_SYSTEM = 0 if sys.platform == "win32" else 3
_EXTERNAL_ATTR = 0o600 << 16           # zipfile's ?rw------- for members opened for writing
_DATE_TIME = (1980, 1, 1, 0, 0, 0)     # zipfile.ZipInfo's default, what ZipFile.open(name, "w") stamps

_LOCAL = struct.Struct("<4s2B4HL2L2H")
_CENTRAL = struct.Struct("<4s4B4HL2L5H2L")
_END = struct.Struct("<4s4H2LH")
_END64 = struct.Struct("<4sQ2H2L4Q")
_END64_LOCATOR = struct.Struct("<4sLQL")
_ZIP64_LOCAL_EXTRA = struct.Struct("<HHQQ")


def default_workers() -> int:
    """Worker threads: the cores this process may use, at most 16 (the page cache saturates first)."""
    override = os.environ.get("WOOF_NPZ_WRITE_THREADS")
    if override:
        return max(1, int(override))
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    return max(1, min(16, cores))


# --- CRC-32 combination (zlib's crc32_combine, which Python's zlib does not expose) -------------

def _gf2_times(matrix, vector):
    total = 0
    row = 0
    while vector:
        if vector & 1:
            total ^= matrix[row]
        vector >>= 1
        row += 1
    return total


def _gf2_square(matrix):
    return [_gf2_times(matrix, matrix[n]) for n in range(32)]


def _zero_byte_operators():
    """``ops[k]`` advances a CRC-32 over ``2**k`` zero bytes (zlib's crc32_combine matrices)."""
    one_bit = [0xEDB88320] + [1 << n for n in range(31)]
    operator = _gf2_square(_gf2_square(_gf2_square(one_bit)))      # 8 zero bits = 1 byte
    ops = [operator]
    for _ in range(47):                                              # up to 2**47 bytes
        operator = _gf2_square(operator)
        ops.append(operator)
    return ops


_ZERO_BYTES = []
_ZERO_BYTES_LOCK = threading.Lock()


def crc32_combine(crc1: int, crc2: int, length2: int) -> int:
    """CRC-32 of ``A + B`` from ``crc32(A)``, ``crc32(B)`` and ``len(B)``."""
    if not _ZERO_BYTES:
        with _ZERO_BYTES_LOCK:
            if not _ZERO_BYTES:
                _ZERO_BYTES.extend(_zero_byte_operators())
    k = 0
    while length2 > 0:
        if length2 & 1:
            crc1 = _gf2_times(_ZERO_BYTES[k], crc1)
        length2 >>= 1
        k += 1
    return (crc1 ^ crc2) & 0xFFFFFFFF


# --- members ------------------------------------------------------------------------------------

def _npy_parts(value):
    """(.npy header bytes, data bytes as a flat uint8 array) exactly as ``np.lib.format.write_array`` writes them.

    The data is a NumPy array, never a ``memoryview``: its pieces are sliced and read on several threads, and every
    slice of one ``memoryview`` counts itself on the one buffer they share.  On a free-threaded Python those counts
    raced, the buffer was let go while slices were still in use, and the writer stopped with "operation forbidden on
    released memoryview object" (3 km with three storm-following 1 km nests, first checkpoint, 21 Dec 2026). A NumPy
    slice is an array of its own, and each thread asks it for a buffer of its own."""
    array = np.asanyarray(value)
    if array.dtype.hasobject:
        raise ValueError("an object array cannot go into a pickle-free archive")
    fmt = np.lib.format
    header = io.BytesIO()
    write_header = getattr(fmt, "_write_array_header", None)
    if write_header is not None:
        write_header(header, fmt.header_data_from_array_1_0(array), None)
    else:                                                    # pragma: no cover - older numpy
        fmt.write_array_header_1_0(header, fmt.header_data_from_array_1_0(array))
    if array.itemsize == 0 or array.size == 0:
        data = np.empty(0, dtype=np.uint8)
    elif array.flags.f_contiguous and not array.flags.c_contiguous:
        data = np.ascontiguousarray(array.T).reshape(-1).view(np.uint8)
    else:
        data = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
    return header.getvalue(), data


def _dos_stamp(date_time):
    dosdate = (date_time[0] - 1980) << 9 | date_time[1] << 5 | date_time[2]
    dostime = date_time[3] << 11 | date_time[4] << 5 | (date_time[5] // 2)
    return dostime, dosdate


def _local_header(name: bytes, crc: int, size: int, stamp, *, kept: int | None = None,
                  method: int = _STORED) -> bytes:
    """``kept``: the member's bytes in the archive, ``size`` when it is stored as it is."""
    extra = _ZIP64_LOCAL_EXTRA.pack(1, 16, size, size if kept is None else kept)
    return _LOCAL.pack(b"PK\003\004", _ZIP64_VERSION, 0, 0, method, stamp[0], stamp[1], crc,
                       0xFFFFFFFF, 0xFFFFFFFF, len(name), len(extra)) + name + extra


def _central_header(name: bytes, crc: int, size: int, offset: int, stamp, *, kept: int | None = None,
                    method: int = _STORED) -> bytes:
    fields = []
    kept = size if kept is None else kept
    if size > _ZIP64_LIMIT or kept > _ZIP64_LIMIT:
        fields += [size, kept]
        stored_size = kept_size = 0xFFFFFFFF
    else:
        stored_size, kept_size = size, kept
    if offset > _ZIP64_LIMIT:
        fields.append(offset)
        stored_offset = 0xFFFFFFFF
    else:
        stored_offset = offset
    extra = (struct.pack("<HH" + "Q" * len(fields), 1, 8 * len(fields), *fields) if fields else b"")
    # The local header's ZIP64 extra already raised both versions to 4.5 (ZipInfo.FileHeader).
    return _CENTRAL.pack(b"PK\001\002", _ZIP64_VERSION, _CREATE_SYSTEM, _ZIP64_VERSION, 0, 0, method,
                         stamp[0], stamp[1], crc, kept_size, stored_size, len(name), len(extra),
                         0, 0, 0, _EXTERNAL_ATTR, stored_offset) + name + extra


def _member_name(key: str) -> bytes:
    name = key + ".npy"                  # np.savez appends it to every key
    try:
        return name.encode("ascii")
    except UnicodeEncodeError:
        # zipfile would set the UTF-8 flag bit; restart keys are ASCII, so refuse rather than
        # write a header this writer has not been compared against.
        raise ValueError(f"archive member name {key!r} is not ASCII") from None


def _write_all(fd: int, data) -> None:
    view = memoryview(data).cast("B")
    while view.nbytes:
        view = view[os.write(fd, view):]


def _write_at(fd: int, data: bytes, offset: int) -> None:
    os.lseek(fd, offset, os.SEEK_SET)
    _write_all(fd, data)


def write_npz(path, arrays, *, workers: int | None = None) -> int:
    """Write ``arrays`` (name -> array, in archive order) as ``np.savez(path, **arrays)`` would.

    Returns the archive's size in bytes.  Every member carries ``zipfile``'s default timestamp,
    1980-01-01 00:00:00, as ``np.savez``'s do (``ZipFile.open(name, "w")`` stamps no clock).
    """
    stamp = _dos_stamp(_DATE_TIME)
    members = []
    offset = 0
    for key, value in arrays.items():
        name = _member_name(key)
        header, data = _npy_parts(value)
        local_size = _LOCAL.size + len(name) + _ZIP64_LOCAL_EXTRA.size
        size = len(header) + data.nbytes
        members.append({"name": name, "header": header, "data": data, "size": size,
                        "offset": offset, "local_size": local_size})
        offset += local_size + size
    if len(members) > _ZIP_FILECOUNT_LIMIT:
        raise ValueError("more archive members than this writer has been compared for")
    start_dir = offset

    count = workers if workers is not None else default_workers()
    pool = (ThreadPoolExecutor(max_workers=count, thread_name_prefix="gpuwm-npz-crc")
            if count > 1 else None)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    fd = os.open(os.fspath(path), flags, 0o666)
    try:
        # Every member's pieces are CRC'd on the pool while this thread writes the same bytes
        # in file order (one sequential stream, as np.savez's; the kernel serialises writes into
        # one file anyway).  Local headers carry the CRC, so they are written last, in place.
        pending = []
        for member in members:
            data = member["data"]
            pieces = [data[begin:begin + PIECE_BYTES] for begin in range(0, data.nbytes, PIECE_BYTES)]
            if pool is not None:
                pending.append([pool.submit(zlib.crc32, piece) for piece in pieces])
            else:
                pending.append([zlib.crc32(piece) for piece in pieces])
        for member in members:
            _write_all(fd, bytes(member["local_size"]) + member["header"])
            data = member["data"]
            for begin in range(0, data.nbytes, PIECE_BYTES):
                _write_all(fd, data[begin:begin + PIECE_BYTES])
        member_crcs = []
        for member, crcs in zip(members, pending):
            crc = zlib.crc32(member["header"])
            remaining = member["data"].nbytes
            for piece_crc in crcs:
                length = min(PIECE_BYTES, remaining)
                crc = crc32_combine(crc, piece_crc if pool is None else piece_crc.result(), length)
                remaining -= length
            member_crcs.append(crc)
        tail = _tail(members, member_crcs, start_dir, stamp)
        _write_at(fd, tail, start_dir)
        for member, crc in zip(members, member_crcs):
            _write_at(fd, _local_header(member["name"], crc, member["size"], stamp),
                      member["offset"])
    finally:
        os.close(fd)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    return start_dir + len(tail)


def _deflate(parts, last: bool, level: int = DEFLATE_LEVEL):
    """(raw deflate bytes, CRC-32 of the input) of one piece of a member; level 0 copies it.

    Every piece but the last ends on a byte boundary with an empty block, so the pieces of a member
    follow one another in the archive as one deflate stream.
    """
    packer = zlib.compressobj(level, zlib.DEFLATED, -zlib.MAX_WBITS)
    crc, out = 0, []
    for part in parts:
        crc = zlib.crc32(part, crc)
        out.append(packer.compress(part))
    out.append(packer.flush(zlib.Z_FINISH if last else zlib.Z_SYNC_FLUSH))
    return b"".join(out), crc


def _worth_deflating(piece) -> bool:
    """Whether a sample from the middle of a piece shrinks enough to be worth the time."""
    begin = max(0, (piece.nbytes - _TRIAL_BYTES) // 2)
    sample = piece[begin:begin + _TRIAL_BYTES]
    return sample.nbytes > 0 and len(zlib.compress(sample, DEFLATE_LEVEL)) < _WORTH_DEFLATING * sample.nbytes


def write_compressed_npz(path, arrays, *, workers: int | None = None) -> int:
    """Write ``arrays`` as an archive ``np.load`` reads, compressed on every core where it pays.

    The members and their contents are :func:`write_npz`'s.  Pieces are deflated by worker threads
    (zlib releases the GIL) and written in order by this one; at most four pieces a worker wait in
    memory, so a large checkpoint is never held twice.  Returns the archive's size in bytes.
    """
    from collections import deque

    stamp = _dos_stamp(_DATE_TIME)
    count = workers if workers is not None else default_workers()
    named = [(_member_name(key), *_npy_parts(value)) for key, value in arrays.items()]
    if len(named) > _ZIP_FILECOUNT_LIMIT:
        raise ValueError("more archive members than this writer has been compared for")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    fd = os.open(os.fspath(path), flags, 0o666)
    try:
        with ThreadPoolExecutor(max_workers=count, thread_name_prefix="gpuwm-npz") as pool:
            begins_of = [range(0, max(data.nbytes, 1), DEFLATE_PIECE_BYTES) for _name, _header, data in named]
            trials = [[pool.submit(_worth_deflating, data[begin:begin + DEFLATE_PIECE_BYTES]) for begin in begins]
                      for (_name, _header, data), begins in zip(named, begins_of)]

            def pieces():
                for index, (_name, header, data) in enumerate(named):
                    begins, packs = begins_of[index], [trial.result() for trial in trials[index]]
                    # A member with hardly a piece to pack is stored, and reads back at full speed.
                    deflated = 8 * sum(packs) >= len(packs)
                    for begin, packed in zip(begins, packs):
                        piece = data[begin:begin + DEFLATE_PIECE_BYTES]
                        parts = [header, piece] if begin == 0 else [piece]
                        last = begin == begins[-1]
                        if deflated:
                            job = pool.submit(_deflate, parts, last, DEFLATE_LEVEL if packed else 0)
                        else:
                            job = pool.submit(lambda parts: (parts, _crc_of(parts)), parts)
                        yield index, sum(len(part) for part in parts), last, deflated, job

            members, offset, waiting, source = [], 0, deque(), pieces()
            current = None
            while True:
                while len(waiting) < 4 * count:
                    item = next(source, None)
                    if item is None:
                        break
                    waiting.append(item)
                if not waiting:
                    break
                index, raw, last, deflated, job = waiting.popleft()
                payload, crc = job.result()
                if current is None:
                    name = named[index][0]
                    local_size = _LOCAL.size + len(name) + _ZIP64_LOCAL_EXTRA.size
                    current = {"name": name, "offset": offset, "size": 0, "kept": 0, "crc": 0,
                               "method": _DEFLATED if deflated else _STORED}
                    _write_all(fd, bytes(local_size))
                    offset += local_size
                for part in ([payload] if deflated else payload):
                    if len(part):
                        _write_all(fd, part)
                        current["kept"] += len(part)
                current["crc"] = crc32_combine(current["crc"], crc, raw)
                current["size"] += raw
                if last:
                    offset += current["kept"]
                    members.append(current)
                    current = None
        tail = _tail(members, [member["crc"] for member in members], offset, stamp)
        _write_at(fd, tail, offset)
        for member in members:
            _write_at(fd, _local_header(member["name"], member["crc"], member["size"], stamp,
                                        kept=member["kept"], method=member["method"]), member["offset"])
    finally:
        os.close(fd)
    return offset + len(tail)


def _crc_of(parts) -> int:
    crc = 0
    for part in parts:
        crc = zlib.crc32(part, crc)
    return crc


def _tail(members, member_crcs, start_dir: int, stamp):
    """Central directory and end records, as ``ZipFile.close`` writes them."""
    directory = b"".join(_central_header(member["name"], crc, member["size"], member["offset"], stamp,
                                         kept=member.get("kept"), method=member.get("method", _STORED))
                         for member, crc in zip(members, member_crcs))
    tail = [directory]
    count_entries, dir_size, dir_offset = len(members), len(directory), start_dir
    if (count_entries > _ZIP_FILECOUNT_LIMIT or dir_offset > _ZIP64_LIMIT
            or dir_size > _ZIP64_LIMIT):
        tail.append(_END64.pack(b"PK\006\006", 44, _ZIP64_VERSION, _ZIP64_VERSION, 0, 0,
                                count_entries, count_entries, dir_size, dir_offset))
        tail.append(_END64_LOCATOR.pack(b"PK\006\007", 0, start_dir + dir_size, 1))
        count_entries = min(count_entries, 0xFFFF)
        dir_size = min(dir_size, 0xFFFFFFFF)
        dir_offset = min(dir_offset, 0xFFFFFFFF)
    tail.append(_END.pack(b"PK\005\006", 0, 0, count_entries, count_entries, dir_size,
                          dir_offset, 0))
    return b"".join(tail)
