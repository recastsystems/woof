"""WSR-88D Level II reader: the message 31 radials of an Archive II volume or a real-time chunk.

Written for WOOF-RDA from the public format documents, not from another reader:

* NOAA Radar Operations Center, "Interface Control Document for the Archive II/User", 2620010:
  the 24-byte volume header and the LDM records (a 4-byte big-endian size, then a bzip2 stream);
* NOAA Radar Operations Center, "Interface Control Document for the RDA/RPG", 2620002: the 12-byte
  channel header and 16-byte message header before every message, the fixed 2,432-byte frame of
  every message except type 31, and message 31 ("Digital Radar Data Generic Format"): its header,
  the VOL, ELV and RAD constant blocks and the generic moment blocks (name, gate count, range of
  the first gate and gate spacing in metres, word size, scale and offset; codes 0 and 1 mean
  below threshold and range folded).

Real-time chunks from the public chunk bucket differ only in framing: a start chunk carries the
volume header, and any chunk may hold length-prefixed bzip2 records, one bare bzip2 stream, or
uncompressed messages.  All four are read.
"""
from __future__ import annotations

import bz2
import concurrent.futures as cf
import gzip
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .nexrad_sites import NEXRAD_SITES

VOLUME_HEADER_BYTES = 24
CHANNEL_HEADER_BYTES = 12
MESSAGE_HEADER_BYTES = 16
#: every message other than type 31 sits in a frame of this many bytes, channel header included
FRAME_BYTES = 2432
GENERIC_RADIAL = 31

_MSG31_HEADER = struct.Struct(">4sIHHfBBHBBBBfBBH")   # 32 bytes, then the block pointers
_VOL_BLOCK = struct.Struct(">c3sHBBffhHfffffHH")       # 44 bytes
_RAD_BLOCK = struct.Struct(">c3sHhffh")                # 18 bytes (the fields used here)
_MOMENT_BLOCK = struct.Struct(">c3sIHhHhhBBff")         # 28 bytes, then the gates

MOMENT_ALIASES = {"REF": "REF", "VEL": "VEL", "SW": "SW", "SW ": "SW", "RHO": "RHO", "ZDR": "ZDR",
                  "PHI": "PHI", "CFP": "CFP"}


@dataclass
class MomentGrid:
    data: np.ndarray          # float32 (n_radials, n_gates); NaN below threshold, range folded or absent
    first_gate_m: float
    gate_step_m: float
    range_folded: np.ndarray  # bool (n_radials, n_gates): the gate's code was 1 (range folded)


@dataclass
class SweepData:
    elev_num: int
    elev_deg_mean: float
    az_deg: np.ndarray            # float32 (n_radials,)
    el_deg: np.ndarray            # float32 (n_radials,)
    timestamps_utc: np.ndarray    # float64 (n_radials,), seconds since 1970-01-01T00Z
    nyquist_ms: np.ndarray        # float32 (n_radials,), NaN where a radial carries no RAD block
    site_lat: float
    site_lon: float
    site_alt_m: float
    moments: Dict[str, MomentGrid] = field(default_factory=dict)

    @property
    def n_radials(self) -> int:
        return int(len(self.az_deg))


@dataclass
class DecodedRadarData:
    icao: str
    site_lat: float
    site_lon: float
    site_alt_m: float
    vcp: int
    sweeps: List[SweepData]
    n_radials_total: int
    min_timestamp_utc: float
    max_timestamp_utc: float


def _bzip2_all(stream: bytes, whole: bool = False) -> bytes:
    """Every bzip2 stream in ``stream`` one after another; a cut-off end keeps what decoded, or with ``whole`` raises."""
    out: List[bytes] = []
    rest = stream
    while rest[:3] == b"BZh":
        dec = bz2.BZ2Decompressor()
        try:
            out.append(dec.decompress(rest))
        except (OSError, EOFError, ValueError):
            if whole:
                raise
            break
        if not dec.eof:
            if whole:
                raise EOFError("it ends in the middle of a record")
            break
        rest = dec.unused_data
    return b"".join(out)


def message_buffers(raw: bytes, workers: int = 1, whole: bool = False) -> List[bytes]:
    """The uncompressed message bytes of a volume or chunk, one buffer per LDM record.  ``whole``: a file that ends in the
    middle of a record raises EOFError in place of giving the part before the cut."""
    if raw[:2] == b"\x1f\x8b":        # the archive's files of before June 2016 are zipped as a whole; a cut one raises EOFError
        raw = gzip.decompress(raw)
    pos = VOLUME_HEADER_BYTES if raw[:4] in (b"AR2V", b"ARCH") else 0
    if raw[pos:pos + 3] == b"BZh":
        return [_bzip2_all(raw[pos:], whole)]
    pieces: List[Tuple[bool, bytes]] = []
    n = len(raw)
    while pos + 4 <= n:
        size = abs(int.from_bytes(raw[pos:pos + 4], "big", signed=True))
        body = raw[pos + 4:pos + 4 + size]
        if size > 0 and body[:3] == b"BZh":
            if whole and len(body) < size:
                raise EOFError(f"it ends in the middle of a record, {size - len(body):,} bytes short")
            pieces.append((True, body))
            pos += 4 + size
            continue
        # no length-prefixed bzip2 record here: the rest is uncompressed messages
        if whole and pieces and any(raw[pos:]):
            raise ValueError(f"its record {len(pieces) + 1} is damaged, {n - pos:,} bytes from there on cannot be read")
        pieces.append((False, raw[pos:]))
        break

    def _one(item: Tuple[bool, bytes]) -> bytes:
        compressed, data = item
        return _bzip2_all(data, whole) if compressed else data

    if workers > 1 and len(pieces) > 1:
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:   # bz2 releases the GIL
            return list(ex.map(_one, pieces))
    return [_one(p) for p in pieces]


def messages(buf: bytes) -> Iterator[Tuple[int, memoryview]]:
    """(message type, the message after its 16-byte header) for each message in ``buf``."""
    view = memoryview(buf)
    pos, n = 0, len(buf)
    while pos + CHANNEL_HEADER_BYTES + MESSAGE_HEADER_BYTES <= n:
        head = pos + CHANNEL_HEADER_BYTES
        halfwords = int.from_bytes(buf[head:head + 2], "big")
        mtype = buf[head + 3]
        if mtype == GENERIC_RADIAL and halfwords * 2 > MESSAGE_HEADER_BYTES:
            end = head + halfwords * 2
            if end > n:
                return          # a radial cut off at the end of a chunk
            yield mtype, view[head + MESSAGE_HEADER_BYTES:end]
            pos = end
        else:
            pos += FRAME_BYTES


def _moment_values(body: memoryview, off: int) -> Tuple[str, int, float, float, np.ndarray, np.ndarray]:
    (_kind, name, _res, ngates, first_m, step_m, _tover, _snr, _flags, word_bits,
     scale, offset) = _MOMENT_BLOCK.unpack_from(body, off)
    start = off + _MOMENT_BLOCK.size
    dtype = ">u2" if word_bits == 16 else ">u1"
    width = 2 if word_bits == 16 else 1
    codes = np.frombuffer(body[start:start + ngates * width], dtype=dtype).astype(np.int32)
    if scale != 0.0:
        values = ((codes.astype(np.float32) - np.float32(offset)) / np.float32(scale)).astype(np.float32)
    else:
        values = codes.astype(np.float32)
    folded = codes == 1
    values[codes <= 1] = np.nan
    return name.decode("ascii", "replace").strip(), ngates, float(first_m), float(step_m), values, folded


class _SweepBuilder:
    def __init__(self) -> None:
        self.az: List[float] = []
        self.el: List[float] = []
        self.ts: List[float] = []
        self.nyq: List[float] = []
        self.moments: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {}
        self.geometry: Dict[str, Tuple[float, float]] = {}

    def build(self, elev_num: int, site: Tuple[float, float, float]) -> SweepData:
        """The sweep with its radials in azimuth order (a circle from north), whatever order they came in."""
        n = len(self.az)
        az = np.asarray(self.az, dtype=np.float32)
        order = np.argsort(az, kind="stable")
        row_of = np.empty(n, dtype=np.int64)
        row_of[order] = np.arange(n)
        grids: Dict[str, MomentGrid] = {}
        for name, rows in self.moments.items():
            width = max(v.size for v, _ in rows.values())
            data = np.full((n, width), np.nan, dtype=np.float32)
            folded = np.zeros((n, width), dtype=bool)
            for i, (values, rf) in rows.items():
                data[row_of[i], :values.size] = values
                folded[row_of[i], :rf.size] = rf
            first_m, step_m = self.geometry[name]
            grids[name] = MomentGrid(data=data, first_gate_m=first_m, gate_step_m=step_m, range_folded=folded)
        el = np.asarray(self.el, dtype=np.float32)[order]
        return SweepData(
            elev_num=int(elev_num),
            elev_deg_mean=float(np.mean(el)) if n else float("nan"),
            az_deg=az[order],
            el_deg=el,
            timestamps_utc=np.asarray(self.ts, dtype=np.float64)[order],
            nyquist_ms=np.asarray(self.nyq, dtype=np.float32)[order],
            site_lat=site[0], site_lon=site[1], site_alt_m=site[2],
            moments=grids,
        )


def decode_buffers(buffers: Sequence[bytes], want: set[str], fallback_icao: str = "") -> DecodedRadarData:
    icao = ""
    site = (float("nan"), float("nan"), float("nan"))
    vcp = 0
    sweeps: Dict[int, _SweepBuilder] = {}
    for buf in buffers:
        for _mtype, body in messages(buf):
            if len(body) < _MSG31_HEADER.size:
                continue
            (radar_id, ms_of_day, mjd, _az_num, az, _compr, _spare, _rlen, _az_res, _status,
             elev_num, _cut, el, _blank, _az_mode, nblocks) = _MSG31_HEADER.unpack_from(body, 0)
            if nblocks == 0 or _MSG31_HEADER.size + 4 * nblocks > len(body):
                continue
            pointers = struct.unpack_from(f">{nblocks}I", body, _MSG31_HEADER.size)
            has_vol = False
            named, icao = icao, icao or radar_id.decode("ascii", "replace").strip("\x00 ").upper()
            nyq = float("nan")
            radial_moments: List[Tuple[str, int, float, float, np.ndarray, np.ndarray]] = []
            for ptr in pointers:
                if ptr == 0 or ptr + 4 > len(body):
                    continue
                kind = bytes(body[ptr:ptr + 1])
                name = bytes(body[ptr + 1:ptr + 4])
                if kind == b"R" and name == b"VOL" and ptr + _VOL_BLOCK.size <= len(body):
                    has_vol = True
                    vol = _VOL_BLOCK.unpack_from(body, ptr)
                    lat, lon, height_m, feedhorn_m = vol[5], vol[6], vol[7], vol[8]
                    site = (float(lat), float(lon), float(height_m) + float(feedhorn_m))
                    vcp = int(vol[14])
                elif kind == b"R" and name == b"RAD" and ptr + _RAD_BLOCK.size <= len(body):
                    nyq = _RAD_BLOCK.unpack_from(body, ptr)[6] * 0.01
                elif kind == b"D" and ptr + _MOMENT_BLOCK.size <= len(body):
                    mname = MOMENT_ALIASES.get(name.decode("ascii", "replace"),
                                               name.decode("ascii", "replace").strip())
                    if mname in want:
                        radial_moments.append(_moment_values(body, ptr))
            if not has_vol:             # every beam carries this block; what has none is noise read as a beam
                icao = named
                continue
            sb = sweeps.setdefault(int(elev_num), _SweepBuilder())
            i = len(sb.az)
            sb.az.append(float(az))
            sb.el.append(float(el))
            sb.ts.append((int(mjd) - 1) * 86400.0 + int(ms_of_day) / 1000.0)
            sb.nyq.append(float(nyq))
            for mname, _ng, first_m, step_m, values, folded in radial_moments:
                key = MOMENT_ALIASES.get(mname, mname)
                sb.moments.setdefault(key, {})[i] = (values, folded)
                sb.geometry.setdefault(key, (first_m, step_m))
    if not icao:
        icao = (fallback_icao or "").upper()
    if not np.isfinite(site[0]) and icao in NEXRAD_SITES:
        lat, lon, alt = NEXRAD_SITES[icao]
        site = (float(lat), float(lon), float(alt))
    built = [sweeps[k].build(k, site) for k in sorted(sweeps)]
    stamps = [sw.timestamps_utc for sw in built if sw.n_radials]
    allts = np.concatenate(stamps) if stamps else np.zeros(0)
    return DecodedRadarData(
        icao=icao, site_lat=site[0], site_lon=site[1], site_alt_m=site[2], vcp=vcp, sweeps=built,
        n_radials_total=int(sum(sw.n_radials for sw in built)),
        min_timestamp_utc=float(allts.min()) if allts.size else 0.0,
        max_timestamp_utc=float(allts.max()) if allts.size else 0.0,
    )


def _want(moments: Sequence[str]) -> set[str]:
    return {MOMENT_ALIASES.get(m.strip().upper(), m.strip().upper()) for m in moments}


def decode_nexrad_bytes(raw: bytes, moments: Sequence[str] = ("REF", "VEL", "SW", "RHO"),
                        fallback_icao: str = "", decompress_workers: int = 1, whole: bool = False) -> DecodedRadarData:
    """Decode a whole Archive II volume or one real-time chunk held in memory (``whole``: see message_buffers)."""
    return decode_buffers(message_buffers(raw, workers=decompress_workers, whole=whole), _want(moments), fallback_icao)


def decode_nexrad_file(path: str | Path, moments: Sequence[str] = ("REF", "VEL", "SW", "RHO"),
                       fallback_icao: str = "", decompress_workers: int = 1) -> DecodedRadarData:
    """Decode an Archive II volume file.  One that is empty or ends in the middle of a record raises, so that
    a part is never counted as the whole volume."""
    return decode_nexrad_bytes(Path(path).read_bytes(), moments=moments, fallback_icao=fallback_icao,
                               decompress_workers=decompress_workers, whole=True)


def sweep_summary(dec: DecodedRadarData) -> Optional[Dict[str, object]]:
    """A short description of a decoded volume (for receipts and tests)."""
    if not dec.sweeps:
        return None
    return {"icao": dec.icao, "vcp": dec.vcp, "sweeps": len(dec.sweeps), "radials": dec.n_radials_total,
            "elevations_deg": [round(sw.elev_deg_mean, 2) for sw in dec.sweeps]}
