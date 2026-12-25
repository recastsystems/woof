"""Index WPS geography archives so that single tiles can be read out of them over HTTP.

A ``.tar.bz2`` is a row of bzip2 blocks that each decompress alone (at most 900 kB), so a table of where every
block starts and of where every tile lies in the unpacked stream is enough to fetch one tile with a byte-range
request.  This writes that table, with each tile's SHA-256 and the text of every WPS ``index``, as
``woof/data/geog_tiles/<archive>.npz``; ``woof.geog_area`` reads it.

usage: python tools/build_geog_tile_index.py OUT ARCHIVE.tar.bz2...
"""
import bz2
import collections
import hashlib
import io
import json
import multiprocessing as mp
import os
import sys
import tarfile

import numpy as np

MAGIC = 0x314159265359
EOS = 0x177245385090


def find_marks(data, base_bits, limit_bits):
    """Bit positions of block and end marks in ``data`` (bytes), positions < limit_bits."""
    out = []
    for shift in range(8):
        for mark, kind in ((MAGIC, 0), (EOS, 1)):
            whole = (mark << (8 - shift)).to_bytes(7, "big")
            core = whole[1:6]       # the bytes the mark fills entirely at this shift
            at = data.find(core)
            while at >= 0:
                if at and (int.from_bytes(data[at - 1:at + 6], "big") >> (8 - shift)) & ((1 << 48) - 1) == mark:
                    pos = (at - 1) * 8 + shift
                    if pos < limit_bits:
                        out.append((base_bits + pos, kind))
                at = data.find(core, at + 1)
    return out


def decode(args):
    raw, bit, bits, level = args
    n = int.from_bytes(raw, "big") >> (8 * len(raw) - bit - bits)
    n &= (1 << bits) - 1
    # block | end mark | combined crc (one block: its own crc) , padded
    crc = (n >> (bits - 80)) & 0xFFFFFFFF
    n = (((n << 48) | EOS) << 32) | crc
    total = bits + 80
    pad = -total % 8
    body = (n << pad).to_bytes((total + pad) // 8, "big")
    return bz2.decompress(b"BZh" + level + body)


def index(path, out, workers=None):
    """Write the table of one archive; ``workers`` is a pool, by default eight processes."""
    name = os.path.basename(path)
    size = os.path.getsize(path)
    marks = []
    step = 4 << 20
    with open(path, "rb") as f:
        head = f.read(4)
        level = head[3:4]
        jobs = [(path, s, min(step, size - s)) for s in range(0, size, step)]
    with workers or mp.Pool(min(8, os.cpu_count())) as pool:
        for part in pool.imap(scan, jobs):
            marks += part
        marks.sort()
        blocks = []
        for (a, k), nxt in zip(marks, marks[1:]):
            if k == 0:
                blocks.append((a, nxt[0] - a))
        ends = [m for m in marks if m[1] == 1]  # a mark inside a block's own data would make the decoder fail
        print(name, size, "blocks", len(blocks), "streams", len(ends), flush=True)
        sizes = []
        members = {}
        texts = {}
        reader = Chunks(ahead(pool, load, ((path, a, n, level) for a, n in blocks)), sizes)
        with tarfile.open(fileobj=reader, mode="r|", bufsize=1 << 20) as tar:
            for m in tar:
                if not m.isfile():
                    if not m.isdir():
                        print("  other", m.name, m.type)
                    continue
                h = hashlib.sha256()
                f = tar.extractfile(m)
                while b := f.read(1 << 20):
                    h.update(b)
                    if m.name.endswith("/index"):
                        texts[m.name] = texts.get(m.name, "") + b.decode("utf-8")
                members[m.name] = (m.offset_data, m.size, h.hexdigest())
        while reader.read(1 << 20):
            pass
    bit = np.array([b[0] for b in blocks], np.int64)
    np.savez_compressed(
        os.path.join(out, name + ".npz"), schema=1, archive_bytes=size, level=int(level),
        block_step=np.diff(bit, prepend=0).astype(np.int64), block_bits=np.array([b[1] for b in blocks], np.uint32),
        block_size=np.array(sizes, np.uint32), member=np.array(list(members)),
        member_offset=np.array([v[0] for v in members.values()], np.int64),
        member_size=np.array([v[1] for v in members.values()], np.int64),
        member_sha256=np.frombuffer(b"".join(bytes.fromhex(v[2]) for v in members.values()), np.uint8).reshape(-1, 32),
        index_text=json.dumps(texts, sort_keys=True))
    print(name, "members", len(members), "unpacked", sum(sizes), flush=True)


def ahead(pool, work, jobs, depth=64):
    """imap that keeps at most ``depth`` results waiting: a whole archive is 13 GB unpacked."""
    waiting = collections.deque()
    for job in jobs:
        waiting.append(pool.apply_async(work, (job,)))
        if len(waiting) >= depth:
            yield waiting.popleft().get()
    while waiting:
        yield waiting.popleft().get()


def scan(job):
    path, start, n = job
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(n + 16)
    data += b"\0" * 8
    return find_marks(data, start * 8, n * 8)


def load(job):
    path, bit, bits, level = job
    with open(path, "rb") as f:
        f.seek(bit // 8)
        raw = f.read((bit % 8 + bits + 7) // 8)
    return decode((raw, bit % 8, bits, level))


class Chunks(io.RawIOBase):
    def __init__(self, parts, sizes):
        self.parts, self.sizes, self.left = parts, sizes, b""
    def readable(self):
        return True
    def read(self, n=-1):
        out = []
        while n:
            if not self.left:
                self.left = memoryview(next(self.parts, b""))  # a slice of bytes would copy the rest each time
                if not self.left:
                    break
                self.sizes.append(len(self.left))
            take, self.left = self.left[:n], self.left[n:]
            out.append(take)
            n -= len(take)
        return b"".join(out)


if __name__ == "__main__":
    os.makedirs(sys.argv[1], exist_ok=True)
    for path in sys.argv[2:]:
        index(path, sys.argv[1])
