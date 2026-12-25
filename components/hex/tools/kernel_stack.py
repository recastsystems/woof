#!/usr/bin/env python3
"""The stack each kernel of a pack takes per thread, held to a stated number.

usage: kernel_stack.py PACK.json [PACK.json ...] [--write]

The driver sizes a card's local-memory store as the widest frame any kernel has asked for, times every thread the card can
hold, outside CuPy's pool and outside every memory price: 20,480 bytes a thread is about 3.7 GiB on a 24 GB card of 196,608 threads.  A kernel
may take LIMIT bytes; one that takes more is named with its own number in tools/kernel_stack_limits.json.
``tools/build_kernel_packs.py`` runs this on every pack it makes.  ``--write`` states today's numbers.

THE BREAKAGE THIS PREVENTS (0.7.15's candidate, 21 Dec 2026): woof raised a layer limit from 128 to 1,280, hex's longwave
march took its array sizes from it, and hrrrv5 held about 9,350 MiB where the door prices 5,854. No test saw it.
"""
from __future__ import annotations

import argparse
import base64
import json
import lzma
import struct
import sys
from pathlib import Path

LIMIT = 4096
TABLE = Path(__file__).resolve().with_name("kernel_stack_limits.json")
_FRAME_SIZE, _MIN_STACK_SIZE, _SIZED_VALUE = 0x11, 0x12, 4


def stacks(cubin: bytes) -> dict[str, int]:
    """Bytes of stack per thread of each kernel of one compiled image, from its .nv.info section."""
    if cubin[:4] != b"\x7fELF":
        raise ValueError("not a compiled image")
    table, = struct.unpack_from("<Q", cubin, 40)
    size, count, names = struct.unpack_from("<HHH", cubin, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", cubin, table + i * size) for i in range(count)]

    def text(at: int) -> str:
        return cubin[at:cubin.index(b"\0", at)].decode()

    by_name = {text(sections[names][4] + s[0]): s for s in sections}
    symbols = by_name[".symtab"]
    strings = sections[symbols[6]][4]
    found: dict[str, int] = {}
    info = by_name.get(".nv.info")
    if info is None:
        return found
    at, end = info[4], info[4] + info[5]
    while at < end:
        form, attribute, length = struct.unpack_from("<BBH", cubin, at)
        at += 4
        if form != _SIZED_VALUE:
            continue
        if attribute in (_FRAME_SIZE, _MIN_STACK_SIZE) and length >= 8:
            symbol, value = struct.unpack_from("<II", cubin, at)
            name = text(strings + struct.unpack_from("<I", cubin, symbols[4] + 24 * symbol)[0])
            if not name.startswith("$"):
                found[name] = max(found.get(name, 0), value)
        at += length
    return found


def widest(pack: Path) -> dict[str, int]:
    """The widest stack of each kernel name over every image of a pack file."""
    out: dict[str, int] = {}
    for entry in json.loads(Path(pack).read_text(encoding="utf-8"))["entries"]:
        image = lzma.decompress(base64.b64decode(entry["arguments"]["cubin_xz_base64"]))
        for name, value in stacks(image).items():
            out[name] = max(out.get(name, 0), value)
    return out


def over(found: dict[str, int], stated: dict[str, int]) -> list[str]:
    """One line for each kernel that takes more stack than its stated number, or than LIMIT without one."""
    return [f"{name} takes {value:,} bytes of stack per thread; {stated.get(name, LIMIT):,} are stated"
            for name, value in sorted(found.items()) if value > stated.get(name, LIMIT)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("packs", nargs="+", type=Path)
    parser.add_argument("--write", action="store_true", help="state what these packs take")
    args = parser.parse_args(argv)
    found: dict[str, int] = {}
    for pack in args.packs:
        for name, value in widest(pack).items():
            found[name] = max(found.get(name, 0), value)
    if args.write:
        TABLE.write_text(json.dumps({n: v for n, v in sorted(found.items()) if v > LIMIT}, indent=1) + "\n", encoding="utf-8")
    wrong = over(found, json.loads(TABLE.read_text(encoding="utf-8")))
    print("\n".join(wrong) or f"{len(found)} kernels within their stated stack")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
