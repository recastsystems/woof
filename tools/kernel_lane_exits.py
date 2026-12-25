#!/usr/bin/env python3
"""Kernels whose columns can part at the exit of a loop and then share an address: none may be packed.

THE BREAKAGE THIS PREVENTS (3.0.20, a 3 km start over the Alps): the reflectivity left its search for the melting level from
inside a nested condition.  Nine columns of a group of 32 stayed behind the others, ran the rest of the kernel by
themselves, and the address of the kernel's work arrays, which the compiler keeps once for the group, was moved a second
time.  The forecast stopped with an illegal address; a loop counter moved twice would skip levels without a stop.

What it looks for in the machine code of each kernel: a plain ``BREAK`` that leaves a loop, and a warp-wide register
(``UR``) that is read after that place before it is set again, and written somewhere later.  Measured on an RTX 3080, an
RTX 4090 and an RTX 5070 Ti: columns part at the plain ``BREAK`` of the first two; the third has ``BREAK.RELIABLE``, where
none did.  Compute capability 10.0 and 12.0 write the plain form as well, and it counts there too.  The code is read in
the order of its addresses, so it can name a sound kernel, and that one is repaired too: whether columns part depends on
the timing of the card, and no trial clears a kernel (65 values of a glacier step differed once in 8,300 repeats).  The
repair is in the source: ask the whole condition in one test (``&`` and ``|``
for ``&&`` and ``||``), or end the loop by its own condition (``k >= 0 && !found``).

    python tools/kernel_lane_exits.py --nvdisasm NVDISASM PACK_OR_WHEEL_OR_FOLDER [...]

It ends with 1 when it names a kernel, with 2 when it could not read an image or found none.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import lzma
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_INSTRUCTION = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s*(.*?)\s*;")
_LABEL = re.compile(r"^\s*(\.L_x_\w+):")
_SECTION = re.compile(r"\s*\.section\s+\.text\.([^,\s]+)|\s*\.text\.(\S+):")
_BRANCH = re.compile(r"\bBRA\b[^`]*`\(?(\.L_x_\w+)")
_CONDITION = re.compile(r"@(!?U?P\w+)\s")
_LEAVES = re.compile(r"\bBREAK\b(?!\.RELIABLE)")
_NOT_A_WRITE = ("ST", "BR", "BSSY", "BSYNC", "BREAK", "CALL", "RET", "EXIT", "ISETP", "FSETP", "DSETP", "PLOP", "JMP",
                "NOP")


def functions(text: str):
    """``(name, lines)`` of every kernel in an ``nvdisasm`` listing."""
    name, body = None, []
    for line in text.splitlines():
        match = _SECTION.match(line)
        if match is None:
            body.append(line)
            continue
        found = match[1] or match[2]
        if found != name:
            if name and body:
                yield name, body
            name, body = found, []
    if name and body:
        yield name, body


def _registers(instruction: str) -> tuple[set, set, bool]:
    """The warp-wide registers an instruction reads and writes, and whether it stands under a condition."""
    body = re.sub(r"^@!?U?P\w+\s+", "", instruction)
    word, _, rest = body.partition(" ")
    parts = [part.strip() for part in rest.split(",")]
    written, read, first = set(), set(), 0
    if re.fullmatch(r"UR\d+", parts[0]) and not word.startswith(_NOT_A_WRITE):
        number, first = int(parts[0][2:]), 1
        written = set(range(number, number + (4 if ".128" in word else 2 if ".64" in word or "WIDE" in word else 1)))
    for part in parts[first:]:
        for match in re.finditer(r"\bUR(\d+)(\.64)?", part):
            read |= {int(match[1])} | ({int(match[1]) + 1} if match[2] else set())
    return read, written, body != instruction


def _condition(instruction: str) -> str:
    """The predicate an instruction stands under: ``P0``, ``!P0`` or, under none, an empty text."""
    match = _CONDITION.match(instruction)
    return match[1] if match else ""


def _landings(code, goes, at, ends) -> set[int]:
    """Where the columns that leave at the ``BREAK`` ``at`` go on; ``ends`` are the places right behind the loops around it.

    They hold its condition: a branch under the opposite one is not theirs, one under the same or none is.  Under another
    predicate, or once theirs has been set again, they may go either way and both places count.  A branch to a bare branch
    is followed, and without any they run on past the loop's last line.
    """
    def lands(to):
        for _ in range(8):
            if goes[to] is None or _condition(code[to]):
                break
            to = goes[to]
        return to

    mine, found = _condition(code[at]), set()
    other = (mine[1:] if mine.startswith("!") else "!" + mine) if mine else None
    for near in range(at + 1, len(code)):
        if near in ends:
            return found | {near}
        under = _condition(code[near])
        if goes[near] is not None:
            if under and under == other:
                continue
            found.add(lands(goes[near]))
            if not under or under == mine:
                return found
        elif re.match(r"(EXIT|RET|BRX|JMX)\b", code[near]):
            return found
        elif mine and mine != "?" and re.match(r"(@!?U?P\w+\s+)?\w*(SETP|PLOP|PSETP|R2P|LDP)", code[near]) \
                and re.search(rf"\b{mine.lstrip('!')}\b", re.sub(r"^@!?U?P\w+\s+", "", code[near])):
            mine, other = "?", None
    return found


def shared_after_exit(lines) -> set[int]:
    """The warp-wide registers a kernel shares after an exit where its columns can part."""
    code, places = [], {}
    for line in lines:
        label = _LABEL.match(line)
        if label:
            places[label[1]] = len(code)
        elif line.startswith("$__internal"):        # the compiler's own division and square root: no column parted there
            break
        else:
            match = _INSTRUCTION.match(line)
            if match:
                code.append(match[2])

    def target(instruction):
        match = _BRANCH.search(instruction)
        return places.get(match[1]) if match else None

    goes = [target(instruction) for instruction in code]
    loops = [(to, at) for at, to in enumerate(goes) if to is not None and to <= at]
    exits = set()
    for at, instruction in enumerate(code):
        if _LEAVES.search(instruction):
            around = [(low, high) for low, high in loops if low <= at <= high]
            landings = _landings(code, goes, at, {high + 1 for _, high in around})
            exits |= {to for to in landings if any(not low <= to <= high for low, high in around)}
    shared: set[int] = set()
    if exits:
        uses = [_registers(instruction) for instruction in code]
        for at in exits:
            set_again, wanted, later = set(), set(), set()
            for read, written, conditional in uses[at:]:
                wanted |= read - set_again
                set_again |= written - wanted if conditional else written
                later |= written
            shared |= wanted & later
    return shared


def named(listing: str) -> dict[str, list[int]]:
    """The kernels of an ``nvdisasm`` listing that share a register after such an exit."""
    found = {name: shared_after_exit(lines) for name, lines in functions(listing)}
    return {name: sorted(registers) for name, registers in found.items() if registers}


def _documents(path: Path):
    if path.is_dir():
        for file in sorted(path.rglob("*")):
            if file.name.endswith((".json", ".json.xz")):
                yield file.name, file.read_bytes()
    elif path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            for name in wheel.namelist():
                if name.endswith((".json", ".json.xz")):
                    yield f"{path.name}:{name}", wheel.read(name)
    else:
        yield path.name, path.read_bytes()


def images(path: Path):
    """``(pack, architecture, image)`` of every kernel image a pack, a wheel or a folder of packs holds."""
    for name, data in _documents(Path(path)):
        document = json.loads(lzma.decompress(data) if name.endswith(".xz") else data)
        if not isinstance(document, dict) or not isinstance(document.get("entries"), list):
            continue
        groups, open_group = document.get("groups") or {}, (None, b"")
        for entry in document["entries"]:
            row = entry.get("arguments") or {}
            where = row.get("cubin_group")
            if where:
                if open_group[0] != where["sha256"]:
                    open_group = where["sha256"], lzma.decompress(base64.b64decode(groups[where["sha256"]]))
                yield name, row.get("arch"), open_group[1][where["offset"]:where["offset"] + where["bytes"]]
            elif "cubin_xz_base64" in row:
                yield name, row.get("arch"), lzma.decompress(base64.b64decode(row["cubin_xz_base64"]))
            elif "cubin_base64" in row:
                yield name, row.get("arch"), base64.b64decode(row["cubin_base64"])


def whole(image: bytes) -> bytes:
    """The image with the zero bytes CuPy's compiler route drops from the end of its last table; without them the
    disassembler takes it for no ELF file."""
    end = (int.from_bytes(image[32:40], "little")
           + int.from_bytes(image[54:56], "little") * int.from_bytes(image[56:58], "little"))
    return image + bytes(min(max(0, end - len(image)), 64))


def listing(nvdisasm: str, image: bytes) -> str:
    handle, name = tempfile.mkstemp(suffix=".cubin")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(whole(image))
        done = subprocess.run([nvdisasm, "--print-code", name], capture_output=True, text=True)
    finally:
        os.unlink(name)
    if done.returncode or "/*0000*/" not in done.stdout:
        raise RuntimeError((done.stderr.strip() or "no code in the listing").splitlines()[-1][:200])
    return done.stdout


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nvdisasm", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("packs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    seen, faults, unread, waiting = set(), {}, 0, []

    def one(item):
        try:
            return item, named(listing(args.nvdisasm, item[2])), None
        except RuntimeError as error:
            return item, {}, str(error)

    def settle(pool):
        nonlocal unread
        for (pack, arch, _), kernels, error in pool.map(one, waiting):
            if error:
                unread += 1
                print(f"UNREAD {pack} {arch}: {error}")
            for kernel, registers in kernels.items():
                faults.setdefault((kernel, arch), (pack, registers))
        waiting.clear()

    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        for path in args.packs:
            for item in images(path):
                digest = hashlib.sha256(item[2]).digest()
                if digest in seen:
                    continue
                seen.add(digest)
                waiting.append(item)
                if len(waiting) >= 64:
                    settle(pool)
        settle(pool)
    for (kernel, arch), (pack, registers) in sorted(faults.items(), key=str):
        print(f"SHARED {kernel} {arch}: {len(registers)} register(s) after an exit where columns can part ({pack})")
    print(f"{len(seen)} images read, {unread} not read, {len(faults)} kernels named")
    return 1 if faults else 2 if unread or not seen else 0


if __name__ == "__main__":
    sys.exit(main())
