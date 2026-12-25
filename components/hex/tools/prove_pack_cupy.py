#!/usr/bin/env python3
"""Which images of a published kernel pack run the same code as the loaded CuPy's headers give.

usage: prove_pack_cupy.py prove --pack PACK.json --out FAMILY.json [--workers N] [--all] [--again FAMILY.json] [--add]
       prove_pack_cupy.py table FAMILY.json [FAMILY.json ...] --output src/hexcore/data/pack-cupy-headers.v1.json
       prove_pack_cupy.py carry --from DIR --to DIR --table src/hexcore/data/pack-cupy-headers.v1.json
       prove_pack_cupy.py earlier --packs DIR --earlier DIR --pins src/hexcore/data/on-demand-assets.json \
                                  --table src/hexcore/data/pack-cupy-headers.v1.json

A pack is bound to the NVRTC that made its images, not to the CuPy release (``woof.hex.kernel_pack.BINDING_KEYS``).  An
image whose source opens none of CuPy's own headers is the same under every CuPy.  One that does is served under another
CuPy only when the wheel's table names it, and this tool writes that table: ``prove`` runs in an environment that holds
the pack's NVRTC and the other CuPy, writes each such kernel as that CuPy writes it, compiles it for every architecture
of the pack with that CuPy's headers, and compares the two images: the same file, or the same instructions on the same
constants (:func:`same_code`; a newer header's unread trait constants change a file and nothing a card runs).  ``table``
keeps the sources that were equal for every architecture in every family given.  No card is used.

``--add`` puts what was not equal into the pack itself: each such kernel as this CuPy writes it, built with this CuPy's
headers, in a row that names them (``cupy_headers``) and serves no other CuPy.  With it a fresh install compiles nothing.
Without it those kernels, 16 of 608 in the CUDA 12 pack of December 2026, compiled in every new install's first run.

``--all`` also compiles the rows that open no CuPy header, to check the rule itself.  ``--again`` takes over what an
earlier proof of the same pack under the same CuPy found equal, and compiles only the rest.

THE BREAKAGE THIS ENDS (CuPy 14.3.0, 17 Dec 2026): the packs built under 14.2.0 served nothing on 14.3.0, so every fresh
install compiled every kernel in its first run, and the next CuPy release would have done the same again.
"""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import struct
import sys
import threading
import time

SCHEMA = "gpuwm-hex.pack-cupy-headers/v1"

#: ELF symbol and section constants used below.
_SHT_NOBITS, _SHT_SYMTAB, _SHT_REL, _SHT_RELA = 8, 2, 9, 4
#: The image's ``.nv.info`` attributes whose value starts with a symbol's index: frame, least and most stack, registers.
_BY_SYMBOL = {0x11, 0x12, 0x23, 0x2F}
#: A function's ``.nv.info`` attribute that is a list of symbol indexes: the outside functions it calls.
_EXTERNS = 0x0F
#: A function's ``.nv.info`` attribute that starts with a symbol's index: where its parameters lie in constant bank 0.
_PARAMETERS = 0x0A
#: SHFL with both its numbers in the instruction: they lie where another instruction names its constant bank.
_SHUFFLE = 0xF89


#: A name's part that says which release of CUB and Thrust CuPy bundles, behind its length (23THRUST_300102_SM_890_NS,
#: 16_V_300500_SM_890), and one that says which compilation unit a local symbol is of (_INTERNAL_00000000_7_kern_cu_...).
_RELEASE = re.compile(r"(\d\d)(?=(?:THRUST|CUB)_\d{6}_SM_|_V_\d{6}_SM_)")
_UNIT = re.compile(r"_INTERNAL_[0-9a-f]{8}_(\d+)_")


def plain_name(name):
    """A symbol's name without the bundled library's release and without the compilation unit's name."""
    out, at = [], 0
    while found := _RELEASE.search(name, at):
        out.append(name[at:found.start()] + "<CCCL>")
        at = found.end() + int(found[1])
    name = "".join(out) + name[at:]
    if found := _UNIT.search(name):
        # the unit's name with its length before it, then eight digits that are a hash of it
        name = name[:found.start()] + "<UNIT>" + name[found.end() + int(found[1]) + 9:]
    return name


def _attributes(data, symbols, function):
    """One ``.nv.info`` section as (format, attribute, value) triples, a symbol's index replaced by its name."""
    out, at = [], 0
    while at + 4 <= len(data):
        form, attribute, value = data[at], data[at + 1], data[at + 2:at + 4]
        at += 4
        if form == 4:  # the two bytes are the length of what follows
            size = int.from_bytes(value, "little")
            value = data[at:at + size]
            at += size
            if function and attribute == _EXTERNS:
                value = tuple(symbols[int.from_bytes(value[i:i + 4], "little")][0] for i in range(0, size, 4))
            elif attribute == _PARAMETERS if function else attribute in _BY_SYMBOL:
                value = (symbols[int.from_bytes(value[:4], "little")][0], value[4:])
        out.append((form, attribute, value))
    if at != len(data):
        raise ValueError("a .nv.info section does not end at an attribute")
    return out


def kernel_code(image):
    """What a card runs of a cubin, without what only names or counts things.

    For each function: its instructions, its relocations by symbol name, its constant banks and its attributes; for the
    image: each slot of constant bank 4 (the addresses of global symbols) by its offset, with the symbol's name and the
    symbol's own bytes.  Left out: the symbol and string tables, the section order, debug frames."""
    shoff, = struct.unpack_from("<Q", image, 0x28)
    size, count, names = struct.unpack_from("<HHH", image, 0x3A)
    heads = [struct.unpack_from("<IIQQQQIIQQ", image, shoff + i * size) for i in range(count)]
    strings = heads[names]
    text = image[strings[4]:strings[4] + strings[5]]

    def named(table, offset):
        return table[offset:table.index(b"\0", offset)].decode()

    sections = []
    for head in heads:
        body = b"" if head[1] in (0, _SHT_NOBITS) else image[head[4]:head[4] + head[5]]
        sections.append((named(text, head[0]), head, body))
    symbols = []
    for name, head, body in sections:
        if head[1] == _SHT_SYMTAB:
            table = sections[head[6]][2]
            for at in range(0, len(body), 24):
                label, info, other, section, value, length = struct.unpack_from("<IBBHQQ", body, at)
                symbols.append((plain_name(named(table, label)), section, value, length))

    def data_of(symbol):
        label, section, value, length = symbol
        if section in (0, 0xFFF1, 0xFFF2) or section >= len(sections):
            return (label, None)
        home, head, body = sections[section]
        if head[1] == _SHT_NOBITS:
            return (label, home, length)
        return (label, home, bytes(body[value:value + length]))

    functions, bank4, whole = collections.defaultdict(dict), {}, []
    for name, head, body in sections:
        if head[1] in (_SHT_REL, _SHT_RELA):
            step, rows = (16, "<QQ") if head[1] == _SHT_REL else (24, "<QQq"), []
            for at in range(0, len(body), step[0]):
                row = struct.unpack_from(step[1], body, at)
                rows.append((row[0], row[1] & 0xFFFFFFFF, symbols[row[1] >> 32], row[2] if len(row) > 2 else 0))
            target = sections[head[7]][0]
            if target == ".nv.constant4":
                for offset, kind, symbol, addend in rows:
                    bank4[offset] = (kind, data_of(symbol), addend)
            elif target.startswith(".text."):
                functions[target[6:]]["relocations"] = sorted((o, k, data_of(s), a) for o, k, s, a in rows)
            elif not target.startswith(".debug"):
                whole.append((name, [(o, k, s[0], a) for o, k, s, a in rows]))
        elif name.startswith(".text."):
            functions[name[6:]]["instructions"] = bytes(body)
            functions[name[6:]]["registers and flags"] = (head[2], head[7] >> 24)
        elif name.startswith(".nv.constant") and name.count(".") >= 2 and not name.startswith(".nv.constant4"):
            bank, _, function = name[len(".nv.constant"):].partition(".")
            functions[function]["constants " + bank] = bytes(body)
        elif name == ".nv.info":
            for form, attribute, value in _attributes(body, symbols, False):
                whole.append(("info", form, attribute, value))
        elif name.startswith(".nv.info."):
            functions[name[len(".nv.info."):]]["attributes"] = _attributes(body, symbols, True)
        elif name.startswith(".nv.shared.") or name.startswith(".nv.local."):
            functions[name.split(".", 3)[3]][name.split(".")[2] + " memory"] = head[5]
    return {"functions": dict(functions), "bank 4": bank4, "image": sorted(whole, key=repr)}


def _bank4_reads(functions):
    """The offsets in constant bank 4 the instructions can address, or None when one takes its offset from a register.

    From Volta on an instruction is 16 bytes; a constant operand has its offset over 4 in bits 40 to 53 and its bank in
    bits 54 to 58.  Every instruction whose bits read so counts, also one whose bits mean something else there: that can
    only ask for more equal slots."""
    reads = set()
    for parts in functions.values():
        code = parts.get("instructions", b"")
        for at in range(0, len(code), 16):
            low, = struct.unpack_from("<Q", code, at)
            if (low >> 54) & 31 == 4 and low & 0xFFF != _SHUFFLE:
                if low & 0xFFF in (0xB82, 0xABB) and (low >> 24) & 0xFF != 0xFF:
                    return None
                reads.add(((low >> 40) & 0x3FFF) * 4)
    return reads


def same_code(pack, here):
    """"" when two cubins run the same code on the same constants, else what differs first.

    A slot of bank 4 no instruction addresses may differ: a header's trait constants take slots whether or not a kernel
    reads them, and both images' instructions are the same bytes."""
    a, b = kernel_code(pack), kernel_code(here)
    if sorted(a["functions"]) != sorted(b["functions"]):
        return "functions"
    for name, parts in a["functions"].items():
        for part in sorted({*parts, *b["functions"][name]}):
            if parts.get(part) != b["functions"][name].get(part):
                return part
    if a["image"] != b["image"]:
        return "image attributes"
    reads = _bank4_reads(a["functions"])
    moved = [offset for offset in {*a["bank 4"], *b["bank 4"]} if a["bank 4"].get(offset) != b["bank 4"].get(offset)
             and (reads is None or offset in reads or offset + 4 in reads)]
    return f"bank 4, {len(moved)} of {len(a['bank 4'])} slots" if moved else ""


def compile_image(job):
    """(index, architecture, "same file", "same code", what differs first, or "error: ...")."""
    index, arch, source, options, name, pack = job
    from cupy.cuda import compiler
    from woof.hex.cuda_backend.aot import preserve_final_options
    target = arch.removeprefix("sm_")
    # CuPy's own selector asks for a card even when the target is named.
    compiler._get_arch_for_options_for_nvrtc = lambda selected=None: ("-arch=" + arch, "cubin")
    try:
        with preserve_final_options():
            image, _ = compiler._compile_using_nvrtc_no_warning(source, tuple(options), target, name)
    except Exception as error:  # reported per image; the table only holds images that were equal
        return index, arch, f"error: {type(error).__name__}: {str(error)[:300]}"
    if image == pack:
        return index, arch, "same file"
    return index, arch, same_code(pack, image) or "same code"


def in_fresh_workers(work, jobs, workers, per_worker=24):
    """``work(job)`` for every job, in no fixed order, in ``workers`` processes that are each replaced after ``per_worker`` jobs.

    NVRTC keeps memory from compile to compile (3 GB a worker after a hundred kernels), so a worker ends after a few dozen.
    Each lane renews a pool of one process.  ``ProcessPoolExecutor(max_tasks_per_child=...)`` is not used: while it
    replaces its workers it can be left with none and wait for ever.  A worker that is killed raises BrokenProcessPool here.
    """
    todo, lock, spawn = iter(jobs), threading.Lock(), multiprocessing.get_context("spawn")

    def lane():
        found = []
        while True:
            with concurrent.futures.ProcessPoolExecutor(1, mp_context=spawn) as pool:
                for _ in range(per_worker):
                    with lock:
                        job = next(todo, lane)
                    if job is lane:
                        return found
                    found.append(pool.submit(work, job).result())

    with concurrent.futures.ThreadPoolExecutor(workers) as lanes:
        for done in [lanes.submit(lane) for _ in range(workers)]:
            yield from done.result()


def held_after(args, nvrtc_package, headers):
    """What the proof of an earlier pack (``--after PACK PROOF``) shows for this one too: a kernel whose images are the same
    bytes in both, for every option set and architecture. The others are compiled here."""
    old, proof = args.after
    before = json.loads(proof.read_text(encoding="utf-8"))
    same = {"schema": SCHEMA, "pack_sha256": hashlib.sha256(old.read_bytes()).hexdigest(), "cupy_headers": headers,
            "nvrtc_package": nvrtc_package}
    if any(before[key] != value for key, value in same.items()):
        raise SystemExit(f"{proof}: not a proof of {old} under this CuPy")
    built = set(before["equal"].values())
    then, now = images_of(old, built), images_of(args.pack, built)
    moved = {key[0] for key in {*then, *now} if then.get(key) != now.get(key)}
    return {asked: source for asked, source in before["equal"].items() if source not in moved}


def prove(args):
    import cupy
    from woof.hex.cuda_backend import aot, aot_build, cupy_compat
    from woof.hex.kernel_pack import read_built, same_binding

    identity = aot.compiler_identity()
    built, rows = read_built(args.pack, identity, match=same_binding)
    texts = {row["source_sha256"]: row["source"] for row in aot_build.pack_inventory(compiler_family=identity["nvrtc"][0])}
    held = {}
    if args.again:
        before = json.loads(args.again.read_text(encoding="utf-8"))
        same = {"schema": SCHEMA, "pack_sha256": hashlib.sha256(args.pack.read_bytes()).hexdigest(),
                "cupy_headers": cupy_compat.header_key(), "nvrtc_package": identity["nvrtc_package"]}
        if any(before[key] != value for key, value in same.items()):
            raise SystemExit(f"{args.again}: not a proof of this pack under this CuPy")
        held = before["equal"]
    elif args.after:
        held = held_after(args, identity["nvrtc_package"], cupy_compat.header_key())
    jobs, want, missing = [], {}, set()
    for index, row in enumerate(rows):
        if row.get("cupy_headers"):
            continue                    # made with another CuPy's headers, and served to that CuPy only
        source = texts.get(row["source_sha256"])
        if source is None:
            missing.add(row["source_sha256"])
            continue
        options = tuple(aot.local_options(row["options"]))
        reaches = cupy_compat.reaches_bundled_header(source, options)
        if not reaches and not args.all:
            continue
        route = row.get("compiler_route")
        now = source
        if route is None:
            options += ("-ftz=true",)
            if row.get("compile_request"):
                now = cupy_compat.source_for_14_3(source)
                options = cupy_compat.final_options(options)
        elif route == "raw-nvrtc" and cupy_compat.adds_headers_itself():
            pass
        if aot.source_hash(now) in held:
            continue
        # NVRTC writes the program's name into some symbols, and CuPy's name holds the builder's folders: take the
        # pack's own, which is in the image where it matters.
        image = aot.Pack.image(row)
        named = re.search(rb"([0-9a-f]{40})_cubin_cu", image or b"")
        name = (row.get("compile_request") or {}).get("filename") or (
            named.group(1).decode() + ".cubin.cu" if named else "hex-aot.cu")
        want[index] = (row["source_sha256"], aot.source_hash(now), reaches, route or "cached", row["module_key"])
        jobs.append((index, row["arch"], now, options, name, image))
    print(f"{args.pack.name}: {len(rows)} images, {len(jobs)} to compile under CuPy {cupy.__version__}, "
          f"{len(missing)} sources not in this tree's inventory", file=sys.stderr, flush=True)
    started = time.time()
    sources, errors = collections.defaultdict(list), []
    # Largest first, so that one long compile does not stand alone at the end.
    jobs.sort(key=lambda job: -len(job[2]))
    for index, arch, got in in_fresh_workers(compile_image, jobs, args.workers):
        built_from, now, reaches, route, key = want[index]
        sources[built_from, now, reaches, route].append((arch, got))
        if got.startswith("error: "):
            errors.append((key, arch, got))
    tally = collections.Counter({"equal in the earlier proof": len(held)} if held else {})
    equal, unequal = dict(held), []
    for (built_from, now, reaches, route), found in sorted(sources.items()):
        same = all(got in ("same file", "same code") for _, got in found)
        verdict = "not equal" if not same else "same file" if all(got == "same file" for _, got in found) else "same code"
        tally[f"{'reaches a CuPy header' if reaches else 'no CuPy header'}, {route}: {verdict}"] += 1
        if same and reaches:
            equal[now] = built_from
        elif not same:
            unequal.append({"built_from": built_from, "now": now, "reaches": reaches, "route": route,
                            "not_equal": {arch: got for arch, got in found if got not in ("same file", "same code")}})
    added = add_rows(args, built, rows, want, unequal) if args.add else 0
    document = {"schema": SCHEMA, "pack": args.pack.name, "added": added, "pack_sha256": hashlib.file_digest(args.pack.open("rb"), "sha256").hexdigest(),
                "built_under": built, "cupy": cupy.__version__, "cupy_headers": cupy_compat.header_key(),
                "nvrtc_package": identity["nvrtc_package"], "architectures": sorted({job[1] for job in jobs}),
                "seconds": round(time.time() - started, 1), "tally": dict(tally), "equal": equal, "not_equal": unequal,
                "errors": errors[:20]}
    args.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: document[key] for key in ("pack", "cupy", "seconds", "tally")}), f"errors {len(errors)}", flush=True)


def _build(job):
    from woof.hex.cuda_backend.aot_build import compile_entry
    return job[0], compile_entry(job[1], job[2])


def add_rows(args, built, rows, want, unequal):
    """Write the pack again with an image, made here, of every kernel in ``unequal``; the number of images added."""
    from woof.hex.cuda_backend import aot_build, cupy_compat
    from woof.hex.kernel_pack import write
    texts = {row["source_sha256"]: row["source"] for row in aot_build.pack_inventory(compiler_family=built["nvrtc"][0])}
    chosen, headers, jobs = {(entry["built_from"], entry["now"]) for entry in unequal if entry["reaches"]}, cupy_compat.header_key(), []
    kept = {(row["source_sha256"], row["arch"], json.dumps(row.get("compile_request"), sort_keys=True), tuple(row["options"]))
            for row in rows if row.get("cupy_headers") == headers}
    for index, (built_from, now, reaches, route, key) in want.items():
        if (built_from, now) not in chosen:
            continue
        old = rows[index]
        source = texts[built_from] if now == built_from else cupy_compat.source_for_14_3(texts[built_from])
        row = {**{key: old[key] for key in ("options", "compile_request", "compiler_route", "physics_family") if key in old},
               "source": source, "source_sha256": now, "module_key": old["module_key"].replace(built_from, now)}
        if (now, old["arch"], json.dumps(row.get("compile_request"), sort_keys=True), tuple(row["options"])) not in kept:
            jobs.append((index, row, old["arch"]))
    made = [{**aot_build.without_include_paths(row), "cupy_headers": headers}
            for _, row in sorted(in_fresh_workers(_build, jobs, args.workers), key=lambda pair: pair[0])]
    write(args.pack, built, [*rows, *made])
    return len(made)


def proven_by_one(refused, proofs):
    """{compiler package: {now: built from}} of the kernels one compiler's proof found equal and another's did not. The
    pack of the second holds an image made with this CuPy's headers (``--add``); without this row the first's pack would
    hold neither that image nor leave to serve its own (woof.hex.cuda_backend.aot.proven_images)."""
    out = {}
    for package, equal, _ in proofs:
        own_refused = {now for other, _, not_equal in proofs if other == package for now in not_equal}
        for now, built in equal.items():
            if now in refused and now not in own_refused:
                out.setdefault(package, {})[now] = built
    return {package: dict(sorted(out[package].items())) for package in sorted(out)}


def proven_of(row, pack):
    """Every source of the pack file PACK the table's ROW lets another CuPy use: the common ones and its own compiler's."""
    package = json.loads(Path(pack).read_text(encoding="utf-8")).get("compiler", {}).get("nvrtc_package")
    return {*row["sources"].values(), *((row.get("one_compiler") or {}).get(package) or {}).values()}


def table(args):
    headers = {}
    for path in args.family:
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["schema"] == SCHEMA, path
        row = headers.setdefault(document["cupy_headers"], {"cupy": set(), "families": {}, "sources": None, "refused": set(), "proofs": []})
        row["cupy"].add(document["cupy"])
        row["families"][document["pack"]] = document["pack_sha256"]
        refused = {entry["now"] for entry in document["not_equal"]}
        row["refused"] |= refused
        row["proofs"].append((document["nvrtc_package"], document["equal"], refused))
        # A kernel of one family's catalog alone is proven by that family; one in several must be equal in each.
        row["sources"] = {**(row["sources"] or {}), **document["equal"]}
    out = {"schema": SCHEMA,
           "what": "images of the prebuilt kernel packs that run the same instructions on the same constants as the ones "
                   "another CuPy's headers give (tools/prove_pack_cupy.py); sources: the kernel as that CuPy writes it -> "
                   "the kernel the pack was built from",
           "headers": {key: {"cupy": sorted(row["cupy"]), "packs": dict(sorted(row["families"].items())),
                             "sources": {now: built for now, built in sorted(row["sources"].items()) if now not in row["refused"]},
                             "one_compiler": proven_by_one(row["refused"], row["proofs"])}
                       for key, row in sorted(headers.items())}}
    args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print({key: (row["cupy"], len(row["sources"])) for key, row in out["headers"].items()})


def images_of(path, sources):
    """{(source, options, architecture, request): the image's digest} of a pack's rows built from one of SOURCES."""
    rows = {}
    for entry in json.loads(Path(path).read_text(encoding="utf-8"))["entries"]:
        row = entry["arguments"]
        if row["source_sha256"] in sources:
            key = (row["source_sha256"], tuple(row["options"]), row["arch"], json.dumps(row.get("compile_request"), sort_keys=True))
            rows[key] = row["cubin_sha256"]
    return rows


def carry(args):
    """A rebuilt pack takes over the images of the one before it. Where it holds each proven image byte for byte, what was
    proven for the old pack holds for the new one, and the table names both; one image that differs is refused."""
    document = json.loads(args.table.read_text(encoding="utf-8"))
    for headers, row in document["headers"].items():
        for name, known in row["packs"].items():
            known = [known] if isinstance(known, str) else list(known)
            old, new = args.source / name, args.to / name
            digest = hashlib.sha256(old.read_bytes()).hexdigest()
            if digest not in known:
                raise SystemExit(f"{old} is not a pack this table was made from")
            proven = proven_of(row, old)
            before, after = images_of(old, proven), images_of(new, proven)
            changed = sorted(key[0][:12] for key in before if after.get(key) != before[key])
            if changed or set(after) - set(before):
                raise SystemExit(f"{name}: {len(changed)} proven images differ or are gone ({', '.join(changed[:6])}) and "
                                 f"{len(set(after) - set(before))} are new: prove this pack itself")
            row["packs"][name] = list(dict.fromkeys([*known, hashlib.sha256(new.read_bytes()).hexdigest()]))
            print(f"{headers[:12]} {name}: {len(before)} proven images, each the same bytes in the new pack")
    args.table.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8", newline="\n")


def earlier(args):
    """The published pack each pinned pack falls back to (its pin's ``earlier`` row) is served by the same table: the
    wheel reads the table by CuPy header key, whichever pack it loaded.  It holds for that pack when every image the
    earlier pack has of a proven source is the same bytes as the pinned pack's image of the same source, options,
    architecture and request, and the earlier pack has no image of a proven source the pinned one lacks (a source it
    lacks is a miss, which compiles).  Then the table names the earlier digest beside the pinned one; else nothing is
    written and the step stops.

    THE BREAKAGE THIS PREVENTS (0.7.15 packs, 21 Dec 2026): ``build_kernel_packs.py --tag`` writes the table from the
    proofs of the new packs alone, so the earlier packs the pins fall back to were no longer named, and nothing showed
    that the table's translations hold for them (tests/test_cupy_identity.py
    test_the_table_of_proven_images_is_for_the_pinned_packs)."""
    pins = json.loads(args.pins.read_text(encoding="utf-8"))["assets"]
    document = json.loads(args.table.read_text(encoding="utf-8"))
    wrong = []
    for headers, row in document["headers"].items():
        for name, pin in sorted(pins.items()):
            if pin.get("kind") != "kernel-pack" or not pin.get("earlier"):
                continue
            path = args.earlier / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != pin["earlier"]["sha256"]:
                wrong.append(f"{path} is not the earlier pack the pins name ({pin['earlier']['sha256'][:12]})")
                continue
            proven = proven_of(row, args.packs / name)
            now, then = images_of(args.packs / name, proven), images_of(path, proven)
            changed = sorted(key[0][:12] for key in then if key in now and now[key] != then[key])
            alone = sorted(key[0][:12] for key in then if key not in now)
            if changed or alone:
                wrong.append(f"{name}: {len(changed)} proven images of the earlier pack differ from the pinned pack's "
                             f"({', '.join(changed[:6])}) and {len(alone)} are not in it ({', '.join(alone[:6])})")
                continue
            known = row["packs"][name]
            known = [known] if isinstance(known, str) else list(known)
            row["packs"][name] = list(dict.fromkeys([pin["earlier"]["sha256"], *known]))
            print(f"{headers[:12]} {name}: the earlier pack holds {len(then)} of the pinned pack's {len(now)} proven images, "
                  "each the same bytes")
    if wrong:
        raise SystemExit("; ".join(wrong))
    args.table.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("prove")
    one.add_argument("--pack", type=Path, required=True)
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    one.add_argument("--all", action="store_true")
    one.add_argument("--again", type=Path)
    one.add_argument("--after", type=Path, nargs=2, metavar=("PACK", "PROOF"),
                     help="an earlier pack and its proof: a kernel with the same images there is not compiled again")
    one.add_argument("--add", action="store_true", help="add an image of every kernel that is not equal, made with this CuPy")
    two = commands.add_parser("table")
    two.add_argument("family", type=Path, nargs="+")
    two.add_argument("--output", type=Path, required=True)
    three = commands.add_parser("carry")
    three.add_argument("--from", dest="source", type=Path, required=True)
    three.add_argument("--to", type=Path, required=True)
    three.add_argument("--table", type=Path, required=True)
    four = commands.add_parser("earlier")
    four.add_argument("--packs", type=Path, required=True, help="the pinned packs")
    four.add_argument("--earlier", type=Path, required=True, help="the earlier packs the pins fall back to")
    four.add_argument("--pins", type=Path, required=True)
    four.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    return {"prove": prove, "table": table, "carry": carry, "earlier": earlier}[args.command](args)


if __name__ == "__main__":
    main()
