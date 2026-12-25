"""The files at woof's old program folder that hand over to recast-woof-rda.

Through 3.0.19 the woof wheel held the native programs in
``woof/libexec/bridges``.  They are in the package recast-woof-rda now, and
woof itself never looks in the old folder.  Published packages do: woof hex
through 0.7.14 and recast-woof-nam through 0.3.3 build the path from
``woof.__file__`` and accept any newer woof, so without these files an
upgrade of woof alone took away their GRIB readers, their WPS writer and
their NetCDF writer.

``setup.py`` writes :func:`contents` into the wheel.  A program's file is a
shell script that becomes the program (``exec``), so the exit code, the
standard streams and signals are the program's own.  A library's file is an
ELF object with no code whose one dependency is the library in recast-woof-rda;
``dlopen`` resolves every symbol through it.

Only Linux is served: both packages run there only.  This module imports
nothing of woof, because ``setup.py`` runs it by path.
"""

from __future__ import annotations

import struct

#: Where the wheel holds them, inside the ``woof`` package.
SUBDIR = "libexec/bridges"

#: The programs the published packages ask for at the old path, of the ones
#: the 3.0.19 wheel held.
PROGRAMS = (
    "gdt101_remap",
    "grib2_dump",
    "grib2_inventory",
    "met_intermediate",
    "rw_hex_points",
    "rw_mpas_hostprep",
    "rw_mpas_init",
    "rw_wrfbatch",
)

#: The libraries they load from there.
LIBRARIES = ("libnetcdf_writer.so",)

#: recast-woof-rda's programs, seen from the old folder.
_TARGET = "../../../recast_woof_native"

# The version is compared because another release's program must not answer:
# pip keeps the two packages equal, but `pip install --no-deps recast-woof` does not.
# readlink is only for a link to the script, whose own folder is elsewhere, and
# for a system-wide install on Red Hat, Fedora and SUSE, where pip puts the pure
# woof wheel under lib/ and the platform recast-woof-rda wheel under lib64/.
_SCRIPT = """\
#!/bin/sh
# woof @VERSION@: this program is in the package recast-woof-rda; this file starts it.
name=@NAME@
want=@VERSION@
home=${0%/*}/@TARGET@
if [ ! -d "$home" ] && link=$(readlink -f -- "$0"); then
    home=${link%/*}/@TARGET@
    site=${link%/woof/libexec/bridges/*}
    case $site in */lib/python3*) [ -d "$home" ] || home=${site%/lib/*}/lib64/${site##*/lib/}/recast_woof_native;; esac
fi
have=
if [ -f "$home/VERSION" ]; then read -r have < "$home/VERSION" || :; fi
if [ "$have" = "$want" ] && [ -f "$home/bridges/$name" ]; then exec "$home/bridges/$name" "$@"; fi
if [ "$have" = "$want" ]; then
    echo "woof $want: REFUSED: the installed recast-woof-rda $want has no $name for this system. Build it from the woof source and name it by its environment variable." >&2
elif [ -n "$have" ]; then
    echo "woof $want: REFUSED: $name comes from recast-woof-rda $want, and recast-woof-rda $have is installed. Run: python -m pip install recast-woof-rda==$want" >&2
else
    echo "woof $want: REFUSED: $name comes from the package recast-woof-rda, which is not installed beside woof. Run: python -m pip install recast-woof-rda==$want" >&2
fi
exit 127
"""


def script(name: str, version: str) -> bytes:
    """The file that becomes recast-woof-rda's program ``name``."""

    return (_SCRIPT.replace("@NAME@", name).replace("@VERSION@", version)
            .replace("@TARGET@", _TARGET).encode("ascii"))


def library(name: str) -> bytes:
    """An x86-64 shared object that only depends on recast-woof-rda's ``name``.

    The dependency is found through this file's run path (``DT_RPATH``):
    recast-woof-rda beside this package (``$ORIGIN``), or under ``lib64``, where a
    system-wide pip on Red Hat puts a platform wheel while this pure one goes
    under ``lib``.  A run path is searched before ``LD_LIBRARY_PATH``, so no
    library of the same name elsewhere answers while recast-woof-rda is
    installed.  The stack segment is declared without
    execute permission: glibc 2.41 refuses to open a library that does not
    say so.  The one loaded segment is writable because glibc relocates the
    dynamic table in place.
    """

    header, entry, programs = 64, 56, 3
    lib64 = [f"$ORIGIN/../../../../../../lib64/python3.{minor}{build}/site-packages/recast_woof_native/bridges"
             for minor in range(11, 17) for build in ("", "t")]
    run_path = ":".join([f"$ORIGIN/{_TARGET}/bridges", *lib64])
    strings = b"\0" + name.encode("ascii") + b"\0" + run_path.encode("ascii") + b"\0"
    symbols_at = header + entry * programs  # 232, a multiple of 8
    hash_at = symbols_at + 24  # the one symbol every table starts with: the undefined one
    dynamic_at = hash_at + 16
    needed, hash_, strtab, symtab, strsz, syment, rpath = 1, 4, 5, 6, 10, 11, 15
    strings_at = dynamic_at + 16 * 8
    dynamic = b"".join(struct.pack("<qQ", tag, value) for tag, value in (
        (needed, 1), (rpath, 2 + len(name)), (hash_, hash_at), (strtab, strings_at), (symtab, symbols_at),
        (strsz, len(strings)), (syment, 24), (0, 0)))
    size = strings_at + len(strings)
    ident = b"\x7fELF" + bytes((2, 1, 1, 0)) + bytes(8)
    shared_object, x86_64 = 3, 62
    elf = ident + struct.pack("<HHIQQQIHHHHHH", shared_object, x86_64, 1, 0, header, 0, 0,
                              header, entry, programs, 0, 0, 0)
    load, dynamic_type, stack, read_write = 1, 2, 0x6474E551, 6
    table = b"".join(struct.pack("<IIQQQQQQ", kind, read_write, at, at, at, length, length, align)
                     for kind, at, length, align in (
                         (load, 0, size, 0x1000), (dynamic_type, dynamic_at, len(dynamic), 8),
                         (stack, 0, 0, 16)))
    return elf + table + bytes(24) + struct.pack("<4I", 1, 1, 0, 0) + dynamic + strings


def contents(version: str) -> dict[str, bytes]:
    """File name -> bytes of everything the wheel holds in :data:`SUBDIR`."""

    files = {name: script(name, version) for name in PROGRAMS}
    files.update({name: library(name) for name in LIBRARIES})
    return files
