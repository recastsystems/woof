"""MPAS-A's names and descriptions for the fields the ArWen-physics and ``gfs_v17`` routes write in ``cuda-history``.

A field has one name on every route. THE BREAKAGE THIS PREVENTS (0.7.13): the default globe called 2 m temperature ``t2``
and a region on an MPAS suite ``t2m``, so a script written for one failed on the other. The frames carry MPAS's names
now, and the names they had before are still there: both open the same data in the file (an HDF5 hard link), which is
written once. The old names go after one release.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Iterable

#: {name the frame has had: MPAS-A's name (Registry.xml)}.
NAMES = {
    "t2": "t2m",
    "tsk": "skintemp",
    "pblh": "hpbl",
    "olr": "olrtoa",
    "glw": "lwdnb",
    "swdown": "swdnb",
    "u_zonal": "uReconstructZonal",
    "v_meridional": "uReconstructMeridional",
    "normal_u": "u",
}
_H5F_ACC_RDWR = 1


def long_name(name: str) -> str | None:
    """MPAS-A's own description of a history field, by either name; None for a field MPAS-A does not have."""
    from .streams_v842 import field_definition

    try:
        return str(field_definition(NAMES.get(name, name))["attrs"]["long_name"]).strip() or None
    except (KeyError, ValueError, TypeError):
        return None


def is_second_name(name: str, present: Iterable[str]) -> bool:
    """Whether ``name`` is MPAS-A's name for a field that ``present`` (a file's names) holds under its old name too, so a
    reader that copies every variable copies the field once."""
    return any(new == name and old in present for old, new in NAMES.items())


def missing_names(present: Iterable[str]) -> dict[str, str]:
    """{name in the frame: the MPAS name to add}; a name the frame already uses for a field of its own is left alone."""
    here = set(present)
    return {old: new for old, new in NAMES.items() if old in here and new not in here}


def add_names(path: Path, present: Iterable[str]) -> list[str]:
    """Give each field of a closed frame its MPAS name too; returns the names added ([] where this host's netCDF library
    offers no HDF5 to do it with, and the frame then has the old names only)."""
    from .history_deflate import _loaded_hdf5
    from .netcdf_lock import NETCDF

    wanted = missing_names(present)
    library = _loaded_hdf5() if wanted else None
    if library is None:
        return []
    hdf5 = ctypes.CDLL(library)
    hid = ctypes.c_int64
    hdf5.H5Fopen.restype, hdf5.H5Fopen.argtypes = hid, [ctypes.c_char_p, ctypes.c_uint, hid]
    hdf5.H5Fclose.restype, hdf5.H5Fclose.argtypes = ctypes.c_int, [hid]
    link = hdf5.H5Lcreate_hard
    link.restype, link.argtypes = ctypes.c_int, [hid, ctypes.c_char_p, hid, ctypes.c_char_p, hid, hid]
    with NETCDF:
        file = hdf5.H5Fopen(str(path).encode(), _H5F_ACC_RDWR, 0)
        if file < 0:
            raise OSError(f"{path}: HDF5 could not open the frame it has just written")
        try:
            added = [new for old, new in wanted.items() if link(file, old.encode(), file, new.encode(), 0, 0) >= 0]
        finally:
            closed = hdf5.H5Fclose(file)
        if closed < 0 or len(added) != len(wanted):
            raise OSError(f"{path}: could not add the names {sorted(set(wanted.values()) - set(added))}")
    return added
