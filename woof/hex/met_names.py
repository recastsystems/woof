# SPDX-License-Identifier: Apache-2.0
"""The name of a WPS intermediate file, ``PREFIX:YYYY-MM-DD_HH``, on every system.

THE BREAKAGE THIS PREVENTS: Windows reads ':' in a file name as the start of an alternate data stream, so
``MET:2024-05-21_12`` there was an empty file ``MET`` and a stream the native writer could not rename into ("The
parameter is incorrect", os error 87): no regional forecast started on Windows.  There each ':' of the name is U+F03A,
the character Cygwin, MSYS2 and WSL store a ':' as, so the same folder still reads ``MET:...`` from those shells.  woof
names its exported intermediates the same way (woof.source_intermediate._met_name).  Linux names are unchanged."""
from __future__ import annotations

import os

#: The character a ':' of an intermediate's name is stored as.
COLON = "\uf03a" if os.name == "nt" else ":"


def met_name(prefix: str, stamp: str) -> str:
    """``PREFIX:STAMP``, as this system stores it."""
    return f"{prefix}:{stamp}".replace(":", COLON)


def met_glob(prefix: str, rest: str = "*") -> str:
    """The glob pattern of a prefix's intermediates (``rest``: what follows the ':', ``*`` by default)."""
    return f"{prefix}{COLON}{rest}"
