"""The geography a hex run's mesh static reads, fetched by the run itself where the machine has none.

The fetch, its one line, its disk check and its switch (``WOOF_GEOG_FETCH=off``) are ``woof go``'s own
(``woof.run_geography``); this file says which datasets a mesh reads. A folder named with ``--geog`` is the caller's
and is never written to.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

from .errors import MpasPortError

#: How the messages below say "bring your own".
_OWN_TREE = "name a complete archive with --geog"


class GeographyRefusal(MpasPortError):
    """The geography is absent and cannot be fetched; the message says why and what to run."""


def stage_door_geography(explicit: str | Path | None = None, *, say: Callable[[str], Any] | None = None,
                         fetch: Callable[..., Any] | None = None) -> list[str]:
    """Fetch what the mesh static reads and this machine lacks; returns the archives fetched, ``[]`` when none were.

    One line on the terminal says what is downloaded, how large it is and where it goes, before the first byte; ``say``
    (a door's run log) is given the same line."""
    from woof import geog_assets, run_geography, rustwx_static

    if explicit is not None or run_geography.switched_off():
        return []   # the doors' own refusals name what is missing, as before
    root = Path(rustwx_static.default_geog_root() or geog_assets.default_geog_root())
    missing = rustwx_static.missing_geog_datasets(root)
    if not missing:
        return []

    def standard_error(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    def both(line: str) -> None:
        standard_error(line)
        if say is not None:
            say(line)

    try:
        wanted = run_geography.stage_run_geography(root, rustwx_static.fetchable_for(missing), reader="the mesh",
                                                   own_tree=_OWN_TREE, say=both, progress=standard_error, fetch=fetch)
    except run_geography.RunGeographyError as error:
        raise GeographyRefusal(str(error)) from error
    left = rustwx_static.missing_geog_datasets(root)
    if left:
        raise GeographyRefusal(f"{root} still lacks {', '.join(left)} after the fetch; stage them with "
                               f"`{run_geography.fetch_command(root, wanted)}`, or {_OWN_TREE}.")
    return wanted
