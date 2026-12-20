"""The geography a run reads, fetched by the run itself where the machine has none.

THE BREAKAGE THIS PREVENTS (WOOF 1.2.10, a clean install on a fresh home, 19 Dec 2026): ``woof hex regional`` and
``woof go`` each stopped before their first stage on a new machine until ``woof fetch-geog`` had been run by hand. The
datasets are the public pinned ones that command stages, from the same source, checked the same way, into the same
folder, so the next run and every other command find them there.

Only the machine's own default folder is written to (``woof.geog_assets.default_geog_root``). A folder named on the
command line or in a configuration is the caller's, and a run that finds it incomplete stops and says so, as before.
``WOOF_GEOG_FETCH=off`` keeps that stop everywhere (a metered connection, a machine with no network).
"""
from __future__ import annotations

import os
import shlex
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable

FETCH_ENV = "WOOF_GEOG_FETCH"
#: Left free on the disk beside the download and the unpacked datasets: the run still writes its own files.
DISK_MARGIN_BYTES = 5_000_000_000


class RunGeographyError(RuntimeError):
    """The geography is absent and cannot be fetched; the message says why and what to run."""


def switched_off() -> bool:
    return os.environ.get(FETCH_ENV, "").strip().lower() in ("0", "off", "no", "false")


def may_fetch_into(root: str | Path) -> bool:
    """Whether a run fetches into ``root``: the machine's default folder, with the switch not off."""
    from woof.geog_assets import default_geog_root
    if switched_off():
        return False
    return Path(root).expanduser().resolve() == Path(default_geog_root()).expanduser().resolve()


def free_bytes(root: str | Path) -> int:
    where = Path(root).expanduser().absolute()
    while not where.exists() and where != where.parent:
        where = where.parent
    return shutil.disk_usage(where).free


def fetch_command(root: str | Path, datasets: Iterable[str]) -> str:
    return f"woof fetch-geog --root {shlex.quote(str(root))} --datasets {','.join(datasets)}"


def command_for_paths(root: str | Path, paths: Iterable[str | Path]) -> str | None:
    """The command that stages the dataset folders ``paths`` under ``root``; ``None`` where one has no archive.

    For the commands that stop instead of fetching (``woof downscale``): their checks know folders, and an archive may
    hold several (``soilgrids/texture_top``)."""
    from woof.geog_assets import GEOG_ARCHIVES
    names = dict.fromkeys(Path(path).relative_to(root).parts[0] for path in paths)
    known = {archive.dataset for archive in GEOG_ARCHIVES}
    return fetch_command(root, names) if names and set(names) <= known else None


def what_is_fetched(root: str | Path, datasets: Iterable[str], *, reader: str) -> str:
    """``'topo_gmted2010_30s, ... into ROOT for READER, once for this machine: ~2.6 GB compressed, ~29 GB unpacked'``"""
    from woof.geog_assets import size_phrase
    names = tuple(datasets)
    return f"{', '.join(names)} into {root} for {reader}, once for this machine: {size_phrase(names)}"


def stage_run_geography(root: str | Path, datasets: Iterable[str], *, reader: str, own_tree: str,
                        say: Callable[[str], Any], progress: Callable[[str], Any],
                        fetch: Callable[..., Any] | None = None) -> list[str]:
    """Fetch ``datasets`` into ``root``; returns their names.

    ``say`` is given one line with what is downloaded, how large it is and where it goes, before the first byte.
    ``reader`` is what reads them ("the mesh"), ``own_tree`` how the caller names a complete folder of their own."""
    from woof import geog_assets

    root, names = Path(root), tuple(datasets)
    command = fetch_command(root, names)
    archives = [geog_assets.archive_for(name) for name in names]
    need = sum(item.archive_bytes + item.extracted_bytes for item in archives) + DISK_MARGIN_BYTES
    free = free_bytes(root)
    if free < need:
        raise RunGeographyError(
            f"{reader} reads geography that is not on this machine ({', '.join(names)}), and the disk of {root} has "
            f"{free / 1e9:.1f} GB free where fetching it takes {need / 1e9:.1f} GB ({geog_assets.size_phrase(names)}). "
            f"Free the space, set ${geog_assets.WPS_GEOG_ENV} to a folder on a larger disk, or {own_tree}. Nothing was "
            "downloaded.")
    say("geography: fetching " + what_is_fetched(root, names, reader=reader))
    try:
        (fetch or geog_assets.fetch_geog)(root=root, datasets=names, source="hf", progress=progress)
    except (geog_assets.GeogFetchError, OSError, ValueError) as error:
        raise RunGeographyError(
            f"fetching the geography {reader} reads into {root} failed ({error}). Run the same command again (a "
            f"partial download goes on where it stopped), stage it with `{command}`, or {own_tree}.") from error
    return list(names)
