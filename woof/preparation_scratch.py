"""The part of a finished run's preparation that nothing reads any more.

A native HRRR preparation decodes every source field of every hour into
``native/native-bridge`` and builds the run's start and boundary files from
them: 6.9 GB of an 18 GB run of 12 hours, 87 of the 99 GB of a 48 hour one.  No
forecast, restart, continuation or map reads those fields; the sealed
preparation binds their checksum list alone
(:func:`woof.ingest.stream_resume.decoded_source`).  They used to stay on the
disk for good.

Once the forecast has finished they are removed and the checksum list is kept,
so the prepared start still runs, restarts and is reused.  Only the step that
builds nests reads the fields themselves, so a nested run repeated in the same
folder decodes them again from the files it downloaded.  A forecast that stopped
early keeps everything.  ``WOOF_KEEP_DECODED_SOURCE=1`` keeps them always.
"""
from __future__ import annotations

import os
from pathlib import Path

KEEP_ENV = "WOOF_KEEP_DECODED_SOURCE"
CHECKSUMS = "SHA256SUMS"


def _folder(prepared_root) -> Path:
    from woof.ingest.stream_resume import DECODED_SOURCE
    return Path(prepared_root) / DECODED_SOURCE


def drop_decoded_source(prepared_root) -> int:
    """Remove the decoded source fields of a finished run's preparation; the bytes freed.

    0 when there is none, when the preparation was never sealed, or when
    :data:`KEEP_ENV` keeps them.  A file that cannot be removed is left, and
    never fails the run that has just finished.
    """

    folder = _folder(prepared_root)
    if os.environ.get(KEEP_ENV, "").strip() not in ("", "0") or not (folder / CHECKSUMS).is_file():
        return 0
    freed = 0
    for path in sorted(folder.rglob("*"), reverse=True):
        try:
            if path.is_dir() and not path.is_symlink():
                path.rmdir()
            elif path != folder / CHECKSUMS:
                size = path.lstat().st_size
                path.unlink()
                freed += size
        except OSError:
            continue
    return freed


def decoded_source_dropped(prepared_root) -> bool:
    """Whether a sealed preparation's decoded fields are gone, so nests cannot be built from it."""

    folder = _folder(prepared_root)
    try:
        listed = (folder / CHECKSUMS).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return False
    names = [line.split(None, 1)[1].lstrip("*").strip() for line in listed if len(line.split(None, 1)) == 2]
    return any(not (folder / name).is_file() for name in names)
