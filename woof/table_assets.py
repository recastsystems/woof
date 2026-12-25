"""``woof fetch-tables``: stage externalized physics table assets.

Most packaged lookup tables ship inside the wheel and the repository.
The exceptions are the *externalized* assets named here: files whose
size exceeds distribution-channel limits, published as versioned GitHub
release assets and staged into the resolved table root on demand.
Currently that is the two largest classic Thompson coefficient tables:

- ``freezeH2O.dat`` (243 MiB): over GitHub's 100 MiB blob limit, so it
  is absent from both the repository and the wheel/sdist -- every
  install fetches it once.
- ``qr_acr_qg_V4.dat`` (71 MiB): fits in the repository (git-clone
  installs already have it; fetch-tables verifies and moves on) but
  would push the wheel and sdist over PyPI's 100 MB per-file cap, so
  wheel installs fetch it.

The staging contract is the model's own: every byte that lands in the
table root is verified against the exact size and SHA-256 pins in
:data:`woof.core.thompson_contract.CLASSIC_TABLE_ASSETS` -- the same
pins every ``mp_physics=8`` run enforces at load -- *before* the file is
atomically moved into place.  A mismatched download is deleted and
refused, never installed. A damaged asset in the self-chosen staging
root is replaced atomically from a verified packaged copy; an explicit
mirror with wrong bytes is refused. The command is
idempotent: with all assets present and byte-valid it verifies and
exits 0 without touching the network.

``--from DIR`` stages from a local directory (offline/air-gapped
installs) under the same verification.  ``WOOF_TABLE_ASSET_URL_BASE``
overrides the download base URL (mirrors); the asset filename is
appended to it either way.  ``WOOF_BRIDGE_ASSET_URL_BASE`` (the bridge
and kernel-image base) is used for a table only where it holds the file.

``--wif`` adds ONE more externalized asset to the same transaction: the
225 MB ``QNWFA_QNIFA_SIGMA_MONTHLY.dat`` global monthly aerosol
climatology the mp=28 WIF ingest reads
(:mod:`woof.ingest.wif_dataset` holds its pin and its acquisition
route).  It is opt-in rather than default because it is an INPUT
DATASET, not a coefficient table: no scheme selection makes it
mandatory, only ``aer_init_opt=1`` with ``wif_input_opt=1`` does, and a
default install must not be asked for a quarter-gigabyte it will never
open.  It stages into ``~/.woof/wif`` -- its own root, because a table
root is validated as a complete set and a WPS intermediate file inside
one would make "complete" unanswerable -- under the identical
verify-then-atomically-install contract, since the reason both files
are externalized is one reason: the release checklist's size gates.

WHERE the bytes land moved once, deliberately.  This command used to
stage into whatever ``thompson_table_root()`` resolved to, which on a
wheel install is *inside site-packages* -- so the 315 MiB a user had
just paid for was deleted by the next ``pip install --upgrade`` or venv
rebuild, silently, and the failure surfaced as a bare
``FileNotFoundError`` traceback in the middle of a forecast that had
already paid for fetch and preprocessing.  Staging now targets
``~/.woof/tables/thompson`` (:func:`woof.physics_compat
.user_thompson_table_root`), beside ``~/.woof/bridges``, and the
staged root is made *complete*: the assets that do ship in the package
are copied in beside the downloaded ones, because a root is validated
as a whole set and a half-staged directory would resolve to nothing.
An install whose packaged root is already complete -- every git clone,
and every wheel that staged into site-packages before this change --
is left exactly where it is.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import shutil
import sys
import tomllib
import uuid

from woof import bridges
from woof import fetch_guard
from woof.progress import ByteCounter
from woof.core.thompson_contract import (
    CLASSIC_TABLE_ASSETS,
    TableAsset,
    validate_table_assets,
)
from woof.geog_assets import _rw_asset, GeogFetchError
from woof.timeline.ledger import span

TABLE_SOURCE_PATH = Path(__file__).parent / "data" / "table_sources.v1.toml"


def table_source_rows(asset: TableAsset) -> tuple[dict, ...]:
    """Mirror choices are metadata. Every choice retains the canonical raw pin."""
    with TABLE_SOURCE_PATH.open("rb") as source:
        raw = tomllib.load(source)
    if raw.get("schema") != "gpuwm-table-sources-v1":
        raise TableAssetError("table source schema is unknown; source versions cannot be bound to the pinned coefficients")
    return tuple(row for row in raw["source"] if row["filename"] == asset.filename
                 and row["sha256"] == asset.sha256 and row["bytes"] == asset.bytes)


#: The bridge and kernel-image asset base (woof.bridge_assets.ASSET_URL_BASE_ENV),
#: spelled here so this module does not import the bridge machinery to read it.
BRIDGE_ASSET_URL_BASE_ENV = "WOOF_BRIDGE_ASSET_URL_BASE"


def _bridge_base_folder() -> Path | None:
    """The local folder ``WOOF_BRIDGE_ASSET_URL_BASE`` names (a path or file:// URL), else None."""
    value = os.environ.get(BRIDGE_ASSET_URL_BASE_ENV, "").strip()
    if not value:
        return None
    if value.lower().startswith("file://"):
        from urllib.parse import urlparse
        from urllib.request import url2pathname
        return Path(url2pathname(urlparse(value).path))
    if "://" in value:
        return None
    return Path(value).expanduser()


def _bridge_base_source(asset: TableAsset) -> str | None:
    """Where the bridge asset base offers ``asset``, or None when it does not hold it.

    The bridge base is the offline form for the bridge bundle and the kernel
    images, and an offline packet folder carries those, not the tables.  It
    used to be taken as the table mirror outright (for every table but the two
    classic externalized ones, and for the WIF dataset), so with it pointed at
    a packet folder ``woof fetch-tables --wif`` and the Thompson fork tables
    looked for their files there ("missing scheme" for a path, "No such file"
    for a file:// URL) and never reached their pinned public sources; a regional
    start then refused for want of the WIF dataset (3.0.8 packet, 30 Nov).  Now
    it is one candidate: a local folder is used only when it holds the file, and
    a remote base is tried first and passed over when it does not answer with it.
    """
    folder = _bridge_base_folder()
    if folder is not None:
        candidate = folder / asset.filename
        return candidate.resolve().as_uri() if candidate.is_file() else None
    value = os.environ.get(BRIDGE_ASSET_URL_BASE_ENV, "").strip()
    return value.rstrip("/") + "/" + asset.filename if value else None


def offline_table_remedy(asset: TableAsset, offline_command: str = "woof fetch-tables --from DIR") -> str:
    """What an offline site puts where, so ``asset`` stages without a network."""
    pin = f"{asset.filename} ({asset.bytes:,} B, SHA-256 {asset.sha256[:12]}...)"
    folder = _bridge_base_folder()
    if folder is not None:
        state = ("its copy there did not stage, above" if (folder / asset.filename).is_file()
                 else f"it holds no {asset.filename} now")
        return (f"offline: place {pin} in {folder}, the folder {BRIDGE_ASSET_URL_BASE_ENV} names "
                f"({state}), and re-run; or stage it from any folder "
                f"holding it with `{offline_command}`, or set {ASSET_URL_BASE_ENV} to a mirror carrying it")
    return (f"offline: stage {pin} from a folder holding it with `{offline_command}`, or set "
            f"{ASSET_URL_BASE_ENV} to a mirror carrying it")


def fetch_asset_from_sources(root: Path, asset: TableAsset, *,
                             offline_command: str = "woof fetch-tables --from DIR") -> Path:
    override = os.environ.get(ASSET_URL_BASE_ENV, "").strip()
    if override:
        return _fetch_asset_from_url(root, asset, override.rstrip("/") + "/" + asset.filename,
                                     offline_command=offline_command)
    errors = []
    bridge_source = _bridge_base_source(asset)
    if bridge_source is not None:
        try:
            print(f"woof fetch-tables: {asset.filename}: trying {bridge_source} "
                  f"({BRIDGE_ASSET_URL_BASE_ENV})", file=sys.stderr)
            return _fetch_asset_from_url(root, asset, bridge_source, offline_command=offline_command)
        except TableAssetError as error:
            # Nothing lands unverified either way.  Unlike a table mirror the operator named, the bridge folder is
            # not a table set: it can hold a same-named file of another set (the classic and the wrf_39_noaa fork
            # freezeH2O.dat are both 254,944,848 B), so other bytes there are passed over, said, and the pinned
            # sources asked.
            if "pin refused" in str(error) or "pinned object refused" in str(error):
                print(f"woof fetch-tables: {asset.filename}: the copy at {bridge_source} is not the pinned "
                      f"{asset.filename} (another table set's file of that name?); passing over it", file=sys.stderr)
            errors.append(str(error))
    rows = table_source_rows(asset)
    if not rows:
        raise TableAssetError(f"{asset.filename}: no source row; fetching an unspecified table version would change lookup coefficients"
                              + "".join("; " + error for error in errors))
    for row in rows:
        try:
            print(f"woof fetch-tables: {asset.filename}: trying pinned source {row['url']}",
                  file=sys.stderr)
            url = row["url"]
            if url.startswith("package://"):
                import importlib
                package, _, relative = url[len("package://"):].partition("/")
                if not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
                    raise TableAssetError(f"{asset.filename}: invalid packaged source path; it would read unrelated bytes outside the data package")
                try:
                    source = importlib.import_module(package).data_root() / relative
                except (ImportError, AttributeError) as error:
                    raise TableAssetError(f"{asset.filename}: {package} cannot locate its pinned data: {error}") from error
                url = Path(source).resolve().as_uri()
            encoded_pin = ((row["encoded_bytes"], row["encoded_sha256"])
                           if "encoded_sha256" in row else None)
            return _fetch_asset_from_url(root, asset, url, compression=row.get("compression"),
                                         offline_command=offline_command, encoded_pin=encoded_pin)
        except TableAssetError as error:
            # Corruption is a refusal, never a reason to silently select another mirror.
            if "pin refused" in str(error) or "pinned object refused" in str(error):
                raise
            errors.append(str(error))
    raise TableAssetError(f"{asset.filename}: no declared source delivered the pinned bytes: " + "; ".join(errors)
                          + ". " + offline_table_remedy(asset, offline_command))

#: Externalized asset filenames: published as release assets and
#: excluded from the wheel/sdist (freezeH2O.dat is additionally absent
#: from the repository -- GitHub rejects blobs over 100 MiB).
#: Other classic files ship in the package. Their pinned source rows also
#: support empty explicit roots; an undeclared gap still names an incomplete
#: install rather than fetching unspecified lookup coefficients.
#: Everything else in CLASSIC_TABLE_ASSETS ships in the package, so its
#: absence means a broken install (reinstall), not a pending download.
def packaged_constant_table_manifest() -> dict:
    """Small generated device tables. No external download is needed."""
    from woof.core.temf_constants import TEMF_CONSTANTS_SHA256, TEMF_CONSTANTS
    return {"temf": {
        "generator": "woof.core.temf_constants:cuda_table",
        "sha256": TEMF_CONSTANTS_SHA256,
        "words": len(TEMF_CONSTANTS),
        "kernel": "woof/core/kernels/temf.cu"}}


EXTERNALIZED_TABLE_FILENAMES = frozenset({
    "freezeH2O.dat",
    "qr_acr_qg_V4.dat",
})

# Native CAM table reader and orchestration share this metadata authority.
# Source/table pins are shared by the admitted CAM runtime and its native oracle.
import json as _json
_CAM_METADATA = _json.loads((Path(__file__).parent / "data/cam3/table-assets.json").read_text(encoding="utf-8"))
CAM3_TABLE_ASSETS = tuple(TableAsset(row["filename"],row["size_bytes"],row["sha256"])
                         for row in _CAM_METADATA["assets"])


#: Release the pinned assets were published with.  The pins themselves
#: live in thompson_contract; this only says where the bytes are hosted.
RELEASE_ASSET_BASE_URL = (
    "https://github.com/recastsystems/woof/releases/download/v1.0.0")

#: Fixed data release for the unchanged monthly aerosol dataset.
WIF_DATA_RELEASE = "v1.0.1"

ASSET_URL_BASE_ENV = "WOOF_TABLE_ASSET_URL_BASE"

def asset_url_base() -> str:
    override = os.environ.get(ASSET_URL_BASE_ENV)
    return override.rstrip("/") if override else RELEASE_ASSET_BASE_URL


def wif_asset_url_base() -> str:
    """The fixed source archive or an explicitly selected raw-file mirror.

    This dataset is pinned independently of bridge binaries. Source installs
    and new releases must not need a published bridge release to acquire it.
    The bridge asset base is not a table mirror: it is tried only where it
    holds the file (:func:`fetch_asset_from_sources`).
    """

    override = os.environ.get(ASSET_URL_BASE_ENV)
    if override and override.strip():
        return override.strip().rstrip("/")
    from woof.ingest.wif_dataset import WIF_DATASET_DOWNLOAD_BASE

    return WIF_DATASET_DOWNLOAD_BASE


def wif_asset_source() -> tuple[str, str | None]:
    from woof.ingest.wif_dataset import WIF_DATASET_FILE

    mirrored = bool(os.environ.get(ASSET_URL_BASE_ENV, "").strip())
    return (wif_asset_url_base() + "/" + WIF_DATASET_FILE
            + ("" if mirrored else ".bz2"), None if mirrored else "bz2")


class TableAssetError(RuntimeError):
    """A refusal: wrong bytes, unfetchable asset, or unusable source."""


class MissingTableAssets(FileNotFoundError):
    """One-sentence refusal: a selected scheme's tables are not staged.

    A ``FileNotFoundError`` subclass on purpose.  Every stage that can
    meet this already turns ``OSError`` into a sentence rather than a
    traceback, so the sentence below reaches the reader through the
    handlers that exist instead of needing a new one at each site.
    """


class TablesStagedByFirstRun(MissingTableAssets):
    """Inspect-only answer: the tables are absent and the next run stages them itself.

    A :class:`MissingTableAssets` for every caller that catches that, as before; the one
    inspecting door (the memory preflight behind ``woof domain`` and ``woof check``)
    catches this class first and says it as a ``note:``, since nothing needs doing.
    """


def classify_assets(
        root: Path,
        assets: tuple[TableAsset, ...] = CLASSIC_TABLE_ASSETS,
) -> tuple[list[TableAsset], list[str], list[TableAsset]]:
    """(valid, invalid-detail, absent) partition of ``assets`` at ``root``.

    ``invalid`` entries are human-readable refusals for files that exist
    with the wrong size or SHA-256; ``absent`` entries simply do not
    exist yet.
    """

    valid: list[TableAsset] = []
    invalid: list[str] = []
    absent: list[TableAsset] = []
    for asset in assets:
        path = root / asset.filename
        if not path.is_file():
            absent.append(asset)
            continue
        try:
            validate_table_assets(root, (asset,))
        except ValueError as error:
            invalid.append(str(error))
            continue
        valid.append(asset)
    return valid, invalid, absent


def _cut_short(root: Path, asset: TableAsset) -> bool:
    """Whether the user's own table folder holds ``asset`` with fewer bytes than its pin: what a full disk, a power cut
    or a program that opened the file for writing leaves.  There is nothing in it to keep.  False in any other folder."""

    try:
        path, own = Path(root) / asset.filename, (Path.home() / ".woof" / "tables").resolve()
        return (own in (Path(root).resolve(), *Path(root).resolve().parents)
                and path.is_file() and path.stat().st_size < asset.bytes)
    except (OSError, RuntimeError):
        return False


def classify_for_staging(root: Path, assets) -> tuple[list[TableAsset], list[str], list[TableAsset]]:
    """:func:`classify_assets`, with a table cut short in the user's own table folder counted as absent.

    THE BREAKAGE THIS PREVENTS (21 Dec 2026): four TEMPO tables of 0 bytes stood in ``~/.woof/tables``, and every run
    was refused ("holds different bytes; refusing without overwrite") until somebody deleted them by hand.  The
    folder is this program's own, so it fetches them again; the short file stays until verified bytes replace it.
    A folder an operator named, and a file of the full size with other bytes, are still refused.
    """

    root = Path(root)
    short = [asset for asset in assets if _cut_short(root, asset)]
    if not short:
        return classify_assets(root, assets)
    for asset in short:
        print(f"woof: {root / asset.filename} is cut short ({(root / asset.filename).stat().st_size:,} of "
              f"{asset.bytes:,} bytes): fetching it again", file=sys.stderr, flush=True)
    valid, invalid, absent = classify_assets(root, tuple(asset for asset in assets if asset not in short))
    return valid, invalid, [asset for asset in assets if asset in short or asset in absent]


def missing_externalized_assets(
        root: Path,
        assets: tuple[TableAsset, ...] = CLASSIC_TABLE_ASSETS,
) -> list[TableAsset]:
    """Externalized assets absent from ``root`` (fetchable gaps)."""

    _valid, _invalid, absent = classify_assets(root, assets)
    return [asset for asset in absent
            if asset.filename in EXTERNALIZED_TABLE_FILENAMES]


def unstaged_table_assets(
        root: Path | None = None,
        assets: tuple[TableAsset, ...] = CLASSIC_TABLE_ASSETS,
) -> list[TableAsset]:
    """Assets that are simply not there in ``root``.

    Presence, and nothing else.  Size and SHA-256 stay where they
    belong -- re-validated at load, on every launch, by
    ``validate_table_assets``, which can name the expected and actual
    bytes.  Absence is the question a preflight owns, and answering it
    must not cost 362 MiB of hashing on every run; a file that is
    present but wrong is drift, a different sentence, and this function
    deliberately does not compete with it.
    """

    if root is None:
        from woof.physics_compat import thompson_table_root

        root = Path(thompson_table_root())
    root = Path(root)
    gaps: list[TableAsset] = []
    for asset in assets:
        try:
            path = root / asset.filename
            # An empty file is no table: a run stages it like an absent one (classify_for_staging).
            present = path.is_file() and path.stat().st_size > 0
        except OSError:
            present = False
        if not present:
            gaps.append(asset)
    return gaps


def _first_use_staged_assets() -> frozenset[TableAsset]:
    """Every pinned asset :func:`stage_classic_tables` puts in the root.

    The classic mp=8 set plus the mp=28 activation table
    (``CCN_ACTIVATE.BIN``), which the staging leg copies into the same
    root because the aerosol contract shares it.
    """

    from woof.core.thompson_aerosol_contract import AEROSOL_TABLE_ASSETS

    return frozenset((*CLASSIC_TABLE_ASSETS, *AEROSOL_TABLE_ASSETS))


def _thompson_scheme_label(assets: tuple[TableAsset, ...]) -> str:
    """``mp_physics=28 (aerosol-aware Thompson)`` or ``=8 (Thompson)``.

    Derived from the asset set the caller binds: only mp=28 binds the
    aerosol activation table.  The refusal used to hard-code ``8``, so an
    mp=28 run was told it was mp=8.
    """

    from woof.core.thompson_aerosol_contract import AEROSOL_TABLE_ASSETS

    if any(asset in AEROSOL_TABLE_ASSETS for asset in assets):
        return "mp_physics=28 (aerosol-aware Thompson)"
    return "mp_physics=8 (Thompson)"


def auto_stage_applies(
        assets: tuple[TableAsset, ...] = CLASSIC_TABLE_ASSETS) -> bool:
    """Will an incomplete root be staged on first use rather than refused?

    True when no operator named a root (``WOOF_THOMPSON_TABLE_ROOT``
    unset) and every asset in ``assets`` is one ``woof fetch-tables``
    stages, pins included: the classic mp=8 set, or the classic set plus
    the mp=28 activation table.  It used to demand exactly the classic
    set, so an mp=28 run on a fresh install (classic + CCN_ACTIVATE.BIN)
    skipped first-use staging and was refused at prepare, after go had
    already downloaded the forcing.  A named root is the operator's
    mirror and is never filled behind their back (the rule
    :func:`staging_is_self_chosen` states), and a caller binding its own
    table set (different pins) must not be handed this one.
    """

    from woof.physics_compat import THOMPSON_TABLE_ROOT_ENV

    return (not os.environ.get(THOMPSON_TABLE_ROOT_ENV)
            and bool(assets)
            and set(assets) <= _first_use_staged_assets())


def make_classic_tables_on_card(gaps) -> str | None:
    """Make the classic set on this machine's card, in its own folder; None, or why not.

    In seconds, where a fresh install downloaded 315 MiB (freezeH2O.dat and
    qr_acr_qg_V4.dat).  The card's files are not WRF's to the last bit (another
    compiler wrote WRF's), so they carry their own pins
    (:data:`woof.core.thompson_contract.CARD_TABLE_ASSETS`), go to
    :func:`woof.physics_compat.card_thompson_table_root`, and only a run in fast
    numerics reads them: a strict run downloads WRF's.  ``gaps`` may also hold the
    mp=28 activation table, which is copied from the package or downloaded beside them.
    """

    from woof import numerics
    from woof.core.thompson_aerosol_contract import AEROSOL_TABLE_ASSETS
    from woof.core.thompson_contract import CARD_TABLE_ASSETS, CARD_TABLE_MARKER, CARD_TABLE_SET_ID
    from woof.physics_compat import card_thompson_table_root, packaged_thompson_table_root
    from woof.table_kernels import build_in_child
    from woof.thompson_fork_assets import install_from_card

    if numerics.peek() == "strict":
        return "a strict run reads WRF's own files"
    classic = {asset.filename for asset in CLASSIC_TABLE_ASSETS}
    if not any(asset.filename in classic for asset in gaps):
        return "no classic table is missing"
    others = [asset for asset in gaps if asset.filename not in classic]
    if any(asset not in AEROSOL_TABLE_ASSETS for asset in others):
        return "the run also needs tables the card does not make"
    root = card_thompson_table_root()
    absent = [asset for asset in CARD_TABLE_ASSETS if not (root / asset.filename).is_file()]
    if absent:
        failure = install_from_card("wrf_461", root, absent, CARD_TABLE_ASSETS, build_in_child)
        if failure is not None:
            return failure
    try:
        validate_table_assets(root, CARD_TABLE_ASSETS)
        for asset in others:
            if (root / asset.filename).is_file():
                continue
            try:
                packaged = packaged_thompson_table_root()
            except (ImportError, OSError):
                packaged = None
            if packaged is not None and _packaged_copy_is_valid(packaged, asset):
                fetch_asset_from_dir(root, asset, packaged)
            else:
                fetch_asset_from_sources(root, asset)
        fetch_guard.atomic_write_text(root / CARD_TABLE_MARKER, _json.dumps({
            "schema": 1, "table_set": CARD_TABLE_SET_ID,
            "made_by": "woof.table_kernels on this machine's card",
            "assets": [{"filename": asset.filename, "bytes": asset.bytes, "sha256": asset.sha256}
                       for asset in CARD_TABLE_ASSETS]}, indent=2) + "\n")
    except (OSError, ValueError, TableAssetError) as error:
        return str(error)
    return None


def _stage_on_first_use(gaps: list[TableAsset],
                        scheme: str = "mp_physics=8 (Thompson)",
                        assets: tuple[TableAsset, ...] = ()) -> str | None:
    """Run the ``woof fetch-tables`` classic leg; None, or why it failed.

    The defect this closes (2.9.2): a clean ``pip install recast-woof`` could
    not run ``mp_physics=8``.  The wheel cannot carry freezeH2O.dat and
    qr_acr_qg_V4.dat (PyPI's 100 MiB per-file cap; the recast-woof-data wheel
    is already 98.6 MB without them), so every fresh install, image
    build and new box refused its first Thompson forecast until someone
    ran ``woof fetch-tables`` by hand (the image build and the 2x MPAS
    box both hit it on 2026-10-16).  The fork Thompson set has been
    acquired on first use since 2.8.7; the classic set now is too,
    through the identical staging leg (same pinned sources, same SHA-256
    verification before the atomic install, same lock), into
    ``~/.woof/tables/thompson`` so it is paid for once per machine.
    Offline machines still stage with ``woof fetch-tables --from DIR``.
    The leg's progress goes to stderr so a door's stdout stays its own.
    """

    import argparse
    import contextlib

    # ``gaps`` were counted in the root that answered before: a packaged root holds
    # CCN_ACTIVATE.BIN and lacks the classic set.  The card's set is a root of its own, so
    # every activation table the run reads goes beside it too, not only the missing ones:
    # without it the card's root answered next, short of the activation table, and the
    # first mp=28 forecast of a fresh home was refused at prepare (3.0.20).
    from woof.core.thompson_aerosol_contract import AEROSOL_TABLE_ASSETS

    card_gaps = [*gaps, *(asset for asset in assets if asset in AEROSOL_TABLE_ASSETS and asset not in gaps)]
    # Its progress goes to stderr too, so a door's stdout stays its own.
    with contextlib.redirect_stdout(sys.stderr):
        made = make_classic_tables_on_card(card_gaps)
    if made is None:
        return None
    if {asset.filename for asset in gaps} & {asset.filename for asset in CLASSIC_TABLE_ASSETS}:
        print(f"woof: the classic Thompson tables were not made on the card ({made})",
              file=sys.stderr, flush=True)
    mib = sum(asset.bytes for asset in gaps) / (1024 * 1024)
    print(f"woof: {scheme} first use on this machine: "
          f"staging {', '.join(asset.filename for asset in gaps)} "
          f"({mib:.0f} MiB, SHA-256 verified against the packaged pins) "
          f"into the user table root, once -- offline machines stage them "
          f"with `woof fetch-tables --from DIR`", file=sys.stderr,
          flush=True)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            code = stage_classic_tables(
                argparse.Namespace(root=None, from_dir=None))
    except (TableAssetError, GeogFetchError, OSError, ValueError) as error:
        return str(error)
    return None if code == 0 else f"the fetch-tables leg exited {code}"


def require_thompson_tables(
        root: Path | None = None,
        assets: tuple[TableAsset, ...] = CLASSIC_TABLE_ASSETS,
        *,
        stage: bool = True,
) -> Path:
    """The resolved mp8 table root, staged on first use, or a refusal.

    THE preflight for ``mp_physics=8``.  It exists because the same
    condition used to be discovered by ``validate_table_assets`` at the
    top of the GPU run -- after the fetch, after preprocessing, minutes
    of paid work in -- and reached the reader as a ``FileNotFoundError``
    traceback naming a path inside site-packages.  Called from the
    stages that select physics, before anything expensive starts.

    When the root is resolved here (``root=None``) and
    :func:`auto_stage_applies`, an absent set is staged now by
    :func:`_stage_on_first_use` and the root re-resolved, so a fresh
    install runs Thompson with no manual step.  ``stage=False`` only
    inspects: when that same first-use route applies, its advisory
    describes the next run's automatic download.  A named root, a
    caller's own table set, or a staging failure instead names the
    manual command needed before preparing the forecast.
    """

    resolved_here = root is None
    scheme = _thompson_scheme_label(tuple(assets))
    if root is None:
        from woof.physics_compat import thompson_table_root

        root = Path(thompson_table_root())
    root = Path(root)
    # ``assets`` is a parameter because the pins are not universal: a
    # caller that binds its own table authority (and the harnesses that
    # stand in for one) must be checked against the set IT will load,
    # not against a second opinion this module happens to hold.
    gaps = unstaged_table_assets(root, assets)
    if not gaps:
        return root
    failure = None
    automatic_staging = resolved_here and auto_stage_applies(assets)
    if stage and automatic_staging:
        failure = _stage_on_first_use(gaps, scheme, tuple(assets))
        if failure is None:
            from woof.physics_compat import thompson_table_root

            root = Path(thompson_table_root())
            gaps = unstaged_table_assets(root, assets)
            if not gaps:
                return root
    mib = sum(asset.bytes for asset in gaps) / (1024 * 1024)
    missing = (f"{scheme} needs "
               f"{', '.join(asset.filename for asset in gaps)}, which "
               f"{'are' if len(gaps) > 1 else 'is'} not staged at {root}")
    if not stage and automatic_staging:
        tables = ("the two tables" if len(gaps) == 2 else
                  "the missing table" if len(gaps) == 1 else
                  f"the {len(gaps)} missing tables")
        raise TablesStagedByFirstRun(
            f"{missing} -- the first `woof go` run makes them on the card in "
            f"seconds, or downloads and checks "
            f"{tables} (about {mib:.0f} MiB) from the pinned release assets; "
            f"`woof fetch-tables` stages them ahead of time or offline "
            f"with `--from DIR`")
    # One sentence, so the failure's own text is folded onto one line.
    automatic = (" (automatic staging failed: "
                 + " ".join(failure.split()).replace(". ", "; ") + ")"
                 if failure else "")
    raise MissingTableAssets(
        f"{missing}{automatic} -- run "
        f"`woof fetch-tables` ({mib:.0f} MiB, SHA-256 verified against "
        f"the packaged pins; `--from DIR` offline) before preparing this "
        f"forecast")


def staging_is_self_chosen(root: Path) -> bool:
    """True when ``root`` is the user-level location THIS command picked.

    The distinction matters for one behaviour only: a self-chosen root
    is completed from the package (below), because nothing else will
    complete it and an incomplete root resolves to nothing.  A root an
    operator NAMED through ``WOOF_THOMPSON_TABLE_ROOT`` is theirs --
    this command fetches the externalized assets into it and reports
    anything else missing as a broken install, exactly as it always
    has, rather than quietly filling their mirror from the package.
    """

    from woof.physics_compat import (THOMPSON_TABLE_ROOT_ENV,
                                      user_thompson_table_root)

    if os.environ.get(THOMPSON_TABLE_ROOT_ENV):
        return False
    try:
        return Path(root) == user_thompson_table_root()
    except (RuntimeError, OSError):  # pragma: no cover - no home directory
        return False


def staging_root(root: Path | None = None) -> Path:
    """WHERE ``fetch-tables`` writes: the root the next run will read.

    Deliberately not "wherever ``thompson_table_root()`` points today".
    On a fresh wheel that is site-packages, which the next upgrade
    empties; the durable location is the user-level directory beside
    ``~/.woof/bridges``.  An install whose *packaged* root is already
    complete keeps it -- a clone, or a wheel staged before this change
    -- because that is the root :func:`thompson_table_root` resolves for
    it, and re-staging 362 MiB to change nothing is not a service.

    ``WOOF_THOMPSON_TABLE_ROOT`` still wins outright: an operator who
    named a root is telling this command where the bytes go.
    """

    if root is not None:
        return Path(root)
    from woof.physics_compat import (
        THOMPSON_TABLE_ROOT_ENV,
        packaged_thompson_table_root,
        user_thompson_table_root,
    )

    override = os.environ.get(THOMPSON_TABLE_ROOT_ENV)
    if override:
        return Path(override)
    packaged = packaged_thompson_table_root()
    if not unstaged_table_assets(packaged):
        return packaged
    try:
        return user_thompson_table_root()
    except (RuntimeError, OSError):  # pragma: no cover - no home directory
        return packaged


def _staging_path(root: Path, asset: TableAsset) -> Path:
    """A staging name only this process, and only this call, can own.

    The staging file used to be a fixed ``.<filename>.fetch-partial``
    shared by every writer into the table root.  Verification and the
    ``os.replace`` that installs the verified bytes are separate steps,
    so a second writer could rewrite that fixed file in between and get
    its bytes installed under the first writer's successful pin check --
    an install that never matched the pin it was blessed by.  A unique
    name means the bytes hashed are the bytes moved.

    The name was the pid and ``time.time_ns()``.  Windows' clock advances
    in coarse ticks, so writers in one process within one tick were given
    one name (50 names asked in a row were 1 name on the windows-2025 box),
    and two threads staging the same table wrote the same file.  A random
    UUID per call is unique without a clock or a lock.
    """

    return root / (f".{asset.filename}.fetch-partial-"
                   f"{os.getpid()}-{uuid.uuid4().hex}")


def _transfer_path(root: Path, asset: TableAsset) -> Path:
    """The download's staging name: one per pinned object, so a stopped download goes on where it stopped.

    ``rw_fetch asset`` keeps the chunks it has in ``<name>.rwpart``.  Under a name only one call owned
    (:func:`_staging_path`) nothing ever found them again: a first 3 km run whose kernel pre-warm was
    stopped inside freezeH2O.dat (243 MiB) began that download again from byte 0 (3.0.19).  Two writers
    cannot meet here: every download runs under the root's fetch lock, the Rust side locks the partial
    file as well, and the bytes are hashed against the pin before they are installed.
    """

    return root / f".{asset.filename}.fetch-partial-{asset.sha256[:16]}"


def transfer_moving(within_s: float = 20.0) -> str | None:
    """The table some process on this machine is downloading now, or None.

    Read from the partial files in the user's table folders: one written to within ``within_s`` belongs
    to a transfer that is moving.  A door that waits for a child asks this before it stops the child.
    """

    import time

    from woof.ingest.wif_dataset import resolve_wif_data_root

    newest = None
    folders = [Path.home() / ".woof" / "tables"]
    with contextlib.suppress(Exception):
        folders.append(Path(resolve_wif_data_root()))
    with contextlib.suppress(Exception):
        folders.append(staging_root())
    with contextlib.suppress(Exception):
        from woof.physics_compat import thompson_fork_table_root
        folders.append(Path(thompson_fork_table_root()))
    for folder in folders:
        with contextlib.suppress(OSError):
            for path in folder.rglob(".*.fetch-partial-*"):
                with contextlib.suppress(OSError):
                    stamp = path.stat().st_mtime
                    if time.time() - stamp <= within_s and (newest is None or stamp > newest[0]):
                        newest = (stamp, path.name[1:].split(".fetch-partial-", 1)[0])
    return newest and newest[1]


def _cleanup_interrupted(root: Path, asset: TableAsset) -> None:
    """Remove this asset's unpublished fragments only after their writers died.

    A terminated CLI cannot run its finally block. Its Python staging name
    and Rust range-transfer fragment would otherwise accumulate on every
    restart. Call under the root lock; never touch a live writer's files.
    """
    import re
    import psutil

    pattern = re.compile(r"^\." + re.escape(asset.filename)
                         + r"\.fetch-partial-(\d+)-[0-9a-f]{32}"
                         + r"(?:\.encoded)?(?:\.part-(\d+)-\d+|\.rwpart(?:\.json)?)?$")
    def alive(pid):
        if pid is None:
            return False
        try:
            process = psutil.Process(int(pid))
            return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False
        except psutil.AccessDenied:
            return True
    removed = 0
    for path in root.glob(f".{asset.filename}.fetch-partial-*"):
        match = pattern.fullmatch(path.name)
        if (match is not None and not any(alive(pid) for pid in match.groups())
                and not path.is_symlink() and path.is_file()):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                # A read-only cache can still hold a verified final table.
                # An untrusted fragment never participates in its validation.
                continue
            removed += 1
    if removed:
        print(f"woof fetch-tables: {asset.filename}: removed {removed} "
              "unpublished fragments from an interrupted transfer", file=sys.stderr)


def _stage(temp: Path, final: Path, asset: TableAsset) -> None:
    """Verify ``temp`` against ``asset`` pins, then atomically install."""

    actual_bytes = temp.stat().st_size
    if actual_bytes != asset.bytes:
        temp.unlink(missing_ok=True)
        raise TableAssetError(
            f"{asset.filename}: staged {actual_bytes} bytes, expected "
            f"{asset.bytes}; refused and deleted")
    actual_sha256 = _table_hash(temp)
    if actual_sha256 != asset.sha256:
        temp.unlink(missing_ok=True)
        raise TableAssetError(
            f"{asset.filename}: staged SHA-256 {actual_sha256}, expected "
            f"{asset.sha256}; refused and deleted")
    install_table(temp, final)


def install_table(temp: Path, final: Path) -> None:
    """Give checked bytes their final name once they are on the disk: a power cut leaves the whole table or none.

    The name is replaced, never the bytes behind it: another name of the same file (a hard link) keeps its own."""

    with open(temp, "r+b") as stream:
        os.fsync(stream.fileno())
    os.replace(temp, final)


def fetch_asset_from_url(root: Path, asset: TableAsset, url: str, *, compression=None) -> Path:
    rows = table_source_rows(asset)
    if any(row["url"] == url for row in rows):
        return fetch_asset_from_sources(root, asset)
    return _fetch_asset_from_url(root, asset, url, compression=compression)


@contextlib.contextmanager
def hold_tables(root: Path):
    """One writer per table folder.  The second waits as long as the first one's bytes keep coming: a flat 600 s wait
    stopped the second of two first starts on a line that needs longer for freezeH2O.dat (243 MiB) or TEMPO's set (973 MB)."""
    lock = fetch_guard.hold("fetch-tables", root, holder_progress=fetch_guard.DirectoryProgress(root))
    try:
        lock.acquire()
    except fetch_guard.FetchLockBusy as error:
        raise TableAssetError(str(error)) from error
    try:
        yield
    finally:
        lock.release()


def _fetch_asset_from_url(root: Path, asset: TableAsset, url: str, *, compression=None,
                          offline_command="woof fetch-tables --from DIR", encoded_pin=None) -> Path:
    """Ranged Rust fetch and pin before the final atomic install.

    ``encoded_pin`` is the (bytes, SHA-256) of the compressed object, when its source row states it:
    that download then resumes as an uncompressed one does.
    """
    if compression not in (None, "bz2", "zstd"):
        raise TableAssetError(f"{asset.filename}: unsupported compression {compression!r}; the raw table pin cannot be checked")
    root.mkdir(parents=True, exist_ok=True)
    final = root / asset.filename
    with hold_tables(root):
        _cleanup_interrupted(root, asset)
        if final.is_file() and not _cut_short(root, asset):
            _verify_in_place(final, asset)
            return final
        temp = _transfer_path(root, asset)
        if temp.is_file():
            # The last download ended between its last byte and its install.
            with contextlib.suppress(TableAssetError):
                _stage(temp, final, asset)
                return final
        encoded = temp.with_name(temp.name + ".encoded") if compression else temp
        encoded.unlink(missing_ok=True)
        attrs = {"bytes": 0, "datasets": [asset.filename]}
        counter = ByteCounter(f"woof fetch-tables: {asset.filename}", asset.bytes)
        received_before = 0
        def progress(received, total):
            nonlocal received_before
            if total:
                counter.total = total
            counter.advance(max(0, received - received_before))
            received_before = received
        with span("prep.tables.fetch", attrs=attrs):
            try:
                if compression is None:
                    record = _rw_asset("asset", url=url, output=temp,
                                       bytes=asset.bytes, sha256=asset.sha256,
                                       on_progress=progress)
                    progress(record["bytes"], record["bytes"])
                    attrs["bytes"] = record["bytes"]
                    install_table(temp, final)
                else:
                    record = _fetch_encoded(url, encoded, encoded_pin, progress)
                    progress(record["bytes"], record["bytes"])
                    attrs["bytes"] = record["bytes"]
                    # rw_fetch decodes in process: the host bzip2 and pzstd
                    # this used to spawn are not on a stock Windows PATH,
                    # so every compressed table refused there.
                    _rw_asset("decode", input=encoded, output=temp, codec=compression)
                    _stage(temp, final, asset)
            except (GeogFetchError, OSError) as error:
                # A process with another temporary folder has a lock of its own and may have installed the file meanwhile.
                with contextlib.suppress(TableAssetError, GeogFetchError, OSError):
                    _verify_in_place(final, asset)
                    return final
                raise TableAssetError(
                    f"{asset.filename}: could not fetch {url}: {error}; "
                    f"offline, stage the pinned files with `{offline_command}`") from error
            finally:
                counter.close()
                temp.unlink(missing_ok=True)
                encoded.unlink(missing_ok=True)
                # The chunks a stopped or failed transfer kept (.rwpart) stay: the next try goes on
                # from them.  Bytes that do not match the pin are dropped by rw_fetch itself.
                # A partial without one finished chunk has nothing to go on from.
                for name in (temp.name, encoded.name):
                    if not temp.with_name(name + ".rwpart.json").is_file():
                        temp.with_name(name + ".rwpart").unlink(missing_ok=True)
        _cleanup_interrupted(root, asset)
        for name in ((temp.name, encoded.name) if final.is_file() else ()):
            for suffix in (".rwpart", ".rwpart.json"):
                temp.with_name(name + suffix).unlink(missing_ok=True)
    return final


def _fetch_encoded(url: str, encoded: Path, pin, progress) -> dict:
    """The compressed object: resumable when its own size and hash are known, else one plain stream.

    The decoded table is held to its pin either way, so a host that compressed the same table again
    (other bytes, same content) is asked once more without the compressed pin instead of refused.
    """
    if pin is not None:
        try:
            return _rw_asset("asset", url=url, output=encoded, bytes=pin[0], sha256=pin[1],
                             on_progress=progress)
        except GeogFetchError as error:
            if "pin refused" not in str(error) and "pinned object refused" not in str(error):
                raise
            encoded.unlink(missing_ok=True)
    return _rw_asset("encoded-asset", url=url, output=encoded, on_progress=progress)


def fetch_asset_from_dir(root: Path, asset: TableAsset,
                         source_dir: Path, *, replace_damaged: bool = False) -> Path:
    """Copy a pinned asset, optionally repairing owned damaged staging."""

    source = source_dir / asset.filename
    if not source.is_file():
        raise TableAssetError(
            f"{asset.filename}: not found in --from directory {source_dir}")
    final = root / asset.filename
    with hold_tables(root):
        _cleanup_interrupted(root, asset)
        if final.is_file():
            try:
                _verify_in_place(final, asset)
            except TableAssetError:
                if not replace_damaged and not _cut_short(root, asset):
                    raise
            else:
                return final
        temp = _staging_path(root, asset)
        try:
            shutil.copyfile(source, temp)
        except OSError as error:
            temp.unlink(missing_ok=True)
            raise TableAssetError(
                f"{asset.filename}: copy from {source} failed: {error}")
        _stage(temp, final, asset)
    return final


def _packaged_copy_is_valid(packaged: Path, asset: TableAsset) -> bool:
    try:
        validate_table_assets(packaged, (asset,))
    except (OSError, ValueError):
        return False
    return True


def stage_classic_tables(args) -> int:
    """Stage the mandatory classic coefficient tables.  0, or 2 on refusal.

    The mandatory leg of ``fetch-tables``: every ``mp_physics=8`` and
    ``mp_physics=28`` run reads this set, and no flag makes it optional.
    Split out of :func:`fetch_tables_main` so the optional ``--wif`` leg
    cannot decide whether it runs.
    """

    from woof.physics_compat import packaged_thompson_table_root

    root = staging_root(getattr(args, "root", None))
    packaged = packaged_thompson_table_root()
    if not root.is_dir():
        if root == packaged:
            print(f"woof fetch-tables: table root {root} is not a "
                  "directory (broken install, or "
                  "WOOF_THOMPSON_TABLE_ROOT points nowhere)")
            return 2
        # The user-level staging root is ours to create, exactly as
        # `woof fetch-bridges` creates ~/.woof/bridges.
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            print(f"woof fetch-tables: cannot create table root {root}: "
                  f"{error}")
            return 2
        print(f"woof fetch-tables: staging into {root} (outside the "
              "install, so a wheel upgrade cannot delete it)")

    from woof.core.thompson_aerosol_contract import AEROSOL_TABLE_ASSETS

    # Every table already in the root is pin-checked, the mp=28
    # activation table included: it used to be skipped whenever a file of
    # its name existed, so an empty CCN_ACTIVATE.BIN passed setup and
    # this command's "verified" summary and failed the first mp=28
    # forecast at load.  In the root this command owns, a damaged copy of
    # a table the package carries is replaced by the verified packaged
    # bytes; anywhere else it is refused, because an operator's mirror is
    # theirs to repair.
    self_chosen = root != packaged and staging_is_self_chosen(root)
    repaired: list[TableAsset] = []
    refusals: list[str] = []
    for asset in (*CLASSIC_TABLE_ASSETS, *AEROSOL_TABLE_ASSETS):
        if not (root / asset.filename).is_file():
            continue
        try:
            validate_table_assets(root, (asset,))
            continue
        except (ValueError, OSError) as error:
            damage = str(error)
        if self_chosen and _packaged_copy_is_valid(packaged, asset):
            print(f"woof fetch-tables: {asset.filename} in {root} is "
                  f"damaged ({damage}); replacing it with the verified "
                  "copy from the package")
            try:
                # This branch already proved self-chosen user staging and a
                # valid packaged replacement. Keep the damaged file until a
                # pinned temp is ready for atomic replacement.
                fetch_asset_from_dir(root, asset, packaged, replace_damaged=True)
            except TableAssetError as error:
                refusals.append(str(error))
                continue
            repaired.append(asset)
            continue
        if self_chosen and _cut_short(root, asset):
            continue        # fetched again below, like an absent one
        refusals.append(damage)
    for line in refusals:
        print(f"woof fetch-tables: REFUSED: {line} -- an existing file "
              "is never overwritten; delete it and re-run")
    if refusals:
        return 2

    valid, invalid, absent = (classify_for_staging(root, CLASSIC_TABLE_ASSETS) if self_chosen
                              else classify_assets(root))

    # A staged root has to hold the WHOLE set: resolution asks whether a
    # root is complete, so downloading the two externalized assets into
    # ~/.woof and leaving the other two behind in site-packages would
    # produce two half-roots and no runnable one.  Assets the package
    # does carry are copied across under the same pin verification.
    copied: list[TableAsset] = []
    if root != packaged:
        available = {asset.filename for asset in classify_assets(packaged)[0]}
        for asset in list(absent):
            if asset.filename in EXTERNALIZED_TABLE_FILENAMES and not self_chosen:
                continue
            if asset.filename not in available:
                continue
            mib = asset.bytes / (1024 * 1024)
            print(f"woof fetch-tables: copying {asset.filename} "
                  f"({mib:.1f} MiB) from the package into {root}")
            try:
                fetch_asset_from_dir(root, asset, packaged)
            except TableAssetError as error:
                print(f"woof fetch-tables: REFUSED: {error}")
                return 2
            absent.remove(asset)
            copied.append(asset)
        # mp=28 reads CCN_ACTIVATE.BIN out of the SAME root as the
        # classic tables -- the aerosol contract shares the root on
        # purpose, so tnccn_act and the process tables cannot come from
        # two different WRF builds.  It is not a member of
        # CLASSIC_TABLE_ASSETS, so the loop above never carried it, and
        # a staged root without it is complete for mp=8 and fatal for
        # mp=28: on a wheel install `fetch-tables` reported the root
        # "complete and byte-valid" and the next mp=28 forecast died at
        # its first microphysics step with MissingAerosolTableAsset,
        # while the packaged copy sat in site-packages the whole time.
        # Copied under the identical pin verification; a copy already
        # present was pin-checked (and repaired) above.
        for asset in AEROSOL_TABLE_ASSETS:
            if (root / asset.filename).is_file():
                continue
            if not (packaged / asset.filename).is_file():
                continue
            print(f"woof fetch-tables: copying {asset.filename} "
                  f"({asset.bytes:,} B, the mp=28 activation table) from "
                  f"the package into {root}")
            try:
                fetch_asset_from_dir(root, asset, packaged)
            except TableAssetError as error:
                print(f"woof fetch-tables: REFUSED: {error}")
                return 2
            copied.append(asset)

    declared = {asset.filename: table_source_rows(asset) for asset in absent}
    packaged_gaps = [asset for asset in absent
                     if asset.filename not in EXTERNALIZED_TABLE_FILENAMES
                     and not declared[asset.filename]]
    for asset in packaged_gaps:
        print(f"woof fetch-tables: {asset.filename} is missing but ships "
              "inside the package itself; this install is incomplete -- "
              "reinstall woof rather than fetching")
    if packaged_gaps:
        return 2

    fetchable = [asset for asset in absent
                 if asset.filename in EXTERNALIZED_TABLE_FILENAMES
                 or declared[asset.filename]]
    if not fetchable and not copied:
        if repaired:
            validate_table_assets(root)
            print(f"woof fetch-tables: table root {root} repaired "
                  f"({', '.join(a.filename for a in repaired)}) and "
                  "byte-valid")
            return 0
        print(f"woof fetch-tables: all {len(valid)} table assets at "
              f"{root} verified (exact size + SHA-256); nothing to fetch")
        return 0

    source_dir = getattr(args, "from_dir", None)
    base = asset_url_base()
    for asset in fetchable:
        mib = asset.bytes / (1024 * 1024)
        try:
            if source_dir is not None:
                print(f"woof fetch-tables: staging {asset.filename} "
                      f"({mib:.1f} MiB) from {source_dir}")
                final = fetch_asset_from_dir(root, asset, Path(source_dir))
            else:
                url = f"{base}/{asset.filename}"
                print(f"woof fetch-tables: downloading {asset.filename} "
                      f"({mib:.1f} MiB) from {url}")
                final = fetch_asset_from_sources(root, asset)
        except TableAssetError as error:
            print(f"woof fetch-tables: REFUSED: {error}")
            return 2
        print(f"woof fetch-tables: verified and installed {final} "
              f"({asset.bytes:,} B, SHA-256 {asset.sha256[:12]}...)")

    # Close the loop with the exact validation every mp8 run performs.
    validate_table_assets(root)
    print(f"woof fetch-tables: table root {root} complete and byte-valid")
    return 0


def stage_cam3_tables(source_dir=None,root=None) -> int:
    """Stage the pinned public WRF CAM assets through the shared transfer path."""
    root=Path(root or os.environ.get('WOOF_CAM_TABLE_ROOT',Path.home()/'.woof/tables/cam3')).expanduser().resolve()
    try:
        root.mkdir(parents=True,exist_ok=True)
        for asset,row in zip(CAM3_TABLE_ASSETS,_CAM_METADATA['assets']):
            path=root/asset.filename
            if path.is_file():
                _verify_in_place(path,asset)
                continue
            if source_dir is not None:
                fetch_asset_from_dir(root,asset,Path(source_dir))
            else:
                filename=row.get('source_filename',asset.filename)
                fetch_asset_from_url(root,asset,'https://raw.githubusercontent.com/wrf-model/WRF/v4.6.1/run/'+filename)
    except (OSError,TableAssetError) as error:
        print(f'CAM table staging refused: {error}',file=sys.stderr)
        return 1
    print(f'CAM tables verified: {root}')
    return 0


def fetch_tables_main(args) -> int:
    """Run the mandatory table leg and the optional ``--wif`` leg.

    The two legs are INDEPENDENT.  ``--wif`` names an extra optional
    dataset; it does not change whether the coefficient tables every run
    needs get staged.  This used to run the WIF leg first and return on
    its exit code, so `woof fetch-tables --wif` against an unreachable
    dataset refused and left the mandatory tables unstaged -- the user
    asked for both and got neither, with nothing in the output saying the
    classic leg had never been attempted.

    The exit code is the worst of the legs that ran, and the closing
    summary names each leg as staged or refused, so "did my tables land"
    is answered by reading the last line rather than by inferring it from
    a single number.
    """

    schemes = getattr(args, "schemes", None)
    cam_only = bool(getattr(args, "cam3_only", False))
    if cam_only:
        if schemes or any(getattr(args, key, False) for key in
                ("wif", "wif_only", "ocean", "ocean_only", "thompson_fork", "thompson_fork_only", "replace_damaged")):
            print("woof fetch-tables: --cam3-only selects its own table set; run other table legs separately", file=sys.stderr)
            return 2
        return stage_cam3_tables(getattr(args, "from_dir", None), getattr(args, "cam3_root", None))
    if getattr(args, "replace_damaged", False) and (not schemes or not getattr(args, "from_dir", None)):
        print("woof fetch-tables: --replace-damaged requires --schemes and --from DIR "
              "so the replacement source is explicit", file=sys.stderr)
        return 2
    if schemes:
        if any(getattr(args, key, False) for key in
               ("wif", "wif_only", "ocean", "ocean_only", "thompson_fork", "thompson_fork_only")):
            print("woof fetch-tables: --schemes selects its own table set; "
                  "run additional dataset legs in a separate fetch-tables command", file=sys.stderr)
            return 2
        from woof.tables import stage_schemes
        try:
            report = stage_schemes(schemes, source_dir=getattr(args, "from_dir", None),
                                   replace_damaged=getattr(args, "replace_damaged", False))
        except (TableAssetError, OSError, ValueError) as error:
            print(f"woof fetch-tables: REFUSED: {error}", file=sys.stderr)
            return 2
        print(f"woof fetch-tables: {len(report.present)} required files verified (size + SHA-256)")
        return 0
    if bool(getattr(args, "ishmael", False)):
        from woof.core.ishmael import ISHMAEL_TABLE_ASSETS, TABLE_URL_BASE, table_root
        root = Path(getattr(args, "ishmael_root", None) or table_root())
        root.mkdir(parents=True, exist_ok=True)
        try:
            for asset in ISHMAEL_TABLE_ASSETS:
                source = getattr(args, "from_dir", None)
                if source:
                    fetch_asset_from_dir(root, asset, Path(source))
                else:
                    fetch_asset_from_url(root, asset, TABLE_URL_BASE+"/"+asset.filename)
            print(f"woof fetch-tables: verified ISHMAEL tables in {root}")
            return 0
        except (TableAssetError, OSError, ValueError) as error:
            print(f"woof fetch-tables: ISHMAEL REFUSED: {error}")
            return 2
    wif_only = bool(getattr(args, "wif_only", False))
    # --wif-only implies --wif, as --ocean-only and --thompson-fork-only imply theirs. THE BREAKAGE THIS PREVENTS
    # (a runner on the published gpuwm 3.0.14, 9 Dec 2026): `woof fetch-tables --wif-only` staged nothing and exited 0,
    # so a fresh install's first hrrrv5 start found no aerosol climatology.
    wif_requested = bool(getattr(args, "wif", False)) or wif_only
    fork_requested = bool(getattr(args, "thompson_fork", False))
    fork_only = bool(getattr(args, "thompson_fork_only", False))
    fork_code: int | None = None
    if fork_requested or fork_only:
        from woof.thompson_fork_assets import stage_thompson_fork_tables
        fork_code = stage_thompson_fork_tables(
            getattr(args, "from_dir", None), getattr(args, "thompson_fork_root", None))

    ocean_requested = bool(getattr(args, "ocean", False))
    ocean_only = bool(getattr(args, "ocean_only", False))
    ocean_code: int | None = None
    if ocean_requested or ocean_only:
        ocean_code = stage_ocean_climatology(getattr(args, "from_dir", None),
                                             getattr(args, "ocean_root", None))

    wif_code: int | None = None
    if wif_requested:
        wif_code = stage_wif_dataset(getattr(args, "from_dir", None),
                                     getattr(args, "wif_root", None))

    # A named forecast replaces the classic leg with exactly what that
    # forecast reads (stage_tables_for_config says why).
    config = getattr(args, "config", None)
    config_code: int | None = None
    if config:
        config_code = stage_tables_for_config(config, getattr(args, "from_dir", None))

    # --wif-only is the one flag that legitimately skips the mandatory
    # leg, because it is the operator saying so in as many words.
    classic_code: int | None = None
    if not wif_only and not fork_only and not ocean_only and not config:
        classic_code = stage_classic_tables(args)

    legs = []
    if config_code is not None:
        legs.append((f"tables and aerosol data {config} reads", config_code))
    if classic_code is not None:
        legs.append(("classic coefficient tables", classic_code))
    if wif_code is not None:
        legs.append(("--wif aerosol climatology dataset", wif_code))
    if fork_code is not None:
        legs.append(("--thompson-fork coefficient tables", fork_code))
    if ocean_code is not None:
        legs.append(("--ocean WOA18 mixed-layer-depth climatology", ocean_code))
    if len(legs) > 1 or (wif_requested and not wif_only):
        for label, code in legs:
            state = "staged" if code == 0 else "REFUSED"
            print(f"woof fetch-tables: {label}: {state}")
    return max((code for _, code in legs), default=0)


def stage_ocean_climatology(source_dir=None, root=None) -> int:
    """Stage all 12 NOAA WOA18 monthly mixed-layer-depth files.

    A forecast that sets sf_ocean_physics = 1 or 2 takes its initial
    mixed-layer depth from this climatology (through 3.0.1 option 2 was
    also the default at 48 h and more).  Each
    month is SHA-256 verified against
    :data:`woof.ocean.mixed_layer.climatology.MONTH_PINS` before the
    atomic install, into the very cache the forecast reads
    (``WOOF_OCEAN_CACHE``, else ``<case data root>/ocean``), so an image
    or AMI baked with this command never touches NCEI at forecast start.
    Named breakage: NCEI THREDDS answered 503 for over an hour on
    2026-10-22 and every run with water in its domain died at its first
    step, because nothing could stage the file ahead of time.
    """

    from woof.ocean.mixed_layer import climatology

    target = climatology.cache_root(root)
    print(f"woof fetch-tables --ocean: staging 12 WOA18 monthly MLD files "
          f"into {target}" + (f" from {source_dir}" if source_dir else ""))
    staged, failed = climatology.stage_all(cache=target, source_dir=source_dir)
    if failed:
        print(f"woof fetch-tables --ocean: {len(staged)} of 12 months staged; "
              f"months {', '.join(f'{m:02d}' for m in failed)} REFUSED -- re-run "
              "when the source answers, or stage them with --from DIR")
        return 2
    print(f"woof fetch-tables --ocean: all 12 months staged and verified at {target}")
    return 0


def stage_wif_dataset(source_dir=None, root=None) -> int:
    """Stage the mp=28 WIF climatology dataset under the table contract.

    The bytes are verified against
    :data:`woof.ingest.wif_dataset.WIF_DATASET_ASSET` -- exact size then
    SHA-256 -- BEFORE the atomic move, an existing file with the wrong
    bytes is refused rather than overwritten, and a present, valid file
    costs one hash and exits 0.  That is ``_stage``'s contract unchanged;
    only the root and the pin differ, because the reason this file is
    externalized is the same reason ``freezeH2O.dat`` is.
    """

    from woof.ingest.wif_dataset import (
        WIF_DATASET_ASSET, WIF_DATASET_FILE, resolve_wif_data_root)

    wif_root = resolve_wif_data_root(root)
    try:
        wif_root.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        print(f"woof fetch-tables --wif: cannot create WIF data root "
              f"{wif_root}: {error}")
        return 2
    final = wif_root / WIF_DATASET_FILE
    mib = WIF_DATASET_ASSET.bytes / (1024 * 1024)
    if final.is_file():
        try:
            _verify_in_place(final, WIF_DATASET_ASSET)
        except TableAssetError as error:
            print(f"woof fetch-tables --wif: REFUSED: {error} -- an "
                  "existing file is never overwritten; delete it and re-run")
            return 2
        print(f"woof fetch-tables --wif: {final} already staged and "
              f"byte-valid ({WIF_DATASET_ASSET.bytes:,} B, SHA-256 "
              f"{WIF_DATASET_ASSET.sha256[:12]}...); nothing to fetch")
        return 0
    try:
        if source_dir is not None:
            print(f"woof fetch-tables --wif: staging {WIF_DATASET_FILE} "
                  f"({mib:.1f} MiB) from {source_dir}")
            fetch_asset_from_dir(wif_root, WIF_DATASET_ASSET,
                                 Path(source_dir))
        else:
            url, compression = wif_asset_source()
            print(f"woof fetch-tables --wif: downloading "
                  f"{WIF_DATASET_FILE} ({mib:.1f} MiB) from {url}")
            fetch_asset_from_sources(wif_root, WIF_DATASET_ASSET,
                                     offline_command="woof fetch-tables --wif --from DIR")
    except TableAssetError as error:
        print(f"woof fetch-tables --wif: REFUSED: {error}")
        return 2
    print(f"woof fetch-tables --wif: verified and installed {final} "
          f"({WIF_DATASET_ASSET.bytes:,} B, SHA-256 "
          f"{WIF_DATASET_ASSET.sha256[:12]}...)")
    return 0


def _table_hash(path: Path) -> str:
    try:
        return _rw_asset("hash", input=path)["sha256"]
    except GeogFetchError as error:
        raise TableAssetError(f"{path}: {error}") from error


def _verify_in_place(path: Path, asset: TableAsset) -> None:
    """Size then SHA-256 of a file already in its final location."""

    actual_bytes = path.stat().st_size
    if actual_bytes != asset.bytes:
        raise TableAssetError(
            f"{path}: {actual_bytes} bytes, expected {asset.bytes}")
    digest = _table_hash(path)
    if digest != asset.sha256:
        raise TableAssetError(
            f"{path}: SHA-256 {digest}, expected {asset.sha256}; other lookup coefficients would change the selected physics")


def register_cli(subparsers) -> None:
    parser = subparsers.add_parser(
        "fetch-tables",
        help="download the externalized physics table assets (currently "
             "the 243 MiB Thompson freezeH2O.dat) into ~/.woof/tables/"
             "thompson -- outside the install, so a wheel upgrade cannot "
             "delete them -- SHA-256-verified against the packaged pins "
             "before install; idempotent when everything is already "
             "present")
    parser.add_argument("--schemes", nargs="+", metavar="FAMILY",
                        help="stage only named physics table families, e.g. p3 noah tempo rrtmgp thompson38; see woof.tables")
    parser.add_argument("--cam3-only", action="store_true",
                        help="stage only the pinned WRF CAM radiation tables")
    parser.add_argument("--cam3-root", metavar="DIR", default=None,
                        help="CAM table cache (same as WOOF_CAM_TABLE_ROOT)")
    parser.add_argument("--replace-damaged", action="store_true",
                        help="with --schemes and --from, replace damaged files only after source pin verification")
    parser.add_argument(
        "--from", dest="from_dir", metavar="DIR", default=None,
        help="stage from a local directory instead of downloading "
             "(offline installs); verification is identical")
    parser.add_argument(
        "--wif", action="store_true",
        help="also stage QNWFA_QNIFA_SIGMA_MONTHLY.dat (215 MiB), the "
             "global monthly aerosol climatology the mp_physics=28 WIF "
             "ingest reads (aer_init_opt=1 with wif_input_opt=1), into "
             "~/.woof/wif under the same SHA-256 contract.  Opt-in: it "
             "is an input dataset, not a coefficient table. Forecast "
             "fetches acquire it automatically when selected physics needs it")
    parser.add_argument(
        "--wif-only", dest="wif_only", action="store_true",
        help="stage only the --wif dataset (implies --wif) and leave the "
             "coefficient tables alone")
    parser.add_argument(
        "--wif-root", dest="wif_root", metavar="DIR", default=None,
        help="stage the WIF dataset into DIR instead of ~/.woof/wif "
             "(same meaning as WOOF_WIF_DATA_ROOT)")
    parser.add_argument(
        "--thompson-fork", action="store_true",
        help="also stage the pinned WRF 3.9 fork Thompson coefficient set "
             "(thompson_version = \"wrf_39_noaa\", the HRRR configurations' "
             "tables; 330 MiB) into ~/.woof/tables/thompson-wrf39-noaa: from "
             "--from DIR, packaged fork data, an explicitly selected mirror, or "
             "the release assets, SHA-256-verified against the packaged pins "
             "before install. Runs that select the fork acquire it automatically")
    parser.add_argument(
        "--thompson-fork-only", action="store_true",
        help="stage only the fork coefficient set and leave classic tables alone")
    parser.add_argument(
        "--thompson-fork-root", metavar="DIR", default=None,
        help="stage fork tables into DIR instead of the selected fork cache")
    parser.add_argument(
        "--ocean", action="store_true",
        help="also stage the 12 NOAA WOA18 monthly mixed-layer-depth files "
             "(about 85 MB) the mixed-layer ocean (sf_ocean_physics = 1 or "
             "2) initializes from, "
             "SHA-256 verified, into the cache forecasts read "
             "(WOOF_OCEAN_CACHE, else <case data root>/ocean), so no "
             "forecast fetches them from NCEI at start")
    parser.add_argument(
        "--ocean-only", action="store_true",
        help="stage only the ocean climatology and leave the coefficient "
             "tables alone")
    parser.add_argument(
        "--ocean-root", metavar="DIR", default=None,
        help="stage the ocean climatology into DIR (same meaning as "
             "WOOF_OCEAN_CACHE)")
    parser.add_argument("--ishmael", action="store_true",
                        help="stage the three pinned WRF adaptive-habit ice tables")
    parser.add_argument("--ishmael-root", metavar="DIR", default=None,
                        help="ISHMAEL staging root, otherwise the selected table cache")
    parser.add_argument(
        "config", nargs="?", default=None, metavar="CONFIG.toml",
        help="stage exactly the physics tables and the monthly aerosol "
             "dataset this forecast reads, as `woof go CONFIG.toml` would "
             "before its forecast, and nothing else (with --from DIR, "
             "from that folder). Without it the classic Thompson set is "
             "staged, which the default suite below 1 km and strict runs read")
    parser.set_defaults(func=fetch_tables_main)
    return parser


def stage_tables_for_config(config, source_dir=None) -> int:
    """`woof fetch-tables CONFIG.toml`: stage what that forecast reads, nothing else.

    The same list the run asks (:func:`woof.tables.not_yet_here` over the
    loaded experiment) and the same aerosol answer `woof go` composes
    (:func:`woof.preparation_assets.run_acquired_wif_domains`), so what this
    stages is what the forecast would otherwise make or fetch at its start.

    THE BREAKAGE IT CLOSES (item 25 of 20 Dec 2026): the README told a user to
    stage tables ahead with `woof fetch-tables --wif`, which downloads the
    classic Thompson set (315 MiB); the default 3 km suite reads the HRRR
    fork's set instead, so the advance download bought nothing and a machine
    staged that way could not run the default suite without a network.
    """

    from woof import tables
    from woof.preparation_assets import (TABLE_SCHEME_NAMES, stage_tables_for_run,
                                          stage_wif_for_run)

    label = f"woof fetch-tables {config}"
    try:
        from woof.core.preflight import _load_experiment_any, _run_acquired_wif_domains
    except ModuleNotFoundError as error:
        # The preparation-only package (RW-WPS) ships no forecast to read a configuration for.
        print(f"{label}: REFUSED: this installation has no forecast package ({error.name} is not "
              "installed), so it cannot read what a forecast needs; stage a table family by its "
              "flag instead (woof fetch-tables --help)", file=sys.stderr)
        return 2
    try:
        experiment = _load_experiment_any(Path(config))
    except (OSError, ValueError) as error:
        print(f"{label}: REFUSED: cannot read the configuration: {error}", file=sys.stderr)
        return 2
    missing = tables.not_yet_here(experiment)
    families = tuple(dict.fromkeys(item.scheme for item in missing))
    domains = _run_acquired_wif_domains(experiment, config)
    code = 0
    if not families:
        print(f"{label}: the physics tables this forecast reads are in place")
    elif source_dir:
        try:
            tables.stage_schemes(families, source_dir=source_dir)
        except (TableAssetError, OSError, ValueError) as error:
            print(f"{label}: REFUSED: {error}", file=sys.stderr)
            code = 2
        else:
            print(f"{label}: staged {', '.join(item.path.name for item in missing)} "
                  f"for the {', '.join(TABLE_SCHEME_NAMES.get(name, name) for name in families)} "
                  f"scheme from {source_dir}")
    else:
        refusal = stage_tables_for_run(experiment, say=lambda line: print(f"{label}: {line}"))
        if refusal is not None:
            print(f"{label}: REFUSED: {refusal}", file=sys.stderr)
            code = 2
    if domains:
        if source_dir:
            code = max(code, stage_wif_dataset(source_dir, None))
        else:
            refusal = stage_wif_for_run(domains, say=lambda line: print(f"{label}: {line}"))
            if refusal is not None:
                print(f"{label}: REFUSED: {refusal}", file=sys.stderr)
                code = 2
    if code == 0:
        print(f"{label}: everything this forecast reads is staged")
    return code


__all__ = [
    "ASSET_URL_BASE_ENV",
    "EXTERNALIZED_TABLE_FILENAMES",
    "MissingTableAssets",
    "RELEASE_ASSET_BASE_URL",
    "TableAssetError",
    "asset_url_base",
    "auto_stage_applies",
    "classify_assets",
    "fetch_asset_from_dir",
    "fetch_asset_from_url",
    "fetch_tables_main",
    "missing_externalized_assets",
    "register_cli",
    "require_thompson_tables",
    "staging_is_self_chosen",
    "stage_classic_tables",
    "stage_ocean_climatology",
    "stage_wif_dataset",
    "staging_root",
    "unstaged_table_assets",
    "wif_asset_url_base",
    "wif_asset_source",
]

def generated_table_root(name: str) -> Path:
    """Persistent cache for WOOF-built, manifest-pinned coefficient assets."""
    import re
    if re.fullmatch(r"[a-z][a-z0-9-]*", name) is None:
        raise ValueError("generated table family must be a plain identifier")
    base=os.environ.get("WOOF_GENERATED_TABLE_ROOT")
    return (Path(base) if base else Path.home()/".woof"/"tables")/name

def read_pinned_text_asset(root: Path, asset: TableAsset) -> str:
    """Read a coefficient header only after its size and hash match the pin."""
    # These small compiler headers must bind the bytes actually returned,
    # including a same-size rewrite within a filesystem timestamp tick.
    # The large-file digest memo cannot establish that read's identity.
    import hashlib
    path = Path(root) / asset.filename
    data = path.read_bytes()
    if len(data) != asset.bytes:
        raise ValueError(
            f"coefficient header {path} has {len(data)} bytes; expected {asset.bytes}")
    actual = hashlib.sha256(data).hexdigest()
    if actual != asset.sha256:
        raise ValueError(
            f"coefficient header {path} SHA-256 {actual}; expected {asset.sha256}")
    return data.decode("utf-8")
def physics_table_root(family: str, root=None) -> Path:
    """Resolve and validate a versioned physics table family."""
    import hashlib
    import json
    if not family.replace("-", "").isalnum():
        raise ValueError("physics table family must be a simple name")
    if root is None:
        override = os.environ.get("WOOF_TABLE_ROOT")
        root = Path(override) / family if override else Path(__file__).parent / "data" / family
    else:
        root = Path(root)
    manifest_path = root / "MANIFEST.json"
    if not manifest_path.is_file():
        raise MissingTableAssets(f"{family} physics tables need {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    pinned = json.loads((Path(__file__).parent / "data" / family / "MANIFEST.json").read_text())
    if manifest != pinned:
        raise TableAssetError(f"{family} table manifest differs from the package pin")
    for name, expected in pinned["assets"].items():
        path = root / name
        if not path.is_file():
            raise MissingTableAssets(f"{family} physics table {path} is missing")
        data = path.read_bytes()
        if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise TableAssetError(f"{family} physics table {path} changed; refusing corrupted radiation coefficients")
    return root
def read_table_header(path: Path) -> str:
    """Read a generated coefficient header after its manifest pin passes."""
    import json
    import hashlib
    path = Path(path)
    manifest = json.loads((path.parent / "MANIFEST.json").read_text("utf-8"))
    pin = manifest["assets"][path.name]
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if len(data) != pin["bytes"] or actual != pin["sha256"]:
        raise ValueError(
            f"coefficient asset {path} does not match its manifest: "
            f"{len(data)} bytes, SHA-256 {actual}; expected "
            f"{pin['bytes']} bytes, SHA-256 {pin['sha256']}. "
            "Compiling it would use coefficient words outside the oracle "
            "qualification; restore the packaged asset.")
    return data.decode("utf-8")


def read_binary_table(path: Path) -> bytes:
    """Read a packaged binary table after its byte count and manifest pin pass."""
    import json
    import hashlib
    path = Path(path)
    manifest = json.loads((path.parent / "MANIFEST.json").read_text("utf-8"))
    pin = manifest["assets"][path.name]
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != pin["bytes"] or digest != pin["sha256"]:
        raise ValueError(
            f"table asset {path} does not match its manifest: "
            f"{len(data)} bytes, SHA-256 {digest}; expected "
            f"{pin['bytes']} bytes, SHA-256 {pin['sha256']}. "
            "Its table words would change the surface fluxes; restore the packaged asset.")
    return data



# Pinned compile-time parameter assets use the same byte and SHA checks as
# coefficient tables. No host arithmetic reconstructs their folded words.
_KERNEL_PARAMETER_ASSETS = {
    "keps": TableAsset("constants.cuh", 1383, "dc68a8d267c7cab43cff6813dd7035d9ff1fc43defbfae8fe68a96dda94b8bdf"),
}


def kernel_parameter_source_pieces(
        name: str, *, data_root: Path | None = None) -> tuple[tuple[str, str], ...]:
    """Return validated parameter declarations with their source paths."""
    asset = _KERNEL_PARAMETER_ASSETS.get(name)
    if asset is None:
        return ()
    from woof.data_assets import data_path
    root = (data_path(f"{name}/tables") if data_root is None
            else Path(data_root) / name / "tables")
    validate_table_assets(root, assets=(asset,))
    return ((f"woof/data/{name}/tables/{asset.filename}",
             (root / asset.filename).read_text(encoding="utf-8")),)


def kernel_parameter_source(name: str, *, data_root: Path | None = None) -> str:
    """Return validated parameter declarations for a registered kernel."""
    return "".join(text for _, text in kernel_parameter_source_pieces(name, data_root=data_root))

IRRIGATION_STATIC_FIELDS = ("IRRIGATION", "IRR_PH_FIELD")

def irrigation_static_manifest(cfg, static):
    """Validate the two Registry static assets without inventing missing water."""
    if not cfg.sf_surf_irr_scheme:
        return {}, {}
    import numpy as np
    import hashlib
    fields, manifest = {}, {}
    for name in IRRIGATION_STATIC_FIELDS:
        if name not in static or static[name] is None:
            raise ValueError(f"sf_surf_irr_scheme={cfg.sf_surf_irr_scheme} requires missing static field {name}; irrigation amount or phase cannot be invented")
        raw = np.asarray(static[name])
        if raw.shape != (cfg.ny, cfg.nx) or not np.isfinite(raw).all():
            raise ValueError(f"{name} must be finite with shape {(cfg.ny, cfg.nx)}")
        if name == 'IRRIGATION' and np.any((raw < 0) | (raw > 100)):
            raise ValueError('IRRIGATION must be a percentage in 0..100')
        if name == 'IRR_PH_FIELD' and (np.any(raw != np.floor(raw)) or np.any(raw < 0) or np.any(raw >= cfg.irr_freq)):
            raise ValueError('IRR_PH_FIELD must contain integer phases in 0..irr_freq-1')
        arr = np.ascontiguousarray(raw, dtype=np.float32 if name == 'IRRIGATION' else np.int32)
        fields[name] = arr
        manifest[name] = {'sha256': hashlib.sha256(arr.tobytes()).hexdigest(), 'dtype': str(arr.dtype), 'shape': list(arr.shape)}
    return fields, manifest


def irrigation_calendar_scalars(start_time, elapsed_seconds):
    """WRF domain_clock_get float cast before subtracting day one.

    frame/module_domain.F:2157-2165 and share/module_date_time.F:27-56.
    Solar interpolation has a different existing rounding order; irrigation
    carries this WRF order without changing that independent calculation.
    """
    from datetime import timedelta
    import numpy as np
    valid = start_time + timedelta(seconds=float(elapsed_seconds))
    seconds = ((valid.timetuple().tm_yday - 1) * 86400
               + valid.hour * 3600 + valid.minute * 60 + valid.second
               + valid.microsecond / 1e6)
    day_r8 = np.float64(seconds) / np.float64(86400) + np.float64(1)
    julian = np.float32(np.float32(day_r8) - np.float32(1))
    gmt = np.float32(np.float32(start_time.hour)
                    + np.float32(np.float32(start_time.minute) / np.float32(60)))
    # get_julgmt's Earth branch reads whole start seconds, not fractions.
    gmt = np.float32(gmt + np.float32(np.float32(start_time.second) / np.float32(3600)))
    import math
    days = math.floor(float(elapsed_seconds) / 86400)
    remainder = float(elapsed_seconds) - days * 86400
    whole = math.floor(remainder)
    fraction = remainder - whole
    xtime = np.float32(np.float32(np.float32(days) * np.float32(24)) * np.float32(60))
    xtime = np.float32(xtime + np.float32(np.float32(whole) / np.float32(60)))
    if fraction:
        xtime = np.float32(xtime + np.float32(np.float32(fraction) / np.float32(60)))
    return julian, xtime, gmt
