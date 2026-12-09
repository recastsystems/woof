"""Pinned input assets acquired by a configured forcing fetch."""
from __future__ import annotations

import os
from pathlib import Path


def analyzed_aerosol_domains(experiment) -> tuple[int, ...]:
    """Domains whose preparation reads the source's analyzed aerosol numbers.

    An mp=28 domain asking for the analyzed aerosol: ``use_rap_aero_icbc``
    or ``mp28_aerosol_source = 'analysis'``, the same selection
    woof.ingest.real resolves to ``analysis``.  A fetch that selects
    records (the HRRR index subset) asks for QNWFA/QNIFA for these, and
    for no one else, so every other subset keeps its bytes.
    """

    # TEMPO under use_rap_aero_icbc reads the same pair.  Named breakage:
    # without it the fetch and decoder skipped HRRR's QNWFA/QNIFA for TEMPO
    # and the initializer refused every frame ("carries no number fields").
    from woof.boundary_fields import tempo_analyzed_aerosol_boundaries
    return tuple(
        int(domain.grid_id) for domain in experiment.domains
        if (int(domain.run.mp_physics) == 28
            and (bool(domain.run.use_rap_aero_icbc)
                 or str(domain.run.mp28_aerosol_source) == "analysis"))
        or tempo_analyzed_aerosol_boundaries(domain.run))


def analyzed_aerosol_fetch_hints(experiment, fetch_hints):
    """``fetch_hints`` with the analyzed-aerosol selection the preparation needs.

    Only for a source whose own selection is the native HRRR subset
    (its route chain is ``prepared:hrrr``); whole-file and list-driven
    acquisitions already carry what they publish.
    """

    if not fetch_hints or not fetch_hints.get("source"):
        return fetch_hints
    from woof.source_drivability import candidate_route_chain

    if (candidate_route_chain(fetch_hints["source"]) != "prepared:hrrr"
            or not analyzed_aerosol_domains(experiment)):
        return fetch_hints
    return {**fetch_hints, "analyzed_aerosol": True}


def wif_fetch_domains(experiment, fetch_hints) -> tuple[int, ...]:
    """Domains whose fetch can supply the default monthly aerosol dataset.

    Named files and named climatology directories remain authoritative.
    A working-directory dataset also keeps its existing ingest path. Only
    the canonical table cache is acquired or verified automatically.
    """
    if not fetch_hints or not fetch_hints.get("source") or fetch_hints.get("wif") is False:
        return ()
    return wif_cache_domains(experiment)


def wif_cache_domains(experiment) -> tuple[int, ...]:
    """Domains that read the monthly aerosol dataset from the shared cache.

    mp_physics=28 (or its family) on a domain with external boundaries, or
    with the monthly surface emission, whose dataset is neither named
    (``wif_climatology_path``, ``$WOOF_WIF_CLIMATOLOGY``,
    ``$WOOF_WIF_CLIMATOLOGY_ROOT``) nor found elsewhere, and whose aerosol
    source is not the synthetic profile.  Whether anything acquires it is
    the caller's question (:func:`wif_fetch_domains`).
    """
    from woof.ingest.wif_climatology import (
        WIF_CLIMATOLOGY_PATH_ENV, WIF_CLIMATOLOGY_ROOT_ENV,
        resolve_wif_climatology)
    from woof.ingest.wif_dataset import WIF_DATASET_FILE, resolve_wif_data_root

    if os.environ.get(WIF_CLIMATOLOGY_PATH_ENV) or os.environ.get(WIF_CLIMATOLOGY_ROOT_ENV):
        return ()
    cache_file = resolve_wif_data_root() / WIF_DATASET_FILE
    requested = []
    for domain in experiment.domains:
        cfg = domain.run
        if cfg.mp_physics not in THOMPSON_AEROSOL_FAMILY or cfg.wif_climatology_path:
            continue
        source = cfg.mp28_aerosol_source
        surface_monthly = cfg.use_rap_aero_icbc
        if source == "synthetic" or (source == "analysis" and not surface_monthly):
            continue
        if not cfg.specified and not surface_monthly:
            continue
        resolution = resolve_wif_climatology()
        if resolution.resolved and Path(resolution.path) != cache_file:
            continue
        requested.append(int(domain.grid_id))
    return tuple(requested)


def wif_fetch_resolution(domains: tuple[int, ...]) -> dict:
    """The pending acquisition plan, with no download or cache creation."""
    from woof.ingest.wif_dataset import WIF_DATASET_ASSET, resolve_wif_data_root

    asset = WIF_DATASET_ASSET
    return {
        "scope": "fetch", "key": "wif_climatology",
        "value": str(resolve_wif_data_root() / asset.filename),
        "basis": "configured forcing fetch and selected aerosol physics",
        "domains": list(domains), "bytes": asset.bytes, "sha256": asset.sha256,
        "note": "The fetch stages the monthly aerosol dataset before forcing "
                "transfer and preparation, reusing its verified cache. Offline: "
                "woof fetch-tables --wif --from DIR.",
    }


def run_acquired_wif_domains(experiment, fetch_table) -> tuple[int, ...]:
    """The domains whose monthly aerosol dataset a forecast door stages itself.

    The answer `woof go` composes its fetch from: a configured download
    source (``[fetch] source``, not local bytes) and no ``[fetch] wif =
    false``.  `woof check` asks the same function, so what it says about a
    missing dataset matches what the run will do.
    """
    from woof.source_drivability import local_input_requested

    fetch_table = dict(fetch_table or {})
    if local_input_requested(fetch_table):
        return ()
    return wif_fetch_domains(experiment, fetch_table)


def _domain_labels(domains) -> str:
    return ", ".join(f"d{int(d):02d}" for d in domains)


def wif_staging_refusal(domains, root) -> str:
    """Why a run that needed the monthly aerosol dataset stops before its start.

    THE BREAKAGE IT PREVENTS: an mp_physics=28 forecast with external
    boundaries and no climatology takes zero-inflow boundaries for the
    water- and ice-friendly aerosol, and aerosol-free air drains the
    domain's aerosol to zero in clear air, with nothing in the output
    saying so.  The sentence of that breakage is woof.config's one
    spelling; this adds what failed and the offline ways in.
    """
    from woof.config import MP28_AEROSOL_LATERAL_FORCING_PRECONDITION
    from woof.ingest.wif_dataset import WIF_DATASET_FILE, WIF_DATASET_ROOT_ENV
    from woof.table_assets import ASSET_URL_BASE_ENV

    return (f"{_domain_labels(domains)}: {WIF_DATASET_FILE} could not be staged "
            f"into {root} (the reason is printed above), so the run stops "
            "before the forecast starts. "
            + MP28_AEROSOL_LATERAL_FORCING_PRECONDITION
            + f" Offline: `woof fetch-tables --wif --wif-only --from DIR` "
            "copies it from a WRF run/ directory or another machine's "
            f"~/.woof/wif, a copy placed in {root} is used as it is "
            f"(${WIF_DATASET_ROOT_ENV} names another folder), and "
            f"${ASSET_URL_BASE_ENV} names a mirror that holds the raw file.")


def stage_wif_for_run(domains, *, say=print) -> str | None:
    """Stage the monthly aerosol dataset a forecast is about to need.

    Called by the doors that build a forecast, before anything of the run
    is fetched or claimed, for ``domains`` (:func:`run_acquired_wif_domains`).
    A copy already in the cache costs nothing here: the fetch stage and the
    ingest verify it.  Otherwise it says so in one line through ``say`` and
    runs `woof fetch-tables --wif`'s own pinned download (exact size and
    SHA-256 before the atomic install, the same progress lines, the same
    cache).  Returns None when the dataset is in place, else the refusal
    (:func:`wif_staging_refusal`).

    Breakage it closes: since 3.0.11 every plain run finer than 4 km takes
    the aerosol-aware Thompson suite, and the dataset was fetched inside the
    fetch stage with its lines kept in the stage log, after the run folder
    was claimed, while `woof domain` and `woof check` warned that the
    aerosol would drain unless the user staged it by hand.
    """
    if not domains:
        return None
    from woof.ingest import wif_climatology
    from woof.ingest.wif_dataset import (
        WIF_DATASET_ASSET, WIF_DATASET_FILE, resolve_wif_data_root)

    root = resolve_wif_data_root()
    if (root / WIF_DATASET_FILE).is_file():
        return None
    say(f"aerosol: {_domain_labels(domains)} runs aerosol-aware Thompson "
        f"(mp_physics=28), which reads WRF's monthly water- and ice-friendly "
        f"aerosol climatology; staging {WIF_DATASET_FILE} "
        f"({WIF_DATASET_ASSET.bytes / 1e6:.0f} MB, once) into {root} before "
        "the forecast")
    if wif_climatology._download_wif_dataset(root) == 0:
        return None
    return wif_staging_refusal(domains, root)


def wif_pending_note(domains) -> str | None:
    """`woof check`'s line for a dataset the run will stage itself, or None."""
    if not domains:
        return None
    from woof.ingest.wif_dataset import (
        WIF_DATASET_ASSET, WIF_DATASET_FILE, resolve_wif_data_root)

    root = resolve_wif_data_root()
    if (root / WIF_DATASET_FILE).is_file():
        return None
    return (f"{_domain_labels(domains)}: mp_physics=28 reads WRF's monthly "
            f"aerosol climatology ({WIF_DATASET_FILE}, "
            f"{WIF_DATASET_ASSET.bytes / 1e6:.0f} MB), not on this machine yet; "
            f"the run stages it into {root} before the forecast starts "
            "(`woof fetch-tables --wif` stages it now; offline: "
            "`woof fetch-tables --wif --wif-only --from DIR`)")

from woof.config import THOMPSON_AEROSOL_FAMILY
