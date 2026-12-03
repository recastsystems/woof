"""What a hex process registers at run time, as data a rank process re-registers before it binds.

THE BREAKAGE THIS PREVENTS (hex 0.6.2; reproduced 26 Nov 2026 on the global 60 km mesh x1.163842, two rank
processes, with ``--physics config_convection_scheme=cu_kain_fritsch`` and with the ``tempo_edmf`` suite): the physics
resolver (:func:`woof.hex.physics_suites.resolve_physics`) registers rows no table carries when a run selects them --
an engine cumulus scheme (``convection_admission.register_engine_scheme``: ``cu_kain_fritsch``, ``cu_tiedtke`` and
``cu_gfs_sas`` become the ``--convection`` requests ``kain-fritsch``, ``tiedtke``, ``gfs-sas``), an engine-derived
species row, a synthesized column profile and its backend row, and the chemistry extension's row.  The forecast
process resolves before its mesh bind; a rank process (one process per card,
:mod:`woof.hex.drivers.samehost_rank_group_v841`) started empty and ran the bind first, so every multi-card run of
such a selection stopped in ranks 1..N-1 with ``ConvectionAdmissionError: convection request 'kain-fritsch' is not
one of ['auto', 'off', 'gf', 'ntiedtke']`` while one card and rank threads ran.

:func:`snapshot` reads every such registry of this process; :func:`replay` registers the same entries in another
process through the same entry points, in the same order.  Each entry point accepts an equal entry again and refuses a
different one under the same name, so a rank process that later resolves the same selection itself
(``resolve_driver_physics``) proves it reached the forecast process's registrations, not merely its own.  A registry
module the forecast process never imported registered nothing and is left out.
"""

from __future__ import annotations

import sys
from typing import Any, Mapping


def snapshot() -> dict[str, Any]:
    """Every run-time registration of this process, as plain data (rows are the registries' own frozen values)."""

    def read(module: str, accessor: str):
        loaded = sys.modules.get(module)
        return None if loaded is None else getattr(loaded, accessor)()

    schemes = read("woof.hex.convection_admission", "registered_engine_schemes") or ()
    engine_rows = read("woof.hex.species_row", "registered_engine_rows") or {}
    extended = read("woof.hex.species_row", "registered_extended_rows") or {}
    aliases = read("woof.hex.species_row", "registered_scheme_aliases") or {}
    profiles = read("woof.hex.cuda_suite_physics_v841", "synthesized_profiles") or {}
    backend_rows = read("woof.hex.physics_backend_admission", "synthesized_rows") or {}
    return {
        "convection": [tuple(item) for item in schemes],
        "species_rows": list(engine_rows.values()),
        "extended_rows": [(row, sorted(alias for alias, held in aliases.items() if held == row))
                          for row in extended.values()],
        "profiles": [dict(profile) for profile in profiles.values()],
        "backend_rows": list(backend_rows.values()),
    }


def names(record: Mapping[str, Any] | None) -> dict[str, list[str]]:
    """What a snapshot registers, by registry name (receipts and tests)."""

    record = record or {}
    return {
        "convection": [str(item[0]) for item in record.get("convection", ())],
        "species_rows": [row.scheme_name for row in record.get("species_rows", ())],
        "extended_rows": ["/".join(row.names()) for row, _ in record.get("extended_rows", ())],
        "profiles": [str(profile["id"]) for profile in record.get("profiles", ())],
        "backend_rows": [row.name for row in record.get("backend_rows", ())],
    }


def replay(record: Mapping[str, Any] | None) -> dict[str, int]:
    """Register a snapshot's entries here, through the entry points that registered them; counts by registry."""

    record = record or {}
    counts = {key: len(record.get(key, ())) for key in
              ("convection", "species_rows", "extended_rows", "profiles", "backend_rows")}
    if counts["convection"]:
        from woof.hex import convection_admission
        for config, constructor, number, label in record["convection"]:
            convection_admission.register_engine_scheme(
                config, constructor_name=constructor, cu_physics=number, label=label)
    if counts["species_rows"] or counts["extended_rows"]:
        from woof.hex import species_row
        for row in record.get("species_rows", ()):
            species_row.register_engine_row(row)
        for row, aliases in record.get("extended_rows", ()):
            species_row.register_extended_row(row)
            for alias in aliases:
                species_row.register_extended_row(row, scheme_alias=alias)
    if counts["profiles"]:
        from woof.hex import cuda_suite_physics_v841 as adapter
        for profile in record["profiles"]:
            adapter.register_profile(profile)
    if counts["backend_rows"]:
        from woof.hex import physics_backend_admission
        for row in record["backend_rows"]:
            physics_backend_admission.register_synthesized_row(row)
    return counts
