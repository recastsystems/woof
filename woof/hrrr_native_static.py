"""Verified native HRRR static inputs for hierarchy initialization."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from woof.ingest.hrrr_target import (
    HrrrTargetDomain,
    required_hrrr_source_window,
)
from woof.native_wrf_contract import require_land_terrain
from woof.static.build import GeogSelection
from woof.static.geog import GeogDataset


_GEOG_FIELDS = (
    "terrain", "landuse", "soil_top", "soil_bottom", "greenfrac",
    "lai", "albedo", "snow_albedo", "soil_temperature",
)

_MASS_2D_FIELDS = {
    "COSALPHA", "E", "F", "HGT_M", "LANDMASK", "LU_INDEX",
    "MAPFAC_M", "SCB_DOM", "SCT_DOM", "SINALPHA", "SNOALB",
    "SOILTEMP", "TMN",
}
_MONTHLY_FIELDS = {"ALBEDO12M", "GREENFRAC", "LAI12M"}
_CATEGORY_FIELDS = {
    "LANDUSEF": 21,
    "SOILCBOT": 16,
    "SOILCTOP": 16,
}
_STATIC_ARRAY_FIELDS = (
    _MASS_2D_FIELDS | _MONTHLY_FIELDS | set(_CATEGORY_FIELDS)
    | {"MAPFAC_U", "MAPFAC_V"}
)

_SOURCE_OUTPUTS = {
    "terrain": {"HGT_M"}, "landuse": {"LANDMASK", "LU_INDEX", "LANDUSEF"},
    "soil_top": {"SCT_DOM", "SOILCTOP"},
    "soil_bottom": {"SCB_DOM", "SOILCBOT"},
    "greenfrac": {"GREENFRAC"}, "lai": {"LAI12M"},
    "albedo": {"ALBEDO12M"}, "snow_albedo": {"SNOALB"},
    "soil_temperature": {"SOILTEMP"}, "lake_depth": {"LAKE_DEPTH"},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    host = np.ascontiguousarray(value)
    descriptor = json.dumps(
        [str(host.dtype), list(host.shape)], separators=(",", ":"))
    digest = hashlib.sha256()
    digest.update(descriptor.encode("ascii"))
    digest.update(host.tobytes(order="C"))
    return digest.hexdigest()


def verify_geog_source_evidence(receipt: dict[str, object]) -> None:
    """Verify the optional dense-window GEOG tile binding on new receipts.

    Production v2 receipts must bind coverage and hashes together; a legacy,
    partially edited, or partially staged inventory fails closed.
    """

    coverage = receipt.get("geog_source_coverage")
    tile_hashes = receipt.get("geog_tile_sha256")
    if coverage is None and tile_hashes is None:
        raise ValueError(
            "root static receipt lacks mandatory dense GEOG source "
            "coverage evidence")
    if not isinstance(coverage, dict) or not isinstance(tile_hashes, dict):
        raise ValueError(
            "root static receipt must bind GEOG source coverage and tile "
            "hashes together")
    applied = coverage.get("static_source")
    taken = set()
    if applied is not None:
        from woof.static.external_source import static_source_row, sampling_window
        if not isinstance(applied, dict) or applied.get("status") != "APPLIED":
            raise ValueError("root static source evidence is not an applied source")
        row = static_source_row(applied.get("id"))
        if applied.get("sha256") != row.sha256 or applied.get("bytes") != row.bytes:
            raise ValueError("root static source evidence does not match its pinned file")
        source_path = Path(str(applied.get("path", "")))
        if (not source_path.is_file() or source_path.stat().st_size != row.bytes
                or sha256_file(source_path) != row.sha256):
            raise ValueError("root static source file changed after preparation")
        target = _target_from_payload(receipt.get("target_domain"))
        window = sampling_window(row, target.grid())
        if window is None or applied.get("window") != {
                "i0": window[0], "j0": window[1], "ni": target.nx, "nj": target.ny}:
            raise ValueError("root static source crop differs from its target grid")
        fields = applied.get("fields")
        if (not isinstance(fields, dict) or not fields
                or any(row.served().get(name) != value for name, value in fields.items())):
            raise ValueError("root static source field map differs from its table row")
        sampled = not isinstance(window[0], int) or not isinstance(window[1], int)
        if sampled:
            import math
            ci0, cj0 = math.floor(window[0]), math.floor(window[1])
            cni = math.ceil(window[0] + target.nx - 1) - ci0 + 1
            cnj = math.ceil(window[1] + target.ny - 1) - cj0 + 1
            methods = {name: row.sampling_map[value] for name, value in fields.items()}
            expected_sampling = {
                "mode": "fractional-same-spacing",
                "methods": methods,
                **({"mask": row.sampling_mask}
                   if "bilinear-masked" in methods.values() else {}),
                "source_coordinate_window": {"i0": ci0, "j0": cj0, "ni": cni, "nj": cnj},
            }
            if applied.get("sampling") != expected_sampling:
                raise ValueError("root static sampling methods or coordinate window differ from the source row")
        elif "sampling" in applied:
            raise ValueError("aligned static source receipt unexpectedly declares resampling")
        taken = set(fields)
    geog_fields = tuple(name for name in (*_GEOG_FIELDS, *(
        ("lake_depth",) if "LAKE_DEPTH" in receipt.get("array_sha256", {}) else ()))
        if not _SOURCE_OUTPUTS[name] <= taken)
    # Terrain-drag statistics (gwd_opt, topo_wind) carry one coverage record
    # each, keyed "orographic:<geo_em name>" by woof.static.orographic.
    from woof.static.orographic import OROGRAPHIC_ROWS
    geog_fields += tuple(
        f"orographic:{name}" for name in OROGRAPHIC_ROWS
        if name in receipt.get("array_sha256", {}) and name not in taken)
    if set(coverage) - {"static_source", "static_source_recipe",
                        "static_source_soil"} != set(geog_fields):
        raise ValueError(
            "root static GEOG source-coverage fields mismatch: expected "
            f"{sorted(geog_fields)}, got {sorted(coverage)}")

    observed_paths: set[str] = set()
    for field in geog_fields:
        evidence = coverage[field]
        if not isinstance(evidence, dict):
            raise ValueError(
                f"root static GEOG coverage for {field!r} is not a mapping")
        if (evidence.get("schema") != "gpuwm-geog-source-coverage-v1"
                or evidence.get("status") != "PASS"
                or evidence.get("field") != field.removeprefix("orographic:")):
            raise ValueError(
                f"root static GEOG coverage for {field!r} is not PASS")
        required = evidence.get("required_cells")
        covered = evidence.get("covered_cells")
        if (not isinstance(required, int) or isinstance(required, bool)
                or required <= 0 or covered != required
                or evidence.get("missing_tile_cells") != 0
                or evidence.get("outside_extent_cells") != 0
                or evidence.get("coverage_fraction") != 1.0):
            raise ValueError(
                f"root static GEOG coverage for {field!r} is incomplete")
        dataset = Path(str(evidence.get("dataset", "")))
        source_window = evidence.get("source_window")
        expected_window_keys = {"x_start", "x_end", "y_start", "y_end"}
        if (not isinstance(source_window, dict)
                or set(source_window) != expected_window_keys
                or not all(isinstance(source_window[key], int)
                           and not isinstance(source_window[key], bool)
                           for key in expected_window_keys)):
            raise ValueError(
                f"root static GEOG source window for {field!r} is invalid")
        x0, x1 = source_window["x_start"], source_window["x_end"]
        y0, y1 = source_window["y_start"], source_window["y_end"]
        source = GeogDataset(dataset)
        geometry = {
            "nx_global": int(source.nx_global),
            "ny_global": int(source.ny_global),
            "wraps_x": bool(source.wraps_x),
            "extent_basis": str(source.extent_basis),
            "tile_inventory_bounds": [
                int(value) for value in source.tile_inventory_bounds],
        }
        if (evidence.get("declared_sparse") != source.declared_sparse
                or evidence.get("source_geometry") != geometry):
            raise ValueError(
                f"root static GEOG source geometry for {field!r} changed")
        actual_coverage = source.tile_coverage_mask(x0, x1, y0, y1)
        actual_required = int(actual_coverage.size)
        actual_covered = int(np.count_nonzero(actual_coverage))
        if (not bool(np.all(actual_coverage))
                or required != actual_required
                or covered != actual_covered):
            raise ValueError(
                f"root static GEOG source coverage for {field!r} changed")
        expected_origins = source.required_tile_origins(x0, x1, y0, y1)
        tiles = evidence.get("required_tiles")
        if (not isinstance(tiles, list) or not tiles
                or evidence.get("required_tile_count") != len(tiles)
                or len(tiles) != len(expected_origins)):
            raise ValueError(
                f"root static GEOG tile inventory for {field!r} is invalid")
        for tile, expected_origin in zip(tiles, expected_origins):
            if not isinstance(tile, dict):
                raise ValueError(
                    f"root static GEOG tile for {field!r} is not a mapping")
            if tile.get("origin") != list(expected_origin):
                raise ValueError(
                    f"root static GEOG tile origin for {field!r} changed")
            relative = Path(str(tile.get("relative_path", "")))
            if relative.is_absolute() or len(relative.parts) != 1:
                raise ValueError(
                    f"root static GEOG tile path is unsafe: {relative}")
            path = dataset / relative
            resolved = str(path.resolve())
            expected_hash = tile_hashes.get(resolved)
            if (not path.is_file()
                    or path.stat().st_size != tile.get("bytes")
                    or tile.get("sha256") != expected_hash
                    or sha256_file(path) != expected_hash):
                raise ValueError(
                    f"root static GEOG source tile changed: {path}")
            observed_paths.add(resolved)
    if observed_paths != set(tile_hashes):
        raise ValueError(
            "root static GEOG tile hashes differ from required coverage")


def require_static_coverage(receipt: dict[str, object],
                            target: HrrrTargetDomain, *,
                            prefix: str) -> None:
    """Refuse a v2 static receipt whose recorded coverage is not its own.

    A receipt whose GEOG evidence says a pinned static source was APPLIED
    (``tools/hrrr_build_native_static.py`` since 6a69b356f) records that
    source's exact grid window (scope ``static-source-grid``); any other
    receipt records the HRRR crop :func:`required_hrrr_source_window`
    names.  Every consumer of the receipt checks it here, so the builder
    and its readers cannot disagree about which record is the right one.
    The breakage this prevents: a static cache built for one window (or one
    source) loaded under a domain that needs another.
    """
    applied = receipt.get("geog_source_coverage", {}).get("static_source")
    if isinstance(applied, dict) and applied.get("status") == "APPLIED":
        expected_coverage = {"scope": "static-source-grid", "id": applied["id"],
                             "window": applied["window"]}
        if receipt.get("hrrr_source_coverage") != expected_coverage:
            raise ValueError(f"{prefix} static-source coverage mismatch")
    elif not required_hrrr_source_window(target).matches_record(
            receipt.get("hrrr_source_coverage")):
        raise ValueError(f"{prefix} source-coverage mismatch")


def _target_from_payload(payload) -> HrrrTargetDomain:
    if not isinstance(payload, dict):
        raise ValueError("HRRR static receipt lacks a target-domain document")
    values = dict(payload)
    if values.pop("schema", None) != "gpuwm-hrrr-target-domain-v1":
        raise ValueError("HRRR static receipt target-domain schema mismatch")
    expected = set(HrrrTargetDomain.__dataclass_fields__)
    # The SAME optional set as woof.ingest.hrrr_target.
    # load_hrrr_target_domain, and it must stay the same: to_payload()
    # deliberately omits the rational-clock remainder for a whole-second
    # clock (so every stored integer-clock identity_sha256 survived the
    # 2026-08-05 widening), which means every whole-second static
    # receipt reaches this verifier WITHOUT the two fract keys.  When
    # this copy defaulted only surface_fallback_radius_cells, the
    # writer and the verifier disagreed within one tree and the nested
    # HRRR hierarchy refused every integer-dt preparation (found
    # 2026-08-06 by the init-perturbation demo's 15 s root clock).
    optional_v1_defaults = {
        "surface_fallback_radius_cells": 8,
        "time_step_fract_num": 0,
        "time_step_fract_den": 1,
    }
    missing = expected - set(values)
    if set(values) - expected or not missing <= set(optional_v1_defaults):
        raise ValueError("HRRR static receipt target-domain fields mismatch")
    for name in missing:
        values[name] = optional_v1_defaults[name]
    return HrrrTargetDomain(**values)


def verify_hrrr_native_static(
        cache_path: Path, receipt_path: Path,
        expected_target: HrrrTargetDomain,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Verify and load one rich HRRR static cache and its GEOG evidence."""

    cache_path = Path(cache_path)
    receipt_path = Path(receipt_path)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt.get("schema") != "gpuwm-native-hrrr-static-v2"
            or receipt.get("status") != "PASS"):
        raise ValueError("root static receipt is not a PASS HRRR v2 receipt")
    verify_geog_source_evidence(receipt)
    target = _target_from_payload(receipt.get("target_domain"))
    if target != expected_target:
        raise ValueError("root static receipt target differs from domain spec")
    if receipt.get("target_domain_sha256") != target.identity_sha256():
        raise ValueError("root static receipt target identity mismatch")
    require_static_coverage(receipt, target, prefix="root static receipt")

    cache = receipt.get("cache")
    if not isinstance(cache, dict):
        raise ValueError("root static receipt lacks a cache binding")
    if (cache.get("bytes") != cache_path.stat().st_size
            or cache.get("sha256") != sha256_file(cache_path)):
        raise ValueError("root static cache differs from its receipt")
    named_path = Path(str(cache.get("path", "")))
    if named_path.is_absolute():
        if named_path.resolve() != cache_path.resolve():
            raise ValueError("root static receipt names another cache")
    elif named_path.name != cache_path.name:
        raise ValueError("root static receipt cache name mismatch")

    with np.load(cache_path, allow_pickle=False) as stored:
        from woof.static.orographic import GWDO_480_EXTRA_FIELDS, OROGRAPHIC_ROWS
        optional = ({"LAKE_DEPTH", "SLOPECAT"} | set(OROGRAPHIC_ROWS) | set(GWDO_480_EXTRA_FIELDS)) & set(
            receipt.get("array_sha256", {}))
        expected_fields = _STATIC_ARRAY_FIELDS | optional
        if set(stored.files) != expected_fields:
            raise ValueError(
                "root static cache inventory mismatch: expected "
                f"{sorted(expected_fields)}, got {sorted(stored.files)}")
        fields = {}
        for name in stored.files:
            value = np.asarray(stored[name])
            if value.dtype != np.dtype(np.float64):
                raise ValueError(
                    f"root static field {name} must be exact float64")
            fields[name] = np.ascontiguousarray(value)
    if any(not np.isfinite(value).all() for value in fields.values()):
        raise ValueError("root static cache contains non-finite values")
    mass_shape = (target.ny, target.nx)
    for name in sorted(_MASS_2D_FIELDS | optional):
        if fields[name].shape != mass_shape:
            raise ValueError(f"root static field {name} shape mismatch")
    for name in sorted(_MONTHLY_FIELDS):
        if fields[name].shape != (12, *mass_shape):
            raise ValueError(f"root static field {name} shape mismatch")
    for name, categories in _CATEGORY_FIELDS.items():
        if fields[name].shape != (categories, *mass_shape):
            raise ValueError(f"root static field {name} shape mismatch")
    if fields["MAPFAC_U"].shape != (target.ny, target.nx + 1):
        raise ValueError("root static MAPFAC_U shape mismatch")
    if fields["MAPFAC_V"].shape != (target.ny + 1, target.nx):
        raise ValueError("root static MAPFAC_V shape mismatch")
    if not np.isin(fields["LANDMASK"], (0.0, 1.0)).all():
        raise ValueError("root static LANDMASK is not binary")
    require_land_terrain(fields["HGT_M"], fields["LANDMASK"],
                         subject="root static HGT_M")
    if not (fields["LU_INDEX"].min() >= 1.0
            and fields["LU_INDEX"].max() <= 21.0):
        raise ValueError("root static LU_INDEX is outside MODIS categories")
    for name in ("SCT_DOM", "SCB_DOM"):
        if not (fields[name].min() >= 1.0 and fields[name].max() <= 16.0):
            raise ValueError(
                f"root static {name} is outside Noah soil categories")
    observed_arrays = {
        name: _array_sha256(value) for name, value in sorted(fields.items())}
    if observed_arrays != receipt.get("array_sha256"):
        raise ValueError("root static array inventory differs from receipt")

    geog_hashes = receipt.get("geog_index_sha256")
    if not isinstance(geog_hashes, dict) or (
            not geog_hashes and "static_source" not in receipt.get("geog_source_coverage", {})):
        raise ValueError("root static receipt lacks GEOG index evidence")
    for raw_path, expected in geog_hashes.items():
        path = Path(raw_path)
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"root static GEOG index changed: {path}")
    return fields, receipt


def require_root_selection(catalog_receipt, static_receipt) -> None:
    """Refuse a nested tree whose d01 names other GEOG than its sealed root.

    The catalog holds the namelist's datasets.  A root whose spacing is not
    its static source's was built from the datasets the source's row names
    (``static_source_recipe``), and its receipt says those; each child
    resolves the same row at its own spacing.
    """
    expected = catalog_receipt["selections"]["d01"]
    recipe = (static_receipt.get("geog_source_coverage") or {}).get(
        "static_source_recipe") or {}
    if recipe.get("fields"):
        root = Path(catalog_receipt["geog_root"])
        expected = {**expected, **{role: str((root / directory).resolve())
                                   for role, directory in recipe["fields"].items()}}
    if expected != static_receipt.get("geog_selection"):
        raise ValueError(
            "WPS d01 GEOG selection differs from the sealed root static "
            "selection")


def verified_static_catalog(
        wps_namelist: Path, geog_root: Path, domain_ids, *, static_highres=None,
) -> tuple[object, dict[str, object]]:
    """Build the child GEOG catalog and bind every selected index file."""

    wps_namelist = Path(wps_namelist).resolve()
    geog_root = Path(geog_root).resolve()
    # A carrier the selection reads (woof.static.terrain_smoothing
    # .selection_carrier: a non-default terrain smoothing, or a land cover
    # its [static.highres] block builds, whose geog_data_res token it
    # admits) rides on the catalog, and a smoothing is attested in the
    # receipt; any other carrier leaves both exactly as they were.
    from woof.static.terrain_smoothing import (selection_carrier,
                                                smoothing_receipt)
    carrier = selection_carrier(static_highres)
    smoothing = smoothing_receipt(carrier)
    case = SimpleNamespace(wps_namelist=wps_namelist, geog_root=geog_root)
    if carrier is not None:
        case.static_highres = carrier
    files = [SimpleNamespace(role="wps_namelist", path=wps_namelist)]
    index_hashes: dict[str, str] = {}
    selections: dict[str, dict[str, str]] = {}
    observed: set[Path] = set()
    for grid_id in domain_ids:
        selection = GeogSelection.from_case_data(case, domain_id=grid_id)
        selected: dict[str, str] = {}
        for name in _GEOG_FIELDS:
            directory = selection.path(name).resolve()
            index = directory / "index"
            if not index.is_file():
                raise FileNotFoundError(index)
            selected[name] = str(directory)
            index_hashes[str(index)] = sha256_file(index)
            if index not in observed:
                observed.add(index)
                files.append(SimpleNamespace(role="geog_index", path=index))
        selections[f"d{int(grid_id):02d}"] = selected
    catalog = SimpleNamespace(files=tuple(files), geog_root=geog_root)
    receipt = {
        "schema": "gpuwm-native-hrrr-static-catalog-v1",
        "status": "PASS",
        "wps_namelist": {
            "path": str(wps_namelist),
            "sha256": sha256_file(wps_namelist),
        },
        "geog_root": str(geog_root),
        "selections": selections,
        "geog_index_sha256": dict(sorted(index_hashes.items())),
    }
    if carrier is not None:
        catalog.static_highres = carrier
    from woof.static.external_source import static_source_receipt
    static_source = static_source_receipt(carrier)
    if static_source:
        receipt["static_source"] = static_source
    if smoothing:
        receipt["terrain_smoothing"] = smoothing
    return catalog, receipt


__all__ = [
    "require_root_selection", "sha256_file", "verified_static_catalog", "verify_geog_source_evidence",
    "verify_hrrr_native_static",
]
