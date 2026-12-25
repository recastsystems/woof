"""What a folder already holds for one request, told from the files' own bytes.

:func:`woof.fetch_folder.settle` asks these before a run's fetch schedules
anything.  Each one reads and never writes, and answers with a
:class:`woof.fetch_folder.Found`: the files that match the request, with the
receipt entry they are claimed by, and the files that have a name the request
needs and do not match, each with the reason in words.

A file a receipt claims matches when its sha256 is still the recorded one and it
was fetched with at least the records this request selects.  A file no receipt
claims (downloaded by hand, or left by a fetch that was stopped) is held to the
host's own ``.idx``: the length of every GRIB message in it must be the length
the index gives for the records of this cycle, hour and selection.  A date, a
truncated download and another record set all change those lengths.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
from urllib.error import URLError

from woof.fetch_adoption import _grib_offsets
from woof.fetch_folder import Found

_WORKERS = 4
NO_RECEIPT = "it holds files and no fetch receipt"
CHANGED = "its bytes are not the ones its receipt recorded"


def holds_files(folder: Path) -> bool:
    """Whether ``folder`` holds anything but a posting folder."""

    return folder.is_dir() and any(
        entry.name != "posting" for entry in folder.iterdir())


def message_lengths(path: Path) -> list[int]:
    """The byte length of each GRIB message of a whole, readable file."""

    size = path.stat().st_size
    offsets = _grib_offsets(path, size)
    return [after - start for start, after in zip(offsets, offsets[1:] + [size])]


def _index_lengths(rows) -> list[int | None]:
    """Each index row's message length; the last row's is not in the index."""

    offsets = [row.offset for row in rows]
    return [after - start for start, after in zip(offsets, offsets[1:])] + [None]


def _same_lengths(observed, expected) -> bool:
    return (len(observed) == len(expected)
            and all(want is None or have == want
                    for have, want in zip(observed, expected)))


def _selected(rows, selectors, exclusion) -> list[int]:
    from woof.fetch import _expand_selector

    wanted = {(name, level) for selector in selectors
              for name, level in _expand_selector(selector)}
    return [index for index, row in enumerate(rows)
            if (row.variable, row.level) in wanted and exclusion not in row.raw]


class _Hosts:
    """The ``.idx`` of each object, read once, from the first host that has it."""

    def __init__(self, hosts, url):
        self.hosts, self.url, self._known = tuple(hosts), url, {}

    def rows(self, key):
        """``(rows, host)`` for ``key``; ``(None, None)`` when no host answers."""

        if key not in self._known:
            self._known[key] = self._read(key)
        return self._known[key]

    def _read(self, key):
        from tools import download_hrrr_native_subset as transport

        for host in self.hosts:
            try:
                payload, _headers = transport._request_bytes(self.url(key, host) + ".idx")
                return transport._parse_index(payload, 1 << 62), host
            except (URLError, OSError, ValueError):
                continue
        return None, None

    def size(self, key, host) -> int | None:
        from tools import download_hrrr_native_subset as transport

        try:
            return int(transport._head(self.url(key, host))["content-length"])
        except (URLError, OSError, ValueError):
            return None


def _is_whole(observed, rows, *, size, object_size) -> bool:
    """Whether the messages are the whole object the index describes."""

    if _same_lengths(observed, _index_lengths(rows)):
        return True
    # An index can be shorter than its object (NCEP's lag behind a live
    # cycle): its rows then have to open the file, and the host's own
    # Content-Length decides.
    return (len(observed) > len(rows)
            and _same_lengths(observed[:len(rows) - 1], _index_lengths(rows)[:-1])
            and object_size() == size)


# ---------------------------------------------------------------------------
# HRRR's native objects
# ---------------------------------------------------------------------------

def examine_hrrr(folder, *, cycle, hours, area=None, extras=(),
                 analyzed_aerosol: bool = False, runtime_surface=None,
                 hosts=("s3", "nomads"), binary=None, cache_dir=None) -> Found:
    """The HRRR atmosphere and soil files of ``folder`` that match this request."""

    from woof import fetch
    from woof.ingest.native_extras import requested_extra_fields
    from woof.runtime_surface_fetch import declared_runtime_surface_fields
    from woof.source_adapters import get_source_adapter
    from tools import download_hrrr_native_subset as transport

    folder, found = Path(folder), Found()
    if not folder.is_dir():
        return found
    extras = requested_extra_fields(extras)
    adapter = get_source_adapter("hrrr")
    runtime_rows = adapter.runtime_surface_fields
    declared = declared_runtime_surface_fields(runtime_surface, adapter)
    receipt = fetch._load_fetch_manifest(folder)
    claims: dict[str, dict] = {}
    claimed_extras: tuple[str, ...] = ()
    stranger = None
    if receipt is None:
        if holds_files(folder):
            found.other = NO_RECEIPT
    else:
        stamp = cycle.strftime("%Y-%m-%dT%H:%M:%SZ")
        if receipt.get("source") != "hrrr" or receipt.get("cycle") != stamp:
            stranger = (f"it was fetched for {receipt.get('source')} "
                        f"{str(receipt.get('cycle'))[:13]}")
            found.other = ("its receipt is for "
                           f"{receipt.get('source')} {str(receipt.get('cycle'))[:13]}")
        elif receipt.get("area") != (None if area is None else area.as_manifest()):
            # HRRR files cover the whole country, so they still serve; the
            # receipt names one area and stays that request's.
            found.other = "its receipt is for another area"
        claims = {entry["name"]: entry for entry in receipt.get("files") or ()
                  if isinstance(entry, dict) and isinstance(entry.get("name"), str)}
        claimed_extras = tuple(receipt.get("native_extras") or ())
    index = _Hosts(hosts, lambda key, host: fetch.hrrr_object_url(
        cycle, key[0], key[1], transport=host))

    def entry_of(path, *, hour, kind, host, product, records, mode, **more):
        return {"name": path.name, "role": kind, "forecast_hour": hour,
                "bytes": path.stat().st_size,
                "sha256": fetch.existing_file_digest(path),
                "url": fetch.hrrr_object_url(cycle, hour, product, transport=host),
                "transport": host, "records": records, "mode": mode, **more}

    def atmosphere_selectors(with_extras, aerosol):
        return transport.atmosphere_selectors(with_extras, analyzed_aerosol=aerosol)

    def claimed(path, entry, kind):
        """``(entry, why)`` for a file this folder's receipt claims; both None when only its bytes can say."""

        if (path.stat().st_size != entry.get("bytes")
                or fetch.existing_file_digest(path) != entry.get("sha256")):
            return None, CHANGED
        if not isinstance(entry.get("records"), int):
            return None, None
        if kind == "soil":
            rows = entry.get("runtime_surface")
            if not runtime_rows:
                return entry, None
            if (not isinstance(rows, list)
                    or {row.get("field") for row in rows} != {row[0] for row in runtime_rows}):
                return None, "it was fetched without " + ", ".join(row[0] for row in runtime_rows)
            fallen = sorted(row["field"] for row in rows
                            if row.get("fallback_id") and row.get("field") in declared)
            return (None, f"it has no {', '.join(fallen)} record, which the configuration declares") \
                if fallen else (entry, None)
        if entry.get("mode") == "full-file":
            return entry, None
        if "optional_surface" not in entry:
            return None, "it was fetched before subsets took the boundary layer height and cloud layers"
        missing = [name for name in extras if name not in claimed_extras]
        if missing:
            return None, "it was fetched without " + ", ".join(missing)
        optional = len(entry["optional_surface"])
        if analyzed_aerosol and entry["records"] != transport.atmosphere_record_count(
                analyzed_aerosol=True, extras=claimed_extras) + optional:
            return None, "it was fetched without the analyzed aerosol numbers"
        return entry, None

    def atmosphere(path, hour):
        observed = message_lengths(path)
        rows, host = index.rows((hour, "wrfnat"))
        if rows is None:
            return None, "no host answered with this hour's index, so its bytes could not be checked"
        common = dict(hour=hour, kind="atmosphere", host=host, product="wrfnat",
                      records=len(observed))
        if _is_whole(observed, rows, size=path.stat().st_size,
                     object_size=lambda: index.size((hour, "wrfnat"), host)):
            return entry_of(path, mode="full-file", **common), None
        lengths = _index_lengths(rows)
        published = transport.optional_surface_published(
            "\n".join(row.raw for row in rows))
        optional = transport.optional_surface_selectors(published)

        def holds(with_extras, aerosol, with_optional=True):
            picked = _selected(rows, atmosphere_selectors(with_extras, aerosol)
                               + (optional if with_optional else ()),
                               transport.ACCUMULATION_EXCLUSION)
            return _same_lengths(observed, [lengths[i] for i in picked])

        from woof.preparation_assets import HRRR_START_EXTRAS
        wider = requested_extra_fields(tuple(extras) + tuple(
            name for name in HRRR_START_EXTRAS if name not in extras))
        for with_extras in dict.fromkeys((extras, wider)):
            for aerosol in dict.fromkeys((bool(analyzed_aerosol), True)):
                if holds(with_extras, aerosol):
                    return entry_of(path, mode="idx-subset",
                                    optional_surface=list(optional), **common), None
        for with_extras in dict.fromkeys((extras, wider, ())):
            for aerosol in (True, False):
                lacking = [name for name in extras if name not in with_extras]
                if analyzed_aerosol and not aerosol:
                    lacking.append("the analyzed aerosol numbers")
                if lacking and holds(with_extras, aerosol):
                    return None, "it was fetched without " + ", ".join(lacking)
                if holds(with_extras, aerosol, with_optional=False):
                    return None, "it was fetched before subsets took the boundary layer height and cloud layers"
        return None, (f"its messages are not the ones {host} publishes for "
                      f"{cycle:%Y-%m-%dT%H}Z f{hour:02d}")

    def soil(path, hour):
        observed = message_lengths(path)
        rows, host = index.rows((hour, "wrfprs"))
        if rows is None:
            return None, "no host answered with this hour's index, so its bytes could not be checked"
        lengths = _index_lengths(rows)
        picked = _selected(rows, transport.soil_selectors(),
                           transport.ACCUMULATION_EXCLUSION)
        count = len(picked)
        if not _same_lengths(observed[:count], [lengths[i] for i in picked]):
            return None, (f"its messages are not the soil records {host} publishes for "
                          f"{cycle:%Y-%m-%dT%H}Z f{hour:02d}")
        binding = None
        if runtime_rows:
            # The fetch adds each runtime surface record behind the soil
            # records.  Adding them again to a copy of the soil records says
            # whether this file ends with the same ones.
            from woof.runtime_surface_fetch import append_runtime_surface_records
            with tempfile.TemporaryDirectory(prefix="gpuwm-soil-check-") as scratch:
                again = Path(scratch) / path.name
                with path.open("rb") as source, again.open("wb") as target:
                    left = sum(observed[:count])
                    while left:
                        block = source.read(min(left, 1 << 20))
                        target.write(block)
                        left -= len(block)
                try:
                    binding = append_runtime_surface_records(
                        again, adapter=adapter, cycle=cycle, lead=hour, host=host,
                        binary=binary, cache_dir=cache_dir, progress=lambda _line: None,
                        declared=declared)
                except (OSError, RuntimeError, ValueError) as error:
                    return None, f"its surface records could not be checked ({error})"
                if fetch.sha256_file(again) != fetch.existing_file_digest(path):
                    return None, "it was fetched without " + ", ".join(
                        row[0] for row in runtime_rows)
        return entry_of(path, hour=hour, kind="soil", host=host, product="wrfprs",
                        records=len(observed), mode="idx-subset",
                        **({"runtime_surface": binding} if binding else {})), None

    def look(job):
        hour, kind, name = job
        path = folder / name
        entry = claims.get(name)
        if entry is not None:
            if stranger is not None:
                return name, None, stranger
            answer, why = claimed(path, entry, kind)
            if answer is not None or why is not None:
                return name, answer, why
        try:
            answer, why = (atmosphere if kind == "atmosphere" else soil)(path, hour)
        except (OSError, ValueError) as error:
            return name, None, f"it is not a whole GRIB file ({_said(error, path)})"
        return name, answer, why

    jobs = [(hour, kind, name) for hour in hours for kind, name in (
                ("atmosphere", f"hrrr.t{cycle:%H}z.wrfnatf{hour:02d}.grib2"),
                ("soil", f"hrrr.t{cycle:%H}z.soilf{hour:02d}.grib2"))
            if (folder / name).exists()]
    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        for name, entry, why in pool.map(look, jobs):
            if entry is not None:
                found.usable[name] = entry
            else:
                found.refused[name] = why
    return found


def _said(error, path) -> str:
    return str(error).replace(str(path), path.name)


# ---------------------------------------------------------------------------
# GFS and GDAS
# ---------------------------------------------------------------------------

def gfs_names(source, cycle, hours, *, whole: bool) -> dict[int, str]:
    """``{hour: name}`` of the request's files: whole objects, or grib-filter crops."""

    from woof.fetch import GFS_CONTAINER_PREFIX

    prefix = GFS_CONTAINER_PREFIX[source]
    return {hour: f"{prefix}.t{cycle:%H}z.pgrb2.0p25.f{hour:03d}"
            + ("" if whole else ".subset.grib2") for hour in hours}


def _outgrown(names) -> str:
    return f"an earlier woof fetched it without {', '.join(names)}, which this version reads"


def examine_gfs(folder, *, source, cycle, area, hours, mode_of, levels_of=None,
                hosts=()) -> Found:
    """The GFS or GDAS files of ``folder`` that match this request.

    ``mode_of(folder)`` is the byte transport the fetch would take there, and
    ``levels_of(receipt)`` the pressure levels this request needs from what the
    receipt says was published.  A crop carries neither its area nor, in its
    name, its date, so one no receipt claims matches only beside crops the
    receipt does claim, with the same number of records.  Whole objects are
    held to the host's index.
    """

    from woof import fetch

    folder, found = Path(folder), Found()
    if not folder.is_dir():
        return found
    receipt = fetch._load_fetch_manifest(folder)
    mode = None
    if receipt is None:
        if holds_files(folder):
            found.other = NO_RECEIPT
    else:
        wanted = {"source": source, "cycle": cycle.strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "area": None if area is None else area.as_manifest()}
        if any(receipt.get(key) != wanted[key] for key in ("source", "cycle")):
            found.other = ("its receipt is for "
                           f"{receipt.get('source')} {str(receipt.get('cycle'))[:13]}")
        elif receipt.get("area") != wanted["area"]:
            found.other = "its receipt is for another area"
    changed = None
    if found.other is None:
        try:
            mode = mode_of(folder)
            if receipt is not None:
                fetch.require_matching_request(folder, source=source, cycle=cycle,
                                               area=area, mode=mode)
        except ValueError as error:
            changed = str(error).splitlines()[0]
    claims = {} if receipt is None or found.other is not None else {
        entry["name"]: entry for entry in receipt.get("files") or ()
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
        and entry.get("forecast_hour") is not None}
    strangers = set() if receipt is None or found.other is None else {
        entry.get("name") for entry in receipt.get("files") or ()
        if isinstance(entry, dict)}
    if changed is not None and mode is not None:
        found.other = f"it holds a {receipt.get('mode') or 'nomads-cgi-subset'} fetch, and this request is {mode}"
    levels = None
    if claims and levels_of is not None and mode == "nomads-cgi-subset":
        levels = levels_of(receipt)
    lacking = fetch.lacking_variables(receipt, source) if claims and mode == fetch.GFS_RECORDS_MODE else []
    index = _Hosts(hosts, lambda key, host: fetch.fetch_endpoints.endpoint_named(
        source, host).url(fetch.gfs_object_key(cycle, key, source)))
    counts = {entry.get("grib2_messages") for entry in claims.values()}

    def crop(path):
        entry = claims.get(path.name)
        if entry is not None:
            if (path.stat().st_size != entry.get("bytes")
                    or fetch.existing_file_digest(path) != entry.get("sha256")):
                return None, CHANGED
            if levels is not None and not levels:
                return None, "it was cut to other pressure levels or variables"
            return entry, None
        if path.name in strangers:
            return None, found.other
        if not claims:
            return None, "a crop names neither its date nor its area, and no receipt says which request it is"
        sibling = next((folder / name for name in claims if (folder / name).is_file()), None)
        if (sibling is None
                or len(message_lengths(path)) != len(message_lengths(sibling))):
            return None, "it does not carry the records of the files its receipt claims"
        return {}, None

    def whole(path, hour):
        entry = claims.get(path.name)
        if entry is not None:
            if (path.stat().st_size != entry.get("bytes")
                    or fetch.existing_file_digest(path) != entry.get("sha256")):
                return None, CHANGED
            if lacking:
                return None, _outgrown(lacking)
            return entry, None
        observed = message_lengths(path)
        rows, host = index.rows(hour)
        if rows is None:
            return None, "no host answered with this hour's index, so its bytes could not be checked"
        if _is_whole(observed, rows, size=path.stat().st_size,
                     object_size=lambda: index.size(hour, host)):
            return {"whole": True}, None
        remaining = iter(_index_lengths(rows))
        if claims and all(any(want is None or want == have for want in remaining)
                          for have in observed):
            return {}, None  # records this folder's fetch cut from the object
        return None, (f"its messages are not the ones {host} publishes for "
                      f"{cycle:%Y-%m-%dT%H}Z f{hour:03d}")

    wholes = gfs_names(source, cycle, hours, whole=True)
    crops = gfs_names(source, cycle, hours, whole=False)
    by_hand = mode in (None, "nomads-cgi-subset") and not claims and all(
        (folder / name).is_file() for name in wholes.values())
    takes_whole = by_hand or mode not in (None, "nomads-cgi-subset")
    jobs = [(hour, name) for hour, name in (wholes if takes_whole else crops).items()
            if (folder / name).exists()]

    def look(job):
        hour, name = job
        path = folder / name
        try:
            entry, why = whole(path, hour) if takes_whole else crop(path)
        except (OSError, ValueError) as error:
            return name, None, f"it is not a whole GRIB file ({_said(error, path)})"
        return name, entry, why

    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        for name, entry, why in pool.map(look, jobs):
            if entry is None:
                found.refused[name] = why
            elif entry:
                found.usable[name] = entry
    if changed is not None and not found.refused and found.other is None:
        found.other = changed
    if found.other is not None and not takes_whole:
        for name in wholes.values():
            if (folder / name).is_file():
                found.refused[name] = ("it is a whole object, other hours are not here as whole "
                                       "objects, and this run takes a crop of every hour")
    return found


# ---------------------------------------------------------------------------
# the table routes, and the annual CF archives
# ---------------------------------------------------------------------------

def examine_route(folder, plan, *, opener=None) -> Found:
    """The objects of ``plan`` that ``folder`` already holds and the fetch would use."""

    from woof import fetch_routes
    from woof.fetch_adoption import adopt

    folder, found = Path(folder), Found()
    if not folder.is_dir():
        return found
    prior = fetch_routes._prior_entries(folder)
    try:
        fetch_routes.check_prior_request(folder, plan)
    except ValueError as error:
        detail = str(error).splitlines()[0]
        found.other = "its receipt is for another request" + (
            " " + detail[detail.index("("):].rstrip(".") if "(" in detail else "")
        prior = {}
    ladder = plan.ladder or (plan.host,)

    def look(obj):
        path = folder / obj.relpath
        if not path.exists():
            return None
        outgrown: dict[str, list[str]] = {}
        known = fetch_routes._reusable_entry(folder, plan, obj, prior, outgrown)
        if known is not None:
            return obj, dict(known), None
        if outgrown:
            return obj, None, _outgrown(outgrown[obj.relpath])
        if prior.get(obj.relpath) or fetch_routes._recovery_entry(folder, plan, obj):
            return obj, None, CHANGED
        said: list[str] = []
        entry = adopt(path, obj, ladder=ladder,
                      magic=fetch_routes._magic_for(plan, obj.role),
                      verify_payload=fetch_routes._verify_payload,
                      opener=opener, progress=said.append)
        if entry is None:
            why = said[-1].split("rejected: ", 1)[-1] if said else "it could not be checked against its host"
            return obj, None, why
        return obj, dict(entry), None

    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        for answer in pool.map(look, plan.objects):
            if answer is None:
                continue
            obj, entry, why = answer
            if entry is None:
                found.refused[obj.relpath] = why
            else:
                found.usable[obj.relpath] = entry
    return found


__all__ = ["examine_gfs", "examine_hrrr", "examine_route", "gfs_names",
           "holds_files", "message_lengths"]
