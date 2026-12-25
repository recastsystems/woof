"""Which members of an ensemble start row a run takes: the ``--member`` and ``--members`` words of the doors.

Grammar (spaces and case ignored)::

    SPEC   := ITEM ("," ITEM)*
    ITEM   := "all" | MEMBER | MEMBER "-" MEMBER | ROWID
    MEMBER := "m" DIGITS | DIGITS | a declared member tag     (m3 = m003 = 3 = 003 = member 3)
    ROWID  := id or alias of a deterministic init-sources row whose map holds the region ("rrfs", "hrrr")

A deterministic start row (``hrrr``, ``rrfs``, ``gfs``, ``ifs``: no members of its own) takes numbers too on a door that
asks for them (``generated=True``, the regional door): ``1-8`` is eight members from the row's one start, each with its
own SPPT and SKEB stream, as the global door's ``--members`` on a deterministic source; the row's own name in the spec
is one more member from the same start.

``all`` is the start row's declared members (the control first when one is declared, then the perturbed members in
order). Ranges are inclusive and ascending. The spec's order is kept and each member appears once. A deterministic
row named in a spec is one more member of the ensemble: its own start, its own boundaries.

THE BREAKAGE THIS PREVENTS: each door spelled members its own way (GEFS an int on the regional door, a list on the
global door, NOAA's ``m003`` tags nowhere), so a REFS member could not be named on the door a user already calls, and
an ensemble spec had no single reading the regional ensemble, its products and the site could share.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any, Iterable

from .init_sources import InitSourceRefusal, _norm

_MEMBER = re.compile(r"m?(\d+)")


class MemberSpecRefusal(InitSourceRefusal):
    """A member word names no member of the row, names one twice, or runs backwards; the sentence says which."""


@dataclass(frozen=True)
class MemberRef:
    """One member of an ensemble run: a member of the start row, or a deterministic row taken as a member."""

    row: str                 # resolved init-sources row id: "rrfs-ens", "rrfs", "hrrr", "gefs", ...
    number: int | None       # GRIB member number; None for a deterministic row
    tag: str                 # "m003" (the row's tag format applied) or the row id for a deterministic row
    lag_hours: int = 0
    generated: int | None = None    # the identity of a member generated from a deterministic row's one start

    @property
    def key(self) -> str:
        """The member's folder and record name: ``m003``, ``m003-l06``, ``rrfs``, ``rrfs-l06`` (lower case)."""
        base = self.tag.lower()
        return f"{base}-l{int(self.lag_hours):02d}" if self.lag_hours else base


def _blocks(row: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    members = row.get("members") or {}
    return members.get("control"), members.get("perturbed")


def _tag(block: dict[str, Any] | None, number: int) -> str:
    template = str((block or {}).get("tag") or "")
    return template.format(member=number) if template else str(number)


def _word(block: dict[str, Any], number: int) -> str:
    """A perturbed member as a user writes it: the row's tag, numbered when the tag carries no number of its own
    (aifs-ens publishes every perturbed member as ``pf``: ``pf3``).  THE BREAKAGE THIS PREVENTS (2026-12-07): an aifs-ens refusal read "published: pf..pf, control cf" and ``pf3`` was
    refused."""
    tag = _tag(block, number)
    return tag if any(ch.isdigit() for ch in tag) else f"{tag}{number}"


def published_words(row: dict[str, Any]) -> str:
    """The row's declared members in words: ``published: m001..m005, no control``."""
    control, perturbed = _blocks(row)
    if perturbed is None and control is None:
        return "it declares no members"
    parts = []
    if perturbed is not None:
        first, last = int(perturbed["first"]), int(perturbed["last"])
        parts.append(_word(perturbed, first) + (f"..{_word(perturbed, last)}" if last != first else ""))
    parts.append(f"control {_tag(control, int(control['number']))}" if control is not None else "no control")
    return "published: " + ", ".join(parts)


def declared_numbers(row: dict[str, Any]) -> list[int]:
    """Every member number the row declares: the control first, then the perturbed members in order."""
    control, perturbed = _blocks(row)
    numbers = [int(control["number"])] if control is not None else []
    if perturbed is not None:
        numbers += [n for n in range(int(perturbed["first"]), int(perturbed["last"]) + 1) if n not in numbers]
    return numbers


def member_tag(row: dict[str, Any], number: int) -> str:
    """NOAA's (or the publisher's) name for member ``number`` of ``row``: ``m003``, ``gep03``, ``gec00``."""
    control, perturbed = _blocks(row)
    if control is not None and int(control["number"]) == int(number):
        return _tag(control, int(number))
    return _tag(perturbed, int(number))


def _number(token: str, row: dict[str, Any]) -> int | None:
    """The member number a normalised token spells (``m3``, ``003``, or one of the row's own tags), else None."""
    match = _MEMBER.fullmatch(token)
    if match:
        return int(match.group(1))
    for number in declared_numbers(row):
        if member_tag(row, number).lower() == token:
            return number
    _, perturbed = _blocks(row)
    template = str((perturbed or {}).get("tag") or "")
    if template and "{" not in template and token.startswith(template.lower()) and token[len(template):].isdigit():
        return int(token[len(template):])        # pf3, pf03: a numbered word of an unnumbered tag
    return None


def _is_member(row: dict[str, Any], number: int) -> bool:
    return number in declared_numbers(row)


#: A generated member as a user writes it: ``3``, ``003``, ``m003`` or its folder's own name, ``mem003``.
_GENERATED = re.compile(r"(?:mem|m)?(\d+)")


def generated_tag(number: int) -> str:
    """The folder and record name of generated member ``number``: ``mem003``, the global door's own run id."""
    return f"mem{int(number):03d}"


def _generated_numbers(item: str) -> list[int] | None:
    """The identities ``3``, ``mem003`` or ``1-8`` spells on a row with no members of its own; None for other words."""
    ends = [_GENERATED.fullmatch(end) for end in item.split("-")]
    if len(ends) > 2 or None in ends:
        return None
    first, last = int(ends[0].group(1)), int(ends[-1].group(1))
    return list(range(first, last + 1)) if first <= last else []


def parse_one_member(token: "str | int", row: dict[str, Any]) -> int:
    """The ``--member`` value: ``m003``, ``3``, ``003`` or the row's own tag, as the GRIB member number.

    An int keeps working as before (GEFS 0..30). When ``row`` declares members the number must be one of them; a row
    that declares none takes the number as written (the door then says the member would be ignored)."""
    if isinstance(token, bool):
        raise MemberSpecRefusal(f"--member {token!r} is not a member number")
    text = str(token)
    norm = re.sub(r"\s+", "", text).lower()
    number = _number(norm, row) if not isinstance(token, int) else int(token)
    declares = (row.get("members") or None) is not None
    if number is None or (declares and not _is_member(row, number)):
        raise MemberSpecRefusal(f"--member '{norm}' is not a member of {row['id']} ({published_words(row)})")
    return number


def _deterministic(table: dict[str, Any], token: str, start_row: dict[str, Any],
                   region: "tuple[float, float, float] | None") -> dict[str, Any] | None:
    """The deterministic row ``token`` names, when its map holds the region; else None."""
    found = next((row for row in table.get("sources", ())
                  if token in {_norm(name) for name in (row["id"], *row.get("aliases", ()))}), None)
    if (found is None or found.get("members") is not None or found.get("status") == "refused"
            or found["id"] == start_row["id"]):
        return None
    if region is not None:
        lat, lon, reach = region
        from .packaged_intermediate import coverage_refusal
        if found.get("coverage", "global") != "global":
            try:
                refusal = coverage_refusal(found, (float(lat), float(lon)), float(reach))
                if refusal is None and found.get("coverage_window") is None:
                    from .hrrr_intermediate import SOURCE_ROWS, cap_coverage_refusal
                    projected = (found.get("intermediate") or {}).get("row")
                    if projected in SOURCE_ROWS:
                        refusal = cap_coverage_refusal(SOURCE_ROWS[projected], (float(lat), float(lon)), float(reach))
            except InitSourceRefusal:
                raise
            except Exception:  # a map that cannot be read here holds nothing we can vouch for
                return None
            if refusal:
                return None
    return found


def parse_member_spec(spec: str, start_row: dict[str, Any], table: dict[str, Any] | None = None, *,
                      region: "tuple[float, float, float] | None" = None,
                      generated: bool = False) -> list[MemberRef]:
    """``--members SPEC`` against the start row, as :class:`MemberRef` in the spec's order, each once.

    ``table``: the init-sources table (default: the installed one) the deterministic row ids resolve in.
    ``region`` (keyword, optional): ``(lat, lon, reach_km)``; when given, a deterministic row is admitted only if its
    map holds that circle (the regional door checks every member's map again before its mesh either way).
    ``generated`` (keyword): a start row that declares no members takes plain numbers as members generated from its one
    start (:attr:`MemberRef.generated`), and its own name as one more member from that start.

    THE BREAKAGE THIS PREVENTS (20 Dec 2026): ``regional --source hrrr --members 1-8`` was refused with "it declares no
    members", though the help offers generated members on a deterministic source and ``global --members`` runs them."""
    if table is None:
        from .init_sources import load_table
        table = load_table()
    row_id = start_row["id"]
    shown = str(spec).strip()
    words = published_words(start_row)
    members: list[MemberRef] = []
    seen: set[str] = set()

    def refuse_member(token: str) -> None:
        raise MemberSpecRefusal(f"--members '{shown}': '{token}' is not a member of {row_id} ({words})")

    def add(ref: MemberRef) -> None:
        if ref.key in seen:
            raise MemberSpecRefusal(f"--members '{shown}' names {ref.key} twice")
        seen.add(ref.key)
        members.append(ref)

    def member_ref(number: int) -> MemberRef:
        # THE BREAKAGE THIS PREVENTS (0.7.15): AIFS ENS tags every perturbed member "pf", so 0-3 "names pf twice" and no
        # region or zoom globe could run that ensemble.
        control, perturbed = _blocks(start_row)
        own = control is not None and int(control["number"]) == int(number)
        return MemberRef(row=row_id, number=number, tag=_tag(control, number) if own else _word(perturbed, number))

    items = re.sub(r"\s+", "", shown).lower().split(",")
    generates = generated and not declared_numbers(start_row)
    own_names = {_norm(name) for name in (row_id, *start_row.get("aliases", ()))}
    for item in items:
        if generates and item:
            if item == "all":
                raise MemberSpecRefusal(f"--members '{shown}': {row_id} publishes one forecast, so 'all' names no "
                                        "number of members; give how many to generate from it, as 1-8")
            numbers = _generated_numbers(item)
            if numbers == []:
                raise MemberSpecRefusal(f"--members '{shown}': range '{item}' runs backwards")
            for number in numbers or ():
                add(MemberRef(row=row_id, number=None, tag=generated_tag(number), generated=number))
            if numbers:
                continue
            if _norm(item) in own_names:
                add(MemberRef(row=row_id, number=None, tag=row_id))
                continue
        if item == "all":
            numbers = declared_numbers(start_row)
            if not numbers:
                refuse_member(item)
            for number in numbers:
                add(member_ref(number))
            continue
        number = _number(item, start_row) if item else None
        if number is not None:
            if not _is_member(start_row, number):
                refuse_member(item)
            add(member_ref(number))
            continue
        pair = item.split("-", 1) if item.count("-") == 1 else None
        ends = [_number(end, start_row) if end else None for end in pair] if pair else None
        if ends and None not in ends:
            first, last = ends
            if first > last:
                raise MemberSpecRefusal(f"--members '{shown}': range '{item}' runs backwards")
            for end, number in zip(pair, ends):
                if not _is_member(start_row, number):
                    refuse_member(end)
            for number in range(first, last + 1):
                if not _is_member(start_row, number):
                    refuse_member(member_tag(start_row, number))
                add(member_ref(number))
            continue
        found = _deterministic(table, _norm(item), start_row, region) if item else None
        if found is None:
            raise MemberSpecRefusal(f"--members '{shown}': '{item}' is neither a member of {row_id} nor a "
                                    "deterministic start whose map holds this region")
        add(MemberRef(row=found["id"], number=None, tag=found["id"]))
    return members


def with_lags(members: Iterable[MemberRef], lags: Iterable[int]) -> list[MemberRef]:
    """Every member at every lag, lag-major: all members at the first lag, then all at the next (``--lagged 0,6``)."""
    members = list(members)
    result = []
    for lag in lags:
        if type(lag) is not int or lag < 0:
            raise MemberSpecRefusal(f"--lagged {lag!r}: a lag is a nonnegative whole number of hours")
        result.extend(replace(member, lag_hours=lag) for member in members)
    return result


__all__ = ["MemberRef", "MemberSpecRefusal", "declared_numbers", "generated_tag", "member_tag", "parse_member_spec",
           "parse_one_member", "published_words", "with_lags"]
