"""Which checkpoints of another release, or of a shorter forecast, go on here.

A checkpoint records the settings, grid, boundary series and schemes it was
written under, and every one of those is compared when it is read
(:mod:`woof.io.restart`).  Beside them its outer identity also digests the
files of the program that wrote it and the preparation as a whole.  Both of
those move while the forecast is the same one: the first at every release,
the second when the same forecast is prepared for more hours.  Refusing on
them ended every saved forecast at an upgrade, and left a finished forecast
with no way to be run longer.

So the two are read for what they are.  What the model runs from is still
compared value for value, and :func:`said` states in one line each what
differs: the release, the schemes that are computed differently, the length.
One thing cannot match to the byte: a release that prepares its start and
boundaries again rounds some of their values differently.  Such a forecast
goes on over the new boundary data when it stands on the same base state.

Strict numerics promises the bytes of one build, so there a checkpoint goes
on only under the build that wrote it; a longer run of that build keeps them,
because every interval it shares is the same to the byte.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace

#: In-memory only: what a member's own checks accepted as different.
NOTES_KEY = "_differs_from_writer"

#: In-memory only: the boundary series was prepared again by this release.
PREPARED_AGAIN_KEY = "_prepared_again"

#: What rounding leaves between two preparations of one base state, relative.
#: A terrain 0.2 m higher moves the lowest levels by more.
BASE_ROUND_OFF = 1.0e-6

#: Digests of the program's own files.  They name the build, not the forecast.
BUILD_COMPONENTS = frozenset({"runtime_source_identity", "schema"})

#: Digests of a preparation as a whole.  A preparation of the same start for
#: more hours has other digests; its start and its shared boundary intervals
#: are compared on their own (:func:`same_start_and_forcing`).
PREPARATION_COMPONENTS = frozenset({
    "prepared_content_sha256", "prepared_head_sha256", "authority_sha256",
    "preparation_receipt_sha256", "domain_cache_content_sha256"})


def _strict() -> bool:
    from woof.numerics import is_strict

    return bool(is_strict())


def _this_version() -> str:
    from woof import __version__

    return str(__version__)


def writer_version(header) -> str | None:
    producer = header.get("producer") if isinstance(header, Mapping) else None
    version = producer.get("version") if isinstance(producer, Mapping) else None
    return version if isinstance(version, str) and version else None


def other_release(header) -> bool:
    """Was this checkpoint written by another release, and may that differ?"""

    version = writer_version(header)
    return version is not None and version != _this_version() and not _strict()


def stored_run_seconds(header) -> float | None:
    config = header.get("config") if isinstance(header, Mapping) else None
    value = config.get("run_seconds") if isinstance(config, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def longer(header, cfg) -> bool:
    """Does the resuming run go on past the end the checkpoint's run had?"""

    before = stored_run_seconds(header)
    now = getattr(cfg, "run_seconds", None)
    return (before is not None and isinstance(now, (int, float))
            and before > 0 and float(now) > before)


def note(header, words: str) -> None:
    """Keep ``words`` for :func:`said`.  ``header`` is the loaded copy."""

    header.setdefault(NOTES_KEY, []).append(str(words))


def same_start_and_forcing(header, state, elapsed) -> bool:
    """Is the live setup the checkpoint's, with boundary intervals added after it?

    The checkpoint's setup digest covers the base state, coordinates, map
    factors and every boundary interval its run had.  The same digest over
    the live state seen with only its first intervals is equal exactly when
    all of those are byte-identical, so what a longer preparation may add is
    intervals past the end, and nothing else.
    """

    from woof.io import restart

    boundaries = getattr(state, "lateral_boundaries", None)
    intervals = getattr(boundaries, "intervals", None)
    before = stored_run_seconds(header)
    wanted = header.get("setup_fingerprint")
    if intervals is None or before is None or not isinstance(wanted, str):
        return False
    total = len(intervals)
    # The interval the shorter run ended in, then its neighbours: a source
    # may prepare one frame past the end, or have ended inside an interval.
    last = next((index for index in range(total)
                 if float(intervals[index].end_seconds) >= before), total - 1)
    for count in dict.fromkeys((last + 1, last + 2, last)):
        if not 1 <= count < total:
            continue
        if float(intervals[count - 1].end_seconds) < float(elapsed):
            continue
        view = restart._ReadyPrefixState(state, intervals, count=count)
        if restart.setup_fingerprint(view) == wanted:
            return True
    return False


def prepared_again(header, stored, state) -> bool:
    """Does another release's forecast go on over this release's preparation?

    ``al`` and ``alt`` in the checkpoint differ by the base inverse density
    its perturbations stand on, which carries the terrain, the levels and the
    base profile of every column.  Where feedback from a nest has moved the
    base under that nest, the outermost columns, which no nest covers, are
    compared.
    """

    import numpy as np

    from woof.io import restart

    if not other_release(header):
        return False
    al, alt = stored.get("state/al"), stored.get("state/alt")
    base = getattr(state, "alb", None)
    if al is None or alt is None or base is None:
        return False
    base = restart._host(base)
    if base.ndim == 1:  # one profile, over flat ground
        base = base[:, None, None]
    if alt.shape != al.shape or alt.ndim != 3 or base.shape[0] != alt.shape[0]:
        return False
    try:
        base = np.broadcast_to(base, alt.shape)
    except ValueError:
        return False
    sides = [np.s_[...]]
    if header.get("strict_feedback_base") is not None:
        sides = [np.s_[:, 0, :], np.s_[:, -1, :], np.s_[:, :, 0], np.s_[:, :, -1]]
    for side in sides:
        live = base[side].astype(np.float64)
        written = alt[side].astype(np.float64) - al[side]
        if not (np.abs(written - live) <= BASE_ROUND_OFF * np.abs(live)).all():
            return False
    header[PREPARED_AGAIN_KEY] = getattr(state, "lateral_boundaries", None) is not None
    return True


def _without_run_length(plan):
    if not isinstance(plan, Mapping):
        return plan
    return {name: value for name, value in plan.items()
            if name not in ("run_seconds", "total_steps", "forecast_seconds")}


def accepts(header, model, *, longer_run: bool | None = None) -> bool:
    """Do the named identity components differ only in build, or in length?

    Asked where the outer fingerprint does not match.  Each member's own
    settings, setup, boundary series and schemes have been compared before
    this, so a component dropped here is one those checks already cover.
    """

    from woof.io import restart

    stored = header.get("experiment_fingerprint_components")
    live = restart._fingerprint_components(model)
    if longer_run is None:
        longer_run = longer(header, _root_run(model))
    released = other_release(header)
    if not isinstance(stored, Mapping) or not isinstance(live, Mapping):
        # A release that recorded the digest alone: what its members record
        # is what there is to compare, and that has been compared.
        return released and not isinstance(header.get("relocation"), Mapping)
    loose = set() if _strict() else set(BUILD_COMPONENTS)
    if longer_run or released:
        loose |= PREPARATION_COMPONENTS
    one = {name: value for name, value in stored.items() if name not in loose}
    two = {name: value for name, value in live.items() if name not in loose}
    if longer_run:
        for side in (one, two):
            if "execution_plan" in side:
                side["execution_plan"] = _without_run_length(side["execution_plan"])
        if (isinstance(one.get("input_catalog"), Mapping)
                and isinstance(two.get("input_catalog"), Mapping)
                and all(words.endswith(" is new") for words in
                        restart._catalog_differences(one["input_catalog"], two["input_catalog"]))):
            one.pop("input_catalog"), two.pop("input_catalog")
    return restart._identity_matches_under_current_rules(
        {"experiment_fingerprint_components": one},
        SimpleNamespace(_experiment_fingerprint_components=two))


def _root_run(model):
    root = getattr(model, "root", None)
    return getattr(getattr(root, "cfg", None), "run", None)


def _hours(seconds: float) -> str:
    return f"{seconds / 3600.0:g} h"


def said(headers: Mapping, model) -> list[str]:
    """What differs between the checkpoint and this run, one plain line each."""

    header = next(iter(headers.values()), None)
    if header is None:
        return []
    lines = []
    version = writer_version(header)
    again = any(member.get(PREPARED_AGAIN_KEY) for member in headers.values())
    if other_release(header):
        lines.append(f"The checkpoint was written by woof {version} and goes on under "
                     f"{_this_version()}: its settings"
                     + (" and grid match, and its boundary data was prepared again by this release."
                        if again else ", grid and boundary data match."))
    changed = list(dict.fromkeys(
        words for member in headers.values() for words in member.get(NOTES_KEY, ())))
    if changed:
        lines.append("Computed differently from here on: " + "; ".join(changed) + ".")
    run = _root_run(model)
    if longer(header, run):
        lines.append(f"The forecast ran to {_hours(stored_run_seconds(header))} and goes on to "
                     f"{_hours(float(run.run_seconds))}: same start"
                     + ("." if again else ", same boundary data up to there."))
    return lines


def announce(headers: Mapping, model) -> list[str]:
    """Say :func:`said` once and keep it on the model for the run's record."""

    import sys

    lines = said(headers, model)
    for line in lines:
        print(f"restart: {line}", file=sys.stderr, flush=True)
    if lines:
        model._restart_differs = tuple(lines)
    return lines
