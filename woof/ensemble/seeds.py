"""Deterministic member seeds (EXPERIMENTAL).

A member's seed is a pure function of the ensemble's base seed and the
member index, so the same ensemble config reproduces the same member
streams on any machine, in any order, after any resume.  The derivation
string is versioned: changing how seeds are derived must change
:data:`SEED_DERIVATION` so that old manifests cannot be mistaken for new
ones.
"""

from __future__ import annotations

import hashlib

#: Versioned derivation label.  Recorded in every ensemble manifest.
SEED_DERIVATION = "gpuwm-ensemble-seed.v1"

#: Seeds are 64-bit unsigned: wide enough for any RNG this project uses,
#: narrow enough to survive JSON round-trips without precision games
#: (json.dumps writes it exactly; json.loads reads it back as an int).
SEED_BITS = 64


def member_seed(base_seed: int, index: int) -> int:
    """The seed for member ``index`` of an ensemble based on ``base_seed``.

    Deterministic, order-independent, and collision-resistant across both
    arguments: seeds are the leading 64 bits of
    ``sha256("gpuwm-ensemble-seed.v1:<base>:<index>")``.  Sequential base
    seeds therefore do not produce correlated member seeds, which a naive
    ``base_seed + index`` would.
    """
    if not isinstance(base_seed, int) or isinstance(base_seed, bool):
        raise TypeError(f"base_seed must be an int, got {base_seed!r}")
    if not isinstance(index, int) or isinstance(index, bool):
        raise TypeError(f"member index must be an int, got {index!r}")
    if base_seed < 0:
        raise ValueError(f"base_seed must be non-negative, got {base_seed}")
    if index < 0:
        raise ValueError(f"member index must be non-negative, got {index}")
    payload = f"{SEED_DERIVATION}:{base_seed}:{index}".encode("ascii")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[: SEED_BITS // 8], "big")


def seed_root(base_seed: int, start) -> int:
    """The base seed of an ensemble that starts at ``start``: the start's year, month, day and hour, then ``base_seed``.

    THE BREAKAGE THIS PREVENTS (23 Dec 2026): member 7 of a ladder drew the same wind offset, the same soil and sea change
    and the same random physics in every forecast cycle, so its errors never averaged out over many days (WRF's own
    random numbers take the start time in for this reason). The same start twice draws the same members; the storm-scale
    sets count theirs by the same rule."""
    return int(f"{start:%Y%m%d%H}") * 1_000_000 + base_seed


def variant_seed(base_seed: int, index: int, variants=()) -> int:
    """Member ``index``'s seed, drawn from its variant's own ``seed`` number when it names one.

    THE BREAKAGE THIS PREVENTS (21 Dec 2026): a storm-scale set runs two members a card, each pair its own run, and
    every run counted its members from 0.  The ten members of sixteen under stochastic physics drew two noise fields
    between them (one when a card held one member), and of 64 members 22 were another member run again."""
    number = variants[index].get("seed") if variants else None
    return member_seed(base_seed, index if number is None else number)
