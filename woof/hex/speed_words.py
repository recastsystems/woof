"""The forward-speed words: changes found by an audit of a forecast cycle on the 8-card CONUS globe (19 Nov 2026),
made engine changes here.

Every word is ON unless set to 0/off/false/no (since 19 Nov 2026, after three runs with every word on against off:
the 8-card CONUS cycle, 0 of 2,256,119,492 words different; a resume, 0 of 564,030,001 words, the restart exact; and
a cycle hour on two ranks, 0 of 1,965,521,201 words); with every word set off a run is the bytes it was.  None of them
changes arithmetic:
each one changes how many launches carry the same per-element work, which stream a copy is queued on, how often a
descriptor table is uploaded, which host copies are made, or when the parent process lets go of memory it no longer
reads.  Each word's proof (a two-rank forecast and cycle hour with the word on against off, every output word
compared) was made before the word was turned on; a word whose proof is not identical stays off.

  GPUWM_HEX_LIMITER_BATCH=N        multi-rank monotonic limiter: N species a pass, so ceil(species/N) round-E halo
                                   exchanges a step instead of one per species (cuda_transport_v841, mpi_v842);
                                   unset, 7, narrowed before the run where 7 does not fit the cards
                                   (choose_limiter_width)
  GPUWM_HEX_HALO_PARALLEL_RECV=1   process halo transport: each peer's receive copy on its own stream, joined before
                                   the unpack (no head-of-line wait behind a late peer); round digests cached
  WOOF_HEX_HALO_TABLE_CACHE=1     descriptor tables: least-recently-used eviction (8192) in place of clearing the
                                   whole 256-entry table cache, idle halo bindings kept 8 steps (was 2), and the
                                   tables uploaded from pinned memory on the caller's stream
  WOOF_HEX_PUBLISH_LEAN=1         the last step of a moving route downloads the host pools only when something
                                   reads them (an export, a checkpoint, a tracker frame)
  GPUWM_HEX_PUBLISH_FAST=1         a host-pool publication transposes on the card and streams through one reusable
                                   pinned buffer, in place of one pageable Fortran-order download per field
  GPUWM_HEX_RESTART_RELEASE=1      a same-host resume lets go of the global carrier and the restored words once every
                                   rank's share of them is projected, before the rank processes start

One more word (19 Nov 2026), ON since its two-rank proof (19 Nov 18:35Z: the 120 km globe on two ranks resumed from
its 3 h seal, from pickled and from raw shards, word on against off: every frame word and every owned word of the next seal
identical, 0 of 493,644,322 words; only halo columns of the next seal's physics pools hold the rank's own words in
place of the owner's):

  GPUWM_HEX_DIRECT_SHARD_RESTORE=1 a same-host resume from a checkpoint sealed as rank shards on the same ranks and the
                                   same partitions: each rank reads and restores its own shard; rank 0 no longer
                                   assembles the globe from every shard and projects it back (checkpoint_shards_v842)
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

LIMITER_BATCH = "GPUWM_HEX_LIMITER_BATCH"
HALO_PARALLEL_RECV = "GPUWM_HEX_HALO_PARALLEL_RECV"
HALO_TABLE_CACHE = "WOOF_HEX_HALO_TABLE_CACHE"
PUBLISH_LEAN = "WOOF_HEX_PUBLISH_LEAN"
PUBLISH_FAST = "GPUWM_HEX_PUBLISH_FAST"
RESTART_RELEASE = "GPUWM_HEX_RESTART_RELEASE"
DIRECT_SHARD_RESTORE = "GPUWM_HEX_DIRECT_SHARD_RESTORE"

WORDS = (LIMITER_BATCH, HALO_PARALLEL_RECV, HALO_TABLE_CACHE, PUBLISH_LEAN, PUBLISH_FAST, RESTART_RELEASE,
         DIRECT_SHARD_RESTORE)
#: Words that are OFF unless set (not yet proven identical on two ranks).
OPT_IN = ()

_OFF = ("0", "off", "false", "no")
#: GPUWM_HEX_LIMITER_BATCH when unset: 7 species a pass (13 tracers in 2 round-E exchanges), the audit's
#: measured best on 8 x 96 GB (14 crossed the 15 % release headroom and churned the pool: +21.8 s of physics).
#: Since 0.7.0 it is the cap: a door that prices the width narrows it, before the run, only where 7 does not fit
#: (:func:`choose_limiter_width`).
LIMITER_BATCH_DEFAULT = 7

#: WOOF_HEX_HALO_TABLE_CACHE: entries kept, and steps an idle halo binding is kept.
TABLE_CACHE_ENTRIES = 8192
IDLE_BINDING_STEPS = 8


def on(name: str, environ: Any = None) -> bool:
    raw = (os.environ if environ is None else environ).get(name)
    if raw is None or not str(raw).strip():
        return name not in OPT_IN
    return str(raw).strip().lower() not in _OFF


def limiter_batch(environ: Any = None) -> int:
    """Species a limiter pass carries on a multi-rank schedule: 1 (one round E a species) unless the word asks more."""
    raw = str((os.environ if environ is None else environ).get(LIMITER_BATCH, "")).strip().lower()
    if not raw:
        return LIMITER_BATCH_DEFAULT
    if raw in _OFF:
        return 1
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{LIMITER_BATCH} must be a whole number of species a pass, got {raw!r}") from None
    if value < 1:
        raise ValueError(f"{LIMITER_BATCH} must be at least 1, got {value}")
    return value


def schedule_species_per_pass(species: int, width: int | None = None) -> int:
    """The species a limiter pass carries on a multi-rank schedule (mpi_v842.round_sequence, samehost_forecast_v841).

    ``width``: the width the parent chose before the run (:func:`choose_limiter_width`) and handed to every rank, so
    every rank's round-E schedule is the same; None keeps the law below (a run no door priced: the MPI route, tests).

    The transport's own law first (cuda_transport_v841.limiter_species_per_pass with no exchanger and no shapes: one
    species, or WOOF_HEX_LIMITER_SPECIES_PER_PASS); then, only when that override is not set, GPUWM_HEX_LIMITER_BATCH
    widens it.  The ranks' exchangers declare ceil(species/width) round-E parts (fct_scale_parts) and the transport's
    passes follow them.  Every FCT kernel indexes tracer-major and never reads across tracers, so a pass of N species
    launches the same per-element work as N passes of one (the census-item-4 note in cuda_transport_v841).  The word
    lives here, not in cuda_transport_v841: that file is a regional translation unit whose bytes the minted regional
    classes pin (regional_admission.REGIONAL_KERNEL_SOURCES), and an edit there lapses every limited-area class.
    The memory cost is the wider pass's scratch, about one species' transport workspace for each species added; the
    compact memory rows were measured at one species a pass and do not include it.
    """
    from .cuda_transport_v841 import limiter_species_per_pass
    species = int(species)
    if width is not None:
        return max(1, min(int(width), species)) if species else 1
    width = limiter_species_per_pass(species) if species else 1
    if species and os.environ.get("WOOF_HEX_LIMITER_SPECIES_PER_PASS") is None:
        width = max(width, min(limiter_batch(), species))
    return width


def pass_width(species: int, width: int) -> int:
    """The species a pass really carries when ``species`` are split into ceil(species/width) round-E parts (the
    transport's own split, cuda_transport_v841.limiter_species_per_pass): never more than ``width``; 14 species at
    width 6 make 3 parts of at most 5."""
    species, width = int(species), max(1, int(width))
    if species <= 0:
        return 1
    parts = -(-species // min(width, species))
    return -(-species // parts)


def limiter_word(species: int | None = None) -> tuple[int | None, str | None]:
    """(width, words) when WOOF_HEX_LIMITER_SPECIES_PER_PASS or GPUWM_HEX_LIMITER_BATCH is set, else (None, None).

    The words keep the law they had: the first sets the transport's own width, the second widens it.  ``species``
    unknown (the MPAS-route door, which prices before the dycore names its scalars): the width the word asks."""
    per_pass = os.environ.get("WOOF_HEX_LIMITER_SPECIES_PER_PASS")
    batch = str(os.environ.get(LIMITER_BATCH, "")).strip()
    if per_pass is None and not batch:
        return None, None
    words = (f"WOOF_HEX_LIMITER_SPECIES_PER_PASS={per_pass}" if per_pass is not None
             else f"{LIMITER_BATCH}={batch}")
    if species:
        return schedule_species_per_pass(int(species)), words
    if per_pass is not None:
        value = int(per_pass)
        return (value if value > 0 else None), words
    return limiter_batch(), words


def choose_limiter_width(cards: Any, *, species: int | None = None, run_margin: float | None = None,
                         several_hosts: bool = False) -> dict[str, Any]:
    """The monotonic limiter's species a pass for a run on several cards, chosen once on the parent before the run.

    ``cards``: one entry per card, ``{"device", "free_bytes", "price"}``, where ``price(width)`` is the bytes the
    door asks that card to have free for its ranks with the limiter at ``width`` species a pass (the door's own
    price, its margin included), or None for a card whose price does not follow the width (co-tenant ranks, a suite
    no row prices).  ``workspace_bytes`` beside them, when known: one species' scratch on that card's largest rank
    (cuda_transport_v841.transport_workspace_bytes).

    THE LAW (the one card's law, cuda_transport_v841.limiter_species_per_pass: whole species' transport workspaces
    in the memory a card has left, at least one), with today's 7 (LIMITER_BATCH_DEFAULT) as its cap in place of the
    one card's 2 GiB: the widest width up to min(7, species) at which every card's door price fits its free bytes,
    i.e. width = min(7, species, floor((free / (1 + margin) - the rank's other needs) / one species' workspace)) on
    the tightest card.  Where 7 fits, 7: a default run keeps exactly today's schedule and bytes.  Where no width
    fits, 1 (the narrowest), and the door refuses at that price.  The width is one number for every rank: the ranks'
    exchangers declare ceil(species/width) round-E parts from it and must agree.

    WOOF_HEX_LIMITER_SPECIES_PER_PASS and GPUWM_HEX_LIMITER_BATCH still decide when set.  ``several_hosts``: each
    host admits only its own ranks, so a width chosen from one host's cards could differ between hosts; the width
    stays at today's law there.

    THE BREAKAGE IT PREVENTS (a rented 8-card machine, 26 Nov 2026): tempo_edmf at 15 km and 127 levels on eight 96 GB cards ran out
    of memory at step 2 with the fixed 7 species a pass and completed 3 h with 1 a pass set by hand."""

    cap = LIMITER_BATCH_DEFAULT if not species else max(1, min(LIMITER_BATCH_DEFAULT, int(species)))
    cards = list(cards)
    receipt: dict[str, Any] = {"species": species, "cap": cap,
                               "margin": None if run_margin is None else float(run_margin)}
    worded, words = limiter_word(species)
    if words is not None:
        width = worded if worded is not None else cap
        # Not handed: every rank reads the same word from the environment and keeps the law it had.
        receipt.update(species_per_pass=width, handed=None, chosen_by="word",
                       why=f"{words} is set: the word decides the width, as before")
        return receipt
    if several_hosts:
        width = schedule_species_per_pass(int(species)) if species else LIMITER_BATCH_DEFAULT
        receipt.update(species_per_pass=width, handed=None, chosen_by="several hosts",
                       why=("ranks on several hosts: each host admits its own ranks, so the width stays at today's "
                            f"{width} on every host"))
        return receipt
    priced = [card for card in cards if card["price"](cap) is not None]
    if not priced:
        receipt.update(species_per_pass=cap, handed=cap, chosen_by="default",
                       why=(f"{cap} species a pass, today's width: no card's door price follows the width (the MPAS "
                            "route's rank-ledger and co-tenant rows hold the limiter inside lines measured at one "
                            "width; WOOF-ArWen-route co-tenant ranks; a suite with no WOOF-ArWen ledger row)"))
        return receipt
    widths, rows = [], []
    for card in priced:
        free = int(card["free_bytes"])
        best = None
        for width in range(cap, 0, -1):
            effective = pass_width(species, width) if species else width
            if card["price"](effective) <= free:
                best = effective
                break
        rows.append({"device": card["device"], "free_bytes": free, "ask_at_cap": int(card["price"](cap)),
                     "ask_at_one": int(card["price"](1)), "fits": best,
                     **({"workspace_bytes": int(card["workspace_bytes"])} if card.get("workspace_bytes") else {})})
        widths.append(best)
    receipt["cards"] = rows
    tight = min(rows, key=lambda row: (row["fits"] is not None, row["fits"] or 0, row["free_bytes"]))
    if any(width is None for width in widths):
        receipt.update(species_per_pass=1, handed=1, chosen_by="no width fits",
                       why=(f"card {tight['device']} has {tight['free_bytes']:,} bytes free and its ranks ask "
                            f"{tight['ask_at_one']:,} even at 1 species a pass (the door's margin included): no "
                            "width fits, so the door refuses at that price"))
        return receipt
    width = min(widths)
    if width == cap:
        receipt.update(species_per_pass=cap, handed=cap, chosen_by="default",
                       why=(f"{cap} species a pass, today's width: it fits every card (tightest card {tight['device']}: "
                            f"asks {tight['ask_at_cap']:,} of {tight['free_bytes']:,} free bytes)"))
    else:
        receipt.update(species_per_pass=width, handed=width, chosen_by="memory",
                       why=(f"{width} species a pass, narrowed from {cap}: at {cap} card {tight['device']}'s ranks ask "
                            f"{tight['ask_at_cap']:,} bytes with the door's margin and it has {tight['free_bytes']:,} "
                            f"free; {width} is the widest that fits every card"))
    return receipt


def handed_width(admission: Any) -> int | None:
    """The width a door handed the ranks (``{"limiter": receipt}`` in an admission record), or None (today's law)."""
    limiter = (admission or {}).get("limiter") if isinstance(admission, dict) else None
    value = (limiter or {}).get("handed")
    return None if value is None else int(value)


def active(environ: Any = None) -> dict[str, str]:
    """The words that are on, for a receipt."""
    env = os.environ if environ is None else environ
    return {name: str(env.get(name)) for name in (*WORDS, *OPT_IN) if on(name, env)}


def pinned_upload_int64(xp: Any, host: np.ndarray, stream: Any = None) -> tuple[Any, Any]:
    """An int64 table copied to the card from pinned host memory on ``stream`` (the current one when None).

    Returns (device array, pinned block).  The caller keeps the pinned block referenced until the copy has run
    (as a binding owner retained with its round, or beside the cached table): the copy is queued, not finished.
    """
    flat = np.ascontiguousarray(host, dtype=np.int64)
    if not hasattr(getattr(xp, "cuda", None), "alloc_pinned_memory"):
        return xp.asarray(flat, dtype=xp.int64), None   # a host stand-in for the card (the transport tests)
    device = xp.empty(flat.shape, dtype=xp.int64)
    if not flat.nbytes:
        return device, None
    stream = xp.cuda.get_current_stream() if stream is None else stream
    pinned = xp.cuda.alloc_pinned_memory(int(flat.nbytes))
    staged = np.frombuffer(pinned, dtype=np.int64, count=flat.size).reshape(flat.shape)
    np.copyto(staged, flat)
    xp.cuda.runtime.memcpyAsync(device.data.ptr, pinned.ptr, int(flat.nbytes),
                                xp.cuda.runtime.memcpyHostToDevice, stream.ptr)
    return device, pinned
