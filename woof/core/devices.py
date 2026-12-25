"""``[devices]``: one forecast split across several cards.

THE SURFACE
-----------
::

    [devices]
    count = 2              # slabs (ranks) the domain is split into
    # grid = "1x2"         # GYxGX; default: the split with the shortest seams
    # ids = [0, 1]         # the card each rank runs on; default 0 .. count-1
    # transport = "auto"   # how halos cross between cards
    # domains = [1, 2]     # a nested tree: which grids are split; default all
    # hosts = "a:0-7,b:0-7" # EXPERIMENTAL: the ranks on several machines

``domains`` (a nested tree only) names the grids that run split, each with
the same ``count``/``grid``/``ids``; a grid left out runs resident on the
first card of ``ids``.  Absent, every grid of the tree is split.  The
parent's forcing reaches a split nest through the nest coupler's rolling
tables, windowed per slab. Forcing reads owned slab windows. Two-way
feedback updates the split parent's host store.

A run given only a ``count`` takes the fastest number of cards up to it that it
fits on, and prints the estimates it chose by (:func:`choose_cards`); ``ids``,
``grid``, ``shares``, ``domains`` or ``hosts`` name the split and it is run as named.

``count = 1`` (the default, and what an experiment that never mentions the
table carries) is the one-card run, unchanged: no builder, no wrapper, no
import of the rank machinery.  ``count > 1`` runs the domain as ``count``
permanently resident slabs, each on its own card, stepping at the same time
and swapping a wide halo once per model step (``tilestream.ranks``).

``ids`` may repeat a card.  ``count = 2, ids = [0, 0]`` puts both slabs on
card 0.  That buys no speed and is not meant to: it is the configuration the
bit-exactness proof runs on a one-card machine, because it exercises every
line of the split (the plan, the per-slab build, the seam exchange, the
shared clock, the joined output) except the physical link between two cards.

``transport``
    ``"auto"``   peer-to-peer copies between two cards when the driver says
                 both directions can reach each other
                 (``cudaDeviceCanAccessPeer``), CUDA's own host staging of
                 the same peer copy otherwise.  Decided at run time, per
                 ordered pair of cards, and written in the receipt.
    ``"peer"``   the peer copy, and the run is refused when some pair cannot
                 reach each other directly (a benchmark that must measure the
                 direct path).
    ``"staged"`` the peer-copy call with peer access left off, so CUDA stages
                 it through host memory (the GeForce path, measured faster
                 than hand-rolled staging on 2x RTX 4090).
    ``"host"``   explicit pinned-host staging, device to host then host to
                 device, in two copies.
    Two slabs on the SAME card always use a plain device-to-device copy.

``hosts`` (EXPERIMENTAL, off unless given)
    ``"hostA:0-7,hostB:0-7"``: the ranks run on several machines, one
    process per host, ranks dealt to hosts in rank order and to each host's
    listed cards in order (``count`` must equal the cards listed; ``ids``
    is not given).  The first host is the one the command runs on; the
    others are started over ``ssh`` with the same command (``local<N>``
    names a virtual host on the same machine).  Halos between hosts move
    over NCCL; every host holds the same host store.  One domain only (no
    nested tree), no fire or chemistry, threads step mode.  See
    :mod:`woof.core.multihost`.

WHAT IT CONTRIBUTES TO THE RESTART IDENTITY: NOTHING
----------------------------------------------------
Same law as ``[tiles]`` (:func:`woof.core.streaming.identity_payload_entry`):
the split is an execution choice outside the checkpoint identity. The
experimental live birth route currently refuses to rebuild an already-born
split nest from a checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


#: The keys a ``[devices]`` table may carry.
DEVICE_KEYS = frozenset({"count", "grid", "ids", "transport", "domains", "shares",
                         "hosts"})

#: The transports ``transport`` may name; see the module docstring.
DEVICE_TRANSPORTS = ("auto", "peer", "staged", "host")


def parse_grid(value) -> tuple[int, int] | None:
    """``"GYxGX"`` (or a two-item list) as ``(gy, gx)``; ``None`` passes."""
    if value is None:
        return None
    if isinstance(value, str):
        parts = value.lower().replace(" ", "").split("x")
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        raise ValueError(
            f"[devices] grid = {value!r} must be a string 'GYxGX' such as "
            "'1x2' (two slabs side by side in x) or '2x1' (stacked in y)")
    if len(parts) != 2:
        raise ValueError(
            f"[devices] grid = {value!r} must name exactly two extents, "
            "'GYxGX'")
    if any(isinstance(part, bool) or isinstance(part, float) for part in parts):
        raise ValueError(f"[devices] grid = {value!r} must contain whole extents; "
                         "truncation would choose a different split")
    try:
        gy, gx = int(parts[0]), int(parts[1])
    except (TypeError, ValueError):
        raise ValueError(
            f"[devices] grid = {value!r} is not two whole numbers") from None
    if gy < 1 or gx < 1:
        raise ValueError(f"[devices] grid = {value!r} must be positive")
    return gy, gx


@dataclass(frozen=True)
class DeviceOptions:
    """One validated ``[devices]`` table."""

    count: int = 1
    grid: tuple[int, int] | None = None
    ids: tuple[int, ...] | None = None
    transport: str = "auto"
    domains: tuple[int, ...] | None = None
    #: EXPERIMENTAL, opt-in: relative widths of the slabs along the one split
    #: axis, in rank order (``[2, 3]`` gives the first card two fifths of the
    #: columns).  Absent, the axis is cut as evenly as the division allows,
    #: except in a tree whose even cut does not fit beside the resident grids
    #: on the first card: that split is cut by the memory left on each card
    #: (:func:`fit_split_cut`).
    shares: tuple[float, ...] | None = None
    #: EXPERIMENTAL, opt-in: ``((host, (card, ...)), ...)``, the ranks on
    #: several machines (woof.core.multihost).  Absent: one machine.
    hosts: tuple | None = None

    def __post_init__(self) -> None:
        if isinstance(self.count, bool) or not isinstance(self.count, int):
            raise ValueError(
                f"[devices] count = {self.count!r} must be a whole number")
        if self.count < 1:
            raise ValueError(
                f"[devices] count = {self.count} must be at least 1")
        grid = parse_grid(self.grid)
        object.__setattr__(self, "grid", grid)
        if self.ids is not None:
            if (not isinstance(self.ids, (list, tuple))
                    or any(isinstance(v, bool) or not isinstance(v, int)
                           for v in self.ids)):
                raise ValueError("[devices] ids must be whole card numbers; "
                                 "fractional ids would select the wrong card")
            ids = tuple(self.ids)
            if any(v < 0 for v in ids):
                raise ValueError(
                    f"[devices] ids = {list(ids)} names a negative card")
            object.__setattr__(self, "ids", ids)
        if self.transport not in DEVICE_TRANSPORTS:
            raise ValueError(
                f"[devices] transport = {self.transport!r} is not one of "
                f"{list(DEVICE_TRANSPORTS)}")
        if self.domains is not None:
            if (not isinstance(self.domains, (list, tuple)) or not self.domains
                    or any(isinstance(v, bool) or not isinstance(v, int) or v < 1
                           for v in self.domains)):
                raise ValueError(
                    f"[devices] domains = {self.domains!r} must be a non-empty "
                    "list of grid ids; anything else would split a grid the "
                    "list does not name")
            if len(set(self.domains)) != len(self.domains):
                raise ValueError(f"[devices] domains = {list(self.domains)} "
                                 "names a grid twice")
            object.__setattr__(self, "domains", tuple(int(v) for v in self.domains))
        if self.shares is not None:
            if (not isinstance(self.shares, (list, tuple)) or len(self.shares) < 2
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not (float(v) > 0.0) or float(v) == float("inf")
                           for v in self.shares)):
                raise ValueError(
                    f"[devices] shares = {self.shares!r} must list one positive "
                    "finite width per slab along the split axis")
            object.__setattr__(self, "shares", tuple(float(v) for v in self.shares))
        if self.hosts is not None:
            from woof.core.multihost import parse_hosts
            if (isinstance(self.hosts, tuple) and self.hosts
                    and all(isinstance(h, tuple) and len(h) == 2 for h in self.hosts)):
                parsed = tuple((str(n), tuple(int(c) for c in cards)) for n, cards in self.hosts)
            else:
                parsed = tuple((h.name, h.cards) for h in parse_hosts(self.hosts))
            if len(parsed) < 2:
                raise ValueError(
                    f"[devices] hosts = {self.hosts!r} names one host; ranks on one "
                    "machine are ids, not hosts")
            total = sum(len(cards) for _name, cards in parsed)
            if self.count != total:
                raise ValueError(
                    f"[devices] hosts lists {total} cards but count = {self.count}; "
                    "one rank per listed card")
            if self.ids is not None:
                raise ValueError("[devices] hosts names each host's cards; leave ids out")
            if self.domains is not None:
                raise ValueError("[devices] hosts runs one domain; a split tree on "
                                 "several hosts is not built")
            object.__setattr__(self, "hosts", parsed)
        if self.count == 1:
            # A SURFACE THAT IS OFF MUST BE EMPTY, the [tiles] and
            # [relocation] discipline.  The breakage it prevents: a table
            # inherited with grid/ids/transport set and count flipped to 1
            # somewhere else would read as a split that is not running.
            stray = [k for k in ("grid", "ids", "domains", "shares")
                     if getattr(self, k) is not None]
            if self.transport != "auto":
                stray.append("transport")
            if stray:
                raise ValueError(
                    f"[devices] sets {', '.join(stray)} while count = 1.  "
                    "A one-card run has no split to describe; set count "
                    "above 1 or delete the key(s).")
            return
        if grid is not None and grid[0] * grid[1] != self.count:
            raise ValueError(
                f"[devices] grid = '{grid[0]}x{grid[1]}' makes "
                f"{grid[0] * grid[1]} slabs but count = {self.count}")
        if self.shares is not None and len(self.shares) != self.count:
            raise ValueError(
                f"[devices] shares = {list(self.shares)} gives {len(self.shares)} "
                f"width(s) for count = {self.count} slabs; shares cut one axis, "
                "so give one width per slab")
        if self.shares is not None and grid is not None and min(grid) > 1:
            raise ValueError(
                f"[devices] shares cut one axis; grid = '{grid[0]}x{grid[1]}' "
                "splits both")
        if self.ids is not None and len(self.ids) != self.count:
            raise ValueError(
                f"[devices] ids = {list(self.ids)} names {len(self.ids)} "
                f"card(s) for count = {self.count} slabs; give one card per "
                "slab (a card may repeat)")

    @property
    def enabled(self) -> bool:
        """``count > 1``.  A one-card run is not a split."""
        return self.count > 1

    def device_ids(self) -> tuple[int, ...]:
        """The card each rank runs on, rank order (row-major over the grid).

        With ``hosts``, each card number is on that rank's own host."""
        if self.hosts is not None:
            return tuple(card for _name, cards in self.hosts for card in cards)
        return self.ids if self.ids is not None else tuple(range(self.count))

    def host_of_rank(self) -> tuple[int, ...]:
        """The host each rank runs on (all 0 without ``hosts``)."""
        if self.hosts is None:
            return (0,) * len(self.device_ids())
        return tuple(index for index, (_name, cards) in enumerate(self.hosts)
                     for _card in cards)

    def local_ranks(self) -> tuple[int, ...]:
        """The ranks of the host this process runs on."""
        if self.hosts is None:
            return tuple(range(len(self.device_ids())))
        from woof.core.multihost import host_index
        here = host_index()
        return tuple(rank for rank, host in enumerate(self.host_of_rank()) if host == here)

    def local_device_ids(self) -> tuple[int, ...]:
        """The cards of this host's ranks, rank order."""
        ids = self.device_ids()
        return tuple(ids[rank] for rank in self.local_ranks())

    def split_grid_ids(self, grid_ids) -> tuple[int, ...]:
        """Which of a tree's ``grid_ids`` run split, in the tree's order.

        Every grid when ``domains`` is absent; a ``domains`` entry the tree
        does not have is refused, because a typo would otherwise run that
        grid resident with nothing said.
        """
        grid_ids = tuple(int(g) for g in grid_ids)
        if not self.enabled:
            return ()
        if self.domains is None:
            return grid_ids
        unknown = sorted(set(self.domains) - set(grid_ids))
        if unknown:
            raise ValueError(
                f"[devices] domains = {list(self.domains)} names grid(s) "
                f"{unknown} this experiment does not have (grids "
                f"{list(grid_ids)}); refused rather than running them resident")
        return tuple(g for g in grid_ids if g in self.domains)

    def resolved_grid(self, nx: int, ny: int) -> tuple[int, int]:
        """``(gy, gx)`` for an ``nx x ny`` domain.

        The configured grid when there is one.  Otherwise the factor pair of
        ``count`` whose seams are shortest in total, ``(gx - 1) * ny +
        (gy - 1) * nx`` mass columns, which is the halo traffic and the halo
        recompute both; a tie goes to the one-dimensional split, which has one
        exchange phase instead of two.  On HRRR's 1799 x 1059 grid two slabs
        split x (a 1059-row seam, not a 1799-column one).
        """
        if self.grid is not None:
            return self.grid
        best = None
        for gy in range(1, self.count + 1):
            if self.count % gy:
                continue
            gx = self.count // gy
            if self.shares is not None and min(gx, gy) > 1:
                continue
            seam = (gx - 1) * int(ny) + (gy - 1) * int(nx)
            phases = int(gx > 1) + int(gy > 1)
            key = (seam, phases)
            if best is None or key < best[0]:
                best = (key, (gy, gx))
        return best[1]

    @classmethod
    def from_mapping(cls, table: Any, *, source: str = "<config>"
                     ) -> "DeviceOptions":
        """Validate one ``[devices]`` table.  ``None`` gives :data:`DEVICES_OFF`."""
        if table is None:
            return DEVICES_OFF
        if not isinstance(table, dict):
            raise ValueError(
                f"[devices] of {source} must be a table, got {table!r}")
        unknown = sorted(set(table) - DEVICE_KEYS)
        if unknown:
            raise ValueError(
                f"unknown key(s) {unknown} in [devices] of {source}; known "
                f"keys: {sorted(DEVICE_KEYS)}")
        return cls(**table)

    def to_mapping(self) -> dict[str, object]:
        """The TOML form: only what is set, ``grid`` as ``"GYxGX"``."""
        out: dict[str, object] = {"count": int(self.count)}
        if self.grid is not None:
            out["grid"] = f"{self.grid[0]}x{self.grid[1]}"
        if self.ids is not None:
            out["ids"] = list(self.ids)
        if self.transport != "auto":
            out["transport"] = self.transport
        if self.domains is not None:
            out["domains"] = list(self.domains)
        if self.shares is not None:
            out["shares"] = list(self.shares)
        if self.hosts is not None:
            out["hosts"] = self.hosts_text()
        return out

    def hosts_text(self) -> str | None:
        if self.hosts is None:
            return None
        return ",".join(f"{name}:{'+'.join(str(c) for c in cards)}"
                        for name, cards in self.hosts)

    def to_json(self) -> dict[str, object]:
        """The receipt form."""
        out = {"count": int(self.count),
               "grid": None if self.grid is None
               else f"{self.grid[0]}x{self.grid[1]}",
               "ids": list(self.device_ids()),
               "transport": self.transport}
        if self.domains is not None:
            out["domains"] = list(self.domains)
        if self.shares is not None:
            out["shares"] = list(self.shares)
        if self.hosts is not None:
            out["hosts"] = self.hosts_text()
            out["experimental"] = "hosts"
        return out


#: The one-card contract, as one shared object.  An experiment that never
#: mentions ``[devices]`` carries THIS.
DEVICES_OFF = DeviceOptions()


def fit_split_cut(options: "DeviceOptions", *, need_bytes, free_bytes, grid,
                  start=None, price=None) -> "DeviceOptions":
    """The cut a split nest takes when ``[devices]`` names no ``shares``.

    The one cut function: ``woof check``, the ``woof go`` gate and a tree
    run's own admission reach it through
    :func:`woof.core.devices_memory.fit_tree_cut`, and the birth through
    :func:`woof.ingest.ranked_spawn.fit_birth_cut`.

    ``need_bytes`` and ``free_bytes`` are ``{card: bytes}``: what the split
    needs on each card at the cut ``start`` (shares an earlier call returned;
    ``None``, the even cut) and what each card has left for it after the
    resident parent domains.  ``grid`` is the ``(gy, gx)`` the split resolves
    to.  ``price(options)`` gives ``need_bytes`` at another cut and raises
    :class:`DevicesRefused` for a slab narrower than its halo.

    The cut in hand is kept, byte for byte, whenever it fits every card, when
    ``options`` carries ``shares`` (the user's), for a two-dimensional split
    (``shares`` cut one axis) and for a multi-host split.  Otherwise each
    rank's share of the one split axis is weighted by the memory left on its
    card (a card carrying several ranks divides it among them), in hundredths.
    A slab also has a cost that does not shrink with its width (halo, context,
    kernel backing), so beside parents that fill most of a card the weighted
    cut can still be over there while another card has room: the two prices in
    hand then give each card's fixed and per-column cost, and the cut that
    leaves every card the same fraction over is taken if its own price fits.

    BREAKAGE PREVENTED: the resident parents of a split nest live on the first
    card, so the even cut asked that card for the parents plus an equal slab.
    ``woof run`` of the 200 m Kentucky tree (d01-d03 resident, d04 1505 x
    1135 x 118 split on two 96 GB cards, 3.0.17, 18 Dec 2026) ran 12Z-16Z and
    was refused at the d04 birth: "d04 spawn on card 0 needs 80.24 GiB and
    only 76.55 GiB is free" (fast numerics; strict 79.09 / 78.48) while card 1
    had about 94 GiB free.
    """
    if options.shares is not None or options.count < 2 or options.hosts is not None:
        return options
    if min(int(grid[0]), int(grid[1])) > 1:
        return options

    def fits(need):
        return all(int(free_bytes[card]) >= int(size) for card, size in need.items())

    from dataclasses import replace as _replace
    ids = tuple(options.device_ids())

    def cut(left):
        """Shares in hundredths from what each card can take, split among its ranks."""
        each = [max(0.0, float(left[card])) / ids.count(card) for card in ids]
        total = sum(each)
        if total <= 0:
            return None
        return tuple(float(max(1, int(round(100.0 * value / total)))) for value in each)

    held = options if start is None else _replace(options, shares=tuple(start))
    if fits(need_bytes):
        return held
    weighted = cut(free_bytes)
    if weighted is None or (len(set(weighted)) == 1 and start is None):
        return held
    fitted = _replace(options, shares=weighted)
    if price is None:
        return fitted
    try:
        need = price(fitted)
        if fits(need):
            return fitted
        before = start or (1.0,) * len(ids)
        share = {card: [sum(w for w, at in zip(shares, ids) if at == card) / sum(shares)
                        for shares in (before, weighted)] for card in need}
        room = {}
        for card, (was, now) in share.items():
            if was == now:
                return fitted
            each = (int(need_bytes[card]) - int(need[card])) / (was - now)
            if each <= 0:
                return fitted
            room[card] = (int(free_bytes[card]) - (int(need[card]) - each * now)) / each
        solved = cut(room)
        if solved is not None and solved != weighted:
            solved = _replace(options, shares=solved)
            if fits(price(solved)):
                return solved
    except DevicesRefused:
        # A card with next to nothing left asks for a slab narrower than its
        # halo: no cut helps, and the caller refuses the one in hand by its
        # own figures.
        return held
    return fitted


def identity_payload_entry(options: "DeviceOptions | None") -> dict:
    """What ``[devices]`` contributes to the restart identity: NOTHING.

    See the module docstring for the restriction on resuming a split nest
    after its experimental live birth.
    """
    return {}


__all__ = ["DEVICE_KEYS", "DEVICE_TRANSPORTS", "DEVICES_OFF", "DeviceOptions",
           "identity_payload_entry", "parse_grid"]


class DevicesRefused(ValueError):
    """An execution request that this route cannot safely honor."""


def whole_domain_physics(cfg) -> str | None:
    """Physics whose answer is a mean, a count or a clock of the whole domain.

    A slab or a tile would take it over its own window and give every window
    another answer than the one-card run's.
    """
    from woof.config import SASE_PBL_SCHEME
    if int(getattr(cfg, "bl_pbl_physics", 0) or 0) == SASE_PBL_SCHEME:
        return (f"sets bl_pbl_physics = {SASE_PBL_SCHEME} (SASE), whose closure "
                "constants and boundary-layer depth are means over the whole domain")
    option = int(getattr(cfg, "lightning_option", 0) or 0)
    if option in (1, 2):
        return (f"sets lightning_option = {option}, whose flash rate counts the "
                "storm cells and takes the strongest updraft of the whole domain")
    if option:
        return (f"sets lightning_option = {option}, whose activation clock no "
                "part of a cut domain carries")
    if int(getattr(cfg, "sf_surface_physics", 0) or 0) == 8:
        return ("sets sf_surface_physics = 8 (SSiB), whose fatal-error word is one "
                "for the whole domain and is read from it, not from a part")
    from woof.core.physics_inventory import CUMULUS_STATE_LAYOUTS, cumulus_state_layout
    if (int(getattr(cfg, "cu_physics", 0) or 0) in CUMULUS_STATE_LAYOUTS
            and "g3_diag_clock" in cumulus_state_layout(cfg)):
        return (f"sets cu_physics = {int(cfg.cu_physics)} with convective averages "
                "(cu_diag or cu_rad_feedback), whose averaging clock is one for the "
                "whole domain and would tick once for every part")
    return None


def validate_ranked_physics(cfg):
    """Refuse physics whose full-domain state the rank factory cannot build."""
    grid = int(getattr(cfg, "grid_id", 0))
    chem_sets = getattr(cfg, "chem_sets", "")
    # Only profiles with a tested domain ledger owner can run on ranks.
    from tilestream.sfire_smoke import ranked_accepts
    fire_smoke_only = bool(chem_sets) and ranked_accepts(cfg)
    if chem_sets and not fire_smoke_only:
        raise DevicesRefused(
            f"[devices] grid_id = {grid} enables chem_sets: chemistry carries "
            "per-domain (species,) ledger vectors and reduces mass over the "
            "complete domain. These chemistry profiles have no qualified rank ledger "
            "owner, so halo copies would duplicate mass accounting and the "
            "gather would slice those vectors as grid fields. Run this grid "
            "resident by leaving it out of [devices] domains.")
    # slope_rad = 1 runs: each slab's halo is as wide as the shadow scan
    # reaches (woof.core.streaming.ranked_halo), and its held radiation-time
    # fields live in the slab driver's fields, which a split checkpoint
    # gathers like every other field.
    # pbl3d_opt runs split: its terms reach one column either way, QKE and the
    # wind are seam carriers (tilestream.seam_carriers), and the halo is many
    # columns wide, so a slab's own columns see what the whole domain's do.
    for key, reads in (
            ("cloud_shadow_3d", "the ray to the sun crosses up to a hundred "
             "kilometres of neighbouring columns at a low sun"),):
        if int(getattr(cfg, key, 0) or 0) == 1:
            raise DevicesRefused(
                f"[devices] grid_id = {grid} sets {key} = 1: {reads}, and a "
                "slab holds only its own columns and a narrow halo. Run this "
                "grid resident (leave it out of [devices] domains), or set "
                f"{key} = 0.")
    reason = whole_domain_physics(cfg)
    if reason:
        raise DevicesRefused(
            f"[devices] grid_id = {grid} {reason}, and a slab holds only its own "
            "columns and a narrow halo. Run this grid resident (leave it out of "
            "[devices] domains).")
    # sf_surface_mosaic = 1 is accepted: the rank factory
    # (woof.core.streaming.prepared_tile_state_factory) builds each slab's
    # land-use tiles with the initialization door's builder, and the slab
    # gather fills them from the domain's store.


_SAID_ONCE: set[str] = set()


def _say_once(line: str) -> None:
    """One line on stderr, however many doors resolve the same tables."""
    import sys
    if line not in _SAID_ONCE:
        _SAID_ONCE.add(line)
        print(line, file=sys.stderr, flush=True)


def tiles_beside_split(options, tiles, domains=(), *, log=_say_once):
    """``(tiles, domains)`` as a run split over several cards uses them.

    ``[tiles] mode = "auto"`` streams a domain only when its card cannot hold
    it, and a split run's cards hold one part each: the memory check prices
    every part against its own card and refuses, with the figures, the one
    that does not fit.  So under a split, auto is off and one line says so.
    The pair used to be refused at load, which stopped every launch that
    named both, although streaming was only ever a fallback there.
    ``mode = "on"`` asks for streaming whatever fits, and stays as written
    for :func:`validate_device_road` to refuse.
    """
    if not options.enabled:
        return tiles, domains
    from dataclasses import replace

    from woof.core.streaming import OFF

    def off(table):
        return replace(OFF, radiation_context=table.radiation_context,
                       follower_context=table.follower_context)

    dropped = False
    if tiles is not None and tiles.mode == "auto":
        tiles, dropped = off(tiles), True
    settled = []
    for dc in domains:
        table = getattr(dc, "tiles", None)
        if table is not None and table.mode == "auto":
            dc, dropped = replace(dc, tiles=off(table)), True
        settled.append(dc)
    if dropped:
        log(f"[tiles] auto beside [devices] count = {options.count}: each card "
            "holds its own part of the domain, so nothing streams")
    return tiles, tuple(settled) if domains else domains


def validate_device_road(options, tiles=None, domains=()):
    if not options.enabled:
        return
    from woof.core.storm_scale_fast import refuse_if_split_or_streamed
    refuse_if_split_or_streamed(road="[devices]")
    if (getattr(tiles, "mode", "off") == "on"
            or any(getattr(getattr(dc, "tiles", None), "mode", "off") == "on"
                   for dc in domains)):
        raise DevicesRefused(
            f"[devices] count = {options.count} beside [tiles] mode = \"on\": a "
            "domain streams on one card or is held whole by several. Set "
            "mode = \"auto\" (or --tiles auto) to split it and stream nothing, "
            "or count = 1 to stream it.")
    if domains:
        try:
            split = options.split_grid_ids(dc.grid_id for dc in domains)
        except ValueError as error:
            raise DevicesRefused(str(error)) from error
        if not split:
            raise DevicesRefused(
                f"[devices] domains = {list(options.domains)} splits no grid of "
                "this experiment while count > 1 says the run is split")
        for dc in domains:
            if int(dc.grid_id) in split:
                validate_ranked_physics(getattr(dc, "run", dc))


def validate_tree_devices(exp):
    """The grids a split TREE runs split, after its by-name refusals.

    Wired and proven (byte-identical to the unsplit tree on a two-domain
    template, one card split in slabs): a split parent forcing a split or
    resident nest each parent step, two-way feedback into a split parent, a
    split nest that moves or follows (its slabs are cut again at the new
    placement, :class:`woof.core.streamed_relocation.RankedChildReconstruction`)
    and a split grid that starts later from its own analysis (its slabs are
    cut again from the store restored at its start).  Refused here, before
    anything restores, for the breakage it would otherwise produce:

    * a split parent with a resident nest: the nest coupler serves a resident
      nest from its parent's resident device arrays, and a split parent has
      none (its arrays are host store arrays).  MEASURED on the SF tree with
      domains = [1]: the first FORCE stopped on a numpy array handed to a
      kernel.  Split the nest too, or leave the parent whole.
    """
    options = getattr(exp, "devices", DEVICES_OFF)
    if not options.enabled:
        return ()
    from woof.core.storm_scale_fast import refuse_if_split_or_streamed
    refuse_if_split_or_streamed(road="[devices]")
    domains = tuple(exp.domains)
    split = options.split_grid_ids(dc.grid_id for dc in domains)
    for dc in domains:
        if int(dc.grid_id) in split:
            validate_ranked_physics(dc.run)
    if len(domains) < 2:
        return split
    spawned = {int(dc.grid_id): dc for dc in domains
               if int(dc.grid_id) in split and getattr(dc, "spawn", None) is not None}
    for gid, dc in spawned.items():
        prefix = f"[devices] experimental spawn for d{gid:02d}"
        parent = next(candidate for candidate in domains
                      if int(candidate.grid_id) == int(dc.parent_id))
        if options.domains is None or gid not in options.domains:
            raise DevicesRefused(
                f"{prefix} requires explicit selection in [devices] domains")
        if dc.spawn.trigger != "time" or getattr(dc, "retire", None) is not None:
            raise DevicesRefused(f"{prefix} supports a single time-triggered birth")
        if dc.parent_id in split or getattr(parent, "spawn", None) is not None:
            raise DevicesRefused(
                f"{prefix} needs an established resident parent d{dc.parent_id:02d} "
                "to supply live donors")
        if any(candidate.parent_id == gid for candidate in domains):
            raise DevicesRefused(f"{prefix} requires a leaf nest")
        if int(exp.feedback) != 0:
            raise DevicesRefused(f"{prefix} requires one-way nesting (feedback = 0)")
        cfg = dc.run
        if cfg.mp_physics != parent.run.mp_physics:
            raise DevicesRefused(f"{prefix} needs the parent's microphysics scheme "
                                 "for live donor reconstruction on every card")
        if cfg.ifire or cfg.chem_sets:
            raise DevicesRefused(f"{prefix} cannot initialize fire or chemistry owners")
        from woof.core.streaming import _periodic_axes
        if any(_periodic_axes(cfg)):
            raise DevicesRefused(f"{prefix} requires nonperiodic slab windows")
    resident_under_split = [int(dc.grid_id) for dc in domains
                            if int(dc.parent_id) in split
                            and int(dc.grid_id) not in split]
    if resident_under_split:
        raise DevicesRefused(
            f"[devices] splits the parent of resident grid(s) {resident_under_split}: "
            "the nest coupler serves a resident nest from its parent's resident "
            "device arrays, and a split parent has only host store arrays, so the "
            "first FORCE would stop; split the nest too (add it to domains) or "
            "leave the parent whole")
    return split


#: Milliseconds of one step from timed runs on RTX PRO 6000 cards at 49 levels: what a step costs whatever its size,
#: on one card and split over two, what each card after the second adds, and per thousand columns a card steps.  Single
#: domains of 300 x 300 cells on one, two and four cards and of 1000 x 900 on one and two, and 3-1 km nests of 252 x
#: 202 with 378 x 300 and 500 x 450 with 900 x 840 on one and two (docs/arwen-plus.md).  The fixed part is the host
#: issuing the step and the exchange, so a slower card gains more from a split than this says.
_STEP_MS_ONE_CARD, _STEP_MS_SPLIT, _STEP_MS_PER_CARD, _STEP_MS_PER_1000_COLUMNS = 12.0, 30.0, 9.5, 0.50
#: What forcing one split nest adds to each step of its parent.
_NEST_FORCE_MS_SPLIT = 40.0


def step_estimates(exp, count=None):
    """``{cards: milliseconds}``: one step of the outer grid on 1 to ``count`` cards, every grid split.

    Each grid counts by its columns per card and by its steps in one step of the outer grid (the product of the time
    step ratios).
    """
    count = int(getattr(exp, "devices", DEVICES_OFF).count if count is None else count)
    out = {}
    for cards in range(1, count + 1):
        fixed = _STEP_MS_ONE_CARD if cards == 1 else _STEP_MS_SPLIT + _STEP_MS_PER_CARD * (cards - 2)
        steps, total = {}, 0.0
        for dc in exp.domains:
            parent = int(getattr(dc, "parent_id", 0) or 0)
            steps[int(dc.grid_id)] = n = (1 if parent not in steps else
                                          steps[parent] * int(getattr(dc, "parent_time_step_ratio", 1) or 1))
            columns = _STEP_MS_PER_1000_COLUMNS * int(dc.run.nx) * int(dc.run.ny) * int(dc.run.nz) / 49e3
            total += n * (fixed + columns / cards)
            if cards > 1 and parent in steps:
                total += steps[parent] * _NEST_FORCE_MS_SPLIT
        out[cards] = total
    return out


def choose_cards(exp, *, fits=None, log=print):
    """The experiment with the cards it runs on: as given, or on fewer when that is faster and the choice is the run's.

    The host's share of a split step and the exchange grow with the cards and not with the grid, so a small grid is
    slower on many cards than on few.  ``count`` alone leaves the choice to the run: the fastest number of cards up
    to it (:func:`step_estimates`), passing over the ones the run does not fit on.  Naming ``ids``, ``grid``,
    ``shares`` or ``domains`` does not, and then one line says when fewer cards would be faster.
    ``fits(experiment)`` (:func:`fits_cards`) is asked only about fewer cards than given.
    """
    from dataclasses import replace
    options = getattr(exp, "devices", DEVICES_OFF)
    count = int(options.count)
    if not options.enabled or options.hosts is not None or len(set(options.device_ids())) < count:
        return exp                                # one card, several machines, or slabs that share a card as a proof
    if fits is None:
        import cupy as cp
        validate_device_count(options, cp.cuda.runtime.getDeviceCount())
        fits = fits_cards
    times, small, chosen = step_estimates(exp, count), [], exp
    for cards in sorted(times, key=lambda n: (times[n], n)):
        if cards == count:
            break
        fewer = replace(exp, devices=DEVICES_OFF if cards == 1 else DeviceOptions(
            count=cards, ids=None if options.ids is None else tuple(options.ids[:cards]), transport=options.transport))
        if fits(fewer):
            chosen = fewer
            break
        small.append(cards)
    given, taken = f"all {count} cards" if count > 2 else "both cards", int(chosen.devices.count)
    per = "a step" if len(exp.domains) == 1 else "a step of the outer grid"
    estimates = (f"about {', '.join(f'{times[n]:.0f}' for n in range(1, count))} and {times[count]:.0f} ms {per} on "
                 f"{', '.join(str(n) for n in range(1, count))} and {count} cards")
    if small:
        estimates += f" (it does not fit on {' or '.join(str(n) for n in sorted(small))})"
    some = "one card" if taken == 1 else f"{taken} cards"
    if any(value is not None for value in (options.ids, options.grid, options.shares, options.domains)):
        if taken < count:
            log(f"[devices] this run is small enough that {some} would be faster: {estimates}. It runs on {given}, as "
                "[devices] names them.")
        return exp
    if taken == count:
        log(f"[devices] this run takes {given}, the fastest at its size: {estimates}.")
        return exp
    log(f"[devices] this run goes on {some}, which is faster at its size: {estimates}. Name the cards ([devices] "
        f"ids = {list(options.device_ids())}) to use {given}.")
    return chosen


def fits_cards(exp, *, room=0.9):
    """Whether every card of the experiment's split, or the first card without one, has ``room`` for its share."""
    import cupy as cp
    from woof.core.preflight import estimate_experiment
    cards = exp.devices.device_ids() if exp.devices.enabled else (0,)
    budgets = {}
    for card in cards:
        with cp.cuda.Device(card):
            budgets[card] = int(room * int(cp.cuda.runtime.memGetInfo()[0]))
    if not exp.devices.enabled:
        return int(estimate_experiment(exp).peak_envelope_bytes) <= budgets[0]
    from woof.core.devices_memory import estimate_devices, estimate_devices_tree, fit_tree_cut
    try:
        if len(exp.domains) > 1:
            _, price = fit_tree_cut(exp, estimate_devices_tree(exp), budgets)
        else:
            price = estimate_devices(exp, budgets=budgets)
    except DevicesRefused:                        # slabs too narrow, or a split this run does not take
        return False
    return all(row["total_bytes"] <= budgets[row["card"]] for row in price["cards"])


def describe_split(exp, options=None, *, halo=None):
    """One sentence for what a split does: the doors and the check print it.

    A single domain reads as it always has (count, cards, grid, transport).
    A tree names each grid that runs split with its own slab grid, after
    the tree's by-name refusals (:func:`validate_tree_devices`), and says
    which grids stay resident on the first card.
    """
    options = getattr(exp, "devices", DEVICES_OFF) if options is None else options
    head = f"[devices] {options.count} slabs on cards {list(options.device_ids())}"
    domains = tuple(exp.domains)
    if len(domains) == 1:
        gy, gx = options.resolved_grid(exp.root.run.nx, exp.root.run.ny)
        tail = "" if halo is None else f", halo {halo}"
        return f"{head}, grid {gy}x{gx}{tail}, transport {options.transport}"
    from dataclasses import replace
    split = validate_tree_devices(replace(exp, devices=options))
    parts = []
    for dc in domains:
        gid = int(dc.grid_id)
        if gid in split:
            gy, gx = options.resolved_grid(dc.run.nx, dc.run.ny)
            width = (f", halo {halo[gid]}" if isinstance(halo, dict) and gid in halo
                     else "")
            parts.append(f"d{gid:02d} split {gy}x{gx}{width}")
        else:
            parts.append(f"d{gid:02d} resident on card {options.device_ids()[0]}")
    return f"{head}, transport {options.transport}; " + ", ".join(parts)


def refuse_unrouted_devices(exp, route):
    options = getattr(exp, "devices", DEVICES_OFF)
    if options.enabled:
        raise DevicesRefused(
            f"{route} does not read [devices] count = {options.count}: a nested "
            "tree or this route is not wired into the ranked road. Refused to "
            "prevent a silent one-card run dying at the allocation the split "
            "exists to avoid")


def validate_device_count(options, visible_count):
    # On several hosts each host checks the cards of its own ranks.
    ids = (options.local_device_ids() if getattr(options, "hosts", None)
           else options.device_ids())
    if options.enabled and any(dev >= visible_count for dev in ids):
        raise DevicesRefused(
            f"[devices] ids = {list(ids)} but visible card count = {visible_count}; "
            "refused before allocation on a nonexistent card")


def override_hosts(options, hosts, *, log=print):
    """``--hosts`` (EXPERIMENTAL): the split's ranks on the machines named.

    ``count`` becomes the cards listed and ``ids`` gives way to the hosts; a
    ``grid`` that no longer multiplies to the count is refused by the table's
    own check."""
    if hosts is None:
        return options
    from dataclasses import replace
    from woof.core.multihost import parse_hosts
    try:
        parsed = parse_hosts(hosts)
        updated = replace(options, count=sum(len(h.cards) for h in parsed), ids=None,
                          hosts=tuple((h.name, h.cards) for h in parsed))
    except ValueError as error:
        raise DevicesRefused(f"--hosts {hosts} refused: {error}") from error
    log(f"--hosts {updated.hosts_text()} (experimental): {updated.count} ranks on "
        f"{len(updated.hosts)} hosts replace [devices] {options.to_mapping()}")
    return updated


def override_device_count(options, count, *, log=print):
    if count is None:
        return options
    from dataclasses import replace
    try:
        updated = replace(options, count=count)
    except ValueError as error:
        raise DevicesRefused(
            f"--devices {count} contradicts [devices] {options.to_mapping()}: "
            f"{error}; refused to prevent a split running on a different plan") from error
    log(f"--devices {count} replaces [devices] count = {options.count}; "
        "the flag is the later statement")
    return updated


_DEVICE_PROBE = """import json
import cupy as cp
count = cp.cuda.runtime.getDeviceCount()
rows = {}
for dev in range(count):
    with cp.cuda.Device(dev):
        free, total = cp.cuda.runtime.memGetInfo()
        props = cp.cuda.runtime.getDeviceProperties(dev)
        name = props["name"]
        rows[dev] = {"free_bytes": int(free), "total_bytes": int(total),
                     "profile": {"name": name.decode() if isinstance(name, bytes) else str(name),
                         "multiprocessor_count": int(props["multiProcessorCount"]),
                         "max_threads_per_multiprocessor": int(props["maxThreadsPerMultiProcessor"]),
                         "default_stack_limit_bytes": (0 if cp.cuda.runtime.is_hip else int(cp.cuda.runtime.deviceGetLimit(0)))}}
print(json.dumps({"visible_count": count, "cards": rows}))
"""


def probe_devices():
    """Read visible count and each card's free memory in a short-lived process."""
    import json
    import subprocess
    import sys
    from woof.local_gpu import no_local_gpu
    if no_local_gpu():
        return None
    completed = subprocess.run([sys.executable, "-c", _DEVICE_PROBE],
                               capture_output=True, text=True, timeout=60)
    if completed.returncode:
        raise DevicesRefused(
            "[devices] card probe failed before download/allocation: "
            + completed.stderr.strip())
    return json.loads(completed.stdout)

__all__ += ["fit_split_cut"]
__all__ += ["DevicesRefused", "tiles_beside_split", "validate_device_road", "refuse_unrouted_devices",
            "validate_device_count", "override_device_count", "override_hosts", "probe_devices",
            "validate_tree_devices"]
