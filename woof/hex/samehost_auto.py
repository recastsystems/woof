"""What ``--samehost-transport auto`` resolves to on one host, for both physics routes.

THE BREAKAGE THIS PREVENTS (hex 0.7.0 fix list, 27 Nov 2026, from the TEMPO lock fold on a B200 box): on Linux the
ranks are processes by default, and ``auto`` gave every process rank the shared-host-buffer transport without looking
at the links, so an NVLink machine staged every halo through host memory and never used its card-to-card path (the
runs there had to pass NCCL by hand). On the thread executor ``auto`` admitted peer copies only for AMD ``xgmi`` links
or same-socket pairs, so NVLink pairs on two sockets were staged too.

Process ranks: ``auto`` is NCCL when there are at least two ranks, each on its own card, every card pair has
bidirectional peer access (NVLink or PCIe peer) and libnccl loads; otherwise the shared host buffer, as before. Thread
ranks: NVLink pairs count as ``xgmi`` pairs do (``partition_samehost_transport_v841.choose_copy_paths``). Each
resolution prints ONE line naming what it chose and why. ``peer`` on process ranks resolves as ``auto`` does: NCCL is
how rank processes copy card to card. An explicit ``--samehost-transport nccl`` or ``staged``, or
``WOOF_HEX_PROCESS_TRANSPORT``, is never changed. AMD keeps its own default (RCCL for process ranks).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any, Callable, Mapping, Sequence

PREFIX = "woof hex: --samehost-transport auto: "


def nccl_installed() -> tuple[bool, str]:
    """Whether libnccl loads in this process (no CUDA context), and its version or why not."""

    from . import nccl_runtime

    try:
        return True, f"NCCL {nccl_runtime.version()}"
    except Exception as error:  # NcclError, or a library without the symbols this build needs
        return False, str(error).split("; ")[0]


def peer_probe(cards: Sequence[int]) -> dict[str, Any]:
    """Bidirectional peer access between every pair of ``cards``, asked in a short side process.

    A side process, so the launching process holds no CUDA context on every card for the whole run (the reason
    ``mpasphys.samehost_v842.start_peer_gate`` is one too)."""

    pairs = [[a, b] for a in cards for b in cards if a != b]
    script = ("import json, sys, cupy\n"
              "pairs = json.loads(sys.stdin.read())\n"
              "print(json.dumps([bool(cupy.cuda.runtime.deviceCanAccessPeer(a, b)) for a, b in pairs]))\n")
    try:
        done = subprocess.run([sys.executable, "-c", script], input=json.dumps(pairs), capture_output=True,
                              text=True, timeout=120,
                              env=dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p)))
    except (OSError, subprocess.SubprocessError) as error:
        return {"error": f"the peer-access probe did not run ({error})"}
    if done.returncode != 0:
        return {"error": "the peer-access probe stopped: " + (done.stderr.strip().splitlines() or ["no output"])[-1]}
    answers = json.loads(done.stdout.strip().splitlines()[-1])
    return {"access": {(a, b): ok for (a, b), ok in zip(pairs, answers)}}


def resolve_process_transport(
    cards: Sequence[int],
    *,
    nccl: Callable[[], tuple[bool, str]] = nccl_installed,
    probe: Callable[[Sequence[int]], Mapping[str, Any]] = peer_probe,
    log: Callable[[str], None] | None = None,
) -> tuple[str, str]:
    """``auto`` for process ranks on CUDA: ``("nccl", why)`` or ``("shared", why)``; prints one line."""

    cards = [int(card) for card in cards]
    choice, why = _process_choice(cards, nccl, probe)
    if len(cards) > 1:
        words = "NCCL halos between rank processes" if choice == "nccl" else "host-staged halos (shared host buffer)"
        (log or _stderr)(f"{PREFIX}{words}: {why}")
    return choice, why


def _process_choice(cards, nccl, probe):
    if len(cards) < 2:
        return "shared", "one rank"
    seen: dict[int, int] = {}
    for rank, card in enumerate(cards):
        if card in seen:
            return "shared", f"ranks {seen[card]} and {rank} share card {card}"
        seen[card] = rank
    installed, words = nccl()
    if not installed:
        return "shared", f"NCCL is not installed ({words})"
    answered = probe(sorted(seen))
    if answered.get("error"):
        return "shared", answered["error"]
    access = answered.get("access") or {}
    for a in sorted(seen):
        for b in sorted(seen):
            if a < b and not (access.get((a, b)) and access.get((b, a))):
                return "shared", f"cards {a} and {b} lack bidirectional peer access"
    listed = ",".join(str(card) for card in sorted(seen))
    return "nccl", f"cards {listed}: every pair has bidirectional peer access; {words}"


def process_transport_word(requested: str | None, cards: Sequence[int], *, hip: bool, **resolve: Any) -> str:
    """The ``process_transport.process_halo_transport`` word for a door policy (auto/peer/staged/nccl).

    ``WOOF_HEX_PROCESS_TRANSPORT``, when set, wins as before; ``staged`` is the shared host buffer; ``nccl`` is
    NCCL; ``auto`` and ``peer`` are resolved here on CUDA and left to the transport (RCCL) on AMD."""

    explicit = os.environ.get("WOOF_HEX_PROCESS_TRANSPORT")
    if explicit:
        return explicit.lower()
    requested = (requested or "auto").strip().lower()
    if requested == "nccl":
        return "rccl" if hip else "nccl"
    if requested == "staged":
        return "shared"
    if requested not in ("auto", "peer") or hip:
        return "auto"
    return resolve_process_transport(cards, **resolve)[0]


def nvlink_pairs(bus_ids: Mapping[int, str], *, run: Callable[[Sequence[str]], str] | None = None) -> set[tuple[int, int]]:
    """The ordered pairs of CUDA ordinals joined by NVLink, read from ``nvidia-smi topo -m`` (``NV#`` entries).

    ``bus_ids`` maps each ordinal to its PCI bus id (``cudaDeviceGetPCIBusId``); nvidia-smi numbers cards in its own
    order, so both are joined through ``nvidia-smi --query-gpu=index,pci.bus_id``. Empty when nvidia-smi is absent."""

    def default(argv):
        return subprocess.run(argv, capture_output=True, text=True, timeout=30, check=True).stdout

    run = run or default
    try:
        listing = run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"])
        matrix = run(["nvidia-smi", "topo", "-m"])
    except (OSError, subprocess.SubprocessError):
        return set()

    def canonical(bus: str) -> str:
        bus = bus.strip().lower()
        domain, _, rest = bus.partition(":")
        return f"{int(domain, 16):04x}:{rest}" if rest else bus

    index_of_bus = {}
    for line in listing.splitlines():
        if "," in line:
            index, bus = line.split(",", 1)
            index_of_bus[canonical(bus)] = int(index)
    smi_of = {ordinal: index_of_bus.get(canonical(bus)) for ordinal, bus in bus_ids.items()}
    rows = [line.split() for line in matrix.splitlines() if line.startswith("GPU")]
    linked = set()
    for row in rows:
        if not row[0][3:].isdigit() or len(row) < 2:
            continue
        src = int(row[0][3:])
        for dst, entry in enumerate(row[1:]):
            if entry.startswith("NV"):
                linked.add((src, dst))
    return {(a, b) for a in bus_ids for b in bus_ids
            if a != b and smi_of[a] is not None and smi_of[b] is not None and (smi_of[a], smi_of[b]) in linked}


def describe_thread_paths(paths: Mapping[tuple[int, int], str], links: Mapping[tuple[int, int], Mapping[str, Any]],
                          log: Callable[[str], None] | None = None) -> None:
    """The one line for thread ranks: which card pairs copy card to card and which stage through the host."""

    pairs = sorted((a, b) for (a, b) in paths if a < b)
    if not pairs:
        return
    peer = [f"{a}-{b}" + (" (NVLink)" if (links.get((a, b)) or {}).get("type") == "nvlink" else "")
            for a, b in pairs if paths[a, b] == "peer" and paths[b, a] == "peer"]
    staged = [f"{a}-{b}" for a, b in pairs if not (paths[a, b] == "peer" and paths[b, a] == "peer")]
    words = []
    if peer:
        words.append("card-to-card peer copies for " + ", ".join(peer))
    if staged:
        words.append("host-staged for " + ", ".join(staged)
                     + " (no bidirectional peer access, or PCIe peers on different sockets)")
    (log or _stderr)(PREFIX + "; ".join(words))


def _stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)
