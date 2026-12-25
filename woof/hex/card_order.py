"""Which card a number names. CUDA and nvidia-smi number the same cards differently on a machine with unlike cards.

nvidia-smi lists cards by their place on the PCI bus. CUDA, and with it ``CUDA_VISIBLE_DEVICES`` and ``--devices``,
starts with the fastest card unless ``CUDA_DEVICE_ORDER=PCI_BUS_ID``. With cards of one kind the two agree. A card
queue names cards both ways: ``CUDA_VISIBLE_DEVICES`` (often by UUID) and ``CARD_QUEUE_CARDS`` (nvidia-smi's index).

THE BREAKAGE THIS PREVENTS (0.7.13 to 0.7.15): ``--devices 1`` in a queue that grants cards by UUID was turned into the
queue's nvidia-smi index and handed to CUDA as its own number, and the memory of the cards was listed in nvidia-smi's
order. With an RTX 5090 in slot 1 beside an RTX 4060 in slot 0, the run was priced at one card and ran on the other.

Only text is read here: no CUDA context is opened in this process.
"""

from __future__ import annotations

from functools import lru_cache
import os
import subprocess
import sys
from typing import Any, Mapping, NamedTuple, Sequence


class Card(NamedTuple):
    """One card of this machine as nvidia-smi lists it: ``index`` is its number there, ``values`` the fields asked for."""

    index: int
    uuid: str
    values: tuple[str, ...]
    name: str = ""


#: Prints the UUID of every card in CUDA's own order. libcuda alone: no context, no CuPy.
_ORDER = """
import ctypes
for name in ("libcuda.so.1", "libcuda.so", "nvcuda.dll"):
    try:
        cuda = ctypes.CDLL(name)
        break
    except OSError:
        cuda = None
assert cuda is not None and cuda.cuInit(0) == 0
count = ctypes.c_int()
assert cuda.cuDeviceGetCount(ctypes.byref(count)) == 0
ask = getattr(cuda, "cuDeviceGetUuid_v2", cuda.cuDeviceGetUuid)
for ordinal in range(count.value):
    device, words = ctypes.c_int(), (ctypes.c_ubyte * 16)()
    assert cuda.cuDeviceGet(ctypes.byref(device), ordinal) == 0 and ask(words, device) == 0
    text = bytes(words).hex()
    print("GPU-" + "-".join((text[:8], text[8:12], text[12:16], text[16:20], text[20:])))
"""


def smi_cards(*fields: str) -> list[Card]:
    """Every card of this machine with ``fields``, in nvidia-smi's order; [] where it does not answer."""

    from woof.gpu_smi import command

    try:
        out = subprocess.run([*command(), "--query-gpu=" + ",".join(("index", "uuid", *fields, "name")),
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode != 0:
        return []
    cards = []
    for line in out.stdout.splitlines():
        parts = [part.strip() for part in line.split(",", len(fields) + 2)]
        if len(parts) >= len(fields) + 2 and parts[0].isdigit():
            cards.append(Card(int(parts[0]), parts[1], tuple(parts[2:2 + len(fields)]), ",".join(parts[2 + len(fields):])))
    return sorted(cards)


@lru_cache(maxsize=4)
def _cuda_uuids(visible_order: str) -> tuple[str, ...]:
    env = {key: value for key, value in os.environ.items() if key != "CUDA_VISIBLE_DEVICES"}
    env["CUDA_DEVICE_ORDER"] = visible_order
    try:
        out = subprocess.run([sys.executable, "-I", "-c", _ORDER], capture_output=True, text=True, timeout=60, env=env)
    except (OSError, subprocess.SubprocessError):
        return ()
    return tuple(out.stdout.split()) if out.returncode == 0 else ()


def in_cuda_order(cards: Sequence[Card], environ: Mapping[str, str] | None = None) -> list[Card]:
    """``cards`` as CUDA numbers them. CUDA is asked only where the cards are of more than one kind; where it does not
    answer, nvidia-smi's order stands."""

    env = os.environ if environ is None else environ
    cards = sorted(cards)
    order = str(env.get("CUDA_DEVICE_ORDER", "") or "FASTEST_FIRST").strip()
    if order == "PCI_BUS_ID" or len({card.name for card in cards}) < 2:
        return cards
    if any(env.get(name, "") not in ("", "0") for name in ("WOOF_HEX_NO_LOCAL_GPU", "GPUWM_NO_LOCAL_GPU")):
        return cards
    by_uuid = {card.uuid: card for card in cards}
    found = _cuda_uuids(order)
    return [by_uuid[uuid] for uuid in found] if sorted(found) == sorted(by_uuid) else cards


def mask(environ: Mapping[str, str] | None = None) -> list[str]:
    """The words of ``CUDA_VISIBLE_DEVICES``, in order; [] when it is unset or empty."""

    env = os.environ if environ is None else environ
    return [word.strip() for word in str(env.get("CUDA_VISIBLE_DEVICES", "") or "").split(",") if word.strip()]


def named(word: str, cards: Sequence[Card], environ: Mapping[str, str] | None = None) -> Card | None:
    """The card one word of ``CUDA_VISIBLE_DEVICES`` names: CUDA's number, or a UUID or the one card it begins."""

    if word.isdigit():
        order = in_cuda_order(cards, environ)
        return order[int(word)] if int(word) < len(order) else None
    if word.startswith("GPU-"):
        found = [card for card in cards if card.uuid.startswith(word)]
        return found[0] if len(found) == 1 else None
    return None


def visible_cards(cards: Sequence[Card], environ: Mapping[str, str] | None = None) -> list[Card]:
    """The cards this process may use, in the order ``--devices`` counts them: the ones ``CUDA_VISIBLE_DEVICES`` names,
    else every card as CUDA numbers them."""

    env = os.environ if environ is None else environ
    if env.get("CUDA_VISIBLE_DEVICES") is None:
        return in_cuda_order(cards, env)
    return [card for card in (named(word, cards, env) for word in mask(env)) if card is not None]


def cuda_words(indices: Sequence[str], environ: Mapping[str, str] | None = None) -> list[str]:
    """nvidia-smi's ``indices`` (a queue's grant) as ``CUDA_VISIBLE_DEVICES`` takes them: the same number where the cards
    are of one kind, the UUID where a number would name another card."""

    cards = smi_cards()
    if [card.uuid for card in in_cuda_order(cards, environ)] == [card.uuid for card in sorted(cards)]:
        return [str(index) for index in indices]
    uuids = {str(card.index): card.uuid for card in cards}
    return [uuids.get(str(index), str(index)) for index in indices]


def smi_word(word: str, environ: Mapping[str, str] | None = None) -> str:
    """``word`` of ``CUDA_VISIBLE_DEVICES`` as nvidia-smi and NVML take it: a number becomes the card's UUID where CUDA
    counts differently."""

    if not str(word).isdigit():
        return str(word)
    cards = smi_cards()
    card = named(str(word), cards, environ)
    return str(word) if card is None or card.index == int(word) else card.uuid


__all__ = ["Card", "cuda_words", "in_cuda_order", "mask", "named", "smi_cards", "smi_word", "visible_cards"]
