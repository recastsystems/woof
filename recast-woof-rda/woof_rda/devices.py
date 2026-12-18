"""Which physical card a WOOF-RDA card number names.

A card number (--gpu N, --gpus A,B) counts the cards the caller left visible, as CUDA does: with
CUDA_VISIBLE_DEVICES=4,5 set, card 0 is the box's card 4 and card 1 its card 5; with nothing set, card N is the
box's card N. The caller's list is kept in WOOF_RDA_CARDS the first time it is read, so every process WOOF-RDA
starts (each shown one card) still counts from the caller's list. A number the caller's list names but cannot
index (CUDA_VISIBLE_DEVICES=3 with --gpu 3) is taken as that card.

THE BREAKAGE THIS PREVENTS: until 1.2.7 each engine set CUDA_VISIBLE_DEVICES to the card number itself, so a
run given CUDA_VISIBLE_DEVICES=3 and --gpu 0 ran on the box's card 0, beside whatever else ran there, and its
memory check and peaks read card 0.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .errors import RefusedInputError

CARDS_ENV = "WOOF_RDA_CARDS"


def caller_cards() -> List[str]:
    """The cards the caller left visible (empty: every card of the box)."""
    if CARDS_ENV not in os.environ:
        os.environ[CARDS_ENV] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return [t.strip() for t in os.environ[CARDS_ENV].split(",") if t.strip()]


def card_id(gpu: int) -> str:
    """The CUDA_VISIBLE_DEVICES and nvidia-smi --id value of card number `gpu`."""
    n = int(gpu)
    cards = caller_cards()
    if not cards:
        return str(n)
    if 0 <= n < len(cards):
        return cards[n]
    if str(n) in cards:
        return str(n)
    raise RefusedInputError(
        f"CARD {n} IS NOT VISIBLE: CUDA_VISIBLE_DEVICES={','.join(cards)} leaves {len(cards)} card(s), numbered from 0"
    )


def card_env(gpu: int) -> Dict[str, str]:
    """The two variables a process started for card number `gpu` gets."""
    tok = card_id(gpu)
    return {"CUDA_VISIBLE_DEVICES": tok, CARDS_ENV: os.environ[CARDS_ENV]}


def card_numbers_by_smi_index(gpus: Sequence[int]) -> Dict[str, int]:
    """{nvidia-smi id: card number} for parsing nvidia-smi output back to card numbers."""
    return {card_id(g): int(g) for g in gpus}


def find_card(smi_gpus: Sequence[Mapping[str, Any]], gpu: int) -> Optional[Mapping[str, Any]]:
    """The nvidia-smi entry (index or uuid) of card number `gpu`, or None."""
    tok = card_id(gpu)
    return next((g for g in smi_gpus if str(g.get("index")) == tok or g.get("uuid") == tok), None)


def smi_values_by_card(out: str, by_smi: Mapping[str, int]) -> List[tuple]:
    """(card number, value) from `nvidia-smi --query-gpu=index,uuid,<value>` lines. A card is known by its index or
    by its UUID, as the caller named it in CUDA_VISIBLE_DEVICES.

    THE BREAKAGE THIS PREVENTS: matched by index alone, a card the caller named by its UUID (as some card schedulers
    do) never matched: the global driver's receipt said 0 GiB for a card holding 24,994 MiB (18 Dec 2026), and the
    fast engine's memory check would have said the card was not there."""
    got: List[tuple] = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 3:
            continue
        gid = by_smi.get(parts[0], by_smi.get(parts[1], -1))
        try:
            got.append((gid, float(parts[2])))
        except ValueError:
            continue
    return got
