# SPDX-License-Identifier: Apache-2.0
"""How every hillclimb job takes a card: one setting, ``WOOF_HEX_POOL_RUN``, or the visible card when it is unset.

On a machine with a card queue, name the queue's runner in ``WOOF_HEX_POOL_RUN``.  Two forms are read:

* a program: it is called as ``RUNNER NAME --cards N --vram-mib M --host-mib H --est S -- COMMAND``;
* a command template: a line holding any of ``{name} {cards} {vram} {host} {est}`` (card and host memory in MiB, the
  expected hold in seconds), put in front of the command.

``WOOF_HEX_HILLCLIMB_POOL`` is the older name for the same setting; it is read, in the same two forms, when
``WOOF_HEX_POOL_RUN`` is unset.  With neither set a job runs on the visible card, which is what a machine without a
queue wants.  Inside a job that already holds a card (``WOOF_HEX_HILLCLIMB_IN_LEASE=1``) no second card is asked for:
that request would wait for the card its own caller holds.
"""

from __future__ import annotations

import os
import shlex
import shutil
import sys

ENV = "WOOF_HEX_POOL_RUN"
OLDER = ("WOOF_HEX_HILLCLIMB_POOL",)
IN_LEASE = "WOOF_HEX_HILLCLIMB_IN_LEASE"
NO_LEASE = "WOOF_HEX_HILLCLIMB_NO_LEASE"
_WORDS = ("{name}", "{cards}", "{vram}", "{mib}", "{host}", "{host_mib}", "{est}")


#: Where WOOF-RDA is, one name each: the interpreter that has it (the start correction's fit and the observation
#: decoder both run there), and a folder put first on that interpreter's path.  The second name of each is an older
#: spelling, read when the first is unset.
RDA_PYTHON = ("GPUWM_HEX_HILLCLIMB_RDA_PYTHON", "GPUWM_HEX_WOOF_RDA_PYTHON")
RDA_PATH = ("GPUWM_HEX_HILLCLIMB_RDA_PYTHONPATH", "GPUWM_HEX_WOOF_RDA")
_warned: set[str] = set()


def setting(names: tuple[str, ...]) -> str | None:
    """The first of ``names`` the environment sets, or None."""
    return next((os.environ[name].strip() for name in names if os.environ.get(name, "").strip()), None)


def configured(*first: str) -> str:
    """The setting's text, or "".  ``first``: names read before the shared one (one job kind on a queue of its own)."""
    for key in (*first, ENV, *OLDER):
        text = os.environ.get(key, "").strip()
        if text:
            return text
    return ""


def _program(text: str) -> str | None:
    """``text`` as a runnable program, else None."""
    path = os.path.expanduser(text)
    if os.path.isfile(path) and os.access(path, os.X_OK):
        return path
    return shutil.which(text) if len(shlex.split(text)) == 1 else None


def in_use(*first: str) -> bool:
    """Whether a job started now goes through a queue."""
    text = configured(*first)
    return bool(text) and not os.environ.get(NO_LEASE) and os.environ.get(IN_LEASE) != "1" and (
        any(word in text for word in _WORDS) or _program(text) is not None or len(shlex.split(text)) > 1)


def prefix(name: str, *, est_s: float, vram_mib: int, host_mib: int, cards: int = 1, first: tuple[str, ...] = ()
           ) -> list[str]:
    """The words to put in front of a command that needs a card; [] runs it on the visible card."""
    if os.environ.get(NO_LEASE) or os.environ.get(IN_LEASE) == "1":
        return []
    return words_of(configured(*first), name, est_s=est_s, vram_mib=vram_mib, host_mib=host_mib, cards=cards)


def words_of(text: str, name: str, *, est_s: float, vram_mib: int, host_mib: int, cards: int = 1) -> list[str]:
    """One runner's text (a program or a template) as the words in front of a command; [] when it cannot be run."""
    if not text:
        return []
    if any(word in text for word in _WORDS):
        return shlex.split(text.format(name=name, cards=int(cards), vram=int(vram_mib), mib=int(vram_mib),
                                       host=int(host_mib), host_mib=int(host_mib), est=int(est_s)))
    program = _program(text)
    if program is not None:
        return [program, name, "--cards", str(int(cards)), "--vram-mib", str(int(vram_mib)),
                "--host-mib", str(int(host_mib)), "--est", str(int(est_s)), "--"]
    words = shlex.split(text)
    if len(words) > 1:   # a whole command line without placeholders ("srun --gres=gpu:1 --")
        return words
    if text not in _warned:
        _warned.add(text)
        print(f"[hillclimb] the card runner {text} ({ENV}) is not a program on this machine; using the visible card",
              file=sys.stderr, flush=True)
    return []
