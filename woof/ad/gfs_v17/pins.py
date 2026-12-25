# SPDX-License-Identifier: Apache-2.0
"""Forward-source pins of the gfs_v17 twins.

Every twin names the forward it was built from (``SlotTwin.forward``: a method of
:class:`woof.core.gfs_v17_bind.GfsV17Bindings`, a module function of :mod:`woof.core.gfs_v17_bind`, a table of it,
``file:<path under gpuwm/>`` for a kernel source, or ``py:<module>:<name>`` for one function of the forward).
``PINS.json`` holds the sha256 of each as it was when the twin was proven.  When the forward changes, the pin no longer matches: the twin refuses to load, by name, and
(except for ``hexfile:`` items, whole files of the installed woof hex, which only print one line: see :func:`stale`)
``tests/test_ad_gfs_v17_step.py`` fails.  Re-pin (``python -m woof.ad.gfs_v17.pins --write``) only after the twin's
gates pass again on the new forward.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = HERE / "PINS.json"
PKG = HERE.parents[1]          # gpuwm/


def engine_spelling(text: str) -> str:
    """Recast WOOF: a forward's name or a renamed forward's source as the engine spells it (woof -> gpuwm, WOOF_ ->
    GPUWM_).

    PINS.json keeps the engine's bytes: its items name the engine's modules (``py:gpuwm.core.tempo:apply``) and its
    digests are of the engine's source text.  WOOF's rename moves only these names in a Python forward (its
    ``from woof.core import ...`` lines, the ``py:woof...`` items the twins list), so read back this way a forward is
    the engine's byte for byte and any other edit still makes its pin stale.  THE BREAKAGE: without it every Python
    forward of the gfs_v17 twins read stale in WOOF and their twins refused to load
    (tests/test_ad_tempo_gfs_slot_cpu.py, tests/test_ad_gfs_v17_after_microphysics.py).  Files (``file:``,
    ``hexfile:``) stay pinned on their own bytes.
    """
    text = re.sub(r"(?<![\w-])woof\b", "gpuwm", text)
    return re.sub(r"(?<![A-Za-z0-9_])WOOF_", "GPUWM_", text)


def installed_module(name: str) -> str:
    """Recast WOOF: the module a ``py:gpuwm...`` item of PINS.json names, as this package spells it (gpuwm -> woof).

    THE BREAKAGE: the pins' quick signature (step._pins_stat_signature) imported ``gpuwm.core.tempo``, which a WOOF
    installation does not have, so it answered None and every call read and hashed all the pinned sources again.
    """
    return re.sub(r"^gpuwm\b", "woof", name)


def _source_digest(obj) -> str:
    return hashlib.sha256(engine_spelling(inspect.getsource(obj)).encode()).hexdigest()


def digest(item: str) -> str:
    from woof.core import gfs_v17_bind as B
    if item.startswith("file:"):
        return hashlib.sha256((PKG / item[5:]).read_bytes()).hexdigest()
    if item.startswith("hexfile:"):
        import woof.hex
        return hashlib.sha256((Path(woof.hex.__file__).resolve().parent / item[8:]).read_bytes()).hexdigest()
    if item.startswith("py:"):
        # py:<module>:<qualified name>: the source of one function or method of the forward
        import importlib
        mod, qual = item[3:].split(":", 1)
        obj = importlib.import_module(mod)
        for part in qual.split("."):
            obj = getattr(obj, part)
        return _source_digest(obj)
    if item.startswith("gfs_state."):
        from woof.core import gfs_state
        return _source_digest(getattr(gfs_state, item.split(".", 1)[1]))
    if item.startswith("GfsV17Bindings."):
        return _source_digest(getattr(B.GfsV17Bindings, item.split(".", 1)[1]))
    obj = getattr(B, item)
    if hasattr(obj, "tobytes"):
        return hashlib.sha256(obj.tobytes()).hexdigest()
    return _source_digest(obj)


def load() -> dict:
    return json.loads(PINS.read_text()) if PINS.exists() else {}


def stale(twin_cls) -> list:
    """Forward items of a twin whose source no longer matches its pin (an unpinned twin is stale).

    ``hexfile:`` items are whole files of the installed woof hex: a byte anywhere in a
    10,000-line driver moves them, so they would lock woof to one hex release while
    checking nothing about the dynamics forward (whose adjoint ships inside hex with it).
    A moved ``hexfile:`` pin is one log line, not a stale twin; the composed step's dot
    test (``woof adjoint-test --suite gfs_v17 --columns``) is the check.  Pins on
    woof's own files still make a twin stale."""
    pins = load().get(twin_cls.slot)
    if not pins:
        return [f"{twin_cls.slot}: no pin"]
    out = []
    for item in twin_cls.forward:
        want = pins.get(engine_spelling(item))        # (WOOF) the pins name the engine's modules
        if item.startswith("hexfile:") and want is not None:
            try:
                moved = digest(item) != want
            except Exception:
                moved = True
            if moved:
                note_moved_hexfile(twin_cls.slot, item)
            continue
        if want is None or digest(item) != want:
            out.append(item)
    return out


_HEXFILE_NOTED: set[str] = set()


def note_moved_hexfile(slot: str, item: str) -> None:
    if item in _HEXFILE_NOTED:
        return
    _HEXFILE_NOTED.add(item)
    import sys
    try:
        from importlib.metadata import version
        hex_version = version("recast-woof")
    except Exception:
        hex_version = "unknown"
    print(f"woof.ad gfs_v17: {slot}: {item[8:]} of the installed woof hex ({hex_version}) differs from the "
          "release its twin was pinned against; it runs (woof adjoint-test --suite gfs_v17 --columns checks "
          "the composed step)", file=sys.stderr, flush=True)


def not_checked(registered) -> list:
    """Slots that hold pins but whose twin did not register in this process (an optional twin module that could not
    be imported here, such as the ones that read the hex package): a check that reads no stale pin says nothing
    about them.  THE BREAKAGE THIS PREVENTS: a text change of the boundary-layer binding left its pin stale while
    ``pins --check`` printed no stale line in a process without the hex package, and the doors then refused the
    suite on that pin."""
    return sorted(set(load()) - set(registered))


def check(registered, out=print) -> int:
    """``pins --check``: one line a registered twin (ok, or STALE with the forward items that moved), one line a pinned
    slot whose twin did not load here (NOT CHECKED), and the exit status: 0 only when every registered twin matches its
    pins and every pinned slot was checked, 1 otherwise.  THE BREAKAGE THIS PREVENTS: the check printed STALE and still
    exited 0, so a gate that read its exit status passed a release whose twins differentiate another forward."""
    bad = []
    for s, t in registered.items():
        st = stale(t)
        out(f"{s} " + ("ok" if not st else "STALE " + ", ".join(st)))
        if st:
            bad.append(s)
    unchecked = not_checked(registered)
    for s in unchecked:
        out(f"{s} NOT CHECKED: its twin did not load in this process (run where the hex package is importable)")
    return 1 if bad or unchecked else 0


def write(twins) -> dict:
    pins = load()
    for t in twins:
        pins[t.slot] = {item: digest(item) for item in t.forward}
    # Bytes, not text: written on Windows as text, every line ended in CRLF and the whole file moved.
    PINS.write_bytes((json.dumps(pins, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    return pins


if __name__ == "__main__":
    import sys
    from .step import registered_twins
    if "--write" in sys.argv:
        names = [a for a in sys.argv[1:] if not a.startswith("--")]
        reg = registered_twins(check_pins=False)
        tw = [t for s, t in reg.items() if not names or s in names]
        write(tw)
        print("pinned", ", ".join(t.slot for t in tw))
        for s in not_checked(reg):
            print(s, "NOT RE-PINNED: its twin did not load in this process (run where the hex package is importable)")
    else:
        sys.exit(check(registered_twins(check_pins=False)))
