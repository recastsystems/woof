"""Experimental kernel forms held as unified diffs against the ordinary units.

An opt-in form that rewrites parts of a large unit is kept in ``kernels/w30/`` as the diff that
makes it, applied in memory in a process with its switch on.  The ordinary file is never edited
for it, and an edit to the ordinary file that moves a hunk's old text refuses the composition by
name instead of applying part of it.
"""
from __future__ import annotations


def apply_in_order(diff: str, source: str, *, label: str, switch: str) -> str:
    """``source`` with every hunk of ``diff`` applied, each old text found in order."""
    from woof.core.regional_speed import parse_fast_diff
    out, pos = [], 0
    for n, (old, new) in enumerate(parse_fast_diff(diff), 1):
        at = source.find(old, pos)
        if at < 0:
            raise RuntimeError(f"{switch}: hunk {n} of kernels/w30/{label}.diff is not in the "
                               "ordinary unit; regenerate the diff")
        out += [source[pos:at], new]
        pos = at + len(old)
    out.append(source[pos:])
    return "".join(out)
