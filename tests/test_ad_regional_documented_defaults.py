# SPDX-License-Identifier: Apache-2.0
"""The regional adjoint's guide states the defaults the code has.

The guide said a window that holds radiation heating, and Kessler rain water, were refused by default
(``held_radiation="refuse"``, ``rain_water="refuse"``) while ``Adjoint`` and ``woof sensitivity`` ran both with one
log line: a reader trusting the page took a gradient a few per cent off for one that had been checked.  Every
``name="value"`` the pages call a default is held here against ``Adjoint``'s signature and the command's parser.
No card is used.
"""
from __future__ import annotations

import argparse
import inspect
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = ("docs/adjoint.md", "docs/adjoint-exact-against-held.md", "docs/adjoint-linear-window.md",
         "docs/adjoint-five-tests.md", "docs/ad-torch.md")
#: ``Adjoint(..., name="value")``, the default / ``# name="value" is the default``
_SPAN = re.compile(r'`([^`\n]*)`,? the defaults?\b|#\s*([^#\n]*?)\s+is the default\b')
_PAIR = re.compile(r'\b(\w+)="([\w.]+)"')


def _documented():
    for page in PAGES:
        path = ROOT / page
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for m in _SPAN.finditer(text):
            span = m.group(1) or m.group(2)
            for name, value in _PAIR.findall(span):
                yield page, text.count("\n", 0, m.start()) + 1, name, value


def test_every_default_the_pages_name_is_the_code_s():
    from woof.ad.regional.session import Adjoint
    signature = {n: p.default for n, p in inspect.signature(Adjoint.__init__).parameters.items()
                 if p.default is not inspect.Parameter.empty}
    checked, wrong = 0, []
    for page, line, name, value in _documented():
        if name not in signature:
            continue
        checked += 1
        if str(signature[name]) != value:
            wrong.append(f"{page}:{line}: {name}={value!r} is called the default; Adjoint's is {signature[name]!r}")
    assert not wrong, "\n".join(wrong)
    assert checked >= 3, checked          # rain_water, tke, cloud_water at least (held_radiation is no switch now)


def test_the_command_runs_a_held_radiation_window_as_adjoint_does():
    # since 3.0.20 neither refuses such a window: Adjoint takes held_radiation="allow" only, and the command's switch
    # is there for older scripts
    from woof.ad import cli
    from woof.ad.regional.session import Adjoint
    p = argparse.ArgumentParser(prog="woof")
    cli.register_cli(p.add_subparsers(dest="command"))
    subs = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction)).choices
    assert [a.default for a in subs["sensitivity"]._actions if a.dest == "held_radiation"] == ["allow"]
    assert inspect.signature(Adjoint.__init__).parameters["held_radiation"].default == "allow"
