"""``python -m woof.own_program MODULE ...``: woof's own copy of MODULE, as a program.

``python -m tools.X`` is resolved before any woof code runs, so with
another package's ``tools`` folder in ``site-packages`` it starts that
package's program (:mod:`woof.own_folders`).  Importing woof first puts
woof's own folder ahead; MODULE then runs exactly as ``-m MODULE`` does.
"""

from __future__ import annotations

import runpy
import sys

from woof.own_folders import NAMES


def main() -> None:
    module = sys.argv[1] if len(sys.argv) > 1 else ""
    if module.split(".")[0] not in NAMES or "." not in module:
        raise SystemExit("usage: python -m woof.own_program MODULE ...  (tools.X, tilestream.X or mpas_cycle_bridge.X)")
    del sys.argv[0]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


def carried_channel() -> None:
    """The ``woof-carried-channel`` console script: woof's own ``tools.carried_physics_channel``.

    THE BREAKAGE THIS PREVENTS: a console script that names ``tools.X:main``
    imports ``tools`` before any woof code runs, so beside WOOF 1.2.10,
    whose wheel still writes ``tools`` straight into ``site-packages``, it
    started WOOF's copy.  Importing this module imports woof first, which puts
    woof's own folder ahead (:mod:`woof.own_folders`).
    """

    from tools.carried_physics_channel import main as run
    run()


def carried_channel_parser():
    """The parser ``woof-carried-channel`` runs, for the options page.

    THE BREAKAGE THIS PREVENTS: tools.build_cli_options_doc asks each console
    script's module for its parser, and this module, which only starts
    another one, had none, so the page could not be built at all.
    """

    from tools.carried_physics_channel import build_parser
    return build_parser()


if __name__ == "__main__":
    main()
