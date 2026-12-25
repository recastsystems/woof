# SPDX-License-Identifier: Apache-2.0
"""Each hour's maps while a plain forecast runs, then the whole-run maps once it has ended.

THE BREAKAGE THIS PREVENTS (0.7.13; measured on a 60 km globe on 21 Dec 2026, 2 h, warm caches): ``woof hex
forecast`` drew its maps only in a product process it started after its last hour was written, so the first map
waited for the whole forecast. First history file 84.4 s after the command, forecast end 103.8 s, first map 152.2 s;
a 24 h run drew no map before its 24th hour was written. The global, country and variable-resolution doors already
drew each hour as it was written (:mod:`woof.hex.first_look`).

The forecast door starts this as a processor-only process of its own beside the store follower, before the first
step. It runs :class:`woof.hex.first_look.FirstLook` on the forecast folder, which writes nothing until the driver has
made the folder and listed the first hour, waits for the forecast process to end, finishes the first look (the hours
written last are drawn too), and then runs the whole-run product pass the door left in ``products-command.json``,
with ``--live-frames`` so that the hours already drawn are not drawn again and with the first look's case so that
every picture goes into one tree. The forecast leaves that command once its last hour is on disk, so the pass starts
then, not when the forecast process has finished ending. A forecast that ends without leaving it (it draws no
products) ends the follower once the first look is finished, and a first look that fails leaves the whole pass to draw
every hour. Its lines go to ``first-look.log`` and ``products.log`` in the forecast folder.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

#: The whole-run product command the forecast door leaves for the follower (forecast_door.run_default_products).
COMMAND_FILE = "products-command.json"
#: The first look's receipt and log, inside the forecast folder (two runs in one parent never share them).
LIVE_RECEIPT = "live-frames.json"
LOG = "first-look.log"


def _alive(pid: int, parent: bool = False) -> bool:
    """Whether the forecast process runs. Its child (``parent``) knows it has ended when it is given another parent,
    which a forecast that has exited and is not yet reaped (its process id still answers) has already done."""
    if parent and os.name != "nt" and os.getppid() != pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def full_pass(command: Sequence[str], *, case: str, receipt: Path | None, log: Path) -> int:
    """Run the door's ``woof hex products ...`` command into the first look's case, skipping the hours it drew."""
    from .card_lease import CPU_ONLY

    argv = [*list(command)[1:], "--case", case,
            *(["--live-frames", str(receipt)] if receipt is not None and Path(receipt).is_file() else [])]
    with Path(log).open("ab") as handle:
        handle.write(("PRODUCTS $ woof hex " + " ".join(argv) + "\n").encode("utf-8"))
        handle.flush()
        return subprocess.run([sys.executable, "-m", "woof.hex.cli", *argv], stdin=subprocess.DEVNULL, stdout=handle,
                              stderr=subprocess.STDOUT, env=dict(os.environ, **CPU_ONLY), check=False).returncode


def follow(*, forecast: Path, grid: str, init: str, start: str, case: str, pid: int, extra: Sequence[str] = (),
           poll: float = 1.0, look_class: Callable | None = None, run: Callable = full_pass) -> int:
    """Draw while the process ``pid`` forecasts into ``forecast``, then the whole-run pass; the pass's exit code."""
    from .first_look import FirstLook

    forecast = Path(forecast)
    parent = os.name != "nt" and os.getppid() == pid
    command_file = forecast / COMMAND_FILE
    look = None
    try:
        look = (look_class or FirstLook)(forecast, grid=grid, init=init, start_time=start, out=forecast / "products",
                                         case=case, extra=list(extra), log=forecast / LOG,
                                         receipt=forecast / LIVE_RECEIPT)
        look.start()
    except Exception as error:  # noqa: BLE001 -- the whole-run pass below draws every hour instead
        print(f"MAPS first look not started: {type(error).__name__}: {error}", flush=True)
        look = None
    while _alive(pid, parent) and not command_file.is_file():
        time.sleep(poll)
    receipt = None
    if look is not None:
        try:
            look.finish()
            receipt = look.receipt()
        except Exception as error:  # noqa: BLE001 -- as above
            print(f"MAPS first look not finished: {type(error).__name__}: {error}", flush=True)
    if not command_file.is_file():
        return 0
    command = json.loads(command_file.read_text(encoding="utf-8"))["command"]
    return int(run(command, case=case, receipt=receipt, log=forecast / "products.log"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m woof.hex.map_follower")
    parser.add_argument("--forecast", required=True, type=Path)
    parser.add_argument("--grid", required=True)
    parser.add_argument("--init", required=True)
    parser.add_argument("--start-time", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--forecast-pid", required=True, type=int)
    parser.add_argument("--extra", default="[]", help="the product flags every draw takes, as a JSON list")
    args = parser.parse_args(argv)
    return follow(forecast=args.forecast, grid=args.grid, init=args.init, start=args.start_time, case=args.case,
                  pid=args.forecast_pid, extra=json.loads(args.extra))


if __name__ == "__main__":
    raise SystemExit(main())
