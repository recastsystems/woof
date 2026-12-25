"""``python -m woof.hex.cuda_backend.packed_engine MODULE [arguments]``: an engine program with hex's kernel packs in force.

THE BREAKAGE THIS ENDS (0.7.13, 2026-12-21): the start of a ``gfs_v17`` run is the engine's own program in a process of its
own, which never loaded hex's packs, so its six kernels compiled in every new install, and no recorded run could name them.
"""
import os
import runpy
import sys


def main(argv=None):
    module, *arguments = sys.argv[1:] if argv is None else argv
    import cupy
    from woof.hex.cuda_backend import aot
    record = os.environ.get("WOOF_HEX_AOT_RECORD")
    if record:      # a record file is written whole when its process ends: this process has its own beside the run's
        os.environ["WOOF_HEX_AOT_RECORD"] = f"{record}.{module}.json"
    aot.install(cupy)
    sys.argv = [module, *arguments]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
