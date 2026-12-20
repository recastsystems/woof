"""How many complete checkpoint sets a run keeps, and the ``--keep-checkpoints`` option that says so.

Standard library only, so every door can offer the option: :mod:`woof.stage_cli` is also in the standalone RW-WPS
wheel, which leaves :mod:`woof.resume` (the locator of checkpoints, and the retirement of old ones) out.
"""

from __future__ import annotations

#: How many complete checkpoint sets a run keeps in its output directory.
#: Read by every checkpoint writer after it publishes a new set.  Unset
#: keeps every set: ``woof run`` on a configuration, whose older sets a
#: branch or a downscale may name.  ``woof run-plan`` -- the door the page
#: and the recipes start runs through -- sets it from
#: ``run_options.keep_checkpoints``, and ``woof go`` from
#: ``--keep-checkpoints`` on every route, the GFS chain that builds no run
#: plan included; both default to :data:`DEFAULT_KEEP_CHECKPOINTS`, as a
#: prepared forecast does (``woof sim`` and the two runners it starts,
#: :func:`woof.resume.newest_set_by_default`).  0 keeps every set; on those doors that
#: is ``--keep-checkpoints 0``.  A downscaled child reads it too, and keeps
#: :data:`DEFAULT_KEEP_CHECKPOINTS` when it is unset
#: (:func:`woof.offline_child_run.child_checkpoint_retention`): ``woof
#: downscale --restart latest`` and the next downscale both read its newest
#: set.
KEEP_CHECKPOINTS_ENV = "WOOF_KEEP_CHECKPOINTS"

#: The sets a run-plan, go, sim or downscale run keeps unless told otherwise.  One is
#: enough to resume: a new set is published whole before an older one is
#: removed, so there is always one complete set on disk.  Keeping every
#: hourly set was the breakage: about 187 bytes per grid cell per hour,
#: which filled a 58 GB disk nine hours into a 12 hour 1 km run.
DEFAULT_KEEP_CHECKPOINTS = 1


def checkpoint_sets_argument(text: str) -> int:
    """``--keep-checkpoints`` on the child doors: a whole number of sets, 0 keeping every one."""
    import argparse

    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a whole number of checkpoint sets; 0 keeps every set")
    return value


def add_retention_argument(parser) -> None:
    """``--keep-checkpoints`` on ``woof sim`` and the two prepared runners."""
    parser.add_argument(
        "--keep-checkpoints", type=checkpoint_sets_argument, default=None,
        dest="keep_checkpoints", metavar="N",
        help=("how many complete checkpoint sets the run keeps in its "
              "folder (default 1, enough to resume); 0 keeps every set, "
              "which a later branch or downscale from an earlier hour "
              f"needs.  Without it {KEEP_CHECKPOINTS_ENV} decides when it "
              "is set"))
