"""``python -m woof.table_kernels SET FOLDER``: make one Thompson table set on the card."""
import sys

from woof.table_kernels import SETS, build

if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in SETS:
        raise SystemExit(f"usage: python -m woof.table_kernels {{{','.join(SETS)}}} FOLDER")
    # A process of its own: without this its one kernel was compiled on first use, whatever images were installed.
    from woof import kernel_plan
    kernel_plan.install()
    build(sys.argv[1], sys.argv[2])
